//! 真实末键、提前预测和无语义线程的低内存会话共用同一套同音比较。
use super::super::Prediction;
use super::{Candidate, SentenceIndex, LOCAL_ROWS};
use crate::types::WordItem;

// 借用已有的完整候选。紧凑词图的原句没有另一份分词列表。
struct Alternative<'a> {
    text: &'a str,
    prior: f32,
    words: Option<&'a [String]>,
}

pub(super) fn enabled() -> bool {
    std::env::var_os("RESPONSAY_NO_DISTILL").as_deref() != Some(std::ffi::OsStr::new("1"))
}

/// 完整语义分支可以改选词典长词。跨位置的弱判断以及改动长词多个字的
/// 新合成候选需要更强的语义依据，避免用几处低置信改动拆掉一个已知术语。
pub(super) fn preserve_original(
    original: &str,
    picked: &Candidate,
    protected: u64,
    margin: f32,
) -> bool {
    if margin >= 2.5 || (margin >= 1.0 && !picked.synthetic) {
        return false;
    }
    let mut changed = 0_u64;
    for (i, (a, b)) in original
        .chars()
        .zip(picked.text.chars())
        .take(64)
        .enumerate()
    {
        if a != b {
            changed |= 1u64 << i;
        }
    }
    let separated = changed != 0 && 63 - changed.leading_zeros() >= changed.trailing_zeros() + 3;
    (picked.synthetic && (changed & protected).count_ones() >= 2) || (margin < 1.0 && separated)
}

fn choose<'a>(
    index: &SentenceIndex,
    original: &str,
    protected: u64,
    alternatives: impl Iterator<Item = Alternative<'a>>,
) -> Option<(usize, &'a str)> {
    let table = index.phrase_table()?;
    let mut best = None;
    let mut top = f32::NEG_INFINITY;
    let mut second = f32::NEG_INFINITY;
    for (i, alt) in alternatives.take(LOCAL_ROWS).enumerate() {
        let rank = i + 1;
        let Some(score) = table.preference(index, original, alt.text, alt.prior, rank) else {
            continue;
        };
        if score > top {
            second = top;
            top = score;
            best = Some((rank, alt));
        } else if score > second {
            second = score;
        }
    }
    // 词图排序靠后的备选需要更强的分差。紧凑词图独立选出的原句没有词典名次。
    let (rank, picked) = best?;
    let (min_score, min_gap) = if rank > LOCAL_ROWS / 2 && picked.words.is_some() {
        (1.5, 0.5)
    } else {
        (0.8, 0.0)
    };
    if top <= min_score
        || top - second <= min_gap
        || super::touches_anchored_phrase(original, picked.text, protected)
        || picked
            .words
            .is_some_and(|words| index.store.excludes_sentence(words, picked.text))
    {
        return None;
    }
    Some((rank, picked.text))
}

/// 只更新即时展示。后台依然保留原始比较基准，复核时可选回原词或新发现的整句。
pub(super) fn select(
    index: &SentenceIndex,
    prediction: &mut Prediction,
    choices: &mut [Candidate],
    protected: u64,
) {
    if choices.len() < 2 || prediction.text != choices[0].text {
        return;
    }
    let alternatives = choices[1..].iter().map(|c| Alternative {
        text: &c.text,
        prior: c.prior - choices[0].prior,
        words: c.unchecked.as_deref(),
    });
    if let Some((rank, text)) = choose(index, &prediction.text, protected, alternatives) {
        prediction.text.clear();
        prediction.text.push_str(text);
        prediction.distilled_homophone = true;
        choices[rank].previewed = true;
    }
}

pub(super) fn eligible(row: &WordItem, reading: &str, length: usize) -> bool {
    row.sentence_association
        && row.canonical_pinyin.as_str() == reading
        && row.word.chars().count() == length
        && row.corrected_from.is_empty()
        && !row.fuzzy
        && row.fixed_position == 0
}

/// 内存不足以启用语义线程时，借用已选中的完整词图与原句，既不申请任务也不再查一次字典。
pub(in crate::lattice::sentence) fn adopt(
    index: &SentenceIndex,
    prediction: &mut Prediction,
    head: &WordItem,
    tail: &[WordItem],
) {
    if !index.standalone_distill || !enabled() {
        prediction.text = head.word.to_string();
        return;
    }
    let length = prediction.text.chars().count();
    if !(6..=64).contains(&length)
        || !eligible(head, &prediction.pinyin, length)
        || index
            .store
            .excludes_sentence(&head.sentence_words, &head.word)
    {
        prediction.text = head.word.to_string();
        return;
    }
    let source = prediction.text.as_str();
    let compact = (head.word.as_str() != source && !tail.iter().any(|r| r.word.as_str() == source))
        .then_some(Alternative {
            text: source,
            prior: -6.,
            words: None,
        });
    let alternatives = tail
        .iter()
        .take(super::POOL - 1)
        .filter(|r| eligible(r, &prediction.pinyin, length))
        .map(|r| Alternative {
            text: &r.word,
            prior: r.weight as f32 / 1000. - head.weight as f32 / 1000.,
            words: Some(&r.sentence_words),
        })
        .chain(compact);
    let protected = super::phrase_mask64(&head.sentence_words);
    if let Some((_, text)) = choose(index, &head.word, protected, alternatives) {
        prediction.text = text.to_owned();
        prediction.distilled_homophone = true;
    } else {
        prediction.text = head.word.to_string();
    }
}

#[cfg(test)]
mod tests {
    use super::super::{ContextResult, SentenceIndex, SentenceSession};
    use crate::ordering::CandidateScorer;
    use std::ffi::OsStr;

    struct Prefer(&'static str);
    impl CandidateScorer for Prefer {
        fn context_length(&self) -> usize {
            96
        }
        fn log_probabilities(&mut self, _context: &str, candidates: &[&str]) -> Vec<f32> {
            candidates
                .iter()
                .map(|s| if *s == self.0 { 0. } else { -10. })
                .collect()
        }
    }

    fn local_index() -> SentenceIndex {
        let root = std::path::PathBuf::from(std::env::var_os("DICT_PATH").unwrap());
        let mut index = SentenceIndex::mapped(&root, &root.join("sentence.idx"))
            .unwrap()
            .with_history()
            .with_compact_caches()
            .with_structural_edits()
            .with_missing_letters();
        index
            .mount_collocations(&root.join("sentence.colloc"), true)
            .unwrap();
        index
            .with_phrases(&root.join("sentence.local"), true, true)
            .unwrap()
    }

    fn index() -> SentenceIndex {
        local_index()
            .with_neural_search()
            .with_lookahead()
            .with_streaming()
            .with_path_forecast()
    }

    fn enter<'a>(data: &'a SentenceIndex, raw: &str) -> SentenceSession<'a> {
        let mut session = SentenceSession::incremental(data);
        for key in raw.bytes() {
            assert!(session.push_buffered(key, None));
        }
        session.flush_buffered();
        session
    }

    #[test]
    #[ignore = "需设置 DICT_PATH 指向移动端词库"]
    fn distilled_preview_is_scored_in_the_early_batch_and_keeps_its_origin() {
        let data = index().with_mobile_recall();
        let enabled = std::env::var_os("RESPONSAY_NO_DISTILL").as_deref() != Some(OsStr::new("1"));
        let mut session = enter(&data, "nishuoyaobuyaozaigeitamaigedanga");
        let mut request = session.request().unwrap();
        request.deadline = None;
        let mut forecast = SentenceSession::contextual(&data);
        let target = "你说要不要再给他买个蛋糕";
        let mut early = Vec::new();
        let mut scorer = Prefer(target);
        forecast.forecast(&request, &mut scorer, |rows| {
            if early.is_empty() {
                early = rows;
            }
        });
        assert!(!early.is_empty());
        session.accept(&request.revision, early);
        assert!(session.push(b'o', None));
        assert!(session.advanced());
        let prediction = session.best().unwrap();
        assert_eq!(
            prediction.text,
            if enabled {
                target
            } else {
                "你说要不要在给他买个蛋糕"
            }
        );
        assert_eq!(prediction.distilled_homophone, enabled);
        assert!(session.take_job().is_none());
    }

    #[test]
    #[ignore = "需设置 DICT_PATH 指向移动端词库"]
    fn distilled_preview_requires_explicit_opt_in_without_a_worker() {
        use std::sync::Arc;
        let enabled = std::env::var_os("RESPONSAY_NO_DISTILL").as_deref() != Some(OsStr::new("1"));
        for standalone in [false, true] {
            let data = if standalone {
                local_index().with_mobile_distill()
            } else {
                local_index()
            };
            assert!(!data.neural && !data.mobile_recall);
            let mut session = SentenceSession::shared(Arc::new(data), None).unwrap();
            for (raw, original, better) in [
                (
                    "niyoukongyekeyikankan",
                    "你有空页可以看看",
                    "你有空也可以看看",
                ),
                (
                    "nishuoyaobuyaozaigeitamaigedangao",
                    "你说要不要在给他买个蛋糕",
                    "你说要不要再给他买个蛋糕",
                ),
                ("qingdakaijiankangma", "请打开健康码", "请打开健康码"),
                ("qingjianchaxingchengma", "请检查行程码", "请检查行程码"),
                ("woxiangheshui", "我想喝水", "我想喝水"),
            ] {
                for key in raw.bytes() {
                    assert!(session.push_buffered(key, None));
                }
                session.flush_buffered();
                let result = session.best().unwrap();
                assert_eq!(
                    result.text,
                    if standalone && enabled {
                        better
                    } else {
                        original
                    }
                );
                assert_eq!(
                    result.distilled_homophone,
                    standalone && enabled && original != better
                );
                assert!(session.take_job().is_none());
                session.clear();
                assert!(session.best().is_none());
            }
        }
    }

    #[test]
    #[ignore = "发布构建下使用 DICT_PATH 在同机配对计时，不在普通 CI 上断言速度"]
    fn mobile_first_candidate_replay() {
        use crate::{Command, RuntimePaths, SchemeSet, SchemeType, Session, SessionOptions};
        use std::{hint::black_box, path::PathBuf, time::Instant};

        let root = PathBuf::from(std::env::var_os("DICT_PATH").unwrap());
        let dir = tempfile::tempdir().unwrap();
        let mut options = SessionOptions::new(RuntimePaths {
            resources: root.clone(),
            dictionaries: root,
            user_data: dir.path().join("user"),
            cache: dir.path().join("cache"),
        });
        options.scheme = SchemeType::Quanpin;
        options.enabled_schemes = SchemeSet::of(&[SchemeType::Quanpin]);
        options.learning = false;
        options.personal_context = false;
        options.autocorrect_types = 15;
        options.first_page_rows = 24;
        options.english.mixed_candidates = true;
        options.english.minimum_prefix = 5;
        options.english.first_page_count = 1;
        options.sentence_alternatives = true;
        let mut base = Session::new(options).unwrap();
        let data = index().with_mobile_recall();
        let mut decoder = SentenceSession::incremental(&data);
        let mut candidates = Vec::new();
        let mut immediate = Vec::new();
        let mut reset = Vec::new();
        for round in 0..65 {
            for keys in [
                "niyoukongyekeyikankan",
                "nishuoyaobuyaozaigeitamaigedangao",
                "qingdakaijiankangma",
                "qingjianchaxingchengma",
                "qinggeiwosongyigeyanzhengma",
                "woxiangheshui",
            ] {
                for key in keys.bytes() {
                    black_box(base.character_with_defer(key, false, true));
                    assert!(decoder.push_buffered(key, None));
                    decoder.flush_buffered();
                    black_box(decoder.take_job());
                }
                let started = Instant::now();
                base.flush_deferred_candidates();
                let view = base.snapshot();
                let elapsed = started.elapsed();
                assert!(!view.candidates.is_empty());
                let first = decoder.best().unwrap().text.clone();
                let started = Instant::now();
                decoder.clear();
                let cleared = started.elapsed();
                base.command(Command::Cancel);
                base.reset_context();
                for key in keys.bytes() {
                    assert!(decoder.push_buffered(key, None));
                }
                let started = Instant::now();
                decoder.flush_buffered();
                let flushed = started.elapsed();
                assert_eq!(decoder.best().unwrap().text, first);
                decoder.clear();
                if round != 0 {
                    candidates.push(elapsed);
                    immediate.push(flushed);
                    reset.push(cleared);
                }
            }
        }
        for (label, mut samples) in [
            ("candidates", candidates),
            ("buffered_preview", immediate),
            ("per_key_clear", reset),
        ] {
            samples.sort_unstable();
            println!(
                "{label} n={} p50={:?} p95={:?}",
                samples.len(),
                samples[samples.len() / 2],
                samples[samples.len() * 95 / 100]
            );
        }
    }

    #[test]
    #[ignore = "需设置 DICT_PATH 指向移动端词库"]
    fn distilled_preview_keeps_the_original_reading_and_yields_to_current_semantics() {
        let mut data = index();
        let enabled = std::env::var_os("RESPONSAY_NO_DISTILL").as_deref() != Some(OsStr::new("1"));
        for mobile in [false, true] {
            if mobile {
                data = data.with_mobile_recall();
            }
            let active = mobile && enabled;
            for same in [true, false] {
                let mut session = enter(&data, "nishuoyaobuyaozaigeitamaigedangao");
                let mut job = session.take_job().unwrap();
                let p = session.best().unwrap();
                let old = "你说要不要在给他买个蛋糕";
                let new = "你说要不要再给他买个蛋糕";
                assert_eq!(p.text, if active { new } else { old });
                assert_eq!(p.distilled_homophone, active);
                assert_eq!(p.edits, 0);
                assert_eq!(p.pinyin, "ni'shuo'yao'bu'yao'zai'gei'ta'mai'ge'dan'gao");
                assert_eq!(job.choices[0].text, old);
                assert_eq!(
                    job.choices.iter().filter(|c| c.previewed).count(),
                    usize::from(active)
                );
                assert!(!job.alternatives().take(3).any(|s| s == new));
                job.prepare_current(Some(&data), None);
                assert_eq!(job.choices.len(), 3);
                assert_eq!(job.choices[0].text, old);
                assert_eq!(job.alternatives().any(|s| s == new), active);
                let winner = if same && active { new } else { old };
                let result = job
                    .score(&mut Prefer(if same { new } else { old }))
                    .unwrap();
                assert!(session.apply(result));
                let p = session.best().unwrap();
                assert_eq!(p.text, winner);
                assert_eq!(p.distilled_homophone, same && active);
                session.clear();
                assert!(session.best().is_none());
            }
        }
    }

    #[test]
    #[ignore = "需设置 DICT_PATH 指向移动端词库"]
    fn distilled_preview_preserves_long_lexical_words_before_background_scoring() {
        let data = index().with_mobile_recall();
        for (raw, word) in [
            ("qingdakaijiankangma", "请打开健康码"),
            ("qingzhanshixingchengma", "请展示行程码"),
            ("woyaoshenqingjiankangma", "我要申请健康码"),
            ("qingjianchaxingchengma", "请检查行程码"),
            ("xuyaochushijiankangma", "需要出示健康码"),
            ("tabuzhidaowodefangweima", "他不知道我的防伪码"),
            ("womenbuyaodonglaxiche", "我们不要东拉西扯"),
            (
                "zhegelvzhujianxuyaochongshuayibian",
                "这个铝铸件需要重刷一遍",
            ),
        ] {
            let session = enter(&data, raw);
            let p = session.best().unwrap();
            assert_eq!(p.text, word);
            assert!(!p.distilled_homophone);
        }
    }

    #[test]
    #[ignore = "需设置 DICT_PATH 指向移动端词库"]
    fn distilled_preview_does_not_survive_a_new_revision_or_change_short_phrases() {
        let plain = index();
        let baseline = enter(&plain, "qizhongkaoshi");
        let index = index().with_mobile_recall();
        let mut session = enter(&index, "niyoukongyekeyikankan");
        let job = session.take_job().unwrap();
        session.truncate_buffered(0);
        for key in b"qizhongkaoshi" {
            assert!(session.push_buffered(*key, None));
        }
        session.flush_buffered();
        assert!(!session.apply(ContextResult {
            confirmed: None,
            snapshot: None,
            revision: job.revision,
            winner: "你有空也可以看看".into(),
            confident: true
        }));
        let p = session.best().unwrap();
        // 判断原词是否可直接提交属于宿主。短段须保持词图的原始结果。
        assert_eq!(p, baseline.best().unwrap());
        assert_eq!(p.pinyin, "qi'zhong'kao'shi");
        assert_eq!(
            enter(&index, "woxiangheshui").best().unwrap().text,
            "我想喝水"
        );
        assert!(!p.distilled_homophone);
        assert!(!p.repaired_fragment);
    }
}

#[cfg(test)]
mod arbitration_tests {
    use super::super::{Candidate, ContextJob};
    use crate::lattice::sentence::tests::index;
    use std::sync::Arc;

    #[test]
    fn semantic_confirmation_needs_evidence_to_split_an_existing_term() {
        let old = "这个铝铸件需要重刷一遍";
        let mut alt = Candidate {
            text: "这个滤珠间需要冲刷一遍".into(),
            prior: 0.,
            bonus: 0.,
            synthetic: true,
            previewed: false,
            compact: false,
            unchecked: None,
        };
        let term = 0b11100;
        assert!(super::preserve_original(old, &alt, term, 2.2));
        assert!(!super::preserve_original(old, &alt, term, 2.6));
        alt.text = "这个铝铸件需要冲刷一边".into();
        alt.synthetic = false;
        assert!(super::preserve_original(old, &alt, term, 0.7));
        assert!(!super::preserve_original(old, &alt, term, 1.1));
        alt.text = "这个铝铸件需要冲刷一遍".into();
        assert!(!super::preserve_original(old, &alt, term, 0.7));
    }

    #[test]
    fn weak_semantics_cannot_promote_a_third_choice_or_carry_the_preview() {
        let data = index();
        let choices = ["我们在也不来了", "我们再也不来了", "我们载也不来了"]
            .into_iter()
            .enumerate()
            .map(|(i, text)| Candidate {
                bonus: 0.,
                text: text.into(),
                prior: 0.,
                synthetic: false,
                previewed: i == 1,
                compact: false,
                unchecked: None,
            })
            .collect();
        let mut job = ContextJob {
            capture: false,
            pairs: Vec::new(),
            evidence: Vec::new(),
            anchors: 0,
            protected: 0,
            literal: false,
            ends: 0,
            added: 0,
            check: None,
            expanded: false,
            revision: Arc::new(()),
            preceding: Arc::from(""),
            choices,
            store: data.store.clone(),
            bigram: data.bigram.clone(),
            pinyin: String::new(),
        };
        // 微弱分歧沿用即时结果；明确优势、第三条独立胜出和被截断的候选都尊重后台选择。
        assert_eq!(job.choose(&[0., -0.1, 0.], 7, 0.), (1, false));
        assert_eq!(job.choose(&[0., -0.4, 0.], 7, 0.), (0, false));
        assert_eq!(job.choose(&[0., -0.1, 0.3], 7, 0.), (2, true));
        job.choices.remove(1);
        assert_eq!(job.choose(&[0., -0.1], 7, 0.), (0, false));
    }
}
