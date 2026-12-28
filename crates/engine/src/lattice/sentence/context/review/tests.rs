use super::{budget, fits, ContextJob, LocalRecall, SentenceIndex};
use crate::lattice::sentence::SentenceSession;
use std::time::{Duration, Instant};

#[test]
fn capacity_counts_only_distinct_prefixes_without_final_characters() {
    let first = "你".repeat(192);
    let second = format!("{}他", "你".repeat(191));
    let over = format!("{}你", "你".repeat(192));
    assert!(fits([first.as_str(), second.as_str()].into_iter(), ""));
    assert!(!fits([over.as_str()].into_iter(), ""));
    assert!(!fits([first.as_str(), second.as_str()].into_iter(), "甲"));
    let short = "开".repeat(128);
    assert!(fits([short.as_str()].into_iter(), &"他".repeat(100)));
    assert!(!fits(
        [short.as_str(), "他吧"].into_iter(),
        &"他".repeat(64)
    ));
    assert!(fits(
        ["你们", "他们", "你们好吗", "他们好吗", "你"].into_iter(),
        "问题"
    ));
}

#[test]
fn a_rejected_pronoun_must_not_affect_later_rows_or_other_positions() {
    for a in ['他', '她', '它'] {
        for b in ['他', '她', '它'] {
            let mut positions = super::References::default();
            assert!(positions.admit("昨天塔又倒了"));
            assert!(positions.admit(&format!("昨天{a}回家离")));
            assert_eq!(positions.admit(&format!("昨天{b}回家里")), a == b);
        }
    }
    let mut positions = super::References::default();
    assert!(positions.admit("我推了她一下"));
    assert!(!positions.admit("他推了它一下"));
    assert!(positions.admit("她推了她一下"));
}

#[test]
fn beam_expansion_rechecks_pronouns_when_the_head_is_not_a_pronoun() {
    let data = crate::lattice::sentence::tests::index();
    let mut session = SentenceSession::contextual(&data);
    for &key in b"woshilai" {
        assert!(session.push(key, None));
    }
    let mut job = session.take_job().unwrap();
    let mut row = job.choices[0].clone();
    row.compact = false;
    row.previewed = false;
    let candidate = |text: &str| {
        let mut c = row.clone();
        c.text = text.into();
        c
    };
    job.choices = vec![candidate("这是塔的书"), candidate("这是他的书")];
    job.restore_review(vec![candidate("这是她的书"), candidate("这是他的树")]);
    assert_eq!(job.added, 1);
    assert_eq!(job.take_review()[0].text, "这是他的树");
    job.choices.push(candidate("这是她的书"));
    job.restore_review(vec![candidate("这是他的树")]);
    assert_eq!(job.added, 0);
}

#[test]
fn a_second_lookup_needs_headroom_and_explicit_opt_in() {
    use LocalRecall::{Adaptive, Single};
    for mode in [Single, Adaptive] {
        assert_eq!(budget(mode, Duration::ZERO), 0);
        assert_eq!(budget(mode, Duration::from_millis(2)), 0);
        assert_eq!(budget(mode, Duration::from_millis(3)), 1);
        assert_eq!(budget(mode, Duration::from_micros(11999)), 1);
    }
    assert_eq!(budget(Adaptive, Duration::from_millis(12)), 2);
    assert_eq!(budget(Single, Duration::MAX), 1);
}

#[test]
fn reattaching_review_preserves_the_complete_beam_scores_without_duplicates() {
    let data = crate::lattice::sentence::tests::index();
    let mut session = SentenceSession::contextual(&data);
    for &key in b"woshilai" {
        assert!(session.push(key, None));
    }
    let mut job = session.take_job().unwrap();
    let mut old = job.choices[0].clone();
    old.text = "我明天再来".into();
    let mut new = old.clone();
    new.text = "我明天在来".into();
    job.choices.push(old.clone());
    job.choices.push(new.clone());
    job.added = 2;
    let pending = job.take_review();
    assert_eq!(job.added, 0);
    // 完整束已经接纳第一条候选，其独立分数和原名次都应保留。
    old.prior = 5.;
    job.choices.push(old);
    job.restore_review(pending);
    assert_eq!(job.added, 1);
    assert_eq!(job.choices.last().unwrap().text, new.text);
    assert_eq!(
        job.choices
            .iter()
            .filter(|c| c.text == "我明天再来")
            .count(),
        1
    );
    assert_eq!(job.choices[job.choices.len() - 2].prior, 5.);
}

fn real_index() -> SentenceIndex {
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
        .with_neural_search()
        .with_lookahead()
        .with_streaming()
        .with_path_forecast()
        .with_mobile_recall()
        .with_mobile_distill()
}
fn job(data: &SentenceIndex, raw: &str) -> ContextJob {
    let mut session = SentenceSession::incremental(data);
    for key in raw.bytes() {
        assert!(session.push_buffered(key, None));
    }
    session.flush_buffered();
    session.take_job().unwrap()
}
fn choices(data: &SentenceIndex, raw: &str, deadline: Option<Instant>) -> Vec<String> {
    let mut item = job(data, raw);
    item.prepare_current(Some(data), deadline);
    item.alternatives().map(str::to_owned).collect()
}

#[test]
#[ignore = "需设置 DICT_PATH 指向移动端词库，另以 RESPONSAY_NO_LOCAL_RECALL=1 复核"]
fn current_keeps_existing_rows_and_the_second_position_can_help() {
    let mut data = real_index();
    let raw = "jinkoushipinzaijihaohuojia";
    let original = choices(&data, raw, None);
    assert_eq!(original[0], "进口食品在记号货架");
    assert!(!original.iter().any(|s| s == "进口食品在几号货架"));
    data = data.with_local_recall(LocalRecall::Single);
    let single = choices(&data, raw, None);
    data = data.with_local_recall(LocalRecall::Adaptive);
    let both = choices(&data, raw, None);
    assert_eq!(choices(&data, raw, Some(Instant::now())), original);
    if std::env::var_os("RESPONSAY_NO_LOCAL_RECALL").as_deref() == Some("1".as_ref())
        || !super::super::preview::enabled()
    {
        assert_eq!(single, original);
        assert_eq!(both, original);
    } else {
        assert!(single.starts_with(&original));
        assert!(both.starts_with(&single));
        assert_eq!(single.len(), original.len() + 1);
        assert_eq!(both.len(), single.len() + 1);
        assert_eq!(both.last().unwrap(), "进口食品在几号货架");
    }
    for literal in [true, false] {
        let mut blocked = job(&data, raw);
        blocked.literal = literal;
        if literal {
            blocked.protected = u64::MAX;
        }
        blocked.prepare_current(Some(&data), None);
        assert_eq!(blocked.alternatives().collect::<Vec<_>>(), original);
    }
}

#[test]
#[ignore = "需设置 DICT_PATH 指向移动端词库"]
fn local_review_has_no_authority_after_edit_or_cancel() {
    let index = real_index().with_local_recall(LocalRecall::Adaptive);
    let mut session = SentenceSession::incremental(&index);
    for &key in b"jinkoushipinzaijihaohuojia" {
        assert!(session.push_buffered(key, None));
    }
    session.flush_buffered();
    let mut old = session.take_job().unwrap();
    old.prepare_current(Some(&index), None);
    struct Agree;
    impl crate::ordering::CandidateScorer for Agree {
        fn context_length(&self) -> usize {
            64
        }
        fn log_probabilities(&mut self, _: &str, rows: &[&str]) -> Vec<f32> {
            rows.iter()
                .map(|&s| {
                    if s == "进口食品在几号货架" {
                        0.
                    } else {
                        -10.
                    }
                })
                .collect()
        }
    }
    let result = old.score(&mut Agree).unwrap();
    session.truncate_buffered(0);
    assert!(!result.current());
    assert!(!session.apply(result));
    session.clear();
    assert!(session.best().is_none());
}

#[test]
#[ignore = "需设置 DICT_PATH 指向移动端词库"]
fn shared_windows_equal_two_independently_scored_directions() {
    let data = real_index();
    let table = data.phrase_table().unwrap();
    for (a, b) in [
        ("我们明天在见", "我们明天再见"),
        ("汽车停在门口等我", "气车停在门口等我"),
        ("我想去十三陵", "我想去十三零"),
        ("进口食品在几号货架", "进口食品在记号货架"),
        ("给我查下银行账号", "给我查下银行张好"),
    ] {
        let (start, end, x) = table.comparison(data.colloc.as_ref(), a, b).unwrap();
        assert!((1..=2).contains(&(end - start)));
        assert_eq!(x[0], table.preference(&data, a, b, -2., 2).unwrap());
        assert_eq!(x[1], table.preference(&data, b, a, -2., 2).unwrap());
        let (i, j, rev) = table.comparison(data.colloc.as_ref(), b, a).unwrap();
        assert_eq!((start, end), (i, j));
        for k in 3..10 {
            assert_eq!(x[k], -rev[k]);
        }
        assert_eq!(x[10], -rev[11]);
        assert_eq!(x[11], -rev[10]);
    }
    for (a, b) in [
        ("我们明天在见", "我们明天在见"),
        ("我们明天在见", "我明天再见"),
        ("我们明天在见", "卧们明天再见"),
        ("我在等他下班", "我在等她下班"),
        ("你看我的编号", "你看我的A号"),
    ] {
        assert!(table.comparison(data.colloc.as_ref(), a, b).is_none());
    }
}

#[test]
fn additional_forecasts_must_have_time_remaining() {
    assert!(!super::another_reading(None, None));
    assert!(!super::another_reading(Some(LocalRecall::Single), None));
    assert!(!super::another_reading(
        Some(LocalRecall::Adaptive),
        Some(Instant::now())
    ));
    assert!(super::another_reading(Some(LocalRecall::Adaptive), None));
}

#[test]
fn full_preview_tree_drops_only_extra_candidates_before_retrying() {
    use super::super::tests::example_plan;
    use crate::lattice::sentence::tests::{ahead_session, index};
    use crate::ordering::CandidateScorer;

    struct Limited {
        capacity: usize,
        calls: Vec<(String, Vec<String>)>,
    }

    impl CandidateScorer for Limited {
        fn context_length(&self) -> usize {
            80
        }
        fn log_probabilities(&mut self, _: &str, _: &[&str]) -> Vec<f32> {
            panic!("抢先评分不能压缩或重建正式评分树")
        }
        fn preview_log_probabilities(&mut self, context: &str, candidates: &[&str]) -> Vec<f32> {
            self.calls.push((
                context.to_owned(),
                candidates.iter().map(|s| s.to_string()).collect(),
            ));
            if candidates.len() > self.capacity {
                return Vec::new();
            }
            vec![0.; candidates.len()]
        }
    }

    let data = index()
        .with_history()
        .with_streaming()
        .with_single_key_priority();
    let mut s = ahead_session(&data);
    let mut request = s.request().unwrap();
    request.deadline = None;
    request.preceding = "今天".into();
    let boundary = request.alternatives()[0].1.clone();
    let mut plans = [
        example_plan(&data, &boundary, "woshinungyianlai"),
        example_plan(&data, &boundary, "woshimingtianwo"),
        example_plan(&data, &boundary, "laiwoshilai"),
    ];
    let mut model = Limited {
        capacity: 2,
        calls: Vec::new(),
    };
    for (i, p) in plans.iter_mut().take(2).enumerate() {
        let mut extra = p.job.choices[0].clone();
        extra.text = if i == 0 {
            "我试明天来"
        } else {
            "我是明天我"
        }
        .into();
        extra.bonus = 8.;
        p.job.choices.push(extra);
        p.job.added = 1;
    }
    let (first, rest) = plans.split_at(2);
    let rows = SentenceSession::rank_group(first, &request, &mut model, 1, rest);
    assert_eq!(rows.len(), 2);
    assert_eq!(model.calls.len(), 2);
    assert_eq!(model.calls[0].0, model.calls[1].0);
    assert_eq!(model.calls[0].1.len(), 4);
    assert_eq!(model.calls[1].1.len(), 2);
    for (i, f) in rows.iter().enumerate() {
        let original = &plans[i].job.choices[0].text;
        assert_eq!(&f.winner, original);
        assert_eq!(
            f.snapshot.as_ref().unwrap().texts.as_ref(),
            std::slice::from_ref(original)
        );
        assert_eq!(&model.calls[1].1[i], original);
        assert_eq!(f.early, i == 1);
    }
    // 重试不改计划。下一批有空间时仍然能给新增行打分。
    model.capacity = 4;
    let larger = SentenceSession::rank_group(first, &request, &mut model, 2, rest);
    assert_eq!(larger.len(), 2);
    assert_eq!(larger[1].winner, plans[1].job.choices[1].text);
    assert_eq!(model.calls.len(), 3);
    // 即使完全放不下，也只重试一次。已撤销的请求不再进入模型。
    model.capacity = 0;
    assert!(SentenceSession::rank_group(first, &request, &mut model, 2, rest).is_empty());
    assert_eq!(model.calls.len(), 5);
    s.set_context("明天");
    assert!(SentenceSession::rank_group(first, &request, &mut model, 2, rest).is_empty());
    assert_eq!(model.calls.len(), 5);
}

#[test]
#[ignore = "需设置 DICT_PATH 指向移动端词库"]
fn extra_rows_must_not_reinterpret_a_personal_pronoun() {
    for mode in [LocalRecall::Single, LocalRecall::Adaptive] {
        let data = real_index();
        let raw = "tachuxianzaijiankonglile";
        let mut task = job(&data, raw);
        // 第七项同时修复了方位词「里」并把同位的「他」换成了「它」。
        // 先隔离词图补入这一条路径，不依赖原有候选是否也包含别的代词。
        assert_eq!(task.choices[0].text, "他出现在监控离了");
        assert!(task
            .choices
            .iter()
            .skip(6)
            .any(|c| c.compact && c.text == "它出现在监控里了"));
        let old = choices(&data, raw, None);
        let another = "tamenzhijianyouzhehenqiangdeganqinglianxi";
        let divergent = "tapianlelaopopodeqian";
        let baseline = choices(&data, divergent, None);
        let previous = choices(&data, another, None);
        let data = data.with_local_recall(mode);
        task.choices.retain(|c| !c.text.starts_with('她'));
        let mut filler = task.choices[0].clone();
        filler.text = "他出现在监控利了".into();
        filler.compact = false;
        task.choices.insert(1, filler);
        task.prepare_current(Some(&data), None);
        assert!(!task.alternatives().any(|s| s == "它出现在监控里了"));
        // 若原入围行已经对指代存在分歧，增减同批行可能影响原分数，保持整批不变。
        assert_eq!(choices(&data, raw, None), old);
        assert_eq!(choices(&data, another, None), previous);
        assert_eq!(choices(&data, divergent, None), baseline);
        let rows = choices(&data, "woxiexiatadedianhuahaomale", None);
        assert!(rows.iter().any(|row| row.contains("他的电话")));
        assert!(!rows.iter().any(|row| row.contains("她的电话")));
    }
}

#[test]
fn review_guard_counts_characters_even_when_a_glyph_needs_two_utf16_units() {
    let mut references = super::References::default();
    assert!(references.admit("𠮷他的书今天送来"));
    assert!(!references.admit("吉她的书今天送来"));
    assert!(references.admit("吉他的书今天送来"));
    for i in 0..64 {
        let mut seen = super::References::default();
        let head = "𠮷".repeat(i);
        assert!(seen.admit(&format!("{head}它")));
        assert!(!seen.admit(&format!("{head}她")));
        assert!(seen.admit(&format!("{head}它")));
    }
    assert!(!references.admit(&format!("{}他", "一".repeat(64))));
}

#[test]
fn review_guard_respects_disagreements_in_another_reading_of_the_same_batch() {
    use super::super::tests::example_plan;
    use crate::lattice::sentence::tests::{ahead_session, index};
    use crate::ordering::CandidateScorer;
    #[derive(Default)]
    struct Capture(Vec<String>);
    impl CandidateScorer for Capture {
        fn context_length(&self) -> usize {
            80
        }
        fn log_probabilities(&mut self, _: &str, rows: &[&str]) -> Vec<f32> {
            self.0 = rows.iter().map(|s| s.to_string()).collect();
            vec![0.; rows.len()]
        }
    }

    let data = index().with_history().with_streaming();
    let mut session = ahead_session(&data);
    let mut request = session.request().unwrap();
    request.deadline = None;
    let boundary = request.alternatives()[0].1.clone();
    let mut plans = [
        example_plan(&data, &boundary, "woshinungyianlai"),
        example_plan(&data, &boundary, "woshimingtianwo"),
    ];
    let mut model = Capture::default();
    for (p, words) in plans
        .iter_mut()
        .zip([["他明天回来", "她明天回来"], ["我明天再来", "我明天在来"]])
    {
        p.job.choices[0].text = words[0].into();
        let mut extra = p.job.choices[0].clone();
        extra.text = words[1].into();
        p.job.choices.push(extra);
    }
    plans[1].job.added = 1;
    for _ in 0..2 {
        assert_eq!(
            SentenceSession::rank_group(&plans, &request, &mut model, 2, &[]).len(),
            2
        );
        assert_eq!(model.0.len(), 3);
        assert!(!model.0.iter().any(|s| s == "我明天在来"));
        plans.reverse();
    }
    // 其他读音自身没有分歧时，不应因为某一行含人称而误关补查。
    plans[0].job.choices[1].text = "他明天会来".into();
    assert_eq!(
        SentenceSession::rank_group(&plans, &request, &mut model, 2, &[]).len(),
        2
    );
    assert_eq!(model.0.len(), 4);
}

#[test]
#[ignore = "需设置 DICT_PATH 指向移动端词库"]
fn review_guard_remembers_an_early_reference_after_its_row_is_restored() {
    let data = real_index().with_local_recall(LocalRecall::Adaptive);
    if std::env::var_os("RESPONSAY_NO_LOCAL_RECALL").as_deref() == Some("1".as_ref())
        || !super::super::preview::enabled()
    {
        return;
    }
    for preview in [false, true] {
        for (later, agrees) in [("她的相机放在几号架", true), ("他的相机放在几号架", false)]
        {
            let mut task = job(&data, "jinkoushipinzaijihaohuojia");
            let template = task.choices[0].clone();
            let candidate = |text: &str| {
                let mut c = template.clone();
                c.text = text.into();
                c.compact = false;
                c.previewed = false;
                c
            };
            task.pinyin = "ta'de'xiang'ji'fang'zai'ji'hao'jia".into();
            task.choices = [
                "塔的相机放在几号架",
                "塔的相机放在记号架",
                "塔的相机放再几号架",
                "她的相机放在几号架",
            ]
            .map(candidate)
            .to_vec();
            task.choices[3].previewed = preview;
            task.choices[3].compact = !preview;
            task.protected = 0;
            task.anchors = 0;
            let displaced = task.prepare_with_limit(true, true, Some(&data), None);
            assert_eq!(displaced.is_some(), preview);
            assert!(task.check.is_some());
            if let Some((i, original)) = displaced {
                task.choices[i] = original;
            }
            let mut pending = task.take_review();
            pending.push(candidate("塔的相机放在几号加"));
            task.choices.push(candidate(later));
            let original = task.choices.len();
            task.restore_review(pending);
            assert_eq!(task.check.is_some(), agrees);
            assert_eq!(task.added > 0, agrees);
            assert_eq!(task.choices.len(), original + task.added);
        }
    }
}
