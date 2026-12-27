use super::*;
use crate::lattice::ngram::tests::{pair_table, triple_table};

pub(super) fn index() -> SentenceIndex {
    fixture(&tempfile::tempdir().unwrap())
}
fn fixture(dir: &tempfile::TempDir) -> SentenceIndex {
    crate::dictionary::mmap_tests::rows_fixture(
        dir.path(),
        &[
            ("wo", "我", 300_000),
            ("ming'tian", "明天", 200_000),
            ("lai", "来", 100_000),
            ("shi", "市", 500_000),
            ("shi", "试", 300_000),
        ],
    );
    pair_table(dir.path(), BIGRAM_TABLE, &[("我", "明天", 1.)]);
    triple_table(dir.path(), TRIGRAM_TABLE, &[("我", "试", "来", 2.)]);
    SentenceIndex::load(dir.path()).unwrap()
}

fn input<'a>(index: &'a SentenceIndex, raw: &str) -> SentenceDecoder<'a> {
    let mut decoder = SentenceDecoder::new(index);
    for b in raw.bytes() {
        assert!(decoder.push(b, None));
    }
    decoder
}

#[test]
fn a_whole_literal_word_protects_its_reading_even_if_split_scores_higher() {
    let dir = tempfile::tempdir().unwrap();
    crate::dictionary::mmap_tests::rows_fixture(
        dir.path(),
        &[
            ("fa'xi", "法系", 10_000),
            ("fa", "法", 15_000_000),
            ("xi", "系", 15_000_000),
            ("da'zi", "打字", 1_000_000_000),
        ],
    );
    pair_table(dir.path(), BIGRAM_TABLE, &[(SENTENCE_START, "打字", 4.)]);
    triple_table(dir.path(), TRIGRAM_TABLE, &[]);
    let index = SentenceIndex::load(dir.path()).unwrap().with_history();
    let decoder = input(&index, "faxi");
    assert_ne!(decoder.columns.last().unwrap()[0][0].start, 0);
    let picked = decoder.best().unwrap();
    assert_eq!((picked.text.as_str(), picked.edits), ("法系", 0));
}

#[test]
fn recover_two_missing_letters_and_one_neighbor_in_the_same_word() {
    let dir = tempfile::tempdir().unwrap();
    let index = fixture(&dir)
        .with_history()
        .with_structural_edits()
        .with_missing_letters();
    for raw in ["wonngtinlai", "womingsnlai", "woingyialai", "womingimlai"] {
        let decoder = input(&index, raw);
        let picked = decoder.best().unwrap_or_else(|| panic!("{raw}"));
        assert_eq!(
            (picked.text.as_str(), picked.edits),
            ("我明天来", 3),
            "{raw}"
        );
    }
}

#[test]
fn queued_keys_keep_exact_touches_without_publishing_stale_candidates() {
    let dir = tempfile::tempdir().unwrap();
    let index = fixture(&dir)
        .with_history()
        .with_structural_edits()
        .with_missing_letters();
    let mut batched = SentenceSession::new(&index);
    let mut ordinary = SentenceSession::new(&index);
    for (i, b) in b"wonungyianlai".iter().copied().enumerate() {
        let touch = KeyTouch {
            dx: (i as i8 % 3 - 1) * 8,
            dy: 0,
            copy: 0,
        };
        assert!(ordinary.push(b, Some(touch)) && batched.push_buffered(b, Some(touch)));
        assert!(batched.best().is_none());
        assert_eq!(batched.decoder.keys[i].dx, touch.dx);
    }
    batched.flush_buffered();
    assert_eq!(batched.best(), ordinary.best());
    batched.truncate_buffered(2);
    assert!(batched.best().is_none());
    assert_eq!(batched.raw(), "wo");
    for b in b"mingtianlai" {
        assert!(batched.push(*b, None));
    }
    assert_eq!(batched.best().unwrap().text, "我明天来");
}

#[test]
fn mapped_index_matches_every_prefix_and_rejects_corrupt_or_stale_files() {
    use sha2::{Digest, Sha256};
    use std::fs;
    let dir = tempfile::tempdir().unwrap();
    let built = fixture(&dir)
        .with_history()
        .with_structural_edits()
        .with_missing_letters();
    let output = dir.path().join("sentence.idx");
    SentenceIndex::compile(dir.path(), &output).unwrap();
    let mapped = SentenceIndex::mapped(dir.path(), &output)
        .unwrap()
        .with_history()
        .with_structural_edits();
    for raw in [
        "womingtianlai",
        "wonungyianlai",
        "womgtinlai",
        "womngtnlai",
        "womignitanlai",
        "woshilai",
    ] {
        let mut a = SentenceDecoder::new(&built);
        let mut b = SentenceDecoder::new(&mapped);
        for key in raw.bytes() {
            assert_eq!(a.push(key, None), b.push(key, None));
            assert_eq!(a.columns.last(), b.columns.last());
            assert_eq!(a.best(), b.best());
        }
        assert!(b.pop());
        assert!(a.pop());
        assert_eq!(a.best(), b.best());
    }
    let original = fs::read(&output).unwrap();
    // 主词表相同而二元搭配发生变化，也不能复用旧词编号分数。
    let other = tempfile::tempdir().unwrap();
    let other_index = fixture(&other);
    assert_eq!(
        other_index.store.sentence_fingerprint(),
        mapped.store.sentence_fingerprint()
    );
    assert!(SentenceIndex::mapped(other.path(), &output).is_some());
    let stamp = mapped.bigram.sentence_fingerprint();
    let position = original
        .windows(stamp.len())
        .position(|b| b == stamp)
        .unwrap();
    let mut stale = original.clone();
    stale[position] ^= 1;
    let end = stale.len() - 32;
    let check = Sha256::digest(&stale[..end]);
    stale[end..].copy_from_slice(&check);
    let stale_path = dir.path().join("stale.idx");
    fs::write(&stale_path, stale).unwrap();
    assert!(SentenceIndex::mapped(dir.path(), &stale_path).is_none());
    let bad = dir.path().join("bad.idx");
    let reject = |bytes: &[u8]| {
        fs::write(&bad, bytes).unwrap();
        assert!(SentenceIndex::mapped(dir.path(), &bad).is_none());
    };
    reject(&original[..20]);
    reject(&original[..original.len() - 1]);
    let end = original.len() - 32;
    let mut damaged = original.clone();
    damaged[end - 1] ^= 1;
    reject(&damaged);
    // 摘要自洽的旧代词库、越界节、循环子节点也不能挂载。
    for range in [
        8..40,
        40..44,
        48..52,
        position + 32..position + 64,
        end - 4..end,
    ] {
        let mut v = original.clone();
        v[range].fill(0xff);
        let digest = Sha256::digest(&v[..end]);
        v[end..].copy_from_slice(&digest);
        reject(&v);
    }
    SentenceIndex::compile(dir.path(), &output).unwrap();
    assert_eq!(
        input(&mapped, "womingtianlai").best().unwrap().text,
        "我明天来"
    );
}

#[test]
fn valid_rare_readings_need_support_in_more_than_one_syllable() {
    let data = index();
    for (raw, valid) in [
        ("kanhuidianying", true),
        ("kanguodianying", true),
        ("shifaxideyanbian", true),
        ("zhengao", true),
        ("zhongwen", true),
        ("m", false),
        ("ng", false),
        ("hm", false),
        ("n", false),
        ("hng", false),
        ("fsxi", false),
        ("wenhuazz", false),
    ] {
        let d = input(&data, raw);
        assert_eq!(d.intact_reading(raw.len()), valid, "{raw}");
    }
    for (raw, multi) in [
        ("wonungtianlai", false),
        ("woningyianlai", true),
        ("wonungyianlai", true),
        ("womingtianlai", false),
    ] {
        let d = input(&data, raw);
        let p = d.best().unwrap();
        assert_eq!(p.text, "我明天来", "{raw}");
        assert_eq!(
            d.touches_two_syllables(&d.columns[raw.len()][p.edits][0]),
            multi,
            "{raw}"
        );
    }
    let gaps_data = index().with_structural_edits().with_missing_letters();
    for (raw, multi) in [
        ("womitianlai", false),
        ("womugtianlai", false),
        ("womigtialai", true),
        ("womigtuanlai", true),
    ] {
        let d = input(&gaps_data, raw);
        let p = d.best().unwrap();
        assert_eq!(p.text, "我明天来", "{raw}");
        assert_eq!(
            d.touches_two_syllables(&d.columns[raw.len()][p.edits][0]),
            multi,
            "{raw}"
        );
    }
}

#[test]
fn three_changes_in_one_word_survive_across_syllables() {
    let data = index();
    let d = input(&data, "wonungyianlai");
    let p = d.best().unwrap();
    assert_eq!(p.text, "我明天来");
    assert_eq!(p.pinyin, "wo'ming'tian'lai");
    assert_eq!(
        p.changes,
        [
            Change::Replace(2, b'm'),
            Change::Replace(3, b'i'),
            Change::Replace(6, b't')
        ]
    );
    assert_eq!(p.edits, 3);
    assert_eq!(d.raw(), "wonungyianlai");
    let mixed = input(&data, "wonmgtianlai").best().unwrap();
    assert_eq!(mixed.text, "我明天来");
    assert_eq!(mixed.edits, 3);
    assert!(mixed.changes.contains(&Change::Insert(3, b'i')));
}

#[test]
fn a_new_word_does_not_reset_the_budget() {
    let data = index();
    let d = input(&data, "wimingyianlsi");
    assert_eq!(d.best().unwrap().edits, 3);
    let fourth = input(&data, "winingyianlsi");
    assert!(fourth.best().is_none_or(|p| p.text != "我明天来"));
}

#[test]
fn swap_repeat_and_pop_preserve_the_original_positions() {
    let data = index();
    let mut d = input(&data, "woomintgianlai");
    let p = d.best().unwrap();
    assert_eq!(p.text, "我明天来");
    assert_eq!(p.edits, 2);
    assert!(p.changes.contains(&Change::Swap(6)));
    while d.pop() {
        let fresh = input(&data, &d.raw());
        assert_eq!(d.best(), fresh.best());
    }
    assert!(!d.push(b'1', None));
    assert!(d.raw().is_empty());
    assert!(d.best().is_none());
}

#[test]
fn following_word_can_change_the_previous_homophone() {
    let data = index();
    let mut d = input(&data, "woshi");
    assert_eq!(d.best().unwrap().text, "我市");
    for b in b"lai" {
        assert!(d.push(*b, None));
    }
    assert_eq!(d.best().unwrap().text, "我试来");
}

#[test]
fn more_than_sixty_four_keys_stay_in_one_composition() {
    let data = index();
    let mut d = input(&data, &"wo".repeat(MAX_KEYS / 2));
    assert!(!d.push(b'w', None));
    assert_eq!(d.best().unwrap().text, "我".repeat(MAX_KEYS / 2));
    assert_eq!(d.raw().len(), MAX_KEYS);
}

#[test]
fn session_keeps_the_snapshot_and_raw_keys_until_cleared() {
    let dir = tempfile::tempdir().unwrap();
    let data = fixture(&dir);
    let mut session = SentenceSession::new(&data);
    for b in b"wonungyianlai" {
        assert!(session.push(*b, None));
    }
    let p = session.best().unwrap();
    assert_eq!(p.edits, 3);
    assert_eq!(p.text, "我明天来");
    assert_eq!(session.raw(), "wonungyianlai");
    session.clear();
    assert!(session.best().is_none());
    assert!(session.raw().is_empty());
    for b in b"womingtianlai" {
        assert!(session.push(*b, None));
    }
    assert_eq!(session.best().unwrap().edits, 0);
    assert!(session.pop());
    assert_eq!(session.raw(), "womingtianla");
}

use crate::ordering::CandidateScorer;

#[test]
fn blocked_semantic_leaders_do_not_eliminate_all_allowed_homophones() {
    struct BlockedFirst;
    impl CandidateScorer for BlockedFirst {
        fn context_length(&self) -> usize {
            96
        }
        fn log_probabilities(&mut self, _: &str, texts: &[&str]) -> Vec<f32> {
            texts
                .iter()
                .map(|t| if t.ends_with("鸡巴") { 0. } else { -2. })
                .collect()
        }
    }
    let dir = tempfile::tempdir().unwrap();
    crate::dictionary::mmap_tests::rows_fixture(
        dir.path(),
        &[
            ("wo", "我", 100_000),
            ("shi", "试", 100_000),
            ("shi", "是", 150_000),
            ("ji", "几", 200_000),
            ("ji", "鸡", 100_000),
            ("ba", "把", 200_000),
            ("ba", "巴", 100_000),
        ],
    );
    pair_table(dir.path(), BIGRAM_TABLE, &[]);
    triple_table(dir.path(), TRIGRAM_TABLE, &[]);
    let data = SentenceIndex::load(dir.path())
        .unwrap()
        .with_neural_search()
        .with_lookahead();
    let mut beam = semantic::SemanticBeam::default();
    let choices = beam.search(&data, "wo'shi'ji'ba", "", &mut BlockedFirst, || true);
    assert!(!choices.iter().any(|s| s.ends_with("鸡巴")));
    assert!(choices.iter().any(|s| s == "我试几把"));
}

struct Prefer {
    target: &'static str,
    context: &'static str,
}

impl CandidateScorer for Prefer {
    fn context_length(&self) -> usize {
        96
    }
    fn log_probabilities(&mut self, context: &str, candidates: &[&str]) -> Vec<f32> {
        assert_eq!(context, self.context);
        candidates
            .iter()
            .map(|text| if *text == self.target { 0. } else { -10. })
            .collect()
    }
}

fn contest<'a>(data: &'a SentenceIndex) -> SentenceSession<'a> {
    let mut session = SentenceSession::contextual(data);
    for b in b"woshilai" {
        assert!(session.push(*b, None));
    }
    session
}

#[test]
fn context_can_only_select_a_full_sentence_of_the_same_reading() {
    let dir = tempfile::tempdir().unwrap();
    let data = fixture(&dir);
    let mut session = contest(&data);
    session.set_context("前文");
    let reading = session.best().unwrap().pinyin.clone();
    let job = session.take_job().unwrap();
    assert!(job.alternatives().any(|s| s == "我试来"));
    assert!(job.alternatives().any(|s| s == "我市来"));
    let result = job
        .score(&mut Prefer {
            target: "我市来",
            context: "前文",
        })
        .unwrap();
    assert!(session.apply(result));
    assert_eq!(session.best().unwrap().text, "我市来");
    assert_eq!(session.best().unwrap().pinyin, reading);
    assert_eq!(session.raw(), "woshilai");
}

#[test]
fn same_text_is_not_a_revision_after_edit_reset_or_context_change() {
    let dir = tempfile::tempdir().unwrap();
    let data = fixture(&dir);
    let mut session = contest(&data);
    let mut scorer = Prefer {
        target: "我试来",
        context: "",
    };
    let job = session.take_job().unwrap();
    session.pop();
    session.push(b'i', None);
    assert!(!session.apply(job.score(&mut scorer).unwrap()));
    let job = session.take_job().unwrap();
    session.set_context("另一句");
    assert!(!session.apply(job.score(&mut scorer).unwrap()));
    let job = session.take_job().unwrap();
    session.clear();
    for b in b"woshilai" {
        session.push(*b, None);
    }
    scorer.context = "另一句";
    assert!(!session.apply(job.score(&mut scorer).unwrap()));
    let other = contest(&data).take_job().unwrap();
    scorer.context = "";
    assert!(!session.apply(other.score(&mut scorer).unwrap()));
}

#[test]
fn bad_scores_leave_the_snapshot_and_alignment_untouched() {
    struct Broken;
    impl CandidateScorer for Broken {
        fn context_length(&self) -> usize {
            64
        }
        fn log_probabilities(&mut self, _: &str, words: &[&str]) -> Vec<f32> {
            vec![f32::NAN; words.len()]
        }
    }
    let dir = tempfile::tempdir().unwrap();
    let data = fixture(&dir);
    let mut session = contest(&data);
    let before = session.best().unwrap().text.clone();
    assert!(session.take_job().unwrap().score(&mut Broken).is_none());
    assert_eq!(session.best().unwrap().text, before);
    session.clear();
    for b in b"wonungyianlai" {
        session.push(*b, None);
    }
    let p = session.best().unwrap();
    assert_eq!(p.edits, 3);
    assert_eq!(p.changes.len(), 3);
    assert_eq!(session.raw(), "wonungyianlai");
}

#[test]
fn background_inference_never_owns_the_input_lock() {
    let _scope = super::worker::WORKER_TEST.lock().unwrap();
    use std::sync::mpsc;
    use std::time::Duration;
    struct Blocked(mpsc::Sender<()>, mpsc::Receiver<()>, mpsc::Sender<()>);
    impl CandidateScorer for Blocked {
        fn context_changed(&mut self, context: &str) {
            assert!(context.is_empty());
            self.2.send(()).unwrap();
        }
        fn context_length(&self) -> usize {
            64
        }
        fn log_probabilities(&mut self, _: &str, words: &[&str]) -> Vec<f32> {
            self.0.send(()).unwrap();
            self.1.recv_timeout(Duration::from_secs(4)).unwrap();
            vec![0.; words.len()]
        }
    }
    let dir = tempfile::tempdir().unwrap();
    let data = fixture(&dir);
    let mut session = contest(&data);
    let (start, started) = mpsc::channel();
    let (finish, wait) = mpsc::channel();
    let (reset, cleared) = mpsc::channel();
    let worker = ContextWorker::start(Box::new(Blocked(start, wait, reset))).unwrap();
    assert!(worker.submit(&mut session));
    started.recv_timeout(Duration::from_secs(4)).unwrap();
    assert!(!worker.poll(&mut session));
    assert!(session.push(b'w', None));
    assert!(session.pop());
    worker.reset(&mut session);
    assert!(session.best().is_none());
    finish.send(()).unwrap();
    cleared.recv_timeout(Duration::from_secs(4)).unwrap();
    assert!(!worker.poll(&mut session));
    worker.shutdown().unwrap();
    assert!(session.best().is_none());
}

pub(super) fn ahead_session(index: &SentenceIndex) -> SentenceSession<'_> {
    let mut s = SentenceSession::incremental(index);
    for c in b"woshinungyianla" {
        assert!(s.push(*c, None));
    }
    s
}

#[test]
fn one_key_ahead_reranks_a_three_edit_word_before_the_final_key() {
    let dir = tempfile::tempdir().unwrap();
    let data = fixture(&dir);
    let mut s = ahead_session(&data);
    let request = s.request().unwrap();
    let mut worker = SentenceSession::contextual(&data);
    let mut model = Prefer {
        target: "我试明天来",
        context: "",
    };
    let answers = worker.forecast(&request, &mut model, |_| {});
    assert!(answers.iter().any(|a| a.winner == "我试明天来"));
    s.accept(&request.revision, answers);
    assert!(!s.advanced());
    assert_eq!(s.raw(), "woshinungyianla");
    assert!(s.push(b'i', None));
    assert!(s.advanced());
    assert!(!request.current());
    assert_eq!(s.best().unwrap().text, "我试明天来");
    assert_eq!(s.best().unwrap().edits, 3);
    assert_eq!(s.raw(), "woshinungyianlai");
    assert!(s.take_job().is_none());
    assert!(s.pop());
    assert!(!s.advanced());
    assert_eq!(s.raw(), "woshinungyianla");
    let retry = s.request().expect("退格后应为仍然有效的前缀分配新票据");
    assert!(!request.current());
    let answers = worker.forecast(&retry, &mut model, |_| {});
    s.accept(&retry.revision, answers);
    assert!(s.push(b'i', None));
    assert!(s.advanced());
    assert_eq!(s.best().unwrap().text, "我试明天来");
    s.truncate_buffered(0);
    for c in b"woshinungyianla" {
        assert!(s.push_buffered(*c, None));
    }
    s.flush_buffered();
    let queued = s.request().expect("合批发布后仍应能预测末键");
    let answers = worker.forecast(&queued, &mut model, |_| {});
    s.accept(&queued.revision, answers);
    assert!(s.push(b'i', None) && s.advanced());
    assert_eq!(s.best().unwrap().text, "我试明天来");
}

#[test]
fn retiring_a_worker_keeps_only_a_finished_forecast_and_the_raw_columns() {
    let dir = tempfile::tempdir().unwrap();
    let index = fixture(&dir);
    let mut preview = SentenceSession::contextual(&index);
    let mut model = Prefer {
        target: "我试明天来",
        context: "",
    };
    for ready in [true, false] {
        let mut s = ahead_session(&index);
        let request = s.request().unwrap();
        let answers = preview.forecast(&request, &mut model, |_| {});
        if ready {
            s.accept(&request.revision, answers);
        } else {
            s.retire_semantics();
            s.accept(&request.revision, answers);
        }
        s.retire_semantics();
        assert!(!request.current());
        assert!(s.request().is_none());
        assert!(s.take_job().is_none());
        assert!(s.push(b'i', None));
        assert_eq!(s.raw(), "woshinungyianlai");
        assert_eq!(s.best().unwrap().edits, 3);
        assert_eq!(
            s.best().unwrap().text,
            if ready {
                "我试明天来"
            } else {
                "我市明天来"
            }
        );
        assert!(s.take_job().is_none());
        assert!(s.pop() && s.push(b'i', None));
        assert_eq!(s.best().unwrap().text, "我市明天来");
        assert!(s.request().is_none());
        s.clear();
        assert!(s.best().is_none());
    }
}

#[test]
fn an_advance_cannot_cross_an_edit_or_move_to_another_session() {
    let dir = tempfile::tempdir().unwrap();
    let data = fixture(&dir);
    let mut worker = SentenceSession::contextual(&data);
    let mut model = Prefer {
        target: "我试明天来",
        context: "",
    };
    for action in 0..6 {
        let mut s = ahead_session(&data);
        let request = s.request().unwrap();
        let mut answers = worker.forecast(&request, &mut model, |_| {});
        assert!(!answers.is_empty());
        match action {
            0 => {
                s.pop();
                s.push(b'a', None);
            }
            1 => s.set_context("新上文"),
            2 => {
                s.clear();
                for c in b"woshinungyianla" {
                    s.push(*c, None);
                }
            }
            3 => s = ahead_session(&data),
            4 => {
                for f in &mut answers {
                    f.original.clear();
                }
            }
            _ => {}
        }
        s.accept(&request.revision, answers);
        assert!(s.push(if action == 5 { b'n' } else { b'i' }, None));
        assert!(!s.advanced());
    }
}

#[test]
fn a_missed_deadline_never_changes_the_reading_or_blocks_space() {
    let dir = tempfile::tempdir().unwrap();
    let data = fixture(&dir);
    let mut s = ahead_session(&data);
    let request = s.request().unwrap();
    let mut worker = SentenceSession::contextual(&data);
    let answers = worker.forecast(
        &request,
        &mut Prefer {
            target: "我试明天来",
            context: "",
        },
        |_| {},
    );
    assert!(s.push(b'i', None));
    let before = s.best().unwrap().text.clone();
    assert!(!answers.is_empty());
    s.accept(&request.revision, answers);
    assert_eq!(s.best().unwrap().text, before);
    assert_eq!(s.best().unwrap().pinyin, "wo'shi'ming'tian'lai");
    assert!(!s.advanced());
}

pub(super) struct PrefixModel {
    pub(super) calls: usize,
    pub(super) target: &'static str,
}

impl CandidateScorer for PrefixModel {
    fn preview_log_probabilities(&mut self, context: &str, candidates: &[&str]) -> Vec<f32> {
        self.log_probabilities(context, candidates)
    }
    fn context_length(&self) -> usize {
        96
    }
    fn log_probabilities(&mut self, _: &str, candidates: &[&str]) -> Vec<f32> {
        self.calls += 1;
        candidates
            .iter()
            .map(|s| if self.target.starts_with(s) { 0. } else { -12. })
            .collect()
    }
}

#[test]
fn semantic_columns_reuse_only_matching_readings_and_context() {
    let data = index().with_neural_search();
    let mut model = PrefixModel {
        calls: 0,
        target: "我试明天来",
    };
    let mut beam = semantic::SemanticBeam::default();
    let key = "wo'shi'ming'tian'lai";
    let paths = beam.search(&data, key, "", &mut model, || true);
    assert_eq!(paths[0], "我试明天来");
    assert!(!beam.cold(key, "", 96));
    assert!(beam.cold(key, "新上文", 96));
    // 明没有单字条目，明天要能跨过空列。
    assert_eq!(model.calls, 4);
    assert_eq!(
        beam.search(&data, key, "", &mut model, || true),
        &["我试明天来", "我市明天来"]
    );
    assert_eq!(model.calls, 4);
    let _ = beam.search(&data, "wo'shi'ming'tian'wo", "", &mut model, || true);
    assert_eq!(model.calls, 5);
    assert!(beam
        .search(&data, key, "前文", &mut model, || false)
        .is_empty());
    assert_eq!(model.calls, 5);
    let _ = beam.search(&data, key, "前文", &mut model, || true);
    assert_eq!(model.calls, 9);
}

#[test]
fn streaming_returns_to_a_displaced_reading_without_reusing_a_changed_prefix() {
    let data = index().with_neural_search().with_streaming();
    let model = || PrefixModel {
        calls: 0,
        target: "我试明天来",
    };
    let mut scoring = model();
    let mut beam = semantic::SemanticBeam::default();
    let first = "wo'shi'ming'tian'lai";
    let second = "wo'shi'lai'wo'lai";
    let third = "lai'shi'lai'wo'lai";
    let fresh = |key: &str, context: &str| {
        semantic::SemanticBeam::default()
            .search(&data, key, context, &mut model(), || true)
            .to_vec()
    };
    for key in [first, second] {
        assert_eq!(
            beam.search(&data, key, "", &mut scoring, || true),
            fresh(key, "")
        );
    }
    let initial = scoring.calls;
    for key in [first, second, first, second] {
        assert!(!beam.cold(key, "", 96));
        assert_eq!(
            beam.search(&data, key, "", &mut scoring, || true),
            fresh(key, "")
        );
        assert_eq!(scoring.calls, initial);
    }
    // A corrected earlier syllable invalidates both displaced suffixes.
    assert!(beam.cold(third, "", 96));
    assert_eq!(
        beam.search(&data, third, "", &mut scoring, || true),
        fresh(third, "")
    );
    assert!(beam.cold(first, "", 96));
    assert_eq!(
        beam.search(&data, first, "", &mut scoring, || true),
        fresh(first, "")
    );
    assert!(scoring.calls > initial);
    let before_change = scoring.calls;
    assert!(beam.cold(third, "新上文", 96));
    assert!(beam
        .search(&data, third, "新上文", &mut scoring, || false)
        .is_empty());
    assert_eq!(scoring.calls, before_change);
    assert!(beam.cold(first, "新上文", 96));
    assert_eq!(
        beam.search(&data, first, "新上文", &mut scoring, || true),
        fresh(first, "新上文")
    );
    assert!(scoring.calls > before_change);
}

#[test]
fn neural_prefix_can_rescue_a_rare_homophone_before_word_pruning() {
    let dir = tempfile::tempdir().unwrap();
    let mut entries = vec![
        ("wo", "我", 200_000),
        ("lai", "来", 200_000),
        ("ming'tian", "明天", 300_000),
    ];
    let aliases = [
        "是", "时", "实", "事", "市", "十", "师", "诗", "试", "式", "室", "石", "使", "士", "史",
        "食", "势", "视", "世", "驶",
    ];
    for (i, word) in aliases.iter().enumerate() {
        entries.push(("shi", *word, 300_000 - i as i64 * 1000));
    }
    crate::dictionary::mmap_tests::rows_fixture(dir.path(), &entries);
    pair_table(dir.path(), BIGRAM_TABLE, &[("我", "是", 1.)]);
    triple_table(dir.path(), TRIGRAM_TABLE, &[("我", "是", "明天", 2.)]);
    let data = SentenceIndex::load(dir.path())
        .unwrap()
        .with_neural_search();
    let mut s = ahead_session(&data);
    let request = s.request().unwrap();
    let mut model = PrefixModel {
        calls: 0,
        target: "我驶明天来",
    };
    let mut worker = SentenceSession::contextual(&data);
    let mut early = Vec::new();
    let answers = worker.forecast(&request, &mut model, |f| early = f);
    assert!(!early.is_empty());
    assert!(early.iter().all(|f| f.winner != model.target));
    assert!(answers.iter().any(|f| f.winner == model.target));
    s.accept(&request.revision, answers);
    assert!(s.push(b'i', None));
    assert!(s.advanced());
    assert_eq!(s.best().unwrap().text, model.target);
    assert_eq!(s.best().unwrap().edits, 3);
    assert!(s.pop());
    assert_eq!(s.raw(), "woshinungyianla");
}

#[test]
fn frost_rejects_a_foreign_file_before_mapping() {
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(dir.path().join("rime-frost.lokeypack"), b"LKLF").unwrap();
    assert!(index()
        .with_frost(dir.path(), FrostOptions::default())
        .is_err());
}

#[test]
#[ignore = "需要 FROST_DIR 中的白霜 v0.9.12 公开数据包"]
fn public_frost_sections_are_independent() {
    let root = std::path::PathBuf::from(std::env::var_os("FROST_DIR").unwrap());
    let open = |options| index().with_frost(&root, options).unwrap().frost.unwrap();
    let words = open(FrostOptions {
        words: true,
        ..Default::default()
    });
    assert!(words.words(&["ji", "yao"]).contains(&"纪要"));
    assert!(words.words(&["shi", "yan", "shi"]).contains(&"实验室"));
    assert!(words.words(&["shi", "ya"]).iter().all(|s| *s != "实验室"));
    assert_eq!(words.bonus("他们在问"), 0.);
    let grammar = open(FrostOptions {
        wanxiang: true,
        ..Default::default()
    });
    assert!(grammar.words(&["ji", "yao"]).is_empty());
    assert!((grammar.bonus("他们在问") - 185. / 418.).abs() < 0.0001);
    assert!((grammar.bonus("测了体温") - 139.5 / 418.).abs() < 0.0001);
    assert_eq!(grammar.bonus("hello"), 0.);
    let local = open(FrostOptions {
        semantic: true,
        ..Default::default()
    });
    assert!(local.bonus("他们在问").is_finite());
    assert_ne!(local.bonus("他们在问"), 0.);
    assert!(grammar.support("打字", "的", "时候") > 0.75);
    assert_eq!(grammar.support("法系", "的", "时候"), 0.);
    assert_eq!(grammar.support("字", "的", "时候"), 0.);
    assert_eq!(words.support("打字", "的", "时候"), 0.);
    assert!(grammar.prefer_compact(
        "我觉得最重要的是打字的时候不用停下来",
        "我觉得最重要的十大字的时候不用停下来"
    ));
    assert!(!grammar.prefer_compact("记得打雨伞", "记得带雨伞!"));
    assert!(!grammar.prefer_compact("实验室的纪要", "会议室的决定"));
}

#[test]
#[ignore = "需要 FROST_DIR 中的白霜 v0.9.12 公开数据包"]
fn public_character_history_and_word_projection_match_separate_numpy_evaluation() {
    let dir = std::path::PathBuf::from(std::env::var_os("FROST_DIR").unwrap());
    let mut pack = index()
        .with_frost(
            &dir,
            FrostOptions {
                sequence: true,
                concepts: true,
                ..Default::default()
            },
        )
        .unwrap()
        .frost
        .unwrap();
    let mut seq = frost::neural::Sequence::default();
    let expected = [
        ("他们像老朋友一样交谈", 1048., 0.5088876),
        ("我觉得最重要的是打字的时候不用停下来", 3585., 0.9289994),
        ("我在研究大陆法系", -309., 0.3763315),
        ("经过试用", 656., 0.1292927),
        ("经过使用", -14., -0.0926031),
        ("测试那边说签到页面在小屏手机上显示不全", 590., 2.1209826),
    ];
    for (text, q, concepts) in expected {
        pack.options.sequence = false;
        assert!(
            (seq.evidence(&pack, text).unwrap() - concepts).abs() < 0.00001,
            "{text}"
        );
        pack.options.sequence = true;
        assert!(
            (seq.evidence(&pack, text).unwrap() - concepts - q / 680.).abs() < 0.00001,
            "{text}"
        );
    }
    for ch in '一'..='五' {
        let _ = seq.evidence(&pack, &format!("{ch}我在研究语言"));
    }
    for (text, q, concepts) in expected {
        assert!((seq.evidence(&pack, text).unwrap() - concepts - q / 680.).abs() < 0.00001);
    }
    for invalid in ["", "hi你好", "🙂你好", "一", &"一".repeat(33)] {
        assert_eq!(seq.evidence(&pack, invalid), None);
    }
}

#[test]
#[ignore = "需要 LEX 和 FROST_DIR 中的当前实际词库与白霜公开包"]
fn real_lexicon_clusters_and_literal_controls_without_the_worker() {
    let lex = std::path::PathBuf::from(std::env::var_os("LEX").unwrap());
    let pack = std::path::PathBuf::from(std::env::var_os("FROST_DIR").unwrap());
    let data = SentenceIndex::load(&lex)
        .unwrap()
        .with_history()
        .with_compact_caches()
        .with_structural_edits()
        .with_missing_letters()
        .with_frost(
            &pack,
            FrostOptions {
                wanxiang: true,
                ..Default::default()
            },
        )
        .unwrap();
    check_real_controls(&data);
    // 独立主解码和语义组合在移动端均打开万象的词间连接。
    let mut data = data;
    data.mount_frost(
        &pack,
        FrostOptions {
            wanxiang: true,
            links: true,
            ..Default::default()
        },
    )
    .unwrap();
    let data = data
        .with_phrases(&pack.join("sentence.local"), true, true)
        .unwrap();
    check_real_controls(&data);
    let d = input(&data, "nzaodianxiuxibawokanhuidianying");
    assert_eq!(d.best().unwrap().edits, 0);
}

fn check_real_controls(data: &SentenceIndex) {
    let mut s = SentenceSession::new(data);
    let clean = "wojuedezuizhongyaodeshidazideshihoubuyongtingxialai";
    for (raw, edits) in [
        (clean.to_string(), 0),
        (clean.replace("dazi", "faxi"), 2),
        (clean.replace("dazi", "fsxi"), 3),
        (clean.replace("buyong", "buyng"), 1),
        (clean.replace("zhong", "zhng").replace("buyong", "buyng"), 2),
        (clean.replace("dazi", "daiz").replace("buyong", "buyng"), 2),
    ] {
        s.clear();
        for b in raw.bytes() {
            assert!(s.push(b, None));
        }
        let result = s.best().unwrap();
        assert_eq!(result.text, "我觉得最重要的是打字的时候不用停下来", "{raw}");
        assert_eq!(result.pinyin.replace('\'', "").as_str(), clean);
        assert_eq!(result.edits, edits);
        assert_eq!(s.raw(), raw);
        assert!(s.take_job().is_none());
    }
    for raw in [
        "womenjintiantaolundeshidalufaxi",
        "wozaiyanjiudalufaxi",
        "womentaolundeshifaxideyanbian",
        "tangmuzhidaoliudiancaiqichuang",
        "tangmukenengyijingzoule",
    ] {
        s.clear();
        for b in raw.bytes() {
            assert!(s.push(b, None));
        }
        assert_eq!(s.best().unwrap().edits, 0, "{raw}");
    }
}

#[test]
fn subtree_pruning_matches_unpruned_walk_across_all_columns() {
    for (structural, retain) in [(false, false), (true, false), (true, true)] {
        let mut data = index().with_missing_letters();
        data.structural = structural;
        data.retain = retain;
        for sample in [
            "woshimingtianshi",
            "woshinungyianlai",
            "woshillaimigti",
            "imngtinwoshilaishishi",
        ] {
            let d = input(&data, sample);
            for step in 1..=d.keys.len() {
                let mut sub = SentenceDecoder::new(&data);
                sub.keys = d.keys[..step].to_vec();
                sub.columns = d.columns[..step].to_vec();
                sub.reachable = d.reachable[..step].to_vec();
                sub.reachable
                    .push(sub.reachable.last().unwrap().map(|v| v << 1));
                let max_left = sub.window_max_left();
                let (mut pruned, mut full) = (Column::default(), Column::default());
                sub.walk_with::<true>(0, step, Edit::default(), &max_left, &mut pruned);
                sub.walk_with::<false>(0, step, Edit::default(), &max_left, &mut full);
                assert_eq!(pruned, full, "sample={sample} step={step}");
            }
        }
    }
}

#[test]
fn all_predecessors_match_the_sorted_upper_bound_at_every_edit_count() {
    for retain in [false, true] {
        let mut data = index();
        data.retain = retain;
        let d = input(&data, "woshilaishishiwoshilai");
        let mut reference = Column::default();
        let mut bounded = Column::default();
        for (at, col) in d.columns.iter().enumerate() {
            for beam in col {
                assert!(beam.windows(2).all(|w| w[0].score >= w[1].score));
            }
            for word in 0..data.lex.words() {
                let mut edit = Edit::default();
                for n in 0..=MAX_EDITS {
                    d.extend_if_competitive::<false>(at, word, edit, &mut reference);
                    d.extend(at, word, edit, &mut bounded);
                    assert_eq!(bounded, reference);
                    if n != MAX_EDITS {
                        edit = edit.add(1.5, Change::Replace(n, b'w'));
                    }
                }
            }
        }
        assert!(bounded.iter().all(|b| b.len() == WIDTH));
    }
}

#[test]
fn changing_the_context_expiring_or_clearing_drops_the_entire_pending_pool() {
    let dir = tempfile::tempdir().unwrap();
    let data = fixture(&dir)
        .with_neural_search()
        .with_lookahead()
        .with_history()
        .with_streaming()
        .with_pool_trace();
    let mut worker = SentenceSession::contextual(&data);
    let mut model = PrefixModel {
        calls: 0,
        target: "我试明天来",
    };
    let mut s = ahead_session(&data);
    let mut request = s.request().unwrap();
    request.deadline = Some(std::time::Instant::now());
    assert!(worker
        .forecast(&request, &mut model, |_| panic!())
        .is_empty());
    assert_eq!(model.calls, 0);
    let mut request = s.request().unwrap();
    request.deadline = None;
    let mut stale = worker.forecast(&request, &mut model, |_| {});
    assert!(!stale.is_empty());
    for f in &mut stale {
        f.start += 1;
    }
    s.accept(&request.revision, stale);
    assert!(s.push(b'i', None));
    assert!(!s.advanced());
    s.clear();
    assert_eq!(s.ready_pool().1.len(), 0);
    let mut s = ahead_session(&data);
    let mut request = s.request().unwrap();
    request.deadline = None;
    let answer = worker.forecast(&request, &mut model, |_| {});
    s.accept(&request.revision, answer);
    assert!(s.push(b'i', None));
    assert!(s.advanced());
    assert_eq!(s.ready_pool().0, "forecast");
    assert!(s.ready_pool().1.iter().any(|x| x == model.target));
    assert_eq!(s.best().unwrap().edits, 3);
    assert_eq!(s.raw(), "woshinungyianlai");
    s.set_context("另一句");
    assert!(!s.advanced());
    assert_eq!(s.ready_pool().0, "main");
    s.clear();
    assert!(s.best().is_none());
    assert!(s.ready_pool().1.is_empty());
}

#[test]
fn a_tied_prefix_can_reenter_on_the_next_word_without_stealing_the_current_lead() {
    struct RightContext;
    impl CandidateScorer for RightContext {
        fn context_length(&self) -> usize {
            96
        }
        fn log_probabilities(&mut self, _: &str, candidates: &[&str]) -> Vec<f32> {
            candidates
                .iter()
                .map(|t| {
                    if t.ends_with("试") {
                        -0.25
                    } else if t.contains("试来") {
                        0.
                    } else if t.ends_with("来") {
                        -3.
                    } else {
                        -0.1
                    }
                })
                .collect()
        }
    }
    let dir = tempfile::tempdir().unwrap();
    let mut entries = vec![
        ("wo", "我", 200_000),
        ("ming'tian", "明天", 300_000),
        ("lai", "来", 200_000),
    ];
    for w in ["是", "时", "实", "事", "市", "十", "师", "试"] {
        entries.push(("shi", w, 200_000));
    }
    crate::dictionary::mmap_tests::rows_fixture(dir.path(), &entries);
    pair_table(dir.path(), BIGRAM_TABLE, &[("我", "明天", 1.)]);
    triple_table(dir.path(), TRIGRAM_TABLE, &[("我", "明天", "来", 1.)]);
    let mut data = SentenceIndex::load(dir.path())
        .unwrap()
        .with_neural_search();
    let mut beam = semantic::SemanticBeam::default();
    let key = "wo'ming'tian'shi";
    let next = "wo'ming'tian'shi'lai";
    assert!(!beam
        .search(&data, next, "", &mut RightContext, || true)
        .iter()
        .any(|s| s.contains('试')));
    data = data.with_lookahead();
    let mut beam = semantic::SemanticBeam::default();
    let before = beam.search(&data, key, "", &mut RightContext, || true);
    assert_eq!(before.len(), 6);
    assert!(!before.iter().any(|s| s.ends_with('试')));
    let cached = beam
        .search(&data, next, "", &mut RightContext, || true)
        .to_vec();
    assert_eq!(cached[0], "我明天试来");
    let mut full = semantic::SemanticBeam::default();
    assert_eq!(
        cached,
        full.search(&data, next, "", &mut RightContext, || true)
    );
}

#[test]
fn right_context_flips_all_five_homophone_pairs_and_preserves_no_right_context() {
    struct CorpusContext;
    impl CandidateScorer for CorpusContext {
        fn context_length(&self) -> usize {
            96
        }
        fn log_probabilities(&mut self, _: &str, candidates: &[&str]) -> Vec<f32> {
            candidates
                .iter()
                .map(|t| {
                    let good = [
                        "睡在枕头",
                        "谁来接我",
                        "吻了额头",
                        "问个问题",
                        "初版设计",
                        "正式出版",
                        "会议纪要",
                        "既要质量",
                        "还在加班",
                        "再来一次",
                    ];
                    if good.iter().any(|g| t.contains(g)) {
                        0.0
                    } else if ["睡", "吻", "初版", "纪要", "再"]
                        .iter()
                        .any(|w| t.ends_with(w))
                    {
                        -2.5
                    } else {
                        -2.0
                    }
                })
                .collect()
        }
    }
    let dir = tempfile::tempdir().unwrap();
    let entries = [
        ("shui", "谁", 260_000),
        ("shui", "睡", 220_000),
        ("zai", "在", 300_000),
        ("zai", "再", 250_000),
        ("zhen'tou", "枕头", 240_000),
        ("lai", "来", 260_000),
        ("jie", "接", 220_000),
        ("wo", "我", 300_000),
        ("wen", "问", 280_000),
        ("wen", "吻", 180_000),
        ("le", "了", 300_000),
        ("e'tou", "额头", 210_000),
        ("ge", "个", 260_000),
        ("wen'ti", "问题", 280_000),
        ("chu'ban", "出版", 270_000),
        ("chu'ban", "初版", 170_000),
        ("she'ji", "设计", 260_000),
        ("zheng'shi", "正式", 250_000),
        ("hui'yi", "会议", 260_000),
        ("ji'yao", "既要", 240_000),
        ("ji'yao", "纪要", 190_000),
        ("zhi'liang", "质量", 250_000),
        ("hai", "还", 270_000),
        ("jia'ban", "加班", 230_000),
        ("yi'ci", "一次", 260_000),
    ];
    crate::dictionary::mmap_tests::rows_fixture(dir.path(), &entries);
    pair_table(dir.path(), BIGRAM_TABLE, &[]);
    triple_table(dir.path(), TRIGRAM_TABLE, &[]);
    let data = SentenceIndex::load(dir.path())
        .unwrap()
        .with_history()
        .with_neural_search()
        .with_lookahead()
        .with_streaming();
    let mut s = SentenceSession::contextual(&data);
    let mut scorer = CorpusContext;
    // 无右文时保留已完成的前向高频首选，不被低频竞争项无故翻盘。
    for (short_raw, default_head) in [
        ("shui", "谁"),
        ("wen", "问"),
        ("chuban", "出版"),
        ("zai", "在"),
    ] {
        s.clear();
        for b in short_raw.bytes() {
            assert!(s.push(b, None));
        }
        assert_eq!(s.best().unwrap().text, default_head);
    }
    for (raw, expected) in [
        ("shuizaizhentou", "睡在枕头"),
        ("shuilaijiewo", "谁来接我"),
        ("wenleetou", "吻了额头"),
        ("wengewenti", "问个问题"),
        ("chubansheji", "初版设计"),
        ("zhengshichuban", "正式出版"),
        ("huiyijiyao", "会议纪要"),
        ("jiyaozhiliang", "既要质量"),
        ("haizaijiaban", "还在加班"),
        ("zailaiyici", "再来一次"),
    ] {
        s.clear();
        for b in raw.bytes() {
            assert!(s.push(b, None));
        }
        if let Some(mut job) = s.take_job() {
            s.prepare_semantic(&mut job, &mut scorer);
            if let Some(res) = job.score(&mut scorer) {
                assert!(s.apply(res));
            }
        }
        assert_eq!(s.best().unwrap().text, expected, "{raw}");
    }
}

#[test]
fn bounded_insertion_matches_stable_unique_sort_with_ties_and_replacements() {
    let mut state = 7u64;
    let mut next = |n| {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
        (state >> 31) % n
    };
    for _ in 0..50 {
        let (mut actual, mut reference) = (Vec::new(), Vec::<PathEnd>::new());
        for i in 0..120 {
            let path = PathEnd {
                word: next(4) as usize,
                start: next(2) as u8,
                previous: next(3) as u8,
                score: next(10) as f32,
                adjustment: i as f32,
                gap_credit: 0.,
                concentrated: false,
                changes: [None; MAX_EDITS],
            };
            offer(&mut actual, path);
            if let Some(pos) = reference.iter().position(|p| {
                (p.word, p.start, p.previous) == (path.word, path.start, path.previous)
            }) {
                if reference[pos].score >= path.score {
                    assert_eq!(actual, reference);
                    continue;
                }
                reference.remove(pos);
            }
            reference.push(path);
            reference.sort_by(|a, b| b.score.total_cmp(&a.score));
            reference.truncate(WIDTH);
            assert_eq!(actual, reference);
        }
    }
}

#[test]
#[ignore = "需要 FROST_DIR 下由公开训练集编译的 sentence.local"]
fn two_key_forecast_survives_coalescing_but_never_a_replacement_or_new_context() {
    let dir = tempfile::tempdir().unwrap();
    let data = fixture(&dir)
        .with_phrases(
            &std::path::PathBuf::from(std::env::var_os("FROST_DIR").unwrap())
                .join("sentence.local"),
            true,
            true,
        )
        .unwrap()
        .with_history()
        .with_path_forecast();
    let mut worker = SentenceSession::contextual(&data);
    let mut model = Prefer {
        target: "我试明天来",
        context: "",
    };
    let start = b"woshinungyianl";
    for action in 0..12 {
        let mut s = SentenceSession::incremental(&data);
        for &key in start {
            assert!(s.push(key, None));
        }
        let r = s.request().unwrap();
        let mut a = worker.forecast(&r, &mut model, |_| {});
        assert!(
            a.len() <= 5
                && a.iter()
                    .any(|f| f.winner == model.target && f.reading.ends_with("'lai"))
        );
        assert_eq!(worker.decoder.raw(), s.raw());
        if action == 10 {
            for f in &mut a {
                f.original.clear();
            }
        }
        s.accept(&r.revision, a);
        if action == 9 {
            s.retire_semantics();
        }
        if matches!(action, 1 | 2) {
            assert!(s.push_buffered(b'a', None));
            assert!(s.best().is_none());
        } else {
            assert!(s.push(b'a', None));
        }
        assert!(!r.current());
        match action {
            3 => {
                // 下一次的普通结果尚未算完，不能清除两键结果。
                let next = s.request().unwrap();
                s.accept(&next.revision, Vec::new());
            }
            4 => {
                let next = s.request().unwrap();
                let mut answers = worker.forecast(&next, &mut model, |_| {});
                for f in &mut answers {
                    f.winner = "我市明天来".into();
                }
                s.accept(&next.revision, answers);
            }
            5 => {
                assert!(s.pop() && s.push(b'a', None));
            }
            6 => {
                s.truncate_buffered(start.len());
                assert!(s.push_buffered(b'a', None));
            }
            7 => s.set_context("另一段"),
            8 => s.retire_semantics(),
            11 => {
                s.clear();
                for &key in start {
                    assert!(s.push_buffered(key, None));
                }
                assert!(s.push_buffered(b'a', None));
            }
            _ => {}
        }
        if action == 2 {
            assert!(s.push_buffered(b'i', None));
            s.flush_buffered();
        } else {
            assert!(s.push(b'i', None));
        }
        assert_eq!(s.raw(), "woshinungyianlai");
        if action < 5 || action == 8 {
            // 退回主路会释放预计算状态，但允许使用已完成的最后一键。
            assert_eq!(s.advanced(), action != 8);
            let choice = s.best().unwrap();
            assert_eq!(choice.edits, 3);
            assert_eq!(
                choice.text,
                if action == 4 {
                    "我市明天来"
                } else {
                    model.target
                }
            );
            assert!(s.take_job().is_none());
        } else {
            assert!(!s.advanced());
            assert_ne!(s.best().unwrap().text, model.target);
        }
    }
}

#[test]
fn stress_concurrent_typing_backspace_cancel_storm_and_64_syllable_boundary() {
    let _scope = super::worker::WORKER_TEST.lock().unwrap();
    use super::ContextWorker;
    use std::sync::Arc;

    let baseline_workers = ContextWorker::live_count();
    let data = Arc::new(
        index()
            .with_history()
            .with_compact_caches()
            .with_structural_edits()
            .with_missing_letters()
            .with_neural_search()
            .with_lookahead()
            .with_streaming()
            .with_path_forecast(),
    );
    let worker = ContextWorker::incremental(
        Box::new(PrefixModel {
            calls: 0,
            target: "我试明天来",
        }),
        data.clone(),
    )
    .unwrap();
    let mut s = SentenceSession::shared(data.clone(), Some(&worker)).unwrap();

    // 1. 极限 128 键 / 64 音节边界压测（覆盖 64 音节位图与长句解码全链路）。
    let long_128 = "womingtianlaiwomingtianlaiwomingtianlaiwomingtianlaiwomingtianlaiwomingtianlaiwomingtianlaiwomingtianlaiwomingtianlaiwomingtianl";
    assert_eq!(long_128.len(), super::MAX_KEYS);
    for (step, b) in long_128.bytes().enumerate() {
        let _ = worker.poll(&mut s);
        assert!(s.push(b, None), "step={step}");
        if step % 3 == 0 {
            let _ = worker.submit(&mut s);
        }
    }
    assert!(!s.push(b'a', None), "超过 MAX_KEYS=128 必须安全拒绝");
    let _ = worker.poll_ready(&mut s);
    assert!(s.best().is_some());
    worker.reset(&mut s);

    // 2. 高频连打 / 退格 / 截断 / 空格立即取值 / 重置取消风暴（1,200 步并发交错）。
    let pattern = b"woshinungyianlaiwomingtianlai";
    for tick in 0..1_200usize {
        match tick % 11 {
            0..=6 => {
                if s.raw().len() >= super::MAX_KEYS {
                    worker.reset(&mut s);
                }
                let ch = pattern[tick % pattern.len()];
                assert!(s.push(ch, None));
                let _ = worker.submit(&mut s);
            }
            7 => {
                let _ = worker.poll_ready(&mut s);
                let _ = s.best();
            }
            8 => {
                let _ = s.pop();
                let _ = worker.submit(&mut s);
            }
            9 => {
                let target = s.raw().len() / 2;
                s.truncate_buffered(target);
                s.flush_buffered();
                let _ = worker.poll(&mut s);
            }
            _ => {
                worker.reset(&mut s);
            }
        }
    }
    worker.reset(&mut s);
    drop(s);
    worker.shutdown().unwrap();
    assert_eq!(ContextWorker::live_count(), baseline_workers);
}

#[test]
fn anomaly_zero_byte_truncated_and_tampered_assets_fail_closed() {
    use super::FrostOptions;
    let dir = tempfile::tempdir().unwrap();
    crate::dictionary::mmap_tests::rows_fixture(dir.path(), &[("wo", "我", 100_000)]);
    crate::lattice::ngram::tests::pair_table(dir.path(), super::BIGRAM_TABLE, &[("我", "我", 1.)]);
    crate::lattice::ngram::tests::triple_table(
        dir.path(),
        super::TRIGRAM_TABLE,
        &[("我", "我", "我", 1.)],
    );
    let mut base = SentenceIndex::load(dir.path()).unwrap();
    for (name, len) in [("zero.bin", 0usize), ("one.bin", 1), ("trunc.bin", 127)] {
        let p = dir.path().join(name);
        std::fs::write(&p, vec![0xA5u8; len]).unwrap();
        assert!(SentenceIndex::mapped(dir.path(), &p).is_none());
        let frost_dir = dir.path().join(format!("frost_{len}"));
        std::fs::create_dir_all(&frost_dir).unwrap();
        std::fs::write(frost_dir.join("rime-frost.lokeypack"), vec![0xA5u8; len]).unwrap();
        assert!(base
            .mount_frost(
                &frost_dir,
                FrostOptions {
                    wanxiang: true,
                    ..Default::default()
                },
            )
            .is_err());
        assert!(SentenceIndex::load(dir.path())
            .unwrap()
            .with_phrases(&p, true, true)
            .is_err());
    }
}
