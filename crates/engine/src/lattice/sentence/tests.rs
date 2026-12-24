use super::*;
use crate::lattice::ngram::tests::{pair_table, triple_table};

fn index() -> SentenceIndex {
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
    use std::sync::mpsc;
    use std::time::Duration;
    struct Blocked(mpsc::Sender<()>, mpsc::Receiver<()>);
    impl CandidateScorer for Blocked {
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
    let worker = ContextWorker::start(Box::new(Blocked(start, wait))).unwrap();
    assert!(worker.submit(&mut session));
    started.recv_timeout(Duration::from_secs(4)).unwrap();
    assert!(!worker.poll(&mut session));
    assert!(session.push(b'w', None));
    assert!(session.pop());
    session.clear();
    finish.send(()).unwrap();
    worker.shutdown().unwrap();
    assert!(session.best().is_none());
}

fn ahead_session(index: &SentenceIndex) -> SentenceSession<'_> {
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

struct PrefixModel {
    calls: usize,
    target: &'static str,
}

impl CandidateScorer for PrefixModel {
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
}
