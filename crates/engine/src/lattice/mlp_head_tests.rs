thread_local! { pub(crate) static PICKS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) }; }
use super::*;

#[test]
fn quantized_head_is_deterministic_bounded_and_allocation_free() {
    let features = Features([16; FEATURE_COUNT]);
    let (score, allocations) = crate::ime::personal_rerank::allocations::count(|| {
        let score = MlpHead::score(&features).unwrap();
        for _ in 0..100 {
            assert_eq!(MlpHead::score(&features), Some(score));
        }
        score
    });
    assert_eq!(allocations, 0);
    assert!(score.is_finite());
    assert!(std::mem::size_of_val(&WEIGHTS) <= 32768);
    println!("MLP_WEIGHT_BYTES={}", std::mem::size_of_val(&WEIGHTS));
}

#[test]
fn cancellation_and_stage_one_decline_scoring() {
    use std::sync::{
        atomic::{AtomicU64, Ordering},
        Arc,
    };
    let token = Arc::new(AtomicU64::new(0));
    let _scope = crate::session::cancellation::Scope::enter(token.clone());
    let features = Features([16; FEATURE_COUNT]);
    {
        let _fast = crate::session::cancellation::Scope::phase(1);
        assert_eq!(MlpHead::score(&features), None);
    }
    let _slow = crate::session::cancellation::Scope::phase(2);
    assert!(MlpHead::score(&features).is_some());
    token.fetch_add(1, Ordering::Relaxed);
    let start = std::time::Instant::now();
    assert_eq!(MlpHead::score(&features), None);
    let us = start.elapsed().as_secs_f64() * 1e6;
    println!("MLP_STAGE2_CANCEL_MAX_US={us:.3}");
    assert!(us < 50.0);
}

#[test]
fn fixed_point_reference_and_fluency_monotonicity() {
    assert_eq!(MlpHead::score(&Features([0; FEATURE_COUNT])), Some(0.0));
    assert_eq!(MlpHead::score(&Features([16; FEATURE_COUNT])), Some(3.125));
    for feature in [4, 5, 6, 7, 11, 13] {
        let mut features = Features([0; FEATURE_COUNT]);
        let mut last = MlpHead::score(&features).unwrap();
        for value in -32..=64 {
            features.0[feature] = value;
            let score = MlpHead::score(&features).unwrap();
            if value > -32 {
                assert!(score >= last);
            }
            last = score;
        }
    }
}

#[test]
fn omission_gate_is_structural_and_rejects_other_edits() {
    assert!(MlpHead::single_omission("abc", "ab'cd"));
    assert!(MlpHead::single_omission("ab'c", "ab'cd"));
    assert!(!MlpHead::single_omission("ab'cd", "ab'cd"));
    assert!(MlpHead::single_omission("bcd", "ab'cd"));
    for (raw, key) in [
        ("abcd", "ab'cd"),
        ("abdc", "ab'cd"),
        ("abcde", "ab'cd"),
        ("ac", "ab'cd"),
    ] {
        assert!(!MlpHead::single_omission(raw, key));
    }
}

#[test]
fn cancellation_mid_network_does_not_publish_a_score() {
    use std::sync::{
        atomic::{AtomicU64, Ordering},
        Arc,
    };
    let token = Arc::new(AtomicU64::new(0));
    let _scope = crate::session::cancellation::Scope::enter(token.clone());
    let _stage = crate::session::cancellation::Scope::phase(2);
    let mut reads = 0;
    crate::session::cancellation::HOOK.with(|h| {
        *h.borrow_mut() = Some(Box::new(move || {
            reads += 1;
            if reads == 5 {
                token.fetch_add(1, Ordering::Relaxed);
            }
        }))
    });
    assert_eq!(MlpHead::score(&Features([16; FEATURE_COUNT])), None);
    crate::session::cancellation::HOOK.with(|h| h.borrow_mut().take());
}

#[test]
fn synthetic_omission_fluency_wins_without_hijacking_a_dictionary_word() {
    use crate::{CandidateSource, WordItem};
    use std::sync::Arc;
    let _scope =
        crate::session::cancellation::Scope::enter(Arc::new(std::sync::atomic::AtomicU64::new(0)));
    let _stage = crate::session::cancellation::Scope::phase(2);
    let dir = tempfile::tempdir().unwrap();
    let table = super::super::ngram::tests::pair_table(dir.path(), "b", &[("甲", "乙丙", 8.0)]);
    let options = super::super::decode::LatticeOptions {
        bigram: Some(Arc::new(table)),
        ..Default::default()
    };
    let mut literal = WordItem::new(
        "ab'cd'ef",
        "甲丁戊",
        60000,
        CandidateSource::Generated,
        "ab'cd'ef",
    );
    literal.sentence_association = true;
    literal.sentence_words = vec!["甲".into(), "丁戊".into()];
    let mut fluent = WordItem::new(
        "ab'xcd'ef",
        "甲乙丙",
        63000,
        CandidateSource::Generated,
        "ab'xcd'ef",
    );
    fluent.sentence_association = true;
    fluent.sentence_words = vec!["甲".into(), "乙丙".into()];
    let mut rows = [literal, fluent];
    let plain = MlpHead::features(
        &rows[0],
        "abcdef",
        "",
        options.bigram.as_deref().unwrap(),
        None,
    )
    .unwrap();
    let divided = MlpHead::features(
        &rows[0],
        "ab'cd'ef",
        "",
        options.bigram.as_deref().unwrap(),
        None,
    )
    .unwrap();
    assert_eq!(plain.0, divided.0);

    let (pick, allocations) = crate::ime::personal_rerank::allocations::count(|| {
        crate::ordering::local_mlp_pick(&rows, "abcdef", "", &options)
    });
    assert_eq!(allocations, 0);
    assert_eq!(pick, Some(1));
    rows[1].fixed_position = 2;
    assert_eq!(
        crate::ordering::local_mlp_pick(&rows, "abcdef", "", &options),
        None
    );
    rows[1].fixed_position = 0;
    rows[0].source = CandidateSource::Database;
    assert_eq!(
        crate::ordering::local_mlp_pick(&rows, "abcdef", "", &options),
        None
    );
}

#[test]
fn fuzzy_nine_key_lookup_does_not_enter_local_mlp() {
    let dir = tempfile::tempdir().unwrap();
    crate::dictionary::mmap_tests::fixture(dir.path());
    let paths = crate::RuntimePaths {
        resources: dir.path().into(),
        dictionaries: dir.path().into(),
        user_data: dir.path().join("user"),
        cache: dir.path().join("cache"),
    };
    let mut dictionary = crate::quanpin::dictionary::QuanpinDictionary::new_with_options(
        &paths,
        true,
        Default::default(),
    );
    let fuzzy = crate::FuzzyPinyinOptions { rules: 1 };
    PICKS.with(|calls| calls.set(0));
    dictionary.query("nihaonihao", "", 0, fuzzy);
    assert!(PICKS.with(|calls| calls.get()) > 0);
    PICKS.with(|calls| calls.set(0));
    dictionary.query_filtered_rows("nihaonihao", "", fuzzy, |_, _| true);
    assert_eq!(PICKS.with(|calls| calls.get()), 0);
}

#[test]
fn later_best_challenger_does_not_pay_the_incumbent_margin_twice() {
    use crate::{CandidateSource, WordItem};
    use std::sync::{atomic::AtomicU64, Arc};
    let dir = tempfile::tempdir().unwrap();
    let table = super::super::ngram::tests::pair_table(dir.path(), "b", &[]);
    let options = super::super::decode::LatticeOptions {
        bigram: Some(Arc::new(table)),
        ..Default::default()
    };
    let row = |weight, word: &str, key| {
        let mut r = WordItem::new("ab'cd'ef", word, weight, CandidateSource::Generated, key);
        r.sentence_association = true;
        r.sentence_words = vec![word.to_string()];
        r
    };
    let rows = [
        row(60000, "甲乙丙", "ab'cd'ef"),
        row(60563, "甲丁戊", "ab'xcd'ef"),
        row(60750, "甲己庚", "ab'ycd'ef"),
    ];
    let _scope = crate::session::cancellation::Scope::enter(Arc::new(AtomicU64::new(0)));
    let _stage = crate::session::cancellation::Scope::phase(2);
    assert_eq!(
        crate::ordering::local_mlp_pick(&rows, "abcdef", "", &options),
        Some(2)
    );
}

#[test]
fn mixed_script_reranking_preserves_the_ascii_span() {
    use crate::{CandidateSource, WordItem};
    use std::sync::{atomic::AtomicU64, Arc};
    let dir = tempfile::tempdir().unwrap();
    let table = super::super::ngram::tests::pair_table(dir.path(), "b", &[]);
    let options = super::super::decode::LatticeOptions {
        bigram: Some(Arc::new(table)),
        ..Default::default()
    };
    let row = |word: &str, weight| {
        let mut r = WordItem::new("", word, weight, CandidateSource::Generated, "");
        r.sentence_association = true;
        r.sentence_words = vec![word.to_string()];
        r
    };
    let rows = [row("甲AB乙", 60000), row("甲丙丁乙", 90000)];
    let _scope = crate::session::cancellation::Scope::enter(Arc::new(AtomicU64::new(0)));
    let _stage = crate::session::cancellation::Scope::phase(2);
    assert_eq!(
        crate::ordering::local_mlp_pick(&rows, "xaby", "", &options),
        None
    );
}

#[test]
fn substitution_is_not_a_transposition_when_another_pair_is_reversed() {
    use crate::{CandidateSource, WordItem};
    let dir = tempfile::tempdir().unwrap();
    let table = super::super::ngram::tests::pair_table(dir.path(), "b", &[]);
    let mut row = WordItem::new("", "甲乙丙", 60000, CandidateSource::Generated, "ab'ba'cd");
    row.sentence_association = true;
    row.sentence_words = vec!["甲乙".into(), "丙".into()];
    let substitution = MlpHead::features(&row, "abbaxd", "", &table, None).unwrap();
    let transposition = MlpHead::features(&row, "abbadc", "", &table, None).unwrap();
    assert_eq!(substitution.0[9], 0);
    assert!(substitution.0[10] > 0);
    assert!(transposition.0[9] > 0);
}
