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
