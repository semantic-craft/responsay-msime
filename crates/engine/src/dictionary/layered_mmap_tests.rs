use std::fs;
use std::hint::black_box;
use std::path::Path;
use std::time::Instant;

use super::english::EnglishDictionary;
use super::mmap_tests::{english_image, english_rows_image, mmap_only_options, pinyin_rows_image};
use super::overlay::{OverlayPair, PinyinOverlayRow, SharedUserOverlay, UserOverlayData};
use super::pinyin::PinyinDatabase;
use super::DictRow;
use crate::pinyin::jianpin::QuerySource;
use crate::{Command, KeyGrid, Session};

const BASE: &[(&str, &str, i64)] = &[
    ("ni", "你", 100),
    ("ni", "拟", 10),
    ("ni'hao", "你好", 90),
    ("ni'hao'ma", "你好吗", 80),
    ("wo", "我", 70),
];
const EXTRA: &[(&str, &str, i64)] = &[
    ("ni", "你", 110),
    ("ni", "妮", 100),
    ("nin", "您", 50),
    ("ni'hao", "你好", 50),
    ("ni'hao", "拟好", 150),
    ("ni'hao'ya", "你好呀", 100),
    ("li", "你", 20),
    ("li'mao", "你猫", 60),
];

fn open_pinyin(root: &Path, overlay: SharedUserOverlay) -> PinyinDatabase {
    let base = root.join("msime-pinyin.db");
    let extra = root.join("extra.mmap");
    fs::write(base.with_extension("mmap"), pinyin_rows_image(BASE)).unwrap();
    fs::write(&extra, pinyin_rows_image(EXTRA)).unwrap();
    PinyinDatabase::open_with_extra_mmap(&base, true, overlay, Some(&extra))
}

fn words(rows: &[DictRow]) -> Vec<(&str, i64)> {
    rows.iter()
        .map(|row| (row.value.as_str(), row.weight))
        .collect()
}

#[test]
fn layered_pinyin_exact_prefix_longer_and_jianpin() {
    let dir = tempfile::tempdir().unwrap();
    let db = open_pinyin(dir.path(), SharedUserOverlay::default());
    assert!(db.extra_mmap.is_some());
    assert_eq!(
        words(&db.query_exact_table_rows("tbl_1_n", "ni", 10)),
        [("你", 110), ("妮", 100), ("拟", 10),]
    );
    assert_eq!(db.find_weight("ni'hao", "你好"), Some(90));
    assert_eq!(
        words(&db.query_initial("ni", 10)),
        [("你", 110), ("妮", 100), ("您", 50), ("拟", 10),]
    );
    assert_eq!(
        words(&db.query_longer_phrases(&["ni".into(), "hao".into()], 1, 10)),
        [("你好呀", 100), ("你好吗", 80),]
    );
    let expected = [("拟好", 150), ("你好", 90)];
    assert_eq!(words(&db.query_jianpin_codes(&["nh".into()], 10)), expected);
    assert_eq!(
        words(&db.query_segments_keyed_flat(&["n".into(), "h".into()], 10, QuerySource::Quanpin)),
        expected
    );
}

#[test]
fn layered_pinyin_readings_and_continuations() {
    let dir = tempfile::tempdir().unwrap();
    let db = open_pinyin(dir.path(), SharedUserOverlay::default());
    assert!(db.han_char_exists("妮"));
    let known = db.query_next_words("你", "ni", 10);
    assert_eq!(words(&known), [("好呀", 100), ("好", 90), ("好吗", 80)]);
    let inferred = db.query_next_words("你", "", 10);
    assert!(inferred.iter().any(|row| row.value == "猫"));
    assert!(inferred.iter().any(|row| row.value == "好吗"));
}

#[test]
fn layered_pinyin_overlay_has_final_weight_and_deletes_both_layers() {
    let dir = tempfile::tempdir().unwrap();
    let overlay = SharedUserOverlay::default();
    let db = open_pinyin(dir.path(), overlay.clone());
    let mut data = UserOverlayData::default();
    let table = data.pinyin.entry("tbl_1_n".into()).or_default();
    table.deleted.insert(OverlayPair("ni".into(), "妮".into()));
    table.upserts.push(PinyinOverlayRow {
        key: "ni".into(),
        value: "你".into(),
        weight: 1,
        jp: "n".into(),
    });
    data.pinyin
        .entry("tbl_2_n".into())
        .or_default()
        .deleted
        .insert(OverlayPair("ni'hao".into(), "拟好".into()));
    overlay.replace(data);
    assert!(!db.han_char_exists("妮"));
    assert_eq!(db.find_weight("ni", "妮"), None);
    assert_eq!(db.find_weight("ni", "你"), Some(1));
    assert_eq!(
        words(&db.query_exact_table_rows("tbl_1_n", "ni", 1)),
        [("拟", 10)]
    );
    assert_eq!(
        words(&db.query_jianpin_codes(&["nh".into()], 10)),
        [("你好", 90)]
    );
}

#[test]
fn layered_english_prefix_exact_keypad_and_overlay() {
    let dir = tempfile::tempdir().unwrap();
    let base = dir.path().join("msime-english.db");
    let extra = dir.path().join("extra.mmap");
    fs::write(base.with_extension("mmap"), english_image()).unwrap();
    fs::write(
        &extra,
        english_rows_image(&[
            ("hello", "hello", 130),
            ("hello", "Hello", 150),
            ("helm", "Helm", 120),
        ]),
    )
    .unwrap();
    let overlay = SharedUserOverlay::default();
    let dict = EnglishDictionary::open_with_extra_mmap(
        &base,
        None,
        None,
        overlay.clone(),
        true,
        Some(&extra),
    );
    let query = || {
        dict.query_prefix("he", 10)
            .into_iter()
            .map(|r| (r.word.into_string(), r.weight))
            .collect::<Vec<_>>()
    };
    assert_eq!(
        query(),
        [
            ("Hello".into(), 150),
            ("hello".into(), 130),
            ("Helm".into(), 120),
            ("help".into(), 90)
        ]
    );
    assert_eq!(dict.query_exact("hello").unwrap().word, "Hello");
    let keypad = || {
        let mut items = Vec::new();
        dict.append_keypad_prefix("he", "hel*", 4, 1, &mut items, 1);
        items.pop().unwrap().word.into_string()
    };
    assert_eq!(keypad(), "Helm");
    assert!(dict.keypad_prefix_rows("he", "hel*", 3).is_none());
    let mut data = UserOverlayData::default();
    data.english
        .deleted
        .insert(OverlayPair("hello".into(), "Hello".into()));
    data.english
        .deleted
        .insert(OverlayPair("helm".into(), "Helm".into()));
    data.english
        .upserts
        .push(super::overlay::EnglishOverlayRow {
            word: "hello".into(),
            display: "hello".into(),
            weight: 1,
        });
    overlay.replace(data);
    assert_eq!(query(), [("help".into(), 90), ("hello".into(), 1)]);
    assert_eq!(dict.query_exact("hello").unwrap().weight, 1);
    assert_eq!(keypad(), "help");
}

#[test]
fn layered_mmap_misses_apply_overlay_before_limit() {
    let dir = tempfile::tempdir().unwrap();
    let pinyin = dir.path().join("pinyin.db");
    let english = dir.path().join("english.db");
    let extra = dir.path().join("pack.mmap");
    let overlay = SharedUserOverlay::default();
    let mut data = UserOverlayData::default();
    data.pinyin
        .entry("tbl_1_n".into())
        .or_default()
        .upserts
        .push(PinyinOverlayRow {
            key: "ni".into(),
            value: "你".into(),
            weight: 1,
            jp: "n".into(),
        });
    data.english
        .upserts
        .push(super::overlay::EnglishOverlayRow {
            word: "hello".into(),
            display: "hello".into(),
            weight: 1,
        });
    overlay.replace(data);
    fs::write(pinyin.with_extension("mmap"), pinyin_rows_image(BASE)).unwrap();
    fs::write(&extra, pinyin_rows_image(&[("hao", "好", 100)])).unwrap();
    let db = PinyinDatabase::open_with_extra_mmap(&pinyin, true, overlay.clone(), Some(&extra));
    assert_eq!(
        words(&db.query_exact_table_rows("tbl_1_n", "ni", 1)),
        [("拟", 10)]
    );
    fs::write(english.with_extension("mmap"), english_image()).unwrap();
    let english_extra = dir.path().join("english-extra.mmap");
    fs::write(
        &english_extra,
        english_rows_image(&[("world", "World", 10)]),
    )
    .unwrap();
    let en = EnglishDictionary::open_with_extra_mmap(
        &english,
        None,
        None,
        overlay,
        true,
        Some(&english_extra),
    );
    assert_eq!(en.query_prefix("he", 1)[0].word, "help");
}

#[test]
fn layered_mmap_keeps_legacy_sqlite_fallback() {
    let dir = tempfile::tempdir().unwrap();
    let pinyin = super::fixtures::pinyin_db(dir.path(), &[("tbl_1_n", "ni", "拟", 8)]);
    let extra = dir.path().join("pack.mmap");
    fs::write(&extra, pinyin_rows_image(EXTRA)).unwrap();
    let db = PinyinDatabase::open_with_extra_mmap(
        &pinyin,
        true,
        SharedUserOverlay::default(),
        Some(&extra),
    );
    assert_eq!(
        words(&db.query_exact_table_rows("tbl_1_n", "ni", 10)),
        [("拟", 8)]
    );
    let missing = dir.path().join("missing.db");
    let db = PinyinDatabase::open_with_extra_mmap(
        &missing,
        true,
        SharedUserOverlay::default(),
        Some(&extra),
    );
    assert!(db.is_open());
    assert_eq!(db.find_weight("ni", "你"), Some(110));
}

#[test]
fn layered_invalid_images_fall_back_to_base() {
    let dir = tempfile::tempdir().unwrap();
    let base = dir.path().join("msime-pinyin.db");
    fs::write(base.with_extension("mmap"), pinyin_rows_image(BASE)).unwrap();
    let english = dir.path().join("msime-english.db");
    fs::write(english.with_extension("mmap"), english_image()).unwrap();
    let extra = dir.path().join("extra.mmap");
    let check = || {
        let pinyin = PinyinDatabase::open_with_extra_mmap(
            &base,
            true,
            SharedUserOverlay::default(),
            Some(&extra),
        );
        assert!(pinyin.extra_mmap.is_none());
        assert_eq!(pinyin.find_weight("ni", "你"), Some(100));
        let en = EnglishDictionary::open_with_extra_mmap(
            &english,
            None,
            None,
            SharedUserOverlay::default(),
            true,
            Some(&extra),
        );
        assert_eq!(en.query_exact("hello").unwrap().weight, 100);
    };
    check();
    for mut bytes in [
        pinyin_rows_image(EXTRA),
        english_rows_image(&[("hello", "hello", 150)]),
    ] {
        fs::write(&extra, &bytes[..bytes.len() - 1]).unwrap();
        check();
        let last = bytes.last_mut().unwrap();
        *last ^= 1;
        fs::write(&extra, &bytes).unwrap();
        check();
    }
    #[cfg(unix)]
    {
        fs::remove_file(&extra).unwrap();
        let target = dir.path().join("target.mmap");
        for bytes in [
            pinyin_rows_image(EXTRA),
            english_rows_image(&[("hello", "hello", 150)]),
        ] {
            fs::write(&target, bytes).unwrap();
            std::os::unix::fs::symlink(&target, &extra).unwrap();
            check();
            fs::remove_file(&extra).unwrap();
        }
    }
}

#[test]
fn layered_quick_phrases_in_prefix_mode_and_exact_composition() {
    use super::mmap_tests::pinyin_image_with_quick_phrases;

    let dir = tempfile::tempdir().unwrap();
    let mut options = mmap_only_options(dir.path(), &english_image());
    let pack = dir.path().join("pack");
    fs::create_dir(&pack).unwrap();
    fs::write(
        dir.path().join("msime-pinyin.mmap"),
        pinyin_image_with_quick_phrases(BASE, &[("ni", "合成一", 100)]),
    )
    .unwrap();
    fs::write(
        pack.join("msime-pinyin.mmap"),
        pinyin_image_with_quick_phrases(EXTRA, &[("ni", "合成一", 200), ("nin", "合成二", 150)]),
    )
    .unwrap();
    options.extra_dictionaries = pack;
    options.quick_phrase_candidates = true;
    let mut session = Session::new(options).unwrap();
    assert!(session.character(b'K', true).handled);
    for byte in b"ni" {
        assert!(session.character(*byte, false).handled);
    }
    let quick = |s: &Session| {
        s.snapshot()
            .candidates
            .into_iter()
            .filter(|r| r.source == crate::CandidateSource::QuickPhrase)
            .map(|r| (r.word.into_string(), r.weight))
            .collect::<Vec<_>>()
    };
    assert_eq!(
        quick(&session),
        [("合成一".into(), 200), ("合成二".into(), 150)]
    );
    session.command(Command::Cancel);
    for byte in b"ni" {
        assert!(session.character(*byte, false).handled);
    }
    assert_eq!(quick(&session), [("合成一".into(), 200)]);
}

#[test]
fn layered_session_reopens_with_another_extra_pack() {
    let dir = tempfile::tempdir().unwrap();
    let options = mmap_only_options(dir.path(), &english_image());
    let mut invalid = options.clone();
    invalid.extra_dictionaries = "relative".into();
    assert!(Session::new(invalid).is_err());

    let mut sessions = Vec::new();
    for (index, word) in ["妮", "霓"].into_iter().enumerate() {
        let mut options = options.clone();
        let pack = dir.path().join(format!("pack{index}"));
        fs::create_dir(&pack).unwrap();
        fs::write(
            pack.join("msime-pinyin.mmap"),
            pinyin_rows_image(&[("ni", word, 200)]),
        )
        .unwrap();
        fs::write(
            pack.join("msime-english.mmap"),
            english_rows_image(&[("hello", "HELLO", 200)]),
        )
        .unwrap();
        options.extra_dictionaries = pack.clone();
        let mut session = Session::new(options).unwrap();
        for byte in b"ni" {
            assert!(session.character(*byte, false).handled);
        }
        assert!(session.snapshot().candidates.iter().any(|r| r.word == word));
        let other = if index == 0 { "霓" } else { "妮" };
        assert!(!session
            .snapshot()
            .candidates
            .iter()
            .any(|r| r.word == other));
        session.command(Command::Cancel);
        session.set_dedicated_english(true);
        for byte in b"hello" {
            assert!(session.character(*byte, false).handled);
        }
        assert!(session
            .snapshot()
            .candidates
            .iter()
            .any(|r| r.word == "HELLO"));
        session.command(Command::Cancel);
        session.set_key_grid(Some(KeyGrid::NineKey));
        for byte in b"43556" {
            assert!(session.character(*byte, false).handled);
        }
        assert!(session
            .snapshot()
            .candidates
            .iter()
            .any(|r| r.word == "HELLO"));
        assert_eq!(fs::read_dir(pack).unwrap().count(), 2);
        sessions.push(session);
    }
    assert_eq!(
        fs::read(dir.path().join("msime-english.mmap")).unwrap(),
        english_image()
    );
    assert_eq!(
        fs::read(dir.path().join("msime-pinyin.mmap")).unwrap(),
        super::mmap_tests::pinyin_image()
    );
}

#[test]
fn layered_pinyin_misses_match_single_layer_allocations() {
    use crate::ime::personal_rerank::allocations::count;

    let dir = tempfile::tempdir().unwrap();
    let dual = open_pinyin(dir.path(), SharedUserOverlay::default());
    let base = dir.path().join("msime-pinyin.db");
    let single = PinyinDatabase::open_with_options(&base, true, SharedUserOverlay::default());
    for (table, key, expected_rows) in [("tbl_1_n", "ninr", 0), ("tbl_1_w", "wo", 1)] {
        let (single_rows, single_allocs) = count(|| single.query_exact_table_rows(table, key, 8));
        let (dual_rows, dual_allocs) = count(|| dual.query_exact_table_rows(table, key, 8));
        assert_eq!(single_rows.len(), expected_rows);
        assert_eq!(single_rows, dual_rows);
        assert_eq!(single_allocs, dual_allocs);
    }
}

#[test]
fn layered_mmap_perf_probe() {
    let dir = tempfile::tempdir().unwrap();
    let base = dir.path().join("msime-pinyin.db");
    let extra = dir.path().join("extra.mmap");
    let keys: Vec<_> = (0..50_000u32)
        .map(|n| {
            String::from_utf8(vec![
                b'n',
                b'a' + (n / 17576) as u8,
                b'a' + (n / 676 % 26) as u8,
                b'a' + (n / 26 % 26) as u8,
                b'a' + (n % 26) as u8,
            ])
            .unwrap()
        })
        .collect();
    let rows: Vec<_> = keys.iter().map(|key| (key.as_str(), "你", 100)).collect();
    fs::write(&extra, pinyin_rows_image(&rows)).unwrap();
    let mut base_rows: Vec<_> = rows.iter().step_by(200).map(|r| (r.0, "拟", 80)).collect();
    let misses: Vec<_> = keys
        .iter()
        .step_by(200)
        .map(|key| format!("{key}z"))
        .collect();
    base_rows.extend(misses.iter().map(|key| (key.as_str(), "拟", 80)));
    fs::write(base.with_extension("mmap"), pinyin_rows_image(&base_rows)).unwrap();
    let single = PinyinDatabase::open_with_options(&base, true, SharedUserOverlay::default());
    let dual = PinyinDatabase::open_with_extra_mmap(
        &base,
        true,
        SharedUserOverlay::default(),
        Some(&extra),
    );
    assert!(dual.extra_mmap.is_some());
    let queries: Vec<_> = keys
        .iter()
        .step_by(200)
        .zip(&misses)
        .flat_map(|(hit, miss)| [hit, miss])
        .collect();
    assert_eq!(queries.len(), 500);
    for (label, dictionary) in [("single-mmap", single), ("dual-mmap", dual)] {
        for key in &queries {
            black_box(dictionary.query_exact_table_rows("tbl_1_n", key, 10));
        }
        let mut timings: Vec<_> = queries
            .iter()
            .map(|key| {
                let start = Instant::now();
                let rows =
                    black_box(dictionary.query_exact_table_rows("tbl_1_n", black_box(key), 10));
                let elapsed = start.elapsed().as_nanos();
                black_box(rows);
                elapsed
            })
            .collect();
        timings.sort_unstable();
        println!(
            "{label}: {} queries, P50 {:.3} us, P95 {:.3} us",
            timings.len(),
            timings[249] as f64 / 1000.0,
            timings[474] as f64 / 1000.0
        );
    }
}
