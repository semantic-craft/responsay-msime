use super::{english_mmap::MmapEnglishStore, pinyin_mmap::MmapPinyinStore};

#[test]
fn malformed_images_fail_closed() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("bad.mmap");
    for len in 0..512 {
        std::fs::write(&path, vec![0xff; len]).unwrap();
        assert!(MmapPinyinStore::open(&path).is_err());
        assert!(MmapEnglishStore::open(&path).is_err());
    }
}

use super::{
    english::EnglishDictionary,
    fixtures,
    overlay::{SharedUserOverlay, UserOverlayData},
    pinyin::PinyinDatabase,
};
use crate::{format::mmap as f, pinyin::jianpin::QuerySource};
use sha2::{Digest, Sha256};
pub(super) fn words(out: &mut Vec<u8>, values: &[usize]) {
    for v in values {
        out.extend_from_slice(&(*v as u32).to_le_bytes());
    }
}
pub(super) fn image(magic: &[u8; 4], sections: &[Vec<u8>]) -> Vec<u8> {
    let mut out = vec![0; 64 + sections.len() * 16];
    for (i, s) in sections.iter().enumerate() {
        out.resize(out.len().next_multiple_of(8), 0);
        let at = 64 + i * 16;
        let offset = out.len() as u64;
        out[at..at + 8].copy_from_slice(&offset.to_le_bytes());
        out[at + 8..at + 16].copy_from_slice(&(s.len() as u64).to_le_bytes());
        out.extend(s);
    }
    out.resize(out.len().next_multiple_of(8), 0);
    let len = out.len() as u64;
    out[..4].copy_from_slice(magic);
    out[4..8].copy_from_slice(&1u32.to_le_bytes());
    out[8..16].copy_from_slice(&len.to_le_bytes());
    out[16..20].copy_from_slice(&(sections.len() as u32).to_le_bytes());
    seal(&mut out);
    out
}
fn seal(out: &mut [u8]) {
    let mut c = !0u32;
    for b in &out[64..] {
        c ^= u32::from(*b);
        for _ in 0..8 {
            c = (c >> 1) ^ (0xedb88320 & 0u32.wrapping_sub(c & 1));
        }
    }
    out[20..24].copy_from_slice(&(!c).to_le_bytes());
    let hash = Sha256::digest(&out[64..]);
    out[24..56].copy_from_slice(&hash);
}
pub(super) fn pinyin_image() -> Vec<u8> {
    // 手算的两键、三词夹具，目录按桶号、键字节排序。
    let mut s: [Vec<u8>; 14] = std::array::from_fn(|_| Vec::new());
    words(&mut s[0], &[0, 0]);
    for b in 0..208 {
        let a = usize::from(b > 13) + usize::from(b > 39);
        let z = usize::from(b >= 13) + usize::from(b >= 39);
        words(&mut s[1], &[a, z]);
    }
    s[2] = b"nini'hao".to_vec();
    words(&mut s[3], &[0, 0, 100, 2, 1, 90, 8, 3, 0]);
    s[5] = "你你好拟好".as_bytes().to_vec();
    words(&mut s[4], &[7, 100, (3 << 8) | 13, 90, (9 << 8) | 13, 80]);
    words(&mut s[6], &['你' as usize, 0, u32::MAX as usize, 1]);
    words(&mut s[7], &[0, 0]);
    s[8] = vec![0, b'n', 1, b'n', b'h'];
    words(&mut s[9], &[0, 0, 2, 1, 5, 3]);
    words(&mut s[10], &[0, 1, 2]);
    words(&mut s[11], &[(3 << 8) | (1 << 4) | 3, 0, 0, 1]);
    words(&mut s[12], &[(3 << 24) | 1]);
    words(&mut s[13], &['你' as usize, 0, 1]);
    image(f::PINYIN_MAGIC, &s)
}

pub(crate) fn rows_fixture(
    dir: &std::path::Path,
    rows: &[(&str, &str, i64)],
) -> std::path::PathBuf {
    let tables: Vec<_> = rows
        .iter()
        .map(|r| {
            crate::format::build_table_name(&r.0.split('\'').map(str::to_owned).collect::<Vec<_>>())
                .unwrap()
        })
        .collect();
    let sql_rows: Vec<_> = rows
        .iter()
        .zip(&tables)
        .map(|(r, t)| (t.as_str(), r.0, r.1, r.2))
        .collect();
    let path = fixtures::pinyin_db(dir, &sql_rows);
    std::fs::write(path.with_extension("mmap"), pinyin_rows_image(rows)).unwrap();
    path
}

pub(super) fn pinyin_rows_image(rows: &[(&str, &str, i64)]) -> Vec<u8> {
    pinyin_image_with_quick_phrases(rows, &[])
}

pub(super) fn pinyin_image_with_quick_phrases(
    rows: &[(&str, &str, i64)],
    quick: &[(&str, &str, i64)],
) -> Vec<u8> {
    let mut rows = rows.to_vec();
    let bucket = |key: &str| {
        (key.split('\'').count().min(8) - 1) * 26 + usize::from(key.as_bytes()[0] - b'a')
    };
    rows.sort_by(|a, b| {
        bucket(a.0)
            .cmp(&bucket(b.0))
            .then(a.0.cmp(b.0))
            .then(b.2.cmp(&a.2))
    });
    let mut s: [Vec<u8>; 14] = std::array::from_fn(|_| Vec::new());
    words(&mut s[0], &[0, quick.len()]);
    for &(key, value, weight) in quick {
        words(&mut s[0], &[key.len(), value.len(), weight as usize]);
        s[0].extend(key.bytes());
        s[0].extend(value.bytes());
    }
    let mut key_count = 0;
    let mut readings = std::collections::BTreeMap::<_, Vec<_>>::new();
    let mut jianpin = std::collections::BTreeMap::<_, Vec<_>>::new();
    let mut continuations = std::collections::BTreeMap::<_, Vec<_>>::new();
    for b in 0..208 {
        let start = key_count;
        for (index, r) in rows.iter().enumerate().filter(|(_, r)| bucket(r.0) == b) {
            if index == 0 || rows[index - 1].0 != r.0 {
                let offset = s[2].len();
                words(&mut s[3], &[offset, index, r.2 as usize]);
                s[2].extend(r.0.as_bytes());
                key_count += 1;
            }
            let packed =
                (s[5].len() << 8) | (r.1.len() << 1) | usize::from(crate::text::is_all_han(r.1));
            words(&mut s[4], &[packed, r.2 as usize]);
            let value_offset = s[5].len();
            s[5].extend(r.1.as_bytes());
            let segments: Vec<_> = r.0.split('\'').collect();
            if let [c] = r.1.chars().collect::<Vec<_>>().as_slice() {
                readings.entry(*c).or_default().push((key_count - 1, index));
            }
            let code: Vec<_> = std::iter::once((segments.len().min(8) - 1) as u8)
                .chain(segments.iter().map(|part| part.as_bytes()[0]))
                .collect();
            jianpin.entry(code).or_default().push(index);
            if segments.len() > 1 && crate::text::is_all_han(r.1) {
                if let Some((end, _)) = r.1.char_indices().nth(1) {
                    continuations
                        .entry(&r.1[..end])
                        .or_default()
                        .push((value_offset, ((segments[0].len() + 1) << 24) | index));
                }
            }
        }
        words(&mut s[1], &[start, key_count]);
    }
    let key_bytes = s[2].len();
    words(&mut s[3], &[key_bytes, rows.len(), 0]);
    for (character, rows) in readings {
        let start = s[7].len() / 8;
        words(&mut s[6], &[character as usize, start]);
        for (key, post) in rows {
            words(&mut s[7], &[key, post]);
        }
    }
    let readings_end = s[7].len() / 8;
    words(&mut s[6], &[u32::MAX as usize, readings_end]);
    for (code, mut posts) in jianpin {
        let offset = s[8].len();
        let start = s[10].len() / 4;
        words(&mut s[9], &[offset, start]);
        s[8].extend(code);
        posts.sort_by_key(|&post| std::cmp::Reverse(rows[post].2));
        words(&mut s[10], &posts);
    }
    let (code_end, jianpin_end) = (s[8].len(), s[10].len() / 4);
    words(&mut s[9], &[code_end, jianpin_end]);
    for (index, (prefix, mut posts)) in continuations.into_iter().enumerate() {
        let start = s[12].len() / 4;
        words(&mut s[11], &[(posts[0].0 << 8) | 16 | prefix.len(), start]);
        words(
            &mut s[13],
            &[prefix.chars().next().unwrap() as usize, index, index + 1],
        );
        posts.sort_by_key(|&(_, packed)| std::cmp::Reverse(rows[packed & 0xffffff].2));
        for (_, packed) in posts.into_iter().take(f::ASSOC_LIMIT) {
            words(&mut s[12], &[packed]);
        }
    }
    let assoc_end = s[12].len() / 4;
    words(&mut s[11], &[0, assoc_end]);
    image(f::PINYIN_MAGIC, &s)
}

#[test]
fn mmap_grid_tail_completions_match_sqlite_with_overlay() {
    let dir = tempfile::tempdir().unwrap();
    let key = "ni'hao'ni'ha";
    let path = rows_fixture(
        dir.path(),
        &[
            (key, "你好你哈", 300),
            ("ni'hao'ni'hai", "你好你海", 200),
            ("ni'hao'ni'hao", "你好你好", 100),
            ("ni'hao'ni'he", "你好你和", 400),
        ],
    );
    let overlay = SharedUserOverlay::default();
    let mmap = PinyinDatabase::open_with_options(&path, true, overlay.clone());
    let sqlite = PinyinDatabase::open_with_options(&path, false, overlay.clone());
    assert!(mmap.mmap.is_some());
    let segments = key.split('\'').map(str::to_owned).collect::<Vec<_>>();
    for updated in [false, true] {
        if updated {
            let mut data = UserOverlayData::default();
            let table = data.pinyin.entry("tbl_4_n".into()).or_default();
            table.deleted.insert(super::overlay::OverlayPair(
                "ni'hao'ni'hai".into(),
                "你好你海".into(),
            ));
            table.upserts.push(super::overlay::PinyinOverlayRow {
                key: "ni'hao'ni'hao".into(),
                jp: "nhnh".into(),
                value: "你好你好".into(),
                weight: 1,
            });
            table.upserts.push(super::overlay::PinyinOverlayRow {
                key: "ni'hao'ni'hang".into(),
                jp: "nhnh".into(),
                value: "你好你行".into(),
                weight: 500,
            });
            overlay.replace(data);
        }
        let expected = sqlite.query_grid_tail_completions(&segments, key);
        assert_eq!(
            expected
                .iter()
                .map(|r| r.value.as_str())
                .collect::<Vec<_>>(),
            if updated {
                vec!["你好你行", "你好你好"]
            } else {
                vec!["你好你海", "你好你好"]
            }
        );
        assert_eq!(mmap.query_grid_tail_completions(&segments, key), expected);
    }
}

#[test]
fn mmap_predictions_reject_non_han_overlay_suffixes() {
    let dir = tempfile::tempdir().unwrap();
    let path = fixture(dir.path());
    let overlay = SharedUserOverlay::default();
    let mut data = UserOverlayData::default();
    data.pinyin
        .entry("tbl_2_n".into())
        .or_default()
        .upserts
        .push(super::overlay::PinyinOverlayRow {
            key: "ni'hao".into(),
            jp: "nh".into(),
            value: "你A".into(),
            weight: 500,
        });
    overlay.replace(data);
    let mmap = PinyinDatabase::open_with_options(&path, true, overlay.clone());
    let sqlite = PinyinDatabase::open_with_options(&path, false, overlay);
    assert_eq!(
        mmap.query_next_words("你", "ni", 16),
        sqlite.query_next_words("你", "ni", 16)
    );
}
#[test]
fn exact_mmap_rows_match_filtered_prefix_for_all_display_variants() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("english.mmap");
    std::fs::write(
        &path,
        english_rows_image(&[
            ("a", "A", 1),
            ("ha", "Ha", 2),
            ("he", "He", 1),
            ("hello", "hello", 20),
            ("hello", "HELLO", 20),
            ("hello", "Hello", 10),
            ("helloworld", "HelloWorld", 999),
            ("help", "Help", i64::MAX as u64),
            ("z", "Z", 1),
        ]),
    )
    .unwrap();
    let store = MmapEnglishStore::open(&path).unwrap();
    store.verify_integrity().unwrap();
    for word in [
        "a",
        "ha",
        "he",
        "hel",
        "hello",
        "hellow",
        "helloworld",
        "help",
        "hep",
        "z",
        "zz",
        "",
        "A",
        "中",
    ] {
        let expected: Vec<_> = store
            .prefix(word)
            .into_iter()
            .filter(|r| r.0 == word)
            .collect();
        assert_eq!(store.exact(word), expected, "{word}");
    }
}

pub(super) fn english_image() -> Vec<u8> {
    english_image_with_weight(100)
}

fn english_image_with_weight(hello_weight: u64) -> Vec<u8> {
    english_rows_image(&[("hello", "hello", hello_weight), ("help", "help", 90)])
}

pub(super) fn english_rows_image(rows: &[(&str, &str, u64)]) -> Vec<u8> {
    let mut rows = rows.to_vec();
    rows.sort_by(|a, b| a.0.cmp(b.0).then_with(|| b.2.cmp(&a.2)).then(a.1.cmp(b.1)));
    let mut s: [Vec<u8>; 4] = std::array::from_fn(|_| Vec::new());
    let mut end = 0;
    for bucket in 0..65536 {
        let start = end;
        while let Some(&(word, display, weight)) = rows.get(end) {
            let key = word.as_bytes();
            if usize::from(key[0]) * 256 + usize::from(*key.get(1).unwrap_or(&0)) != bucket {
                break;
            }
            let word_ref = (s[1].len() << 8) | word.len();
            let display_ref = (s[2].len() << 8) | display.len();
            s[1].extend(word.bytes());
            s[2].extend(display.bytes());
            words(&mut s[3], &[word_ref, display_ref]);
            s[3].extend(weight.to_le_bytes());
            end += 1;
        }
        words(&mut s[0], &[start, end]);
    }
    assert_eq!(end, rows.len());
    image(f::ENGLISH_MAGIC, &s)
}

pub(super) fn mmap_only_options(root: &std::path::Path, english: &[u8]) -> crate::SessionOptions {
    use crate::{assets, RuntimePaths, SchemeSet, SchemeType, SessionOptions};

    let pinyin = pinyin_image();
    for (name, bytes) in [
        (assets::MAIN_DICTIONARY, pinyin.as_slice()),
        (assets::ENGLISH_DICTIONARY, english),
    ] {
        std::fs::write(root.join(name).with_extension("mmap"), bytes).unwrap();
    }
    let mut options = SessionOptions::new(RuntimePaths {
        resources: root.join("resources"),
        dictionaries: root.to_owned(),
        user_data: root.join("user"),
        cache: root.join("cache"),
    });
    options.scheme = SchemeType::Quanpin;
    options.enabled_schemes = SchemeSet::of(&[SchemeType::Quanpin]);
    options.learning = false;
    options.personal_context = false;
    options.english.mixed_candidates = true;
    options.next_word_prediction = true;
    options.learn_typed_spellings_on_enter = true;
    options
}

fn assert_only_mmaps(root: &std::path::Path) {
    let mut names: Vec<_> = std::fs::read_dir(root)
        .unwrap()
        .map(|entry| entry.unwrap().file_name())
        .collect();
    names.sort();
    assert_eq!(names, ["msime-english.mmap", "msime-pinyin.mmap"]);
}

#[test]
fn mmap_only_session_decodes_and_predicts_across_key_grids() {
    use crate::{CandidateSource, Command, KeyGrid, Session};

    fn type_text(session: &mut Session, grid: Option<KeyGrid>, text: &str) {
        for byte in text.bytes() {
            let result = match grid {
                Some(KeyGrid::NineKey) => {
                    session.character(KeyGrid::NineKey.code_of(byte).unwrap(), false)
                }
                Some(KeyGrid::FourteenKey) => session.grid_key(byte),
                _ => session.character(byte, false),
            };
            assert!(result.handled, "{grid:?} {text}");
        }
    }

    let dir = tempfile::tempdir().unwrap();
    let mut session = Session::new(mmap_only_options(
        dir.path(),
        &english_image_with_weight(10_000_000),
    ))
    .unwrap();
    let find = |session: &Session, word, source| {
        let snapshot = session.snapshot();
        snapshot
            .candidates
            .iter()
            .position(|row| row.word == word && row.source == source)
            .unwrap_or_else(|| panic!("缺少 {word}：{:?}", snapshot.candidates))
    };
    type_text(&mut session, None, "nihao");
    find(&session, "你好", CandidateSource::Database);
    session.command(Command::Cancel);
    type_text(&mut session, None, "ni");
    let index = find(&session, "你", CandidateSource::Database);
    assert_eq!(session.select(index).commit.as_deref(), Some("你"));
    assert!(session.snapshot().prediction);
    assert!(session
        .snapshot()
        .candidates
        .iter()
        .any(|row| row.word == "好"));

    type_text(&mut session, None, "hello");
    find(&session, "hello", CandidateSource::EnglishDictionary);
    session.command(Command::Cancel);
    type_text(&mut session, None, "nihello");
    find(&session, "你hello", CandidateSource::Generated);
    session.set_dedicated_english(true);
    type_text(&mut session, None, "hell");
    find(&session, "hello", CandidateSource::EnglishDictionary);
    session.set_dedicated_english(false);

    for grid in [KeyGrid::FourteenKey, KeyGrid::NineKey] {
        session.set_key_grid(Some(grid));
        type_text(&mut session, Some(grid), "nihao");
        find(&session, "你好", CandidateSource::Database);
        session.command(Command::Cancel);
        type_text(&mut session, Some(grid), "hello");
        find(&session, "hello", CandidateSource::EnglishDictionary);
    }

    session.set_dedicated_english(true);
    type_text(&mut session, Some(KeyGrid::NineKey), "hello");
    find(&session, "hello", CandidateSource::EnglishDictionary);
    assert_only_mmaps(dir.path());
    #[cfg(target_os = "linux")]
    {
        let root = dir.path().canonicalize().unwrap();
        for fd in std::fs::read_dir("/proc/self/fd").unwrap().flatten() {
            if let Ok(path) = std::fs::read_link(fd.path()) {
                assert!(
                    !path.starts_with(&root) || !path.to_string_lossy().contains(".db"),
                    "仍持有 SQLite 文件：{}",
                    path.display()
                );
            }
        }
    }
}

#[test]
fn mmap_only_session_commits_raw_english_without_creating_sqlite() {
    let dir = tempfile::tempdir().unwrap();
    let mut session = crate::Session::new(mmap_only_options(dir.path(), &english_image())).unwrap();
    for dedicated in [false, true] {
        session.set_dedicated_english(dedicated);
        for byte in b"zyzzyva" {
            assert!(session.character(*byte, false).handled);
        }
        let result = session.command(crate::Command::CommitRaw);
        assert_eq!(result.commit.as_deref(), Some("zyzzyva"));
        assert_only_mmaps(dir.path());
        assert_eq!(result.diagnostic, None);
    }
}

#[test]
fn mmap_english_grid_retries_after_an_unreadable_file() {
    use crate::{assets, Command, KeyGrid, Session};

    let dir = tempfile::tempdir().unwrap();
    let mut session = Session::new(mmap_only_options(dir.path(), b"truncated")).unwrap();
    session.set_key_grid(Some(KeyGrid::NineKey));
    session.set_dedicated_english(true);
    let has_hello = |session: &mut Session| {
        for byte in b"43556" {
            assert!(session.character(*byte, false).handled);
        }
        session
            .snapshot()
            .candidates
            .iter()
            .any(|row| row.word == "hello")
    };
    assert!(!has_hello(&mut session));
    session.command(Command::Cancel);
    let path = dir
        .path()
        .join(assets::ENGLISH_DICTIONARY)
        .with_extension("mmap");
    std::fs::write(path, english_image()).unwrap();
    assert!(has_hello(&mut session));
    assert_only_mmaps(dir.path());
}

#[test]
fn mmap_keypad_filters_and_ranks_before_limiting_with_overlay() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("msime-english.db");
    std::fs::write(path.with_extension("mmap"), english_image()).unwrap();
    let overlay = SharedUserOverlay::default();
    let dictionary = EnglishDictionary::open_with_options(&path, None, None, overlay.clone(), true);
    let query = |pattern| {
        let mut candidates = Vec::new();
        dictionary.append_keypad_prefix("he", pattern, 4, 1, &mut candidates, 1);
        candidates
            .into_iter()
            .map(|row| row.word.into_string())
            .collect::<Vec<_>>()
    };
    assert_eq!(query("hell*"), ["hello"]);
    assert_eq!(query("he*"), ["help"]);
    assert!(dictionary.keypad_prefix_rows("he", "he*", 1).is_none());

    let mut data = UserOverlayData::default();
    data.english
        .deleted
        .insert(super::overlay::OverlayPair("hello".into(), "hello".into()));
    data.english
        .upserts
        .push(super::overlay::EnglishOverlayRow {
            word: "hero".into(),
            display: "Hero".into(),
            weight: 200,
        });
    overlay.replace(data);
    assert_eq!(query("he*"), ["Hero"]);
    let rows = dictionary.keypad_prefix_rows("he", "he*", 2).unwrap();
    assert_eq!(
        rows.iter()
            .map(|row| row.display.as_str())
            .collect::<Vec<_>>(),
        ["Hero", "help"]
    );
}

pub(crate) fn fixture(dir: &std::path::Path) -> std::path::PathBuf {
    let path = fixtures::pinyin_db(
        dir,
        &[
            ("tbl_1_n", "ni", "你", 100),
            ("tbl_2_n", "ni'hao", "你好", 90),
            ("tbl_2_n", "ni'hao", "拟好", 80),
        ],
    );
    std::fs::write(path.with_extension("mmap"), pinyin_image()).unwrap();
    path
}
#[test]
fn valid_images_queries_shared_mapping_and_fallback() {
    let dir = tempfile::tempdir().unwrap();
    let path = fixture(dir.path());
    let overlay = SharedUserOverlay::default();
    let mmap = PinyinDatabase::open_with_options(&path, true, overlay.clone());
    let second = PinyinDatabase::open_with_options(&path, true, overlay.clone());
    assert!(std::sync::Arc::ptr_eq(
        mmap.mmap.as_ref().unwrap(),
        second.mmap.as_ref().unwrap()
    ));
    let sqlite = PinyinDatabase::open_with_options(&path, false, overlay.clone());
    assert!(sqlite.mmap.is_none());
    for query in [
        vec!["ni".to_owned()],
        vec!["ni".into(), "hao".into()],
        vec!["n".into(), "h".into()],
    ] {
        assert_eq!(
            mmap.query_segments_keyed_flat(&query, 24, QuerySource::Quanpin),
            sqlite.query_segments_keyed_flat(&query, 24, QuerySource::Quanpin)
        );
    }
    assert_eq!(mmap.find_weight("ni'hao", "拟好"), Some(80));
    assert!(mmap.han_char_exists("你"));
    let mut deletion = UserOverlayData::default();
    deletion
        .pinyin
        .entry("tbl_2_n".to_owned())
        .or_default()
        .deleted
        .insert(super::overlay::OverlayPair(
            "ni'hao".to_owned(),
            "你好".to_owned(),
        ));
    overlay.replace(deletion);
    for db in [&mmap, &sqlite] {
        assert_eq!(
            db.query_segments_keyed_flat(&["n".into(), "h".into()], 1, QuerySource::Quanpin)[0]
                .value,
            "拟好"
        );
    }
    let mut replaced = UserOverlayData::default();
    replaced
        .pinyin
        .entry("tbl_2_n".into())
        .or_default()
        .upserts
        .push(super::overlay::PinyinOverlayRow {
            key: "ni'hao".into(),
            jp: "nh".into(),
            value: "你好".into(),
            weight: 1,
        });
    overlay.replace(replaced);
    assert_eq!(
        mmap.query_segments_keyed_flat(&["ni".into(), "hao".into()], 1, QuerySource::Quanpin),
        sqlite.query_segments_keyed_flat(&["ni".into(), "hao".into()], 1, QuerySource::Quanpin)
    );
    let mut data = UserOverlayData::default();
    data.pinyin.entry("tbl_2_n".to_owned()).or_default().upserts = (0..8192)
        .map(|i| super::overlay::PinyinOverlayRow {
            key: "ni'hao".to_owned(),
            jp: "nh".to_owned(),
            value: format!("合成{i}"),
            weight: 200 + i,
        })
        .collect();
    overlay.replace(data);
    assert_eq!(
        mmap.query_segments_keyed_flat(&["ni".into(), "hao".into()], 8200, QuerySource::Quanpin),
        sqlite.query_segments_keyed_flat(&["ni".into(), "hao".into()], 8200, QuerySource::Quanpin)
    );
    sqlite.insert_word("ni", "合成回退").unwrap();
    assert_eq!(
        sqlite.find_weight("ni", "合成回退"),
        Some(super::pinyin::INSERTED_WEIGHT)
    );
    drop(mmap);
    drop(second);
    std::fs::write(path.with_extension("mmap"), b"broken").unwrap();
    let fallback = PinyinDatabase::open_with_options(&path, true, SharedUserOverlay::default());
    assert!(fallback.mmap.is_none());
    assert_eq!(fallback.find_weight("ni", "你"), Some(100));
    std::fs::remove_file(path.with_extension("mmap")).unwrap();
    assert!(PinyinDatabase::open_with_options(&path, true, SharedUserOverlay::default()).is_open());
    let english = fixtures::english_db(
        dir.path(),
        &[("hello", "hello", 100), ("help", "help", 90)],
        &[],
        &[],
    );
    std::fs::write(english.with_extension("mmap"), english_image()).unwrap();
    let english_overlay = SharedUserOverlay::default();
    let english_sqlite =
        EnglishDictionary::open_with_options(&english, None, None, english_overlay.clone(), false);
    let english =
        EnglishDictionary::open_with_options(&english, None, None, english_overlay.clone(), true);
    assert_eq!(english.query_prefix("hel", 16)[0].word, "hello");
    assert_eq!(english.query_exact("hello").unwrap().weight, 100);
    let mut data = UserOverlayData::default();
    data.english
        .upserts
        .push(super::overlay::EnglishOverlayRow {
            word: "hello".into(),
            display: "hello".into(),
            weight: 1,
        });
    english_overlay.replace(data);
    let rows = |db: &EnglishDictionary| {
        db.query_prefix("hel", 1)
            .into_iter()
            .map(|r| (r.word, r.weight))
            .collect::<Vec<_>>()
    };
    assert_eq!(rows(&english), rows(&english_sqlite));
    assert!(english.query_prefix("", 16).is_empty());
}
#[test]
fn structural_corruption_with_valid_checksums_is_rejected() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("bad.mmap");
    let good = pinyin_image();
    std::fs::write(&path, &good).unwrap();
    assert!(MmapPinyinStore::open(&path).is_ok());
    // 节表在打开时拒绝；内部结构由完整校验拒绝，即使摘要已重新计算。
    for at in (64..64 + 14 * 16).step_by(8) {
        let mut bytes = good.clone();
        bytes[at..at + 8].copy_from_slice(&u64::MAX.to_le_bytes());
        seal(&mut bytes);
        std::fs::write(&path, bytes).unwrap();
        assert!(MmapPinyinStore::open(&path).is_err(), "offset {at}");
    }
    for section in [1, 3, 4, 6, 7, 9, 10, 11, 12, 13] {
        let at = 64 + section * 16;
        let offset = u64::from_le_bytes(good[at..at + 8].try_into().unwrap()) as usize;
        let mut bytes = good.clone();
        bytes[offset..offset + 4].copy_from_slice(&u32::MAX.to_le_bytes());
        seal(&mut bytes);
        std::fs::write(&path, bytes).unwrap();
        assert!(
            MmapPinyinStore::open(&path)
                .and_then(|store| store.verify_integrity())
                .is_err(),
            "section {section}"
        );
    }
}
#[test]
fn cancellation_stress_keeps_current_edit_and_recovers() {
    use crate::{Command, RuntimePaths, SchemeSet, SchemeType, Session, SessionOptions};
    use std::sync::{
        atomic::{AtomicBool, Ordering},
        Arc,
    };
    let dir = tempfile::tempdir().unwrap();
    fixture(dir.path());
    let mut options = SessionOptions::new(RuntimePaths {
        resources: dir.path().into(),
        dictionaries: dir.path().into(),
        user_data: dir.path().join("user"),
        cache: dir.path().join("cache"),
    });
    options.learning = false;
    options.personal_context = false;
    options.enabled_schemes = SchemeSet::of(&[SchemeType::Quanpin]);
    options.scheme = SchemeType::Quanpin;
    options.autocorrect_types = 7;
    let mut session = Session::new(options).unwrap();
    let token = session.cancel_token();
    let stop = Arc::new(AtomicBool::new(false));
    let worker = {
        let stop = stop.clone();
        std::thread::spawn(move || {
            while !stop.load(Ordering::Relaxed) {
                token.fetch_add(1, Ordering::Relaxed);
                std::thread::sleep(std::time::Duration::from_micros(200));
            }
        })
    };
    for _ in 0..500 {
        for c in b"nihaonihaoxianziawodayoduanhua" {
            session.character_with_defer(*c, false, true);
        }
        session.flush_deferred_candidates();
        assert!(!session.snapshot().editing_text.is_empty());
        session.command(Command::Cancel);
        assert!(session.snapshot().editing_text.is_empty());
    }
    stop.store(true, Ordering::Relaxed);
    worker.join().unwrap();
    for c in b"nihao" {
        session.character(*c, false);
    }
    assert!(session
        .snapshot()
        .candidates
        .iter()
        .any(|r| r.word == "你好"));
}

#[test]
fn long_mmap_sentence_outgrows_the_borrowed_span_page_budget() {
    let dir = tempfile::tempdir().unwrap();
    fixture(dir.path());
    let paths = crate::RuntimePaths {
        resources: dir.path().into(),
        dictionaries: dir.path().into(),
        user_data: dir.path().join("user"),
        cache: dir.path().join("cache"),
    };
    let mut dictionary = crate::quanpin::dictionary::QuanpinDictionary::new_with_options(
        &paths,
        true,
        SharedUserOverlay::default(),
    );
    let association = crate::SentenceAssociationOptions {
        word_lattice: true,
        ..Default::default()
    };
    dictionary.set_sentence_association(association);
    let rows = dictionary.query(
        &"ni".repeat(24),
        &vec!["ni"; 24].join("'"),
        0,
        Default::default(),
    );
    assert!(rows.iter().any(|r| r.word == "你".repeat(24)));
}

#[test]
fn empty_values_and_displays_allowed_by_v1_keep_sqlite_semantics() {
    let dir = tempfile::tempdir().unwrap();
    let mut s: [Vec<u8>; 14] = std::array::from_fn(|_| Vec::new());
    words(&mut s[0], &[0, 0]);
    for b in 0..208 {
        words(&mut s[1], &[usize::from(b > 13), usize::from(b >= 13)]);
    }
    s[2] = b"ni".to_vec();
    words(&mut s[3], &[0, 0, 1, 2, 1, 0]);
    words(&mut s[4], &[0, 1]);
    words(&mut s[6], &[u32::MAX as usize, 0]);
    s[8] = vec![0, b'n'];
    words(&mut s[9], &[0, 0, 2, 1]);
    words(&mut s[10], &[0]);
    words(&mut s[11], &[0, 0]);
    let path = fixtures::pinyin_db(dir.path(), &[("tbl_1_n", "ni", "", 1)]);
    std::fs::write(path.with_extension("mmap"), image(f::PINYIN_MAGIC, &s)).unwrap();
    let pinyin = PinyinDatabase::open_with_options(&path, true, SharedUserOverlay::default());
    assert!(pinyin.mmap.is_some());
    assert_eq!(pinyin.find_weight("ni", ""), Some(1));
    let path = fixtures::english_db(
        dir.path(),
        &[("hello", "", 100), ("help", "help", 90)],
        &[],
        &[],
    );
    let mut bytes = english_image();
    let offset = u64::from_le_bytes(bytes[112..120].try_into().unwrap()) as usize;
    bytes[offset + 4..offset + 8].copy_from_slice(&0u32.to_le_bytes());
    seal(&mut bytes);
    std::fs::write(path.with_extension("mmap"), bytes).unwrap();
    let mapped =
        EnglishDictionary::open_with_options(&path, None, None, SharedUserOverlay::default(), true);
    let sqlite = EnglishDictionary::open_with_options(
        &path,
        None,
        None,
        SharedUserOverlay::default(),
        false,
    );
    let exact = |db: &EnglishDictionary| db.query_exact("hello").map(|r| (r.word, r.weight));
    assert_eq!(exact(&mapped), exact(&sqlite));
    assert_eq!(exact(&mapped), Some(("".into(), 100)));
}

#[test]
fn opening_defers_payload_checks_until_explicit_verification() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("payload.mmap");
    let mut bytes = pinyin_image();
    let at = u64::from_le_bytes(bytes[144..152].try_into().unwrap()) as usize;
    bytes[at] = 0xff;
    std::fs::write(&path, bytes).unwrap();
    let store = MmapPinyinStore::open(&path).expect("打开不应遍历值池或校验摘要");
    assert!(store.range("tbl_1_n", "ni", "nj").is_empty());
    assert!(store.verify_integrity().is_err());
}

fn section(bytes: &[u8], n: usize) -> std::ops::Range<usize> {
    let at = 64 + n * 16;
    let start = u64::from_le_bytes(bytes[at..at + 8].try_into().unwrap()) as usize;
    let len = u64::from_le_bytes(bytes[at + 8..at + 16].try_into().unwrap()) as usize;
    start..start + len
}

#[test]
fn headers_sentinels_buckets_and_metadata_fail_on_open() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("boundary.mmap");
    let good = pinyin_image();
    let mut offsets = vec![0, 4, 8, 16, 56];
    for (s, deltas) in [
        (0, vec![0, 4]),
        (1, vec![0, 13 * 8 + 4]),
        (3, vec![0, 4, 24, 28]),
        (6, vec![4, 8, 12]),
        (9, vec![0, 4, 16, 20]),
        (11, vec![4, 8, 12]),
        (13, vec![4, 8]),
    ] {
        offsets.extend(deltas.into_iter().map(|d| section(&good, s).start + d));
    }
    for at in offsets {
        let mut bytes = good.clone();
        for byte in &mut bytes[at..at + 4] {
            *byte ^= 0xff;
        }
        seal(&mut bytes);
        std::fs::write(&path, bytes).unwrap();
        assert!(MmapPinyinStore::open(&path).is_err(), "offset {at}");
    }
    let english = english_image();
    for at in [
        section(&english, 0).start,
        section(&english, 0).start + 4,
        section(&english, 0).end - 8,
        section(&english, 0).end - 4,
    ] {
        let mut bytes = english.clone();
        for byte in &mut bytes[at..at + 4] {
            *byte ^= 0xff;
        }
        seal(&mut bytes);
        std::fs::write(&path, bytes).unwrap();
        assert!(MmapEnglishStore::open(&path).is_err());
    }
}

fn exercise_pinyin(store: &MmapPinyinStore) {
    for (table, lo, hi, jp) in [
        ("tbl_1_n", "ni", "nj", "n"),
        ("tbl_2_n", "ni'hao", "nj", "nh"),
    ] {
        store.range(table, lo, hi);
        store.jianpin(table, jp);
    }
    store.readings('你');
    store.continuations("你", "ni");
    store.continuations("你", "");
}

#[test]
fn interior_record_corruption_never_panics_in_queries() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("interior.mmap");
    let good = pinyin_image();
    for s in 2..14 {
        let range = section(&good, s);
        for at in range.step_by(4) {
            for value in [0u32, 1, u32::MAX] {
                let mut bytes = good.clone();
                let end = (at + 4).min(section(&good, s).end);
                bytes[at..end].copy_from_slice(&value.to_le_bytes()[..end - at]);
                std::fs::write(&path, bytes).unwrap();
                if let Ok(store) = MmapPinyinStore::open(&path) {
                    exercise_pinyin(&store);
                }
            }
        }
    }
    let good = english_image();
    let bucket = section(&good, 0).start + (usize::from(b'h') * 256 + usize::from(b'e')) * 8;
    let mut offsets = vec![bucket, bucket + 4, bucket + 255 * 8 + 4];
    for s in 1..4 {
        offsets.extend(section(&good, s).step_by(4));
    }
    for at in offsets {
        for value in [0u32, 1, u32::MAX] {
            let mut bytes = good.clone();
            bytes[at..at + 4].copy_from_slice(&value.to_le_bytes());
            std::fs::write(&path, bytes).unwrap();
            let store = MmapEnglishStore::open(&path).unwrap();
            for prefix in ["h", "he", "hello"] {
                store.prefix(prefix);
            }
        }
    }
}

#[test]
fn integrity_checks_crc_sha_padding_and_resealed_interior_rows() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("integrity.mmap");
    let good = pinyin_image();
    std::fs::write(&path, &good).unwrap();
    MmapPinyinStore::open(&path)
        .unwrap()
        .verify_integrity()
        .unwrap();
    for at in [20, 24, section(&good, 3).end, section(&good, 4).start] {
        let mut bytes = good.clone();
        bytes[at] ^= 0xff;
        if at >= 64 {
            seal(&mut bytes);
        }
        std::fs::write(&path, bytes).unwrap();
        let store = MmapPinyinStore::open(&path).unwrap();
        assert!(store.verify_integrity().is_err(), "offset {at}");
        exercise_pinyin(&store);
    }
    let good = english_image();
    std::fs::write(&path, &good).unwrap();
    MmapEnglishStore::open(&path)
        .unwrap()
        .verify_integrity()
        .unwrap();
    for at in [20, 24, section(&good, 3).start, section(&good, 1).start] {
        let mut bytes = good.clone();
        bytes[at] ^= 0xff;
        if at >= 64 {
            seal(&mut bytes);
        }
        std::fs::write(&path, bytes).unwrap();
        let store = MmapEnglishStore::open(&path).unwrap();
        assert!(store.verify_integrity().is_err(), "offset {at}");
        store.prefix("he");
    }
}

#[test]
fn metadata_rejects_invalid_utf8_and_truncated_strings_on_open() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("metadata.mmap");
    let good = pinyin_image();
    let mut sections: Vec<_> = (0..14).map(|n| good[section(&good, n)].to_vec()).collect();
    for (header, text) in [
        (vec![1, 1, 0], vec![0xff]),
        (vec![1, 128, 0], vec![b'a']),
        (vec![0, 1, 1, 1, 1], vec![0xff, b'a']),
        (vec![0, 1, 1, 1, 1], vec![b'a', 0xff]),
        (vec![0, 1, 1, 128, 1], vec![b'a', b'b']),
    ] {
        let mut metadata = Vec::new();
        words(&mut metadata, &header);
        metadata.extend(text);
        sections[0] = metadata;
        std::fs::write(&path, image(f::PINYIN_MAGIC, &sections)).unwrap();
        assert!(MmapPinyinStore::open(&path).is_err());
    }
}

#[test]
fn locally_invalid_keys_and_reverse_targets_are_skipped() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("invalid-row.mmap");
    let mut bytes = pinyin_image();
    let at = section(&bytes, 7).start;
    bytes[at..at + 4].copy_from_slice(&1u32.to_le_bytes());
    bytes[at + 4..at + 8].copy_from_slice(&1u32.to_le_bytes());
    std::fs::write(&path, bytes).unwrap();
    assert!(MmapPinyinStore::open(&path)
        .unwrap()
        .readings('你')
        .is_empty());

    let mut bytes = pinyin_image();
    let at = section(&bytes, 2).start;
    bytes[at] = b'!';
    std::fs::write(&path, bytes).unwrap();
    assert!(MmapPinyinStore::open(&path)
        .unwrap()
        .jianpin("tbl_1_n", "n")
        .is_empty());
}

#[test]
fn unsorted_keys_never_return_rows_below_the_requested_range() {
    let dir = tempfile::tempdir().unwrap();
    let path = rows_fixture(
        dir.path(),
        &[("na", "甲", 3), ("nb", "乙", 2), ("nc", "丙", 1)],
    )
    .with_extension("mmap");
    let mut bytes = std::fs::read(&path).unwrap();
    let at = section(&bytes, 2).end - 2;
    bytes[at..at + 2].copy_from_slice(b"aa");
    std::fs::write(&path, bytes).unwrap();
    let store = MmapPinyinStore::open(&path).unwrap();
    let keys: Vec<_> = store
        .range("tbl_1_n", "na", "nz")
        .into_iter()
        .map(|r| r.key)
        .collect();
    assert_eq!(keys, ["na", "nb"]);
}
