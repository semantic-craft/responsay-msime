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
fn words(out: &mut Vec<u8>, values: &[usize]) {
    for v in values {
        out.extend_from_slice(&(*v as u32).to_le_bytes());
    }
}
fn image(magic: &[u8; 4], sections: &[Vec<u8>]) -> Vec<u8> {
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
fn pinyin_image() -> Vec<u8> {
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
    let mut s: [Vec<u8>; 14] = std::array::from_fn(|_| Vec::new());
    words(&mut s[0], &[0, 0]);
    let mut key_count = 0;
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
            s[5].extend(r.1.as_bytes());
        }
        words(&mut s[1], &[start, key_count]);
    }
    let key_bytes = s[2].len();
    words(&mut s[3], &[key_bytes, rows.len(), 0]);
    words(&mut s[6], &[u32::MAX as usize, 0]);
    words(&mut s[9], &[0, 0]);
    words(&mut s[11], &[0, 0]);
    std::fs::write(path.with_extension("mmap"), image(f::PINYIN_MAGIC, &s)).unwrap();
    path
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
fn english_image() -> Vec<u8> {
    let mut s: [Vec<u8>; 4] = std::array::from_fn(|_| Vec::new());
    let bucket = usize::from(b'h') * 256 + usize::from(b'e');
    for b in 0..65536 {
        words(
            &mut s[0],
            &[2 * usize::from(b > bucket), 2 * usize::from(b >= bucket)],
        );
    }
    s[1] = b"hellohelp".to_vec();
    words(&mut s[3], &[5, 133]);
    s[3].extend(100u64.to_le_bytes());
    words(&mut s[3], &[(5 << 8) | 4, (5 << 8) | 132]);
    s[3].extend(90u64.to_le_bytes());
    image(f::ENGLISH_MAGIC, &s)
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
    // 每个节的长度和偏移、哨兵、引用都必须被校验，而不只依赖 CRC。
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
        assert!(MmapPinyinStore::open(&path).is_err(), "section {section}");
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
