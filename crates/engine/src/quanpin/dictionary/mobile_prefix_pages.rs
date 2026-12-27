//! 只读全拼在逐键重复查询同一批词典行。单字母展开页仍按原 FIFO 淘汰，
//! 此处只保留与显示、纠错、模型、用户选择无关的普通词典页。
use crate::dictionary::DictRow;
use crate::shared_string::SharedString;
use crate::types::{CandidateSource, WordItem};
use std::collections::VecDeque;
use std::mem::size_of;

const MAX_PAGES: usize = 16;
const MAX_KEY_BYTES: usize = 128;
const MAX_ROWS: usize = 512;
const MAX_PAGE_BYTES: usize = 64 * 1024;
const MAX_CACHED_BYTES: usize = 128 * 1024;

struct Page {
    key: String,
    bytes: usize,
    rows: Vec<WordItem>,
}

#[derive(Default)]
pub(super) struct MobilePrefixPages {
    pages: VecDeque<Page>,
    bytes: usize,
    version: Option<i64>,
    pub(super) active: bool,
}

impl MobilePrefixPages {
    pub(super) fn clear(&mut self) {
        self.pages = VecDeque::new();
        self.bytes = 0;
    }

    pub(super) fn begin(&mut self, version: Option<i64>) {
        let enabled =
            std::env::var_os("RESPONSAY_NO_MOBILE_PREFIX_CACHE").as_deref() != Some("1".as_ref());
        self.refresh(version, enabled);
    }

    fn refresh(&mut self, version: Option<i64>, enabled: bool) {
        self.active = enabled && version.is_some();
        if !self.active || self.version != version {
            self.clear();
        }
        self.version = version;
    }

    pub(super) fn accepts(&self, key: &str, segmentation: &str) -> bool {
        self.active && key.len() > 1 && key.len() <= MAX_KEY_BYTES && key == segmentation
    }

    pub(super) fn get(&self, key: &str) -> Option<&Vec<WordItem>> {
        self.pages.iter().find(|p| p.key == key).map(|p| &p.rows)
    }

    pub(super) fn insert(&mut self, key: &str, rows: &[WordItem]) -> bool {
        let Some(bytes) = page_bytes(key, rows) else {
            return false;
        };
        while self.pages.len() >= MAX_PAGES || self.bytes + bytes > MAX_CACHED_BYTES {
            let Some(old) = self.pages.pop_front() else {
                return false;
            };
            self.bytes -= old.bytes;
        }
        self.pages.push_back(Page {
            key: key.into(),
            bytes,
            rows: rows.to_vec(),
        });
        self.bytes += bytes;
        true
    }
}

// 统计 Rust 请求的行、键、Arc 头与字符串缓冲区。与查词页同时持有的
// 同一份词面按整份计算；每页只有一个共享的输入拼音。分配器取整另计。
fn shared_bytes(s: &SharedString) -> usize {
    2 * size_of::<usize>() + size_of::<String>() + s.capacity()
}

fn page_bytes(key: &str, rows: &[WordItem]) -> Option<usize> {
    if rows.len() > MAX_ROWS {
        return None;
    }
    let mut bytes = size_of::<Page>() + key.len() + std::mem::size_of_val(rows);
    if let Some(first) = rows.first() {
        bytes += shared_bytes(&first.pinyin);
        for row in rows {
            bytes += shared_bytes(&row.word);
            if !row.canonical_pinyin.shares_storage_with(&first.pinyin) {
                bytes += shared_bytes(&row.canonical_pinyin);
            }
            if !row.pinyin.shares_storage_with(&first.pinyin) {
                bytes += shared_bytes(&row.pinyin);
            }
            if bytes > MAX_PAGE_BYTES {
                return None;
            }
        }
    }
    Some(bytes)
}

// 与 matched_items 逐字段相同。SharedString 写时复制，改写候选不会改动缓存。
pub(super) fn shared_items(
    rows: impl IntoIterator<Item = DictRow>,
    matched_code: &str,
) -> Vec<WordItem> {
    let mut code: Option<SharedString> = None;
    rows.into_iter()
        .map(|row| {
            let pinyin = code.get_or_insert_with(|| matched_code.into());
            WordItem {
                pinyin: pinyin.clone(),
                canonical_pinyin: if row.key == matched_code {
                    pinyin.clone()
                } else {
                    row.key.into()
                },
                word: row.value.into(),
                weight: row.weight,
                source: CandidateSource::Database,
                ..WordItem::default()
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::super::{matched_items, QuanpinDictionary};
    use super::*;
    use crate::dictionary::overlay::SharedUserOverlay;
    use crate::{RuntimePaths, SchemeSet, SchemeType, Session, SessionOptions};

    fn fixture() -> (tempfile::TempDir, RuntimePaths) {
        let dir = tempfile::tempdir().unwrap();
        let words: Vec<_> = (0..30)
            .map(|i| char::from_u32(0x4e00 + i).unwrap().to_string())
            .collect();
        let mut rows: Vec<_> = words
            .iter()
            .enumerate()
            .map(|(i, w)| ("ni", w.as_str(), 100 - i as i64))
            .collect();
        rows.extend([("ni'hao", "你好", 150), ("hao", "好", 60), ("wo", "我", 30)]);
        crate::dictionary::mmap_tests::rows_fixture(dir.path(), &rows);
        let paths = RuntimePaths {
            resources: dir.path().into(),
            dictionaries: dir.path().into(),
            user_data: dir.path().join("user"),
            cache: dir.path().join("cache"),
        };
        (dir, paths)
    }

    #[test]
    fn default_is_off_and_expanded_initial_is_evicted_on_schedule() {
        let (_dir, paths) = fixture();
        let mut db =
            QuanpinDictionary::new_with_options(&paths, true, SharedUserOverlay::default());
        assert!(db.mobile_prefix_pages.is_none());
        let mut writable =
            QuanpinDictionary::new_with_options(&paths, false, SharedUserOverlay::default());
        writable.set_mobile_prefix_cache(true);
        assert!(writable.mobile_prefix_pages.is_none());
        db.set_mobile_prefix_cache(true);
        db.mobile_prefix_pages
            .as_mut()
            .unwrap()
            .refresh(Some(0), true);
        let get = |db: &mut QuanpinDictionary, code: &str| {
            db.query_single_path(code, code, &[code.to_owned()])
        };
        let mut first = get(&mut db, "ni");
        assert_eq!(first.len(), 30);
        let before = first.clone();
        first[0].word.push('改');
        let mut abbreviated = get(&mut db, "n");
        assert_eq!(abbreviated.len(), 24);
        assert!(db.expand_initial_candidates("n", "n", 0, "n", &mut abbreviated));
        assert_eq!(abbreviated.len(), 30);
        drop(get(&mut db, "hao"));
        assert_eq!(get(&mut db, "n").len(), 30);
        assert_eq!(get(&mut db, "ni"), before);
        assert_eq!(get(&mut db, "n").len(), 24);
        assert!(db.mobile_prefix_pages.as_ref().unwrap().get("n").is_none());
        db.reset_cache();
        assert!(db.mobile_prefix_pages.as_ref().unwrap().pages.is_empty());
        assert!(first[0].word.ends_with('改'));
        db.set_mobile_prefix_cache(false);
        assert!(db.mobile_prefix_pages.is_none());
        db.set_mobile_prefix_cache(true);
        db.configure_nine_key_caches();
        assert!(db.mobile_prefix_pages.is_none());
    }

    #[test]
    fn cached_rows_are_ordinary_and_writes_are_independent() {
        let rows = vec![
            DictRow {
                key: "ni".into(),
                value: "你".into(),
                weight: 100,
            },
            DictRow {
                key: "ni'hao".into(),
                value: "你好".into(),
                weight: 2,
            },
        ];
        let expected = matched_items(rows.clone(), "ni");
        let mut got = shared_items(rows, "ni");
        assert_eq!(got, expected);
        assert!(got[0].pinyin.shares_storage_with(&got[1].pinyin));
        assert!(got[0].pinyin.shares_storage_with(&got[0].canonical_pinyin));
        assert!(!got[1].pinyin.shares_storage_with(&got[1].canonical_pinyin));
        let mut pages = MobilePrefixPages::default();
        pages.refresh(Some(1), true);
        assert!(pages.insert("ni", &got));
        got[0].pinyin.clear();
        got[1].word.push('改');
        assert_eq!(pages.get("ni"), Some(&expected));
        pages.refresh(Some(2), true);
        assert!(pages.get("ni").is_none());
        assert!(pages.insert("ni", &got));
        pages.refresh(Some(2), false);
        assert!(pages.get("ni").is_none());
        assert!(!pages.accepts("ni", "ni"));
        pages.refresh(None, true);
        assert!(!pages.active);
    }

    #[test]
    fn capped_by_row_count_bytes_and_fifo_age() {
        let mut pages = MobilePrefixPages::default();
        pages.refresh(Some(0), true);
        assert!(!pages.accepts("n", "n"));
        assert!(!pages.accepts("ni", ""));
        assert!(!pages.accepts(
            &"a".repeat(MAX_KEY_BYTES + 1),
            &"a".repeat(MAX_KEY_BYTES + 1)
        ));
        for i in 0..MAX_PAGES + 2 {
            let key = format!("ni{i}");
            assert!(pages.insert(&key, &[]));
            assert!(pages.pages.len() <= MAX_PAGES);
            assert!(pages.bytes <= MAX_CACHED_BYTES);
        }
        assert!(pages.get("ni0").is_none());
        let mut row = WordItem::new("ni", "你", 1, CandidateSource::Database, "ni");
        assert!(!pages.insert("long", &vec![row.clone(); MAX_ROWS + 1]));
        row.word = "a".repeat(MAX_PAGE_BYTES).into();
        assert!(!pages.insert("long", &[row]));
        for i in 0..12 {
            let r = WordItem::new(
                "ni",
                "字".repeat(16 * 1024),
                1,
                CandidateSource::Database,
                "ni",
            );
            assert!(pages.insert(&format!("ni{i}"), &[r]));
            assert!(pages.bytes <= MAX_CACHED_BYTES);
        }
        assert!(pages.pages.len() < 3);
    }

    #[test]
    fn session_and_overlay_replacements_cannot_reuse_old_rows() {
        let (_dir, paths) = fixture();
        let create = || {
            let mut options = SessionOptions::new(paths.clone());
            options.learning = false;
            options.personal_context = false;
            options.enabled_schemes = SchemeSet::of(&[SchemeType::Quanpin]);
            let mut session = Session::new(options).unwrap();
            session.set_mobile_prefix_cache(true);
            for b in b"nihao" {
                session.character(*b, false);
            }
            session
        };
        let mut first = create();
        let baseline = first.display_snapshot().candidates;
        assert!(!baseline.is_empty());
        first.set_user_overlay_json(r#"{"version":1,"entries":[{"dictionary":"pinyin","key":"ni'hao","value":"合成个人词","operation":"upsert","weight":999999999}]}"#).unwrap();
        assert_eq!(first.display_snapshot().candidates[0].word, "合成个人词");
        assert_eq!(create().display_snapshot().candidates, baseline);
        first
            .set_user_overlay_json(r#"{"version":1,"entries":[]}"#)
            .unwrap();
        assert_eq!(first.display_snapshot().candidates, baseline);
        first.set_mobile_prefix_cache(false);
        first.recompute_candidates();
        assert_eq!(first.display_snapshot().candidates, baseline);
    }

    #[test]
    fn dynamic_rollback_preserves_query_and_skips_extra_pages() {
        const CHILD: &str = "MSIME_PREFIX_CACHE_CHILD";
        if std::env::var_os(CHILD).is_none() {
            for toggle in ["0", "1"] {
                let output=std::process::Command::new(std::env::current_exe().unwrap())
                    .arg("mobile_prefix_pages::tests::dynamic_rollback_preserves_query_and_skips_extra_pages")
                    .env(CHILD,"1")
                    .env("RESPONSAY_NO_MOBILE_PREFIX_CACHE",toggle)
                    .output().unwrap();
                assert!(
                    output.status.success(),
                    "{} {}",
                    String::from_utf8_lossy(&output.stdout),
                    String::from_utf8_lossy(&output.stderr)
                );
                assert!(String::from_utf8_lossy(&output.stdout).contains("1 passed"));
            }
            return;
        }
        let (_dir, paths) = fixture();
        let mut old =
            QuanpinDictionary::new_with_options(&paths, true, SharedUserOverlay::default());
        let mut new =
            QuanpinDictionary::new_with_options(&paths, true, SharedUserOverlay::default());
        new.set_mobile_prefix_cache(true);
        for (raw, segmentation) in [
            ("ni", "ni"),
            ("nihao", "ni'hao"),
            ("hao", "hao"),
            ("ni", "ni"),
        ] {
            assert_eq!(
                new.query(raw, segmentation, 0, Default::default()),
                old.query(raw, segmentation, 0, Default::default())
            );
        }
        let pages = new.mobile_prefix_pages.as_ref().unwrap();
        let off = std::env::var("RESPONSAY_NO_MOBILE_PREFIX_CACHE").unwrap() == "1";
        assert_eq!(pages.active, !off);
        assert_eq!(pages.pages.is_empty(), off);
    }
}
