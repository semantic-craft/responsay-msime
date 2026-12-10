//! 九键快路径缓存与延迟刷新辅助。
//!
//! `NineKeyFastCache` 缓存完整刷新后的候选、左列拼写、读音、裁决标记与整句种子，
//! 仅在所有状态版本（词库、覆盖层、个人模型、固定位置、词库缓存代数）完全一致时命中，
//! 使重复前 1–3 键、退格与解除锁定在 O(1) 内返回。

use std::cmp::Reverse;
use std::num::NonZeroUsize;

use lru::LruCache;

use super::{
    agrees_with_locked, is_han_phrase, leading_rank, push_ranked, reading_syllable_count,
    take_candidate_canonical_pinyin, CoveredDigits, KeyGrid, LeadingMap, RankKey,
};
use crate::quanpin::dictionary::NineKeyPathRow;
use crate::types::{CandidateSource, SharedString, WordItem};

/// 快路径 LRU 容量：覆盖高频短前缀、1–3 键开局与当前句退格路径。
pub(super) const FAST_CACHE_CAPACITY: usize = 128;

/// 状态版本指纹：任何一项变化即整表失效，避免陈旧候选泄露。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct FastCacheVersions {
    pub(super) data_version: Option<i64>,
    pub(super) personal_version: u64,
    pub(super) dict_cache_generation: u64,
    pub(super) position_generation: u64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct FastCacheKey {
    digits: String,
    locked: Vec<String>,
    splits: Vec<usize>,
    initial: Option<u8>,
    single_character: bool,
    strokes: String,
    /// 长串是否有整句种子参与切分；防止无种子突击刷新污染有种子逐键结果。
    seeded: bool,
}

impl FastCacheKey {
    #[allow(clippy::too_many_arguments)]
    fn matches(
        &self,
        digits: &str,
        locked: &[String],
        splits: &[usize],
        initial: Option<u8>,
        single_character: bool,
        strokes: &str,
        seeded: bool,
    ) -> bool {
        self.digits == digits
            && self.initial == initial
            && self.single_character == single_character
            && self.seeded == seeded
            && self.strokes == strokes
            && self.locked.as_slice() == locked
            && self.splits.as_slice() == splits
    }
}

pub(super) struct FastCacheEntry {
    key: FastCacheKey,
    pub(super) candidates: Vec<WordItem>,
    pub(super) spellings: Vec<String>,
    pub(super) reading: String,
    pub(super) contests: Vec<u8>,
    pub(super) sentence_seeds: Vec<String>,
    pub(super) completions_discounted: bool,
}

pub(super) struct NineKeyFastCache {
    versions: Option<FastCacheVersions>,
    entries: LruCache<u64, FastCacheEntry>,
}

impl Default for NineKeyFastCache {
    fn default() -> Self {
        Self::new(FAST_CACHE_CAPACITY)
    }
}

impl NineKeyFastCache {
    pub(super) fn new(capacity: usize) -> Self {
        let cap = NonZeroUsize::new(capacity.max(1)).expect("non-zero capacity");
        Self {
            versions: None,
            entries: LruCache::new(cap),
        }
    }

    pub(super) fn clear(&mut self) {
        self.versions = None;
        self.entries.clear();
    }

    /// 校验外部状态版本；版本变化或只读外不可查版本时清空缓存。
    pub(super) fn sync_versions(&mut self, versions: Option<FastCacheVersions>) -> bool {
        let Some(versions) = versions else {
            self.clear();
            return false;
        };
        if versions.data_version.is_none() {
            self.clear();
            return false;
        }
        if self.versions != Some(versions) {
            self.entries.clear();
            self.versions = Some(versions);
        }
        true
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn get(
        &mut self,
        digits: &str,
        locked: &[String],
        splits: &[usize],
        initial: Option<u8>,
        single_character: bool,
        strokes: &str,
        seeded: bool,
    ) -> Option<&FastCacheEntry> {
        if self.entries.is_empty() {
            return None;
        }
        let hash = hash_fast_key(
            digits,
            locked,
            splits,
            initial,
            single_character,
            strokes,
            seeded,
        );
        let entry = self.entries.get(&hash)?;
        entry
            .key
            .matches(
                digits,
                locked,
                splits,
                initial,
                single_character,
                strokes,
                seeded,
            )
            .then_some(entry)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn insert(
        &mut self,
        versions: FastCacheVersions,
        digits: &str,
        locked: &[String],
        splits: &[usize],
        initial: Option<u8>,
        single_character: bool,
        strokes: &str,
        seeded: bool,
        candidates: &[WordItem],
        spellings: &[String],
        reading: &str,
        contests: &[u8],
        sentence_seeds: &[String],
        completions_discounted: bool,
    ) {
        if versions.data_version.is_none() {
            return;
        }
        if self.versions != Some(versions) {
            self.entries.clear();
            self.versions = Some(versions);
        }
        let hash = hash_fast_key(
            digits,
            locked,
            splits,
            initial,
            single_character,
            strokes,
            seeded,
        );
        let entry = FastCacheEntry {
            key: FastCacheKey {
                digits: digits.to_owned(),
                locked: locked.to_vec(),
                splits: splits.to_vec(),
                initial,
                single_character,
                strokes: strokes.to_owned(),
                seeded,
            },
            candidates: candidates.to_vec(),
            spellings: spellings.to_vec(),
            reading: reading.to_owned(),
            contests: contests.to_vec(),
            sentence_seeds: sentence_seeds.to_vec(),
            completions_discounted,
        };
        self.entries.put(hash, entry);
    }
}

fn hash_fast_key(
    digits: &str,
    locked: &[String],
    splits: &[usize],
    initial: Option<u8>,
    single_character: bool,
    strokes: &str,
    seeded: bool,
) -> u64 {
    const OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
    const PRIME: u64 = 0x0000_0100_0000_01b3;
    let mut state = OFFSET;
    let mut mix = |bytes: &[u8]| {
        for &byte in bytes {
            state = (state ^ u64::from(byte)).wrapping_mul(PRIME);
        }
        state = (state ^ 0xff).wrapping_mul(PRIME);
    };
    mix(digits.as_bytes());
    mix(&(locked.len() as u64).to_le_bytes());
    for part in locked {
        mix(part.as_bytes());
    }
    mix(&(splits.len() as u64).to_le_bytes());
    for &split in splits {
        mix(&(split as u64).to_le_bytes());
    }
    mix(&[
        initial.unwrap_or(0),
        u8::from(initial.is_some()),
        u8::from(single_character),
        u8::from(seeded),
    ]);
    mix(strokes.as_bytes());
    state
}

/// 单条路径直通筛选的只读上下文。
pub(super) struct FastPathContext<'a> {
    pub(super) grid: KeyGrid,
    pub(super) window: &'a str,
    pub(super) locked_key: &'a str,
    pub(super) locked_len_syllables: usize,
    pub(super) full_len: usize,
    pub(super) initial: Option<u8>,
    pub(super) single_char_only: bool,
    pub(super) prefer_exact: bool,
    pub(super) initials_lead: bool,
}

/// 接纳九键直通路径吐出的借用词条行或整句行，在分配 `WordItem` 前完成主导淘汰。
#[inline]
pub(super) fn accept_path_row(
    item: NineKeyPathRow<'_>,
    ctx: &FastPathContext<'_>,
    covered_digits: &mut CoveredDigits<'_>,
    candidates: &mut Vec<WordItem>,
    leading: &mut LeadingMap,
) {
    match item {
        NineKeyPathRow::Dict(row, partial_segmentation) => {
            if ctx.single_char_only && is_han_phrase(&row.value) {
                return;
            }
            let canonical = if row.key.is_empty() {
                partial_segmentation
            } else {
                row.key.as_str()
            };
            if reading_syllable_count(canonical) > ctx.full_len {
                return;
            }
            if !agrees_with_locked(canonical, ctx.locked_key) {
                return;
            }
            if let Some(letter) = ctx.initial {
                let next = canonical
                    .split('\'')
                    .nth(ctx.locked_len_syllables)
                    .and_then(|syllable| syllable.as_bytes().first());
                if next != Some(&letter) {
                    return;
                }
            }
            let Some(covered) = ctx.grid.matching_code_prefix_len(canonical, ctx.window) else {
                return;
            };
            let completion = ctx.prefer_exact && ctx.grid.reading_code_len(canonical) > covered;
            let is_init = covered >= 2
                && reading_syllable_count(canonical) == covered
                && canonical.bytes().filter(u8::is_ascii_lowercase).count() > covered;
            let key_rank: RankKey = (
                Reverse(covered),
                false,
                is_init != ctx.initials_lead,
                completion,
                false,
                Reverse(row.weight),
            );
            if let Some(best) = leading_rank(leading, candidates, &row.value) {
                if best <= key_rank {
                    return;
                }
            }
            let candidate = WordItem {
                pinyin: covered_digits.prefix(covered),
                canonical_pinyin: SharedString::from(canonical),
                word: SharedString::from(row.value.as_str()),
                weight: row.weight,
                source: CandidateSource::Database,
                ..WordItem::default()
            };
            push_ranked(
                candidates,
                leading,
                candidate,
                ctx.prefer_exact,
                ctx.initials_lead,
                ctx.grid,
            );
        }
        NineKeyPathRow::Sentence(mut candidate) => {
            if ctx.single_char_only && is_han_phrase(&candidate.word) {
                return;
            }
            let canonical = take_candidate_canonical_pinyin(&mut candidate);
            if reading_syllable_count(&canonical) > ctx.full_len {
                return;
            }
            if !agrees_with_locked(&canonical, ctx.locked_key) {
                return;
            }
            if let Some(letter) = ctx.initial {
                let next = canonical
                    .split('\'')
                    .nth(ctx.locked_len_syllables)
                    .and_then(|syllable| syllable.as_bytes().first());
                if next != Some(&letter) {
                    return;
                }
            }
            let Some(covered) = ctx.grid.matching_code_prefix_len(&canonical, ctx.window) else {
                return;
            };
            candidate.pinyin = covered_digits.prefix(covered);
            candidate.canonical_pinyin = canonical;
            push_ranked(
                candidates,
                leading,
                candidate,
                ctx.prefer_exact,
                ctx.initials_lead,
                ctx.grid,
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::session::{Session, SessionOptions};
    use crate::types::{Command, FirstPageRows, SchemeSet, SchemeType};
    use crate::RuntimePaths;

    fn make_mmap_nine_key_session(dir: &std::path::Path) -> Session {
        let rows = [
            ("ni", "你", 10_000),
            ("ni", "拟", 2_000),
            ("hao", "好", 10_000),
            ("hao", "号", 5_000),
            ("ni'hao", "你好", 50_000),
            ("ni'hao", "拟好", 1_000),
            ("jin", "今", 9_000),
            ("jin", "进", 6_000),
            ("tian", "天", 9_500),
            ("qi", "气", 8_500),
            ("hen", "很", 8_000),
            ("jin'tian", "今天", 45_000),
            ("tian'qi", "天气", 40_000),
            ("hen'hao", "很好", 35_000),
        ];
        let db_path = crate::dictionary::mmap_tests::rows_fixture(dir, &rows);
        // 删除 SQLite 文件以强制走只读 mmap 路径。
        let _ = std::fs::remove_file(&db_path);
        let mut options = SessionOptions::new(RuntimePaths {
            resources: dir.to_path_buf(),
            dictionaries: dir.to_path_buf(),
            user_data: dir.join("user"),
            cache: dir.join("cache"),
        });
        options.scheme = SchemeType::Quanpin;
        options.enabled_schemes = SchemeSet::of(&[SchemeType::Quanpin]);
        options.learning = false;
        options.personal_context = false;
        options.next_word_prediction = false;
        options.first_page_rows = 6;
        let mut session = Session::new(options).expect("打开只读 mmap 会话");
        session.set_key_grid(Some(KeyGrid::NineKey));
        session
    }

    fn candidate_signature(snap: &crate::SessionSnapshot) -> Vec<(String, String, String, i64)> {
        snap.candidates
            .iter()
            .map(|c| {
                (
                    c.word.as_str().to_owned(),
                    c.pinyin.as_str().to_owned(),
                    c.canonical_pinyin.as_str().to_owned(),
                    c.weight,
                )
            })
            .collect()
    }

    #[test]
    fn fast_cache_hits_and_invalidates_on_version_or_seed_change() {
        let mut cache = NineKeyFastCache::new(2);
        let v1 = FastCacheVersions {
            data_version: Some(1),
            personal_version: 1,
            dict_cache_generation: 1,
            position_generation: 1,
        };
        let row = WordItem {
            word: SharedString::from("你好"),
            pinyin: SharedString::from("64426"),
            canonical_pinyin: SharedString::from("ni'hao"),
            weight: 100,
            source: CandidateSource::Database,
            ..WordItem::default()
        };
        assert!(cache.sync_versions(Some(v1)));
        cache.insert(
            v1,
            "64426",
            &[],
            &[],
            None,
            false,
            "",
            false,
            std::slice::from_ref(&row),
            &["ni".to_owned()],
            "ni'hao",
            &[0],
            &["ni'hao".to_owned()],
            false,
        );
        // 同键命中，不同 seeded 标记不串表。
        let hit = cache
            .get("64426", &[], &[], None, false, "", false)
            .expect("应命中快缓存");
        assert_eq!(hit.candidates[0].word.as_str(), "你好");
        assert!(cache
            .get("64426", &[], &[], None, false, "", true)
            .is_none());

        // 任一版本指纹变动都必须整表失效。
        for next in [
            FastCacheVersions {
                data_version: Some(2),
                ..v1
            },
            FastCacheVersions {
                personal_version: 2,
                ..v1
            },
            FastCacheVersions {
                dict_cache_generation: 2,
                ..v1
            },
            FastCacheVersions {
                position_generation: 2,
                ..v1
            },
        ] {
            let mut copy = NineKeyFastCache::new(4);
            copy.insert(
                v1,
                "64426",
                &[],
                &[],
                None,
                false,
                "",
                false,
                std::slice::from_ref(&row),
                &["ni".to_owned()],
                "ni'hao",
                &[0],
                &[],
                false,
            );
            assert!(copy.sync_versions(Some(next)));
            assert!(copy
                .get("64426", &[], &[], None, false, "", false)
                .is_none());
        }
    }

    #[test]
    fn deferred_nine_key_burst_matches_character_by_character() {
        let dir = tempfile::tempdir().unwrap();
        let mut baseline = make_mmap_nine_key_session(dir.path());
        let mut burst = make_mmap_nine_key_session(dir.path());
        let mut deferred_flush = make_mmap_nine_key_session(dir.path());

        let digits = b"5468426842674";
        for (idx, &ch) in digits.iter().enumerate() {
            assert!(baseline.character(ch, false).handled);
            assert!(
                burst
                    .character_with_defer(ch, false, idx + 1 < digits.len())
                    .handled
            );
            assert!(deferred_flush.character_with_defer(ch, false, true).handled);
            if idx + 1 < digits.len() {
                assert!(burst.has_deferred_candidates());
                assert!(deferred_flush.has_deferred_candidates());
                let preview = deferred_flush.deferred_display_snapshot();
                assert_eq!(preview.editing_text.len(), idx + 1);
                assert!(deferred_flush.has_deferred_candidates());
            }
        }
        assert!(!burst.has_deferred_candidates());
        assert!(deferred_flush.has_deferred_candidates());
        deferred_flush.flush_deferred_candidates();
        assert!(!deferred_flush.has_deferred_candidates());

        let base_snap = baseline.display_snapshot();
        let burst_snap = burst.display_snapshot();
        let flush_snap = deferred_flush.display_snapshot();

        assert!(!base_snap.candidates.is_empty());
        assert_eq!(
            candidate_signature(&burst_snap),
            candidate_signature(&base_snap)
        );
        assert_eq!(
            candidate_signature(&flush_snap),
            candidate_signature(&base_snap)
        );
        assert_eq!(burst_snap.nine_key_spellings, base_snap.nine_key_spellings);
        assert_eq!(flush_snap.nine_key_spellings, base_snap.nine_key_spellings);
        assert_eq!(burst_snap.nine_key_reading, base_snap.nine_key_reading);
        assert_eq!(flush_snap.nine_key_reading, base_snap.nine_key_reading);
        assert_eq!(burst_snap.editing_text, base_snap.editing_text);
        assert_eq!(flush_snap.editing_text, base_snap.editing_text);
        assert_eq!(burst_snap.preedit, base_snap.preedit);
        assert_eq!(flush_snap.preedit, base_snap.preedit);

        // 验证命令、选词、锁定左列拼写、标点与取消都会正确结算延迟态。
        for ch in b"64426" {
            deferred_flush.character_with_defer(*ch, false, true);
        }
        assert!(deferred_flush.has_deferred_candidates());
        deferred_flush.command(Command::Cancel);
        assert!(!deferred_flush.has_deferred_candidates());
        assert!(deferred_flush.display_snapshot().editing_text.is_empty());

        for ch in b"64426" {
            deferred_flush.character_with_defer(*ch, false, true);
        }
        assert!(deferred_flush.command(Command::Backspace).handled);
        assert!(!deferred_flush.has_deferred_candidates());
        assert_eq!(deferred_flush.display_snapshot().editing_text, "6442");

        deferred_flush.character_with_defer(b'6', false, true);
        assert!(deferred_flush.choose_nine_key_spelling(0).handled);
        assert!(!deferred_flush.has_deferred_candidates());

        deferred_flush.command(Command::Cancel);
        for ch in b"64426" {
            deferred_flush.character_with_defer(*ch, false, true);
        }
        let chosen = deferred_flush.select(0);
        assert!(chosen.handled);
        assert!(!deferred_flush.has_deferred_candidates());
        assert_eq!(chosen.commit.as_deref(), Some("你好"));

        for ch in b"64426" {
            deferred_flush.character_with_defer(*ch, false, true);
        }
        let punct = deferred_flush.punctuation(b',');
        assert!(punct.handled);
        assert!(!deferred_flush.has_deferred_candidates());
        assert!(punct
            .commit
            .as_deref()
            .is_some_and(|c| c.starts_with("你好")));
    }

    #[test]
    fn fast_cache_hits_on_backspace_and_invalidates_on_overlay_grid_and_options() {
        let dir = tempfile::tempdir().unwrap();
        let mut session = make_mmap_nine_key_session(dir.path());
        let mut fresh = make_mmap_nine_key_session(dir.path());

        for ch in b"64426" {
            session.character(*ch, false);
            fresh.character(*ch, false);
        }
        let full_snap = session.display_snapshot();
        assert_eq!(full_snap.candidates[0].word.as_str(), "你好");

        // 退格回 64 再补齐 426，命中快缓存且与无缓存会话完全一致。
        for _ in 0..3 {
            session.command(Command::Backspace);
        }
        let short_snap = session.display_snapshot();
        assert_eq!(short_snap.editing_text, "64");
        assert!(!short_snap.candidates.is_empty());
        for ch in b"426" {
            session.character(*ch, false);
        }
        assert_eq!(
            candidate_signature(&session.display_snapshot()),
            candidate_signature(&full_snap)
        );

        // 用户覆盖层写入同码更高权重词条时，必须立即失效并返回新词。
        session
            .set_user_overlay_json(
                r#"{"version":1,"entries":[{"dictionary":"pinyin","key":"ni'hao","value":"拟豪","operation":"upsert","weight":999999}]}"#,
            )
            .expect("更新用户覆盖层");
        session.command(Command::Cancel);
        for ch in b"64426" {
            session.character(*ch, false);
        }
        let overlay_snap = session.display_snapshot();
        assert_eq!(overlay_snap.candidates[0].word.as_str(), "拟豪");

        // 选项与布局切换及显式重置缓存均须清空快缓存。
        session.set_first_page_rows(FirstPageRows::new(9));
        session.reset_cache();
        session.set_key_grid(Some(KeyGrid::FourteenKey));
        session.set_key_grid(Some(KeyGrid::NineKey));
        session.command(Command::Cancel);
        for ch in b"64426" {
            session.character(*ch, false);
        }
        assert_eq!(
            session.display_snapshot().candidates[0].word.as_str(),
            "拟豪"
        );
    }

    #[test]
    fn visit_nine_key_path_revisits_prefix_when_later_path_has_larger_full_len() {
        let dir = tempfile::tempdir().unwrap();
        let rows = [
            ("ni", "你", 10_000),
            ("hao", "好", 9_000),
            ("ma", "吗", 8_000),
            ("ni'hao", "你好", 40_000),
            ("ni'hao'ma", "你好吗", 60_000),
        ];
        let db_path = crate::dictionary::mmap_tests::rows_fixture(dir.path(), &rows);
        let _ = std::fs::remove_file(&db_path);
        let mut dict = crate::quanpin::dictionary::QuanpinDictionary::new_with_options(
            &RuntimePaths {
                resources: dir.path().to_path_buf(),
                dictionaries: dir.path().to_path_buf(),
                user_data: dir.path().join("user"),
                cache: dir.path().join("cache"),
            },
            true,
            crate::nine_key::SharedUserOverlay::default(),
        );
        dict.configure_nine_key_caches();

        let mut queried_prefixes = std::collections::HashMap::new();
        let mut seen_short = 0usize;
        dict.visit_nine_key_path(
            &[],
            &["ni".to_owned(), "hao".to_owned()],
            "ni'hao",
            &mut queried_prefixes,
            |row| {
                if matches!(row, NineKeyPathRow::Dict(_, seg) if seg == "ni'hao") {
                    seen_short += 1;
                }
            },
        );
        assert!(seen_short > 0);
        assert_eq!(queried_prefixes.get("ni'hao").map(|&(_, len)| len), Some(2));

        // 相同或更短 full_len 再次经过 `ni'hao` 时跳过重复访问。
        let mut seen_same = 0usize;
        dict.visit_nine_key_path(
            &[],
            &["ni".to_owned(), "hao".to_owned()],
            "ni'hao",
            &mut queried_prefixes,
            |row| {
                if matches!(row, NineKeyPathRow::Dict(_, seg) if seg == "ni'hao") {
                    seen_same += 1;
                }
            },
        );
        assert_eq!(seen_same, 0);

        // 更长路径（full_len = 3）经过 `ni'hao` 时必须重新透传，确保不漏掉更长补全候选。
        let mut seen_longer = 0usize;
        dict.visit_nine_key_path(
            &[],
            &["ni".to_owned(), "hao".to_owned(), "ma".to_owned()],
            "ni'hao'ma",
            &mut queried_prefixes,
            |row| {
                if matches!(row, NineKeyPathRow::Dict(_, seg) if seg == "ni'hao") {
                    seen_longer += 1;
                }
            },
        );
        assert_eq!(seen_longer, seen_short);
        assert_eq!(queried_prefixes.get("ni'hao").map(|&(_, len)| len), Some(3));
    }
}
