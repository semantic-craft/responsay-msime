//! MSEN v1 的两字节桶和借用字符串池。
use super::mmap_cache::{extra_path_is_trusted, MmapCache};
use super::pinyin_mmap::{bounded_range, check, invalid, Image};
use crate::{error::Result, format::mmap as f};
use std::fs::File;
use std::path::Path;
use std::sync::{Arc, OnceLock};
pub(crate) struct MmapEnglishStore {
    image: Image,
    valid_extra: OnceLock<bool>,
}
impl MmapEnglishStore {
    #[cfg(test)]
    pub(crate) fn open(path: &Path) -> Result<Self> {
        Self::from_file(&crate::paths::open_file_no_follow(path)?)
    }

    fn from_file(file: &File) -> Result<Self> {
        let store = Self {
            image: Image::from_file(file, f::ENGLISH_MAGIC, f::ENGLISH_SECTIONS.len())?,
            valid_extra: OnceLock::new(),
        };
        let m = &store.image;
        check(m.s(0).len() == 65536 * 8 && m.s(3).len().is_multiple_of(16))?;
        let count = m.s(3).len() / 16;
        check(
            m.w(0, 0) == 0
                && m.w(0, 4) <= count
                && m.w(0, 65535 * 8) <= count
                && m.w(0, 65535 * 8 + 4) == count,
        )?;
        Ok(store)
    }
    pub(super) fn shared(path: &Path) -> Option<Arc<Self>> {
        static CACHE: MmapCache<MmapEnglishStore> = MmapCache::new();
        CACHE.open(path, Self::from_file)
    }

    pub(super) fn shared_extra(path: &Path) -> Option<Arc<Self>> {
        if !extra_path_is_trusted(path) {
            return None;
        }
        let store = Self::shared(path)?;
        (*store
            .valid_extra
            .get_or_init(|| store.verify_integrity().is_ok()))
        .then_some(store)
    }

    pub(crate) fn verify_integrity(&self) -> Result<()> {
        self.image.verify_integrity()?;
        let m = &self.image;
        let count = m.s(3).len() / 16;
        let mut end = 0;
        let mut previous = "";
        let mut rank = None;
        for b in 0..65536 {
            let (a, z) = (m.w(0, b * 8), m.w(0, b * 8 + 4));
            check(a == end && z >= a && z <= count)?;
            end = z;
            for i in a..z {
                let (word, display, weight) = self.record(i)?;
                check(
                    word != previous
                        || rank.is_none_or(|(w, d)| weight < w || (weight == w && display >= d)),
                )?;
                rank = Some((weight, display));
                check(
                    !word.is_empty()
                        && word.bytes().all(|b| b.is_ascii_lowercase())
                        && word >= previous
                        && weight <= i64::MAX as u64
                        && usize::from(word.as_bytes()[0]) * 256
                            + usize::from(*word.as_bytes().get(1).unwrap_or(&0))
                            == b,
                )?;
                previous = word;
            }
        }
        check(end == count)?;
        Ok(())
    }
    fn record(&self, i: usize) -> Result<(&str, &str, u64)> {
        let m = &self.image;
        let at = i.checked_mul(16).ok_or_else(invalid)?;
        let bytes = m
            .s(3)
            .get(at..at.checked_add(16).ok_or_else(invalid)?)
            .ok_or_else(invalid)?;
        let w = m.w(3, at);
        let d = m.w(3, at + 4);
        let word = m.string(1, w >> 8, w & 127)?;
        check(w & 128 == 0)?;
        let display = m.string(if d & 128 != 0 { 1 } else { 2 }, d >> 8, d & 127)?;
        let weight = u64::from_le_bytes(bytes[8..16].try_into().map_err(|_| invalid())?);
        check(
            !word.is_empty()
                && word.bytes().all(|b| b.is_ascii_lowercase())
                && weight <= i64::MAX as u64,
        )?;
        Ok((word, display, weight))
    }
    /// 混输候选只需完整的英文拼写。桶内按单词排序，定位到第一行后仅复制同词的显示形式。
    pub(super) fn exact(&self, word: &str) -> Vec<(String, String, i64)> {
        let Some(range) = self.prefix_range(word) else {
            return Vec::new();
        };
        let (mut low, mut high) = (range.start, range.end);
        while low < high {
            let mid = low + (high - low) / 2;
            let Ok((key, _, _)) = self.record(mid) else {
                return self.prefix(word);
            };
            if key < word {
                low = mid + 1;
            } else {
                high = mid;
            }
        }
        let mut rows = Vec::new();
        for i in low..range.end {
            let Ok((key, display, weight)) = self.record(i) else {
                return self.prefix(word);
            };
            if key != word {
                break;
            }
            rows.push((key.to_owned(), display.to_owned(), weight as i64));
        }
        rows
    }

    pub(super) fn prefix(&self, prefix: &str) -> Vec<(String, String, i64)> {
        self.prefix_rows(prefix)
            .map(|(word, display, weight)| (word.to_owned(), display.to_owned(), weight))
            .collect()
    }

    pub(super) fn prefix_rows<'a>(
        &'a self,
        prefix: &'a str,
    ) -> impl Iterator<Item = (&'a str, &'a str, i64)> + 'a {
        let range = self.prefix_range(prefix).unwrap_or(0..0);
        range.filter_map(move |i| {
            let (word, display, weight) = self.record(i).ok()?;
            word.starts_with(prefix)
                .then_some((word, display, weight as i64))
        })
    }

    fn prefix_range(&self, prefix: &str) -> Option<std::ops::Range<usize>> {
        if prefix.is_empty() || !prefix.bytes().all(|b| b.is_ascii_lowercase()) {
            return None;
        }
        let m = &self.image;
        let b = usize::from(prefix.as_bytes()[0]) * 256;
        let (a, z) = if prefix.len() == 1 {
            (m.w(0, b * 8), m.w(0, (b + 255) * 8 + 4))
        } else {
            let b = b + usize::from(prefix.as_bytes()[1]);
            (m.w(0, b * 8), m.w(0, b * 8 + 4))
        };
        bounded_range(a, z, m.s(3).len() / 16)
    }
}
