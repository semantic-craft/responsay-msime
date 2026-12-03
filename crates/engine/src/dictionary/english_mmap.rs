//! MSEN v1 的两字节桶和借用字符串池。
use super::pinyin_mmap::{bounded_range, check, invalid, Image};
use crate::{error::Result, format::mmap as f};
use std::path::Path;
pub(crate) struct MmapEnglishStore {
    image: Image,
}
impl MmapEnglishStore {
    pub(crate) fn open(path: &Path) -> Result<Self> {
        let store = Self {
            image: Image::open(path, f::ENGLISH_MAGIC, f::ENGLISH_SECTIONS.len())?,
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
    #[cfg_attr(not(test), allow(dead_code))]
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
