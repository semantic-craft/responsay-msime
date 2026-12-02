//! MSEN v1 的两字节桶和借用字符串池。
use super::pinyin_mmap::{check, Image};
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
        let mut end = 0;
        let mut previous = "";
        let mut rank = None;
        for b in 0..65536 {
            let (a, z) = (m.w(0, b * 8), m.w(0, b * 8 + 4));
            check(a == end && z >= a && z <= count)?;
            end = z;
            for i in a..z {
                let (word, display, weight) = store.record(i)?;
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
        Ok(store)
    }
    fn record(&self, i: usize) -> Result<(&str, &str, u64)> {
        let m = &self.image;
        let w = m.w(3, i * 16);
        let d = m.w(3, i * 16 + 4);
        let word = m.string(1, w >> 8, w & 127)?;
        check(w & 128 == 0)?;
        let display = m.string(if d & 128 != 0 { 1 } else { 2 }, d >> 8, d & 127)?;
        let weight = u64::from_le_bytes(
            m.s(3)[i * 16 + 8..i * 16 + 16]
                .try_into()
                .expect("已校验记录"),
        );
        Ok((word, display, weight))
    }
    pub(super) fn prefix(&self, prefix: &str) -> Vec<(String, String, i64)> {
        if prefix.is_empty() || !prefix.bytes().all(|b| b.is_ascii_lowercase()) {
            return Vec::new();
        }
        let m = &self.image;
        let b = usize::from(prefix.as_bytes()[0]) * 256;
        let (a, z) = if prefix.len() == 1 {
            (m.w(0, b * 8), m.w(0, (b + 255) * 8 + 4))
        } else {
            let b = b + usize::from(prefix.as_bytes()[1]);
            (m.w(0, b * 8), m.w(0, b * 8 + 4))
        };
        (a..z)
            .filter_map(|i| {
                let (w, d, n) = self.record(i).ok()?;
                w.starts_with(prefix)
                    .then(|| (w.to_owned(), d.to_owned(), n as i64))
            })
            .collect()
    }
}
