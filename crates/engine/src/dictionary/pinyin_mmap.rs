//! MSQP v1 的零拷贝索引；只有返回候选时才复制文字，不建立堆索引。
use super::DictRow;
use crate::{
    error::{EngineError, Result},
    format::mmap as f,
};
use memmap2::Mmap;
use sha2::{Digest, Sha256};
use std::{
    collections::HashMap,
    ops::Range,
    path::{Path, PathBuf},
    sync::{Arc, Mutex, OnceLock, Weak},
};
pub(super) fn invalid() -> EngineError {
    EngineError::failed("Invalid mmap dictionary")
}
pub(super) fn check(ok: bool) -> Result<()> {
    ok.then_some(()).ok_or_else(invalid)
}
pub(super) fn word(s: &[u8], at: usize) -> usize {
    at.checked_add(4)
        .and_then(|end| s.get(at..end))
        .map(|b| u32::from_le_bytes(b.try_into().expect("四字节")) as usize)
        .unwrap_or(usize::MAX)
}
pub(super) fn text(s: &[u8], at: usize, len: usize) -> Result<&str> {
    std::str::from_utf8(
        s.get(at..at.checked_add(len).ok_or_else(invalid)?)
            .ok_or_else(invalid)?,
    )
    .map_err(|_| invalid())
}
pub(super) struct Image {
    map: Mmap,
    sections: Vec<Range<usize>>,
}
impl Image {
    pub(super) fn open(path: &Path, magic: &[u8; 4], count: usize) -> Result<Self> {
        let file = crate::paths::open_file_no_follow(path)?;
        // SAFETY: 资源是发布后不原地修改的只读文件；所有节及引用在交付查询前校验。
        #[allow(unsafe_code)]
        let map = unsafe { Mmap::map(&file)? };
        check(
            map.len() >= f::HEADER_SIZE
                && &map[..4] == magic
                && word(&map, 4) == f::VERSION as usize
                && word(&map, 16) == count,
        )?;
        let u64_at = |at| u64::from_le_bytes(map[at..at + 8].try_into().expect("头部已校验"));
        check(usize::try_from(u64_at(8)).ok() == Some(map.len()) && map[56..64] == [0; 8])?;
        let payload = &map[f::HEADER_SIZE..];
        let table: [u32; 256] = std::array::from_fn(|i| {
            (0..8).fold(i as u32, |c, _| {
                (c >> 1) ^ (0xedb88320 & 0u32.wrapping_sub(c & 1))
            })
        });
        let crc = !payload.iter().fold(!0u32, |c, b| {
            (c >> 8) ^ table[((c ^ u32::from(*b)) & 255) as usize]
        });
        check(crc as usize == word(&map, 20) && Sha256::digest(payload)[..] == map[24..56])?;
        let mut end = f::HEADER_SIZE
            .checked_add(count.checked_mul(f::SECTION_SIZE).ok_or_else(invalid)?)
            .ok_or_else(invalid)?;
        check(end <= map.len() && map.len().is_multiple_of(f::ALIGNMENT))?;
        let mut sections = Vec::with_capacity(count);
        for i in 0..count {
            let at = f::HEADER_SIZE + i * f::SECTION_SIZE;
            let start = usize::try_from(u64_at(at)).map_err(|_| invalid())?;
            let len = usize::try_from(u64_at(at + 8)).map_err(|_| invalid())?;
            check(start >= end && start.is_multiple_of(f::ALIGNMENT))?;
            check(
                map.get(end..start)
                    .is_some_and(|s| s.iter().all(|b| *b == 0)),
            )?;
            end = start.checked_add(len).ok_or_else(invalid)?;
            check(end <= map.len())?;
            sections.push(start..end);
        }
        check(map[end..].iter().all(|b| *b == 0))?;
        Ok(Self { map, sections })
    }
    pub(super) fn s(&self, n: usize) -> &[u8] {
        &self.map[self.sections[n].clone()]
    }
    pub(super) fn w(&self, n: usize, at: usize) -> usize {
        word(self.s(n), at)
    }
    pub(super) fn string(&self, n: usize, at: usize, len: usize) -> Result<&str> {
        text(self.s(n), at, len)
    }
}
pub(crate) struct MmapPinyinStore {
    image: Image,
    pub(super) offensive: crate::lattice::offensive::OffensiveWords,
    pub(crate) quick: Vec<DictRow>,
}
impl MmapPinyinStore {
    pub(crate) fn open(path: &Path) -> Result<Self> {
        let image = Image::open(path, f::PINYIN_MAGIC, f::PINYIN_SECTIONS.len())?;
        let mut store = Self {
            image,
            offensive: Default::default(),
            quick: Vec::new(),
        };
        store.validate()?;
        Ok(store)
    }
    pub(crate) fn shared(path: &Path) -> Option<Arc<Self>> {
        static CACHE: OnceLock<Mutex<HashMap<PathBuf, Weak<MmapPinyinStore>>>> = OnceLock::new();
        let mut cache = CACHE.get_or_init(Default::default).lock().ok()?;
        if let Some(store) = cache.get(path).and_then(Weak::upgrade) {
            return Some(store);
        }
        cache.retain(|_, v| v.strong_count() > 0);
        let store = Arc::new(Self::open(path).ok()?);
        cache.insert(path.to_owned(), Arc::downgrade(&store));
        Some(store)
    }
    fn key(&self, i: usize) -> &str {
        let m = &self.image;
        m.string(2, m.w(3, i * 12), m.w(3, (i + 1) * 12) - m.w(3, i * 12))
            .expect("已校验键")
    }
    fn value(&self, p: usize) -> &str {
        let m = &self.image;
        let v = m.w(4, p * 8);
        m.string(5, v >> 8, (v & 255) >> 1).expect("已校验值")
    }
    fn key_index(&self, p: usize) -> usize {
        self.lower(self.image.s(3).len() / 12 - 1, |i| {
            self.image.w(3, (i + 1) * 12 + 4) <= p
        })
    }
    fn row(&self, k: usize, p: usize) -> DictRow {
        DictRow {
            key: self.key(k).to_owned(),
            value: self.value(p).to_owned(),
            weight: self.image.w(4, p * 8 + 4) as i64,
        }
    }
    fn lower(&self, n: usize, mut before: impl FnMut(usize) -> bool) -> usize {
        let (mut l, mut r) = (0, n);
        while l < r {
            let mid = l + (r - l) / 2;
            if before(mid) {
                l = mid + 1;
            } else {
                r = mid;
            }
        }
        l
    }
    fn validate(&mut self) -> Result<()> {
        let m = &self.image;
        let widths = [0, 8, 0, 12, 8, 0, 8, 8, 0, 8, 4, 8, 4, 12];
        for (s, width) in widths.into_iter().enumerate() {
            check(
                width == 0
                    || (m.s(s).len().is_multiple_of(width)
                        && (!matches!(s, 3 | 6 | 9 | 11) || m.s(s).len() >= width)),
            )?;
        }
        check(m.s(1).len() == f::BUCKET_COUNT * 8)?;
        for s in [2, 5] {
            std::str::from_utf8(m.s(s)).map_err(|_| invalid())?;
        }
        let (keys, posts) = (m.s(3).len() / 12 - 1, m.s(4).len() / 8);
        check(
            m.w(3, 0) == 0
                && m.w(3, 4) == 0
                && m.w(3, keys * 12) == m.s(2).len()
                && m.w(3, keys * 12 + 4) == posts,
        )?;
        let mut end = 0;
        for b in 0..f::BUCKET_COUNT {
            let (start, stop) = (m.w(1, b * 8), m.w(1, b * 8 + 4));
            check(start == end && stop >= start && stop <= keys)?;
            end = stop;
            let mut previous = "";
            for k in start..stop {
                let (a, z) = (m.w(3, k * 12), m.w(3, (k + 1) * 12));
                check(z > a)?;
                let key = m.string(2, a, z - a)?;
                check(
                    key > previous
                        && key.as_bytes()[0] == b'a' + (b % 26) as u8
                        && key.split('\'').count().min(8) == b / 26 + 1
                        && key.bytes().all(|c| c.is_ascii_lowercase() || c == b'\''),
                )?;
                previous = key;
                let (a, z) = (m.w(3, k * 12 + 4), m.w(3, (k + 1) * 12 + 4));
                check(z > a && z <= posts)?;
                check(m.w(3, k * 12 + 8) == m.w(4, a * 8 + 4))?;
                let mut weight = usize::MAX;
                for p in a..z {
                    let v = m.w(4, p * 8);
                    let value = m.string(5, v >> 8, (v & 255) >> 1)?;
                    check(
                        m.w(4, p * 8 + 4) <= weight
                            && (v & 1 != 0) == crate::text::is_all_han(value),
                    )?;
                    weight = m.w(4, p * 8 + 4);
                }
            }
        }
        check(end == keys)?;
        for (s, refs, width) in [(6, 7, 8), (9, 10, 4), (11, 12, 4)] {
            let count = m.s(s).len() / 8 - 1;
            check(m.w(s, 4) == 0 && m.w(s, count * 8 + 4) == m.s(refs).len() / width)?;
            for i in 0..count {
                check(
                    m.w(s, i * 8 + 4) <= m.w(s, (i + 1) * 8 + 4)
                        && m.w(s, (i + 1) * 8 + 4) <= m.s(refs).len() / width,
                )?;
            }
        }
        check(m.w(6, m.s(6).len() - 8) == u32::MAX as usize)?;
        for i in 0..m.s(6).len() / 8 - 1 {
            let cp = m.w(6, i * 8);
            check(char::from_u32(cp as u32).is_some() && cp < m.w(6, (i + 1) * 8))?;
            for r in m.w(6, i * 8 + 4)..m.w(6, (i + 1) * 8 + 4) {
                let (k, p) = (m.w(7, r * 8), m.w(7, r * 8 + 4));
                check(
                    k < keys
                        && p < posts
                        && self.key_index(p) == k
                        && self.value(p).chars().eq(char::from_u32(cp as u32)),
                )?;
            }
        }
        for i in (0..m.s(10).len()).step_by(4) {
            check(m.w(10, i) < posts)?;
        }
        let jp = m.s(9).len() / 8 - 1;
        check(m.w(9, 0) == 0 && m.w(9, jp * 8) == m.s(8).len())?;
        let mut previous: &[u8] = &[];
        for i in 0..jp {
            let (a, z) = (m.w(9, i * 8), m.w(9, (i + 1) * 8));
            let code = m.s(8).get(a..z).ok_or_else(invalid)?;
            check(
                code.len() > 1
                    && code[0] < 8
                    && code[1..].iter().all(u8::is_ascii_lowercase)
                    && code > previous,
            )?;
            previous = code;
        }
        let mut previous = "";
        for i in 0..m.s(11).len() / 8 - 1 {
            let v = m.w(11, i * 8);
            let prefix = m.string(5, v >> 8, v & 15)?;
            check(
                (1..=3).contains(&((v >> 4) & 15))
                    && prefix.chars().count() == ((v >> 4) & 15)
                    && prefix > previous
                    && m.w(11, (i + 1) * 8 + 4) - m.w(11, i * 8 + 4) <= f::ASSOC_LIMIT,
            )?;
            previous = prefix;
            for r in m.w(11, i * 8 + 4)..m.w(11, (i + 1) * 8 + 4) {
                let packed = m.w(12, r * 4);
                let p = packed & 0xffffff;
                check(p < posts)?;
                let key = self.key(self.key_index(p));
                check(
                    self.value(p).starts_with(prefix)
                        && self.value(p).len() > prefix.len()
                        && key.get(..packed >> 24).is_some(),
                )?;
            }
        }
        let mut previous = 0;
        let mut covered = 0;
        for i in (0..m.s(13).len()).step_by(12) {
            let cp = m.w(13, i);
            let (a, z) = (m.w(13, i + 4), m.w(13, i + 8));
            check(
                cp > previous
                    && char::from_u32(cp as u32).is_some()
                    && a == covered
                    && a < z
                    && z < m.s(11).len() / 8,
            )?;
            for p in a..z {
                let v = m.w(11, p * 8);
                check(
                    m.string(5, v >> 8, v & 15)?
                        .starts_with(char::from_u32(cp as u32).ok_or_else(invalid)?),
                )?;
            }
            covered = z;
            previous = cp;
        }
        check(covered == m.s(11).len() / 8 - 1)?;
        check(m.w(11, m.s(11).len() - 8) == 0)?;
        let s = self.image.s(0);
        let mut at = 0usize;
        let take = |at: &mut usize| -> Result<usize> {
            let n = word(s, *at);
            *at = at.checked_add(4).ok_or_else(invalid)?;
            check(*at <= s.len())?;
            Ok(n)
        };
        let mut entries = Vec::new();
        for _ in 0..take(&mut at)? {
            let len = take(&mut at)?;
            let flag = take(&mut at)?;
            check(flag <= 1)?;
            let value = text(s, at, len)?;
            at += len;
            entries.push(crate::lattice::offensive::OffensiveEntry {
                text: value.to_owned(),
                exempt: flag != 0,
            });
        }
        let mut quick = Vec::new();
        for _ in 0..take(&mut at)? {
            let kl = take(&mut at)?;
            let vl = take(&mut at)?;
            let weight = take(&mut at)? as i64;
            let key = text(s, at, kl)?.to_owned();
            at += kl;
            let value = text(s, at, vl)?.to_owned();
            at += vl;
            quick.push(DictRow { key, value, weight });
        }
        check(at == s.len())?;
        self.quick = quick;
        self.offensive =
            crate::lattice::offensive::OffensiveWords::from_entries(entries).unwrap_or_default();
        Ok(())
    }
    pub(super) fn range(&self, table: &str, lo: &str, hi: &str) -> Vec<DictRow> {
        let Some(t) = table.strip_prefix("tbl_") else {
            return Vec::new();
        };
        let Some((n, c)) = t.split_once('_') else {
            return Vec::new();
        };
        let n = if n == "others" {
            8
        } else {
            n.parse::<usize>().unwrap_or(0)
        };
        let Some(c) = c.bytes().next().filter(u8::is_ascii_lowercase) else {
            return Vec::new();
        };
        if !(1..=8).contains(&n) {
            return Vec::new();
        }
        let b = (n - 1) * 26 + usize::from(c - b'a');
        let m = &self.image;
        let (a, z) = (m.w(1, b * 8), m.w(1, b * 8 + 4));
        let start = a + self.lower(z - a, |i| self.key(a + i) < lo);
        let mut rows = Vec::new();
        for k in start..z {
            if crate::session::cancellation::cancelled() {
                break;
            }
            if self.key(k) >= hi {
                break;
            }
            for p in m.w(3, k * 12 + 4)..m.w(3, (k + 1) * 12 + 4) {
                if crate::session::cancellation::cancelled() {
                    break;
                }
                rows.push(self.row(k, p));
            }
        }
        rows.sort_by_key(|r| std::cmp::Reverse(r.weight));
        rows
    }
    pub(super) fn jianpin(&self, table: &str, code: &str) -> Vec<DictRow> {
        let n = table
            .strip_prefix("tbl_")
            .and_then(|s| s.split_once('_'))
            .map(|(n, _)| {
                if n == "others" {
                    8
                } else {
                    n.parse().unwrap_or(0)
                }
            })
            .unwrap_or(0);
        if n == 0 {
            return Vec::new();
        }
        let mut target = vec![(n - 1) as u8];
        target.extend(code.bytes());
        let m = &self.image;
        let key = |i| &m.s(8)[m.w(9, i * 8)..m.w(9, (i + 1) * 8)];
        let count = m.s(9).len() / 8 - 1;
        let i = self.lower(count, |i| key(i) < target.as_slice());
        if i == count || key(i) != target {
            return Vec::new();
        }
        (m.w(9, i * 8 + 4)..m.w(9, (i + 1) * 8 + 4))
            .take_while(|_| !crate::session::cancellation::cancelled())
            .map(|r| {
                let p = m.w(10, r * 4);
                self.row(self.key_index(p), p)
            })
            .collect()
    }
    pub(super) fn readings(&self, c: char) -> Vec<DictRow> {
        let m = &self.image;
        let count = m.s(6).len() / 8 - 1;
        let i = self.lower(count, |i| m.w(6, i * 8) < c as usize);
        if i == count || m.w(6, i * 8) != c as usize {
            return Vec::new();
        }
        (m.w(6, i * 8 + 4)..m.w(6, (i + 1) * 8 + 4))
            .map(|r| self.row(m.w(7, r * 8), m.w(7, r * 8 + 4)))
            .collect()
    }
    pub(super) fn continuations(&self, prefix: &str, pinyin: &str) -> Vec<(DictRow, usize)> {
        let m = &self.image;
        let count = m.s(11).len() / 8 - 1;
        let key = |i| {
            let v = m.w(11, i * 8);
            m.string(5, v >> 8, v & 15).expect("已校验前缀")
        };
        let i = self.lower(count, |i| key(i) < prefix);
        if i == count || key(i) != prefix {
            return Vec::new();
        }
        (m.w(11, i * 8 + 4)..m.w(11, (i + 1) * 8 + 4))
            .filter_map(|r| {
                let v = m.w(12, r * 4);
                let p = v & 0xffffff;
                let row = self.row(self.key_index(p), p);
                if !pinyin.is_empty() && !row.key.starts_with(&format!("{pinyin}'")) {
                    return None;
                }
                Some((row, v >> 24))
            })
            .collect()
    }
}
