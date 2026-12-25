//! MSQP v1 的零拷贝索引；只有返回候选时才复制文字，不建立堆索引。
use super::mmap_cache::{extra_path_is_trusted, MmapCache};
use super::DictRow;
use crate::{
    error::{EngineError, Result},
    format::mmap as f,
};
use memmap2::Mmap;
use sha2::{Digest, Sha256};
use std::{
    cmp::{Ordering, Reverse},
    collections::BinaryHeap,
    fs::File,
    ops::Range,
    path::Path,
    sync::{Arc, OnceLock},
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
        .and_then(|b| b.try_into().ok())
        .map(|b| u32::from_le_bytes(b) as usize)
        .unwrap_or(usize::MAX)
}
pub(super) fn text(s: &[u8], at: usize, len: usize) -> Result<&str> {
    std::str::from_utf8(
        s.get(at..at.checked_add(len).ok_or_else(invalid)?)
            .ok_or_else(invalid)?,
    )
    .map_err(|_| invalid())
}
pub(super) fn bounded_range(start: usize, end: usize, limit: usize) -> Option<Range<usize>> {
    end.checked_sub(start)?;
    (end <= limit).then_some(start..end)
}
pub(super) struct Image {
    map: Mmap,
    sections: Vec<Range<usize>>,
}
impl Image {
    pub(super) fn from_file(file: &File, magic: &[u8; 4], count: usize) -> Result<Self> {
        // SAFETY: 资源是发布后不原地修改的只读文件；打开时校验节边界，查询时校验内部引用。
        #[allow(unsafe_code)]
        let map = unsafe { Mmap::map(file)? };
        check(
            map.len() >= f::HEADER_SIZE
                && &map[..4] == magic
                && word(&map, 4) == f::VERSION as usize
                && word(&map, 16) == count,
        )?;
        let u64_at = |at: usize| -> Result<u64> {
            let bytes = map
                .get(at..at.checked_add(8).ok_or_else(invalid)?)
                .ok_or_else(invalid)?;
            Ok(u64::from_le_bytes(bytes.try_into().map_err(|_| invalid())?))
        };
        check(usize::try_from(u64_at(8)?).ok() == Some(map.len()) && map[56..64] == [0; 8])?;
        let mut end = f::HEADER_SIZE
            .checked_add(count.checked_mul(f::SECTION_SIZE).ok_or_else(invalid)?)
            .ok_or_else(invalid)?;
        check(end <= map.len() && map.len().is_multiple_of(f::ALIGNMENT))?;
        let mut sections = Vec::with_capacity(count);
        for i in 0..count {
            let at = f::HEADER_SIZE + i * f::SECTION_SIZE;
            let start = usize::try_from(u64_at(at)?).map_err(|_| invalid())?;
            let len = usize::try_from(u64_at(at + 8)?).map_err(|_| invalid())?;
            check(start >= end && start.is_multiple_of(f::ALIGNMENT))?;
            end = start.checked_add(len).ok_or_else(invalid)?;
            check(end <= map.len())?;
            sections.push(start..end);
        }
        Ok(Self { map, sections })
    }
    pub(crate) fn verify_integrity(&self) -> Result<()> {
        let payload = &self.map[f::HEADER_SIZE..];
        let table: [u32; 256] = std::array::from_fn(|i| {
            (0..8).fold(i as u32, |c, _| {
                (c >> 1) ^ (0xedb88320 & 0u32.wrapping_sub(c & 1))
            })
        });
        let crc = !payload.iter().fold(!0u32, |c, b| {
            (c >> 8) ^ table[((c ^ u32::from(*b)) & 255) as usize]
        });
        check(
            crc as usize == word(&self.map, 20) && Sha256::digest(payload)[..] == self.map[24..56],
        )?;
        let mut end = f::HEADER_SIZE + self.sections.len() * f::SECTION_SIZE;
        for section in &self.sections {
            check(self.map[end..section.start].iter().all(|b| *b == 0))?;
            end = section.end;
        }
        check(self.map[end..].iter().all(|b| *b == 0))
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
    quick: OnceLock<Vec<DictRow>>,
    quick_offset: usize,
    valid_extra: OnceLock<bool>,
    #[cfg(any(test, feature = "sentence-prototype"))]
    max_single_char_weights: OnceLock<Box<[u32]>>,
}
impl MmapPinyinStore {
    #[cfg(test)]
    pub(crate) fn open(path: &Path) -> Result<Self> {
        Self::from_file(&crate::paths::open_file_no_follow(path)?)
    }

    fn from_file(file: &File) -> Result<Self> {
        let image = Image::from_file(file, f::PINYIN_MAGIC, f::PINYIN_SECTIONS.len())?;
        let mut store = Self {
            image,
            offensive: Default::default(),
            quick: OnceLock::new(),
            quick_offset: 0,
            valid_extra: OnceLock::new(),
            #[cfg(any(test, feature = "sentence-prototype"))]
            max_single_char_weights: OnceLock::new(),
        };
        store.validate_layout()?;
        store.load_metadata()?;
        Ok(store)
    }

    pub(crate) fn quick(&self) -> &[DictRow] {
        self.quick.get_or_init(|| {
            let s = self.image.s(0);
            let mut at = self.quick_offset;
            let count = word(s, at);
            at += 4;
            let mut rows = Vec::with_capacity(count);
            for _ in 0..count {
                let kl = word(s, at);
                let vl = word(s, at + 4);
                let weight = word(s, at + 8) as i64;
                at += 12;
                let Ok(key) = text(s, at, kl) else { break };
                at += kl;
                let Ok(value) = text(s, at, vl) else { break };
                at += vl;
                rows.push(DictRow {
                    key: key.to_owned(),
                    value: value.to_owned(),
                    weight,
                });
            }
            rows
        })
    }
    pub(crate) fn shared(path: &Path) -> Option<Arc<Self>> {
        static CACHE: MmapCache<MmapPinyinStore> = MmapCache::new();
        CACHE.open(path, Self::from_file)
    }
    pub(crate) fn shared_extra(path: &Path) -> Option<Arc<Self>> {
        if !extra_path_is_trusted(path) {
            return None;
        }
        let store = Self::shared(path)?;
        (*store
            .valid_extra
            .get_or_init(|| store.verify_integrity().is_ok()))
        .then_some(store)
    }
    /// 主词库发布时写入的内容摘要。预构建的整句索引必须与当前代相同。
    #[cfg(any(test, feature = "sentence-prototype"))]
    pub(crate) fn sentence_fingerprint(&self) -> &[u8] {
        &self.image.map[24..56]
    }
    /// 只在构建实验索引时遍历主表，复用映射的长度检查和禁词表。
    #[cfg(any(test, feature = "sentence-prototype"))]
    pub(crate) fn sentence_rows(&self, mut visit: impl FnMut(&str, &str, usize)) -> Option<()> {
        let m = &self.image;
        for i in 0..m.s(3).len() / 12 - 1 {
            let key = self.key(i)?;
            let range = self.references(3, i, 12, m.s(4).len() / 8)?;
            for p in range.take(5) {
                let weight = m.w(4, p * 8 + 4);
                if weight >= 10_000 {
                    let text = self.value(p)?;
                    if !self.offensive.is_offensive(text) {
                        visit(key, text, weight);
                    }
                }
            }
        }
        Some(())
    }

    /// 后台只补查与已选音节完全相同的词，不做模糊或前缀匹配。
    #[cfg(any(test, feature = "sentence-prototype"))]
    pub(crate) fn homophones(&self, key: &str, syllables: usize, limit: usize) -> Vec<DictRow> {
        let Some(table) = key
            .bytes()
            .next()
            .and_then(|b| crate::format::quanpin_table(syllables, b))
        else {
            return Vec::new();
        };
        self.exact(&table, key, limit)
    }

    /// 零堆分配同音词切片查询：直接借用只读映射中的词面与权重，消除逐音节构造 `DictRow` 字符串风暴。
    #[cfg(any(test, feature = "sentence-prototype"))]
    pub(crate) fn homophone_slices<'a>(
        &'a self,
        key: &str,
        syllables: usize,
        limit: usize,
        out: &mut Vec<(&'a str, i64)>,
    ) {
        out.clear();
        if limit == 0 {
            return;
        }
        let Some(first) = key.bytes().next().filter(u8::is_ascii_lowercase) else {
            return;
        };
        let n = syllables.clamp(1, 8);
        let bucket = (n - 1) * 26 + usize::from(first - b'a');
        let m = &self.image;
        let (a, z) = (m.w(1, bucket * 8), m.w(1, bucket * 8 + 4));
        if z < a || z >= m.s(3).len() / 12 {
            return;
        }
        let k = a + self.lower(z - a, |i| {
            let offset = (a + i) * 12;
            m.s(2)
                .get(m.w(3, offset)..m.w(3, offset + 12))
                .is_none_or(|found| found < key.as_bytes())
        });
        if k >= z || self.key(k) != Some(key) {
            return;
        }
        let Some(posts) = self.references(3, k, 12, m.s(4).len() / 8) else {
            return;
        };
        let take = posts.len().min(limit);
        out.reserve(take);
        for p in posts.start..posts.start + take {
            if let Some(value) = self.value(p) {
                out.push((value, m.w(4, p * 8 + 4) as i64));
            }
        }
    }

    #[cfg(any(test, feature = "sentence-prototype"))]
    pub(crate) fn excludes_sentence(&self, words: &[String], text: &str) -> bool {
        self.offensive.is_offensive_sentence(words, text)
    }

    /// 判断单字在该音节下是否为权重远低于主读音的生僻异读（如 `shui -> 说`、`shai -> 色`、`dai -> 大`），
    /// 防止无音节感知的纯字级语言模型把异读单字当作其高频主读音加分；双字及以上固定词条不受影响。
    #[cfg(any(test, feature = "sentence-prototype"))]
    pub(crate) fn is_minor_single_char_heteronym(&self, ch: char, weight: i64) -> bool {
        if weight <= 0 || !('一'..='\u{9fff}').contains(&ch) {
            return false;
        }
        let table = self.max_single_char_weights.get_or_init(|| {
            let mut max_w = vec![0u32; 0x5201].into_boxed_slice();
            let m = &self.image;
            let posts_total = m.s(4).len() / 8;
            let start_k = m.w(1, 0);
            let end_k = m.w(1, 25 * 8 + 4).min(m.s(3).len() / 12 - 1);
            for k in start_k..end_k {
                let Some(posts) = self.references(3, k, 12, posts_total) else {
                    continue;
                };
                for p in posts.take(24) {
                    let Some(val) = self.value(p) else {
                        continue;
                    };
                    let mut chars = val.chars();
                    let (Some(c), None) = (chars.next(), chars.next()) else {
                        continue;
                    };
                    if ('一'..='\u{9fff}').contains(&c) {
                        let idx = (c as usize) - 0x4dff;
                        let w = u32::try_from(m.w(4, p * 8 + 4)).unwrap_or(u32::MAX);
                        if w > max_w[idx] {
                            max_w[idx] = w;
                        }
                    }
                }
            }
            max_w
        });
        let dominant = u64::from(table[(ch as usize) - 0x4dff]);
        dominant >= (weight as u64).saturating_mul(128)
    }

    fn key(&self, i: usize) -> Option<&str> {
        let m = &self.image;
        if i >= m.s(3).len() / 12 - 1 {
            return None;
        }
        let start = m.w(3, i * 12);
        let len = m.w(3, (i + 1) * 12).checked_sub(start)?;
        let key = m.string(2, start, len).ok()?;
        (!key.is_empty() && key.bytes().all(|b| b.is_ascii_lowercase() || b == b'\''))
            .then_some(key)
    }
    fn value(&self, p: usize) -> Option<&str> {
        let m = &self.image;
        if p >= m.s(4).len() / 8 {
            return None;
        }
        let v = m.w(4, p * 8);
        m.string(5, v >> 8, (v & 255) >> 1).ok()
    }
    fn key_index(&self, p: usize) -> Option<usize> {
        if p >= self.image.s(4).len() / 8 {
            return None;
        }
        let k = self.lower(self.image.s(3).len() / 12 - 1, |i| {
            self.image.w(3, (i + 1) * 12 + 4) <= p
        });
        let range = self.references(3, k, 12, self.image.s(4).len() / 8)?;
        range.contains(&p).then_some(k)
    }
    fn references(&self, s: usize, i: usize, width: usize, limit: usize) -> Option<Range<usize>> {
        let at = i.checked_mul(width)?.checked_add(4)?;
        bounded_range(
            self.image.w(s, at),
            self.image.w(s, at.checked_add(width)?),
            limit,
        )
    }
    fn row(&self, k: usize, p: usize) -> Option<DictRow> {
        if !self
            .references(3, k, 12, self.image.s(4).len() / 8)?
            .contains(&p)
        {
            return None;
        }
        Some(DictRow {
            key: self.key(k)?.to_owned(),
            value: self.value(p)?.to_owned(),
            weight: self.image.w(4, p * 8 + 4) as i64,
        })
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
    fn validate_layout(&self) -> Result<()> {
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
            check(start == end && bounded_range(start, stop, keys).is_some())?;
            end = stop;
        }
        check(end == keys)?;
        for (s, refs, width) in [(6, 7, 8), (9, 10, 4), (11, 12, 4)] {
            let count = m.s(s).len() / 8 - 1;
            check(m.w(s, 4) == 0 && m.w(s, count * 8 + 4) == m.s(refs).len() / width)?;
        }
        check(m.w(6, m.s(6).len() - 8) == u32::MAX as usize)?;
        check(m.w(9, 0) == 0 && m.w(9, m.s(9).len() - 8) == m.s(8).len())?;
        check(m.w(11, m.s(11).len() - 8) == 0)?;
        let prefixes = m.s(11).len() / 8 - 1;
        let first = m.s(13);
        if first.is_empty() {
            check(prefixes == 0)?;
        } else {
            check(prefixes > 0 && m.w(13, 4) == 0 && m.w(13, first.len() - 4) == prefixes)?;
            for at in [0, first.len() - 12] {
                check(
                    char::from_u32(m.w(13, at) as u32).is_some()
                        && m.w(13, at) > 0
                        && m.w(13, at + 4) < m.w(13, at + 8)
                        && m.w(13, at + 8) <= prefixes,
                )?;
            }
        }
        Ok(())
    }
    pub(crate) fn verify_integrity(&self) -> Result<()> {
        self.image.verify_integrity()?;
        self.validate_layout()?;
        self.validate_structure()
    }
    fn validate_structure(&self) -> Result<()> {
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
                let key = m.string(2, a, z.checked_sub(a).ok_or_else(invalid)?)?;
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
                        && self.key_index(p) == Some(k)
                        && self
                            .value(p)
                            .ok_or_else(invalid)?
                            .chars()
                            .eq(char::from_u32(cp as u32)),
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
                    && m.w(11, (i + 1) * 8 + 4)
                        .checked_sub(m.w(11, i * 8 + 4))
                        .is_some_and(|n| n <= f::ASSOC_LIMIT),
            )?;
            previous = prefix;
            for r in m.w(11, i * 8 + 4)..m.w(11, (i + 1) * 8 + 4) {
                let packed = m.w(12, r * 4);
                let p = packed & 0xffffff;
                check(p < posts)?;
                let key = self
                    .key(self.key_index(p).ok_or_else(invalid)?)
                    .ok_or_else(invalid)?;
                check(
                    self.value(p).ok_or_else(invalid)?.starts_with(prefix)
                        && self.value(p).ok_or_else(invalid)?.len() > prefix.len()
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
        Ok(())
    }
    fn load_metadata(&mut self) -> Result<()> {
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
        let quick_offset = at;
        for _ in 0..take(&mut at)? {
            let kl = take(&mut at)?;
            let vl = take(&mut at)?;
            let _weight = take(&mut at)? as i64;
            let _key = text(s, at, kl)?;
            at += kl;
            let _value = text(s, at, vl)?;
            at += vl;
        }
        check(at == s.len())?;
        self.quick_offset = quick_offset;
        self.offensive =
            crate::lattice::offensive::OffensiveWords::from_entries(entries).unwrap_or_default();
        Ok(())
    }
    fn bucket_keys(&self, table: &str) -> Option<(usize, usize)> {
        let t = table.strip_prefix("tbl_")?;
        let (n, c) = t.split_once('_')?;
        let n = if n == "others" {
            8
        } else {
            n.parse::<usize>().unwrap_or(0)
        };
        let c = c.bytes().next().filter(u8::is_ascii_lowercase)?;
        if !(1..=8).contains(&n) {
            return None;
        }
        let b = (n - 1) * 26 + usize::from(c - b'a');
        let m = &self.image;
        let (a, z) = (m.w(1, b * 8), m.w(1, b * 8 + 4));
        z.checked_sub(a)?;
        Some((a, z))
    }
    /// 精确键查询：单键内倒排已按权重降序排列，直接按上限截断并省去全量拷贝与排序。
    pub(super) fn exact(&self, table: &str, key: &str, limit: usize) -> Vec<DictRow> {
        if limit == 0 {
            return Vec::new();
        }
        let Some((a, z)) = self.bucket_keys(table) else {
            return Vec::new();
        };
        // 键按拼写字节排序。二分比较无需为每个中间键验证字符集；
        // 仍检查两侧偏移，并对最终命中按完整规则验证。
        let m = &self.image;
        if z >= m.s(3).len() / 12 {
            return Vec::new();
        }
        let k = a + self.lower(z - a, |i| {
            let offset = (a + i) * 12;
            m.s(2)
                .get(m.w(3, offset)..m.w(3, offset + 12))
                .is_none_or(|found| found < key.as_bytes())
        });
        if k >= z || self.key(k) != Some(key) {
            return Vec::new();
        }
        let Some(posts) = self.references(3, k, 12, m.s(4).len() / 8) else {
            return Vec::new();
        };
        let take = posts.len().min(limit);
        let mut rows = Vec::with_capacity(take);
        for p in posts.start..posts.start + take {
            if crate::session::cancellation::cancelled() {
                break;
            }
            let Some(value) = self.value(p) else {
                continue;
            };
            rows.push(DictRow {
                key: key.to_owned(),
                value: value.to_owned(),
                weight: m.w(4, p * 8 + 4) as i64,
            });
        }
        rows
    }
    pub(super) fn range(&self, table: &str, lo: &str, hi: &str) -> Vec<DictRow> {
        self.range_limited(table, lo, hi, usize::MAX)
    }
    /// 有界范围查询：利用键级最大权重与键内权重降序剪枝，仅对最终保留的 top-`limit` 条分配字符串，平权时保持与全量稳定排序一致的 `(k, p)` 顺序。
    pub(super) fn range_limited(
        &self,
        table: &str,
        lo: &str,
        hi: &str,
        limit: usize,
    ) -> Vec<DictRow> {
        if limit == 0 {
            return Vec::new();
        }
        let Some((a, z)) = self.bucket_keys(table) else {
            return Vec::new();
        };
        let m = &self.image;
        let posts_total = m.s(4).len() / 8;
        let start = a + self.lower(z - a, |i| self.key(a + i).is_none_or(|key| key < lo));
        if limit == usize::MAX {
            let mut rows = Vec::new();
            for k in start..z {
                if crate::session::cancellation::cancelled() {
                    break;
                }
                let Some(key) = self.key(k) else {
                    continue;
                };
                if key >= hi {
                    break;
                }
                if key < lo {
                    continue;
                }
                let Some(posts) = self.references(3, k, 12, posts_total) else {
                    continue;
                };
                for p in posts {
                    if crate::session::cancellation::cancelled() {
                        break;
                    }
                    let Some(value) = self.value(p) else {
                        continue;
                    };
                    rows.push(DictRow {
                        key: key.to_owned(),
                        value: value.to_owned(),
                        weight: m.w(4, p * 8 + 4) as i64,
                    });
                }
            }
            rows.sort_by_key(|r| Reverse(r.weight));
            return rows;
        }
        #[derive(Clone, Copy, Eq, PartialEq)]
        struct TopRange {
            weight: usize,
            k: usize,
            p: usize,
        }
        impl Ord for TopRange {
            fn cmp(&self, other: &Self) -> Ordering {
                // 最大堆顶放当前最弱项（权重小者更弱，同权时后出现者更弱）。
                other
                    .weight
                    .cmp(&self.weight)
                    .then_with(|| self.k.cmp(&other.k))
                    .then_with(|| self.p.cmp(&other.p))
            }
        }
        impl PartialOrd for TopRange {
            fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
                Some(self.cmp(other))
            }
        }
        let mut heap: BinaryHeap<TopRange> = BinaryHeap::with_capacity(limit.min(256));
        for k in start..z {
            if crate::session::cancellation::cancelled() {
                break;
            }
            let Some(key) = self.key(k) else {
                continue;
            };
            if key >= hi {
                break;
            }
            if key < lo {
                continue;
            }
            if heap.len() == limit && m.w(3, k * 12 + 8) <= heap.peek().unwrap().weight {
                continue;
            }
            let Some(posts) = self.references(3, k, 12, posts_total) else {
                continue;
            };
            for p in posts {
                if crate::session::cancellation::cancelled() {
                    break;
                }
                let weight = m.w(4, p * 8 + 4);
                if heap.len() == limit {
                    if weight <= heap.peek().unwrap().weight {
                        break;
                    }
                    heap.pop();
                }
                heap.push(TopRange { weight, k, p });
            }
        }
        let winners = heap.into_sorted_vec();
        let mut rows = Vec::with_capacity(winners.len());
        for item in winners {
            if let (Some(key), Some(value)) = (self.key(item.k), self.value(item.p)) {
                rows.push(DictRow {
                    key: key.to_owned(),
                    value: value.to_owned(),
                    weight: item.weight as i64,
                });
            }
        }
        rows
    }
    /// 多简拼码有界汇总：先按倒排权重筛选 top-`limit`，仅对胜出条做 `key_index` 二分查找与字符串分配。
    pub(super) fn jianpin_top(&self, table: &str, codes: &[&str], limit: usize) -> Vec<DictRow> {
        if limit == 0 || codes.is_empty() {
            return Vec::new();
        }
        let n = table
            .strip_prefix("tbl_")
            .and_then(|s| s.split_once('_'))
            .map(|(n, _)| {
                if n == "others" {
                    8
                } else {
                    n.parse::<usize>().unwrap_or(0)
                }
            })
            .unwrap_or(0);
        if !(1..=8).contains(&n) {
            return Vec::new();
        }
        let m = &self.image;
        let key = |i| m.s(8).get(m.w(9, i * 8)..m.w(9, (i + 1) * 8));
        let count = m.s(9).len() / 8 - 1;
        let posts_total = m.s(4).len() / 8;
        let refs_total = m.s(10).len() / 4;
        #[derive(Clone, Copy, Eq, PartialEq)]
        struct TopJianpin {
            weight: usize,
            order: usize,
            p: usize,
        }
        impl Ord for TopJianpin {
            fn cmp(&self, other: &Self) -> Ordering {
                other
                    .weight
                    .cmp(&self.weight)
                    .then_with(|| self.order.cmp(&other.order))
            }
        }
        impl PartialOrd for TopJianpin {
            fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
                Some(self.cmp(other))
            }
        }
        let mut heap: BinaryHeap<TopJianpin> = BinaryHeap::with_capacity(limit.min(512));
        let mut order = 0usize;
        for &code in codes {
            if crate::session::cancellation::cancelled() {
                break;
            }
            let target = || std::iter::once((n - 1) as u8).chain(code.bytes());
            let i = self.lower(count, |i| {
                key(i).is_none_or(|found| found.iter().copied().lt(target()))
            });
            if i == count || key(i).is_none_or(|found| !found.iter().copied().eq(target())) {
                continue;
            }
            let Some(refs) = self.references(9, i, 8, refs_total) else {
                continue;
            };
            for r in refs {
                if crate::session::cancellation::cancelled() {
                    break;
                }
                let p = m.w(10, r * 4);
                if p >= posts_total {
                    continue;
                }
                let weight = m.w(4, p * 8 + 4);
                let current_order = order;
                order += 1;
                if heap.len() == limit {
                    if weight <= heap.peek().unwrap().weight {
                        continue;
                    }
                    heap.pop();
                }
                heap.push(TopJianpin {
                    weight,
                    order: current_order,
                    p,
                });
            }
        }
        let winners = heap.into_sorted_vec();
        let mut rows = Vec::with_capacity(winners.len());
        for item in winners {
            if let Some(row) = self.key_index(item.p).and_then(|k| self.row(k, item.p)) {
                rows.push(row);
            }
        }
        rows
    }
    pub(crate) fn jianpin(&self, table: &str, code: &str) -> Vec<DictRow> {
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
        if !(1..=8).contains(&n) {
            return Vec::new();
        }
        let target = || std::iter::once((n - 1) as u8).chain(code.bytes());
        let m = &self.image;
        let key = |i| m.s(8).get(m.w(9, i * 8)..m.w(9, (i + 1) * 8));
        let count = m.s(9).len() / 8 - 1;
        let i = self.lower(count, |i| {
            key(i).is_none_or(|key| key.iter().copied().lt(target()))
        });
        if i == count || key(i).is_none_or(|key| !key.iter().copied().eq(target())) {
            return Vec::new();
        }
        let Some(refs) = self.references(9, i, 8, m.s(10).len() / 4) else {
            return Vec::new();
        };
        refs.take_while(|_| !crate::session::cancellation::cancelled())
            .filter_map(|r| {
                let p = m.w(10, r * 4);
                self.row(self.key_index(p)?, p)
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
        let Some(refs) = self.references(6, i, 8, m.s(7).len() / 8) else {
            return Vec::new();
        };
        refs.filter_map(|r| self.row(m.w(7, r * 8), m.w(7, r * 8 + 4)))
            .filter(|row| row.value.chars().eq(Some(c)))
            .collect()
    }
    pub(super) fn continuations(&self, prefix: &str, pinyin: &str) -> Vec<(DictRow, usize)> {
        let m = &self.image;
        let count = m.s(11).len() / 8 - 1;
        let key = |i| {
            let v = m.w(11, i * 8);
            m.string(5, v >> 8, v & 15).ok()
        };
        let i = self.lower(count, |i| key(i).is_none_or(|key| key < prefix));
        if i == count || key(i) != Some(prefix) {
            return Vec::new();
        }
        let Some(refs) = self
            .references(11, i, 8, m.s(12).len() / 4)
            .filter(|r| r.len() <= f::ASSOC_LIMIT)
        else {
            return Vec::new();
        };
        refs.filter_map(|r| {
            let v = m.w(12, r * 4);
            let p = v & 0xffffff;
            let k = self.key_index(p)?;
            let key = self.key(k)?;
            let value = self.value(p)?;
            let cut = v >> 24;
            if key.get(..cut).is_none() || !value.starts_with(prefix) || value.len() <= prefix.len()
            {
                return None;
            }
            if !pinyin.is_empty()
                && !key
                    .strip_prefix(pinyin)
                    .is_some_and(|tail| tail.starts_with(char::from(39)))
            {
                return None;
            }
            Some((self.row(k, p)?, cut))
        })
        .collect()
    }
}
