//! 只读研究用的白霜 v0.9.12。外部数据不编进引擎，整个文件按发行摘要固定，
//! 只接受这一版布局。宿主须使用只读资源目录，通过原子替换更新，禁止原地写。
//! 分段来源见 Kianuni/lokey-frost-pack 的 scripts/build_lokeypack.py 和 THIRD_PARTY_NOTICES.md。
use super::{
    asset::{decode_hex_32, open_chunked_verified_mmap},
    SentenceIndex,
};
pub(super) mod neural;
use memmap2::Mmap;
use std::path::Path;
use std::sync::Arc;

const HASH: [u8; 32] =
    decode_hex_32(b"92c956c78d84225dd8893edfc61b90e3d6e17c3923656b47bbee66db73375ec3");
// 关闭 `options.words` 时跳过纯拼音词树区（分块 1..=4，5.49..27.46 MB），不触碰也不换入该 22 MB 页；
// 单独使用裁剪缓存标签，若同进程后续开启 `words: true` 仍会强制补验全部 16 块。
const NO_WORDS_CACHE_TAG: [u8; 32] =
    decode_hex_32(b"11c956c78d84225dd8893edfc61b90e3d6e17c3923656b47bbee66db73375e00");
const FULL_CHUNK_MASK: u32 = 0xffff;
const NO_WORDS_CHUNK_MASK: u32 = 0xffe1;
const BYTES: usize = 87_885_952;
const CHUNK_HASHES: [[u8; 32]; 16] = [
    decode_hex_32(b"5045245d8a773828746ca365a2f14ecbdda8093a77394863a036a5834f3d677f"),
    decode_hex_32(b"70a77768161cdd6bc6840aa4784967b5ccfd48cf127c77d93d3127cbf43eb26d"),
    decode_hex_32(b"a16833d4b2788620638f17cdca61ccb84f6f6e76ca4f30194b01cf9eb4195100"),
    decode_hex_32(b"878cdad05d45a54fd80f2767a7276921df2bd1bc09a2a83b5d6d50d57e128f08"),
    decode_hex_32(b"6a9cbc5d4c91c53005bc236d87687e4b840c35fecbd4aad95a2e5e338efcfdb1"),
    decode_hex_32(b"d3d05d86633e70427cadd3e319ac50947db77872d78b6dd946b10f345fd56823"),
    decode_hex_32(b"10c6891dfff66b40ad7824fdf689a96da8b71ffdaac645ab06739cf054e9e1d1"),
    decode_hex_32(b"4f03c0b4c13955d0607c4bbd40bc471a124fea2aeb1ad0b756fcc531afee50b2"),
    decode_hex_32(b"9a82697e5ed6f870de5ac65c0b06e7478c458f9a29df1fae79bd7bc6b10e8c3f"),
    decode_hex_32(b"37aff9c2455346ecdc8cebbb2837fdadb94f6a0fbd9c48703ad84e3c56bf078e"),
    decode_hex_32(b"c552984cf589a860520cbb7db7eba4bbc04065a863a9c031a67020f0c8d4daaa"),
    decode_hex_32(b"47cd16b7eaaa5a1778e5fa13a9f24f6f9185b2391476735cc46bc26e1a1054fa"),
    decode_hex_32(b"b4855b7ec666bdc60d66a86500b5c7e1bf6b71483be2a4b477137ba556667368"),
    decode_hex_32(b"832d0da8f76001fe02fd3dc8019e80ace87d6b01025a1b5c58f05595a65d1df0"),
    decode_hex_32(b"eb60321f6047472701463a087025332adde3bf80d9e01e34472aacf7b36d0f7a"),
    decode_hex_32(b"94d4bea4d686379a3eb28dcf3c39f60af1359e7c12a43e534b293a87400a9201"),
];

#[derive(Clone, Copy, Default)]
pub struct FrostOptions {
    pub wanxiang: bool,
    pub links: bool,
    pub local_context: bool,
    pub words: bool,
    pub semantic: bool,
    pub forward: bool,
    pub backward: bool,
    pub sequence: bool,
    pub concepts: bool,
    pub early_context: bool,
}

pub(super) struct Frost {
    pub(super) image: Arc<Mmap>,
    pub(super) options: FrostOptions,
    pub(super) network: Option<neural::Network>,
}

impl SentenceIndex {
    /// 供多核并发启动预热只读包摘要与映射缓存，调用方保持返回值存活至挂载完成即可直接复用。
    pub fn prewarm_frost(directory: &Path) -> Option<Arc<Mmap>> {
        Self::prewarm_frost_with_words(directory, true)
    }

    /// 按是否启用 `words` 词树节预热只读包（未启用词树时不触页 22 MB 纯词树分块）。
    pub fn prewarm_frost_with_words(directory: &Path, words: bool) -> Option<Arc<Mmap>> {
        let (tag, superset, mask) = if words {
            (&HASH, None, FULL_CHUNK_MASK)
        } else {
            (&NO_WORDS_CACHE_TAG, Some(&HASH), NO_WORDS_CHUNK_MASK)
        };
        open_chunked_verified_mmap(
            &directory.join("rime-frost.lokeypack"),
            BYTES,
            tag,
            superset,
            &CHUNK_HASHES,
            mask,
            "白霜包版本或摘要不匹配",
        )
        .ok()
    }

    /// 在工作线程启动前显式挂载。文件不符时返回错误，不使用未验证的词条。
    pub fn with_frost(mut self, directory: &Path, options: FrostOptions) -> std::io::Result<Self> {
        self.mount_frost(directory, options)?;
        Ok(self)
    }

    /// 先验证新包再替换，坏包不能使主解码器失效。
    pub fn mount_frost(&mut self, directory: &Path, options: FrostOptions) -> std::io::Result<()> {
        let (tag, superset, mask) = if options.words {
            (&HASH, None, FULL_CHUNK_MASK)
        } else {
            (&NO_WORDS_CACHE_TAG, Some(&HASH), NO_WORDS_CHUNK_MASK)
        };
        let image = open_chunked_verified_mmap(
            &directory.join("rime-frost.lokeypack"),
            BYTES,
            tag,
            superset,
            &CHUNK_HASHES,
            mask,
            "白霜包版本或摘要不匹配",
        )?;
        let mut network =
            (options.forward || options.backward || options.sequence || options.concepts)
                .then(|| neural::Network::load_verified(&image, options.backward))
                .transpose()?;
        if let Some(net) = network.as_mut().filter(|_| options.concepts) {
            net.concepts = Some(neural::WordSpace::open_verified(&image)?);
        }
        self.frost = Some(Frost {
            image,
            options,
            network,
        });
        Ok(())
    }
}

fn u16_at(b: &[u8], i: usize) -> usize {
    u16::from_le_bytes(b[i..i + 2].try_into().unwrap()) as usize
}
fn u32_at(b: &[u8], i: usize) -> usize {
    u32::from_le_bytes(b[i..i + 4].try_into().unwrap()) as usize
}
fn u64_at(b: &[u8], i: usize) -> u64 {
    u64::from_le_bytes(b[i..i + 8].try_into().unwrap())
}
fn find(n: usize, cmp: impl Fn(usize) -> std::cmp::Ordering) -> Option<usize> {
    let (mut lo, mut hi) = (0, n);
    while lo < hi {
        let m = (lo + hi) / 2;
        match cmp(m) {
            std::cmp::Ordering::Less => lo = m + 1,
            std::cmp::Ordering::Greater => hi = m,
            std::cmp::Ordering::Equal => return Some(m),
        }
    }
    None
}

impl Frost {
    pub(super) fn pairs(&self) -> bool {
        self.options.forward || self.options.backward
    }

    pub(super) fn sequence(&self) -> bool {
        self.options.sequence || self.options.concepts
    }
    // 只沿音节边查全拼，不使用简拼或前缀词。
    pub fn words(&self, parts: &[&str]) -> Vec<&str> {
        if !self.options.words {
            return Vec::new();
        }
        let b = &self.image[..];
        let mut node = 0;
        for part in parts {
            let Some(id) = find(u32_at(b, 8), |i| {
                let s = u32_at(b, 12) + 16 * (i + 1);
                b[s..s + b[s + 9] as usize].cmp(part.as_bytes())
            }) else {
                return vec![];
            };
            let at = u32_at(b, 20) + node * 16;
            let edges = u32_at(b, 28) + 8 * u32_at(b, at);
            let Some(pos) = find(u16_at(b, at + 4), |j| {
                u16_at(b, edges + j * 8).cmp(&(id + 1))
            }) else {
                return vec![];
            };
            node = u32_at(b, edges + pos * 8 + 4);
        }
        let at = u32_at(b, 20) + node * 16;
        let base = u32_at(b, 36) + 8 * u32_at(b, at + 8);
        (0..u16_at(b, at + 6).min(6))
            .filter_map(|j| {
                let entry = base + 8 * j;
                let start = u32_at(b, 60) + u32_at(b, entry);
                std::str::from_utf8(&b[start..start + u16_at(b, entry + 4)]).ok()
            })
            .collect()
    }

    pub fn uses_grammar(&self) -> bool {
        self.options.wanxiang
    }

    // 每条已经入束的词边仅算一次。长短左文命中同一右词取最大值。
    pub(super) fn link(&self, before: &str, previous: &str, word: &str) -> f32 {
        let data = &self.image[u32_at(&self.image, self.image.len() - 56)..];
        link_on_table(data, before, previous, word)
    }

    // 两三个邻键替换只有在后续完整词提供明确搭配时才有机会挑战合法原拼。
    // 这里检查变动词本身，不接受仅命中它最后一个字的搭配。
    pub(super) fn support(&self, changed: &str, bridge: &str, next: &str) -> f32 {
        if !self.uses_grammar() {
            return 0.;
        }
        let data = &self.image[u32_at(&self.image, self.image.len() - 56)..];
        support_on_table(data, changed, bridge, next)
    }

    pub(super) fn prefer_compact(&self, compact: &str, full: &str) -> bool {
        self.grammar_delta(compact, full)
            .is_some_and(|diff| diff > 0.35)
    }

    // 变化前后六字覆盖一条过界搭配的最大跨度，无须对全句再评分。
    pub(super) fn grammar_delta(&self, compact: &str, full: &str) -> Option<f32> {
        if !self.uses_grammar() {
            return None;
        }
        let data = &self.image[u32_at(&self.image, self.image.len() - 56)..];
        grammar_delta_on_table(data, compact, full)
    }

    // 剪枝前只读取新完成的边，至多回看四字，避免按每一列重算整句。
    pub fn tail(&self, text: &str) -> f32 {
        let offset = u32_at(&self.image, self.image.len() - 56);
        tail_on_table(&self.image[offset..], text)
    }

    // 给变化的词边加局部证据。长上下文由原神经模型处理。
    #[cfg(test)]
    pub fn bonus(&self, text: &str) -> f32 {
        if !self.options.wanxiang && !self.options.semantic {
            return 0.;
        }
        let mut codes = [0u64; super::MAX_SENTENCE_CHARS];
        let n = text.chars().count();
        if n > codes.len() {
            return 0.;
        }
        for (i, ch) in text.chars().enumerate() {
            if !('\u{4e00}'..='\u{9fff}').contains(&ch) {
                return 0.;
            }
            codes[i] = ch as u64 - 0x4dff;
        }
        let mut score = 0.;
        if self.options.wanxiang {
            let start = u32_at(&self.image, self.image.len() - 56);
            let data = &self.image[start..];
            for i in 1..n {
                score += transition(data, &codes[..i], &codes[i..n]);
            }
        }
        if self.options.semantic {
            let start = u32_at(&self.image, self.image.len() - 24);
            let data = &self.image[start..];
            for pair in codes[..n].windows(2) {
                score += 0.2 * semantic(data, pair[0], pair[1]);
            }
        }
        score
    }

    /// 同一批候选通常共享绝大部分汉字，仅在差异窗口重算受影响的局部语法/语义边，结果逐位一致。
    pub(super) fn bonus_series(&self, texts: &[&str], out: &mut [f32]) {
        let gram_data = self
            .options
            .wanxiang
            .then(|| &self.image[u32_at(&self.image, self.image.len() - 56)..]);
        let sem_data = self
            .options
            .semantic
            .then(|| &self.image[u32_at(&self.image, self.image.len() - 24)..]);
        bonus_series_on_table(gram_data, sem_data, texts, out);
    }
}

pub(super) fn link_on_table(data: &[u8], before: &str, previous: &str, word: &str) -> f32 {
    let mut codes = [0u64; 7];
    let mut n = 0;
    let mut first = 0;
    let mut second = 0;
    for (part, text) in [before, previous, word].into_iter().enumerate() {
        if part == 0 && (text.len() + previous.len() > 12 || text == super::SENTENCE_START) {
            continue;
        }
        for ch in text.chars() {
            if n == 7 || !('一'..='\u{9fff}').contains(&ch) {
                return 0.;
            }
            codes[n] = ch as u64 - 0x4dff;
            n += 1;
        }
        if part == 0 {
            first = n;
        }
        if part == 1 {
            second = n;
        }
    }
    if second > 4 || second == first || n - second > 3 || n == second {
        return 0.;
    }
    let mut result = exact_pair(data, &codes[first..second], &codes[second..n]);
    if first > 0 {
        result = result.max(exact_pair(data, &codes[..second], &codes[second..n]));
    }
    result
}

pub(super) fn support_on_table(data: &[u8], changed: &str, bridge: &str, next: &str) -> f32 {
    let mut codes = [0u64; 7];
    let mut n = 0;
    let mut first = 0;
    let mut second = 0;
    for (part, word) in [changed, bridge, next].iter().enumerate() {
        for ch in word.chars() {
            if n == codes.len() || !('一'..='\u{9fff}').contains(&ch) {
                return 0.;
            }
            codes[n] = ch as u64 - 0x4dff;
            n += 1;
        }
        if part == 0 {
            first = n;
        }
        if part == 1 {
            second = n;
        }
    }
    if first < 2 || n < 4 {
        return 0.;
    }
    [first, second]
        .into_iter()
        .filter(|&at| at <= 4 && n - at <= 3 && at < n)
        .map(|at| exact_pair(data, &codes[..at], &codes[at..n]))
        .fold(0., f32::max)
}

pub(super) fn grammar_delta_on_table(data: &[u8], compact: &str, full: &str) -> Option<f32> {
    if compact == full || compact.len() != full.len() {
        return None;
    }
    let n = compact.chars().count();
    if !(4..=super::MAX_SENTENCE_CHARS).contains(&n) || full.chars().count() != n {
        return None;
    }
    let first = compact
        .chars()
        .zip(full.chars())
        .take_while(|(a, b)| a == b)
        .count();
    let last = compact
        .chars()
        .rev()
        .zip(full.chars().rev())
        .take_while(|(a, b)| a == b)
        .count();
    if n - first - last > 6 {
        return None;
    }
    let local = |s: &str| {
        let mut codes = [0; 18];
        let mut len = 0;
        let from = first.saturating_sub(6);
        for c in s.chars().take(n - last + 6).skip(from) {
            if !('一'..='\u{9fff}').contains(&c) {
                return None;
            }
            codes[len] = c as u64 - 0x4dff;
            len += 1;
        }
        let lo = (first - from).saturating_sub(2).max(1);
        let hi = (n - last - from + 4).min(len);
        Some(
            (lo..hi)
                .map(|i| transition(data, &codes[..i], &codes[i..len]))
                .sum::<f32>(),
        )
    };
    Some(local(compact)? - local(full)?)
}

pub(super) fn tail_on_table(data: &[u8], text: &str) -> f32 {
    let mut codes = [0; 5];
    let mut start = 5;
    for c in text.chars().rev().take(5) {
        if !('一'..='\u{9fff}').contains(&c) {
            break;
        }
        start -= 1;
        codes[start] = c as u64 - 0x4dff;
    }
    if start >= 4 {
        return 0.;
    }
    transition(data, &codes[start..4], &codes[4..])
}

#[cfg(test)]
pub(super) fn bonus_on_table(data: &[u8], text: &str) -> f32 {
    let mut codes = [0u64; super::MAX_SENTENCE_CHARS];
    let n = text.chars().count();
    if n > codes.len() {
        return 0.;
    }
    for (i, ch) in text.chars().enumerate() {
        if !('\u{4e00}'..='\u{9fff}').contains(&ch) {
            return 0.;
        }
        codes[i] = ch as u64 - 0x4dff;
    }
    let mut score = 0.;
    for i in 1..n {
        score += transition(data, &codes[..i], &codes[i..n]);
    }
    score
}

pub(super) fn bonus_series_on_table(
    gram_data: Option<&[u8]>,
    sem_data: Option<&[u8]>,
    texts: &[&str],
    out: &mut [f32],
) {
    debug_assert_eq!(texts.len(), out.len());
    if (gram_data.is_none() && sem_data.is_none()) || texts.is_empty() {
        return;
    }
    let single_bonus = |text: &str| -> f32 {
        let mut codes = [0u64; super::MAX_SENTENCE_CHARS];
        let n = text.chars().count();
        if n > codes.len() {
            return 0.;
        }
        for (i, ch) in text.chars().enumerate() {
            if !('\u{4e00}'..='\u{9fff}').contains(&ch) {
                return 0.;
            }
            codes[i] = ch as u64 - 0x4dff;
        }
        let mut s = 0.;
        if let Some(data) = gram_data {
            for i in 1..n {
                s += transition(data, &codes[..i], &codes[i..n]);
            }
        }
        if let Some(data) = sem_data {
            for pair in codes[..n].windows(2) {
                s += 0.2 * semantic(data, pair[0], pair[1]);
            }
        }
        s
    };
    let encode = |s: &str, buf: &mut [u64; super::MAX_SENTENCE_CHARS]| -> Option<usize> {
        let mut len = 0usize;
        for ch in s.chars() {
            if len >= buf.len() || !('\u{4e00}'..='\u{9fff}').contains(&ch) {
                return None;
            }
            buf[len] = ch as u64 - 0x4dff;
            len += 1;
        }
        Some(len)
    };
    let mut base_codes = [0u64; super::MAX_SENTENCE_CHARS];
    let Some(n) = encode(texts[0], &mut base_codes).filter(|&n| n > 0) else {
        for (t, dst) in texts.iter().zip(out.iter_mut()) {
            *dst += single_bonus(t);
        }
        return;
    };
    let mut base_trans = [0.0f32; super::MAX_SENTENCE_CHARS];
    let mut base_sem = [0.0f32; super::MAX_SENTENCE_CHARS];
    let mut base_score = 0.0f32;
    if let Some(data) = gram_data {
        for i in 1..n {
            let v = transition(data, &base_codes[..i], &base_codes[i..n]);
            base_trans[i] = v;
            base_score += v;
        }
    }
    if let Some(data) = sem_data {
        for i in 0..n.saturating_sub(1) {
            let v = 0.2 * semantic(data, base_codes[i], base_codes[i + 1]);
            base_sem[i] = v;
            base_score += v;
        }
    }
    out[0] += base_score;
    let valid_trans_mask = if n <= 1 {
        0u64
    } else if n == 64 {
        !1u64
    } else {
        ((1u64 << n) - 1) & !1u64
    };
    let valid_sem_mask = if n <= 1 { 0u64 } else { (1u64 << (n - 1)) - 1 };
    let mut codes = [0u64; super::MAX_SENTENCE_CHARS];
    for (text, dst) in texts[1..].iter().zip(out[1..].iter_mut()) {
        let Some(m) = encode(text, &mut codes) else {
            continue;
        };
        if m != n {
            *dst += single_bonus(text);
            continue;
        }
        let mut changed = 0u64;
        for j in 0..n {
            if codes[j] != base_codes[j] {
                changed |= 1u64 << j;
            }
        }
        if changed == 0 {
            *dst += base_score;
            continue;
        }
        let mut score = 0.0f32;
        if let Some(data) = gram_data {
            let mut trans = base_trans;
            let mut dirty = ((changed >> 2)
                | (changed >> 1)
                | changed
                | (changed << 1)
                | (changed << 2)
                | (changed << 3)
                | (changed << 4))
                & valid_trans_mask;
            while dirty != 0 {
                let i = dirty.trailing_zeros() as usize;
                dirty &= dirty - 1;
                trans[i] = transition(data, &codes[..i], &codes[i..n]);
            }
            for &v in &trans[1..n] {
                score += v;
            }
        }
        if let Some(data) = sem_data {
            let mut sem = base_sem;
            let mut dirty = ((changed >> 1) | changed) & valid_sem_mask;
            while dirty != 0 {
                let i = dirty.trailing_zeros() as usize;
                dirty &= dirty - 1;
                sem[i] = 0.2 * semantic(data, codes[i], codes[i + 1]);
            }
            for &v in &sem[..n - 1] {
                score += v;
            }
        }
        *dst += score;
    }
}

/// 利用 LGRM 内置的 64 行块首摘要索引（31 KB 常驻 L1）先定位 1 KB 行块再做块内二分。
#[inline]
fn find_lgrm_row(data: &[u8], key: u64) -> Option<usize> {
    let shift = u32_at(data, 12);
    let rows = u32_at(data, 16);
    let blocks = u32_at(data, 20);
    let blk_off = u32_at(data, 24);
    let base = u32_at(data, 28);
    if rows == 0 {
        return None;
    }
    let (lo, hi) = if blocks > 0 && shift > 0 {
        let (mut b_lo, mut b_hi) = (0usize, blocks);
        while b_lo < b_hi {
            let m = (b_lo + b_hi) / 2;
            if u64_at(data, blk_off + 8 * m) <= key {
                b_lo = m + 1;
            } else {
                b_hi = m;
            }
        }
        if b_lo == 0 {
            return None;
        }
        let blk = b_lo - 1;
        (blk << shift, ((blk + 1) << shift).min(rows))
    } else {
        (0, rows)
    };
    find(hi - lo, |j| u64_at(data, base + 16 * (lo + j)).cmp(&key)).map(|j| base + 16 * (lo + j))
}

#[inline]
fn find_lgrm_edge(data: &[u8], at: usize, target: u64) -> Option<i16> {
    let edges = u32_at(data, 32) + 8 * u32_at(data, at + 8);
    let count = u16_at(data, at + 12);
    if count <= 8 {
        for j in 0..count {
            let raw = u64_at(data, edges + 8 * j);
            let k = raw >> 16;
            if k == target {
                return Some(raw as u16 as i16);
            }
            if k > target {
                return None;
            }
        }
        None
    } else {
        find(count, |j| (u64_at(data, edges + 8 * j) >> 16).cmp(&target))
            .map(|j| u16_at(data, edges + 8 * j) as i16)
    }
}

fn exact_pair(data: &[u8], left: &[u64], right: &[u64]) -> f32 {
    let key = ((left.len() as u64) << 60)
        | left
            .iter()
            .enumerate()
            .fold(0, |acc, (i, &c)| acc | (c << (45 - 15 * i)));
    let Some(at) = find_lgrm_row(data, key) else {
        return 0.;
    };
    let target = ((right.len() as u64) << 45) | right.iter().fold(0, |acc, &c| (acc << 15) | c);
    let Some(weight) = find_lgrm_edge(data, at, target) else {
        return 0.;
    };
    weight.max(0) as f32 / u16_at(data, 40) as f32
}

// LGRM 中同一边界的多种长度只取一次，避免重复累计同一个搭配。
fn transition(data: &[u8], left: &[u64], right: &[u64]) -> f32 {
    let mut best = 0;
    let mut packed = 0;
    for (i, &ch) in left.iter().rev().take(4).enumerate() {
        packed = (packed >> 15) | (ch << 45);
        let key = packed | (((i + 1) as u64) << 60);
        let Some(at) = find_lgrm_row(data, key) else {
            continue;
        };
        let mut suffix = 0;
        for (k, &c) in right.iter().take(3).enumerate() {
            suffix = (suffix << 15) | c;
            let target = suffix | (((k + 1) as u64) << 45);
            if let Some(weight) = find_lgrm_edge(data, at, target) {
                best = best.max(weight);
            }
        }
    }
    0.5 * best as f32 / u16_at(data, 40) as f32
}

// LNS6 的单字双向量及局部投影。无跨句记忆，不重新切分整句。
fn semantic(data: &[u8], left: u64, right: u64) -> f32 {
    let id = |code| u16_at(data, u32_at(data, 20) + 2 * (code as usize - 1));
    let (a, b) = (id(left), id(right));
    if a == 0 || b == 0 {
        return 0.;
    }
    let table = u32_at(data, 24);
    let x = &data[table + 64 * a..][..32];
    let y = &data[table + 64 * b + 32..][..32];
    let proj = u32_at(data, 44);
    let mut dot = 0.;
    for (i, v) in y.iter().enumerate() {
        let mut sum = 0.;
        for (j, c) in x.iter().enumerate() {
            let at = proj + 4 * (32 * i + j);
            sum += *c as i8 as f32 * f32::from_le_bytes(data[at..at + 4].try_into().unwrap());
        }
        dot += sum * (*v as i8 as f32);
    }
    (dot / 1024.).clamp(-1., 1.)
}
