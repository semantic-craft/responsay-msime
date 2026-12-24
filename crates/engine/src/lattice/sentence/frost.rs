//! 只读研究用的白霜 v0.9.12。外部数据不编进引擎，整个文件按发行摘要固定，
//! 只接受这一版布局。宿主须使用只读资源目录，通过原子替换更新，禁止原地写。
//! 分段来源见 Kianuni/lokey-frost-pack 的 scripts/build_lokeypack.py 和 THIRD_PARTY_NOTICES.md。
use super::SentenceIndex;
use memmap2::Mmap;
use sha2::{Digest, Sha256};
use std::io::Read;
use std::path::Path;

const HASH: &str = "92c956c78d84225dd8893edfc61b90e3d6e17c3923656b47bbee66db73375ec3";
const BYTES: u64 = 87_885_952;

#[derive(Clone, Copy, Default)]
pub struct FrostOptions {
    pub wanxiang: bool,
    pub words: bool,
    pub semantic: bool,
}

pub(super) struct Frost {
    image: Mmap,
    options: FrostOptions,
}

impl SentenceIndex {
    /// 在工作线程启动前显式挂载。文件不符时返回错误，不使用未验证的词条。
    #[allow(unsafe_code)]
    pub fn with_frost(mut self, directory: &Path, options: FrostOptions) -> std::io::Result<Self> {
        let mut file = crate::paths::open_file_no_follow(&directory.join("rime-frost.lokeypack"))?;
        if file.metadata()?.len() != BYTES {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "白霜包长度不匹配",
            ));
        }
        let mut hash = Sha256::new();
        let mut buf = [0; 16384];
        let mut remaining = BYTES as usize;
        while remaining > 0 {
            let n = remaining.min(buf.len());
            file.read_exact(&mut buf[..n])?;
            hash.update(&buf[..n]);
            remaining -= n;
        }
        if file.metadata()?.len() != BYTES || hex::encode(hash.finalize()) != HASH {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "白霜包版本或摘要不匹配",
            ));
        }
        // SAFETY: 和主词库相同，已核对长度与整文件摘要，映射期间原文件保持只读。
        let image = unsafe { memmap2::MmapOptions::new().len(BYTES as usize).map(&file)? };
        self.frost = Some(Frost { image, options });
        Ok(self.with_neural_search())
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

    // 剪枝前只读取新完成的边，至多回看四字，避免按每一列重算整句。
    pub fn tail(&self, text: &str) -> f32 {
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
        let offset = u32_at(&self.image, self.image.len() - 56);
        transition(&self.image[offset..], &codes[start..4], &codes[4..])
    }

    // 给变化的词边加局部证据。长上下文由原神经模型处理。
    pub fn bonus(&self, text: &str) -> f32 {
        if !self.options.wanxiang && !self.options.semantic {
            return 0.;
        }
        let mut codes = [0u64; 32];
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
}

// LGRM 中同一边界的多种长度只取一次，避免重复累计同一个搭配。
fn transition(data: &[u8], left: &[u64], right: &[u64]) -> f32 {
    let mut best = 0;
    let mut packed = 0;
    for (i, &ch) in left.iter().rev().take(4).enumerate() {
        packed = (packed >> 15) | (ch << 45);
        let key = packed | (((i + 1) as u64) << 60);
        let base = u32_at(data, 28);
        let Some(row) = find(u32_at(data, 16), |j| u64_at(data, base + 16 * j).cmp(&key)) else {
            continue;
        };
        let at = base + 16 * row;
        let edges = u32_at(data, 32) + 8 * u32_at(data, at + 8);
        let mut suffix = 0;
        for (k, &c) in right.iter().take(3).enumerate() {
            suffix = (suffix << 15) | c;
            let target = suffix | (((k + 1) as u64) << 45);
            if let Some(j) = find(u16_at(data, at + 12), |j| {
                (u64_at(data, edges + 8 * j) >> 16).cmp(&target)
            }) {
                best = best.max(u16_at(data, edges + 8 * j) as i16);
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
