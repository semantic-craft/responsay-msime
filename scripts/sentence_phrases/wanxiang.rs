//! 读取万象简体 Grammar/1.0 格式内的高分三字搭配。只用于离线编译。
//! 对双数组的有效转移建立临时反向链，枚举实际存在的边，避免穷举汉字组合。
//! 文件布局参见 Kianuni/lokey-frost-pack 的 scripts/grammar_segment.py。
use std::fs;
pub struct Raw {
    t: Vec<u32>,
    first: Vec<u8>,
    more: Vec<u8>,
}
impl Raw {
    pub fn open(path: &std::path::Path) -> Self {
        let raw = fs::read(path).unwrap();
        assert!(raw.starts_with(b"Rime::Grammar/1.0\0"));
        let count = u32::from_le_bytes(raw[36..40].try_into().unwrap()) as usize;
        let begin = 40 + u32::from_le_bytes(raw[40..44].try_into().unwrap()) as usize;
        let t: Vec<u32> = raw[begin..][..count * 4]
            .chunks_exact(4)
            .map(|p| u32::from_le_bytes(p.try_into().unwrap()))
            .collect();
        drop(raw);
        let mut first = vec![0u8; count];
        let mut more = first.clone();
        for (i, &val) in t.iter().enumerate().rev() {
            let tag = val as u8;
            if tag == 0 || val >> 31 != 0 {
                continue;
            }
            let key = i ^ (tag as usize);
            more[i] = first[key];
            first[key] = tag;
        }
        Self { t, first, more }
    }
    fn base(&self, i: usize) -> usize {
        let unit = self.t[i] as usize;
        i ^ ((unit >> 10) * if unit & 512 != 0 { 256 } else { 1 })
    }
    fn walk(&self, i: usize, lo: u8, hi: u8, mut step: impl FnMut(u8, usize)) {
        let base = self.base(i);
        let mut byte = self.first[base];
        while byte != 0 {
            let p = base ^ (byte as usize);
            if byte >= lo && byte <= hi {
                step(byte, p)
            }
            byte = self.more[p];
        }
    }
    pub fn strings(&self, max: usize, emit: &mut impl FnMut(&[u16], u32)) {
        fn step(
            r: &Raw,
            max: usize,
            at: usize,
            out: &mut Vec<u16>,
            cb: &mut impl FnMut(&[u16], u32),
        ) {
            if out.len() >= 2 && r.t[at] & 256 != 0 {
                let v = r.t[r.base(at)];
                assert!(v >> 31 == 1);
                cb(out, v & 0x7fffffff);
            }
            if out.len() == max {
                return;
            }
            r.walk(at, 142, 225, |h, mid| {
                if h == 224 {
                    return;
                }
                let (low, high) = if h == 225 { (142, 223) } else { (1, 255) };
                r.walk(mid, low, high, |l, leaf| {
                    let c = if h == 225 {
                        ((l as u16) - 64) * 256
                    } else {
                        ((h as u16) - 64) * 256 + l as u16
                    };
                    out.push(c);
                    step(r, max, leaf, out, cb);
                    out.pop();
                })
            });
        }
        step(self, max, 0, &mut Vec::with_capacity(max), emit);
    }
}
