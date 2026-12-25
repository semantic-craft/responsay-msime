//! 把平滑的双向条件概率拆成窗口内部贡献、句首和句尾补偿。
//! 运行时只需求和，无需在击键时计算概率、对数或跑模型。
mod corpus;
mod wanxiang;
use std::collections::HashMap;
use std::fs::File;
use std::io::{self, BufWriter, Write};
use wanxiang::Raw;
fn size(w: u64) -> usize {
    ((64 - w.leading_zeros()) as usize).div_ceil(15)
}
fn reverse(mut w: u64) -> u64 {
    let mut r = 0;
    while w != 0 {
        r = r << 15 | (w & 32767);
        w >>= 15;
    }
    r
}
// 只用较低阶统计平滑稀疏上下文，前后方向完全对称。
const TEMP: f64 = 240.;
fn pred(c: &HashMap<u64, u32>, w: u64, back: bool) -> f64 {
    let one = if back { w } else { reverse(w) } & 32767;
    let mut p = (*c.get(&one).unwrap_or(&0) as f64 + 1.) / 209817743.;
    let n = size(w);
    for k in 2..=n {
        let cur = if back {
            w & ((1 << (15 * k)) - 1)
        } else {
            w >> (15 * (n - k))
        };
        let head = if back {
            cur >> 15
        } else {
            cur & ((1 << (15 * (k - 1))) - 1)
        };
        let a = *c.get(&cur).unwrap_or(&0) as f64;
        let b = *c.get(&head).unwrap_or(&0) as f64;
        p = (a + TEMP * p) / (b + TEMP);
    }
    p
}
// 体分 8 位，两侧补偿各 6 位，余下 44 位与桶号共同精确表示至多四个汉字。
fn weightpack(mid: f64, start: f64, end: f64) -> u64 {
    let x = (mid * 8.).round().clamp(-128., 127.) as i16;
    let a = (start * 4.).round().clamp(-32., 31.) as i16;
    let b = (end * 4.).round().clamp(-32., 31.) as i16;
    ((x as u64 & 255) << 12) | ((a as u64 & 63) << 6) | (b as u64 & 63)
}
fn main() -> io::Result<()> {
    let path = std::env::args_os().nth(1).expect("缺少万象简体模型路径");
    let (pool, ext) = corpus::read()?;
    // 交给打包脚本，不把原始计数带到手机。顺序由打包端按频次和字母统一确定。
    let mut bounds = BufWriter::new(File::create("bounds.bin")?);
    for (&key, &n) in &ext {
        if key >> 32 == 1 {
            bounds.write_all(&key.to_le_bytes())?;
            bounds.write_all(&n.to_le_bytes())?;
        }
    }
    bounds.flush()?;
    let r = Raw::open(std::path::Path::new(&path));
    let mut wx = HashMap::new();
    r.strings(3, &mut |s, v| {
        if s.len() != 3 || v < 137000 {
            return;
        }
        let word = s
            .iter()
            .rev()
            .fold(0u64, |p, &c| p << 15 | u64::from(c - 0x4dff));
        wx.insert(word, (v.min(200000) as f64 / 10000.) - 12.58);
    });
    drop(r);
    eprintln!("chat {} wan {}", pool.len(), wx.len());
    let mut head = vec![weightpack(0., 0., 0.) as u32; 0x5201];
    let mut slots = Vec::new();
    let mut write = |word: u64, bits: u64| {
        if word < 32768 {
            head[word as usize] = bits as u32;
            return;
        }
        if bits == 0 {
            return;
        }
        let packed = word.wrapping_mul(0x9e3779b97f4a7c15) & ((1 << 60) - 1);
        slots.push(((packed >> 44) as u16, (packed << 20) | bits))
    };
    for (&word, &q) in &pool {
        let n = size(word);
        let z = q as f64;
        let context = if n <= 3 {
            0.5 * (1. + z / TEMP).ln()
        } else {
            0.
        };
        // 相邻窗口的条件概率取对数后，可将分母拆成前缀与后缀两份。
        // 真正处于句首、句尾的窗口少一个邻居，运行时再还回相应补偿。
        let delta = if n == 1 {
            0.5 * ((z + 1.) / 209817743.).ln() + 1.
        } else {
            let add = |back| {
                (1. + z
                    / (TEMP
                        * pred(
                            &pool,
                            if back {
                                word & ((1 << (15 * (n - 1))) - 1)
                            } else {
                                word >> 15
                            },
                            back,
                        )))
                .ln()
            };
            0.5 * (add(false) + add(true))
        };
        // 背景频率按固定训练集的字数和有效二字样本量归一化，低频项向零收缩。
        let side = |post: u64| {
            if n > 2 {
                return context;
            }
            let a = *ext.get(&(word | (post << 32))).unwrap_or(&0) as f64;
            let p = 16161520. / if n == 1 { 209817743. } else { 178000000. };
            let lift = ((a / p + 500.) / (z + 500.)).ln().clamp(-2., 2.);
            context + (if n == 1 { 2. } else { 4. }) * lift
        };
        let base = delta - 2. * context + 2. * wx.remove(&word).unwrap_or(0.);
        write(word, weightpack(base, side(0), side(1)));
    }
    for (word, g) in wx {
        write(word, weightpack(2. * g, 0., 0.));
    }
    slots.sort_unstable();
    let mut file = BufWriter::new(File::create("sentence.local")?);
    file.write_all(b"SCNS\x02\0\0\0")?;
    for x in head {
        file.write_all(&x.to_le_bytes())?;
    }
    let mut cur = 0;
    for i in 0..=65536usize {
        while cur < slots.len() && usize::from(slots[cur].0) < i {
            cur += 1
        }
        file.write_all(&(cur as u32).to_le_bytes())?;
    }
    eprintln!("total slots {}", slots.len());
    for (_, v) in slots {
        file.write_all(&v.to_le_bytes())?;
    }
    file.flush()
}
