//! 离线生成。只接收校验过的 LCCC-base 训练集，每行一个对话轮次。
//! 一次排序得到一至四阶连续片段，同时统计不少于六字的连续段的首尾。
use std::collections::HashMap;
use std::io::{self, BufRead};
pub type Counts = HashMap<u64, u32>;
const MASK: u64 = (1 << 15) - 1;
const MIN: [u32; 4] = [1, 50, 80, 100];

fn add_sorted(rows: impl Iterator<Item = u64>, min: u32, into: &mut Counts) {
    let mut key = 0;
    let mut count = 0;
    for next in rows.chain(std::iter::once(0)) {
        if key != next {
            if (key & MASK) != 0 && count >= min {
                into.insert(key, count);
            }
            key = next;
            count = 0;
        }
        count += 1;
    }
}

pub fn read() -> io::Result<(Counts, Counts)> {
    let mut all = Vec::with_capacity(210_000_000);
    let mut positions = Vec::with_capacity(65_000_000);
    for line in io::stdin().lock().lines() {
        let (mut last, mut first, mut len) = (0u64, 0u64, 0);
        for ch in line?.chars().chain(std::iter::once('\0')) {
            if ('一'..='\u{9fff}').contains(&ch) {
                let id = ch as u64 - 0x4dff;
                if len < 2 {
                    first |= id << (15 * len);
                }
                len += 1;
                last = (last >> 15) | (id << 45);
                all.push(last);
            } else if !ch.is_whitespace() {
                if len >= 6 {
                    positions.extend_from_slice(&[
                        first & MASK,
                        first,
                        (last >> 45) | (1 << 32),
                        (last >> 30) | (1 << 32),
                    ]);
                }
                (last, first, len) = (0, 0, 0);
            }
        }
    }
    assert_eq!(all.len(), 209_817_743);
    assert_eq!(positions.len(), 4 * 16_161_520);
    all.sort_unstable();
    let mut counts = Counts::new();
    for (n, min) in MIN.into_iter().enumerate() {
        add_sorted(all.iter().map(|x| x >> (45 - 15 * n)), min, &mut counts);
    }
    drop(all);
    positions.sort_unstable();
    let mut boundaries = Counts::new();
    add_sorted(positions.into_iter(), 5, &mut boundaries);
    Ok((counts, boundaries))
}
