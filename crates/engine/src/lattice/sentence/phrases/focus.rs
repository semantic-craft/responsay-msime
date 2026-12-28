use super::super::MAX_SENTENCE_CHARS;
use super::distill::Comparison;
use super::{Difference, SentenceIndex, Table};

pub(in crate::lattice::sentence) const WIDTH: usize = 32;
type X = [f32; WIDTH];
// 原句的 1–4 字搭配只查一次，相邻两个位置共享所有重叠窗口。
pub(in crate::lattice::sentence) struct Windows {
    pub n: usize,
    values: [[f32; 4]; MAX_SENTENCE_CHARS],
}

fn value(w: u32, first: bool, last: bool) -> f32 {
    let mut v = i32::from((w >> 12) as i8);
    if first {
        v += 2 * i32::from(((w >> 4) as i8) >> 2);
    }
    if last {
        v += 2 * i32::from(((w << 2) as i8) >> 2);
    }
    v as f32 / 8.
}

impl Windows {
    pub(in crate::lattice::sentence) fn new(table: &Table, head: &str, n: usize) -> Option<Self> {
        if !(6..=MAX_SENTENCE_CHARS).contains(&n)
            || head.len() != 3 * n
            || !head.chars().all(|v| ('一'..='鿿').contains(&v))
        {
            return None;
        }
        let mut values = [[0.; 4]; MAX_SENTENCE_CHARS];
        for (i, row) in values.iter_mut().take(n).enumerate() {
            let mut key = 0;
            for (k, ch) in head[3 * i..].chars().take(4).enumerate() {
                key |= u64::from(ch as u16 - 0x4dff) << (15 * k);
                row[k] = value(table.get(key), i == 0, i + k + 1 == n);
            }
        }
        Some(Self { n, values })
    }
    pub(in crate::lattice::sentence) fn slot(
        &self,
        index: &SentenceIndex,
        i: usize,
        key: &str,
        ends: u64,
    ) -> X {
        let mut x = [0.; WIDTH];
        x[0] = self.n as f32;
        x[1] = i.min(5) as f32;
        x[2] = (self.n - 2 - i).min(5) as f32;
        x[3] = f32::from(i == 0);
        x[4] = f32::from(i + 2 == self.n);
        x[5] = f32::from(i == 0 || ends & (1 << (i - 1)) != 0);
        x[6] = f32::from(ends & (1 << i) != 0);
        x[7] = f32::from(ends & (2 << i) != 0);
        // 紧凑词图节点只提供歧义度，不读出任何词条。
        let mut node = Some(index.lex.node(0));
        for b in key.bytes().rev().filter(|b| *b != b'\'') {
            if !b.is_ascii_lowercase() {
                node = None;
                break;
            }
            node = node.and_then(|t| t.next(b)).map(|id| index.lex.node(id));
            if node.is_none() {
                break;
            }
        }
        if let Some(t) = node {
            let k = t.end.saturating_sub(t.first);
            x[8] = k.min(24) as f32;
            x[9] = f32::from(k > 0);
            x[10] = f32::from(k > 1);
        }
        x[11] = key.len() as f32;
        x[12] = key.find('\'').unwrap_or(0) as f32;
        // 2 个单字，3 个二元，4 个三元，5 个四元。
        let mut j = 13;
        for k in 0..4 {
            for start in 0..k + 2 {
                if i + start >= k {
                    let offset = i + start - k;
                    if offset + k < self.n {
                        x[j] = self.values[offset][k];
                    }
                }
                j += 1;
            }
        }
        x
    }
}

impl Table {
    pub(in crate::lattice::sentence) fn term(
        &self,
        index: &SentenceIndex,
        head: &str,
        trial: &str,
        i: usize,
        rank: usize,
        [original, weight]: [i64; 2],
    ) -> Option<X> {
        let pair = Difference::new(head, trial, 2)?;
        let mut x = [0.; WIDTH];
        let local = pair.local_score()?;
        let mut pref = Comparison::new(&pair, index.colloc.as_ref(), [head, trial], -4., rank + 1);
        x[1] = rank as f32;
        x[2] = (weight as f32).ln_1p();
        x[3] = (original as f32).ln_1p();
        x[4] = f32::from(original == 0);
        x[5] = f32::from((pair.changed >> i) & 1 != 0);
        x[6] = f32::from((pair.changed >> i) & 2 != 0);
        x[7] = f32::from(i == 0);
        x[8] = f32::from(i + 2 == pair.len);
        pair.visit(self, |a, b, [w0, w1]| {
            pref.add(a, b, [w0, w1]);
            let k = b - a;
            let left = value(w0, a == 0, b + 1 == pair.len);
            let right = value(w1, a == 0, b + 1 == pair.len);
            let delta = right - left;
            if a < i || b > i + 1 {
                x[9] += delta;
                if a < i {
                    x[10] += delta;
                }
                if b > i + 1 {
                    x[11] += delta;
                }
                x[12] = x[12].max(delta);
                x[13] = x[13].min(delta);
                x[14] += f32::from(right != 0.);
                x[15] += f32::from(left != 0.);
            }
            x[16 + k] += delta;
            x[20 + k] += right;
            x[24 + k] = x[24 + k].max(right);
            x[28 + k] = x[28 + k].max(left);
        });
        x[0] = pref.finish(&local);
        Some(x)
    }
}

impl Table {
    // 句尾下标为开区间。保留双向局部学生判断，词图的原有分差另交给复核网络。
    pub(in crate::lattice::sentence) fn comparison(
        &self,
        colloc: Option<&super::super::colloc::Table>,
        a: &str,
        b: &str,
    ) -> Option<(usize, usize, [f32; 12])> {
        let pair = Difference::new(a, b, 2)?;
        let start = pair.changed.trailing_zeros() as usize;
        let end = 64 - pair.changed.leading_zeros() as usize;
        if end > start + 2 {
            return None;
        }
        let mut x = [0.; 12];
        let local = pair.local_score()?;
        // 正反两次比较的搭配窗口相同。共享两侧的尾部统计，语法分只反转差值。
        let grammar @ [delta, left, right] = Comparison::grammar(colloc, a, b);
        let mut forward = Comparison::with_grammar(&pair, grammar, -2., 2);
        let mut backward = Comparison::with_grammar(&pair, [-delta, right, left], -2., 2);
        x[2] = delta;
        pair.visit(self, |i, j, [l, r]| {
            forward.add(i, j, [l, r]);
            backward.add(i, j, [r, l]);
            let delta = value(r, i == 0, j + 1 == pair.len) - value(l, i == 0, j + 1 == pair.len);
            x[3 + j - i] += delta;
            if i < start {
                x[7] += delta;
            }
            if j >= end {
                x[8] += delta;
            }
            x[9] += f32::from(r != 0) - f32::from(l != 0);
            x[10] = x[10].min(delta);
            x[11] = x[11].max(delta);
        });
        x[0] = forward.finish(&local);
        x[1] = backward.finish(&local.reversed());
        Some((start, end, x))
    }
}
