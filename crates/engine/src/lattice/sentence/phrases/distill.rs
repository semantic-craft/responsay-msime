//! 同音精排只复核词图已经选出的整句。量化网络比较候选与首选的差，
//! 不生成新字，也不根据上一对比较结果继续改写。
mod weights;
use super::{Difference, SentenceIndex, Table};
use weights::MODEL;

struct Layer<const N: usize, const M: usize> {
    weights: [[i8; N]; M],
    gain: [f32; M],
    bias: [f32; M],
}

struct Model {
    vocab: [u16; 2301],
    embedding: [[i8; 10]; 2304],
    mean: [f32; 64],
    scale: [f32; 64],
    first: Layer<72, 24>,
    second: Layer<24, 12>,
    output: Layer<12, 1>,
    window: Layer<50, 32>,
    projection: Layer<32, 8>,
}

// 一行最多累加 72 个 127²，不会溢出 i32。训练端在半整数处向上取整。
fn quantize(v: f32) -> i8 {
    (v + 0.5).floor().clamp(-127., 127.) as i8
}

impl<const N: usize, const M: usize> Layer<N, M> {
    fn unit(&self, x: &[i8; N], i: usize) -> f32 {
        let dot = x
            .iter()
            .zip(&self.weights[i])
            .map(|(&a, &b)| i32::from(a) * i32::from(b))
            .sum::<i32>();
        dot as f32 * self.gain[i] + self.bias[i]
    }
    fn hidden(&self, x: &[i8; N]) -> [i8; M] {
        std::array::from_fn(|i| quantize(self.unit(x, i).max(0.) * 32.))
    }
}

impl Model {
    // 未收录的字对应零向量。句首、句末分别对应第 1、2 行。
    fn window(&self, text: &[u16], at: usize) -> Option<[i8; 8]> {
        let mut x = [0; 50];
        for (i, values) in x.chunks_exact_mut(10).enumerate() {
            let code = if at + i < 2 {
                1
            } else if at + i >= text.len() + 2 {
                2
            } else {
                self.vocab
                    .binary_search(&text[at + i - 2])
                    .map_or(0, |id| id + 3)
            };
            if i == 2 && code == 0 {
                return None;
            }
            values.copy_from_slice(&self.embedding[code]);
        }
        Some(self.projection.hidden(&self.window.hidden(&x)))
    }
    fn classify(&self, x: &[f32; 64], local: [i16; 8]) -> f32 {
        let mut features = [0; 72];
        for (i, value) in x.iter().enumerate() {
            features[i] = quantize((value - self.mean[i]) * self.scale[i]);
        }
        for (dst, v) in features[64..].iter_mut().zip(local) {
            *dst = v.clamp(-127, 127) as i8;
        }
        let a = self.first.hidden(&features);
        let b = self.second.hidden(&a);
        self.output.unit(&b, 0)
    }
}

impl Difference {
    fn local_score(&self) -> Option<[i16; 8]> {
        let mut positions = self.changed;
        let mut delta = [0i16; 8];
        while positions != 0 {
            let i = positions.trailing_zeros() as usize;
            positions &= positions - 1;
            // 不从统计偏好猜测指代或性别。
            let pronoun = |v| ['他' as u16, '她' as u16, '它' as u16].contains(&v);
            if pronoun(self.left[i]) && pronoun(self.right[i]) {
                return None;
            }
            if let (Some(a), Some(b)) = (
                MODEL.window(&self.left[..self.len], i),
                MODEL.window(&self.right[..self.len], i),
            ) {
                for k in 0..8 {
                    delta[k] += i16::from(b[k]) - i16::from(a[k]);
                }
            }
        }
        Some(delta)
    }
}

impl Table {
    pub(in crate::lattice::sentence) fn preference(
        &self,
        index: &SentenceIndex,
        left: &str,
        right: &str,
        prior: f32,
        rank: usize,
    ) -> Option<f32> {
        let pair = Difference::new(left, right, 3)?;
        let local = pair.local_score()?;
        let first = pair.changed.trailing_zeros() as usize;
        let last = 63 - pair.changed.leading_zeros() as usize;
        let n = pair.len;
        let mut x = [0f32; 64];
        x[0] = prior / 10.;
        x[1] = rank as f32 / 6.;
        // 第 2 维留空，同音比较不依据误触次数偏向某个字。
        x[3] = n as f32 / 24.;
        x[4] = (pair.changed.count_ones() - 1) as f32 / 2.;
        x[5] = (last - first) as f32 / 5.;
        x[6] = first as f32 / 5.;
        x[7] = (n - last - 1) as f32 / 5.;
        x[8] = f32::from(first == 0);
        x[9] = f32::from(last + 1 == n);
        if let Some(table) = index.colloc.as_ref() {
            x[10] = table.grammar_delta(right, left).unwrap_or_default() / 5.;
            x[11] = table.tail(left) / 5.;
            x[12] = table.tail(right) / 5.;
        }
        // 字序统计沿用原表的 1/8、1/4 量化单位，保留两侧的分数、命中数和极值。
        pair.visit(self, |i, j, words| {
            for (side, w) in words.into_iter().enumerate() {
                let a = f32::from((w >> 12) as i8) / 8.;
                let b = if i == 0 {
                    f32::from(((w >> 4) as i8) >> 2) / 4.
                } else {
                    0.
                };
                let c = if j + 1 == n {
                    f32::from(((w << 2) as i8) >> 2) / 4.
                } else {
                    0.
                };
                let off = 16 + 24 * side + 6 * (j - i);
                x[off] += a / 14.;
                x[off + 1] += b / 7.;
                x[off + 2] += c / 7.;
                x[off + 3] += f32::from(w & 0xfffff != 0) / 6.;
                x[off + 4] = x[off + 4].max(a / 8.);
                x[off + 5] = x[off + 5].min(a / 8.);
                let sign = if side == 0 { -1. } else { 1. };
                x[13] += sign * (a + b + c) / 20.;
                if i < first {
                    x[14] += sign * a / 14.;
                }
                if j > last {
                    x[15] += sign * a / 14.;
                }
            }
        });
        Some(MODEL.classify(&x.map(|v| v.clamp(-1., 1.)), local))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quantized_windows_match_the_reference_at_both_edges() {
        let text: Vec<u16> = "今天开始写字".encode_utf16().collect();
        assert_eq!(MODEL.window(&text, 0), Some([11, 18, 15, 0, 5, 1, 0, 12]));
        assert_eq!(MODEL.window(&text, 3), Some([19, 12, 8, 0, 0, 9, 0, 18]));
        assert_eq!(MODEL.window(&text, 5), Some([13, 19, 13, 0, 1, 3, 0, 10]));
        assert_eq!(MODEL.window(&[0], 0), None);
        assert_eq!(quantize(-1.5), -1);
        assert_eq!(quantize(-0.5), 0);
        assert_eq!(quantize(0.5), 1);
    }

    #[test]
    fn paired_logits_match_the_offline_student() {
        let base = MODEL.classify(&[0.; 64], [0; 8]);
        assert!((base + 0.986_397_74).abs() < 1e-5);
        let pair = Difference::new("我们在也别这样做了", "我们再也别这样做了", 3).unwrap();
        let delta = pair.local_score().unwrap();
        assert!((MODEL.classify(&[0.; 64], delta) + 1.013_370_4).abs() < 1e-5);
        let backward = Difference::new("我们再也别这样做了", "我们在也别这样做了", 3).unwrap();
        assert_eq!(backward.local_score(), Some(delta.map(|v| -v)));
    }

    #[test]
    fn unrelated_sentences_and_personal_pronouns_are_ineligible() {
        for (a, b) in [
            ("公园", "公园"),
            ("公园", "去公园"),
            ("中A", "中B"),
            ("现在去上课", "明天才下课"),
        ] {
            assert!(Difference::new(a, b, 3).is_none());
        }
        for (a, b) in [
            ("我和他去公园", "我和她去公园"),
            ("我和它去公园", "我和他去公园"),
        ] {
            assert!(Difference::new(a, b, 3).unwrap().local_score().is_none());
        }
        let mut a = "一".repeat(63);
        let mut b = a.clone();
        a.push('甲');
        b.push('乙');
        let last = Difference::new(&a, &b, 3).unwrap();
        assert_eq!(last.changed, 1 << 63);
        assert!(last.local_score().is_some());
        a.push('甲');
        b.push('乙');
        assert!(Difference::new(&a, &b, 3).is_none());
    }
}
