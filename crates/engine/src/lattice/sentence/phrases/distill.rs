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
    vocab: [u16; 4093],
    embedding: [[i8; 16]; 4096],
    mean: [f32; 70],
    scale: [f32; 70],
    first: Layer<78, 24>,
    second: Layer<24, 12>,
    output: Layer<12, 1>,
    window: Layer<80, 40>,
    projection: Layer<40, 8>,
    frequencies: Frequencies,
}

// 一行最多累加 80 个 127²，不会溢出 i32。训练端在半整数处向上取整。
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
    // 句首和句末分别用第 1、2 行，未收录的字用第 0 行。词频与局部网络共用查表结果。
    fn ids(&self, text: &[u16], at: usize) -> [usize; 5] {
        std::array::from_fn(|i| {
            if at + i < 2 {
                1
            } else if at + i >= text.len() + 2 {
                2
            } else {
                self.vocab
                    .binary_search(&text[at + i - 2])
                    .map_or(0, |id| id + 3)
            }
        })
    }

    fn window(&self, ids: [usize; 5]) -> Option<[i8; 8]> {
        if ids[2] == 0 {
            return None;
        }
        let mut x = [0; 80];
        for (dst, id) in x.chunks_exact_mut(16).zip(ids) {
            dst.copy_from_slice(&self.embedding[id]);
        }
        Some(self.projection.hidden(&self.window.hidden(&x)))
    }

    fn classify(&self, x: &[f32; 64], local: &Evidence) -> f32 {
        let mut features = [0; 78];
        let extra = local.counts();
        for (i, value) in x.iter().chain(&extra).enumerate() {
            features[i] = quantize((value - self.mean[i]) * self.scale[i]);
        }
        for (dst, v) in features[70..].iter_mut().zip(local.delta) {
            *dst = v.clamp(-127, 127) as i8;
        }
        let a = self.first.hidden(&features);
        let b = self.second.hidden(&a);
        self.output.unit(&b, 0)
    }
}

const PAIRS: usize = 12_000;
struct Frequencies {
    singles: [u8; 4096],
    offsets: [u16; 4097],
    followers: [u16; PAIRS],
    values: [u8; PAIRS],
}

impl Frequencies {
    fn adjacent(&self, left: usize, right: usize) -> u8 {
        let start = usize::from(self.offsets[left]);
        let end = usize::from(self.offsets[left + 1]);
        self.followers[start..end]
            .binary_search(&(right as u16))
            .map_or(0, |index| self.values[start + index])
    }

    // 每个变字都看左邻和右邻。两字一起变化时中间那一对对两个位置都有贡献。
    fn add(&self, counts: &mut [i16; 3], [_, l, c, r, _]: [usize; 5]) {
        counts[0] += i16::from(self.singles[c]);
        counts[1] += i16::from(self.adjacent(l, c));
        counts[2] += i16::from(self.adjacent(c, r));
    }
}

#[derive(Default)]
pub(super) struct Evidence {
    delta: [i16; 8],
    before: [i16; 3],
    after: [i16; 3],
}

impl Evidence {
    fn counts(&self) -> [f32; 6] {
        let mut x = [0.; 6];
        for i in 0..3 {
            x[i] = f32::from(self.after[i] - self.before[i]);
            x[i + 3] = f32::from(self.after[i] + self.before[i]) * 0.5;
        }
        x
    }
}

impl Difference {
    pub(super) fn local_score(&self) -> Option<Evidence> {
        let mut positions = self.changed;
        let mut evidence = Evidence::default();
        while positions != 0 {
            let i = positions.trailing_zeros() as usize;
            positions &= positions - 1;
            // 不从统计偏好猜测指代或性别。
            if super::is_pronoun(self.left[i]) && super::is_pronoun(self.right[i]) {
                return None;
            }
            let a = MODEL.ids(&self.left[..self.len], i);
            let b = MODEL.ids(&self.right[..self.len], i);
            MODEL.frequencies.add(&mut evidence.before, a);
            MODEL.frequencies.add(&mut evidence.after, b);
            if let (Some(left), Some(right)) = (MODEL.window(a), MODEL.window(b)) {
                for k in 0..8 {
                    evidence.delta[k] += i16::from(right[k]) - i16::from(left[k]);
                }
            }
        }
        Some(evidence)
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
        let mut features =
            Comparison::new(&pair, index.colloc.as_ref(), [left, right], prior, rank);
        pair.visit(self, |i, j, words| features.add(i, j, words));
        Some(features.finish(&local))
    }
}

impl Evidence {
    pub(super) fn reversed(&self) -> Self {
        Self {
            before: self.after,
            after: self.before,
            delta: self.delta.map(|v| -v),
        }
    }
}

// 复核同一对词时，1–4 字搭配只查一次。保持旧模型逐行累加的顺序。
pub(super) struct Comparison {
    x: [f32; 64],
    first: usize,
    last: usize,
    n: usize,
}
impl Comparison {
    pub(super) fn new(
        pair: &Difference,
        colloc: Option<&super::super::colloc::Table>,
        [left, right]: [&str; 2],
        prior: f32,
        rank: usize,
    ) -> Self {
        Self::with_grammar(pair, Self::grammar(colloc, left, right), prior, rank)
    }
    pub(super) fn grammar(
        colloc: Option<&super::super::colloc::Table>,
        left: &str,
        right: &str,
    ) -> [f32; 3] {
        colloc.map_or([0.; 3], |table| {
            [
                table.grammar_delta(right, left).unwrap_or_default(),
                table.tail(left),
                table.tail(right),
            ]
        })
    }
    pub(super) fn with_grammar(
        pair: &Difference,
        grammar: [f32; 3],
        prior: f32,
        rank: usize,
    ) -> Self {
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
        x[10..13].copy_from_slice(&grammar.map(|v| v / 5.));
        // 字序统计沿用原表的 1/8、1/4 量化单位，保留两侧的分数、命中数和极值。
        Self { x, first, last, n }
    }
    pub(super) fn add(&mut self, i: usize, j: usize, words: [u32; 2]) {
        let (first, last, n) = (self.first, self.last, self.n);
        let x = &mut self.x;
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
    }
    pub(super) fn finish(self, local: &Evidence) -> f32 {
        MODEL.classify(&self.x.map(|v| v.clamp(-1., 1.)), local)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quantized_windows_match_the_reference_at_both_edges() {
        let text: Vec<u16> = "今天开始写字".encode_utf16().collect();
        assert_eq!(
            MODEL.window(MODEL.ids(&text, 0)),
            Some([2, 0, 12, 1, 7, 16, 11, 11])
        );
        assert_eq!(
            MODEL.window(MODEL.ids(&text, 3)),
            Some([4, 0, 14, 3, 0, 14, 14, 12])
        );
        assert_eq!(
            MODEL.window(MODEL.ids(&text, 5)),
            Some([2, 0, 12, 8, 1, 18, 12, 9])
        );
        assert_eq!(MODEL.window(MODEL.ids(&[0], 0)), None);
        assert_eq!(quantize(-1.5), -1);
        assert_eq!(quantize(-0.5), 0);
        assert_eq!(quantize(0.5), 1);
    }

    #[test]
    fn paired_logits_match_the_offline_student() {
        let base = MODEL.classify(&[0.; 64], &Evidence::default());
        assert!((base + 0.258_531_63).abs() < 1e-5);
        let pair = Difference::new("我们在也别这样做了", "我们再也别这样做了", 3).unwrap();
        let delta = pair.local_score().unwrap();
        assert!((MODEL.classify(&[0.; 64], &delta) - 0.467_924_2).abs() < 1e-5);
        assert_eq!(delta.counts(), [-32.0, -33.0, 7.0, 214.0, 141.5, 144.5]);
        let backward = Difference::new("我们再也别这样做了", "我们在也别这样做了", 3).unwrap();
        let reverse = backward.local_score().unwrap();
        assert_eq!(reverse.delta, delta.delta.map(|v| -v));
        assert_eq!(reverse.before, delta.after);
        assert_eq!(reverse.after, delta.before);
    }

    #[test]
    fn statistics_preserve_each_side_without_an_embedding() {
        let mut missing = [0i16; 3];
        let mut known = missing;
        let ids = MODEL.ids(&['我' as u16, '们' as u16, '在' as u16], 1);
        for _ in 0..3 {
            MODEL
                .frequencies
                .add(&mut missing, [1, ids[1], 0, ids[3], 2]);
            MODEL.frequencies.add(&mut known, ids);
        }
        assert_eq!(missing, [0; 3]);
        assert!(known[0] > 255);
        assert_eq!(known[0], 3 * i16::from(MODEL.frequencies.singles[ids[2]]));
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
