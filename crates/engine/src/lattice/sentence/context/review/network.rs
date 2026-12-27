//! 前两级找值得检索的双音节位置，估计同音词补回的价值。末级复核完整语义候选。
//! 定长权重在构建时解析，按键和后台复核都不加载外部模型文件。
struct Layer<const IN: usize, const OUT: usize> {
    rows: [[f32; IN]; OUT],
    bias: [f32; OUT],
}

impl<const IN: usize, const OUT: usize> Layer<IN, OUT> {
    fn apply(&self, x: &[f32; IN]) -> [f32; OUT] {
        std::array::from_fn(|i| {
            self.rows[i]
                .iter()
                .zip(x)
                .fold(self.bias[i], |sum, (w, v)| sum + w * v)
        })
    }
}

struct Head<const IN: usize, const OUT: usize> {
    center: [f32; IN],
    scale: [f32; IN],
    first: Layer<IN, 24>,
    second: Layer<24, 12>,
    last: Layer<12, OUT>,
}

impl<const IN: usize, const OUT: usize> Head<IN, OUT> {
    fn run(&self, x: &[f32; IN]) -> [f32; OUT] {
        let x = std::array::from_fn(|i| ((x[i] - self.center[i]) * self.scale[i]).clamp(-6., 6.));
        let hidden = self.first.apply(&x).map(|v| v.max(0.));
        self.last
            .apply(&self.second.apply(&hidden).map(|v| v.max(0.)))
    }
}

const BYTES: &[u8; 14704] = include_bytes!("review.f32");

struct Reader(usize);
impl Reader {
    const fn values<const N: usize>(&mut self) -> [f32; N] {
        let mut out = [0.; N];
        let mut i = 0;
        while i < N {
            let p = self.0;
            out[i] = f32::from_le_bytes([BYTES[p], BYTES[p + 1], BYTES[p + 2], BYTES[p + 3]]);
            assert!(out[i].is_finite());
            self.0 += 4;
            i += 1;
        }
        out
    }
    const fn layer<const IN: usize, const OUT: usize>(&mut self) -> Layer<IN, OUT> {
        let mut rows = [[0.; IN]; OUT];
        let mut i = 0;
        while i < OUT {
            rows[i] = self.values();
            i += 1;
        }
        Layer {
            rows,
            bias: self.values(),
        }
    }
    const fn head<const IN: usize, const OUT: usize>(&mut self) -> Head<IN, OUT> {
        Head {
            center: self.values(),
            scale: self.values(),
            first: self.layer(),
            second: self.layer(),
            last: self.layer(),
        }
    }
}

static MODEL: (Head<32, 2>, Head<33, 1>, Head<37, 1>) = {
    let mut r = Reader(0);
    let model = (r.head(), r.head(), r.head());
    assert!(r.0 == BYTES.len());
    model
};

pub(super) fn locate(features: &[f32; 32]) -> [f32; 2] {
    MODEL.0.run(features)
}
pub(super) fn recheck(features: &[f32; 37]) -> f32 {
    MODEL.2.run(features)[0]
}
pub(super) fn score(features: &[f32; 32], discarded: bool) -> f32 {
    let mut x = [0.; 33];
    x[..32].copy_from_slice(features);
    x[32] = f32::from(discarded);
    MODEL.1.run(&x)[0]
}

#[test]
fn asset_and_all_three_outputs_match_the_exporter() {
    use crate::lattice::sentence::asset::{decode_hex_32, sha256_digest};
    assert_eq!(
        sha256_digest(BYTES),
        decode_hex_32(b"4fbb626e82d4da7b7f6c1720c7319da03777edf1221aefc4dbb63dcf3a8dc859")
    );
    let values = |i| (i % 7) as f32 - 3.;
    let x = std::array::from_fn(values);
    let [gain, error] = locate(&x);
    // 参照值来自独立的浮点导出程序，保留并行点积累加顺序的舍入余量。
    assert!((gain + 19.189228).abs() < 0.0001);
    assert!((error + 14.458672).abs() < 0.0001);
    assert!((score(&x, true) + 17.394333).abs() < 0.0001);
    assert!((recheck(&std::array::from_fn(values)) + 12.604583).abs() < 0.0001);
}
