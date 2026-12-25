//! 每个批次只量化一次，乘法直接读取按 16 列、4 行分块的只读权重。
//! 每项累加的绝对值不超过 1024 × 255²，修正零点前后均在 i32 范围内。
use super::weights::Linear;

const TILE: usize = 16;
const STRIDE: usize = TILE * 4;

#[derive(Default)]
pub(super) struct Quantized {
    bytes: Vec<u8>,
    sums: Vec<i32>,
    scale: f32,
    zero: i32,
}

impl Quantized {
    #[allow(unsafe_code)]
    fn set(&mut self, x: &[f32], width: usize) {
        let (mut low, mut high) = ([0.0f32; 8], [0.0f32; 8]);
        let (chunks, rest) = x.as_chunks::<8>();
        for row in chunks {
            for i in 0..8 {
                low[i] = low[i].min(row[i]);
                high[i] = high[i].max(row[i]);
            }
        }
        let mut lo = low.into_iter().fold(0., f32::min);
        let mut hi = high.into_iter().fold(0., f32::max);
        for &v in rest {
            lo = lo.min(v);
            hi = hi.max(v);
        }
        self.scale = if hi == lo { 1.0 } else { (hi - lo) / 255. };
        let inv_scale = 1.0 / self.scale;
        self.zero = (-lo * inv_scale).round_ties_even().clamp(0., 255.) as i32;
        self.sums.clear();
        let rows = x.len() / width;
        self.sums.reserve(rows);
        if self.bytes.len() != x.len() {
            self.bytes.resize(x.len(), 0);
        }
        #[cfg(target_arch = "aarch64")]
        if width.is_multiple_of(16) {
            self.set_neon(x, width, inv_scale);
            return;
        }
        self.set_scalar(x, width, inv_scale);
    }

    fn set_scalar(&mut self, x: &[f32], width: usize, inv_scale: f32) {
        let zero_f = self.zero as f32;
        for (row, output) in x
            .chunks_exact(width)
            .zip(self.bytes.chunks_exact_mut(width))
        {
            let mut sum = 0i32;
            for (&v, b) in row.iter().zip(output.iter_mut()) {
                let q = ((v * inv_scale).round_ties_even() + zero_f) as u8;
                *b = q;
                sum += q as i32;
            }
            self.sums.push(sum);
        }
    }

    #[cfg(target_arch = "aarch64")]
    #[allow(unsafe_code)]
    fn set_neon(&mut self, x: &[f32], width: usize, inv_scale: f32) {
        use std::arch::aarch64::*;
        let zero_f = self.zero as f32;
        // SAFETY: aarch64 标配 NEON；按 16 元素切块读写，边界由 chunks_exact(16) 保证。
        unsafe {
            let vinv = vdupq_n_f32(inv_scale);
            let vzero = vdupq_n_f32(zero_f);
            for (row, output) in x
                .chunks_exact(width)
                .zip(self.bytes.chunks_exact_mut(width))
            {
                let mut row_acc = vdupq_n_u32(0);
                for (in_chunk, out_chunk) in row
                    .as_chunks::<16>()
                    .0
                    .iter()
                    .zip(output.as_chunks_mut::<16>().0)
                {
                    let p = in_chunk.as_ptr();
                    let q0 =
                        vcvtq_u32_f32(vaddq_f32(vrndnq_f32(vmulq_f32(vld1q_f32(p), vinv)), vzero));
                    let q1 = vcvtq_u32_f32(vaddq_f32(
                        vrndnq_f32(vmulq_f32(vld1q_f32(p.add(4)), vinv)),
                        vzero,
                    ));
                    let q2 = vcvtq_u32_f32(vaddq_f32(
                        vrndnq_f32(vmulq_f32(vld1q_f32(p.add(8)), vinv)),
                        vzero,
                    ));
                    let q3 = vcvtq_u32_f32(vaddq_f32(
                        vrndnq_f32(vmulq_f32(vld1q_f32(p.add(12)), vinv)),
                        vzero,
                    ));
                    let h0 = vcombine_u16(vqmovn_u32(q0), vqmovn_u32(q1));
                    let h1 = vcombine_u16(vqmovn_u32(q2), vqmovn_u32(q3));
                    let b16 = vcombine_u8(vqmovn_u16(h0), vqmovn_u16(h1));
                    vst1q_u8(out_chunk.as_mut_ptr(), b16);
                    row_acc = vpadalq_u16(row_acc, vpaddlq_u8(b16));
                }
                self.sums.push(vaddvq_u32(row_acc) as i32);
            }
        }
    }
}

type Tile = [i32; TILE];

fn scalar<const M: usize>(x: &[u8], w: &[u8], k: usize) -> [Tile; M] {
    let mut sums = [[0; TILE]; M];
    for (j, weights) in w.as_chunks::<STRIDE>().0.iter().enumerate() {
        for (m, sum) in sums.iter_mut().enumerate() {
            let a = &x[m * k + j * 4..][..4];
            for (out, b) in sum.iter_mut().zip(weights.as_chunks::<4>().0) {
                *out += a
                    .iter()
                    .zip(b)
                    .map(|(&a, &b)| a as i32 * b as i32)
                    .sum::<i32>();
            }
        }
    }
    sums
}

#[cfg(target_arch = "aarch64")]
#[allow(unsafe_code)]
mod arm {
    use super::{Tile, STRIDE, TILE};
    use std::arch::{aarch64::*, asm};

    /// 仅在运行时检测到 dotprod 后调用。Rust 1.89 的 vdotq_u32 仍需 nightly。
    #[target_feature(enable = "dotprod")]
    pub(super) unsafe fn multiply<const M: usize>(x: &[u8], w: &[u8], k: usize) -> [Tile; M] {
        assert!(
            (1..=4).contains(&M)
                && k <= 1024
                && k.is_multiple_of(4)
                && x.len() >= M * k
                && w.len() == k * TILE
        );
        let mut acc = [[vdupq_n_u32(0); 4]; M];
        if !k.is_multiple_of(16) {
            return super::scalar(x, w, k);
        }
        for (j, group) in w.as_chunks::<{ 4 * STRIDE }>().0.iter().enumerate() {
            // SAFETY: 第 m 行第 j 块占 [m*k+j*16, m*k+j*16+16)，
            // m<M 且 j<k/16。输入和权重都用未对齐 16 字节读。
            let inputs: [uint8x16_t; M] =
                std::array::from_fn(|m| unsafe { vld1q_u8(x.as_ptr().add(m * k + j * 16)) });
            macro_rules! lane {
                ($at:literal) => {{
                    // SAFETY: 每组四块，每块正好 STRIDE 字节。
                    let weights: [uint8x16_t; 4] = std::array::from_fn(|i| unsafe {
                        vld1q_u8(group.as_ptr().add($at * STRIDE + i * 16))
                    });
                    for (rows,input) in acc.iter_mut().zip(inputs) {
                        for (value,weight) in rows.iter_mut().zip(weights) {
                            // SAFETY: $at 为 0 到 3 的字面量。仅操作给出的输入输出寄存器。
                            unsafe {
                                asm!("udot {a:v}.4s, {b:v}.16b, {x:v}.4b[{i}]", a=inout(vreg) *value,
                                    b=in(vreg) weight, x=in(vreg) input, i=const $at,
                                    options(nomem,nostack,pure,preserves_flags));
                            }
                        }
                    }
                }}
            }
            lane!(0);
            lane!(1);
            lane!(2);
            lane!(3);
        }
        let mut sums = [[0; TILE]; M];
        for (dst, block) in sums.iter_mut().zip(acc) {
            for (lanes, value) in dst.as_chunks_mut::<4>().0.iter_mut().zip(block) {
                // SAFETY: 每段恰好可写四个 i32，累加结果不会溢出。
                unsafe {
                    vst1q_s32(lanes.as_mut_ptr(), vreinterpretq_s32_u32(value));
                }
            }
        }
        sums
    }
}

#[cfg(target_arch = "aarch64")]
#[inline]
fn has_dotprod() -> bool {
    use std::sync::atomic::{AtomicU8, Ordering};
    static CACHED: AtomicU8 = AtomicU8::new(0);
    match CACHED.load(Ordering::Relaxed) {
        1 => true,
        2 => false,
        _ => {
            let ok = std::arch::is_aarch64_feature_detected!("dotprod");
            CACHED.store(if ok { 1 } else { 2 }, Ordering::Relaxed);
            ok
        }
    }
}

#[inline]
#[allow(unsafe_code)]
fn tile<const M: usize>(x: &[u8], w: &[u8], k: usize) -> [Tile; M] {
    #[cfg(target_arch = "aarch64")]
    if has_dotprod() {
        // SAFETY: 已检查 CPU，multiply 在读取数据前检查数组尺寸。
        return unsafe { arm::multiply::<M>(x, w, k) };
    }
    scalar(x, w, k)
}

impl Linear {
    pub fn apply(&self, map: &[u8], x: &[f32], rows: usize, y: &mut [f32], q: &mut Quantized) {
        let n = self.bias.len();
        let k = self.data.len() / n;
        assert_eq!(x.len(), rows * k);
        assert_eq!(y.len(), rows * n);
        q.set(x, k);
        let mut r = 0;
        while r + 4 <= rows {
            self.group::<4>(map, q, r, k, y);
            r += 4;
        }
        match rows - r {
            3 => self.group::<3>(map, q, r, k, y),
            2 => self.group::<2>(map, q, r, k, y),
            1 => self.group::<1>(map, q, r, k, y),
            _ => (),
        }
    }

    #[allow(unsafe_code)]
    fn group<const M: usize>(&self, map: &[u8], x: &Quantized, r: usize, k: usize, y: &mut [f32]) {
        let n = self.bias.len();
        let scale = x.scale * self.scale;
        let bytes = &x.bytes[r * k..][..M * k];
        for (j, w) in map[self.data.clone()].chunks_exact(k * TILE).enumerate() {
            let values = tile::<M>(bytes, w, k);
            let col = j * TILE;
            let correction = &self.correction[col..][..TILE];
            let bias = &self.bias[col..][..TILE];
            #[cfg(target_arch = "aarch64")]
            unsafe {
                use std::arch::aarch64::*;
                let c0 = vld1q_s32(correction.as_ptr());
                let c1 = vld1q_s32(correction.as_ptr().add(4));
                let c2 = vld1q_s32(correction.as_ptr().add(8));
                let c3 = vld1q_s32(correction.as_ptr().add(12));
                let b0 = vld1q_f32(bias.as_ptr());
                let b1 = vld1q_f32(bias.as_ptr().add(4));
                let b2 = vld1q_f32(bias.as_ptr().add(8));
                let b3 = vld1q_f32(bias.as_ptr().add(12));
                let xz = x.zero;
                for (i, acc) in values.iter().enumerate() {
                    let dst = y[(r + i) * n + col..][..TILE].as_mut_ptr();
                    let vshift = vdupq_n_s32(self.zero * x.sums[r + i]);
                    let a0 = vsubq_s32(vmlaq_n_s32(vld1q_s32(acc.as_ptr()), c0, xz), vshift);
                    let a1 = vsubq_s32(vmlaq_n_s32(vld1q_s32(acc.as_ptr().add(4)), c1, xz), vshift);
                    let a2 = vsubq_s32(vmlaq_n_s32(vld1q_s32(acc.as_ptr().add(8)), c2, xz), vshift);
                    let a3 =
                        vsubq_s32(vmlaq_n_s32(vld1q_s32(acc.as_ptr().add(12)), c3, xz), vshift);
                    vst1q_f32(dst, vfmaq_n_f32(b0, vcvtq_f32_s32(a0), scale));
                    vst1q_f32(dst.add(4), vfmaq_n_f32(b1, vcvtq_f32_s32(a1), scale));
                    vst1q_f32(dst.add(8), vfmaq_n_f32(b2, vcvtq_f32_s32(a2), scale));
                    vst1q_f32(dst.add(12), vfmaq_n_f32(b3, vcvtq_f32_s32(a3), scale));
                }
                continue;
            }
            #[cfg(not(target_arch = "aarch64"))]
            for (i, acc) in values.iter().enumerate() {
                let dst = &mut y[(r + i) * n + col..][..TILE];
                let shift = self.zero * x.sums[r + i];
                for c in 0..TILE {
                    dst[c] = (acc[c] + x.zero * correction[c] - shift) as f32 * scale + bias[c];
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn dot_matches_reference_including_last_rows() {
        fn check<const M: usize>() {
            for k in [4, 256, 1024] {
                let x: Vec<_> = (0..M * k).map(|i| (i * 13 + i / 17) as u8).collect();
                let w: Vec<_> = (0..k * TILE).map(|i| (i * 29 + i / 7) as u8).collect();
                assert_eq!(scalar::<M>(&x, &w, k), tile::<M>(&x, &w, k));
                let max = vec![255; k * TILE];
                assert_eq!(tile::<M>(&max, &max, k), [[k as i32 * 255 * 255; TILE]; M]);
            }
        }
        check::<1>();
        check::<2>();
        check::<3>();
        check::<4>();
    }

    #[test]
    fn quantized_set_matches_scalar_reference_and_includes_unaligned_tail_extrema() {
        for (rows, width) in [(1, 16), (3, 32), (5, 256), (2, 1024)] {
            let x: Vec<f32> = (0..rows * width)
                .map(|i| ((i as f32 * 0.37).sin() * 12.5) - 1.25 + (i % 7) as f32 * 0.5)
                .collect();
            let mut q = Quantized::default();
            q.set(&x, width);

            let mut ref_q = Quantized {
                scale: q.scale,
                zero: q.zero,
                bytes: vec![0; x.len()],
                sums: Vec::new(),
            };
            ref_q.set_scalar(&x, width, 1.0 / q.scale);
            assert_eq!(q.bytes, ref_q.bytes, "width={width} rows={rows}");
            assert_eq!(q.sums, ref_q.sums, "width={width} rows={rows}");
        }
        // 非 8 倍数总长时尾部极值仍必须计入动态量化区间。
        let mut unaligned = Quantized::default();
        unaligned.set(&[0.0, 1.0, -2.0, 0.5, 0.25, -0.5, 0.75, 1.25, -51.0], 9);
        assert!(
            (unaligned.scale - (1.25 + 51.0) / 255.0).abs() < 1e-6,
            "scale={}",
            unaligned.scale
        );
        assert_eq!(unaligned.bytes[8], 0);
    }
}
