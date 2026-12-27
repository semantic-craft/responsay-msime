//! 只追加本次新增的前缀。按节点连续存放输出隐状态与各层 K、V（节点主序），
//! 未使用的尾部节点永不触页；临时激活按当步实际增量节点数申请并在句界回收。
use super::linear::Quantized;
use super::weights::{Model, Norm};
use super::{D, LAYERS, MAX_NODES};

const HEAD: usize = 64;
const SCRATCH_RETAIN_NODES: usize = 32;

const PADE_C: [f32; 14] = {
    let mut values = [1.; 14];
    let mut a = 1.0f64;
    let mut j = 1;
    while j <= 13 {
        a *= 2. * (14 - j) as f64 / ((27 - j) * j) as f64;
        values[j] = a as f32;
        j += 1;
    }
    values
};

// 只压缩每层驻留的 KV。激活、归一化、注意力和预测仍使用 f32。
trait Lane: bytemuck::Pod {
    #[cfg(not(target_arch = "aarch64"))]
    fn pack(v: f32) -> Self;
    #[cfg(not(target_arch = "aarch64"))]
    fn unpack(self) -> f32;
    fn pack_kv_row(qkv_row: &[f32; 3 * D], kv: &mut LayerKv<Self>);
    fn dot_head(q: &[f32; HEAD], k: &[Self; HEAD]) -> f32;
    fn axpy_head(out: &mut [f32; HEAD], p: f32, v: &[Self; HEAD]);
}

impl Lane for f32 {
    #[cfg(not(target_arch = "aarch64"))]
    #[inline]
    fn pack(v: f32) -> Self {
        v
    }
    #[cfg(not(target_arch = "aarch64"))]
    #[inline]
    fn unpack(self) -> f32 {
        self
    }
    #[inline]
    fn pack_kv_row(qkv_row: &[f32; 3 * D], kv: &mut LayerKv<Self>) {
        kv.key.copy_from_slice(&qkv_row[D..2 * D]);
        kv.value.copy_from_slice(&qkv_row[2 * D..3 * D]);
    }
    #[inline]
    #[allow(unsafe_code)]
    fn dot_head(q: &[f32; HEAD], k: &[Self; HEAD]) -> f32 {
        #[cfg(target_arch = "aarch64")]
        unsafe {
            use std::arch::aarch64::*;
            let mut a0 = vdupq_n_f32(0.0);
            let mut a1 = vdupq_n_f32(0.0);
            let mut a2 = vdupq_n_f32(0.0);
            let mut a3 = vdupq_n_f32(0.0);
            for off in (0..HEAD).step_by(16) {
                let qp = q.as_ptr().add(off);
                let kp = k.as_ptr().add(off);
                a0 = vfmaq_f32(a0, vld1q_f32(qp), vld1q_f32(kp));
                a1 = vfmaq_f32(a1, vld1q_f32(qp.add(4)), vld1q_f32(kp.add(4)));
                a2 = vfmaq_f32(a2, vld1q_f32(qp.add(8)), vld1q_f32(kp.add(8)));
                a3 = vfmaq_f32(a3, vld1q_f32(qp.add(12)), vld1q_f32(kp.add(12)));
            }
            vaddvq_f32(vaddq_f32(vaddq_f32(a0, a1), vaddq_f32(a2, a3)))
        }
        #[cfg(not(target_arch = "aarch64"))]
        {
            dot_fallback(q, k)
        }
    }
    #[inline]
    #[allow(unsafe_code)]
    fn axpy_head(out: &mut [f32; HEAD], p: f32, v: &[Self; HEAD]) {
        #[cfg(target_arch = "aarch64")]
        unsafe {
            use std::arch::aarch64::*;
            for off in (0..HEAD).step_by(16) {
                let op = out.as_mut_ptr().add(off);
                let vp = v.as_ptr().add(off);
                vst1q_f32(op, vfmaq_n_f32(vld1q_f32(op), vld1q_f32(vp), p));
                vst1q_f32(
                    op.add(4),
                    vfmaq_n_f32(vld1q_f32(op.add(4)), vld1q_f32(vp.add(4)), p),
                );
                vst1q_f32(
                    op.add(8),
                    vfmaq_n_f32(vld1q_f32(op.add(8)), vld1q_f32(vp.add(8)), p),
                );
                vst1q_f32(
                    op.add(12),
                    vfmaq_n_f32(vld1q_f32(op.add(12)), vld1q_f32(vp.add(12)), p),
                );
            }
        }
        #[cfg(not(target_arch = "aarch64"))]
        axpy_fallback(out, p, v);
    }
}

impl Lane for u16 {
    // BF16，保留指数，按最近偶数舍入。
    #[cfg(not(target_arch = "aarch64"))]
    #[inline]
    fn pack(v: f32) -> Self {
        let bits = v.to_bits();
        (bits.wrapping_add(0x7fff + ((bits >> 16) & 1)) >> 16) as u16
    }
    #[cfg(not(target_arch = "aarch64"))]
    #[inline]
    fn unpack(self) -> f32 {
        f32::from_bits((self as u32) << 16)
    }
    #[inline]
    #[allow(unsafe_code)]
    fn pack_kv_row(qkv_row: &[f32; 3 * D], kv: &mut LayerKv<Self>) {
        #[cfg(target_arch = "aarch64")]
        unsafe {
            use std::arch::aarch64::*;
            let bias_base = vdupq_n_u32(0x7fff);
            let one = vdupq_n_u32(1);
            let pack_slice = |src: &[f32], dst: &mut [u16; D]| {
                for off in (0..D).step_by(8) {
                    let b0 = vreinterpretq_u32_f32(vld1q_f32(src.as_ptr().add(off)));
                    let b1 = vreinterpretq_u32_f32(vld1q_f32(src.as_ptr().add(off + 4)));
                    let r0 = vshrq_n_u32(
                        vaddq_u32(
                            b0,
                            vaddq_u32(bias_base, vandq_u32(vshrq_n_u32(b0, 16), one)),
                        ),
                        16,
                    );
                    let r1 = vshrq_n_u32(
                        vaddq_u32(
                            b1,
                            vaddq_u32(bias_base, vandq_u32(vshrq_n_u32(b1, 16), one)),
                        ),
                        16,
                    );
                    vst1q_u16(
                        dst.as_mut_ptr().add(off),
                        vcombine_u16(vmovn_u32(r0), vmovn_u32(r1)),
                    );
                }
            };
            pack_slice(&qkv_row[D..2 * D], &mut kv.key);
            pack_slice(&qkv_row[2 * D..3 * D], &mut kv.value);
        }
        #[cfg(not(target_arch = "aarch64"))]
        for j in 0..D {
            kv.key[j] = Self::pack(qkv_row[D + j]);
            kv.value[j] = Self::pack(qkv_row[2 * D + j]);
        }
    }
    #[inline]
    #[allow(unsafe_code)]
    fn dot_head(q: &[f32; HEAD], k: &[Self; HEAD]) -> f32 {
        #[cfg(target_arch = "aarch64")]
        unsafe {
            use std::arch::aarch64::*;
            let mut a0 = vdupq_n_f32(0.0);
            let mut a1 = vdupq_n_f32(0.0);
            let mut a2 = vdupq_n_f32(0.0);
            let mut a3 = vdupq_n_f32(0.0);
            for off in (0..HEAD).step_by(16) {
                let qp = q.as_ptr().add(off);
                let kp = k.as_ptr().add(off);
                let h0 = vld1q_u16(kp);
                let h1 = vld1q_u16(kp.add(8));
                let f0 = vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(h0), 16));
                let f1 = vreinterpretq_f32_u32(vshll_n_u16(vget_high_u16(h0), 16));
                let f2 = vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(h1), 16));
                let f3 = vreinterpretq_f32_u32(vshll_n_u16(vget_high_u16(h1), 16));
                a0 = vfmaq_f32(a0, vld1q_f32(qp), f0);
                a1 = vfmaq_f32(a1, vld1q_f32(qp.add(4)), f1);
                a2 = vfmaq_f32(a2, vld1q_f32(qp.add(8)), f2);
                a3 = vfmaq_f32(a3, vld1q_f32(qp.add(12)), f3);
            }
            vaddvq_f32(vaddq_f32(vaddq_f32(a0, a1), vaddq_f32(a2, a3)))
        }
        #[cfg(not(target_arch = "aarch64"))]
        {
            dot_fallback(q, k)
        }
    }
    #[inline]
    #[allow(unsafe_code)]
    fn axpy_head(out: &mut [f32; HEAD], p: f32, v: &[Self; HEAD]) {
        #[cfg(target_arch = "aarch64")]
        unsafe {
            use std::arch::aarch64::*;
            for off in (0..HEAD).step_by(16) {
                let op = out.as_mut_ptr().add(off);
                let vp = v.as_ptr().add(off);
                let h0 = vld1q_u16(vp);
                let h1 = vld1q_u16(vp.add(8));
                let f0 = vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(h0), 16));
                let f1 = vreinterpretq_f32_u32(vshll_n_u16(vget_high_u16(h0), 16));
                let f2 = vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(h1), 16));
                let f3 = vreinterpretq_f32_u32(vshll_n_u16(vget_high_u16(h1), 16));
                vst1q_f32(op, vfmaq_n_f32(vld1q_f32(op), f0, p));
                vst1q_f32(op.add(4), vfmaq_n_f32(vld1q_f32(op.add(4)), f1, p));
                vst1q_f32(op.add(8), vfmaq_n_f32(vld1q_f32(op.add(8)), f2, p));
                vst1q_f32(op.add(12), vfmaq_n_f32(vld1q_f32(op.add(12)), f3, p));
            }
        }
        #[cfg(not(target_arch = "aarch64"))]
        axpy_fallback(out, p, v);
    }
}

#[cfg(not(target_arch = "aarch64"))]
#[inline]
fn dot_fallback<T: Lane>(a: &[f32; HEAD], b: &[T; HEAD]) -> f32 {
    let mut sum = [0.0; 8];
    for (lhs, rhs) in a.as_chunks::<8>().0.iter().zip(b.as_chunks::<8>().0) {
        for i in 0..8 {
            sum[i] += lhs[i] * rhs[i].unpack();
        }
    }
    sum.iter().sum()
}

#[cfg(not(target_arch = "aarch64"))]
#[inline]
fn axpy_fallback<T: Lane>(out: &mut [f32; HEAD], p: f32, value: &[T; HEAD]) {
    for (o8, v8) in out
        .as_chunks_mut::<8>()
        .0
        .iter_mut()
        .zip(value.as_chunks::<8>().0)
    {
        for j in 0..8 {
            o8[j] += p * v8[j].unpack();
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
struct LayerKv<T> {
    key: [T; D],
    value: [T; D],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct NodeSlot<T> {
    hidden: [f32; D],
    layers: [LayerKv<T>; LAYERS],
}

// SAFETY: `f32` 与 `u16` 均为 `Pod`，`#[repr(C)]` 定长数组组合无任何填充字节。
#[allow(unsafe_code)]
unsafe impl<T: bytemuck::Zeroable> bytemuck::Zeroable for LayerKv<T> {}
#[allow(unsafe_code)]
unsafe impl<T: bytemuck::Pod> bytemuck::Pod for LayerKv<T> {}
#[allow(unsafe_code)]
unsafe impl<T: bytemuck::Zeroable> bytemuck::Zeroable for NodeSlot<T> {}
#[allow(unsafe_code)]
unsafe impl<T: bytemuck::Pod> bytemuck::Pod for NodeSlot<T> {}

pub(super) struct Network {
    // 节点主序匿名映射：仅 `0..used` 前缀页会被写入触页，其余页保持零页不占脏物理内存。
    storage: memmap2::MmapMut,
    hidden_sums: [f32; MAX_NODES],
    scratch: Vec<f32>,
    used: usize,
    bf16: bool,
    quant: Quantized,
}

impl Network {
    pub fn new(bf16: bool) -> std::io::Result<Self> {
        let slot_bytes = if bf16 {
            size_of::<NodeSlot<u16>>()
        } else {
            size_of::<NodeSlot<f32>>()
        };
        Ok(Self {
            storage: memmap2::MmapMut::map_anon(MAX_NODES * slot_bytes)?,
            hidden_sums: [0.0; MAX_NODES],
            scratch: Vec::new(),
            bf16,
            used: 0,
            quant: Quantized::default(),
        })
    }

    // 仅撤销尾部追加。下次 append 会覆写临时节点的 K、V、隐藏向量和行和。
    pub(super) fn truncate(&mut self, len: usize) {
        debug_assert!(len <= self.used);
        self.used = len;
    }

    pub fn reset(&mut self) {
        self.used = 0;
        if self.scratch.capacity() > 7 * SCRATCH_RETAIN_NODES * D {
            self.scratch.clear();
            self.scratch.shrink_to(7 * SCRATCH_RETAIN_NODES * D);
        }
    }

    pub fn compact(&mut self, retained: &[usize]) {
        if self.bf16 {
            self.relocate::<u16>(retained)
        } else {
            self.relocate::<f32>(retained)
        }
    }

    fn relocate<T: Lane>(&mut self, retained: &[usize]) {
        debug_assert!(retained.iter().all(|i| *i < self.used));
        let slots: &mut [NodeSlot<T>] = bytemuck::cast_slice_mut(&mut self.storage);
        for (dst, &src) in retained.iter().enumerate() {
            debug_assert!(dst <= src);
            if src != dst {
                slots[dst] = slots[src];
                self.hidden_sums[dst] = self.hidden_sums[src];
            }
        }
        self.used = retained.len();
    }

    pub fn extend_slim(
        &mut self,
        model: &Model,
        nodes: &[u32],
        positions: &[u16],
        vis_masks: &[[u64; 4]],
        seen: usize,
    ) {
        if self.bf16 {
            self.append::<u16>(model, nodes, positions, vis_masks, seen)
        } else {
            self.append::<f32>(model, nodes, positions, vis_masks, seen)
        }
    }

    fn append<T: Lane>(
        &mut self,
        model: &Model,
        nodes: &[u32],
        positions: &[u16],
        vis_masks: &[[u64; 4]],
        seen: usize,
    ) {
        let n = nodes.len();
        assert!(
            seen <= MAX_NODES
                && seen == self.used + n
                && positions.len() == n
                && vis_masks.len() == n
        );
        if n == 0 {
            return;
        }
        let needed = 7 * n * D;
        if self.scratch.len() < needed {
            self.scratch.resize(needed, 0.0);
        }
        let slots: &mut [NodeSlot<T>] = bytemuck::cast_slice_mut(&mut self.storage);
        let active_slots = &mut slots[..seen];
        let temp = &mut self.scratch[..needed];
        let (x, temp) = temp.split_at_mut(n * D);
        let (normalized, temp) = temp.split_at_mut(n * D);
        let (output, temp) = temp.split_at_mut(n * D);
        let intermediate = &mut temp[..n * 4 * D];
        let quant = &mut self.quant;
        for ((&id, &pos), row) in nodes.iter().zip(positions).zip(x.as_chunks_mut::<D>().0) {
            model.chars.row_into(
                &model.map,
                id as usize,
                &model.offset,
                &model.positions,
                pos as usize,
                row,
            );
        }
        for (layer_idx, block) in model.blocks.iter().enumerate() {
            block.ln1.apply(x, normalized);
            let qkv = &mut intermediate[..n * D * 3];
            block.qkv.apply(&model.map, normalized, n, qkv, quant);
            attention::<T>(active_slots, layer_idx, qkv, vis_masks, seen, normalized);
            block.proj.apply(&model.map, normalized, n, output, quant);
            residual(x, output);
            block.ln2.apply(x, normalized);
            block
                .up
                .apply(&model.map, normalized, n, intermediate, quant);
            gelu_inplace(intermediate);
            block.down.apply(&model.map, intermediate, n, output, quant);
            residual(x, output);
        }
        model.norm.apply(x, normalized);
        for ((slot, sum_dst), row) in active_slots[self.used..]
            .iter_mut()
            .zip(&mut self.hidden_sums[self.used..seen])
            .zip(normalized.as_chunks::<D>().0)
        {
            slot.hidden.copy_from_slice(row);
            *sum_dst = row_sum(row);
        }
        self.used = seen;
    }

    #[inline]
    pub fn predict(&self, model: &Model, step: usize, token: u32) -> f32 {
        assert!(step < self.used);
        let h_sum = self.hidden_sums[step];
        if self.bf16 {
            let slots: &[NodeSlot<u16>] = bytemuck::cast_slice(&self.storage);
            model
                .chars
                .dot_row_with_sum(&model.map, token as usize, &slots[step].hidden, h_sum)
        } else {
            let slots: &[NodeSlot<f32>] = bytemuck::cast_slice(&self.storage);
            model
                .chars
                .dot_row_with_sum(&model.map, token as usize, &slots[step].hidden, h_sum)
        }
    }
}

#[inline]
#[allow(unsafe_code)]
fn row_sum(row: &[f32; D]) -> f32 {
    #[cfg(target_arch = "aarch64")]
    unsafe {
        use std::arch::aarch64::*;
        let mut a0 = vdupq_n_f32(0.0);
        let mut a1 = vdupq_n_f32(0.0);
        let mut a2 = vdupq_n_f32(0.0);
        let mut a3 = vdupq_n_f32(0.0);
        for off in (0..D).step_by(16) {
            let p = row.as_ptr().add(off);
            a0 = vaddq_f32(a0, vld1q_f32(p));
            a1 = vaddq_f32(a1, vld1q_f32(p.add(4)));
            a2 = vaddq_f32(a2, vld1q_f32(p.add(8)));
            a3 = vaddq_f32(a3, vld1q_f32(p.add(12)));
        }
        vaddvq_f32(vaddq_f32(vaddq_f32(a0, a1), vaddq_f32(a2, a3)))
    }
    #[cfg(not(target_arch = "aarch64"))]
    row.iter().sum()
}

/// exp(2x) 的 [13/13] Padé 逼近 P(x)/P(-x)。取奇部与偶部之比即得 tanh。
/// 系数在编译期生成；aarch64 下用 NEON 4 路并行执行，标量函数保留作回退与单测核验。
#[inline]
fn tanh(x: f32) -> f32 {
    let x = x.clamp(-9., 9.);
    let square = x * x;
    let (mut odd, mut even) = (PADE_C[13], PADE_C[12]);
    for j in (0..6).rev() {
        odd = odd * square + PADE_C[2 * j + 1];
        even = even * square + PADE_C[2 * j];
    }
    (x * odd / even).clamp(-1., 1.)
}

#[inline]
#[allow(unsafe_code)]
fn gelu_inplace(buf: &mut [f32]) {
    #[cfg(target_arch = "aarch64")]
    {
        use std::arch::aarch64::*;
        let (chunks, tail) = buf.as_chunks_mut::<4>();
        // SAFETY: aarch64 标配 NEON；chunks_mut::<4> 保证每组恰好 4 个 f32。
        unsafe {
            let half = vdupq_n_f32(0.5);
            let one = vdupq_n_f32(1.0);
            let neg_one = vdupq_n_f32(-1.0);
            let nine = vdupq_n_f32(9.0);
            let neg_nine = vdupq_n_f32(-9.0);
            let k0 = vdupq_n_f32(0.797_884_6);
            let k1 = vdupq_n_f32(0.044_715);
            let c: [float32x4_t; 14] = std::array::from_fn(|i| vdupq_n_f32(PADE_C[i]));
            for chunk in chunks {
                let a = vld1q_f32(chunk.as_ptr());
                let a2 = vmulq_f32(a, a);
                let inner = vmulq_f32(k0, vfmaq_f32(a, k1, vmulq_f32(a2, a)));
                let x = vminq_f32(vmaxq_f32(inner, neg_nine), nine);
                let sq = vmulq_f32(x, x);
                let mut odd = c[13];
                let mut even = c[12];
                for j in (0..6).rev() {
                    odd = vfmaq_f32(c[2 * j + 1], odd, sq);
                    even = vfmaq_f32(c[2 * j], even, sq);
                }
                let t = vminq_f32(vmaxq_f32(vdivq_f32(vmulq_f32(x, odd), even), neg_one), one);
                let out = vmulq_f32(vmulq_f32(half, a), vaddq_f32(one, t));
                vst1q_f32(chunk.as_mut_ptr(), out);
            }
        }
        for v in tail {
            let a = *v;
            *v = 0.5 * a * (1. + tanh(0.797_884_6 * (a + 0.044715 * a * a * a)));
        }
    }
    #[cfg(not(target_arch = "aarch64"))]
    for v in buf {
        let a = *v;
        *v = 0.5 * a * (1. + tanh(0.797_884_6 * (a + 0.044715 * a * a * a)));
    }
}

#[test]
fn activation_saturates_and_matches_tanh() {
    for i in -200_000..=200_000 {
        let x = i as f32 * 0.0001;
        assert!((x.tanh() - tanh(x)).abs() < 0.000_000_6);
        assert!(tanh(x).abs() <= 1.);
    }
    let mut vec_vals: Vec<f32> = (-2048..2048).map(|i| i as f32 * 0.01).collect();
    let expected: Vec<f32> = vec_vals
        .iter()
        .map(|&a| 0.5 * a * (1. + tanh(0.797_884_6 * (a + 0.044715 * a * a * a))))
        .collect();
    gelu_inplace(&mut vec_vals);
    for (g, e) in vec_vals.iter().zip(&expected) {
        assert!((g - e).abs() <= 2e-6, "got={g} expected={e}");
    }
}

#[inline]
#[allow(unsafe_code)]
fn residual(x: &mut [f32], y: &[f32]) {
    #[cfg(target_arch = "aarch64")]
    {
        use std::arch::aarch64::*;
        let (xc, xt) = x.as_chunks_mut::<16>();
        let (yc, yt) = y.as_chunks::<16>();
        unsafe {
            for (xb, yb) in xc.iter_mut().zip(yc) {
                let xp = xb.as_mut_ptr();
                let yp = yb.as_ptr();
                vst1q_f32(xp, vaddq_f32(vld1q_f32(xp), vld1q_f32(yp)));
                vst1q_f32(
                    xp.add(4),
                    vaddq_f32(vld1q_f32(xp.add(4)), vld1q_f32(yp.add(4))),
                );
                vst1q_f32(
                    xp.add(8),
                    vaddq_f32(vld1q_f32(xp.add(8)), vld1q_f32(yp.add(8))),
                );
                vst1q_f32(
                    xp.add(12),
                    vaddq_f32(vld1q_f32(xp.add(12)), vld1q_f32(yp.add(12))),
                );
            }
        }
        for (v, b) in xt.iter_mut().zip(yt) {
            *v += *b;
        }
    }
    #[cfg(not(target_arch = "aarch64"))]
    for (v, b) in x.iter_mut().zip(y) {
        *v += b;
    }
}

impl Norm {
    #[allow(unsafe_code)]
    fn apply(&self, x: &[f32], norm: &mut [f32]) {
        for (row, n) in x.as_chunks::<D>().0.iter().zip(norm.as_chunks_mut::<D>().0) {
            #[cfg(target_arch = "aarch64")]
            unsafe {
                use std::arch::aarch64::*;
                let mean = row_sum(row) * (1.0 / D as f32);
                let vmean = vdupq_n_f32(mean);
                let mut v0 = vdupq_n_f32(0.0);
                let mut v1 = vdupq_n_f32(0.0);
                let mut v2 = vdupq_n_f32(0.0);
                let mut v3 = vdupq_n_f32(0.0);
                for off in (0..D).step_by(16) {
                    let p = row.as_ptr().add(off);
                    let d0 = vsubq_f32(vld1q_f32(p), vmean);
                    let d1 = vsubq_f32(vld1q_f32(p.add(4)), vmean);
                    let d2 = vsubq_f32(vld1q_f32(p.add(8)), vmean);
                    let d3 = vsubq_f32(vld1q_f32(p.add(12)), vmean);
                    v0 = vfmaq_f32(v0, d0, d0);
                    v1 = vfmaq_f32(v1, d1, d1);
                    v2 = vfmaq_f32(v2, d2, d2);
                    v3 = vfmaq_f32(v3, d3, d3);
                }
                let var =
                    vaddvq_f32(vaddq_f32(vaddq_f32(v0, v1), vaddq_f32(v2, v3))) * (1.0 / D as f32);
                let vscale = vdupq_n_f32(1.0 / (var + 1e-5).sqrt());
                for off in (0..D).step_by(8) {
                    let rp = row.as_ptr().add(off);
                    let wp = self.weight.as_ptr().add(off);
                    let bp = self.bias.as_ptr().add(off);
                    let np = n.as_mut_ptr().add(off);
                    let s0 = vmulq_f32(vsubq_f32(vld1q_f32(rp), vmean), vscale);
                    let s1 = vmulq_f32(vsubq_f32(vld1q_f32(rp.add(4)), vmean), vscale);
                    vst1q_f32(np, vfmaq_f32(vld1q_f32(bp), s0, vld1q_f32(wp)));
                    vst1q_f32(
                        np.add(4),
                        vfmaq_f32(vld1q_f32(bp.add(4)), s1, vld1q_f32(wp.add(4))),
                    );
                }
                continue;
            }
            #[cfg(not(target_arch = "aarch64"))]
            {
                let mut m_acc = [0.0f32; 8];
                for chunk in row.as_chunks::<8>().0 {
                    for i in 0..8 {
                        m_acc[i] += chunk[i];
                    }
                }
                let mean = m_acc.iter().sum::<f32>() * (1.0 / D as f32);
                let mut v_acc = [0.0f32; 8];
                for chunk in row.as_chunks::<8>().0 {
                    for i in 0..8 {
                        let d = chunk[i] - mean;
                        v_acc[i] += d * d;
                    }
                }
                let var = v_acc.iter().sum::<f32>() * (1.0 / D as f32);
                let scale = 1. / (var + 1e-5).sqrt();
                for i in 0..D {
                    n[i] = (row[i] - mean) * scale * self.weight[i] + self.bias[i];
                }
            }
        }
    }
}

/// Softmax 专用的非正区间 `exp(x)`（`x <= 0`），采用 Cody-Waite 范围约简 + 6 阶极小极大逼近，
/// 相对误差 `< 2e-7`，省去逐元素调用 libm `expf`。
#[inline]
fn fast_exp_neg(x: f32) -> f32 {
    if x <= -87.3 {
        return 0.0;
    }
    const INV_LN2: f32 = core::f32::consts::LOG2_E;
    const LN2_HI: f32 = 0.693_145_75;
    const LN2_LO: f32 = 1.428_606_8e-6;
    let k = (x * INV_LN2).round_ties_even();
    let r = (x - k * LN2_HI) - k * LN2_LO;
    let p = 1.0
        + r * (1.0
            + r * (0.5
                + r * (0.166_666_67
                    + r * (0.041_666_668 + r * (0.008_333_334 + r * 0.001_388_888_9)))));
    let ki = k as i32;
    if ki <= -126 {
        return 0.0;
    }
    p * f32::from_bits(((ki + 127) as u32) << 23)
}

#[test]
fn fast_exp_neg_matches_std_exp_on_softmax_domain() {
    for i in -870_000..=0 {
        let x = i as f32 * 0.0001;
        let expected = x.exp();
        let got = fast_exp_neg(x);
        let tol = expected * 5e-6 + 1e-37;
        assert!((got - expected).abs() <= tol, "x={x}: {got} vs {expected}");
    }
}

fn attention<T: Lane>(
    slots: &mut [NodeSlot<T>],
    layer_idx: usize,
    qkv: &[f32],
    vis_masks: &[[u64; 4]],
    seen: usize,
    dst: &mut [f32],
) {
    let before = seen - qkv.len() / (3 * D);
    for (i, row) in qkv.as_chunks::<{ 3 * D }>().0.iter().enumerate() {
        T::pack_kv_row(row, &mut slots[before + i].layers[layer_idx]);
    }
    let slots: &[NodeSlot<T>] = slots;
    let mut ids = [0usize; MAX_NODES];
    let mut scores = [0f32; MAX_NODES];
    for ((q, mask), result) in qkv
        .as_chunks::<{ 3 * D }>()
        .0
        .iter()
        .zip(vis_masks)
        .zip(dst.as_chunks_mut::<D>().0)
    {
        let mut count = 0;
        for (word_idx, &word) in mask.iter().enumerate() {
            let mut bits = word;
            while bits != 0 {
                let bit = bits.trailing_zeros() as usize;
                let id = word_idx * 64 + bit;
                if id < seen {
                    ids[count] = id;
                    count += 1;
                }
                bits &= bits - 1;
            }
        }
        let q_heads = q[..D].as_chunks::<HEAD>().0;
        let out_heads = result.as_chunks_mut::<HEAD>().0;
        for (head_idx, (q_head, out)) in q_heads.iter().zip(out_heads).enumerate() {
            let head = head_idx * HEAD;
            let mut hi = f32::NEG_INFINITY;
            for i in 0..count {
                let key: &[T; HEAD] = slots[ids[i]].layers[layer_idx].key[head..head + HEAD]
                    .try_into()
                    .unwrap();
                let score = T::dot_head(q_head, key) * 0.125;
                hi = hi.max(score);
                scores[i] = score;
            }
            let mut sum = 0.;
            for v in &mut scores[..count] {
                *v = fast_exp_neg(*v - hi);
                sum += *v;
            }
            let inv_sum = 1.0 / sum;
            out.fill(0.);
            for i in 0..count {
                let p = scores[i] * inv_sum;
                if p < 1.0e-7 {
                    continue;
                }
                let value: &[T; HEAD] = slots[ids[i]].layers[layer_idx].value[head..head + HEAD]
                    .try_into()
                    .unwrap();
                T::axpy_head(out, p, value);
            }
        }
    }
}
