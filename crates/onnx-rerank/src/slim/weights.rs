//! 固定版本的只读布局，见 scripts/pack_sentence_weights.py。
//! 权重和字表只保存映射区间，少量归一化、零点、偏置常数在打开时按小端解码。
use super::{Row, D, LAYERS};
use memmap2::Mmap;
use std::ops::Range;
use std::sync::Arc;
use std::{io, path::Path};

const BYTES: usize = 8_166_596;
const SHA256: [u8; 32] = [
    0x2c, 0xd6, 0x9c, 0x3d, 0xc0, 0x80, 0xec, 0xba, 0x12, 0xcc, 0x97, 0x55, 0xbc, 0x1f, 0xdc, 0x41,
    0x34, 0xef, 0xd4, 0x3b, 0x93, 0xce, 0x23, 0x0d, 0xe5, 0x52, 0x4d, 0x0e, 0xbe, 0xd9, 0x3a, 0xd8,
];

pub(super) struct Model {
    pub map: Arc<Mmap>,
    ids: Range<usize>,
    bmp_ids: Box<[u16; 65_536]>,
    pub chars: Table,
    pub positions: Table,
    pub offset: Row,
    pub blocks: Vec<Transformer>,
    pub norm: Norm,
}

pub(super) struct Transformer {
    pub ln1: Norm,
    pub qkv: Linear,
    pub proj: Linear,
    pub ln2: Norm,
    pub up: Linear,
    pub down: Linear,
}

pub(super) struct Norm {
    pub weight: Row,
    pub bias: Row,
}

pub(super) struct Table {
    data: Range<usize>,
    scale: f32,
    zero: f32,
}

impl Table {
    #[inline]
    pub fn row_into(
        &self,
        map: &[u8],
        index: usize,
        offset: &Row,
        pos: &Table,
        pos_idx: usize,
        dst: &mut [f32; D],
    ) {
        let c_bytes = &map[self.data.clone()][index * D..][..D];
        let p_bytes = &map[pos.data.clone()][pos_idx * D..][..D];
        let (c_scale, c_bias) = (self.scale, -self.zero * self.scale);
        let (p_scale, p_bias) = (pos.scale, -pos.zero * pos.scale);
        let base_bias = c_bias + p_bias;
        for j in 0..D {
            dst[j] = (c_bytes[j] as f32).mul_add(
                c_scale,
                (p_bytes[j] as f32).mul_add(p_scale, offset[j] + base_bias),
            );
        }
    }

    #[inline]
    #[allow(unsafe_code)]
    pub fn dot_row_with_sum(
        &self,
        map: &[u8],
        index: usize,
        hidden: &[f32; D],
        hidden_sum: f32,
    ) -> f32 {
        let bytes = &map[self.data.clone()][index * D..][..D];
        #[cfg(target_arch = "aarch64")]
        {
            use std::arch::aarch64::*;
            // SAFETY: aarch64 标配 NEON；`hidden` 与 `bytes` 长度均为 `D == 256`（16 个 16 元素块）。
            let dot_hb = unsafe {
                let mut acc0 = vdupq_n_f32(0.0);
                let mut acc1 = vdupq_n_f32(0.0);
                let mut acc2 = vdupq_n_f32(0.0);
                let mut acc3 = vdupq_n_f32(0.0);
                for chunk in 0..(D / 16) {
                    let off = chunk * 16;
                    let b16 = vld1q_u8(bytes.as_ptr().add(off));
                    let lo16 = vmovl_u8(vget_low_u8(b16));
                    let hi16 = vmovl_u8(vget_high_u8(b16));
                    let f0 = vcvtq_f32_u32(vmovl_u16(vget_low_u16(lo16)));
                    let f1 = vcvtq_f32_u32(vmovl_u16(vget_high_u16(lo16)));
                    let f2 = vcvtq_f32_u32(vmovl_u16(vget_low_u16(hi16)));
                    let f3 = vcvtq_f32_u32(vmovl_u16(vget_high_u16(hi16)));
                    let hp = hidden.as_ptr().add(off);
                    acc0 = vfmaq_f32(acc0, vld1q_f32(hp), f0);
                    acc1 = vfmaq_f32(acc1, vld1q_f32(hp.add(4)), f1);
                    acc2 = vfmaq_f32(acc2, vld1q_f32(hp.add(8)), f2);
                    acc3 = vfmaq_f32(acc3, vld1q_f32(hp.add(12)), f3);
                }
                vaddvq_f32(vaddq_f32(vaddq_f32(acc0, acc1), vaddq_f32(acc2, acc3)))
            };
            (dot_hb - self.zero * hidden_sum) * self.scale
        }
        #[cfg(not(target_arch = "aarch64"))]
        {
            let mut sum = [0.0f32; 8];
            for (lhs, rhs) in hidden
                .as_chunks::<8>()
                .0
                .iter()
                .zip(bytes.as_chunks::<8>().0)
            {
                for i in 0..8 {
                    sum[i] += lhs[i] * (rhs[i] as f32);
                }
            }
            (sum.iter().sum::<f32>() - self.zero * hidden_sum) * self.scale
        }
    }
}

pub(super) struct Linear {
    pub data: Range<usize>,
    pub scale: f32,
    pub zero: i32,
    pub correction: Vec<i32>,
    pub bias: Vec<f32>,
}

struct Layout<'a> {
    map: &'a [u8],
    at: usize,
}

impl Layout<'_> {
    fn advance(&mut self, size: usize) -> Range<usize> {
        let start = self.at;
        self.at += size;
        start..self.at
    }

    fn next(&mut self) -> [u8; 4] {
        let range = self.advance(4);
        self.map[range].try_into().unwrap()
    }

    fn floats(&mut self) -> Row {
        std::array::from_fn(|_| f32::from_le_bytes(self.next()))
    }

    fn table(&mut self, count: usize) -> Table {
        Table {
            scale: f32::from_le_bytes(self.next()),
            zero: u32::from_le_bytes(self.next()) as f32,
            data: self.advance(count * D),
        }
    }

    fn norm(&mut self) -> Norm {
        Norm {
            weight: self.floats(),
            bias: self.floats(),
        }
    }

    fn linear(&mut self, input: usize, output: usize) -> Linear {
        Linear {
            scale: f32::from_le_bytes(self.next()),
            zero: i32::from_le_bytes(self.next()),
            correction: (0..output)
                .map(|_| i32::from_le_bytes(self.next()))
                .collect(),
            bias: (0..output)
                .map(|_| f32::from_le_bytes(self.next()))
                .collect(),
            data: self.advance(input * output),
        }
    }

    fn block(&mut self) -> Transformer {
        Transformer {
            ln1: self.norm(),
            qkv: self.linear(D, 3 * D),
            proj: self.linear(D, D),
            ln2: self.norm(),
            up: self.linear(D, 4 * D),
            down: self.linear(4 * D, D),
        }
    }
}

impl Model {
    pub fn open(path: &Path) -> io::Result<Self> {
        let invalid = || io::Error::new(io::ErrorKind::InvalidData, "只支持钉住的 6×256 整句模型");
        let map = msime_engine::sentence::open_verified_mmap(
            path,
            BYTES,
            &SHA256,
            "只支持钉住的 6×256 整句模型",
        )?;
        if !map.starts_with(b"MSQ8LM01") {
            return Err(invalid());
        }
        let mut layout = Layout { map: &map, at: 8 };
        let count = u32::from_le_bytes(layout.next()) as usize;
        let ids = layout.advance(count * 8);
        let chars = layout.table(12288);
        let positions = layout.table(256);
        let offset = layout.floats();
        let blocks = (0..LAYERS).map(|_| layout.block()).collect();
        let norm = layout.norm();
        if layout.at != BYTES {
            return Err(invalid());
        }
        let mut bmp_vec = vec![1u16; 65_536];
        let (entries, _) = map[ids.clone()].as_chunks::<8>();
        for e in entries {
            let cp = u32::from_le_bytes(e[..4].try_into().unwrap());
            let token_id = u32::from_le_bytes(e[4..].try_into().unwrap());
            if cp < 65_536 && token_id < 65_536 {
                bmp_vec[cp as usize] = token_id as u16;
            }
        }
        let bmp_ids: Box<[u16; 65_536]> = bmp_vec.into_boxed_slice().try_into().ok().unwrap();
        Ok(Self {
            map,
            ids,
            bmp_ids,
            chars,
            positions,
            offset,
            blocks,
            norm,
        })
    }

    #[inline]
    pub fn id(&self, c: char) -> u32 {
        let cp = c as u32;
        if cp < 65_536 {
            return u32::from(self.bmp_ids[cp as usize]);
        }
        let (entries, _) = self.map[self.ids.clone()].as_chunks::<8>();
        entries
            .binary_search_by_key(&cp, |e| u32::from_le_bytes(e[..4].try_into().unwrap()))
            .map(|i| u32::from_le_bytes(entries[i][4..].try_into().unwrap()))
            .unwrap_or(1)
    }

    pub fn sample_chars(&self, limit: usize) -> Vec<char> {
        let (entries, _) = self.map[self.ids.clone()].as_chunks::<8>();
        entries
            .iter()
            .filter_map(|e| char::from_u32(u32::from_le_bytes(e[..4].try_into().unwrap())))
            .filter(|c| ('\u{4e00}'..='\u{9fff}').contains(c))
            .take(limit)
            .collect()
    }
}
