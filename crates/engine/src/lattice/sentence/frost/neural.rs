//! 白霜公开包的两个 32 维预测头。矩阵只在挂载时解码一次，量化词向量按需读取。
//! 以词图实际边界取词。单字作为词和作为相邻词边缘时有两套不同的向量。
use super::{find, u16_at, u32_at};
use std::io::{Error, ErrorKind, Result};
mod sequence;
pub(crate) use sequence::{Sequence, WordSpace};

const N: usize = 32;
const CHAR_COUNT: usize = 0x5200;
const PARAMETERS: usize = 6336;
const QUANT: f32 = 1. / 32.;
type Vector = [f32; N];

fn invalid() -> Error {
    Error::new(ErrorKind::InvalidData, "白霜神经模型布局或参数异常")
}

fn region(bytes: &[u8], offset: usize, len: usize) -> Result<&[u8]> {
    bytes
        .get(offset..)
        .and_then(|b| b.get(..len))
        .ok_or_else(invalid)
}

struct Table {
    offset: usize,
    count: usize,
    pool: usize,
    stride: usize,
}

impl Table {
    fn checked(
        data: &[u8],
        offset: usize,
        count: usize,
        pool: usize,
        stride: usize,
    ) -> Result<Self> {
        let rows = region(data, offset, count.checked_mul(stride).ok_or_else(invalid)?)?;
        let strings = data.get(pool..).ok_or_else(invalid)?;
        let mut last = &[][..];
        for row in rows.chunks_exact(stride) {
            let key = region(strings, u32_at(row, 0), u16_at(row, 4))?;
            if key <= last || std::str::from_utf8(key).is_err() {
                return Err(invalid());
            }
            last = key;
        }
        Ok(Self {
            offset,
            count,
            pool,
            stride,
        })
    }

    fn verified(
        data: &[u8],
        offset: usize,
        count: usize,
        pool: usize,
        stride: usize,
    ) -> Result<Self> {
        let rows = region(data, offset, count.checked_mul(stride).ok_or_else(invalid)?)?;
        let strings = data.get(pool..).ok_or_else(invalid)?;
        if count > 0 {
            for idx in [0, count - 1] {
                let row = &rows[idx * stride..(idx + 1) * stride];
                let key = region(strings, u32_at(row, 0), u16_at(row, 4))?;
                if std::str::from_utf8(key).is_err() {
                    return Err(invalid());
                }
            }
        }
        Ok(Self {
            offset,
            count,
            pool,
            stride,
        })
    }

    fn lookup<'a>(&self, data: &'a [u8], word: &str) -> Option<&'a [u8]> {
        let index = find(self.count, |i| {
            let at = self.offset + self.stride * i;
            let start = self.pool + u32_at(data, at);
            data[start..start + u16_at(data, at + 4)].cmp(word.as_bytes())
        })?;
        let at = self.offset + index * self.stride;
        Some(&data[at + 8..at + self.stride])
    }
}

fn unpack(data: &[u8]) -> Vector {
    std::array::from_fn(|i| (data[i] as i8) as f32 * QUANT)
}

fn add_residual(v: &mut Vector, residual: Option<&[u8]>) {
    if let Some(r) = residual {
        for (x, delta) in v.iter_mut().zip(r) {
            *x = (*x + (*delta as i8) as f32 * QUANT).clamp(-127. * QUANT, 127. * QUANT);
        }
    }
}

#[inline]
fn dot(x: &[f32], y: &Vector) -> f32 {
    let mut lanes = [0.; 8];
    for i in (0..N).step_by(8) {
        for j in 0..8 {
            lanes[j] += x[i + j] * y[i + j];
        }
    }
    lanes.iter().sum()
}

struct Net(Box<[f32]>);

impl Net {
    fn load(data: &[u8], offset: usize) -> Result<Self> {
        let block = region(data, offset, PARAMETERS * 4)?;
        let values: Box<[_]> = block
            .as_chunks::<4>()
            .0
            .iter()
            .map(|bytes| f32::from_le_bytes(*bytes))
            .collect();
        if values.iter().any(|value| !value.is_finite())
            || values[6208..6240]
                .iter()
                .any(|value| !(0.0..=1.0).contains(value))
        {
            return Err(invalid());
        }
        Ok(Self(values))
    }

    fn row(&self, offset: usize, row: usize) -> &[f32] {
        &self.0[offset + N * row..][..N]
    }

    fn advance(&self, prior: Option<&Step>, x: &Vector) -> Vector {
        std::array::from_fn(|i| {
            let alpha = self.0[6208 + i];
            let (old, delta) = prior.map_or((self.0[6240 + i], 0.), |s| {
                (s.memory[i], 0.35 * s.activation[i])
            });
            alpha * old + (1. - alpha) * (x[i] + delta).tanh()
        })
    }

    fn predict(&self, prior: Option<&Step>, context: &Vector, edge: &Vector) -> Step {
        let memory = self.advance(prior, context);
        let activation = std::array::from_fn(|i| {
            let z =
                dot(self.row(0, i), context) + dot(self.row(1024, i), &memory) + self.0[2048 + i];
            z / (1. + (-z).exp())
        });
        let words = std::array::from_fn(|i| {
            dot(self.row(2080, i), &activation)
                + dot(self.row(3104, i), context)
                + dot(self.row(4128, i), &memory)
                + self.0[5152 + i]
        });
        let boundary = std::array::from_fn(|i| dot(self.row(5184, i), edge));
        Step {
            memory,
            activation,
            words,
            boundary,
        }
    }
}

/// 同一历史上的不同候选只需分别做向量点积，不逐词重复运行矩阵。
pub(crate) struct Step {
    memory: Vector,
    activation: Vector,
    words: Vector,
    boundary: Vector,
}

pub(crate) struct Network {
    pub(super) concepts: Option<WordSpace>,
    ids: usize,
    vectors: usize,
    lexicon: Table,
    forward: Net,
    backward: Net,
    corrections: Table,
    chars: usize,
    char_count: usize,
}

impl Network {
    #[allow(dead_code)]
    pub(crate) fn load(b: &[u8]) -> Result<Self> {
        Self::load_inner(b, false, true)
    }

    pub(crate) fn load_verified(b: &[u8], include_backward: bool) -> Result<Self> {
        Self::load_inner(b, true, include_backward)
    }

    fn load_inner(b: &[u8], preverified: bool, include_backward: bool) -> Result<Self> {
        let footer = region(b, b.len().checked_sub(48).ok_or_else(invalid)?, 48)?;
        if &footer[..4] != b"LKEX"
            || u32_at(footer, 4) != 1
            || &footer[32..36] != b"LNLM"
            || u32_at(footer, 36) != 2
        {
            return Err(invalid());
        }
        let core = u32_at(footer, 40);
        let primary = region(b, core, u32_at(footer, 44))?;
        let back = u32_at(footer, 8);
        let reverse = region(b, back, u32_at(footer, 12))?;
        if primary.len() < 32
            || reverse.len() < 32
            || &primary[..4] != b"LNLM"
            || u32_at(primary, 4) != N
            || &reverse[..4] != b"LNBR"
            || u32_at(reverse, 4) != 2
            || u32_at(reverse, 8) != N
            || u32_at(reverse, 12) != PARAMETERS
            || b.len() < 64
        {
            return Err(invalid());
        }
        let ids = u32_at(primary, 12);
        let vectors = u32_at(primary, 16);
        let count = u32_at(primary, 8);
        // 主表中的偏移相对全包，反向残差表的偏移相对 LNBR。
        let local = |addr: usize| addr.checked_sub(core).ok_or_else(invalid);
        let indices = region(primary, local(ids)?, CHAR_COUNT * 2)?;
        if !preverified && (0..CHAR_COUNT).any(|i| u16_at(indices, i * 2) > count) {
            return Err(invalid());
        }
        region(primary, local(vectors)?, (count + 1) * 64)?;
        let words = u32_at(primary, 20);
        let entries = u32_at(primary, 24);
        region(primary, local(entries)?, words * 72)?;
        let open_table = if preverified {
            Table::verified
        } else {
            Table::checked
        };
        let lexicon = open_table(b, entries, words, u32_at(b, 60), 72)?;
        let forward = Net::load(primary, local(u32_at(primary, 28))?)?;
        let (backward, corrections, chars, char_count) = if include_backward {
            let backward = Net::load(reverse, 32)?;
            let char_count = u32_at(reverse, 16);
            let offset = u32_at(reverse, 20);
            let deltas = region(reverse, offset, char_count * 36)?;
            if !preverified {
                for i in 0..char_count {
                    let code = u16_at(deltas, i * 36);
                    if code >= CHAR_COUNT || (i > 0 && u16_at(deltas, (i - 1) * 36) >= code) {
                        return Err(invalid());
                    }
                }
            }
            let n = u32_at(reverse, 24);
            let start = u32_at(reverse, 28);
            let mut corrections = open_table(reverse, start, n, start + 40 * n, 40)?;
            corrections.offset += back;
            corrections.pool += back;
            (backward, corrections, back + offset, char_count)
        } else {
            (
                Net(Box::new([])),
                Table {
                    offset: 0,
                    count: 0,
                    pool: 0,
                    stride: 40,
                },
                0,
                0,
            )
        };
        Ok(Self {
            concepts: None,
            ids,
            vectors,
            lexicon,
            forward,
            backward,
            corrections,
            chars,
            char_count,
        })
    }

    fn character<'a>(&self, b: &'a [u8], c: char) -> Option<&'a [u8]> {
        let code = (c as usize).checked_sub(0x4e00)?;
        if code >= CHAR_COUNT {
            return None;
        }
        let id = u16_at(b, self.ids + code * 2);
        if id == 0 {
            return None;
        }
        Some(&b[self.vectors + 64 * id..][..64])
    }

    fn word<'a>(&self, b: &'a [u8], s: &str) -> Option<&'a [u8]> {
        self.lexicon.lookup(b, s).or_else(|| {
            let mut chars = s.chars();
            let c = chars.next()?;
            if chars.next().is_some() {
                return None;
            }
            self.character(b, c)
        })
    }

    fn net(&self, backwards: bool) -> &Net {
        if backwards {
            &self.backward
        } else {
            &self.forward
        }
    }

    pub(crate) fn predict(
        &self,
        b: &[u8],
        prev: Option<&Step>,
        word: &str,
        backwards: bool,
    ) -> Option<Step> {
        let adjacent = if backwards {
            word.chars().next()?
        } else {
            word.chars().next_back()?
        };
        let context = unpack(self.word(b, word)?);
        let edge = unpack(self.character(b, adjacent)?);
        Some(self.net(backwards).predict(prev, &context, &edge))
    }

    pub(crate) fn score(
        &self,
        b: &[u8],
        state: &Step,
        word: &str,
        backwards: bool,
        terminal: bool,
    ) -> Option<i32> {
        let adjacent = if backwards {
            word.chars().next_back()?
        } else {
            word.chars().next()?
        };
        let record = self.word(b, word)?;
        let mut target = unpack(&record[32..]);
        let mut edge = unpack(&self.character(b, adjacent)?[32..]);
        if backwards {
            add_residual(&mut target, self.corrections.lookup(b, word));
            let code = (adjacent as usize).checked_sub(0x4e00)?;
            let index = find(self.char_count, |i| {
                u16_at(b, self.chars + i * 36).cmp(&code)
            });
            add_residual(
                &mut edge,
                index.map(|i| &b[self.chars + i * 36 + 4..][..32]),
            );
        }
        let mut score = dot(&state.words, &target) + 0.30 * dot(&state.boundary, &edge);
        if terminal {
            let net = self.net(backwards);
            let x = unpack(record);
            let memory = net.advance(Some(state), &x);
            let stop = dot(net.row(6272, 0), &memory) + dot(net.row(6304, 0), &x);
            score += if backwards { 0.25 * stop } else { 0.35 * stop };
        }
        score
            .is_finite()
            .then(|| (score * 170.).round().clamp(-560., 520.) as i32)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn invalid_or_truncated_models_do_not_load() {
        for n in [0, 32, 47, 48, 64, 256] {
            assert!(Network::load(&vec![0; n]).is_err());
        }
        let mut corrupt = vec![0; PARAMETERS * 4];
        corrupt[0..4].copy_from_slice(&f32::NAN.to_le_bytes());
        assert!(Net::load(&corrupt, 0).is_err());
    }

    #[test]
    #[ignore = "需要 FROST_DIR 中的白霜 v0.9.12 公开数据包"]
    fn public_network_matches_independent_word_and_edge_scores() {
        let dir = std::path::PathBuf::from(std::env::var_os("FROST_DIR").unwrap());
        let b = std::fs::read(dir.join("rime-frost.lokeypack")).unwrap();
        let net = Network::load(&b).unwrap();
        // 独立的矩阵计算结果。固定词界，覆盖单字词和字边缘向量不同的情形。
        let tokens = ["我", "觉得", "最", "重要", "的", "是", "打字"];
        for reverse in [false, true] {
            let mut sequence = tokens;
            if reverse {
                sequence.reverse();
            }
            let expected = if reverse {
                [
                    (491, 520),
                    (163, 383),
                    (352, 455),
                    (-15, 28),
                    (-90, 240),
                    (111, 299),
                ]
            } else {
                [
                    (520, 520),
                    (520, 419),
                    (520, 520),
                    (485, 453),
                    (147, 16),
                    (520, 520),
                ]
            };
            let mut step = None;
            for (pair, (partial, terminal)) in sequence.windows(2).zip(expected) {
                let predictor = net.predict(&b, step.as_ref(), pair[0], reverse).unwrap();
                for (end, score) in [(false, partial), (true, terminal)] {
                    let got = net.score(&b, &predictor, pair[1], reverse, end).unwrap();
                    assert!(
                        (got - score).abs() <= 1,
                        "{pair:?} {reverse} {end}: {got} vs {score}"
                    );
                }
                assert_eq!(net.score(&b, &predictor, "𠀀", reverse, false), None);
                step = Some(predictor);
            }
        }
    }
}
