//! 只在语义线程使用白霜包内的 32 维预测和词义投影。缓存归本段所有，不保存跨句主题。
use super::{
    dot, invalid, region, u16_at, u32_at, unpack, Network, Result, Step, Table, Vector, CHAR_COUNT,
    N,
};
use std::collections::HashMap;

const PREFIX_LIMIT: usize = 384;
const WORD_LIMIT: usize = 256;

pub(crate) struct WordSpace {
    words: Table,
    ids: usize,
    vectors: usize,
    matrix: Box<[f32]>,
    scale: f32,
    cap: f32,
}

struct Meaning {
    output: Vector,
    input: Vector,
}

impl WordSpace {
    pub(crate) fn open_verified(data: &[u8]) -> Result<Self> {
        Self::open_inner(data, true)
    }

    #[allow(dead_code)]
    pub(crate) fn open(data: &[u8]) -> Result<Self> {
        Self::open_inner(data, false)
    }

    fn open_inner(data: &[u8], preverified: bool) -> Result<Self> {
        let footer = region(data, data.len().checked_sub(48).ok_or_else(invalid)?, 48)?;
        let start = u32_at(footer, 24);
        let s = region(data, start, u32_at(footer, 28))?;
        if s.len() < 48
            || &s[..4] != b"LNS6"
            || u32_at(s, 4) != 1
            || u32_at(s, 8) != N
            || u32_at(s, 12) != 1
        {
            return Err(invalid());
        }
        let count = u32_at(s, 16);
        let ids = u32_at(s, 20);
        let vectors = u32_at(s, 24);
        let indices = region(s, ids, CHAR_COUNT * 2)?;
        if count > CHAR_COUNT
            || (!preverified && (0..CHAR_COUNT).any(|i| u16_at(indices, i * 2) > count))
        {
            return Err(invalid());
        }
        region(s, vectors, (count + 1) * 64)?;
        let open_table = if preverified {
            Table::verified
        } else {
            Table::checked
        };
        let mut words = open_table(s, u32_at(s, 32), u32_at(s, 28), u32_at(s, 36), 72)?;
        words.pool += start;
        words.offset += start;
        let weights = region(s, u32_at(s, 44), 2118 * 4)?;
        let value = |i: usize| f32::from_le_bytes(weights[4 * i..][..4].try_into().unwrap());
        let matrix: Box<[_]> = (0..N * N).map(value).collect();
        let scale = value(2113);
        let cap = value(2117) / 170.;
        if matrix.iter().any(|x| !x.is_finite())
            || !(0.0..=4.0).contains(&scale)
            || !(0.0..=4.0).contains(&cap)
        {
            return Err(invalid());
        }
        Ok(Self {
            words,
            ids: ids + start,
            vectors: vectors + start,
            matrix,
            scale,
            cap,
        })
    }

    fn character<'a>(&self, b: &'a [u8], ch: char) -> Option<&'a [u8]> {
        let code = (ch as usize).checked_sub(0x4e00)?;
        if code >= CHAR_COUNT {
            return None;
        }
        let id = u16_at(b, self.ids + 2 * code);
        (id != 0).then(|| &b[self.vectors + 64 * id..][..64])
    }

    fn meaning(&self, b: &[u8], word: &str) -> Option<Meaning> {
        let (x, input) = if let Some(bytes) = self.words.lookup(b, word) {
            (unpack(bytes), unpack(&bytes[32..]))
        } else {
            let first = self.character(b, word.chars().next()?)?;
            let last = self.character(b, word.chars().next_back()?)?;
            let blend = |a: &[u8], b: &[u8]| {
                let (a, b) = (unpack(a), unpack(b));
                std::array::from_fn(|i| a[i] * 0.35 + b[i] * 0.65)
            };
            (blend(first, last), blend(&last[32..], &first[32..]))
        };
        let output = std::array::from_fn(|i| self.scale * dot(&self.matrix[i * N..][..N], &x));
        Some(Meaning { output, input })
    }

    fn previous<'a>(&self, net: &Network, b: &[u8], text: &'a str) -> (&'a str, &'a str) {
        // 从后文回看最多五字。未收录复词退到单字，字符边界已在入口检查。
        for len in (2..=5.min(text.len() / 3)).rev() {
            let (left, word) = text.split_at(text.len() - len * 3);
            if net.lexicon.lookup(b, word).is_some() || self.words.lookup(b, word).is_some() {
                return (left, word);
            }
        }
        text.split_at(text.len() - 3)
    }
}

struct State {
    step: Step,
    total: i32,
}

#[derive(Default)]
pub(crate) struct Sequence {
    states: Vec<State>,
    cache: HashMap<(u16, char), u16>,
    meanings: HashMap<Box<str>, Meaning>,
    suffixes: HashMap<Box<str>, usize>,
}

impl Sequence {
    pub(crate) fn clear(&mut self) {
        self.states.clear();
        self.cache.clear();
        self.meanings.clear();
        self.suffixes.clear();
        if self.states.capacity() > PREFIX_LIMIT {
            self.states.shrink_to(64);
        }
        if self.cache.capacity() > PREFIX_LIMIT * 2 {
            self.cache.shrink_to(64);
        }
        if self.meanings.capacity() > WORD_LIMIT * 2 {
            self.meanings.shrink_to(64);
        }
        if self.suffixes.capacity() > WORD_LIMIT * 2 {
            self.suffixes.shrink_to(64);
        }
    }

    fn letters(&mut self, net: &Network, b: &[u8], text: &str) -> Option<f32> {
        let (prefix, last) = text.split_at(text.len() - 3);
        if self.states.len() + prefix.len() / 3 > PREFIX_LIMIT {
            self.states.clear();
            self.cache.clear();
        }
        let mut id = 0u16;
        for ch in prefix.chars() {
            if let Some(&next) = self.cache.get(&(id, ch)) {
                id = next;
                continue;
            }
            let mut buf = [0; 4];
            let glyph = ch.encode_utf8(&mut buf);
            let parent = id.checked_sub(1).map(|i| &self.states[usize::from(i)]);
            let total = match parent {
                Some(p) => p.total + net.score(b, &p.step, glyph, false, false)?,
                None => 0,
            };
            let step = net.predict(b, parent.map(|p| &p.step), glyph, false)?;
            self.states.push(State { step, total });
            let next = self.states.len() as u16;
            self.cache.insert((id, ch), next);
            id = next;
        }
        let p = &self.states[usize::from(id.checked_sub(1)?)];
        Some((p.total + net.score(b, &p.step, last, false, true)?) as f32 / 170.)
    }

    fn concepts(
        &mut self,
        space: &WordSpace,
        net: &Network,
        b: &[u8],
        mut text: &str,
    ) -> Option<f32> {
        if self.meanings.len() + text.len() / 3 > WORD_LIMIT {
            self.meanings.clear();
        }
        let mut score = 0.;
        let mut right = None;
        while !text.is_empty() {
            let suffix = &text[text.len().saturating_sub(15)..];
            let len = if let Some(&n) = self.suffixes.get(suffix) {
                n
            } else {
                let (_, w) = space.previous(net, b, suffix);
                if self.suffixes.len() >= WORD_LIMIT {
                    self.suffixes.clear();
                }
                self.suffixes.insert(suffix.into(), w.len());
                w.len()
            };
            let (rest, w) = text.split_at(text.len() - len);
            if !self.meanings.contains_key(w) {
                self.meanings.insert(w.into(), space.meaning(b, w)?);
            }
            let current = &self.meanings[w];
            if let Some(target) = right {
                score += dot(&current.output, &target).clamp(-space.cap, space.cap);
            }
            right = Some(current.input);
            text = rest;
        }
        Some(score)
    }

    pub(crate) fn related(
        &mut self,
        pack: &crate::sentence::frost::Frost,
        text: &str,
    ) -> Option<f32> {
        if !(6..=crate::lattice::sentence::MAX_SENTENCE_BYTES).contains(&text.len())
            || !text.chars().all(|ch| ('一'..='\u{9fff}').contains(&ch))
        {
            return None;
        }
        let net = pack.network.as_ref()?;
        self.concepts(net.concepts.as_ref()?, net, &pack.image, text)
    }

    #[cfg(test)]
    pub(crate) fn evidence(
        &mut self,
        pack: &crate::sentence::frost::Frost,
        text: &str,
    ) -> Option<f32> {
        self.evidence_bounded(pack, text, 96)
    }

    pub(crate) fn evidence_extended(
        &mut self,
        pack: &crate::sentence::frost::Frost,
        text: &str,
    ) -> Option<f32> {
        self.evidence_bounded(pack, text, crate::lattice::sentence::MAX_SENTENCE_BYTES)
    }

    fn evidence_bounded(
        &mut self,
        pack: &crate::sentence::frost::Frost,
        text: &str,
        max_bytes: usize,
    ) -> Option<f32> {
        if !(6..=max_bytes).contains(&text.len())
            || !text.chars().all(|ch| ('一'..='\u{9fff}').contains(&ch))
        {
            return None;
        }
        let net = pack.network.as_ref()?;
        let mut score = 0.;
        if pack.options.sequence {
            score += 0.25 * self.letters(net, &pack.image, text)?;
        }
        if let Some(space) = &net.concepts {
            score += self.concepts(space, net, &pack.image, text)?;
        }
        score.is_finite().then_some(score)
    }
}
