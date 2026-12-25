//! 同一次组字内的只读词表查分。词图记录使用 32 位 ID，末项必为
//! 真词，故全为 MAX 的键只表示空槽。映射冲突只会重查，不会串分。
use std::cell::Cell;

#[derive(Clone, Copy)]
struct Pair {
    words: [u32; 2],
    value: f32,
}

#[derive(Clone, Copy)]
struct Triple {
    words: [u32; 3],
    evidence: (f32, f32),
}

#[derive(Clone, Copy)]
struct Support {
    words: [u32; 3],
    value: f32,
}

const EMPTY_PAIR: Pair = Pair {
    words: [u32::MAX; 2],
    value: 0.,
};
const EMPTY_TRIPLE: Triple = Triple {
    words: [u32::MAX; 3],
    evidence: (0., 0.),
};
const EMPTY_SUPPORT: Support = Support {
    words: [u32::MAX; 3],
    value: 0.,
};
const PAIRS: usize = 1024;
const TRIPLES: usize = 512;
const SUPPORTS: usize = 256;

pub(super) struct Memo {
    pairs: Box<[Cell<Pair>]>,
    triples: Box<[Triple]>,
    supports: Box<[Support]>,
}

impl Default for Memo {
    fn default() -> Self {
        Self {
            pairs: vec![Cell::new(EMPTY_PAIR); PAIRS].into_boxed_slice(),
            triples: vec![EMPTY_TRIPLE; TRIPLES].into_boxed_slice(),
            supports: vec![EMPTY_SUPPORT; SUPPORTS].into_boxed_slice(),
        }
    }
}

impl Memo {
    pub(super) fn clear(&mut self) {
        self.pairs.fill(Cell::new(EMPTY_PAIR));
        self.triples.fill(EMPTY_TRIPLE);
        self.supports.fill(EMPTY_SUPPORT);
    }

    #[inline]
    pub(super) fn pair(&self, left: usize, next: usize, compute: impl FnOnce() -> f32) -> f32 {
        let words = [left as u32, next as u32];
        let cell = &self.pairs[(left.wrapping_mul(127) ^ next) & (PAIRS - 1)];
        let saved = cell.get();
        if saved.words == words {
            return saved.value;
        }
        let value = compute();
        cell.set(Pair { words, value });
        value
    }

    #[inline]
    pub(super) fn triple(
        &mut self,
        prior: usize,
        left: usize,
        next: usize,
        compute: impl FnOnce() -> (f32, f32),
    ) -> (f32, f32) {
        let words = [prior as u32, left as u32, next as u32];
        let slot = (prior.wrapping_mul(41) ^ left.wrapping_mul(127) ^ next) & (TRIPLES - 1);
        let saved = &mut self.triples[slot];
        if saved.words != words {
            *saved = Triple {
                words,
                evidence: compute(),
            };
        }
        saved.evidence
    }

    #[inline]
    pub(super) fn support(
        &mut self,
        first_word: usize,
        bridge_word: usize,
        next_word: usize,
        compute: impl FnOnce() -> f32,
    ) -> f32 {
        let words = [first_word as u32, bridge_word as u32, next_word as u32];
        let slot = (first_word.wrapping_mul(41) ^ bridge_word.wrapping_mul(127) ^ next_word)
            & (SUPPORTS - 1);
        let saved = &mut self.supports[slot];
        if saved.words != words {
            *saved = Support {
                words,
                value: compute(),
            };
        }
        saved.value
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn colliding_word_ids_and_new_segments_must_recompute() {
        let mut m = Memo::default();
        let start = usize::MAX;
        assert_eq!(m.pair(start, 0, || -3.), -3.);
        assert_eq!(m.pair(start, 0, || panic!()), -3.);
        assert_eq!(m.pair(start, PAIRS, || 2.), 2.);
        assert_eq!(m.pair(start, 0, || 4.), 4.);
        assert_eq!(m.triple(start, 1, 0, || (2., 3.)), (2., 3.));
        assert_eq!(m.triple(start, 1, 0, || panic!()), (2., 3.));
        assert_eq!(m.triple(start, 1, TRIPLES, || (4., 5.)), (4., 5.));
        m.clear();
        assert_eq!(m.pair(start, 0, || 5.), 5.);
        assert_eq!(m.triple(start, 1, TRIPLES, || (1., 0.)), (1., 0.));
        const {
            assert!(PAIRS * size_of::<Pair>() + TRIPLES * size_of::<Triple>() <= 22 * 1024);
        }
    }
}
