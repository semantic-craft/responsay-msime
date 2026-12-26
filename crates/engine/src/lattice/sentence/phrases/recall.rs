//! 在既有纠错路径中选择读音。只处理无原拼、无明显偏触的长串，
//! 沿用上层的字序缓存和编辑预算，不加词边，也不等后台推理。
use super::super::{Change, CENTER};
use super::{SentenceDecoder, Table, MAX_EDITS, WIDTH};
use std::ffi::OsStr;

fn enabled() -> bool {
    std::env::var_os("RESPONSAY_NO_SENTENCE_RECALL").as_deref() != Some(OsStr::new("1"))
}

// 成对逻辑回归，按词图分归一化。同一计数的线性项和指示项合并为查表。
// 第一项表示没有此类编辑，第四项表示三次。变更编辑预算需重新标定。
const EDIT: [f32; MAX_EDITS + 1] = [0., -1.151, -2.938, -5.558];
const WORDS: [f32; MAX_EDITS + 1] = [0., -1.102, -0.097, -4.910];
const MISSING: [f32; MAX_EDITS + 1] = [0., 1.029, -0.940, -2.742];
const EXTRA: [f32; MAX_EDITS + 1] = [0., -2.686, -4.211, -5.736];
const SWAP: [f32; MAX_EDITS + 1] = [0., -1.046, -2.710, -4.374];
const MARGIN: f32 = 3.;

impl SentenceDecoder<'_> {
    // 只重审原判已用尽三次编辑的路径，避免把轻微偏差升级为更多修改。
    pub(in crate::lattice::sentence) fn review_mobile(
        &self,
        table: &Table,
        end: usize,
        baseline: usize,
    ) -> Option<usize> {
        if !enabled() {
            return None;
        }
        let column = &self.columns[end];
        let incumbent = &column[baseline / WIDTH][baseline % WIDTH];
        let floor = incumbent.score + incumbent.adjustment - 8.;
        let mut threshold = self.mobile_score(table, end, baseline)? + MARGIN;
        let mut winner = None;
        for (edits, beam) in column.iter().enumerate().take(MAX_EDITS).skip(1) {
            for (i, path) in beam.iter().enumerate() {
                if path.score + path.adjustment < floor {
                    continue;
                }
                let id = edits * WIDTH + i;
                let mut score = self.mobile_score(table, end, id)?;
                // 同词集中三错且字序明显支持原词时，降低少改一键的优势。
                if incumbent.concentrated
                    && score > threshold
                    && self.phrase_score(table, end, baseline)?
                        - self.phrase_score(table, end, id)?
                        > 2. * CENTER
                {
                    score -= 0.5;
                }
                if score > threshold {
                    winner = Some(id);
                    threshold = score;
                }
            }
        }
        winner
    }

    fn mobile_score(&self, table: &Table, end: usize, slot: usize) -> Option<f32> {
        let edits = slot / WIDTH;
        let mut path = &self.columns[end][edits][slot % WIDTH];
        let state = self.phrase_state(table, end, slot);
        let mut score = path.score + path.adjustment + 0.172 * state.total()?
            - 1.138 * f32::from(state.count)
            + EDIT[edits];
        if path.concentrated {
            score += 2.260;
        }
        let (mut words, mut missing, mut extra, mut swaps) = (0, 0, 0, 0);
        let (mut lo, mut hi) = (u8::MAX, 0);
        let mut last = end;
        let mut rest = edits;
        while rest > 0 {
            if !path.unchanged() {
                words += 1;
                let mut kinds = 0u8;
                for change in path.changes.iter().flatten() {
                    rest -= 1;
                    let (at, kind) = match *change {
                        Change::Insert(at, _) => {
                            missing += 1;
                            (at, 1)
                        }
                        Change::Replace(at, _) => (at, 2),
                        Change::Skip(at) => {
                            extra += 1;
                            (at, 4)
                        }
                        Change::Swap(at) => {
                            swaps += 1;
                            (at, 8)
                        }
                    };
                    kinds |= kind;
                    lo = lo.min(at);
                    hi = hi.max(at);
                }
                if kinds.count_ones() > 1 {
                    score -= 1.550;
                }
                // total 已验证整条路径只含基本汉字。
                if self.index.lex.word(path.word).text.len() == 3 {
                    score += 0.551;
                }
                if last == end {
                    score += 0.445;
                }
                if path.start == 0 {
                    score += 0.445;
                }
            }
            if rest == 0 {
                break;
            }
            if path.start == 0 {
                return None;
            }
            last = usize::from(path.start);
            path = self.previous(path);
        }
        Some(
            score + WORDS[words] + MISSING[missing] + EXTRA[extra] + SWAP[swaps]
                - 0.156 * f32::from(hi.saturating_sub(lo).min(12)),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lattice::sentence::{tests::index, PathEnd};
    use std::sync::Arc;

    #[test]
    fn review_keeps_literal_and_strong_touches_and_respects_the_margin() {
        let mut data = index();
        assert!(!data.mobile_recall);
        // 空字序表让两条路径仅凭词图和编辑位置竞争。
        data.phrases = Some(Table {
            data: Arc::new(
                memmap2::MmapMut::map_anon(super::super::SIZE)
                    .unwrap()
                    .make_read_only()
                    .unwrap(),
            ),
            sounds: true,
            hanzi: true,
        });
        let data = data.with_mobile_recall();
        let mut decoder = SentenceDecoder::new(&data);
        for key in b"womingtianlai" {
            assert!(decoder.push(*key, None));
        }
        let end = decoder.keys.len();
        let literal = decoder.columns[end][0][0];
        let replace = |i| Some(Change::Replace(i, b'a'));
        let base = PathEnd {
            score: 0.,
            adjustment: 0.,
            start: 0,
            previous: 0,
            concentrated: false,
            changes: [replace(12), replace(6), replace(0)],
            ..literal
        };
        decoder.columns[end] = [
            vec![],
            vec![],
            vec![PathEnd {
                score: -0.1,
                changes: [replace(1), replace(0), None],
                ..base
            }],
            vec![base],
        ];
        assert_eq!(decoder.best().unwrap().edits, if enabled() { 2 } else { 3 });
        decoder.keys[0].dx = 7;
        assert_eq!(decoder.best().unwrap().edits, 3);
        decoder.keys[0].dx = 0;
        decoder.columns[end][2][0].score = -1.5;
        assert_eq!(decoder.best().unwrap().edits, 3);
        decoder.columns[end][0].push(PathEnd {
            score: 1.,
            ..literal
        });
        assert_eq!(decoder.best().unwrap().edits, 0);
    }
}
