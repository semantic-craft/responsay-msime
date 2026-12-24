//! 在当前音节还差一个字母时，提前比较整句。前台只验证已算好的选择。
use super::{Change, Prediction, SentenceSession};
use crate::pinyin::syllables::{intact_piece, MAX_SYLLABLE_LENGTH};
use std::sync::{Arc, Weak};

const TAIL: usize = MAX_SYLLABLE_LENGTH - 1;
const LIMIT: usize = 5;

pub(super) struct Boundary {
    pinyin: String,
    pub changes: Vec<Change>,
    end: usize,
}

#[derive(Default)]
pub(super) struct Advance {
    boundaries: std::collections::VecDeque<Arc<Boundary>>,
    forecasts: Vec<Forecast>,
    used: bool,
    ticket: Option<Arc<()>>,
}

pub(super) struct Request {
    pub revision: Weak<()>,
    pub preceding: Arc<str>,
    boundaries: Vec<Arc<Boundary>>,
    tail: [u8; TAIL],
    end: usize,
}

pub(super) struct Forecast {
    pub reading: String,
    pub boundary: Arc<Boundary>,
    pub winner: String,
    pub original: String,
}

impl Request {
    pub fn current(&self) -> bool {
        self.revision.strong_count() > 0
    }

    /// 只查能结束当前音节的字母，不枚举键盘，不把未输入的字母送回主解码器。
    pub fn alternatives(&self) -> Vec<(String, Arc<Boundary>)> {
        let mut rows = Vec::new();
        for boundary in &self.boundaries {
            let offset = self.end - boundary.end;
            let mut piece = [0; MAX_SYLLABLE_LENGTH];
            piece[..offset].copy_from_slice(&self.tail[TAIL - offset..]);
            for &next in b"gineaourv" {
                piece[offset] = next;
                if let Some(syllable) = intact_piece(&piece[..=offset]) {
                    let reading = format!("{}'{syllable}", boundary.pinyin);
                    rows.push((reading, boundary.clone()));
                    if rows.len() == LIMIT {
                        return rows;
                    }
                }
            }
        }
        rows
    }
}

impl SentenceSession<'_> {
    pub(super) fn remember(&mut self) {
        let Some(state) = &mut self.advance else {
            return;
        };
        let end = self.decoder.keys.len() - 1;
        state.used = false;
        state.ticket = None;
        while state
            .boundaries
            .front()
            .is_some_and(|b| end + 1 - b.end > TAIL)
        {
            state.boundaries.pop_front();
        }
        if let Some(p) = &self.result {
            if (3..32).contains(&p.text.chars().count()) {
                state.boundaries.push_back(Arc::new(Boundary {
                    pinyin: p.pinyin.clone(),
                    changes: p.changes.clone(),
                    end,
                }));
            }
        }
    }

    pub(super) fn request(&mut self) -> Option<Request> {
        let state = self.advance.as_mut()?;
        if state.boundaries.is_empty() {
            return None;
        }
        let mut tail = [0; TAIL];
        for (out, key) in tail.iter_mut().rev().zip(self.decoder.keys.iter().rev()) {
            *out = key.key;
        }
        Some(Request {
            revision: Arc::downgrade(state.ticket.get_or_insert_with(|| Arc::new(()))),
            preceding: self.preceding.clone(),
            boundaries: state.boundaries.iter().cloned().collect(),
            tail,
            end: self.decoder.keys.len(),
        })
    }

    pub(super) fn accept(&mut self, revision: &Weak<()>, forecasts: Vec<Forecast>) {
        if let Some(state) = &mut self.advance {
            if state
                .ticket
                .as_ref()
                .is_some_and(|r| std::ptr::eq(Arc::as_ptr(r), revision.as_ptr()))
            {
                state.forecasts = forecasts;
            }
        }
    }

    /// 只复用同一主解码路径、同一词库下已通过完整筛选的结果。
    /// 命中时省去本键重复查词和重复打分，不命中则照常解码。
    pub(super) fn promote(&mut self) -> bool {
        let Some(state) = &mut self.advance else {
            return false;
        };
        let forecasts = std::mem::take(&mut state.forecasts);
        let Some(p) = &mut self.result else {
            return false;
        };
        let Some(f) = forecasts.into_iter().find(|f| {
            f.matches(p) && f.reading.as_bytes().last() == self.decoder.keys.last().map(|k| &k.key)
        }) else {
            return false;
        };
        state.used = true;
        self.pending = None;
        self.revision = None;
        self.prefix = None;
        p.text = f.winner;
        true
    }

    /// 回放诊断。当前首选是否复用了上一键已完成的整句评分。
    pub fn advanced(&self) -> bool {
        self.advance.as_ref().is_some_and(|a| a.used)
    }
}

impl Forecast {
    fn matches(&self, p: &Prediction) -> bool {
        p.text == self.original
            && p.pinyin == self.reading
            && p.changes == self.boundary.changes
            && self.winner.chars().count() == p.text.chars().count()
    }
}
