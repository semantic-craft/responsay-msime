//! 在当前音节还差一至两个字母时，提前比较整句。前台只验证已算好的选择。
use super::{Change, Prediction, Press, SentenceDecoder, SentenceSession};
use crate::pinyin::syllables::{intact_piece, MAX_SYLLABLE_LENGTH};
use std::sync::{Arc, Weak};
use std::time::{Duration, Instant};

const TAIL: usize = MAX_SYLLABLE_LENGTH - 1;
const LIMIT: usize = 5;

pub(super) struct Boundary {
    pinyin: String,
    pub changes: Vec<Change>,
    end: usize,
    pub(super) ahead: usize,
}

#[derive(Default)]
pub(super) struct Advance {
    boundaries: std::collections::VecDeque<Arc<Boundary>>,
    forecasts: Vec<Forecast>,
    used: bool,
    pub(super) confirmed: Option<super::context::Confirmed>,
    ticket: Option<Arc<()>>,
    last: Option<Instant>,
    rebuild: bool,
}

pub(super) struct Settlement {
    pub revision: Weak<()>,
    pub displayed: Box<str>,
}

pub(super) struct Request {
    pub revision: Weak<()>,
    pub preceding: Arc<str>,
    pub settle: Option<Settlement>,
    boundaries: Vec<Arc<Boundary>>,
    // 只在当前会话的后台任务中使用，绝不将模拟键写入前台按键序列。
    observed: Option<Vec<Press>>,
    tail: [u8; TAIL],
    pub end: usize,
    pub deadline: Option<Instant>,
}

pub(super) struct Forecast {
    pub reading: String,
    pub boundary: Arc<Boundary>,
    pub winner: String,
    pub distilled: bool,
    pub early: bool,
    // 走过扩展阶段但没找到有效语义路径的读音，不能据此替换另一条预测。
    pub expanded: bool,
    pub confirmed: Option<super::context::Confirmed>,
    pub original: String,
    pub start: usize,
    pub snapshot: Option<super::context::Snapshot>,
}

impl Request {
    pub(super) fn observed_by(&self, decoder: &SentenceDecoder<'_>) -> bool {
        self.observed.as_ref() == Some(&decoder.keys)
    }

    pub fn alive(&self) -> bool {
        self.revision.strong_count() > 0
    }

    pub fn current(&self) -> bool {
        self.alive() && !self.expired()
    }

    pub fn expired(&self) -> bool {
        self.deadline.is_some_and(|d| Instant::now() >= d)
    }

    pub(super) fn path_forecasts(
        &self,
        d: &mut SentenceDecoder<'_>,
    ) -> Option<Vec<(Prediction, Arc<Boundary>)>> {
        let observed = self.observed.as_ref()?;
        let same = observed
            .iter()
            .zip(&d.keys)
            .take_while(|(a, b)| a == b)
            .count();
        while d.keys.len() > same {
            d.pop();
        }
        for p in &observed[same..] {
            if !self.current()
                || !d.push(
                    p.key,
                    Some(crate::touch::KeyTouch {
                        dx: p.dx,
                        dy: 0,
                        copy: 0,
                    }),
                )
            {
                return Some(Vec::new());
            }
        }
        // 不从上一键已选读音猜它的词界。让同一主解码器用同一编辑预算判定该键的真实切分。
        let mut output = Vec::new();
        let mut seen = [false; 26];
        let endings = d
            .index
            .phrase_table()
            .and_then(|t| t.endings(&self.tail))
            .copied();
        if let Some(row) = endings {
            // 保持最多五条整句，前三条优先下一键，余下留给连在一起的两键。
            let mut piece = [0; MAX_SYLLABLE_LENGTH];
            piece[..TAIL].copy_from_slice(&self.tail);
            for &key in row[..6].iter().chain(b"gineaourv") {
                if !key.is_ascii_lowercase()
                    || std::mem::replace(&mut seen[usize::from(key - b'a')], true)
                {
                    continue;
                }
                piece[TAIL] = key;
                if (1..=TAIL.min(self.end)).any(|len| intact_piece(&piece[TAIL - len..]).is_some())
                {
                    if !self.current() {
                        return Some(Vec::new());
                    }
                    if let Some(p) = self.evaluate(d, &[key]) {
                        output.push(p);
                        if output.len() >= 3 {
                            break;
                        }
                    }
                }
            }
            if self.end >= 8 && self.end + 2 <= super::MAX_KEYS {
                for suffix in row[6..].as_chunks::<2>().0.iter().take(2) {
                    if suffix[0] == 0 || !self.current() {
                        break;
                    }
                    if let Some(p) = self.evaluate(d, suffix) {
                        output.push(p);
                    }
                }
            }
            return Some(output);
        }
        // 未安装字序表时保留按音节长度优先的单键顺序。
        for offset in (1..=TAIL.min(self.end)).rev() {
            let mut piece = [0; MAX_SYLLABLE_LENGTH];
            piece[..offset].copy_from_slice(&self.tail[TAIL - offset..]);
            for &next in b"gineaourv" {
                let visited = &mut seen[(next - b'a') as usize];
                if *visited {
                    continue;
                }
                piece[offset] = next;
                if intact_piece(&piece[..=offset]).is_none() {
                    continue;
                }
                *visited = true;
                if !self.current() {
                    return Some(Vec::new());
                }
                if let Some(p) = self.evaluate(d, &[next]) {
                    output.push(p);
                    if output.len() == LIMIT {
                        return Some(output);
                    }
                }
            }
        }
        Some(output)
    }

    fn evaluate(
        &self,
        d: &mut SentenceDecoder<'_>,
        suffix: &[u8],
    ) -> Option<(Prediction, Arc<Boundary>)> {
        debug_assert_eq!(self.end, d.keys.len());
        for &key in suffix {
            if !self.current() || !d.push(key, None) {
                break;
            }
        }
        // 无论超时、超过长度还是没有候选，试走的列都必须弹出。
        let target = self.end + suffix.len();
        let result = (d.keys.len() == target).then(|| d.best());
        while d.keys.len() > self.end {
            d.pop();
        }
        let p = result??;
        let (prefix, last) = p.pinyin.rsplit_once('\'')?;
        let stem = last.as_bytes().strip_suffix(suffix)?;
        if !(3..=super::MAX_SENTENCE_CHARS).contains(&p.text.chars().count())
            || last.len() < 2
            || last.len() > target
            || !self.tail.ends_with(stem)
        {
            return None;
        }
        let boundary = Arc::new(Boundary {
            pinyin: prefix.into(),
            changes: p.changes.clone(),
            end: target - last.len(),
            ahead: suffix.len(),
        });
        Some((p, boundary))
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
    /// 仅供宿主退到主解码。保留原始落点和已经完成、尚待末键核验的预测，
    /// 立即作废在途票据。调用者同时释放工作线程，不等待模型完成。
    pub fn retire_semantics(&mut self) {
        if !self.contextual
            && !self.decoder.index.local_context()
            && self.decoder.index.phrase_table().is_none()
        {
            return;
        }
        self.decoder.memo.clear();
        self.literal.reset_cache();
        // 统计表是主解码的一部分，不依赖工作线程。退回独立主路相同的三条候选预算。
        let primary = self.decoder.index.phrase_table().is_some();
        self.literal.set_sentence_pool(if primary { 3 } else { 0 });
        self.contextual = false;
        self.revision = None;
        self.snapshot = None;
        self.pending = None;
        self.prefix = None;
        self.preceding = Arc::from("");
        self.beam = Default::default();
        self.literal.set_sentence_alternatives(primary);
        if let Some(state) = &mut self.advance {
            state.ticket = None;
            state.boundaries.clear();
            state.confirmed = None;
            // 退回主路后最多保留下一次实按所需的分数。
            state
                .forecasts
                .retain(|f| f.end() == self.decoder.keys.len() + 1);
            if state.forecasts.is_empty() {
                self.advance = None;
            }
        }
    }

    pub(super) fn invalidate_boundaries(&mut self) {
        if let Some(a) = &mut self.advance {
            *a = Advance {
                rebuild: !self.decoder.keys.is_empty() && !self.decoder.index.predict_path,
                ..Default::default()
            };
        }
    }

    /// 只追加时允许保留已完成的预测。退格、替换、换上文仍全部作废。
    pub(super) fn buffered_append(&mut self) {
        if !self.decoder.index.predict_path {
            self.invalidate_boundaries();
            return;
        }
        if let Some(state) = &mut self.advance {
            state.used = false;
            state.confirmed = None;
            state.ticket = None;
            state
                .forecasts
                .retain(|f| f.end() >= self.decoder.keys.len());
        }
    }

    pub(super) fn remember(&mut self) {
        let Some(state) = &mut self.advance else {
            return;
        };
        let end = self.decoder.keys.len() - 1;
        state.used = false;
        state.confirmed = None;
        state.ticket = None;
        if self.decoder.index.predict_path || state.rebuild {
            return;
        }
        while state
            .boundaries
            .front()
            .is_some_and(|b| end + 1 - b.end > TAIL)
        {
            state.boundaries.pop_front();
        }
        if let Some(p) = &self.result {
            if (3..=super::MAX_SENTENCE_CHARS).contains(&p.text.chars().count()) {
                state.boundaries.push_back(Arc::new(Boundary {
                    pinyin: p.pinyin.clone(),
                    changes: p.changes.clone(),
                    end,
                    ahead: 1,
                }));
            }
        }
    }

    pub(super) fn request(&mut self) -> Option<Request> {
        if !self.contextual {
            return None;
        }
        let state = self.advance.as_mut()?;
        // 预算在投递前起算。上界限制慢速输入时的后台开销，短促成串的触点
        // 不代表用户的下一键也已到达，新输入随时可使尚未完成的票据失效。
        let deadline = self.decoder.index.stream.then(|| {
            let now = Instant::now();
            let gap = state
                .last
                .replace(now)
                .map_or(Duration::from_millis(16), |t| now.duration_since(t));
            now + gap.clamp(Duration::from_millis(18), Duration::from_millis(24))
        });
        let forecast = self.decoder.index.predict_path;
        // 退格和批量输入先废弃旧票据。只从已完成的列回看一个音节，
        // 不重复解码前缀，也不在排队中的每一键重复构造字符串。
        if std::mem::take(&mut state.rebuild) {
            let n = self.decoder.keys.len();
            for end in n.saturating_sub(TAIL)..n {
                if let Some(p) = self.decoder.best_at(end) {
                    if (3..=super::MAX_SENTENCE_CHARS).contains(&p.text.chars().count()) {
                        state.boundaries.push_back(Arc::new(Boundary {
                            pinyin: p.pinyin,
                            changes: p.changes,
                            end,
                            ahead: 1,
                        }));
                    }
                }
            }
        }
        if (forecast && self.decoder.keys.len() < 4) || (!forecast && state.boundaries.is_empty()) {
            return None;
        }
        let mut tail = [0; TAIL];
        for (out, key) in tail.iter_mut().rev().zip(self.decoder.keys.iter().rev()) {
            *out = key.key;
        }
        Some(Request {
            revision: Arc::downgrade(state.ticket.get_or_insert_with(|| Arc::new(()))),
            preceding: self.preceding.clone(),
            settle: self
                .revision
                .as_ref()
                .filter(|_| {
                    forecast
                        && self.decoder.index.mobile_recall
                        && self.prefix.is_none()
                        && (self.pending.is_some() || state.used)
                })
                .and_then(|revision| {
                    let p = self.result.as_ref()?;
                    (p.edits == 0 && !p.repaired_fragment && p.text.chars().nth(5).is_some()).then(
                        || Settlement {
                            revision: Arc::downgrade(revision),
                            displayed: p.text.as_str().into(),
                        },
                    )
                }),
            boundaries: state.boundaries.iter().cloned().collect(),
            observed: forecast.then(|| self.decoder.keys.clone()),
            tail,
            end: self.decoder.keys.len(),
            deadline,
        })
    }

    pub(super) fn accept(&mut self, revision: &Weak<()>, forecasts: Vec<Forecast>) {
        if let Some(state) = &mut self.advance {
            if state
                .ticket
                .as_ref()
                .is_some_and(|r| std::ptr::eq(Arc::as_ptr(r), revision.as_ptr()))
            {
                // 新的一键结果排在最前。若后台只来得及算完部分路径，保留再前一键
                // 的双键结果，最多再活一个按键，且仍须验证两次实按和最终编辑。
                let mut combined = forecasts;
                combined.retain(|f| f.start == self.decoder.keys.len());
                let now = self.decoder.keys.len();
                combined.extend(
                    std::mem::take(&mut state.forecasts)
                        .into_iter()
                        .filter(|f| f.start < now && f.end() == now + 1),
                );
                state.forecasts = combined;
            }
        }
    }

    /// 只复用同一主解码路径、同一词库下已通过完整筛选的结果。
    /// 命中时省去本键重复查词和重复打分，不命中则照常解码。
    pub(super) fn promote(&mut self) -> bool {
        let Some(state) = &mut self.advance else {
            return false;
        };
        let end = self.decoder.keys.len();
        let mut hit = None;
        let mut early_single = false;
        state.forecasts.retain_mut(|f| {
            if f.end() > end {
                return true;
            }
            // 一键早批可能抢在上一轮已经搜完的双键结果之前。只在两者都
            // 匹配本次真实输入时允许后者替换，完整单键仍优先。
            let upgrade = early_single && f.boundary.ahead == 2 && !f.early && f.expanded;
            if (hit.is_none() || upgrade)
                && f.end() == end
                && self.result.as_ref().is_some_and(|p| f.matches(p))
                && f.reading
                    .bytes()
                    .rev()
                    .take(f.boundary.ahead)
                    .eq(self.decoder.keys[f.start..].iter().rev().map(|p| p.key))
                && (!upgrade || self.decoder.index.single_key_priority_enabled())
            {
                early_single = f.early && f.boundary.ahead == 1;
                hit = Some((
                    std::mem::take(&mut f.winner),
                    f.distilled,
                    f.snapshot.take(),
                    f.early,
                    f.confirmed,
                ));
            }
            false
        });
        let (Some((winner, distilled, snapshot, early, confirmed)), Some(p)) =
            (hit, &mut self.result)
        else {
            return false;
        };
        state.used = true;
        state.confirmed = confirmed;
        self.pending = None;
        // 早批已经可直接上屏。仅为后台剩余时间的复核分配一次性票据。
        self.revision =
            (early && self.contextual && self.decoder.index.mobile_recall).then(|| Arc::new(()));
        self.prefix = None;
        self.snapshot = snapshot;
        p.text = winner;
        p.distilled_homophone = distilled;
        true
    }

    /// 回放诊断。当前首选是否复用了前两键已完成的整句评分。
    pub fn advanced(&self) -> bool {
        self.advance.as_ref().is_some_and(|a| a.used)
    }
}

impl Forecast {
    fn end(&self) -> usize {
        self.start + self.boundary.ahead
    }

    fn matches(&self, p: &Prediction) -> bool {
        p.text == self.original
            && p.pinyin == self.reading
            && p.changes == self.boundary.changes
            && self.winner.chars().count() == p.text.chars().count()
    }
}

#[cfg(test)]
mod tests {
    use super::super::{
        tests::{ahead_session, index},
        SentenceSession,
    };
    use super::{Arc, Boundary, Forecast};

    #[test]
    fn a_complete_pair_only_replaces_a_matching_unfinished_single() {
        let disabled = std::env::var("RESPONSAY_NO_SINGLE_KEY_PRIORITY").as_deref() == Ok("1");
        #[derive(Clone, Copy, Debug, PartialEq)]
        enum Trial {
            Match,
            Off,
            PairEarly,
            PairUnexpanded,
            DifferentOriginal,
            DifferentReading,
            DifferentEdits,
            SingleComplete,
        }
        use Trial::*;
        for case in [
            Match,
            Off,
            PairEarly,
            PairUnexpanded,
            DifferentOriginal,
            DifferentReading,
            DifferentEdits,
            SingleComplete,
        ] {
            let mut data = index().with_history().with_streaming().with_path_forecast();
            if case != Off {
                data = data.with_single_key_priority();
            }
            let mut actual = ahead_session(&data);
            assert!(actual.push(b'i', None));
            let p = actual.decoder.best().unwrap();
            let (prefix, _) = p.pinyin.rsplit_once('\'').unwrap();
            let mut s = SentenceSession::incremental(&data);
            for &key in b"woshinungyianl" {
                assert!(s.push(key, None));
            }
            let pair = s.request().unwrap();
            let make = |ahead, winner: &str, early, expanded| Forecast {
                reading: p.pinyin.clone(),
                boundary: Arc::new(Boundary {
                    pinyin: prefix.into(),
                    changes: p.changes.clone(),
                    end: pair.end - 1,
                    ahead,
                }),
                winner: winner.into(),
                distilled: false,
                early,
                expanded,
                confirmed: None,
                original: p.text.clone(),
                start: pair.end + 2 - ahead,
                snapshot: None,
            };
            let mut older = make(2, "我试明天来", case == PairEarly, case != PairUnexpanded);
            match case {
                DifferentOriginal => older.original.clear(),
                DifferentReading => older.reading.push('a'),
                DifferentEdits => Arc::get_mut(&mut older.boundary).unwrap().changes.clear(),
                _ => {}
            }
            assert!(!p.changes.is_empty());
            s.accept(&pair.revision, vec![older]);
            assert!(s.push(b'a', None));
            let one = s.request().unwrap();
            let newer = make(
                1,
                "我市明天来",
                case != SingleComplete,
                case == SingleComplete,
            );
            s.accept(&one.revision, vec![newer]);
            assert!(s.push(b'i', None));
            assert!(s.advanced());
            let expected = if case == Match && !disabled {
                "我试明天来"
            } else {
                "我市明天来"
            };
            assert_eq!(s.best().unwrap().text, expected, "{case:?}");
        }
    }
}
