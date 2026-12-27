//! 仅在后台补查与原拼音节逐字对齐的双字词，最多重新打开两处。
use super::super::phrases::focus::Windows;
use super::super::LocalRecall;
use super::{touches_anchored_phrase, Candidate, ContextJob, SentenceIndex};
use std::sync::Arc;
use std::time::{Duration, Instant};
mod decision;
mod network;
pub(super) use decision::Evidence;
struct Slot<'a> {
    key: &'a str,
    i: usize,
    gain: f32,
}
impl ContextJob {
    fn ordered_slots<'a>(
        &self,
        index: &SentenceIndex,
        reading: &'a str,
        limit: usize,
        ends: u64,
        compact: Option<usize>,
        deadline: Option<Instant>,
    ) -> Vec<Slot<'a>> {
        let Some(table) = index.phrase_table() else {
            return Vec::new();
        };
        let head = &self.choices[0].text;
        let n = reading.split('\'').count();
        let Some(window) = Windows::new(table, head, n) else {
            return Vec::new();
        };
        let mut slots = Vec::with_capacity(2);
        let mut syllables = reading.split('\'');
        let mut offset = 0;
        let mut last = syllables.next().unwrap().len();
        for (i, syl) in syllables.enumerate() {
            // 冷页或排队也可能耗尽预算。未比较完全部位置时不按半句做选择。
            if i % 8 == 0 && left(deadline) <= RESERVED {
                return Vec::new();
            }
            let len = last + 1 + syl.len();
            let key = &reading[offset..offset + len];
            offset += last + 1;
            last = syl.len();
            if (self.protected | self.anchors) & (3u64 << i) != 0 {
                continue;
            }
            let loc = 3 * i..3 * i + 6;
            let before = &head[loc.clone()];
            let mut slot = window.slot(index, i, key, ends);
            for (r, c) in self.choices.iter().enumerate().skip(1) {
                let Some(word) = c.text.get(loc.clone()) else {
                    continue;
                };
                if word != before {
                    if r < limit {
                        slot[27] += 1.;
                    } else {
                        slot[28] += 1.;
                    }
                    if Some(r) == compact {
                        slot[29] = 1.;
                    }
                    if c.previewed {
                        slot[30] = 1.;
                    }
                    slot[31] =
                        slot[31].max(12. + (c.prior - self.choices[0].prior).clamp(-12., 0.));
                }
            }
            // 两个输出分别估计可补回的错误和普通错误。训练时同时学习，
            // 部署时只按前者提名，单纯“不太可能正确”并不意味着字典能补上。
            let [gain, _] = network::locate(&slot);
            if gain < -3. {
                continue;
            }
            let at = slots.partition_point(|s: &Slot| s.gain >= gain);
            if at < 2 {
                slots.truncate(1);
                slots.insert(at, Slot { key, i, gain });
            }
        }
        slots
    }

    fn scan_slot(
        &self,
        index: &SentenceIndex,
        slot: &Slot<'_>,
        limit: usize,
        extra: Option<usize>,
        deadline: Option<Instant>,
        mut emit: impl FnMut(&str, f32, f32),
    ) {
        let Some(table) = index.phrase_table() else {
            return;
        };
        let head = &self.choices[0].text;
        let i = slot.i;
        let mut trial = head.clone();
        let mut rows = Vec::with_capacity(8);
        self.store.homophone_slices(slot.key, 2, 8, &mut rows);
        let loc = 3 * i..3 * i + 6;
        let before = &head[loc.clone()];
        let original = rows.iter().find(|(s, _)| *s == before).map_or(0, |r| r.1);
        for (rank, (word, w)) in rows.iter().enumerate() {
            if left(deadline) <= RESERVED {
                return;
            }
            if *w <= 0
                || word.len() != 6
                || *word == before
                || !word.chars().all(|v| ('一'..='鿿').contains(&v))
            {
                continue;
            }
            trial.replace_range(loc.clone(), word);
            if self.choices.iter().take(limit).any(|c| c.text == trial)
                || extra.is_some_and(|r| self.choices[r].text == trial)
            {
                continue;
            }
            let Some(x) = table.term(index, head, &trial, i, rank, [original, *w]) else {
                continue;
            };
            let lost = self.choices.iter().skip(limit).any(|c| c.text == trial);
            let score = network::score(&x, lost);
            if self.store.excludes_sentence(&[], &trial) || self.store.excludes_sentence(&[], word)
            {
                continue;
            }
            emit(&trial, score, x[0]);
        }
    }
}

// 后台请求只有 18–24ms。排队和本次扫描的耗时都算在内，给后续打分保留时间。
const RESERVED: Duration = Duration::from_millis(2);

// 逐位记住同批行中的人称。首行可能是「榻」，后面才有「他」和「她」。
// 原拼复核只接受至多 64 个对齐的汉字，临时表随本次后台评分释放。
// 每个字位两位，零表示还没有见过人称。记录字位，不保留候选文字。
#[derive(Clone, Copy, Default)]
struct References(u128);

impl References {
    fn in_batch(choices: &[Candidate], limit: usize) -> Option<Self> {
        let mut seen = Self::default();
        for (i, c) in choices.iter().enumerate() {
            if (i < limit || c.previewed || c.compact) && !seen.admit(&c.text) {
                return None;
            }
        }
        Some(seen)
    }

    fn admit(&mut self, text: &str) -> bool {
        // 拒绝一行时不能把该行其他位置的判断留给后续候选。
        let mut next = self.0;
        // 词图的下标按字符计。前面有扩展汉字时不能把它算作两个字位。
        for (i, ch) in text.chars().enumerate() {
            let code = super::super::phrases::pronoun_code(ch);
            if code == 0 {
                continue;
            }
            if i >= 64 {
                return false;
            }
            let shift = i * 2;
            let old = (next >> shift) & 3;
            if old != 0 && old != u128::from(code) {
                return false;
            }
            next |= u128::from(code) << shift;
        }
        self.0 = next;
        true
    }
}

fn budget(policy: LocalRecall, remaining: Duration) -> usize {
    if remaining <= RESERVED {
        0
    } else if policy == LocalRecall::Adaptive && remaining >= Duration::from_millis(12) {
        2
    } else {
        1
    }
}

fn left(deadline: Option<Instant>) -> Duration {
    deadline.map_or(Duration::MAX, |d| {
        d.saturating_duration_since(Instant::now())
    })
}

pub(super) fn another_reading(policy: Option<LocalRecall>, deadline: Option<Instant>) -> bool {
    policy.is_some_and(|policy| budget(policy, left(deadline)) == 2)
}

impl ContextJob {
    pub(super) fn review(
        &mut self,
        index: Option<&SentenceIndex>,
        deadline: Option<Instant>,
        limit: usize,
    ) -> Vec<Candidate> {
        let mut out = Vec::new();
        let Some(index) = index else {
            return out;
        };
        let Some(policy) = index.local_recall else {
            return out;
        };
        if !self.literal
            || self.choices.len() < 2
            || self.ends == 0
            || !index.stream
            || !index.mobile_recall
            || !index.neural
            || !Arc::ptr_eq(&index.store, &self.store)
            || !super::preview::enabled()
            || std::env::var_os("RESPONSAY_NO_LOCAL_RECALL").as_deref() == Some("1".as_ref())
        {
            return out;
        }
        let count = budget(policy, left(deadline));
        if count == 0 {
            return out;
        }
        let head = &self.choices[0].text;
        // 量化语义评分会受同批行影响。原行就有指代分歧时，连批次也不要改变。
        let Some(mut references) = References::in_batch(&self.choices, limit) else {
            return out;
        };
        // 早批借用的末位稍后会被归还。保存原行的约束，不把提名当成原行。
        self.check = Evidence::new(index, deadline, references);
        if self.check.is_none() {
            return out;
        }
        let compact = self.choices.iter().position(|c| c.compact);
        let extra = compact.filter(|r| {
            *r >= limit
                && !touches_anchored_phrase(
                    head,
                    &self.choices[*r].text,
                    self.protected | self.anchors,
                )
        });
        if let Some(i) = extra {
            out.push(self.choices[i].clone());
        }
        let top = self
            .choices
            .iter()
            .take(limit)
            .map(|c| c.prior)
            .fold(f32::NEG_INFINITY, f32::max);
        let slots = self.ordered_slots(index, &self.pinyin, limit, self.ends, compact, deadline);
        for (n, slot) in slots.iter().take(count).enumerate() {
            if budget(policy, left(deadline)) <= n {
                break;
            }
            let mut best = String::new();
            let mut highest = f32::NEG_INFINITY;
            self.scan_slot(index, slot, limit, extra, deadline, |text, new, old| {
                // 学生复核局部上下文，新网络比较同一读音内的词频、词边界与搭配。
                // 只提名，不用这两个分数直接覆盖原首选。
                let score = old + new;
                if score > highest && !out.iter().any(|c| c.text == text) {
                    highest = score;
                    best.clear();
                    best.push_str(text);
                }
            });
            // 两个提名分数都偏弱时，不为这个词扩展新的整句前缀。
            if !best.is_empty()
                && highest >= -6.
                && left(deadline) > RESERVED
                && references.admit(&best)
            {
                out.push(Candidate {
                    bonus: 0.,
                    text: best,
                    prior: top - 4.,
                    synthetic: true,
                    previewed: false,
                    compact: false,
                    unchecked: None,
                });
            }
        }
        out
    }
    pub(super) fn original_rows_agree(&self) -> bool {
        let end = self.choices.len() - self.added;
        References::in_batch(&self.choices[..end], end).is_some()
    }

    pub(super) fn take_review(&mut self) -> Vec<Candidate> {
        if self.added == 0 {
            return Vec::new();
        }
        self.choices
            .split_off(self.choices.len() - std::mem::take(&mut self.added))
    }
    pub(super) fn restore_review(&mut self, rows: Vec<Candidate>) {
        if rows.is_empty() && self.check.is_none() {
            return;
        }
        // 完整搜索可能带来新指代。原有评分行保留，局部补入和末级改选重新核验。
        let mut references = self
            .check
            .as_ref()
            .map(|e| e.references)
            .unwrap_or_default();
        if !self.choices.iter().all(|c| references.admit(&c.text)) {
            self.check = None;
            return;
        };
        for c in rows {
            if !self.choices.iter().any(|old| old.text == c.text) && references.admit(&c.text) {
                self.choices.push(c);
                self.added += 1;
            }
        }
    }
}

// 评分器只计算每句末字之前的不同前缀。接近容量时按 Unicode 字符计数，
// 共享前缀只算一次。附加候选不能挤掉原有读音，也不能挤掉空格前的早批。
pub(super) fn fits<'a>(texts: impl Iterator<Item = &'a str>, before: &str) -> bool {
    let available = 192 - 1 - before.chars().take(64).count();
    let mut prefixes = Vec::with_capacity(16);
    let mut total = 0;
    for text in texts {
        if let Some((end, _)) = text.char_indices().next_back() {
            let prefix = &text[..end];
            total += prefix.chars().count();
            prefixes.push(prefix);
        }
    }
    if total <= available {
        return true;
    }
    // 字典序中具有相同前缀的句子连续，比较相邻两条就能扣掉所有重复节点。
    prefixes.sort_unstable();
    for pair in prefixes.windows(2) {
        total -= pair[0]
            .chars()
            .zip(pair[1].chars())
            .take_while(|(a, b)| a == b)
            .count();
    }
    total <= available
}

#[cfg(test)]
mod tests;
