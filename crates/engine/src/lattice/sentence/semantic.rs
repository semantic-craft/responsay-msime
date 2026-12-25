//! 在确定读音的词图上并行解码。每个音节先用神经网络比较前缀，再剪枝。
//! 只驻留在语义工作线程，不向输入线程传递束或未完成的路径。
use super::SentenceIndex;
use crate::ordering::{rerank_context, CandidateScorer};
mod local;
pub(super) use local::Pair;

#[derive(Clone, Copy, Default)]
struct Link {
    start: usize,
    slot: usize,
    at: usize,
}

struct Entry {
    text: String,
    link: Link,
}

const WIDTH: usize = 6;
const MAX_SYLLABLES: usize = super::MAX_SENTENCE_CHARS;
const RESERVE: usize = 6;
// 这里只比较相同读音、相同字数的累计对数概率。上下文明确时主动收窄，
// 将余量留给同音竞争集中的列。无论输入长度如何都不扩大硬上限。
const SURVIVAL_GAP: f32 = 6.4;

#[derive(Default)]
pub(super) struct SemanticBeam {
    pub(super) sequence: super::frost::neural::Sequence,
    context: String,
    columns: Vec<Column>,
    // A speculative ending can change the segmentation several syllables
    // back. Keep one displaced suffix, sharing the unchanged leading columns.
    alternate: Option<(usize, Vec<Column>)>,
    pub(super) trace: Option<std::cell::RefCell<Vec<u8>>>,
}

struct Column {
    syllable: String,
    paths: Vec<String>,
    // 不直接交给首选排序。仅当后续音节给出证据时才可能重返正常路径。
    reserve: Vec<String>,
    history: Vec<local::History>,
}

impl SemanticBeam {
    pub(super) fn clear(&mut self) {
        self.sequence.clear();
        self.context.clear();
        self.columns.clear();
        self.alternate = None;
        self.trace = None;
    }

    fn select_prefix(&mut self, parts: &[&str], stream: bool) -> usize {
        let common = |columns: &[Column], suffix: &[&str]| {
            columns
                .iter()
                .zip(suffix)
                .take_while(|(c, s)| c.syllable == **s)
                .count()
        };
        let mut shared = common(&self.columns, parts);
        if stream {
            if let Some((start, suffix)) = &mut self.alternate {
                if *start <= shared {
                    let other = *start + common(suffix, &parts[*start..]);
                    if other > shared {
                        let current = self.columns.split_off(*start);
                        self.columns.extend(std::mem::replace(suffix, current));
                        shared = other;
                    }
                } else {
                    self.alternate = None;
                }
            }
            if self.columns.len() >= shared + 2 {
                self.alternate = Some((shared, self.columns.split_off(shared)));
            }
        }
        self.columns.truncate(shared);
        shared
    }

    pub(super) fn cold(&self, reading: &str, preceding: &str, window: usize) -> bool {
        let n = reading.split('\'').count();
        if self.context != rerank_context(preceding, window, n) {
            return true;
        }
        let shared = self
            .columns
            .iter()
            .zip(reading.split('\''))
            .take_while(|(c, s)| c.syllable == **s)
            .count();
        if n <= shared + 2 {
            return false;
        }
        // A branch that can be restored cheaply should not trigger a second
        // evaluation of the preliminary candidates. Check the shared prefix
        // before looking into a displaced suffix.
        !self.alternate.as_ref().is_some_and(|(start, suffix)| {
            *start <= shared
                && n <= start
                    + 2
                    + suffix
                        .iter()
                        .zip(reading.split('\'').skip(*start))
                        .take_while(|(c, s)| c.syllable == **s)
                        .count()
        })
    }

    fn extend(
        &mut self,
        index: &SentenceIndex,
        parts: &[&str],
        model: &mut dyn CandidateScorer,
    ) -> Option<Column> {
        let end = parts.len();
        let review = index.lookahead && index.stream && index.phrase_table().is_some();
        let mut texts = Vec::with_capacity(WIDTH * 26);
        let full = if review { 14 } else { 16 };
        let empty = [String::new()];
        let mut row_buf = Vec::with_capacity(24);
        let mut key_buf = [0u8; 64];
        for size in 1..=end.min(4) {
            let start = end - size;
            let mut key_len = 0usize;
            let mut key_ok = true;
            for (idx, part) in parts[start..].iter().enumerate() {
                if idx > 0 {
                    if key_len >= key_buf.len() {
                        key_ok = false;
                        break;
                    }
                    key_buf[key_len] = b'\'';
                    key_len += 1;
                }
                let bytes = part.as_bytes();
                if key_len + bytes.len() > key_buf.len() {
                    key_ok = false;
                    break;
                }
                key_buf[key_len..key_len + bytes.len()].copy_from_slice(bytes);
                key_len += bytes.len();
            }
            if !key_ok {
                continue;
            }
            let Ok(key) = std::str::from_utf8(&key_buf[..key_len]) else {
                continue;
            };
            let limit = if size == 1 {
                24
            } else if size == 2 {
                6
            } else {
                3
            };
            index.store.homophone_slices(key, size, limit, &mut row_buf);
            let prefixes = if start == 0 {
                &empty[..]
            } else {
                &self.columns[start - 1].paths
            };
            let extras = index
                .frost
                .as_ref()
                .map(|p| p.words(&parts[start..]))
                .unwrap_or_default();
            let aliases = row_buf
                .iter()
                .enumerate()
                .filter(|&(idx, &(value, weight))| {
                    weight > 0
                        && (size != 2 || idx < 3 || weight >= 1_200)
                        && !(size == 1
                            && idx > 0
                            && value.chars().next().is_some_and(|ch| {
                                index.store.is_minor_single_char_heteronym(ch, weight)
                            }))
                })
                .map(|(_, &(value, _))| value)
                .chain(extras);
            for (alias, word) in aliases.enumerate() {
                if word.chars().count() != size {
                    continue;
                }
                let width = if index.lookahead && size == 1 && alias >= full {
                    2
                } else if size == 1 || (index.lookahead && alias == 0) {
                    WIDTH
                } else {
                    2
                };
                let saved = if index.lookahead && start > 0 {
                    &self.columns[start - 1].reserve[..]
                } else {
                    &[]
                };
                // 用原来靠后的单字名额复核先前的歧义，避免在所有读音上扩大束宽。
                let extra = match (size, alias) {
                    (1, 0) if review => 12,
                    (2, 0) if review => 9,
                    (1, 1) if review => 7,
                    (2, 1) if review => 2,
                    (1, 0..=2) | (2, 0) => RESERVE,
                    (3, 0) if review => 3,
                    (4, 0) if review => 2,
                    _ => 0,
                };
                let active = prefixes.iter().take(width).enumerate();
                let held = saved
                    .iter()
                    .take(extra)
                    .enumerate()
                    .map(|(i, s)| (prefixes.len() + i, s));
                for (slot, prefix) in active.chain(held) {
                    let mut text = String::with_capacity(prefix.len() + word.len());
                    text.push_str(prefix);
                    text.push_str(word);
                    texts.push(Entry {
                        text,
                        link: Link {
                            start,
                            slot,
                            at: prefix.len(),
                        },
                    });
                }
            }
        }
        if texts.is_empty() {
            // 单字无条目仍留空列，后续多音节词可以从更早的列跨过它。
            return Some(Column {
                syllable: parts[end - 1].into(),
                paths: Vec::new(),
                reserve: Vec::new(),
                history: Vec::new(),
            });
        }
        // 同字串多种切分取较长的实际词边，不能在复核时另行分词。
        texts.sort_unstable_by(|a, b| a.text.cmp(&b.text).then(a.link.start.cmp(&b.link.start)));
        texts.dedup_by(|a, b| a.text == b.text);
        let phrases: Vec<_> = texts.iter().map(|e| e.text.as_str()).collect();
        let scores = model.log_probabilities(&self.context, &phrases);
        if scores.len() != texts.len() || scores.iter().any(|s| !s.is_finite()) {
            return None;
        }
        let mut order: Vec<_> = (0..texts.len()).collect();
        order.sort_unstable_by(|&a, &b| scores[b].total_cmp(&scores[a]).then(a.cmp(&b)));
        // 只在接近截断线的前缀里查搭配，避免每个同音字都读语法表。
        if let Some(table) = &index.colloc {
            let count = order.len().min(WIDTH * 2);
            let leaders = &mut order[..count];
            let mut ranks = vec![0.; texts.len()];
            for &i in leaders.iter() {
                ranks[i] = scores[i] * end as f32 + table.tail(&texts[i].text);
            }
            leaders.sort_unstable_by(|&a, &b| ranks[b].total_cmp(&ranks[a]).then(a.cmp(&b)));
        } else if let Some(pack) = &index.frost {
            if pack.uses_grammar() || pack.pairs() || pack.options.early_context {
                let count = order.len().min(if pack.pairs() {
                    WIDTH + RESERVE
                } else {
                    WIDTH * 2
                });
                let leaders = &mut order[..count];
                let mut ranks = vec![0.; texts.len()];
                for &i in leaders.iter() {
                    ranks[i] = scores[i] * end as f32;
                    if pack.uses_grammar() {
                        ranks[i] += pack.tail(&texts[i].text);
                    }
                    if pack.options.early_context && end > 1 {
                        ranks[i] += self
                            .sequence
                            .evidence_extended(pack, &texts[i].text)
                            .unwrap_or_default();
                    }
                }
                if pack.pairs() {
                    self.compare(pack, &texts, leaders, &mut ranks);
                }
                leaders.sort_unstable_by(|&a, &b| ranks[b].total_cmp(&ranks[a]).then(a.cmp(&b)));
            }
        }
        if let Some(output) = &self.trace {
            let mut buffer = output.borrow_mut();
            for (rank, &id) in order.iter().enumerate() {
                let text = &texts[id].text;
                let blocked = index
                    .store
                    .excludes_sentence(std::slice::from_ref(text), text);
                use std::io::Write;
                let _ = writeln!(
                    *buffer,
                    "RANK\t{end}\t{}\t{blocked}\t{text}\t{}",
                    rank + 1,
                    scores[id]
                );
            }
        }
        let has_network = index.frost.as_ref().is_some_and(|pack| pack.pairs());
        let mut history = Vec::new();
        // 被过滤的前缀不占保留名额，也不决定其余路径的剪枝阈值。
        let mut accepted = 0;
        let mut best = 0.;
        let mut selected = order.into_iter().filter_map(|i| {
            if index.lookahead && accepted >= 2 && (best - scores[i]) * (end as f32) > SURVIVAL_GAP
            {
                return None;
            }
            let s = &texts[i].text;
            if index.store.excludes_sentence(std::slice::from_ref(s), s) {
                return None;
            }
            if accepted == 0 {
                best = scores[i];
            }
            accepted += 1;
            if has_network {
                history.push(local::History::from(texts[i].link));
            }
            Some(std::mem::take(&mut texts[i].text))
        });
        let paths: Vec<_> = selected.by_ref().take(WIDTH).collect();
        let reserve = selected
            .take(if review {
                12
            } else if index.lookahead {
                RESERVE
            } else {
                0
            })
            .collect();
        if let Some(output) = &self.trace {
            let mut buffer = output.borrow_mut();
            for text in &paths {
                use std::io::Write;
                let _ = writeln!(*buffer, "KEEP\t{end}\t{text}");
            }
            for text in &reserve {
                use std::io::Write;
                let _ = writeln!(*buffer, "HOLD\t{end}\t{text}");
            }
        }
        Some(Column {
            syllable: parts[end - 1].into(),
            paths,
            reserve,
            history,
        })
    }

    pub(super) fn search(
        &mut self,
        index: &SentenceIndex,
        pinyin: &str,
        preceding: &str,
        model: &mut dyn CandidateScorer,
        current: impl Fn() -> bool,
    ) -> &[String] {
        let parts: Vec<_> = pinyin.split('\'').collect();
        let n = parts.len();
        if !(4..=MAX_SYLLABLES).contains(&n) || n >= model.context_length() {
            return &[];
        }
        let context = rerank_context(preceding, model.context_length(), n);
        if context != self.context {
            self.columns.clear();
            self.alternate = None;
            context.clone_into(&mut self.context);
        }
        let common = self.select_prefix(&parts, index.stream);
        for end in common + 1..=n {
            if !current() {
                return &[];
            }
            let Some(column) = self.extend(index, &parts[..end], model) else {
                return &[];
            };
            self.columns.push(column);
        }
        &self.columns[n - 1].paths
    }
}
