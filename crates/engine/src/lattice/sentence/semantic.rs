//! 在确定读音的词图上并行解码。每个音节先用神经网络比较前缀，再剪枝。
//! 只驻留在语义工作线程，不向输入线程传递束或未完成的路径。
use super::SentenceIndex;
use crate::ordering::{rerank_context, CandidateScorer};

const WIDTH: usize = 6;
const MAX_SYLLABLES: usize = 32;

#[derive(Default)]
pub(super) struct SemanticBeam {
    context: String,
    columns: Vec<Column>,
}

struct Column {
    syllable: String,
    paths: Vec<String>,
}

impl SemanticBeam {
    pub(super) fn cold(&self, reading: &str, preceding: &str, window: usize) -> bool {
        let n = reading.split('\'').count();
        if self.context != rerank_context(preceding, window, n) {
            return true;
        }
        let mut parts = reading.split('\'');
        for c in &self.columns {
            let Some(part) = parts.next() else {
                return false;
            };
            if part != c.syllable {
                return parts.count() >= 2;
            }
        }
        parts.count() > 2
    }

    fn extend(
        &self,
        index: &SentenceIndex,
        parts: &[&str],
        model: &mut dyn CandidateScorer,
    ) -> Option<Column> {
        let end = parts.len();
        let mut texts = Vec::new();
        let empty = [String::new()];
        for size in 1..=end.min(4) {
            let start = end - size;
            let key = parts[start..].join("'");
            let limit = if size == 1 { 24 } else { 3 };
            let rows = index.store.homophones(&key, size, limit);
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
            let aliases = rows
                .iter()
                .filter(|r| r.weight > 0)
                .map(|r| r.value.as_str())
                .chain(extras);
            for word in aliases {
                if word.chars().count() != size {
                    continue;
                }
                for prefix in prefixes.iter().take(if size == 1 { WIDTH } else { 2 }) {
                    let mut text = String::with_capacity(prefix.len() + word.len());
                    text.push_str(prefix);
                    text.push_str(word);
                    texts.push(text);
                }
            }
        }
        if texts.is_empty() {
            // 单字无条目仍留空列，后续多音节词可以从更早的列跨过它。
            return Some(Column {
                syllable: parts[end - 1].into(),
                paths: Vec::new(),
            });
        }
        texts.sort_unstable();
        texts.dedup();
        let phrases: Vec<_> = texts.iter().map(String::as_str).collect();
        let scores = model.log_probabilities(&self.context, &phrases);
        if scores.len() != texts.len() || scores.iter().any(|s| !s.is_finite()) {
            return None;
        }
        let mut order: Vec<_> = (0..texts.len()).collect();
        order.sort_unstable_by(|&a, &b| scores[b].total_cmp(&scores[a]).then(a.cmp(&b)));
        // 只在接近截断线的前缀里查搭配，避免每个同音字都读语法表。
        if let Some(pack) = &index.frost {
            if pack.uses_grammar() {
                let count = order.len().min(WIDTH * 2);
                let leaders = &mut order[..count];
                let mut ranks = vec![0.; texts.len()];
                for &i in leaders.iter() {
                    ranks[i] = scores[i] * end as f32 + pack.tail(&texts[i]);
                }
                leaders.sort_unstable_by(|&a, &b| ranks[b].total_cmp(&ranks[a]).then(a.cmp(&b)));
            }
        }
        let paths: Vec<_> = order
            .into_iter()
            .filter(|&i| {
                let s = &texts[i];
                !index.store.excludes_sentence(std::slice::from_ref(s), s)
            })
            .take(WIDTH)
            .map(|i| texts[i].clone())
            .collect();
        Some(Column {
            syllable: parts[end - 1].into(),
            paths,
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
            context.clone_into(&mut self.context);
        }
        let common = self
            .columns
            .iter()
            .zip(&parts)
            .take_while(|(c, s)| c.syllable == **s)
            .count();
        self.columns.truncate(common);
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
