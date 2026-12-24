//! 音节固定后再处理同音歧义。首选先就绪，整句语义打分只交给后台。
use super::{SentenceIndex, SentenceSession};
use crate::dictionary::pinyin_mmap::MmapPinyinStore;
use crate::lattice::ngram::NgramTable;
use crate::ordering::{rerank_context, CandidateScorer};
use std::sync::Arc;

const POOL: usize = 12;
type Plan = (String, Arc<super::advance::Boundary>, String, ContextJob);

struct Candidate {
    bonus: f32,
    text: String,
    prior: f32,
    // 备选在后台校验词边界。同步展示的首选必须已通过校验。
    unchecked: Option<Vec<String>>,
}

/// 持有只读映射、当前候选及有限上文，不保存触点和实按。
pub struct ContextJob {
    revision: Arc<()>,
    preceding: Arc<str>,
    choices: Vec<Candidate>,
    store: Arc<MmapPinyinStore>,
    bigram: Arc<NgramTable>,
    pinyin: String,
}

pub struct ContextResult {
    revision: Arc<()>,
    winner: String,
    confident: bool,
}

/// 仅复用已在上一次按键期间返回的高分语义选择。退格、清空或上下文变化立即作废。
pub(super) struct Prefix {
    text: String,
    pinyin: String,
    raw_len: usize,
    changes: Vec<super::Change>,
}

impl Prefix {
    fn matches(&self, p: &super::Prediction) -> bool {
        let Some(suffix) = p
            .pinyin
            .strip_prefix(&self.pinyin)
            .and_then(|s| s.strip_prefix('\''))
        else {
            return false;
        };
        if suffix.split('\'').count() > 3 || !p.changes.starts_with(&self.changes) {
            return false;
        }
        p.changes[self.changes.len()..].iter().all(|change| {
            use super::Change::*;
            let (Replace(i, _) | Insert(i, _) | Skip(i) | Swap(i)) = *change;
            i >= self.raw_len
        })
    }
}

impl ContextJob {
    pub(super) fn current(&self) -> bool {
        Arc::strong_count(&self.revision) > 1
    }

    pub fn alternatives(&self) -> impl Iterator<Item = &str> {
        self.choices
            .iter()
            .filter(|c| {
                c.unchecked
                    .as_ref()
                    .is_none_or(|words| !self.store.excludes_sentence(words, &c.text))
            })
            .map(|c| c.text.as_str())
    }

    /// 在工作线程调用。语言模型比较整句，包括同音词后面的字。
    /// 分数无效或优势不足时保留同步首选。
    pub fn score(mut self, model: &mut dyn CandidateScorer) -> Option<ContextResult> {
        self.expand();
        if self.choices.len() == 1 {
            return Some(ContextResult {
                revision: self.revision,
                winner: self.choices.remove(0).text,
                confident: false,
            });
        }
        let phrases: Vec<_> = self.alternatives().collect();
        let length = phrases.first()?.chars().count();
        let context = rerank_context(&self.preceding, model.context_length(), length);
        let scores = model.log_probabilities(context, &phrases);
        if scores.len() != phrases.len() || scores.iter().any(|s| !s.is_finite()) {
            return None;
        }
        let (leader, confident) = self.choose(&scores, length, model.static_evidence_weight());
        Some(ContextResult {
            revision: self.revision,
            winner: self.choices.into_iter().nth(leader)?.text,
            confident,
        })
    }

    fn choose(&self, scores: &[f32], length: usize, weight: f64) -> (usize, bool) {
        let weight = weight.clamp(0., 1.) as f32;
        let mut leader = 0;
        let mut margin = 0.5;
        for i in 1..scores.len() {
            let delta = (scores[i] - scores[0]) * length as f32 * (1. - weight)
                + weight * (self.choices[i].prior - self.choices[0].prior).clamp(-6., 6.)
                + (self.choices[i].bonus - self.choices[0].bonus);
            if delta > margin {
                leader = i;
                margin = delta;
            }
        }
        (leader, leader != 0 && margin >= 1.)
    }
}

impl<'a> SentenceSession<'a> {
    /// 显式开启整句上下文原型。原有会话不增加模型依赖。
    pub fn contextual(index: &'a SentenceIndex) -> Self {
        let mut session = Self::new(index);
        session.literal.configure_nine_key_caches();
        session.literal.set_sentence_alternatives(true);
        session.literal.set_sentence_pool(POOL);
        session.contextual = true;
        session
    }

    /// 提前计算模式必须配合使用同一词库快照的工作线程。
    pub fn incremental(index: &'a SentenceIndex) -> Self {
        let mut session = Self::contextual(index);
        // 输入线程只负责即时回退；完整的十二条同音路径留在预计算线程。
        session.literal.set_sentence_pool(0);
        session.advance = Some(Default::default());
        session
    }

    /// 回放诊断入口。在输入线程外调用，仅处理本会话刚取出的任务。
    pub fn prepare_semantic(&mut self, job: &mut ContextJob, model: &mut dyn CandidateScorer) {
        if self
            .revision
            .as_ref()
            .is_some_and(|r| Arc::ptr_eq(r, &job.revision))
        {
            let reading = job.pinyin.clone();
            job.expand();
            self.expand_semantic(job, &reading, model, || true);
        }
    }

    fn expand_semantic(
        &mut self,
        job: &mut ContextJob,
        reading: &str,
        model: &mut dyn CandidateScorer,
        current: impl Fn() -> bool,
    ) {
        let index = self.decoder.index;
        if !index.neural || reading.is_empty() {
            return;
        }
        let paths = self
            .beam
            .search(index, reading, &job.preceding, model, &current);
        if !current() {
            return;
        }
        let top = job
            .choices
            .iter()
            .map(|c| c.prior)
            .fold(f32::NEG_INFINITY, f32::max);
        for text in paths {
            if text.chars().count() == job.choices[0].text.chars().count()
                && !job.choices.iter().any(|c| c.text == *text)
            {
                job.choices.push(Candidate {
                    // 纯语言模型新拼的路径缺少整句词图背书，额外要求明确优势。
                    bonus: -0.8,
                    text: text.clone(),
                    prior: top - 6.,
                    unchecked: None,
                });
            }
        }
        if let Some(pack) = &index.frost {
            for c in &mut job.choices {
                c.bonus += pack.bonus(&c.text);
            }
        }
    }

    pub(super) fn forecast(
        &mut self,
        request: &super::advance::Request,
        model: &mut dyn CandidateScorer,
        mut publish: impl FnMut(Vec<super::advance::Forecast>),
    ) -> Vec<super::advance::Forecast> {
        let mut plans = Vec::new();
        for (reading, boundary) in request.alternatives() {
            if !request.current() {
                return Vec::new();
            }
            // 只在工作线程按修复后的拼音推进，复用前缀的词图与回溯列。
            // 两种切词的同音候选都要保留，不能只看完整词库的前十二条。
            let same = self
                .decoder
                .keys
                .iter()
                .map(|k| k.key)
                .zip(reading.bytes().filter(|b| *b != b'\''))
                .take_while(|(a, b)| a == b)
                .count();
            while self.decoder.keys.len() > same {
                self.decoder.pop();
            }
            for key in reading.bytes().filter(|b| *b != b'\'').skip(same) {
                if !self.decoder.push(key, None) {
                    break;
                }
            }
            let Some(mut p) = self.decoder.best() else {
                continue;
            };
            if p.edits != 0 || p.pinyin != reading {
                continue;
            }
            let compact = p.text.clone();
            p.changes.clone_from(&boundary.changes);
            p.edits = p.changes.len();
            self.result = Some(p);
            self.preceding = request.preceding.clone();
            self.refresh_context();
            let Some(mut job) = self.take_job() else {
                continue;
            };
            if job.pinyin != reading {
                continue;
            }
            job.expand();
            plans.push((reading, boundary, compact, job));
        }
        if plans.is_empty() || !request.current() {
            return Vec::new();
        }
        if self.decoder.index.neural {
            // 冷启动或读音大幅改变时，先交付普通预测。即使新词图还未走完，
            // 空格也能拿到已完成的候选。前缀可复用时只打一次整句分。
            if plans.iter().any(|(reading, _, _, _)| {
                self.beam
                    .cold(reading, &request.preceding, model.context_length())
            }) {
                publish(Self::rank(&plans, request, model));
            }
            for (reading, _, _, job) in &mut plans {
                if !request.current() {
                    return Vec::new();
                }
                self.expand_semantic(job, reading, model, || request.current());
            }
        }
        if !request.current() {
            return Vec::new();
        }
        Self::rank(&plans, request, model)
    }

    fn rank(
        plans: &[Plan],
        request: &super::advance::Request,
        model: &mut dyn CandidateScorer,
    ) -> Vec<super::advance::Forecast> {
        // 同批的句子共用未改动的前缀，末字不同不需要重复执行前缀网络。
        let phrases: Vec<_> = plans
            .iter()
            .flat_map(|(_, _, _, j)| j.alternatives())
            .collect();
        let longest = phrases
            .iter()
            .map(|p| p.chars().count())
            .max()
            .unwrap_or_default();
        let context = rerank_context(&request.preceding, model.context_length(), longest);
        let scores = model.log_probabilities(context, &phrases);
        if scores.len() != phrases.len() || scores.iter().any(|v| !v.is_finite()) {
            return Vec::new();
        }
        let mut offset = 0;
        let mut forecasts = Vec::new();
        for (reading, boundary, original, job) in plans {
            let end = offset + job.choices.len();
            let length = job.choices[0].text.chars().count();
            let (leader, _) =
                job.choose(&scores[offset..end], length, model.static_evidence_weight());
            forecasts.push(super::advance::Forecast {
                reading: reading.clone(),
                boundary: boundary.clone(),
                winner: job.choices[leader].text.clone(),
                original: original.clone(),
            });
            offset = end;
        }
        forecasts
    }

    /// 上文改变使旧语义结果失效，清空输入时一并清除。
    pub fn set_context(&mut self, text: &str) {
        let suffix = text
            .char_indices()
            .rev()
            .nth(63)
            .map_or(text, |(start, _)| &text[start..]);
        if self.contextual && self.preceding.as_ref() != suffix {
            self.prefix = None;
            if let Some(a) = &mut self.advance {
                *a = Default::default();
            }
            self.preceding = Arc::from(suffix);
            self.refresh();
        }
    }

    pub(super) fn refresh_context(&mut self) {
        self.pending = None;
        self.revision = None;
        let Some(prediction) = &mut self.result else {
            return;
        };
        let compact = prediction.text.clone();
        let reading = prediction.pinyin.clone();
        let mut checked_head = false;
        let rows = if prediction.edits == 0 {
            // 无错时沿用完整切分。精简索引可能把专名拆成另一组合法音节。
            let raw = self.decoder.raw();
            let rows = self.literal.query(&raw, "", 0, Default::default());
            if let Some(head) = rows.first().filter(|r| {
                r.corrected_from.is_empty()
                    && !r.fuzzy
                    && !r.word.is_empty()
                    && r.canonical_pinyin
                        .bytes()
                        .filter(|b| *b != b'\'')
                        .eq(raw.bytes())
            }) {
                if self
                    .decoder
                    .index
                    .store
                    .excludes_sentence(&head.sentence_words, &head.word)
                {
                    return;
                }
                checked_head = true;
                prediction.text = head.word.to_string();
                prediction.pinyin = head.canonical_pinyin.to_string();
                if !head.sentence_association || head.fixed_position != 0 {
                    return;
                }
            }
            rows
        } else {
            self.literal.sentence_alternatives_for(&prediction.pinyin)
        };
        let length = prediction.text.chars().count();
        if length < 3 {
            return;
        }
        let mut choices = Vec::with_capacity(POOL + 1);
        let mut strong_phrase = false;
        for (position, row) in rows.into_iter().take(POOL).enumerate() {
            if !row.sentence_association
                || row.canonical_pinyin.as_str() != prediction.pinyin
                || row.word.chars().count() != length
                || !row.corrected_from.is_empty()
                || row.fuzzy
                || row.fixed_position != 0
            {
                continue;
            }
            // 第一条可能立即展示。其余行只在后台处理，避免每个按键都检查整池。
            let first = choices.is_empty();
            if first
                && !(checked_head && position == 0)
                && self
                    .decoder
                    .index
                    .store
                    .excludes_sentence(&row.sentence_words, &row.word)
            {
                continue;
            }
            if first && prediction.edits > 0 {
                strong_phrase = anchored_change(&prediction.text, &row.sentence_words);
            }
            choices.push(Candidate {
                bonus: 0.,
                text: row.word.to_string(),
                prior: row.weight as f32 / 1000.,
                unchecked: (!first).then_some(row.sentence_words),
            });
        }
        let Some(first) = choices.first() else {
            return;
        };
        let prior = first.prior;
        // 完整词图更偏向长词。纠错结果已有独立的触点和词频证据，只有补回长词
        // 或句末语气词才允许同步覆盖。其余分歧交由语义分支处理。
        if prediction.edits == 0 || strong_phrase {
            prediction.text.clone_from(&first.text);
        }
        // 原拼也保留紧凑词图的不同切词，只有字数和音节边界都一致时才可交换。
        if reading == prediction.pinyin
            && compact.chars().count() == length
            && !choices.iter().any(|c| c.text == compact)
        {
            choices.push(Candidate {
                bonus: 0.,
                text: compact,
                prior: prior - 6.,
                unchecked: None,
            });
        }
        // 只能从当前列仍然在束内的整句里选。旧结果不能直接拼接新后缀。
        if let Some(prefix) = &self.prefix {
            if prefix.matches(prediction) {
                if let Some(supported) = choices.iter().find(|c| {
                    c.text.starts_with(&prefix.text)
                        && c.unchecked.as_ref().is_none_or(|words| {
                            !self.decoder.index.store.excludes_sentence(words, &c.text)
                        })
                }) {
                    prediction.text.clone_from(&supported.text);
                }
            }
        }
        if let Some(i) = choices.iter().position(|c| c.text == prediction.text) {
            choices.swap(0, i);
        }
        if choices.len() < 2 && length < 4 {
            return;
        }
        let revision = Arc::new(());
        self.revision = Some(revision.clone());
        self.pending = Some(ContextJob {
            revision,
            choices,
            store: self.decoder.index.store.clone(),
            bigram: self.decoder.index.bigram.clone(),
            pinyin: prediction.pinyin.clone(),
            preceding: self.preceding.clone(),
        });
    }

    pub fn take_job(&mut self) -> Option<ContextJob> {
        self.pending.take()
    }

    /// 不等待结果。按键、退格、上下文变化、清空以及跨会话都会拒绝旧结果。
    pub fn apply(&mut self, result: ContextResult) -> bool {
        if !self
            .revision
            .as_ref()
            .is_some_and(|r| Arc::ptr_eq(r, &result.revision))
        {
            return false;
        }
        let Some(p) = &mut self.result else {
            return false;
        };
        self.revision = None;
        p.text = result.winner;
        self.prefix = None;
        if result.confident {
            self.prefix = Some(Prefix {
                text: p.text.clone(),
                pinyin: p.pinyin.clone(),
                changes: p.changes.clone(),
                raw_len: self.decoder.keys.len(),
            });
        }
        true
    }
}

// 新词之外的字必须原样保留，不能因一句里出现长词而顺带改掉另一处人名。
fn anchored_change(original: &str, words: &[String]) -> bool {
    let mut chars = original.chars();
    let mut changed = false;
    for (i, word) in words.iter().enumerate() {
        let mut differs = false;
        for ch in word.chars() {
            let Some(old) = chars.next() else {
                return false;
            };
            differs |= old != ch;
        }
        if differs {
            if word.chars().count() < 3
                && !(i + 1 == words.len()
                    && crate::lattice::decode::is_sentence_final_particle(word))
            {
                return false;
            }
            changed = true;
        }
    }
    changed && chars.next().is_none()
}

impl ContextJob {
    /// 后台补足束搜索中被挤掉的同音词。兼顾不同位置，避免一处多音字吃完名额。
    pub fn expand(&mut self) {
        if self.pinyin.is_empty() {
            return;
        }
        self.choices.retain_mut(|c| {
            c.unchecked
                .take()
                .is_none_or(|words| !self.store.excludes_sentence(&words, &c.text))
        });
        let key = std::mem::take(&mut self.pinyin);
        let syllables: Vec<_> = key.split('\'').collect();
        let best = &self.choices[0].text;
        let offsets: Vec<_> = best
            .char_indices()
            .map(|(i, _)| i)
            .chain([best.len()])
            .collect();
        let n = syllables.len();
        if n + 1 != offsets.len() || n < 4 {
            return;
        }
        let mut options = Vec::new();
        let top = self
            .choices
            .iter()
            .map(|c| c.prior)
            .fold(f32::NEG_INFINITY, f32::max);
        for start in 0..n {
            let mut leader = None;
            for end in start + 1..=n.min(start + 4) {
                let span = &best[offsets[start]..offsets[end]];
                let aliases =
                    self.store
                        .homophones(&syllables[start..end].join("'"), end - start, 4);
                let Some(first) = aliases.first() else {
                    continue;
                };
                let freq = first.weight as f32;
                let link = |word: &str| {
                    let left = if start > 0 {
                        self.bigram
                            .bigram(&best[offsets[start - 1]..offsets[start]], word)
                    } else {
                        0.
                    };
                    let right = if end < n {
                        self.bigram
                            .bigram(word, &best[offsets[end]..offsets[end + 1]])
                    } else {
                        0.
                    };
                    left.max(0.) + right.max(0.)
                };
                for row in aliases {
                    if row.value == span
                        || row.value.chars().count() != end - start
                        || row.weight <= 0
                    {
                        continue;
                    }
                    let mut phrase = best.clone();
                    phrase.replace_range(offsets[start]..offsets[end], &row.value);
                    if self.choices.iter().any(|c| c.text == phrase)
                        || self
                            .store
                            .excludes_sentence(std::slice::from_ref(&phrase), &phrase)
                    {
                        continue;
                    }
                    let distance = ((row.weight as f32) / freq.max(1.)).ln();
                    let relevance = distance
                        + (end - start - 1) as f32 * 0.6
                        + (link(&row.value) - link(span)) * 0.45;
                    if leader.as_ref().is_none_or(|(score, _)| relevance > *score) {
                        leader = Some((relevance, phrase));
                    }
                }
            }
            if let Some(item) = leader {
                options.push(item);
            }
        }
        options.sort_by(|a, b| b.0.total_cmp(&a.0));
        for (delta, text) in options.into_iter().take(10) {
            if !self.choices.iter().any(|c| c.text == text) {
                self.choices.push(Candidate {
                    bonus: 0.,
                    text,
                    prior: top - 4. + delta.clamp(-2., 1.),
                    unchecked: None,
                });
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::{Change, Prediction};
    use super::{anchored_change, Prefix};

    #[test]
    fn expansion_recovers_a_missing_middle_word_once_and_keeps_the_suffix() {
        use super::super::{SentenceIndex, BIGRAM_TABLE, TRIGRAM_TABLE};
        use super::{Candidate, ContextJob};
        use crate::lattice::ngram::tests::{pair_table, triple_table};
        use std::sync::Arc;

        let dir = tempfile::tempdir().unwrap();
        crate::dictionary::mmap_tests::rows_fixture(
            dir.path(),
            &[
                ("wo", "我", 100_000),
                ("xian'zai", "现在", 200_000),
                ("xian'zai", "闲在", 10_000),
                ("lai", "来", 100_000),
            ],
        );
        pair_table(dir.path(), BIGRAM_TABLE, &[("现在", "来", 3.)]);
        triple_table(dir.path(), TRIGRAM_TABLE, &[("我", "现在", "来", 1.)]);
        let index = SentenceIndex::load(dir.path()).unwrap();
        let mut job = ContextJob {
            revision: Arc::new(()),
            choices: vec![Candidate {
                bonus: 0.,
                text: "我闲在来".into(),
                prior: 0.,
                unchecked: None,
            }],
            store: index.store,
            bigram: index.bigram,
            pinyin: "wo'xian'zai'lai".into(),
            preceding: Arc::from(""),
        };
        // 即使尚未展开，诊断接口也不能泄出被过滤的备选。
        job.choices.push(Candidate {
            bonus: 0.,
            text: "别鸡巴".into(),
            prior: 100.,
            unchecked: Some(vec!["别".into(), "鸡".into(), "巴".into()]),
        });
        assert_eq!(job.alternatives().collect::<Vec<_>>(), ["我闲在来"]);
        job.expand();
        job.expand();
        assert_eq!(
            job.alternatives().collect::<Vec<_>>(),
            ["我闲在来", "我现在来"]
        );
    }

    #[test]
    fn carry_requires_the_same_boundaries_and_edits() {
        let prefix = Prefix {
            text: "我喜欢".into(),
            pinyin: "wo'xi'huan".into(),
            raw_len: 8,
            changes: vec![Change::Replace(0, b'w')],
        };
        let mut next = Prediction {
            text: "我喜欢你".into(),
            pinyin: "wo'xi'huan'ni".into(),
            edits: 2,
            changes: vec![Change::Replace(0, b'w'), Change::Skip(8)],
        };
        assert!(prefix.matches(&next));
        next.changes[1] = Change::Swap(7);
        assert!(!prefix.matches(&next));
        next.changes[1] = Change::Skip(8);
        next.pinyin = "wo'xi'huang'ni".into();
        assert!(!prefix.matches(&next));
        next.pinyin = "wo'xi'huan'zhe'ge'di'fang".into();
        assert!(!prefix.matches(&next));
    }

    #[test]
    fn restoring_a_long_word_cannot_also_change_an_unrelated_name() {
        assert!(anchored_change(
            "李明去图书官",
            &["李明".into(), "去".into(), "图书馆".into()]
        ));
        assert!(!anchored_change(
            "李明去图书官",
            &["黎明".into(), "去".into(), "图书馆".into()]
        ));
    }
}
