//! 音节固定后再处理同音歧义。首选先就绪，整句语义打分只交给后台。
mod confirmation;
mod review;
pub(super) use confirmation::Confirmed;
pub(super) mod preview;
pub(super) mod settle;

use super::{SentenceIndex, SentenceSession};
use crate::dictionary::pinyin_mmap::MmapPinyinStore;
use crate::lattice::ngram::NgramTable;
use crate::ordering::{rerank_context, CandidateScorer};
use std::sync::Arc;
use std::time::{Duration, Instant};

pub(super) const LOCAL_ROWS: usize = 6;
const POOL: usize = 12;

// 下一条热路径以刚完成的搜索耗时估计。再给整批排序预留两毫秒，
// 从按键本来的预算中扣除，不延长截止时间，也不让空格等结果。
fn rank_before_next(remaining: Duration, last_search: Duration) -> bool {
    remaining.saturating_sub(last_search) <= Duration::from_millis(2)
}

struct Plan {
    reading: String,
    boundary: Arc<super::advance::Boundary>,
    original: String,
    job: ContextJob,
    preview: Option<String>,
    displaced: Option<(usize, Candidate)>,
}

impl Plan {
    // 扩展搜索要从未调整过的词图出发。早批次临时借用的末位到此归还。
    fn restore(&mut self) {
        if let Some((slot, original)) = self.displaced.take() {
            self.job.choices[slot] = original;
        }
    }
}

#[derive(Clone)]
struct Candidate {
    bonus: f32,
    text: String,
    prior: f32,
    synthetic: bool,
    // 只跟随同一个候选。后台截断或淘汰该候选时，复核标记一起消失。
    previewed: bool,
    // 这条候选也由紧凑词图独立选中，名次和首选可能与完整词图不同。
    compact: bool,
    // 备选在后台校验词边界。同步展示的首选必须已通过校验。
    unchecked: Option<Vec<String>>,
}

/// 持有只读映射、当前候选及有限上文，不保存触点和实按。
pub struct ContextJob {
    capture: bool,
    pairs: Vec<super::semantic::Pair>,
    evidence: Vec<Option<f32>>,
    // 与首选的词边界一致。只约束末轮低置信度的附加分。
    anchors: u64,
    // 移动端已校验的词图首选中，长词覆盖的位置。与预测使用的原始分词绑定。
    protected: u64,
    // 掩码为零可能只是分词不可核验。独立保留是否仍持有已验证的原拼首行。
    literal: bool,
    // 原始词边界，以及在常规小批次之后另行送评的行数。
    ends: u64,
    added: usize,
    check: Option<review::Evidence>,
    expanded: bool,
    revision: Arc<()>,
    preceding: Arc<str>,
    choices: Vec<Candidate>,
    store: Arc<MmapPinyinStore>,
    bigram: Arc<NgramTable>,
    pinyin: String,
}

pub struct ContextResult {
    snapshot: Option<Snapshot>,
    revision: Arc<()>,
    winner: String,
    confident: bool,
    confirmed: Option<Confirmed>,
}

pub(super) struct Snapshot {
    pub stage: &'static str,
    pub texts: Box<[String]>,
}

impl ContextResult {
    // 普通结果会换首选或提供可继承的前缀时，不得被宿主可能拒绝的附加答案顶掉。
    pub(super) fn leaves_unchanged(&self, displayed: &str) -> bool {
        !self.confident && self.winner == displayed
    }

    pub(super) fn current(&self) -> bool {
        Arc::strong_count(&self.revision) > 1
    }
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
    fn snapshot(&self, stage: &'static str) -> Option<Snapshot> {
        self.snapshot_for(stage, self.choices.len())
    }

    fn snapshot_for(&self, stage: &'static str, rows: usize) -> Option<Snapshot> {
        self.capture.then(|| Snapshot {
            stage,
            texts: self.alternatives().take(rows).map(str::to_owned).collect(),
        })
    }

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
    pub fn score(self, model: &mut dyn CandidateScorer) -> Option<ContextResult> {
        self.score_with_trace(model, None)
    }

    /// 回放时可选导出各项分数，生产打分不建立诊断缓冲区。
    pub fn score_with_trace(
        self,
        model: &mut dyn CandidateScorer,
        output: Option<&mut dyn std::io::Write>,
    ) -> Option<ContextResult> {
        self.score_checked(model, output, None)
    }

    fn score_checked(
        mut self,
        model: &mut dyn CandidateScorer,
        output: Option<&mut dyn std::io::Write>,
        displayed: Option<&str>,
    ) -> Option<ContextResult> {
        self.expand();
        if self.added != 0 && !review::fits(self.alternatives(), &self.preceding) {
            self.choices.truncate(self.choices.len() - self.added);
            self.added = 0;
        }
        let snapshot = self.snapshot("current");
        if self.choices.len() == 1 {
            if displayed.is_some() {
                return None;
            }
            return Some(ContextResult {
                snapshot,
                revision: self.revision,
                winner: self.choices.remove(0).text,
                confident: false,
                confirmed: None,
            });
        }
        let phrases: Vec<_> = self.alternatives().collect();
        let length = phrases.first()?.chars().count();
        let context = rerank_context(&self.preceding, model.context_length(), length);
        let scores = model.log_probabilities(context, &phrases);
        if scores.len() != phrases.len() || scores.iter().any(|s| !s.is_finite()) {
            return None;
        }
        let weight = model.static_evidence_weight();
        let (leader, margin) = self.choice_margin(&scores, length, weight);
        let confident = if let Some(old) = displayed {
            if !self.strong_change(&scores, length, weight, leader, margin, old) {
                return None;
            }
            false
        } else {
            leader != 0 && margin >= 1.
        };
        if let Some(out) = output {
            for pair in &self.pairs {
                writeln!(
                    out,
                    "BIDIR\t{}\t{}\t{}\t{}\t{}\t{}",
                    pair.first, pair.second, pair.forward, pair.reverse, pair.at_start, pair.at_end
                )
                .ok()?;
            }
            for (i, (cell, score)) in self.choices.iter().zip(&scores).enumerate() {
                if let Some(Some(value)) = self.evidence.get(i) {
                    writeln!(out, "EVIDENCE\t{i}\t{value}").ok()?;
                }
                writeln!(
                    out,
                    "SCORE\t{i}\t{}\t{}\t{}\t{}\t{}",
                    cell.text,
                    cell.prior,
                    cell.bonus,
                    score * length as f32,
                    leader == i
                )
                .ok()?;
            }
        }
        Some(ContextResult {
            snapshot,
            confirmed: self.confirmation(&scores, length, leader, margin),
            revision: self.revision,
            winner: self.choices.into_iter().nth(leader)?.text,
            confident,
        })
    }

    #[cfg(test)]
    fn choose(&self, scores: &[f32], length: usize, weight: f64) -> (usize, bool) {
        let (winner, margin) = self.choice_margin(scores, length, weight);
        (winner, winner != 0 && margin >= 1.)
    }

    fn choice_margin(&self, scores: &[f32], length: usize, weight: f64) -> (usize, f32) {
        let weight = weight.clamp(0., 1.) as f32;
        let mut leader = 0;
        let mut margin = 0.5f32;
        let relative = |i: usize| {
            (scores[i] - scores[0]) * length as f32 * (1. - weight)
                + weight * (self.choices[i].prior - self.choices[0].prior).clamp(-6., 6.)
                + (self.choices[i].bonus - self.choices[0].bonus)
        };
        for i in 1..scores.len() {
            let delta = relative(i);
            let required = if self.choices[i].synthetic
                && self.anchors != 0
                && touches_anchored_phrase(
                    &self.choices[0].text,
                    &self.choices[i].text,
                    self.anchors,
                ) {
                margin.max(2.2)
            } else {
                margin
            };
            if delta > required {
                leader = i;
                margin = delta;
            }
        }
        // 只跟原首选比一次。不能沿多组同音词接力叠加模型分。
        let incumbent = leader;
        for pair in &self.pairs {
            if let Some((i, gain)) = pair.challenge(incumbent) {
                let challenger = relative(i) + gain;
                if challenger > margin {
                    margin = challenger;
                    leader = i;
                }
            }
        }
        // 只从同一位已胜出候选出发复核一次。弱分差不翻案，跨越两个
        // 对数分的劣势不追赶。缺字、缺词时两边都不参与，不能把缺失当零。
        let incumbent = leader;
        if let Some(Some(reference)) = self.evidence.get(incumbent) {
            for (i, value) in self.evidence.iter().enumerate() {
                let Some(value) = value else { continue };
                let gain = value - reference;
                if gain < 1. || i == incumbent {
                    continue;
                }
                let adjusted = if i == 0 { 0.5 } else { relative(i) };
                let next = adjusted + gain.min(2.);
                if next > margin
                    && local_alternative64(
                        &self.choices[incumbent].text,
                        &self.choices[i].text,
                        if incumbent == 0 && adjusted <= 0. {
                            self.anchors
                        } else {
                            0
                        },
                    )
                {
                    leader = i;
                    margin = next;
                }
            }
        }
        // 后台已选中其他候选时不干涉。仍是原首选时，允许同一组内实际打过分
        // 的即时结果保留最多两个分值的余量，不把这次弱判断带到下一段前缀。
        if leader == 0 {
            if let Some(i) = self.choices[..scores.len()]
                .iter()
                .position(|c| c.previewed)
            {
                if relative(i) > 0.5 - 2.0 {
                    return (i, 0.);
                }
            }
        }
        if leader != 0
            && self.protected != 0
            && preview::preserve_original(
                &self.choices[0].text,
                &self.choices[leader],
                self.protected,
                margin,
            )
        {
            return (0, 0.);
        }
        if let Some(next) = self.reconsider(leader, scores, length, weight) {
            return (next, 0.);
        }
        (leader, margin)
    }
}

impl<'a> SentenceSession<'a> {
    /// 显式开启整句上下文原型。原有会话不增加模型依赖。
    pub fn contextual(index: &'a SentenceIndex) -> Self {
        let mut session = Self::new(index);
        session.literal.set_sentence_alternatives(true);
        session.literal.set_sentence_pool(POOL);
        session.contextual = true;
        session
    }

    /// 提前计算模式必须配合使用同一词库快照的工作线程。
    pub fn incremental(index: &'a SentenceIndex) -> Self {
        let mut session = Self::new(index);
        session.enable_incremental();
        session
    }

    pub(super) fn enable_incremental(&mut self) {
        self.literal.set_compact_sentence(true);
        self.literal.set_sentence_alternatives(true);
        self.contextual = true;
        // 输入线程最多取六条同音路径。提前预测启用移动精排时沿用同一短名单。
        self.literal.set_sentence_pool(
            if self.decoder.index.local_context() || self.decoder.index.phrase_table().is_some() {
                LOCAL_ROWS
            } else {
                0
            },
        );
        self.advance = Some(Default::default());
    }

    /// 回放诊断入口。在输入线程外调用，仅处理本会话刚取出的任务。
    pub fn prepare_semantic(&mut self, job: &mut ContextJob, model: &mut dyn CandidateScorer) {
        if self
            .revision
            .as_ref()
            .is_some_and(|r| Arc::ptr_eq(r, &job.revision))
        {
            let reading = job.pinyin.clone();
            job.prepare(Some(&self.decoder.index), false, None);
            self.expand_semantic(job, &reading, model, || true);
        }
    }

    fn expand_semantic(
        &mut self,
        job: &mut ContextJob,
        reading: &str,
        model: &mut dyn CandidateScorer,
        current: impl Fn() -> bool,
    ) -> bool {
        let index = &self.decoder.index;
        if !index.neural || reading.is_empty() {
            return false;
        }
        let paths = self
            .beam
            .search(index, reading, &job.preceding, model, &current);
        if !current() {
            return false;
        }
        let extra = job.take_review();
        let top = job
            .choices
            .iter()
            .map(|c| c.prior)
            .fold(f32::NEG_INFINITY, f32::max);
        let has_paths = !paths.is_empty();
        for text in paths {
            if text.chars().count() == job.choices[0].text.chars().count()
                && !job.choices.iter().any(|c| c.text == *text)
            {
                job.choices.push(Candidate {
                    // 纯语言模型新拼的路径缺少整句词图背书，额外要求明确优势。
                    bonus: if index.stream { -0.3 } else { -0.8 },
                    text: text.clone(),
                    prior: top - if index.stream { 3. } else { 6. },
                    synthetic: true,
                    previewed: false,
                    compact: false,
                    unchecked: None,
                });
            }
        }
        if let Some(table) = &index.colloc {
            let texts: Vec<_> = job.choices.iter().map(|c| c.text.as_str()).collect();
            let mut bonuses = vec![0.0f32; texts.len()];
            table.bonus_series(&texts, &mut bonuses);
            for (c, delta) in job.choices.iter_mut().zip(bonuses) {
                c.bonus += delta;
            }
        } else if let Some(pack) = &index.frost {
            let texts: Vec<_> = job.choices.iter().map(|c| c.text.as_str()).collect();
            if has_paths && pack.pairs() && current() {
                job.pairs = self.beam.final_pairs(pack, &texts);
            }
            let mut bonuses = vec![0.0f32; texts.len()];
            pack.bonus_series(&texts, &mut bonuses);
            for (c, delta) in job.choices.iter_mut().zip(bonuses) {
                c.bonus += delta;
                if pack.sequence() {
                    if !current() {
                        return false;
                    }
                    job.evidence
                        .push(self.beam.sequence.evidence_extended(pack, &c.text));
                }
            }
        }
        job.restore_review(extra);
        job.expanded = has_paths;
        has_paths
    }

    pub(super) fn forecast(
        &mut self,
        request: &super::advance::Request,
        model: &mut dyn CandidateScorer,
        publish: impl FnMut(Vec<super::advance::Forecast>),
    ) -> Vec<super::advance::Forecast> {
        let mut plans = Vec::new();
        let proposals = if let Some(steps) = request.path_forecasts(&mut self.decoder) {
            steps
                .into_iter()
                .map(|(p, b)| (p.pinyin.clone(), b, Some(p)))
                .collect::<Vec<_>>()
        } else {
            request
                .alternatives()
                .into_iter()
                .map(|(reading, b)| (reading, b, None))
                .collect()
        };
        for (reading, boundary, observed) in proposals {
            if !request.current() {
                return Vec::new();
            }
            let p = if let Some(p) = observed {
                if !self.decoder.index.aligned(&p) {
                    continue;
                }
                p
            } else {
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
                p.changes.clone_from(&boundary.changes);
                p.edits = p.changes.len();
                p
            };
            let compact = p.text.clone();
            self.result = Some(p);
            self.preceding = request.preceding.clone();
            self.refresh_context();
            let Some(mut job) = self.take_job() else {
                continue;
            };
            if job.pinyin != reading {
                continue;
            }
            let preview = self
                .result
                .take()
                .filter(|p| p.distilled_homophone)
                .map(|p| p.text);
            let index = &self.decoder.index;
            let review = plans.is_empty()
                || (plans.len() == 1
                    && boundary.ahead == 1
                    && review::another_reading(index.local_recall, request.deadline));
            let displaced = job.prepare_with_limit(
                index.stream,
                true,
                review.then_some(&**index),
                request.deadline,
            );

            plans.push(Plan {
                reading,
                boundary,
                original: compact,
                job,
                preview,
                displaced,
            });
        }
        if plans.is_empty() || !request.current() {
            return Vec::new();
        }
        self.finish_plans(&mut plans, request, model, publish)
    }

    fn finish_plans(
        &mut self,
        plans: &mut [Plan],
        request: &super::advance::Request,
        model: &mut dyn CandidateScorer,
        publish: impl FnMut(Vec<super::advance::Forecast>),
    ) -> Vec<super::advance::Forecast> {
        self.finish_with_budget(plans, request, model, publish, rank_before_next)
    }

    fn finish_with_budget(
        &mut self,
        plans: &mut [Plan],
        request: &super::advance::Request,
        model: &mut dyn CandidateScorer,
        mut publish: impl FnMut(Vec<super::advance::Forecast>),
        rank_now: impl Fn(Duration, Duration) -> bool,
    ) -> Vec<super::advance::Forecast> {
        let mut completed = plans.len();
        if self.decoder.index.neural {
            // 一次最多五种单键或双键结尾。先算能复用前缀的读音，在第一条需要
            // 重走词图的读音前交付已有结果。全冷时仍立即做普通预测。
            // 整批的每个读音各自选词，输入线程只核验。
            let stream = self.decoder.index.stream;
            let mut ready = 0;
            for i in 0..plans.len() {
                if self.beam.cold(
                    &plans[i].reading,
                    &request.preceding,
                    model.context_length(),
                ) {
                    if !stream {
                        ready = 0;
                        break;
                    }
                } else {
                    plans[ready..=i].rotate_right(1);
                    ready += 1;
                }
            }
            // 只在确实有多条可复用路径的后台批次读取开关，整批使用同一策略。
            let prioritize = ready > 1 && self.decoder.index.single_key_priority_enabled();
            completed = 0;
            for i in 0..plans.len() {
                if !request.alive() {
                    return Vec::new();
                }
                if i == ready {
                    publish(Self::rank(plans, request, model, ready));
                    if !request.current() {
                        return Vec::new();
                    }
                } else if request.expired() {
                    break;
                }
                plans[i].restore();
                let Plan { reading, job, .. } = &mut plans[i];
                let before_len = job.choices.len();
                let priority = prioritize && i + 1 < ready;
                let clock = (priority && request.deadline.is_some()).then(Instant::now);
                let expanded = self.expand_semantic(job, reading, model, || request.current());
                let elapsed = clock.map(|t| t.elapsed());
                if !request.alive() {
                    return Vec::new();
                }
                if request.expired() && job.choices.len() == before_len && job.evidence.is_empty() {
                    break;
                }
                completed = i + 1;
                if priority && expanded && request.current() {
                    // 第一条已完成的单键先交付。即使后面的整批评分超时，
                    // 当前按键也能拿到它。全冷或仅一条热路径已有早批。
                    if completed == 1 && plans[0].boundary.ahead == 1 {
                        let (first, rest) = plans.split_at(1);
                        let batch = Self::rank_group(first, request, model, completed, rest);
                        if !batch.is_empty() && request.current() {
                            publish(batch);
                        }
                    }
                    // 单键评分耗时计入已用预算，不计入下一次搜索的估算。
                    // 搜索没做完的读音仍按早批交付，保留原有复核机会。
                    if let (Some(deadline), Some(cost)) = (request.deadline, elapsed) {
                        if rank_now(deadline.saturating_duration_since(Instant::now()), cost) {
                            return Self::rank(plans, request, model, completed);
                        }
                    }
                }
                if stream
                    && completed > ready
                    && plans[i].boundary.ahead == 1
                    && plans.get(i + 1).is_some_and(|next| next.boundary.ahead > 1)
                    && request.current()
                {
                    publish(Self::rank(plans, request, model, completed));
                }
            }
            if completed <= ready && ready < plans.len() {
                return Vec::new();
            }
        }
        if !request.alive() {
            return Vec::new();
        }
        Self::rank(plans, request, model, completed)
    }

    fn rank(
        plans: &[Plan],
        request: &super::advance::Request,
        model: &mut dyn CandidateScorer,
        completed: usize,
    ) -> Vec<super::advance::Forecast> {
        Self::rank_group(plans, request, model, completed, &[])
    }

    fn rank_group(
        plans: &[Plan],
        request: &super::advance::Request,
        model: &mut dyn CandidateScorer,
        completed: usize,
        remaining: &[Plan],
    ) -> Vec<super::advance::Forecast> {
        // 同批的句子共用未改动的前缀，末字不同不需要重复执行前缀网络。
        let has_added = plans.iter().any(|p| p.job.added != 0);
        // 量化缩放按整批计算。任一读音内部已有指代分歧时，其他读音也不
        // 向该批追加行。不同读音的字位不作相互比较。
        let mut include = !has_added
            || ((plans.len() == 1 || plans.iter().all(|p| p.job.original_rows_agree()))
                && review::fits(
                    plans.iter().flat_map(|p| p.job.alternatives()),
                    &request.preceding,
                ));
        let rows =
            |job: &ContextJob, include| job.choices.len() - if include { 0 } else { job.added };
        let candidates = |include| {
            plans
                .iter()
                .flat_map(move |plan| plan.job.alternatives().take(rows(&plan.job, include)))
        };
        let mut phrases: Vec<_> = candidates(include).collect();
        // 提前交付的读音与整批使用相同的上文窗口。只比较其他路径的
        // 长度，尚未完成的候选不进入本次模型调用。
        let longest = phrases
            .iter()
            .copied()
            .chain(remaining.iter().flat_map(|p| p.job.alternatives()))
            .map(|p| p.chars().count())
            .max()
            .unwrap_or_default();
        let context = rerank_context(&request.preceding, model.context_length(), longest);
        // 扩展阶段可能已经用完这次按键的预算，过期后不再发起下一批推理。
        if !request.current() {
            return Vec::new();
        }
        let mut scores = if remaining.is_empty() {
            model.log_probabilities(context, &phrases)
        } else {
            model.preview_log_probabilities(context, &phrases)
        };
        // 抢先评分只能在现有树尾追加，树中其他读音仍可能占满容量。
        // 预览失败已撤回临时节点。趁本次按键仍有效，只用原行再试一次。
        if !remaining.is_empty() && scores.is_empty() && include && has_added && request.current() {
            include = false;
            phrases.clear();
            phrases.extend(candidates(false));
            if !request.current() {
                return Vec::new();
            }
            scores = model.preview_log_probabilities(context, &phrases);
        }
        if scores.len() != phrases.len() || scores.iter().any(|v| !v.is_finite()) {
            return Vec::new();
        }
        let mut offset = 0;
        let mut forecasts = Vec::new();
        for (i, plan) in plans.iter().enumerate() {
            let Plan {
                reading,
                boundary,
                original,
                job,
                ..
            } = plan;
            let stage = if i >= completed {
                "early"
            } else if completed < plans.len() {
                "prefix"
            } else {
                "forecast"
            };
            let end = offset + rows(job, include);
            let length = job.choices[0].text.chars().count();
            let values = &scores[offset..end];
            let (leader, margin) =
                job.choice_margin(values, length, model.static_evidence_weight());
            forecasts.push(super::advance::Forecast {
                early: i >= completed,
                expanded: job.expanded,
                confirmed: job.confirmation(values, length, leader, margin),
                start: request.end,
                snapshot: job.snapshot_for(stage, values.len()),
                reading: reading.clone(),
                boundary: boundary.clone(),
                winner: job.choices[leader].text.clone(),
                distilled: plan.preview.as_ref() == Some(&job.choices[leader].text),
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
        let mobile = self.decoder.index.mobile_recall
            && self.decoder.index.phrase_table().is_some()
            && prediction.text.chars().nth(5).is_some()
            && preview::enabled();
        // 预测与真实按键必须从相同的词图和字序首选出发。预测仍在原有
        // 的工作线程中完成语义扩展，不分配第二套前瞻状态，也不递归投递。
        let limited = self.advance.is_some() || (mobile && self.decoder.index.stream);
        if self.advance.is_none() && self.decoder.index.mobile_recall && self.decoder.index.stream {
            // 关闭精排时恢复索引原始预算。精简映射本来就会在会话清空时释放历史。
            self.literal.set_compact_sentence(
                limited || (self.decoder.index.retain && self.decoder.index.lean),
            );
            self.literal
                .set_sentence_pool(if limited { LOCAL_ROWS } else { POOL });
        }
        let aligned = self.decoder.index.aligned(prediction);
        if !aligned && limited && self.decoder.index.short_head(prediction) {
            return;
        }
        let compact = prediction.text.clone();
        let reading = prediction.pinyin.clone();
        let mut checked_head = false;
        let mut keep_compact = false;
        let mut rows = if prediction.edits == 0 && !aligned {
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
                keep_compact = head.sentence_association
                    && head.fixed_position == 0
                    && self.decoder.index.keep_compact(
                        prediction,
                        &head.word,
                        &head.canonical_pinyin,
                        &head.sentence_words,
                    );
                if !keep_compact {
                    prediction.text = head.word.to_string();
                    prediction.pinyin = head.canonical_pinyin.to_string();
                }
                if !head.sentence_association || head.fixed_position != 0 {
                    return;
                }
            }
            rows
        } else {
            self.literal
                .sentence_alternatives_for(&prediction.pinyin, limited.then_some(LOCAL_ROWS))
        };
        if let Some(table) = self
            .decoder
            .index
            .phrase_table()
            .filter(|_| aligned && limited)
        {
            table.choose(&self.decoder.index, prediction, &mut rows);
        } else if aligned && limited && self.decoder.index.local_context() {
            local_rerank(
                &self.decoder.index,
                &mut self.beam.sequence,
                prediction,
                &mut rows,
            );
        }
        let length = prediction.text.chars().count();
        if length < 3 {
            return;
        }
        let mut choices = Vec::with_capacity(POOL + 1);
        let mut strong_phrase = false;
        let mut anchors = 0u64;
        let mut protected = None;
        let mut ends = 0;
        for (position, row) in rows.into_iter().take(POOL).enumerate() {
            if !preview::eligible(&row, &prediction.pinyin, length) {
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
            if first
                && self
                    .decoder
                    .index
                    .frost
                    .as_ref()
                    .is_some_and(|f| f.sequence())
            {
                anchors = phrase_mask64(&row.sentence_words);
            }
            // 即时模型只比较同音替换，不能用精简索引中缺失的长词去猜原拼。
            // 这层约束独立于后台模型是否启用序列锚点。
            if first && mobile && (6..=64).contains(&length) {
                let (mask, cuts) = segmentation(&row.sentence_words);
                protected = Some(mask);
                ends = cuts;
            }
            if first && aligned {
                keep_compact = self.decoder.index.keep_compact(
                    prediction,
                    &row.word,
                    &row.canonical_pinyin,
                    &row.sentence_words,
                );
            } else if first && prediction.edits > 0 {
                strong_phrase = anchored_change(&prediction.text, &row.sentence_words);
            }
            choices.push(Candidate {
                bonus: 0.,
                text: row.word.to_string(),
                prior: row.weight as f32 / 1000.,
                synthetic: false,
                previewed: false,
                compact: false,
                unchecked: (!first).then_some(row.sentence_words),
            });
        }
        let Some(first) = choices.first() else {
            return;
        };
        let prior = first.prior;
        // 完整词图更偏向长词。纠错结果已有独立的触点和词频证据，只有补回长词
        // 或句末语气词才允许同步覆盖。其余分歧交由语义分支处理。
        if ((prediction.edits == 0 || aligned) && !keep_compact) || strong_phrase {
            prediction.text.clone_from(&first.text);
        }
        // 原拼也保留紧凑词图的不同切词，只有字数和音节边界都一致时才可交换。
        if reading == prediction.pinyin && compact.chars().count() == length {
            if let Some(existing) = choices.iter_mut().find(|c| c.text == compact) {
                existing.compact = true;
            } else {
                choices.push(Candidate {
                    bonus: 0.,
                    text: compact,
                    prior: prior - 6.,
                    synthetic: false,
                    previewed: false,
                    compact: true,
                    unchecked: None,
                });
            }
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
            if i != 0 {
                anchors = 0;
                protected = None;
                choices.swap(0, i);
            }
        }
        if choices.len() < 2
            && (length < 4 || (self.decoder.index.stream && !self.decoder.index.capture))
        {
            return;
        }
        let mut literal = false;
        if let Some(mask) = protected.filter(|_| {
            !keep_compact
                && !strong_phrase
                && !self.prefix.as_ref().is_some_and(|p| p.matches(prediction))
        }) {
            literal = aligned
                && prediction.edits == 0
                && !prediction.repaired_fragment
                && prediction.text == choices[0].text;
            preview::select(&self.decoder.index, prediction, &mut choices, mask);
        }
        let revision = Arc::new(());
        self.revision = Some(revision.clone());
        self.pending = Some(ContextJob {
            capture: self.decoder.index.capture,
            pairs: Vec::new(),
            evidence: Vec::new(),
            anchors,
            protected: protected.unwrap_or(0),
            literal,
            ends,
            added: 0,
            check: None,
            expanded: false,
            revision,
            choices,
            store: self.decoder.index.store.clone(),
            bigram: self.decoder.index.bigram.clone(),
            pinyin: prediction.pinyin.clone(),
            preceding: self.preceding.clone(),
        });
        if self.decoder.index.capture {
            self.snapshot = self.pending.as_ref().and_then(|j| j.snapshot("main"));
        }
    }

    pub fn take_job(&mut self) -> Option<ContextJob> {
        self.pending.take()
    }

    pub(super) fn restore_job(&mut self, job: ContextJob) {
        if self.pending.is_none()
            && self
                .revision
                .as_ref()
                .is_some_and(|r| Arc::ptr_eq(r, &job.revision))
        {
            self.pending = Some(job);
        }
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
        self.snapshot = result.snapshot;
        if let Some(state) = &mut self.advance {
            state.confirmed = result.confirmed;
        }
        p.distilled_homophone &= p.text == result.winner;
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

// 逐音节神经束最多比较 64 个音节。三个字以上的完整词若已有词图
// 支持，不能仅凭末轮的弱证据拆开；语义模型仍能以自身分数胜出。
#[cfg(test)]
fn phrase_mask(words: &[String]) -> u32 {
    let mut mask = 0_u32;
    let mut pos = 0;
    for word in words {
        let len = word.chars().count();
        if pos + len > 32 {
            return 0;
        }
        if len >= 3 {
            mask |= (u32::MAX >> (32 - len)) << pos;
        }
        pos += len;
    }
    mask
}

fn phrase_mask64(words: &[String]) -> u64 {
    segmentation(words).0
}

fn segmentation(words: &[String]) -> (u64, u64) {
    let mut mask = 0_u64;
    let mut ends = 0_u64;
    let mut pos = 0;
    for word in words {
        let len = word.chars().count();
        if len == 0 || pos + len > 64 {
            return (0, 0);
        }
        ends |= 1 << (pos + len - 1);
        if len >= 3 {
            mask |= (u64::MAX >> (64 - len)) << pos;
        }
        pos += len;
    }
    (mask, ends)
}

#[cfg(test)]
fn local_alternative(original: &str, alternative: &str, anchors: u32) -> bool {
    local_alternative64(original, alternative, u64::from(anchors))
}

fn touches_anchored_phrase(original: &str, alternative: &str, anchors: u64) -> bool {
    let mut other = alternative.chars();
    for (pos, a) in original.chars().enumerate() {
        let Some(b) = other.next() else {
            return true;
        };
        if a != b && pos < 64 && (anchors & (1u64 << pos)) != 0 {
            return true;
        }
    }
    other.next().is_some()
}

fn local_alternative64(original: &str, alternative: &str, anchors: u64) -> bool {
    // 比较覆盖的区间，而不是只数变化的字。两端各改一字也可能是两次独立决策。
    if original.len() != alternative.len() {
        return false;
    }
    let mut changed = 0u64;
    let mut other = alternative.chars();
    for (pos, a) in original.chars().enumerate() {
        let Some(b) = other.next() else { return false };
        if a != b {
            if pos >= 64 {
                return false;
            }
            changed |= 1u64 << pos;
        }
    }
    other.next().is_none()
        && changed != 0
        && (changed & anchors) == 0
        && 64 - changed.leading_zeros() - changed.trailing_zeros() <= 3
}

fn restores_long_phrase_inner(
    original: &str,
    words: &[String],
    allow_final_particle: bool,
) -> bool {
    let mut chars = original.chars();
    let mut diff_flags = [false; 64];
    let mut first_diff = [false; 64];
    let mut last_diff = [false; 64];
    let mut lengths = [0usize; 64];
    if words.len() > 64 {
        return false;
    }
    for (i, word) in words.iter().enumerate() {
        let mut differs = false;
        let mut count = 0usize;
        for ch in word.chars() {
            let Some(old) = chars.next() else {
                return false;
            };
            let d = old != ch;
            if count == 0 {
                first_diff[i] = d;
            }
            last_diff[i] = d;
            differs |= d;
            count += 1;
        }
        diff_flags[i] = differs;
        lengths[i] = count;
    }
    if chars.next().is_some() {
        return false;
    }
    let mut changed = false;
    for i in 0..words.len() {
        if !diff_flags[i] {
            continue;
        }
        changed = true;
        let long_self = lengths[i] >= 3;
        let final_particle = allow_final_particle
            && i + 1 == words.len()
            && crate::lattice::decode::is_sentence_final_particle(&words[i]);
        // 紧凑词图的跨界双字词（如 `同学|门斗` vs `同学们|都`、`德政|阳春` vs `的|正阳春`）在三字词紧邻边界处同时改字。
        let cross_boundary_single = !allow_final_particle
            && lengths[i] == 1
            && ((i > 0 && lengths[i - 1] >= 3 && last_diff[i - 1])
                || (i + 1 < words.len() && lengths[i + 1] >= 3 && first_diff[i + 1]));
        if !(long_self || final_particle || cross_boundary_single) {
            return false;
        }
    }
    changed
}

pub(super) fn restores_long_phrase(original: &str, words: &[String]) -> bool {
    restores_long_phrase_inner(original, words, false)
}

// 新词之外的字必须原样保留，不能因一句里出现长词而顺带改掉另一处人名。
fn anchored_change(original: &str, words: &[String]) -> bool {
    restores_long_phrase_inner(original, words, true)
}

pub(super) fn local_rerank(
    index: &super::SentenceIndex,
    cache: &mut super::frost::neural::Sequence,
    p: &super::Prediction,
    rows: &mut [crate::types::WordItem],
) {
    let Some(pack) = index.frost.as_ref() else {
        return;
    };
    if !pack.options.concepts || rows.len() < 2 {
        return;
    }
    let first = &rows[0];
    let valid = |r: &crate::types::WordItem| {
        r.sentence_association
            && r.canonical_pinyin.as_str() == p.pinyin
            && r.corrected_from.is_empty()
            && !r.fuzzy
            && r.fixed_position == 0
            && r.word.len() == p.text.len()
    };
    if !(12..=super::MAX_SENTENCE_BYTES).contains(&p.text.len())
        || !valid(first)
        || index.keep_compact(
            p,
            &first.word,
            &first.canonical_pinyin,
            &first.sentence_words,
        )
    {
        return;
    }
    let anchors = phrase_mask64(&first.sentence_words);
    let mut base = None;
    let mut winner = 0;
    let mut best = 0.2;
    for (i, r) in rows.iter().take(LOCAL_ROWS).enumerate().skip(1) {
        if !valid(r) || !local_alternative64(&first.word, &r.word, anchors) {
            continue;
        }
        let Some(score) = cache.related(pack, &r.word) else {
            continue;
        };
        let start = if let Some(v) = base {
            v
        } else {
            let Some(v) = cache.related(pack, &first.word) else {
                return;
            };
            base = Some(v);
            v
        };
        let Some(delta_grammar) = pack.grammar_delta(&r.word, &first.word) else {
            continue;
        };
        let evidence = 2. * delta_grammar + (score - start);
        let delta = (r.weight as f32 - first.weight as f32) / 1000. + evidence;
        if delta > best && !index.store.excludes_sentence(&r.sentence_words, &r.word) {
            winner = i;
            best = delta;
        }
    }
    rows.swap(0, winner);
}

impl ContextJob {
    pub(super) fn prepare_current(
        &mut self,
        index: Option<&SentenceIndex>,
        deadline: Option<Instant>,
    ) {
        self.prepare(index, true, deadline);
    }

    fn prepare(
        &mut self,
        index: Option<&SentenceIndex>,
        provisional: bool,
        deadline: Option<Instant>,
    ) {
        self.prepare_with_limit(
            index.is_some_and(|i| i.stream),
            provisional,
            index,
            deadline,
        );
    }

    fn prepare_with_limit(
        &mut self,
        stream: bool,
        provisional: bool,
        index: Option<&SentenceIndex>,
        deadline: Option<Instant>,
    ) -> Option<(usize, Candidate)> {
        if !stream {
            self.expand();
            return None;
        }
        self.choices.retain_mut(|c| {
            c.unchecked
                .take()
                .is_none_or(|words| !self.store.excludes_sentence(&words, &c.text))
        });
        let syllables = self.pinyin.split('\'').count();
        if syllables == 3 {
            // 三音节短段不走逐音节束搜索，直接用词典同音展开补齐候选池。
            self.expand_with_limit(6, 3);
            return None;
        }
        // 8 字以内短段在 256 节点前缀树容量内保留完整 LOCAL_ROWS 条词典候选；
        // 长句维持 3 条以避免 5 路预测合批超出 256 节点上限导致整批放弃。
        let limit = if syllables <= 8 { LOCAL_ROWS } else { 3 };
        // 当前句和提前交付的预测都要实际给即时首选打分。保留原始基准和总行数，
        // 仅当首选原本会被截断时借用末位。完整预测在扩展前恢复被借用的行。
        let mut displaced = None;
        if provisional && self.choices.len() > limit {
            if let Some(i) = self.choices.iter().position(|c| c.previewed) {
                if i >= limit {
                    self.choices.swap(limit - 1, i);
                    displaced = Some(i);
                }
            }
        }
        let extra = self.review(index, deadline, limit);
        let displaced = displaced.map(|i| (limit - 1, self.choices.swap_remove(i)));
        self.choices.truncate(limit);
        self.added = extra.len();
        self.choices.extend(extra);
        self.pinyin.clear();
        displaced
    }

    /// 后台补足束搜索中被挤掉的同音词。兼顾不同位置，避免一处多音字吃完名额。
    pub fn expand(&mut self) {
        self.expand_with_limit(10, 4);
    }

    fn expand_with_limit(&mut self, max_add: usize, min_syllables: usize) {
        if self.pinyin.is_empty() || self.choices.is_empty() {
            self.pinyin.clear();
            return;
        }
        self.choices.retain_mut(|c| {
            c.unchecked
                .take()
                .is_none_or(|words| !self.store.excludes_sentence(&words, &c.text))
        });
        if self.choices.is_empty() {
            self.pinyin.clear();
            return;
        }
        let key = std::mem::take(&mut self.pinyin);
        let syllables: Vec<_> = key.split('\'').collect();
        let best = &self.choices[0].text;
        let offsets: Vec<_> = best
            .char_indices()
            .map(|(i, _)| i)
            .chain([best.len()])
            .collect();
        let n = syllables.len();
        if n + 1 != offsets.len() || n < min_syllables {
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
                let span_len = end - start;
                let alias_limit = if span_len == 2 { 8 } else { 5 };
                let aliases =
                    self.store
                        .homophones(&syllables[start..end].join("'"), span_len, alias_limit);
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
        for (delta, text) in options.into_iter().take(max_add) {
            if !self.choices.iter().any(|c| c.text == text) {
                self.choices.push(Candidate {
                    bonus: 0.,
                    text,
                    prior: top - 4. + delta.clamp(-2., 1.),
                    synthetic: false,
                    previewed: false,
                    compact: false,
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

    fn priority_suppressed() -> bool {
        std::env::var("RESPONSAY_NO_SINGLE_KEY_PRIORITY").as_deref() == Ok("1")
    }

    pub(super) fn example_plan(
        data: &super::SentenceIndex,
        boundary: &std::sync::Arc<super::super::advance::Boundary>,
        raw: &str,
    ) -> super::Plan {
        let mut source = super::SentenceSession::contextual(data);
        for b in raw.bytes() {
            assert!(source.push(b, None));
        }
        let p = source.decoder.best().unwrap();
        let job = super::ContextJob {
            capture: true,
            pairs: Vec::new(),
            evidence: Vec::new(),
            anchors: 0,
            protected: 0,
            literal: false,
            ends: 0,
            added: 0,
            check: None,
            expanded: false,
            revision: std::sync::Arc::new(()),
            preceding: std::sync::Arc::from(""),
            choices: vec![super::Candidate {
                bonus: 0.,
                prior: 0.,
                text: p.text.clone(),
                synthetic: false,
                previewed: false,
                compact: false,
                unchecked: None,
            }],
            store: data.store.clone(),
            bigram: data.bigram.clone(),
            pinyin: p.pinyin.clone(),
        };
        super::Plan {
            reading: p.pinyin,
            boundary: std::sync::Arc::clone(boundary),
            original: p.text,
            job,
            preview: None,
            displaced: None,
        }
    }

    #[test]
    fn restoring_a_preview_does_not_overwrite_appended_rows() {
        use super::super::tests::{ahead_session, index};
        let data = index().with_history().with_neural_search().with_streaming();
        let mut session = ahead_session(&data);
        let request = session.request().unwrap();
        let boundary = request.alternatives()[0].1.clone();
        let mut plan = example_plan(&data, &boundary, "woshilai");
        let job = &mut plan.job;
        job.pinyin = "ni'shuo'yao'bu'yao'zai'gei'ta'mai'ge'dan'gao".into();
        let mut row = job.choices[0].clone();
        for text in ["次选", "原末位", "早批"] {
            row.text = text.into();
            row.previewed = text == "早批";
            job.choices.push(row.clone());
        }
        plan.displaced = job.prepare_with_limit(true, true, Some(&data), None);
        assert_eq!(job.choices[2].text, "早批");
        row.text = "新提名".into();
        row.previewed = false;
        job.restore_review(vec![row]);
        plan.restore();
        assert_eq!(plan.job.choices[2].text, "原末位");
        assert_eq!(plan.job.take_review()[0].text, "新提名");
        assert_eq!(plan.job.choices.len(), 3);
    }

    #[test]
    fn mixed_forecasts_publish_finished_prefix_before_work_on_a_displaced_reading() {
        use super::super::tests::{ahead_session, index, PrefixModel};
        use super::SentenceSession;
        let data = index()
            .with_history()
            .with_neural_search()
            .with_streaming()
            .with_pool_trace();
        let mut s = ahead_session(&data);
        let mut request = s.request().unwrap();
        request.deadline = None;
        let boundary = request.alternatives()[0].1.clone();
        let make = |raw: &str| example_plan(&data, &boundary, raw);
        let target = "我试明天来";
        let mut model = PrefixModel { calls: 0, target };
        let mut worker = SentenceSession::contextual(&data);
        let mut plans = [make("laiwoshilai"), make("woshinungyianlai")];
        plans[1].job.choices[0].text = "我市明天来".into();
        let _ = worker
            .beam
            .search(&data, "wo'shi'ming'tian", "", &mut model, || true);
        let mut published = 0;
        let rest = worker.finish_plans(&mut plans, &request, &mut model, |partial| {
            published += 1;
            assert_eq!(partial.len(), 2);
            assert_eq!(partial[0].snapshot.as_ref().unwrap().stage, "prefix");
            assert_eq!(partial[0].winner, target);
            assert_eq!(partial[1].snapshot.as_ref().unwrap().stage, "early");
            s.accept(&request.revision, partial);
            assert!(s.push(b'i', None));
            assert!(s.advanced());
            assert_eq!(s.best().unwrap().text, target);
            assert_eq!(s.best().unwrap().edits, 3);
        });
        assert_eq!(published, 1);
        assert!(rest.is_empty());
    }

    #[test]
    fn rank_budget_keeps_time_for_scoring_at_the_boundary() {
        use super::rank_before_next;
        use std::time::Duration;
        let cost = Duration::from_millis(5);
        assert!(!rank_before_next(Duration::from_micros(7001), cost));
        assert!(rank_before_next(Duration::from_millis(7), cost));
        assert!(rank_before_next(Duration::from_micros(4999), cost));
        assert!(rank_before_next(Duration::ZERO, cost));
    }

    #[test]
    fn hot_forecasts_keep_the_first_complete_single_key_before_the_next_search() {
        use super::super::tests::{ahead_session, index, PrefixModel};
        use super::SentenceSession;
        for (prioritize, typed) in [
            (false, None),
            (true, None),
            (true, Some(b'i')),
            (true, Some(b'o')),
        ] {
            let mut data = index()
                .with_history()
                .with_neural_search()
                .with_streaming()
                .with_pool_trace();
            if prioritize {
                data = data.with_single_key_priority();
            }
            let expected = prioritize && !priority_suppressed();
            let mut s = ahead_session(&data);
            let mut request = s.request().unwrap();
            request.deadline = None;
            let boundary = request.alternatives()[0].1.clone();
            assert_eq!(boundary.ahead, 1);
            let target = "我试明天来";
            let mut model = PrefixModel { calls: 0, target };
            let mut worker = SentenceSession::contextual(&data);
            let mut plans = [
                example_plan(&data, &boundary, "woshinungyianlai"),
                example_plan(&data, &boundary, "woshimingtianwo"),
            ];
            plans[0].job.choices[0].text = "我市明天来".into();
            let _ = worker
                .beam
                .search(&data, "wo'shi'ming'tian", "", &mut model, || true);
            assert!(plans.iter().all(|p| !worker.beam.cold(&p.reading, "", 96)));
            let mut batches = 0;
            let rest = worker.finish_plans(&mut plans, &request, &mut model, |partial| {
                batches += 1;
                assert!(expected);
                assert_eq!(partial.len(), 1);
                assert_eq!(partial[0].winner, target);
                assert!(!partial[0].early);
                assert!(partial[0].expanded);
                s.accept(&request.revision, partial);
                if let Some(key) = typed {
                    assert!(s.push(key, None));
                    assert_eq!(s.advanced(), key == b'i');
                    if key == b'i' {
                        assert_eq!(s.best().unwrap().text, target);
                    }
                    assert!(!request.current());
                }
            });
            assert_eq!(batches, usize::from(expected));
            if typed.is_some() && expected {
                assert!(rest.is_empty());
            } else {
                assert_eq!(rest.len(), 2);
                assert_eq!(rest[0].winner, target);
                assert_eq!(rest[1].reading, plans[1].reading);
                s.accept(&request.revision, rest);
                let key = typed.unwrap_or(b'i');
                assert!(s.push(key, None));
                assert_eq!(s.advanced(), key == b'i');
                if key == b'i' {
                    assert_eq!(s.best().unwrap().text, target);
                }
            }
        }
    }

    #[test]
    fn skipped_preview_preserves_the_complete_batch_and_input_ticket() {
        use super::super::tests::{ahead_session, index, PrefixModel};
        use super::{CandidateScorer, SentenceSession};

        // 未提供隔离预览的后端仍能处理常规推理和整批评分。
        struct SkipPreview(PrefixModel);
        impl CandidateScorer for SkipPreview {
            fn context_length(&self) -> usize {
                self.0.context_length()
            }
            fn log_probabilities(&mut self, context: &str, candidates: &[&str]) -> Vec<f32> {
                self.0.log_probabilities(context, candidates)
            }
        }
        let data = index()
            .with_history()
            .with_neural_search()
            .with_streaming()
            .with_single_key_priority();
        let mut s = ahead_session(&data);
        let mut request = s.request().unwrap();
        request.deadline = None;
        let boundary = request.alternatives()[0].1.clone();
        let mut plans = [
            example_plan(&data, &boundary, "woshinungyianlai"),
            example_plan(&data, &boundary, "woshimingtianwo"),
        ];
        plans[0].job.choices[0].text = "我市明天来".into();
        let target = "我试明天来";
        let mut model = SkipPreview(PrefixModel { calls: 0, target });
        assert!(model.preview_log_probabilities("", &["预览"]).is_empty());
        assert_eq!(model.0.calls, 0);
        let mut worker = SentenceSession::contextual(&data);
        let _ = worker
            .beam
            .search(&data, "wo'shi'ming'tian", "", &mut model, || true);
        assert!(plans.iter().all(|p| !worker.beam.cold(&p.reading, "", 96)));
        let rest = worker.finish_plans(&mut plans, &request, &mut model, |_| {
            panic!("预览被拒绝时不能交付部分结果")
        });
        assert!(request.current());
        assert_eq!(rest.len(), 2);
        assert!(rest.iter().all(|f| !f.early));
        assert_eq!(rest[0].winner, target);
        assert_eq!(rest[1].reading, plans[1].reading);
        s.accept(&request.revision, rest);
        assert!(s.push(b'i', None));
        assert!(s.advanced());
        assert_eq!(s.best().unwrap().text, target);
    }

    #[test]
    fn rejected_batch_does_not_erase_a_published_single_key() {
        use super::super::tests::{ahead_session, index, PrefixModel};
        use super::{CandidateScorer, SentenceSession};
        use std::sync::atomic::{AtomicBool, Ordering};

        struct RejectAfter<'a> {
            published: &'a AtomicBool,
            rejected: bool,
            model: PrefixModel,
        }
        impl CandidateScorer for RejectAfter<'_> {
            fn preview_log_probabilities(
                &mut self,
                context: &str,
                candidates: &[&str],
            ) -> Vec<f32> {
                self.log_probabilities(context, candidates)
            }
            fn context_length(&self) -> usize {
                self.model.context_length()
            }
            fn log_probabilities(&mut self, context: &str, candidates: &[&str]) -> Vec<f32> {
                if self.published.load(Ordering::Relaxed) {
                    self.rejected = true;
                    return Vec::new();
                }
                self.model.log_probabilities(context, candidates)
            }
        }
        let data = index()
            .with_history()
            .with_neural_search()
            .with_streaming()
            .with_single_key_priority();
        let mut s = ahead_session(&data);
        let mut request = s.request().unwrap();
        request.deadline = None;
        let boundary = request.alternatives()[0].1.clone();
        let mut plans = [
            example_plan(&data, &boundary, "woshinungyianlai"),
            example_plan(&data, &boundary, "woshimingtianwo"),
        ];
        plans[0].job.choices[0].text = "我市明天来".into();
        let published = AtomicBool::new(false);
        let target = "我试明天来";
        let mut model = RejectAfter {
            published: &published,
            rejected: false,
            model: PrefixModel { calls: 0, target },
        };
        let mut worker = SentenceSession::contextual(&data);
        let _ = worker
            .beam
            .search(&data, "wo'shi'ming'tian", "", &mut model, || true);
        let rest = worker.finish_plans(&mut plans, &request, &mut model, |partial| {
            assert_eq!(partial.len(), 1);
            assert!(!published.swap(true, Ordering::Relaxed));
            s.accept(&request.revision, partial);
        });
        if priority_suppressed() {
            assert!(!published.load(Ordering::Relaxed));
            assert!(!model.rejected);
            assert_eq!(rest.len(), 2);
            s.accept(&request.revision, rest);
        } else {
            assert!(model.rejected);
            assert!(rest.is_empty());
        }
        assert!(s.push(b'i', None));
        assert!(s.advanced());
        assert_eq!(s.best().unwrap().text, target);
    }

    #[test]
    fn tight_budget_delivers_the_first_key_then_marks_unfinished_plans_as_early() {
        use super::super::tests::{ahead_session, index, PrefixModel};
        use super::{Duration, Instant, SentenceSession};
        let data = index()
            .with_history()
            .with_neural_search()
            .with_streaming()
            .with_single_key_priority()
            .with_pool_trace();
        let mut s = ahead_session(&data);
        let mut request = s.request().unwrap();
        // 不依赖墙钟竞速。人为令下一次搜索超出预算，保留真实的票据和评分。
        request.deadline = Some(Instant::now() + Duration::from_secs(60));
        let boundary = request.alternatives()[0].1.clone();
        let mut plans = [
            example_plan(&data, &boundary, "woshinungyianlai"),
            example_plan(&data, &boundary, "woshimingtianwo"),
            example_plan(&data, &boundary, "laiwoshilai"),
        ];
        let target = "我试明天来";
        plans[0].job.choices[0].text = "我市明天来".into();
        let mut worker = SentenceSession::contextual(&data);
        let mut model = PrefixModel { calls: 0, target };
        let _ = worker
            .beam
            .search(&data, "wo'shi'ming'tian", "", &mut model, || true);
        let off = priority_suppressed();
        let mut batches = 0;
        let rest = worker.finish_with_budget(
            &mut plans,
            &request,
            &mut model,
            |partial| {
                batches += 1;
                assert_eq!(partial.len(), if off { 3 } else { 1 });
                assert_eq!(partial[0].winner, target);
                assert!(!partial[0].early);
                assert!(partial[0].expanded);
            },
            |remaining, _| {
                assert!(!off);
                assert!(remaining > Duration::ZERO);
                true
            },
        );
        assert_eq!(batches, 1);
        assert_eq!(rest.len(), 3);
        assert_eq!(rest[0].winner, target);
        assert!(!rest[0].early);
        assert!(rest[0].expanded);
        for f in &rest[1..] {
            assert_eq!(f.early, !off);
            if !off {
                assert!(!f.expanded);
                assert!(f.confirmed.is_none());
            }
        }
        s.set_context("不同上文");
        s.accept(&request.revision, rest);
        assert!(s.push(b'i', None));
        assert!(!s.advanced());
    }

    #[test]
    fn first_single_key_uses_the_whole_batch_context_but_scores_only_its_candidates() {
        use super::super::tests::{ahead_session, index};
        use super::{CandidateScorer, SentenceSession};
        struct CheckWindow(Vec<(String, usize)>);
        impl CandidateScorer for CheckWindow {
            fn preview_log_probabilities(
                &mut self,
                context: &str,
                candidates: &[&str],
            ) -> Vec<f32> {
                self.log_probabilities(context, candidates)
            }
            fn context_length(&self) -> usize {
                80
            }
            fn log_probabilities(&mut self, context: &str, candidates: &[&str]) -> Vec<f32> {
                self.0.push((context.to_owned(), candidates.len()));
                vec![0.; candidates.len()]
            }
        }

        let data = index()
            .with_history()
            .with_streaming()
            .with_single_key_priority();
        let mut s = ahead_session(&data);
        let mut request = s.request().unwrap();
        request.deadline = None;
        request.preceding = format!("{}{}", "上".repeat(16), "文".repeat(48)).into();
        let boundary = request.alternatives()[0].1.clone();
        let mut plans = [
            example_plan(&data, &boundary, "woshinungyianlai"),
            example_plan(&data, &boundary, "woshimingtianwo"),
        ];
        // 第一条单独评分能放入全部上文。第二条恰好跨过截断界线。
        plans[1].job.choices[0].text = "长".repeat(16);
        let mut model = CheckWindow(Vec::new());
        let (first, rest) = plans.split_at(1);
        let one = SentenceSession::rank_group(first, &request, &mut model, 1, rest);
        let all = SentenceSession::rank(&plans, &request, &mut model, 1);
        assert_eq!(one.len(), 1);
        assert_eq!(all.len(), 2);
        assert!(!all[0].early);
        assert!(all[1].early);
        assert!(all[1].confirmed.is_none());
        assert_eq!(model.0, [("文".repeat(48), 1), ("文".repeat(48), 2)]);
    }

    #[test]
    fn priority_preserves_the_existing_cold_and_mixed_batches() {
        use super::super::tests::{ahead_session, index, PrefixModel};
        use super::SentenceSession;
        let data = index()
            .with_history()
            .with_neural_search()
            .with_streaming()
            .with_single_key_priority()
            .with_pool_trace();
        for warm in [false, true] {
            let mut s = ahead_session(&data);
            let mut request = s.request().unwrap();
            request.deadline = None;
            let boundary = request.alternatives()[0].1.clone();
            let mut plans = [
                example_plan(&data, &boundary, "woshinungyianlai"),
                example_plan(&data, &boundary, "laiwoshilai"),
            ];
            let mut worker = SentenceSession::contextual(&data);
            let mut model = PrefixModel {
                calls: 0,
                target: "我试明天来",
            };
            if warm {
                let _ = worker
                    .beam
                    .search(&data, "wo'shi'ming'tian", "", &mut model, || true);
            }
            let mut batches = 0;
            let rest = worker.finish_plans(&mut plans, &request, &mut model, |partial| {
                batches += 1;
                assert_eq!(partial.len(), 2);
                assert_eq!(partial[0].early, !warm);
                assert!(partial[1].early);
            });
            assert_eq!(batches, 1);
            assert_eq!(rest.len(), 2);
            assert!(rest.iter().all(|p| !p.early));
        }
    }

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
            capture: false,
            pairs: Vec::new(),
            evidence: Vec::new(),
            anchors: 0,
            protected: 0,
            literal: false,
            ends: 0,
            added: 0,
            check: None,
            expanded: false,
            revision: Arc::new(()),
            choices: vec![Candidate {
                bonus: 0.,
                text: "我闲在来".into(),
                prior: 0.,
                synthetic: false,
                previewed: false,
                compact: false,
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
            synthetic: false,
            previewed: false,
            compact: false,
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
    fn weak_bonus_is_local_and_respects_word_boundaries() {
        use super::{local_alternative, phrase_mask};
        let mask = phrase_mask(&["我在".into(), "研究".into(), "大陆法系".into()]);
        assert!(!local_alternative(
            "我在研究大陆法系",
            "我在研究大陆发喜",
            mask
        ));
        assert!(local_alternative(
            "我再研究大陆法系",
            "我在研究大陆法系",
            mask
        ));
        assert!(!local_alternative("李明去图书官", "黎明去图书馆", 0));
        assert!(local_alternative("李明去图书官", "李明去图书馆", 0));
        assert!(!local_alternative("李明", "李明", 0));
        assert_eq!(phrase_mask(&["甲".repeat(32)]), u32::MAX);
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
            repaired_fragment: false,
            distilled_homophone: false,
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
