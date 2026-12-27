//! 仅用于整句实验的低内存打分器，参数、特殊符号、运算顺序对应钉住的
//! chinese-ime-lm 的 lm_step.ort。键盘不建通用图会话，也不复制矩阵。
//! 整句主线程不等待此打分器。模型不可用或候选超出上限时放弃当批语义分。
mod linear;
mod network;
mod weights;

use msime_engine::ordering::{CandidateScorer, SentenceScorer};
use std::{
    collections::{HashMap, HashSet},
    io,
    path::Path,
    sync::{Arc, Mutex, MutexGuard, PoisonError},
};

const D: usize = 256;
const LAYERS: usize = 6;
const MAX_NODES: usize = 256;
const MAX_POSITIONS: usize = 256;
const MAX_WORDS: usize = 256;
const CONTEXT: usize = 64;
const TABLE_SLOTS: usize = 512;
type Row = [f32; D];

/// 定长零堆分配前缀树（`MAX_NODES == 256`）：以 `(parent, token)` 开放寻址表与 256 位祖先掩码
/// 替代 `HashMap<Vec<u32>, usize>` 和 `Vec<bool>` 可见性矩阵，节点编号及压缩保留顺序与 `PrefixCache` 逐项一致。
struct SlimTree {
    context: usize,
    len: usize,
    tokens: [u32; MAX_NODES],
    parents: [u16; MAX_NODES],
    positions: [u16; MAX_NODES],
    vis: [[u64; 4]; MAX_NODES],
    table_keys: [u64; TABLE_SLOTS],
    table_vals: [u16; TABLE_SLOTS],
}

impl Default for SlimTree {
    fn default() -> Self {
        Self {
            context: 0,
            len: 0,
            tokens: [0; MAX_NODES],
            parents: [u16::MAX; MAX_NODES],
            positions: [0; MAX_NODES],
            vis: [[0; 4]; MAX_NODES],
            table_keys: [0; TABLE_SLOTS],
            table_vals: [0; TABLE_SLOTS],
        }
    }
}

#[derive(Clone, Copy)]
struct CandSpan {
    start: u32,
    len: u16,
    shared: u16,
    unknown: u16,
}

impl SlimTree {
    #[inline]
    fn len(&self) -> usize {
        self.len
    }

    #[inline]
    fn is_empty(&self) -> bool {
        self.len == 0
    }

    fn clear(&mut self) {
        self.context = 0;
        self.len = 0;
        self.table_keys.fill(0);
    }

    #[inline]
    fn edge_key(parent: u16, token: u32) -> u64 {
        ((u64::from(parent) + 1) << 32) | u64::from(token)
    }

    #[inline]
    fn slot_hash(key: u64) -> usize {
        (key.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 55) as usize
    }

    #[inline]
    fn lookup_child(&self, parent: u16, token: u32) -> Option<u16> {
        let key = Self::edge_key(parent, token);
        let mut slot = Self::slot_hash(key) & (TABLE_SLOTS - 1);
        loop {
            let k = self.table_keys[slot];
            if k == key {
                return Some(self.table_vals[slot]);
            }
            if k == 0 {
                return None;
            }
            slot = (slot + 1) & (TABLE_SLOTS - 1);
        }
    }

    #[inline]
    fn insert_child(&mut self, parent: u16, token: u32, node: u16) {
        let key = Self::edge_key(parent, token);
        let mut slot = Self::slot_hash(key) & (TABLE_SLOTS - 1);
        while self.table_keys[slot] != 0 {
            slot = (slot + 1) & (TABLE_SLOTS - 1);
        }
        self.table_keys[slot] = key;
        self.table_vals[slot] = node;
    }

    fn rebuild_table(&mut self) {
        self.table_keys.fill(0);
        for node in self.context..self.len {
            self.insert_child(self.parents[node], self.tokens[node], node as u16);
        }
    }

    fn encode_context(&mut self, context: &[u32]) {
        assert!(!context.is_empty() && context.len() <= MAX_NODES);
        self.clear();
        let n = context.len();
        self.context = n;
        self.len = n;
        let mut mask = [0u64; 4];
        for (i, &tok) in context.iter().enumerate() {
            mask[i >> 6] |= 1u64 << (i & 63);
            self.tokens[i] = tok;
            self.parents[i] = if i == 0 { u16::MAX } else { (i - 1) as u16 };
            self.positions[i] = i as u16;
            self.vis[i] = mask;
        }
    }

    fn plan_keystroke(
        &mut self,
        flat_tokens: &[u32],
        spans: &[CandSpan],
        limit: usize,
        pred_steps: &mut Vec<u16>,
        pred_tokens: &mut Vec<u32>,
    ) -> Option<usize> {
        debug_assert!(self.context > 0);
        let before = self.len;
        pred_steps.clear();
        pred_tokens.clear();
        let root = (self.context - 1) as u16;
        let mut prev_nodes = [0u16; MAX_POSITIONS];
        let mut prev_prefix_len = 0usize;
        for span in spans {
            let body = &flat_tokens[span.start as usize..span.start as usize + span.len as usize];
            let prefix_len = body.len() - 1;
            let reuse = (span.shared as usize).min(prefix_len).min(prev_prefix_len);
            let mut cur = if reuse == 0 {
                root
            } else {
                prev_nodes[reuse - 1]
            };
            for (offset, &tok) in body[reuse..prefix_len].iter().enumerate() {
                let depth = reuse + offset;
                if let Some(next) = self.lookup_child(cur, tok) {
                    cur = next;
                } else {
                    if self.len >= limit {
                        self.len = before;
                        self.rebuild_table();
                        return None;
                    }
                    let node = self.len;
                    let mut mask = self.vis[cur as usize];
                    mask[node >> 6] |= 1u64 << (node & 63);
                    self.tokens[node] = tok;
                    self.parents[node] = cur;
                    self.positions[node] = (self.context + depth) as u16;
                    self.vis[node] = mask;
                    self.insert_child(cur, tok, node as u16);
                    self.len += 1;
                    cur = node as u16;
                }
                prev_nodes[depth] = cur;
            }
            prev_prefix_len = prefix_len;
            pred_steps.push(cur);
            pred_tokens.push(body[prefix_len]);
        }
        Some(before)
    }

    fn compact(&mut self, flat_tokens: &[u32], spans: &[CandSpan], target: usize) -> Vec<usize> {
        let mut live = [false; MAX_NODES];
        live[..self.context].fill(true);
        let mut retained_count = self.context;
        let mark_ancestors =
            |mut node: usize, live: &mut [bool; MAX_NODES], parents: &[u16; MAX_NODES]| -> usize {
                let mut added = 0;
                while !live[node] {
                    live[node] = true;
                    added += 1;
                    node = parents[node] as usize;
                }
                added
            };
        let root = (self.context - 1) as u16;
        for span in spans {
            let body = &flat_tokens[span.start as usize..span.start as usize + span.len as usize];
            let mut cur = root;
            for &tok in &body[..body.len().saturating_sub(1)] {
                if let Some(next) = self.lookup_child(cur, tok) {
                    cur = next;
                } else {
                    break;
                }
            }
            retained_count += mark_ancestors(cur as usize, &mut live, &self.parents);
        }
        for node in (self.context..self.len).rev() {
            if retained_count >= target {
                break;
            }
            retained_count += mark_ancestors(node, &mut live, &self.parents);
        }
        let mut retained = Vec::with_capacity(retained_count);
        let mut remap = [0u16; MAX_NODES];
        for (old, &is_live) in live[..self.len].iter().enumerate() {
            if is_live {
                let dst = retained.len();
                remap[old] = dst as u16;
                if dst != old {
                    self.tokens[dst] = self.tokens[old];
                    self.parents[dst] = remap[self.parents[old] as usize];
                    self.positions[dst] = self.positions[old];
                }
                let mut mask = if dst == 0 {
                    [0u64; 4]
                } else {
                    self.vis[self.parents[dst] as usize]
                };
                mask[dst >> 6] |= 1u64 << (dst & 63);
                self.vis[dst] = mask;
                retained.push(old);
            }
        }
        self.len = retained.len();
        self.rebuild_table();
        retained
    }
}

pub struct MappedScorer {
    model: weights::Model,
    network: network::Network,
    prefixes: SlimTree,
    sums: [f32; MAX_NODES],
    context: Vec<u32>,
    history_buf: Vec<u32>,
    flat_tokens: Vec<u32>,
    spans: Vec<CandSpan>,
    pred_steps: Vec<u16>,
    pred_tokens: Vec<u32>,
    limit: usize,
    within_keystroke_budget: bool,
    sentence_pool_size: usize,
    pub diagnostics: bool,
    pub compact: bool,
    calls: usize,
    rejected: usize,
    resets: usize,
    max_batch: usize,
    max_tokens: usize,
    max_nodes: usize,
}

impl Drop for MappedScorer {
    fn drop(&mut self) {
        if self.diagnostics {
            eprintln!(
                "weights calls={} rejected={} resets={} max_batch={} max_tokens={} max_nodes={}",
                self.calls,
                self.rejected,
                self.resets,
                self.max_batch,
                self.max_tokens,
                self.max_nodes
            );
        }
    }
}

impl MappedScorer {
    /// 文件来自只读应用包。重建只按身处同一会话的候选前缀计数，硬上限另行检查。
    pub fn open(path: &Path, prefix_limit: usize) -> io::Result<Self> {
        Self::open_with_storage(path, prefix_limit, false)
    }

    pub fn open_with_storage(path: &Path, prefix_limit: usize, bf16: bool) -> io::Result<Self> {
        let limit = prefix_limit.clamp(CONTEXT + 1, MAX_NODES);
        Ok(Self {
            model: weights::Model::open(path)?,
            network: network::Network::new(bf16)?,
            prefixes: SlimTree::default(),
            sums: [0.; MAX_NODES],
            context: Vec::new(),
            history_buf: Vec::with_capacity(CONTEXT + 1),
            flat_tokens: Vec::with_capacity(512),
            spans: Vec::with_capacity(32),
            pred_steps: Vec::with_capacity(32),
            pred_tokens: Vec::with_capacity(32),
            limit,
            within_keystroke_budget: false,
            sentence_pool_size: msime_engine::ordering::SENTENCE_POOL,
            diagnostics: false,
            compact: limit < MAX_NODES,
            calls: 0,
            rejected: 0,
            resets: 0,
            max_batch: 0,
            max_tokens: 0,
            max_nodes: 0,
        })
    }

    pub fn context_tail(&self, context: &str) -> String {
        let mut tail: Vec<char> = context.chars().rev().take(CONTEXT).collect();
        tail.reverse();
        tail.into_iter().collect()
    }

    pub fn prime_context(&mut self, context: &str) {
        self.history_buf.clear();
        self.history_buf.push(2);
        self.history_buf.extend(
            context
                .chars()
                .rev()
                .take(CONTEXT)
                .map(|c| self.model.id(c)),
        );
        self.history_buf[1..].reverse();
        if self.context == self.history_buf && !self.prefixes.is_empty() {
            return;
        }
        self.prefixes.encode_context(&self.history_buf);
        let ctx_len = self.prefixes.context;
        self.resets += 1;
        self.network.reset();
        self.network.extend_slim(
            &self.model,
            &self.prefixes.tokens[..ctx_len],
            &self.prefixes.positions[..ctx_len],
            &self.prefixes.vis[..ctx_len],
            ctx_len,
        );
        self.context.clear();
        self.context.extend_from_slice(&self.history_buf);
        self.sums.fill(0.);
    }

    pub fn calibrate(&mut self) -> f64 {
        let ids = self.model.sample_chars(64);
        if ids.len() < 64 {
            return f64::INFINITY;
        }
        let context: String = ids[..32].iter().collect();
        let mut times = Vec::with_capacity(3);
        for run in 0..4 {
            let page: Vec<String> = (0..9)
                .map(|c| {
                    let head = ids[32 + run];
                    let rest = (0..5).map(|t| ids[36 + (c * 3 + t + run * 7) % 28]);
                    std::iter::once(head).chain(rest).collect()
                })
                .collect();
            let texts: Vec<&str> = page.iter().map(String::as_str).collect();
            let _ = self.log_probabilities(&context, &texts[..1]);
            let started = std::time::Instant::now();
            let scored = self.log_probabilities(&context, &texts);
            let elapsed = started.elapsed().as_secs_f64() * 1000.0;
            if scored.len() != texts.len() {
                return f64::INFINITY;
            }
            if run > 0 {
                times.push(elapsed);
            }
            self.forget();
        }
        times.sort_by(f64::total_cmp);
        times[times.len() / 2]
    }

    pub fn accept_calibration(&mut self, measured_ms: f64, budget_ms: f64) {
        self.within_keystroke_budget = measured_ms <= budget_ms;
    }

    pub fn set_sentence_pool(&mut self, pool: usize) {
        self.sentence_pool_size = pool;
    }

    fn forget(&mut self) {
        self.context.clear();
        self.prefixes.clear();
        self.network.reset();
        self.sums.fill(0.);
    }

    fn score(&mut self, context: &str, texts: &[&str], preview: bool) -> Option<Vec<f32>> {
        const LN_20000: f64 = 9.903_487_552_536_127;
        self.calls += 1;
        self.max_batch = self.max_batch.max(texts.len());
        if texts.is_empty() || texts.len() > MAX_WORDS {
            return None;
        }
        self.history_buf.clear();
        self.history_buf.push(2);
        self.history_buf.extend(
            context
                .chars()
                .rev()
                .take(CONTEXT)
                .map(|c| self.model.id(c)),
        );
        self.history_buf[1..].reverse();
        let history_len = self.history_buf.len();

        self.flat_tokens.clear();
        self.spans.clear();
        let mut prev_text = "";
        let mut prev_byte_ends = [0u16; MAX_POSITIONS];
        let mut prev_unknown_acc = [0u16; MAX_POSITIONS + 1];
        let mut prev_char_len = 0usize;
        for &text in texts {
            let start = self.flat_tokens.len() as u32;
            let mut shared_chars = 0usize;
            if !prev_text.is_empty() && prev_char_len > 0 {
                let common_b = prev_text
                    .as_bytes()
                    .iter()
                    .zip(text.as_bytes())
                    .take_while(|(a, b)| a == b)
                    .count();
                if common_b > 0 {
                    // 二分找到落在共同 UTF-8 字节前缀内的完整字符数。
                    shared_chars = prev_byte_ends[..prev_char_len]
                        .partition_point(|&end| (end as usize) <= common_b);
                }
            }
            let mut unknown = prev_unknown_acc[shared_chars];
            let reused_byte_len = if shared_chars == 0 {
                0
            } else {
                prev_byte_ends[shared_chars - 1] as usize
            };
            if shared_chars > 0 {
                let prev_span = self.spans[self.spans.len() - 1];
                let src_start = prev_span.start as usize;
                self.flat_tokens
                    .extend_from_within(src_start..src_start + shared_chars);
            }
            let mut char_idx = shared_chars;
            let mut byte_cursor = reused_byte_len;
            for c in text[reused_byte_len..].chars() {
                if char_idx >= MAX_POSITIONS {
                    break;
                }
                let id = self.model.id(c);
                if id == 1 {
                    unknown += 1;
                }
                byte_cursor += c.len_utf8();
                if byte_cursor <= u16::MAX as usize {
                    prev_byte_ends[char_idx] = byte_cursor as u16;
                } else {
                    prev_byte_ends[char_idx] = u16::MAX;
                }
                prev_unknown_acc[char_idx + 1] = unknown;
                self.flat_tokens.push(id);
                char_idx += 1;
            }
            let body_len = char_idx;
            if body_len == 0
                || history_len + body_len > MAX_POSITIONS
                || self.flat_tokens.len() > 8192
            {
                return None;
            }
            prev_text = text;
            prev_char_len = body_len;
            self.spans.push(CandSpan {
                start,
                len: body_len as u16,
                shared: shared_chars as u16,
                unknown,
            });
        }
        self.max_tokens = self.max_tokens.max(self.flat_tokens.len());

        // 单次请求的总节点数有硬上限。先规划，确认能容纳整个批次后才运行模型。
        // 跨过容量线最多整理一次、重建一次，绝不拆批比较不同动态量化尺度下的分数。
        let same = self.context == self.history_buf && !self.prefixes.is_empty();
        let reused = same && (self.compact || self.prefixes.len() <= self.limit);
        // 预览只能借用当前前缀并向尾部追加。重编码和压缩会改写原节点。
        if preview && !reused {
            return None;
        }
        let mut need_context_encode = !reused;
        if need_context_encode {
            self.prefixes.encode_context(&self.history_buf);
        }
        let high = if reused && self.compact {
            self.limit
        } else {
            MAX_NODES
        };
        let mut before = self.prefixes.plan_keystroke(
            &self.flat_tokens,
            &self.spans,
            high,
            &mut self.pred_steps,
            &mut self.pred_tokens,
        );
        if preview && before.is_none() {
            // plan_keystroke 在超限时已恢复长度和查找表。
            return None;
        }
        if reused && self.compact && before.is_none() {
            let retained =
                self.prefixes
                    .compact(&self.flat_tokens, &self.spans, self.limit - CONTEXT);
            self.network.compact(&retained);
            for (dst, &src) in retained.iter().enumerate() {
                self.sums[dst] = self.sums[src];
            }
            self.sums[retained.len()..].fill(0.);
            before = self.prefixes.plan_keystroke(
                &self.flat_tokens,
                &self.spans,
                MAX_NODES,
                &mut self.pred_steps,
                &mut self.pred_tokens,
            );
        }
        if reused && before.is_none() {
            need_context_encode = true;
            self.prefixes.encode_context(&self.history_buf);
            before = self.prefixes.plan_keystroke(
                &self.flat_tokens,
                &self.spans,
                MAX_NODES,
                &mut self.pred_steps,
                &mut self.pred_tokens,
            );
        }
        let fresh_start = before?;
        let seen = self.prefixes.len();
        if need_context_encode {
            let ctx_len = self.prefixes.context;
            self.resets += 1;
            self.network.reset();
            self.network.extend_slim(
                &self.model,
                &self.prefixes.tokens[..ctx_len],
                &self.prefixes.positions[..ctx_len],
                &self.prefixes.vis[..ctx_len],
                ctx_len,
            );
            self.context.clear();
            self.context.extend_from_slice(&self.history_buf);
            self.sums.fill(0.);
        }
        let fresh_count = seen - fresh_start;
        self.max_nodes = self.max_nodes.max(fresh_count);
        if fresh_count > 0 {
            self.network.extend_slim(
                &self.model,
                &self.prefixes.tokens[fresh_start..seen],
                &self.prefixes.positions[fresh_start..seen],
                &self.prefixes.vis[fresh_start..seen],
                seen,
            );
            for node in fresh_start..seen {
                let parent = self.prefixes.parents[node] as usize;
                let token = self.prefixes.tokens[node];
                self.sums[node] =
                    self.sums[parent] + self.network.predict(&self.model, parent, token);
            }
        }
        let mut scores = Vec::with_capacity(texts.len());
        for ((&step_id, &token), span) in self
            .pred_steps
            .iter()
            .zip(&self.pred_tokens)
            .zip(&self.spans)
        {
            let id = step_id as usize;
            let sum = self.sums[id] + self.network.predict(&self.model, id, token);
            let len_f = span.len as f64;
            let penalty = (span.unknown as f64 * LN_20000 / len_f) as f32;
            let score = sum / (span.len as f32) - penalty;
            if !score.is_finite() {
                return None;
            }
            scores.push(score);
        }
        Some(scores)
    }
}

impl CandidateScorer for MappedScorer {
    fn preview_log_probabilities(&mut self, context: &str, candidates: &[&str]) -> Vec<f32> {
        let before = self.prefixes.len();
        let scores = self.score(context, candidates, true);
        // 量化尺度随新增节点所在的批次变化。即使评分无效也要撤回临时节点，
        // 使后续扩展和整批仍从同一前缀出发。无需复制原有的模型缓存。
        if self.prefixes.len() != before {
            self.prefixes.len = before;
            self.prefixes.rebuild_table();
            self.network.truncate(before);
        }
        scores.unwrap_or_default()
    }

    fn context_changed(&mut self, _: &str) {
        self.forget();
    }
    fn context_length(&self) -> usize {
        CONTEXT + 16
    }
    fn scores_prediction_pool_within_keystroke_budget(&self) -> bool {
        self.within_keystroke_budget
    }
    fn static_evidence_weight(&self) -> f64 {
        0.3
    }
    fn supersedes_settled_rerank(&self) -> bool {
        true
    }
    fn sentence_pool(&self) -> usize {
        self.sentence_pool_size
    }
    fn log_probabilities(&mut self, context: &str, candidates: &[&str]) -> Vec<f32> {
        if candidates.is_empty() || candidates.iter().any(|c| c.is_empty()) {
            return Vec::new();
        }
        self.score(context, candidates, false).unwrap_or_else(|| {
            self.rejected += 1;
            self.forget();
            Vec::new()
        })
    }
}

const SCORE_MEMO_LIMIT: usize = 8192;

#[derive(Default)]
struct ScoreMemo {
    context: String,
    by_text: HashMap<String, f32>,
}

fn lock_unpoisoned<T>(value: &Mutex<T>) -> MutexGuard<'_, T> {
    value.lock().unwrap_or_else(PoisonError::into_inner)
}

fn memoized_mapped(
    scorer: &Mutex<MappedScorer>,
    memo: &Mutex<ScoreMemo>,
    context: &str,
    candidates: &[&str],
) -> Vec<f32> {
    if candidates.is_empty() || candidates.iter().any(|c| c.is_empty()) {
        return Vec::new();
    }
    let mut memo = lock_unpoisoned(memo);
    let mut scorer = lock_unpoisoned(scorer);
    let tail = scorer.context_tail(context);
    if memo.context != tail || memo.by_text.len() > SCORE_MEMO_LIMIT {
        memo.context = tail;
        memo.by_text.clear();
    }
    let missing: Vec<&str> = {
        let mut seen = HashSet::new();
        candidates
            .iter()
            .copied()
            .filter(|text| !memo.by_text.contains_key(*text) && seen.insert(*text))
            .collect()
    };
    if !missing.is_empty() {
        let scores = scorer.log_probabilities(context, &missing);
        if scores.len() != missing.len() {
            return Vec::new();
        }
        for (text, score) in missing.into_iter().zip(scores) {
            memo.by_text.insert(text.to_owned(), score);
        }
    }
    candidates.iter().map(|text| memo.by_text[*text]).collect()
}

struct SharedMappedSentenceScorer {
    scorer: Arc<Mutex<MappedScorer>>,
    memo: Arc<Mutex<ScoreMemo>>,
}

impl SentenceScorer for SharedMappedSentenceScorer {
    fn log_probabilities(&self, context: &str, candidates: &[&str]) -> Vec<f32> {
        memoized_mapped(&self.scorer, &self.memo, context, candidates)
    }
}

fn spawn_mapped_primer(
    scorer: Arc<Mutex<MappedScorer>>,
) -> Option<std::sync::mpsc::Sender<String>> {
    let (sender, receiver) = std::sync::mpsc::channel::<String>();
    std::thread::Builder::new()
        .name("msime-mapped-context".into())
        .spawn(move || {
            while let Ok(mut context) = receiver.recv() {
                while let Ok(newer) = receiver.try_recv() {
                    context = newer;
                }
                lock_unpoisoned(&scorer).prime_context(&context);
            }
        })
        .ok()?;
    Some(sender)
}

/// 纯 Rust + 只读 mmap 的会话共享打分器，替代 `SharedOnnxScorer`，完全不依赖 ONNX Runtime。
pub struct SharedMappedScorer {
    scorer: Arc<Mutex<MappedScorer>>,
    memo: Arc<Mutex<ScoreMemo>>,
    sentence: Arc<dyn SentenceScorer>,
    primer: Option<std::sync::mpsc::Sender<String>>,
}

impl SharedMappedScorer {
    pub fn new(scorer: Arc<Mutex<MappedScorer>>) -> Self {
        let memo = Arc::new(Mutex::new(ScoreMemo::default()));
        Self {
            sentence: Arc::new(SharedMappedSentenceScorer {
                scorer: Arc::clone(&scorer),
                memo: Arc::clone(&memo),
            }),
            scorer,
            memo,
            primer: None,
        }
    }

    fn lock(&self) -> MutexGuard<'_, MappedScorer> {
        lock_unpoisoned(&self.scorer)
    }
}

impl CandidateScorer for SharedMappedScorer {
    fn context_length(&self) -> usize {
        self.lock().context_length()
    }

    fn scores_prediction_pool_within_keystroke_budget(&self) -> bool {
        self.lock().scores_prediction_pool_within_keystroke_budget()
    }

    fn log_probabilities(&mut self, context: &str, candidates: &[&str]) -> Vec<f32> {
        memoized_mapped(&self.scorer, &self.memo, context, candidates)
    }

    fn sentence_pool(&self) -> usize {
        self.lock().sentence_pool()
    }

    fn static_evidence_weight(&self) -> f64 {
        self.lock().static_evidence_weight()
    }

    fn supersedes_settled_rerank(&self) -> bool {
        self.lock().supersedes_settled_rerank()
    }

    fn sentence_scorer(&self) -> Option<Arc<dyn SentenceScorer>> {
        Some(Arc::clone(&self.sentence))
    }

    fn context_changed(&mut self, context: &str) {
        if self.primer.is_none() {
            self.primer = spawn_mapped_primer(Arc::clone(&self.scorer));
        }
        let sent = self
            .primer
            .as_ref()
            .is_some_and(|primer| primer.send(context.to_owned()).is_ok());
        if !sent {
            self.primer = None;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[cfg(feature = "runtime")]
    use crate::OnnxScorer;
    use std::{env, fs, path::PathBuf};

    #[test]
    #[ignore = "需要本机 MAPPED_WEIGHTS"]
    fn preview_preserves_the_next_full_batch() {
        let path = PathBuf::from(env::var_os("MAPPED_WEIGHTS").unwrap());
        let preview = ["今晚出来吃饭吗", "今晚出来吃番茄"];
        let full = [
            "今晚出来吃饭吗",
            "今晚出来吃番茄",
            "今年的天气真好",
            "朋友都到了",
        ];
        let bits = |scores: Vec<f32>| scores.into_iter().map(f32::to_bits).collect::<Vec<_>>();
        for bf16 in [false, true] {
            for compact in [false, true] {
                let open = || {
                    let mut s = MappedScorer::open_with_storage(&path, 192, bf16).unwrap();
                    s.compact = compact;
                    s
                };
                let mut expected = open();
                let mut actual = open();
                assert!(actual.preview_log_probabilities("", &preview).is_empty());
                for model in [&mut expected, &mut actual] {
                    model.prime_context("你好");
                }
                assert!(actual
                    .preview_log_probabilities("换了上文", &preview)
                    .is_empty());
                let first = actual.preview_log_probabilities("你好", &preview);
                assert_eq!(first.len(), preview.len());
                assert_eq!(
                    bits(first),
                    bits(actual.preview_log_probabilities("你好", &preview))
                );
                let control = expected.log_probabilities("你好", &full);
                assert_eq!(control.len(), full.len());
                assert_eq!(bits(control), bits(actual.log_probabilities("你好", &full)));
                // 正式 192 节点上限。禁用压缩时，本次仍可追加到物理上限。
                let long = "好".repeat(CONTEXT);
                let seed = "你".repeat(124);
                for model in [&mut expected, &mut actual] {
                    model.prime_context(&long);
                    assert_eq!(model.log_probabilities(&long, &[&seed]).len(), 1);
                }
                let before = actual.prefixes.len();
                assert_eq!(before, 188);
                let resets = actual.resets;
                let cap = if compact { 192 } else { MAX_NODES };
                // 先填到上限再多一个节点，验证部分追加后回滚，且原前缀仍可复用。
                let fits = "我".repeat(cap - before + 1);
                let overflow = format!("{fits}我");
                assert_eq!(actual.preview_log_probabilities(&long, &[&fits]).len(), 1);
                assert_eq!(actual.prefixes.len(), before);
                assert!(actual
                    .preview_log_probabilities(&long, &[&overflow])
                    .is_empty());
                assert_eq!(actual.resets, resets);
                assert_eq!(actual.prefixes.len(), before);
                assert_eq!(
                    bits(actual.preview_log_probabilities(&long, &[&seed])),
                    bits(expected.log_probabilities(&long, &[&seed]))
                );
                for (text, pool) in [(long.as_str(), &full[..]), ("另一段", &preview[..])] {
                    let control = expected.log_probabilities(text, pool);
                    assert_eq!(control.len(), pool.len());
                    assert_eq!(bits(control), bits(actual.log_probabilities(text, pool)));
                }
            }
        }
    }

    #[test]
    #[ignore = "需要本机 MAPPED_WEIGHTS"]
    fn moving_rows_preserves_exact_scores_in_both_storage_formats() {
        let packed = PathBuf::from(env::var_os("MAPPED_WEIGHTS").unwrap());
        let noise: Vec<_> = "一二三四五六七八九十"
            .chars()
            .map(|c| format!("{c}个开会之前需要准备的材料"))
            .collect();
        let mut warm: Vec<_> = noise.iter().map(String::as_str).collect();
        warm.push("我觉得最重要的是");
        warm.push("我觉得最重要的事");
        for bf16 in [false, true] {
            let mut full = MappedScorer::open_with_storage(&packed, 256, bf16).unwrap();
            let mut small = MappedScorer::open_with_storage(&packed, 65, bf16).unwrap();
            small.compact = true;
            for texts in [
                warm.as_slice(),
                &["我觉得最重要的是打字", "我觉得最重要的是大字"],
                &["我觉得最重要的是打字的时候", "我觉得最重要的是打字的时侯"],
            ] {
                let expected = full.log_probabilities("你好", texts);
                let got = small.log_probabilities("你好", texts);
                assert_eq!(got.len(), texts.len());
                assert_eq!(got, expected, "bf16={bf16} texts={texts:?}");
            }
            assert!(small.prefixes.len() < full.prefixes.len() / 2);
            // 被淘汰的分支应与同批重新计算逐位一致。不能要求和此前不同批次的
            // 动态量化逐位相同，另测分差和明确优势下的顺序。
            let dropped = ["一件小事", "一个开会之前需要准备的材料"];
            let original = full.log_probabilities("你好", &dropped);
            full.context_changed("");
            let fresh = full.log_probabilities("你好", &dropped);
            let reused = small.log_probabilities("你好", &dropped);
            assert_eq!(reused, fresh);
            assert_eq!(fresh.len(), 2);
            assert_eq!(original[0] < original[1], fresh[0] < fresh[1]);
            for (&cached, &new) in original.iter().zip(&fresh) {
                assert!((cached - new).abs() < 0.1);
            }
            assert_eq!(small.resets, 1);
            assert_eq!(small.rejected, 0);
        }
    }

    #[test]
    #[ignore = "需要本机 MODEL 和 MAPPED_WEIGHTS"]
    #[cfg(feature = "runtime")]
    fn matches_export_across_shared_prefixes_and_context_reset() {
        let model = PathBuf::from(env::var_os("MODEL").unwrap());
        let packed = PathBuf::from(env::var_os("MAPPED_WEIGHTS").unwrap());
        let mut slim = MappedScorer::open(&packed, 192).unwrap();
        assert!(MappedScorer::open(&model.join("lm_step.ort"), 192).is_err());
        let mut graph = OnnxScorer::load_file(
            &model.join("lm_step.ort"),
            &fs::read_to_string(model.join("model.json")).unwrap(),
            &fs::read_to_string(model.join("vocab.json")).unwrap(),
            1,
            false,
        )
        .unwrap()
        .with_prefix_limit(192);
        let long = "你们准备什么时候出发".repeat(8);
        for (ctx, texts) in [
            ("", vec!["我", "法", "是", "你", "𬭚"]),
            (
                "",
                vec!["我觉得", "我觉得最", "我觉得最重要的是", "我觉得最重要的事"],
            ),
            (
                "",
                vec!["我觉得", "我觉得最", "我觉得最重要的是", "我觉得最重要的事"],
            ),
            (
                "",
                vec![
                    "我觉得最重要的是打字的时候不用停下来",
                    "我觉得最重要的是法系的时候不用停下来",
                    "我觉得最重要的是否熟悉的时候不用停下来",
                ],
            ),
            (
                "你们明天",
                vec!["什么时候来", "什么时候到", "什么时候", "什么时候来"],
            ),
            (
                "你们明天",
                vec!["明", "什么时候", "会来", "几点起床", "会𬭚"],
            ),
            (
                &long,
                vec!["他们", "我们", "试验", "实验", "经过", "成功", "你好"],
            ),
            ("", vec!["我", "法", "是", "你", "𬭚"]),
        ] {
            let reference = graph.log_probabilities(ctx, &texts);
            let actual = slim.log_probabilities(ctx, &texts);
            assert_eq!(actual.len(), texts.len());
            assert_eq!(reference.len(), texts.len());
            let max = actual
                .iter()
                .zip(&reference)
                .map(|(&a, &b)| (a - b).abs())
                .fold(0f32, f32::max);
            eprintln!("共 {} 条，最大分差 {max:.6}", texts.len());
            assert!(max < 0.1, "{actual:?} 参考 {reference:?}");
        }
        let cases: Vec<_> = (0..20)
            .map(|i| char::from_u32(0x4e00 + i).unwrap().to_string().repeat(24))
            .collect();
        let refs: Vec<_> = cases.iter().map(|x| x.as_str()).collect();
        let before = slim.resets;
        assert!(slim.log_probabilities("", &refs).is_empty());
        assert_eq!(slim.resets, before);
        assert!(slim.context.is_empty());
        assert!(slim.prefixes.is_empty());
        assert!(slim
            .log_probabilities("", &vec!["甲"; MAX_WORDS + 1])
            .is_empty());
        assert!(
            slim.log_probabilities("", &vec![cases[0].as_str(); MAX_WORDS])
                .len()
                == MAX_WORDS
        );
        assert!(slim.log_probabilities("", &[""]).is_empty());
        assert!(slim
            .log_probabilities("", &[&"那".repeat(MAX_POSITIONS)])
            .is_empty());
        assert_eq!(slim.log_probabilities("", &["恢复", "回复"]).len(), 2);
        slim.context_changed("");
        assert!(slim.prefixes.is_empty() && slim.context.is_empty());

        // 拆开这个同音批次会改变动态量化尺度和排序。整批超限时放弃语义分，下一键仍可用。
        let same: Vec<_> = "渝羽宇禹鱼榆妤钰喻昱予裕豫域毓郁"
            .chars()
            .map(|c| format!("小{c}想问一下这个东西什么时候可以发货呢"))
            .collect();
        let group: Vec<_> = same.iter().map(String::as_str).collect();
        let before = slim.resets;
        assert!(slim.log_probabilities("", &group).is_empty());
        assert_eq!(slim.resets, before);
        assert!(slim.prefixes.is_empty());
        let subset = &group[..13];
        graph.context_changed("");
        let reference = graph.log_probabilities("", subset);
        let actual = slim.log_probabilities("", subset);
        assert_eq!(actual.len(), subset.len());
        assert_eq!(reference.len(), subset.len());
        for (i, &a) in reference.iter().enumerate() {
            for (j, &b) in reference.iter().enumerate() {
                if a > b + 0.15 {
                    assert!(actual[i] > actual[j]);
                }
            }
        }
        let duplicated = slim.log_probabilities("", &[subset[1], subset[1], subset[2]]);
        assert_eq!(duplicated.len(), 3);
        assert_eq!(duplicated[0], duplicated[1]);
        assert!(
            slim.log_probabilities("", &vec![cases[0].as_str(); 256])
                .len()
                == 256
        );
    }

    #[test]
    #[ignore = "需要本机 LEX、FROST_DIR 和 MAPPED_WEIGHTS"]
    #[cfg(feature = "mapped")]
    fn contextual_homophone_pairs_disambiguate_with_mapped_scorer() {
        use msime_engine::sentence::{ContextWorker, FrostOptions, SentenceIndex, SentenceSession};
        use std::sync::Arc;

        let lex = PathBuf::from(env::var_os("LEX").unwrap());
        let frost = PathBuf::from(env::var_os("FROST_DIR").unwrap());
        let packed = PathBuf::from(env::var_os("MAPPED_WEIGHTS").unwrap());
        let run_suite = |use_colloc: bool| {
            let mut scorer = MappedScorer::open_with_storage(&packed, 192, true).unwrap();
            scorer.compact = true;
            let mut base = SentenceIndex::mapped(&lex, &frost.join("sentence.idx"))
                .unwrap()
                .with_history()
                .with_compact_caches()
                .with_structural_edits()
                .with_missing_letters()
                .with_neural_search()
                .with_lookahead()
                .with_streaming()
                .with_path_forecast()
                .with_phrases(&frost.join("sentence.local"), true, true)
                .unwrap();
            base = if use_colloc {
                base.with_collocations(&frost.join("sentence.colloc"), true)
                    .unwrap()
            } else {
                base.with_frost(
                    &frost,
                    FrostOptions {
                        wanxiang: true,
                        links: true,
                        sequence: true,
                        concepts: true,
                        ..Default::default()
                    },
                )
                .unwrap()
            };
            let index = Arc::new(base);
            let worker = ContextWorker::incremental(Box::new(scorer), index.clone()).unwrap();
            let mut session = SentenceSession::shared(index, Some(&worker)).unwrap();
            for (raw, expected) in [
                ("jintianhenleiwoxianqushuiyihuier", "睡"),
                ("jintianwanshangshuilaijiewo", "谁"),
                ("woxiangwenniyigewenti", "问"),
                ("taqingqingwenletadeetou", "吻"),
                ("zhebenshuyijingchubanle", "出版"),
                ("mafanbahuiyijiyaofageiwo", "纪要"),
                ("jiyaobaozhengzhiliangyouyaotigaosudu", "既要"),
                ("wohaizaibangongshijiaban", "在"),
                ("womenmingtianzailaiyici", "再"),
                ("womeitiandouzaishiyongzhegeshurufa", "使用"),
            ] {
                worker.reset(&mut session);
                for b in raw.bytes() {
                    let _ = worker.poll(&mut session);
                    assert!(session.push(b, None));
                    let _ = worker.submit(&mut session);
                    std::thread::sleep(std::time::Duration::from_millis(12));
                }
                let _ = worker.poll(&mut session);
                let best = session.best().unwrap();
                assert_eq!(best.edits, 0, "colloc={use_colloc} {raw}");
                assert!(
                    best.text.contains(expected),
                    "colloc={use_colloc} {raw} -> {} (expected {expected})",
                    best.text
                );
            }
            worker.reset(&mut session);
            for b in b"zaicencendeyujilichuanxing" {
                assert!(session.push(*b, None));
            }
            let cencen = session.best().unwrap();
            assert_eq!(cencen.edits, 0);
            assert_eq!(cencen.pinyin, "zai'cen'cen'de'yu'ji'li'chuan'xing");
            worker.shutdown().unwrap();
        };
        if frost.join("sentence.colloc").is_file() {
            run_suite(true);
        }
        if frost.join("rime-frost.lokeypack").is_file() {
            run_suite(false);
        }
    }

    #[test]
    fn slim_tree_compaction_rollback_and_corrupt_weights_anomaly_guards() {
        let mut tree = SlimTree::default();
        tree.encode_context(&[2, 11]);
        let mut flat = Vec::new();
        let mut spans = Vec::new();
        let push_batch = |items: &[&[u32]], flat: &mut Vec<u32>, spans: &mut Vec<CandSpan>| {
            flat.clear();
            spans.clear();
            for body in items {
                let start = flat.len() as u32;
                flat.extend_from_slice(body);
                spans.push(CandSpan {
                    start,
                    len: body.len() as u16,
                    shared: 0,
                    unknown: 0,
                });
            }
        };
        let (mut steps, mut toks) = (Vec::new(), Vec::new());
        push_batch(
            &[
                &[3, 4, 5, 6],
                &[7, 8, 9, 10],
                &[3, 4, 12, 13],
                &[14, 15, 16],
            ],
            &mut flat,
            &mut spans,
        );
        assert_eq!(
            tree.plan_keystroke(&flat, &spans, MAX_NODES, &mut steps, &mut toks),
            Some(2)
        );
        push_batch(&[&[3, 4, 12, 17]], &mut flat, &mut spans);
        let remap = tree.compact(&flat, &spans, 6);
        assert_eq!(remap, [0, 1, 2, 3, 8, 9, 10]);

        // 超限回滚不得污染已有节点与开放寻址表。
        let saved_len = tree.len();
        push_batch(&[&[91, 92, 93, 94]], &mut flat, &mut spans);
        assert!(tree
            .plan_keystroke(&flat, &spans, saved_len + 2, &mut steps, &mut toks)
            .is_none());
        assert_eq!(tree.len(), saved_len);

        push_batch(
            &[&[3, 4, 12, 6], &[3, 4, 5, 18], &[14, 15, 19]],
            &mut flat,
            &mut spans,
        );
        let before = tree
            .plan_keystroke(&flat, &spans, MAX_NODES, &mut steps, &mut toks)
            .unwrap();
        assert_eq!(&tree.tokens[before..tree.len()], &[5]);

        // 异常测试：空文件、截断文件、错误魔数文件均须安全拒绝，不崩溃。
        let dir = env::temp_dir().join(format!("msime-slim-anomaly-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        for (name, bytes) in [
            ("empty.weights", &b""[..]),
            ("short.weights", &b"MSQ8LM01"[..]),
            ("badmagic.weights", &b"BADMAGIC00000000"[..]),
        ] {
            let p = dir.join(name);
            fs::write(&p, bytes).unwrap();
            assert!(MappedScorer::open(&p, 192).is_err());
        }
        let _ = fs::remove_dir_all(&dir);
    }
}
