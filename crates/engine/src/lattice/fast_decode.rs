//! 九键只读直通路径的零拷贝词网格解码、预计算跨度缓存与定长直映二元缓存。
//!
//! 保持与 `decode::decode_graph_resuming` 逐位一致的打分、束剪枝、三元重排与回溯语义，
//! 通过三项无损优化削减热路径开销：
//! 1. `FastSpanEdge` 在跨度入缓存时预计算 `log_prob`、语气词标记与粗俗词标记，避免每条路径重复 `ln()` 与二分；
//! 2. `FastBigramCache` 采用分离键/值数组（768 KiB）直映缓存，永不整表清空；
//! 3. 内层边遍历先用表级最大正二元分做严格上界剪枝，必被淘汰的 `(hyp, edge)` 零查表直接跳过，
//!    并通过惰性行缓存避免同一前词对同一出边重复哈希。

use std::collections::{HashMap, VecDeque};
use std::sync::Arc;

use super::cxx_sort;
use super::decode::{
    active_personal, bonus_syllables, edge_log_prob, function_word_bonus,
    is_sentence_final_particle, is_sentence_only_final_particle, personal_transition,
    rescore_with_trigram, retain_unique_sentences, ColloquialPrev, LatticeLexeme, LatticeOptions,
    SentencePath, SENTENCE_FINAL_PARTICLE_BONUS, SENTENCE_OPENING_PARTICLE_PENALTY,
    SMALL_SENTENCE_PATHS,
};
use super::ngram::{BigramPrefix, NgramTable, SENTENCE_START};

/// 直映二元分缓存槽位（65536 槽 × (8 + 4) 字节 = 768 KiB），分离键/值数组提升缓存行密度且永不整表清空。
const FAST_BIGRAM_SLOTS: usize = 1 << 16;

/// 九键前缀束缓存容量：覆盖相邻两键的全部主切分与种子路径。
const FAST_BEAM_PREFIX_CAPACITY: usize = 64;

/// 栈上小前词查找表宽度：覆盖常规 `beam=32` 列的全部前词，避免每列分配 `HashMap`。
const FAST_SMALL_BIGRAM_ROWS: usize = 32;

/// 跨度缓存内预计算好的图边元数据；同一跨度复用时零 `ln()`、零粗俗词二分、零字符串克隆。
#[derive(Clone)]
pub(crate) struct FastSpanEdge {
    pub(crate) word: String,
    pub(crate) key: String,
    pub(crate) log_prob: f64,
    pub(crate) final_particle: bool,
    pub(crate) opening_particle: bool,
    pub(crate) offensive: bool,
}

impl FastSpanEdge {
    pub(crate) fn from_rows(
        rows: Vec<LatticeLexeme>,
        span: &[String],
        options: &LatticeOptions<'_>,
    ) -> Vec<Self> {
        let mut out = Vec::with_capacity(rows.len());
        for row in rows {
            if row.value.is_empty() {
                continue;
            }
            out.push(Self {
                log_prob: edge_log_prob(
                    row.weight,
                    bonus_syllables(&row.value, span.len()),
                    options,
                ) + function_word_bonus(&row.value, span),
                final_particle: is_sentence_final_particle(&row.value),
                opening_particle: is_sentence_only_final_particle(&row.value),
                offensive: options.offensive.is_offensive(&row.value),
                word: row.value,
                key: row.key,
            });
        }
        out
    }
}

pub(crate) struct FastBigramCache {
    table: usize,
    keys: Box<[u64]>,
    vals: Box<[f32]>,
    /// 跨解码复用的惰性二元评分行缓冲（`f32::NAN` 表示尚未查表）。
    bigram_rows: Vec<Vec<f32>>,
    /// 跨解码复用的前词前缀散列缓存，与 `bigram_rows` 同序。
    row_prefixes: Vec<Option<BigramPrefix>>,
}

impl Default for FastBigramCache {
    fn default() -> Self {
        Self::with_slots(FAST_BIGRAM_SLOTS)
    }
}

impl FastBigramCache {
    pub(crate) fn with_slots(slots: usize) -> Self {
        assert!(slots.is_power_of_two());
        Self {
            table: 0,
            keys: vec![0u64; slots].into_boxed_slice(),
            vals: vec![0.0f32; slots].into_boxed_slice(),
            bigram_rows: Vec::new(),
            row_prefixes: Vec::new(),
        }
    }
    #[inline]
    fn prepare_table(&mut self, table: &Arc<NgramTable>) {
        let address = Arc::as_ptr(table) as usize;
        if self.table != address {
            self.keys.fill(0);
            self.table = address;
        }
    }

    #[inline]
    fn score_key(&mut self, table: &NgramTable, key: u64) -> f32 {
        if key == 0 {
            return table.score(0);
        }
        let idx = (key as usize) & (self.keys.len() - 1);
        if self.keys[idx] == key {
            return self.vals[idx];
        }
        let score = table.score(key);
        self.keys[idx] = key;
        self.vals[idx] = score;
        score
    }
}

#[derive(PartialEq)]
struct FastBeamScoring {
    beam: usize,
    span_limit: usize,
    max_phrase_syllables: usize,
    weights: [u64; 7],
    bigram: Option<usize>,
    personal: Option<usize>,
    personal_version: u64,
    opens_sentence: bool,
    allow_request_action_prior: bool,
}

impl FastBeamScoring {
    fn of(options: &LatticeOptions<'_>, personal_version: u64) -> Self {
        Self {
            beam: options.beam,
            span_limit: options.span_limit,
            max_phrase_syllables: options.max_phrase_syllables,
            weights: [
                options.unigram_z.to_bits(),
                options.phrase_length_bonus.to_bits(),
                options.bigram_weight.to_bits(),
                options.personal_weight.to_bits(),
                options.personal_reference_probability.to_bits(),
                options.personal_max_bonus.to_bits(),
                options.collocation_weight.to_bits(),
            ],
            bigram: options
                .bigram
                .as_ref()
                .map(|table| Arc::as_ptr(table) as usize),
            personal: options
                .personal
                .as_ref()
                .map(|personal| std::ptr::from_ref(*personal) as usize),
            personal_version,
            opens_sentence: options.opens_sentence,
            allow_request_action_prior: options.allow_request_action_prior,
        }
    }
}

#[derive(Clone, Copy)]
struct FastSavedHyp {
    score: f64,
    prev: (u32, u32),
    edge: Option<u32>,
}

struct FastSavedBeam {
    syllables: Vec<String>,
    scoring: FastBeamScoring,
    _bigram: Option<Arc<NgramTable>>,
    columns: Vec<Vec<FastSavedHyp>>,
}

pub(crate) struct FastBeamPrefixCache {
    entries: VecDeque<FastSavedBeam>,
    capacity: usize,
}

impl Default for FastBeamPrefixCache {
    fn default() -> Self {
        Self::with_capacity(FAST_BEAM_PREFIX_CAPACITY)
    }
}

impl FastBeamPrefixCache {
    pub(crate) fn with_capacity(capacity: usize) -> Self {
        assert!(capacity > 0);
        Self {
            entries: VecDeque::new(),
            capacity,
        }
    }

    pub(crate) fn clear(&mut self) {
        self.entries.clear();
    }

    fn restore<'g>(
        &self,
        syllables: &[String],
        scoring: &FastBeamScoring,
        graph: &'g BorrowedGraph<'g>,
        columns: &mut [FastBeamColumn<'g>],
    ) -> usize {
        let n = syllables.len();
        let mut best: Option<(&FastSavedBeam, usize)> = None;
        for saved in &self.entries {
            if saved.scoring != *scoring {
                continue;
            }
            let limit = (n - 1).min(saved.syllables.len() - 1);
            let shared = saved
                .syllables
                .iter()
                .zip(syllables)
                .take(limit)
                .take_while(|(left, right)| left == right)
                .count();
            if shared > best.map_or(0, |(_, m)| m) {
                best = Some((saved, shared));
            }
        }
        let Some((saved, m)) = best else {
            return 0;
        };
        let fits = saved.columns[..=m]
            .iter()
            .enumerate()
            .all(|(column, hyps)| {
                hyps.iter().all(|hyp| match hyp.edge {
                    None => column == 0,
                    Some(at) => graph
                        .edges_at(hyp.prev.0 as usize)
                        .and_then(|edges| edges.get(at as usize))
                        .is_some_and(|edge| edge.end == column && (hyp.prev.0 as usize) < column),
                })
            });
        if !fits {
            return 0;
        }
        for (target, hyps) in columns.iter_mut().zip(&saved.columns[..=m]) {
            target.hyps.clear();
            target.hyps.extend(hyps.iter().map(|hyp| {
                FastHyp {
                    score: hyp.score,
                    prev: (hyp.prev.0 as usize, hyp.prev.1 as usize),
                    edge: hyp
                        .edge
                        .map(|at| &graph.column(hyp.prev.0 as usize)[at as usize]),
                }
            }));
            target.streamed = false;
        }
        m
    }

    fn save<'g>(
        &mut self,
        syllables: &[String],
        scoring: FastBeamScoring,
        bigram: Option<Arc<NgramTable>>,
        graph: &BorrowedGraph<'g>,
        columns: &[FastBeamColumn<'g>],
    ) {
        let index = |edge: &BorrowedEdge<'g>, column: usize| -> Option<u32> {
            let col = graph.column(column);
            let start = col.as_ptr() as usize;
            let offset = (std::ptr::from_ref(edge) as usize).checked_sub(start)?;
            let at = offset / std::mem::size_of::<BorrowedEdge<'g>>();
            debug_assert!(std::ptr::eq(&col[at], edge));
            u32::try_from(at).ok()
        };
        let mut saved = Vec::with_capacity(columns.len());
        for column in columns {
            let mut hyps = Vec::with_capacity(column.hyps.len());
            for hyp in &column.hyps {
                let (Ok(prev_column), Ok(prev_at)) =
                    (u32::try_from(hyp.prev.0), u32::try_from(hyp.prev.1))
                else {
                    return;
                };
                let edge = match hyp.edge {
                    None => None,
                    Some(edge) => match index(edge, hyp.prev.0) {
                        Some(at) => Some(at),
                        None => return,
                    },
                };
                hyps.push(FastSavedHyp {
                    score: hyp.score,
                    prev: (prev_column, prev_at),
                    edge,
                });
            }
            saved.push(hyps);
        }
        self.entries
            .retain(|entry| entry.syllables.as_slice() != syllables);
        if self.entries.len() >= self.capacity {
            self.entries.pop_front();
        }
        self.entries.push_back(FastSavedBeam {
            syllables: syllables.to_vec(),
            scoring,
            _bigram: bigram,
            columns: saved,
        });
    }
}

#[derive(Clone, Copy)]
struct BorrowedEdge<'a> {
    start: usize,
    end: usize,
    word: &'a str,
    key: &'a str,
    log_prob: f64,
    final_particle: bool,
    opening_particle: bool,
}

#[derive(Clone, Copy)]
struct FastHyp<'a> {
    score: f64,
    prev: (usize, usize),
    edge: Option<&'a BorrowedEdge<'a>>,
}

struct FastBeamColumn<'a> {
    hyps: Vec<FastHyp<'a>>,
    streamed: bool,
}

#[inline]
fn fast_scores_higher(a: &FastHyp<'_>, b: &FastHyp<'_>) -> bool {
    a.score > b.score
}

fn keep_fast_beam(column: &mut Vec<FastHyp<'_>>, beam: usize) {
    if column.len() <= beam {
        return;
    }
    cxx_sort::partial_sort(column, beam, &mut fast_scores_higher);
    column.truncate(beam);
}

/// 扁平化借用词网格图：所有列边连续存储在单一缓冲区，消除每列独立分配并提升缓存局部性。
struct BorrowedGraph<'a> {
    edges: Vec<BorrowedEdge<'a>>,
    offsets: Vec<usize>,
}

impl<'a> BorrowedGraph<'a> {
    #[inline]
    fn len(&self) -> usize {
        self.offsets.len().saturating_sub(1)
    }

    #[inline]
    fn column(&self, col: usize) -> &[BorrowedEdge<'a>] {
        &self.edges[self.offsets[col]..self.offsets[col + 1]]
    }

    #[inline]
    fn edges_at(&self, col: usize) -> Option<&[BorrowedEdge<'a>]> {
        if col < self.len() {
            Some(self.column(col))
        } else {
            None
        }
    }
}

fn build_borrowed_graph_from_edges<'rows>(
    syllables: &[String],
    lookup: &mut impl FnMut(usize, usize) -> &'rows [FastSpanEdge],
    options: &LatticeOptions<'_>,
) -> BorrowedGraph<'rows> {
    let n = syllables.len();
    let max_len = options.max_phrase_syllables.max(1);
    let mut edges = Vec::with_capacity(n.saturating_mul(options.span_limit.min(32)));
    let mut offsets = Vec::with_capacity(n + 1);
    offsets.push(0);
    for start in 0..n {
        if crate::session::cancellation::cancelled() {
            offsets.resize(n + 1, edges.len());
            break;
        }
        for end in start + 1..=n.min(start + max_len) {
            let rows = lookup(start, end);
            if rows.is_empty() {
                continue;
            }
            let whole_span = start == 0 && end == n;
            let mut taken = 0usize;
            for row in rows {
                if !whole_span && row.offensive {
                    continue;
                }
                taken += 1;
                if taken > options.span_limit {
                    break;
                }
                edges.push(BorrowedEdge {
                    start,
                    end,
                    word: row.word.as_str(),
                    key: row.key.as_str(),
                    log_prob: row.log_prob,
                    final_particle: row.final_particle,
                    opening_particle: row.opening_particle,
                });
            }
        }
        offsets.push(edges.len());
    }
    BorrowedGraph { edges, offsets }
}

fn fast_column_capacities(graph: &BorrowedGraph<'_>, beam: usize) -> Vec<usize> {
    let n = graph.len();
    let mut capacities = vec![0usize; n + 1];
    capacities[0] = 1;
    for start in 0..n {
        let surviving = capacities[start].min(beam);
        for edge in graph.column(start) {
            if edge.end <= n {
                capacities[edge.end] = capacities[edge.end].saturating_add(surviving);
            }
        }
    }
    capacities
}

/// 零拷贝九键词网格解码入口（仅用于无纠错边、无神经束模型、无搭配项的纯词网格路径）。
pub(crate) fn decode_lattice_fast<'rows>(
    syllables: &[String],
    lookup: &mut impl FnMut(usize, usize) -> &'rows [FastSpanEdge],
    options: &LatticeOptions<'_>,
    bigram_cache: &mut FastBigramCache,
    beam_cache: &mut FastBeamPrefixCache,
    personal_version: u64,
) -> Vec<SentencePath> {
    let graph = build_borrowed_graph_from_edges(syllables, lookup, options);
    if options.nbest > options.beam {
        decode_fast_graph::<true>(
            syllables,
            &graph,
            options,
            bigram_cache,
            beam_cache,
            personal_version,
        )
    } else {
        decode_fast_graph::<false>(
            syllables,
            &graph,
            options,
            bigram_cache,
            beam_cache,
            personal_version,
        )
    }
}

fn decode_fast_graph<'rows, const WIDE_TERMINAL: bool>(
    syllables: &[String],
    graph: &BorrowedGraph<'rows>,
    options: &LatticeOptions<'_>,
    bigram_cache: &mut FastBigramCache,
    beam_cache: &mut FastBeamPrefixCache,
    personal_version: u64,
) -> Vec<SentencePath> {
    let n = graph.len();
    if n == 0 {
        return Vec::new();
    }
    let personal = active_personal(options);
    let bigram_table = options.bigram.as_ref();
    let max_bigram_bonus = if let Some(table) = bigram_table {
        bigram_cache.prepare_table(table);
        if options.bigram_weight > 0.0 {
            options.bigram_weight * f64::from(table.max_positive_score())
        } else {
            0.0
        }
    } else {
        0.0
    };
    let max_personal_bonus = if personal.is_some() {
        (options.personal_weight * options.personal_max_bonus).max(0.0)
    } else {
        0.0
    };
    let capacities = fast_column_capacities(graph, options.beam);
    let terminal_limit = if WIDE_TERMINAL {
        options.beam.max(options.nbest)
    } else {
        options.beam
    };
    let mut columns: Vec<FastBeamColumn<'_>> = capacities
        .into_iter()
        .enumerate()
        .map(|(position, capacity)| {
            let limit = if WIDE_TERMINAL && position == n {
                terminal_limit
            } else {
                options.beam
            };
            let stream_capacity = limit.saturating_add(1);
            let streamed = limit != 0 && capacity > stream_capacity;
            FastBeamColumn {
                hyps: Vec::with_capacity(if streamed { stream_capacity } else { capacity }),
                streamed,
            }
        })
        .collect();
    columns[0].hyps.push(FastHyp {
        score: 0.0,
        prev: (0, 0),
        edge: None,
    });

    let resume_scoring = (n > 1).then(|| FastBeamScoring::of(options, personal_version));
    let resumed_at = resume_scoring.as_ref().map_or(0, |scoring| {
        beam_cache.restore(syllables, scoring, graph, &mut columns)
    });

    let row_capacity = options.beam.max(options.nbest);
    let mut bigram_row_indices: HashMap<&str, usize> = HashMap::new();
    let mut small_bigram_row_words = [""; FAST_SMALL_BIGRAM_ROWS];
    let bigram_weight = options.bigram_weight;
    let opens_sentence = options.opens_sentence;
    let allow_req = options.allow_request_action_prior;
    let trigram_ref = options.trigram.as_deref();

    let passes = (0..resumed_at)
        .map(|pos| (pos, true))
        .chain((resumed_at..n).map(|pos| (pos, false)));
    for (pos, crossing_only) in passes {
        if crate::session::cancellation::cancelled() {
            break;
        }
        if !crossing_only {
            if columns[pos].streamed {
                cxx_sort::finish_partial(
                    &mut columns[pos].hyps,
                    options.beam,
                    &mut fast_scores_higher,
                );
            } else {
                keep_fast_beam(&mut columns[pos].hyps, options.beam);
            }
        }
        let edges = if crossing_only {
            let all = graph.column(pos);
            let crossing = &all[all.partition_point(|edge| edge.end <= resumed_at)..];
            if crossing.is_empty() {
                continue;
            }
            crossing
        } else {
            let all = graph.column(pos);
            if all.is_empty() {
                continue;
            }
            all
        };
        let (done, ahead) = columns.split_at_mut(pos + 1);
        let current = &done[pos].hyps;
        let mut used_bigram_rows = 0usize;
        bigram_row_indices.clear();
        for (index, hyp) in current.iter().enumerate() {
            if crate::session::cancellation::cancelled() {
                break;
            }
            let previous = hyp.edge.map_or(SENTENCE_START, |edge| edge.word);
            let earlier_word = match hyp.prev {
                (column, at) if column > 0 => done[column].hyps[at].edge.map(|edge| edge.word),
                _ => None,
            };
            let context = personal.map(|p| p.context(earlier_word, Some(previous)));
            let prev_colloquial = ColloquialPrev::of(previous, allow_req);
            let prev_is_le = previous == "了";
            let has_prev_edge = hyp.edge.is_some();
            let check_opening = opens_sentence && !has_prev_edge;
            // 二元与口语搭配互斥（`effective_static > 0` 时口语为 0），上界取二者较大值。
            let max_transition_bonus =
                max_bigram_bonus.max(prev_colloquial.max_bonus()) + max_personal_bonus;

            // 为当前前词分配或复用惰性评分行（仅当至少一条出边通过上界剪枝时才查二元表）。
            let mut row_slot: Option<usize> = None;

            for (at, edge) in edges.iter().enumerate() {
                let mut base_score = hyp.score + edge.log_prob;
                if edge.end == n && has_prev_edge && edge.final_particle {
                    base_score += SENTENCE_FINAL_PARTICLE_BONUS;
                }
                if check_opening && edge.opening_particle {
                    base_score -= SENTENCE_OPENING_PARTICLE_PENALTY;
                }
                let target = &mut ahead[edge.end - pos - 1];
                let limit = if WIDE_TERMINAL && edge.end == n {
                    terminal_limit
                } else {
                    options.beam
                };
                // 严格上界剪枝：即使获得全局最大二元/口语/个人加分仍不高于堆顶，必被淘汰。
                if target.streamed
                    && target.hyps.len() > limit
                    && base_score + max_transition_bonus <= target.hyps[0].score
                {
                    continue;
                }

                let static_bonus = if let Some(table) = bigram_table {
                    let row = match row_slot {
                        Some(r) => r,
                        None => {
                            let cached_row = if used_bigram_rows <= FAST_SMALL_BIGRAM_ROWS {
                                small_bigram_row_words[..used_bigram_rows]
                                    .iter()
                                    .position(|word| {
                                        word.len() == previous.len()
                                            && (word.as_ptr() == previous.as_ptr()
                                                || *word == previous)
                                    })
                            } else {
                                bigram_row_indices.get(previous).copied()
                            };
                            let r = if let Some(r) = cached_row {
                                r
                            } else {
                                let r = used_bigram_rows;
                                if r == bigram_cache.bigram_rows.len() {
                                    if bigram_cache.bigram_rows.is_empty() {
                                        bigram_cache.bigram_rows.reserve_exact(row_capacity);
                                        bigram_cache.row_prefixes.reserve_exact(row_capacity);
                                    }
                                    bigram_cache.bigram_rows.push(Vec::new());
                                    bigram_cache.row_prefixes.push(None);
                                }
                                let scores = &mut bigram_cache.bigram_rows[r];
                                scores.clear();
                                scores.resize(edges.len(), f32::NAN);
                                bigram_cache.row_prefixes[r] = table.bigram_prefix(previous);
                                used_bigram_rows += 1;
                                if r < FAST_SMALL_BIGRAM_ROWS {
                                    small_bigram_row_words[r] = previous;
                                } else {
                                    if r == FAST_SMALL_BIGRAM_ROWS {
                                        bigram_row_indices.reserve(row_capacity);
                                        bigram_row_indices.extend(
                                            small_bigram_row_words
                                                .iter()
                                                .enumerate()
                                                .map(|(i, word)| (*word, i)),
                                        );
                                    }
                                    bigram_row_indices.insert(previous, r);
                                }
                                r
                            };
                            row_slot = Some(r);
                            r
                        }
                    };
                    let cached = bigram_cache.bigram_rows[row][at];
                    let val = if cached.is_nan() {
                        let computed = bigram_cache.row_prefixes[row]
                            .and_then(|prefix| prefix.key(edge.word))
                            .map_or(0.0, |key| bigram_cache.score_key(table, key));
                        bigram_cache.bigram_rows[row][at] = computed;
                        computed
                    } else {
                        cached
                    };
                    f64::from(val)
                } else {
                    0.0
                };

                let mut effective_static = static_bonus.max(0.0);
                if effective_static > 0.0 && prev_is_le {
                    if let (Some(earlier), Some(trigram)) = (earlier_word, trigram_ref) {
                        if trigram.trigram(earlier, previous, edge.word) <= 0.0 {
                            effective_static = 0.0;
                        }
                    }
                }
                let mut score = base_score;
                if bigram_table.is_some() {
                    score += bigram_weight * effective_static;
                }
                if effective_static <= 0.0 && !prev_colloquial.is_none() {
                    score += prev_colloquial.bonus(edge.word);
                }
                if let (Some(personal), Some(context)) = (personal, context.as_ref()) {
                    if context.confidence > 0.0 {
                        score += personal_transition(
                            personal,
                            context,
                            edge.word,
                            static_bonus,
                            options,
                        );
                    }
                }
                if target.streamed {
                    if target.hyps.len() > limit && score <= target.hyps[0].score {
                        continue;
                    }
                    let next = FastHyp {
                        score,
                        prev: (pos, index),
                        edge: Some(edge),
                    };
                    cxx_sort::push_partial(&mut target.hyps, limit, next, &mut fast_scores_higher);
                } else {
                    target.hyps.push(FastHyp {
                        score,
                        prev: (pos, index),
                        edge: Some(edge),
                    });
                }
            }
        }
    }

    let terminal = &mut columns[n];
    let mut last = std::mem::take(&mut terminal.hyps);
    if last.is_empty() {
        return Vec::new();
    }
    if terminal.streamed {
        cxx_sort::finish_partial(&mut last, terminal_limit, &mut fast_scores_higher);
    } else {
        keep_fast_beam(&mut last, terminal_limit);
    }
    cxx_sort::sort(&mut last, &mut fast_scores_higher);
    let take = options.nbest.min(last.len());
    let inline_unique = last.len() <= SMALL_SENTENCE_PATHS;
    let mut paths: Vec<SentencePath> = Vec::with_capacity(last.len());
    let mut trace: Vec<&BorrowedEdge<'_>> = Vec::new();
    for hyp in &last {
        if inline_unique && paths.len() == take {
            break;
        }
        trace.clear();
        trace.reserve_exact(n);
        let mut cursor = Some(hyp);
        while let Some(step) = cursor {
            let Some(edge) = step.edge else { break };
            trace.push(edge);
            let (column, at) = step.prev;
            cursor = Some(&columns[column].hyps[at]);
        }
        trace.reverse();
        let mut sentence = String::with_capacity(trace.iter().map(|edge| edge.word.len()).sum());
        for edge in &trace {
            sentence.push_str(edge.word);
        }
        if sentence.is_empty()
            || (inline_unique && paths.iter().any(|path| path.sentence == sentence))
        {
            continue;
        }
        let mut words = Vec::with_capacity(trace.len());
        let mut key = String::with_capacity(
            trace.iter().map(|edge| edge.key.len()).sum::<usize>() + trace.len().saturating_sub(1),
        );
        for (index, edge) in trace.iter().enumerate() {
            words.push(edge.word.to_owned());
            if index != 0 {
                key.push('\'');
            }
            if edge.key.is_empty() {
                for (si, syl) in syllables[edge.start..edge.end].iter().enumerate() {
                    if si != 0 {
                        key.push('\'');
                    }
                    key.push_str(syl);
                }
            } else {
                key.push_str(edge.key);
            }
        }
        paths.push(SentencePath {
            sentence,
            key,
            log_prob: hyp.score,
            words,
            typo_edges: 0,
        });
    }
    drop(trace);
    if !inline_unique {
        retain_unique_sentences(&mut paths, take);
    }
    rescore_with_trigram(&mut paths, options);
    if let Some(scoring) = resume_scoring {
        if !crate::session::cancellation::cancelled() {
            beam_cache.save(
                syllables,
                scoring,
                options.bigram.clone(),
                graph,
                &columns[..n],
            );
        }
    }
    paths
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lattice::merge::decode_lattice_borrowed;
    use crate::lattice::ngram::tests::{pair_table, triple_table};
    use crate::lattice::offensive::{parse_offensive_words, OffensiveWords};
    use std::collections::HashMap;

    fn lex(key: &str, value: &str, weight: i64) -> LatticeLexeme {
        LatticeLexeme {
            key: key.to_owned(),
            value: value.to_owned(),
            weight,
        }
    }

    #[test]
    fn decode_lattice_fast_matches_borrowed_decoder_across_options_and_resume() {
        let dir = tempfile::tempdir().unwrap();
        let bigram = Arc::new(pair_table(
            dir.path(),
            "bigram.bin",
            &[
                (SENTENCE_START, "今天", 2.4),
                (SENTENCE_START, "我", 1.8),
                ("今天", "天气", 3.1),
                ("今天", "天", -0.8),
                ("天气", "变冷", 2.7),
                ("变冷", "了", 2.2),
                ("了", "吧", 1.5),
                ("了", "主意", 4.0),
                ("了", "吗", 1.9),
            ],
        ));
        let trigram = Arc::new(triple_table(
            dir.path(),
            "trigram.bin",
            &[("改", "了", "主意", 1.2)],
        ));
        let offensive =
            OffensiveWords::from_entries(parse_offensive_words("坏词\n").expect("解析词条"))
                .expect("构造粗俗词表");

        let mut spans: HashMap<String, Vec<LatticeLexeme>> = HashMap::new();
        spans.insert(
            "jin".into(),
            vec![
                lex("jin", "今", 8000),
                lex("jin", "进", 8000),
                lex("jin", "呢", 7000),
            ],
        );
        spans.insert(
            "tian".into(),
            vec![lex("tian", "天", 9000), lex("tian", "添", 5000)],
        );
        spans.insert(
            "qi".into(),
            vec![lex("qi", "气", 8500), lex("qi", "起", 8500)],
        );
        spans.insert(
            "le".into(),
            vec![lex("le", "了", 9500), lex("le", "乐", 4000)],
        );
        spans.insert(
            "ba".into(),
            vec![
                lex("ba", "吧", 8200),
                lex("ba", "吗", 8200),
                lex("ba", "主意", 7800),
            ],
        );
        spans.insert(
            "jin'tian".into(),
            vec![
                lex("jin'tian", "今天", 40_000),
                lex("jin'tian", "坏词", 90_000),
            ],
        );
        spans.insert("tian'qi".into(), vec![lex("tian'qi", "天气", 36_000)]);
        spans.insert("qi'le".into(), vec![lex("qi'le", "变冷", 25_000)]);

        let all_syllables: Vec<String> = ["jin", "tian", "qi", "le", "ba"]
            .into_iter()
            .map(str::to_owned)
            .collect();

        let mut fast_bigram = FastBigramCache::default();
        let mut fast_beam = FastBeamPrefixCache::default();

        for opens_sentence in [true, false] {
            for allow_request_action_prior in [true, false] {
                for nbest in [3usize, 40usize] {
                    fast_beam.clear();
                    let options = LatticeOptions {
                        beam: 12,
                        nbest,
                        span_limit: 8,
                        max_phrase_syllables: 3,
                        bigram: Some(Arc::clone(&bigram)),
                        trigram: Some(Arc::clone(&trigram)),
                        offensive: offensive.clone(),
                        opens_sentence,
                        allow_request_action_prior,
                        ..LatticeOptions::default()
                    };
                    // 依次解码长度 2..=5，同时覆盖冷启动与 `FastBeamPrefixCache` 增量续解。
                    for len in 2..=all_syllables.len() {
                        let syllables = &all_syllables[..len];
                        let mut span_edges: HashMap<(usize, usize), Vec<FastSpanEdge>> =
                            HashMap::new();
                        for s in 0..len {
                            for e in s + 1..=len.min(s + options.max_phrase_syllables) {
                                let k = syllables[s..e].join("'");
                                let rows = spans.get(&k).cloned().unwrap_or_default();
                                span_edges.insert(
                                    (s, e),
                                    FastSpanEdge::from_rows(rows, &syllables[s..e], &options),
                                );
                            }
                        }
                        let mut fast_lookup = |s: usize, e: usize| -> &[FastSpanEdge] {
                            span_edges.get(&(s, e)).map_or(&[], Vec::as_slice)
                        };
                        let fast_paths = decode_lattice_fast(
                            syllables,
                            &mut fast_lookup,
                            &options,
                            &mut fast_bigram,
                            &mut fast_beam,
                            1,
                        );

                        let spans_ref = &spans;
                        let keyed: Vec<(Vec<String>, Vec<LatticeLexeme>)> = (0..len)
                            .flat_map(|s| {
                                (s + 1..=len.min(s + options.max_phrase_syllables)).map(move |e| {
                                    let part = syllables[s..e].to_vec();
                                    let rows =
                                        spans_ref.get(&part.join("'")).cloned().unwrap_or_default();
                                    (part, rows)
                                })
                            })
                            .collect();
                        let mut borrowed_lookup = |span: &[String]| -> &[LatticeLexeme] {
                            keyed
                                .iter()
                                .find(|(part, _)| part.as_slice() == span)
                                .map_or(&[], |(_, rows)| rows.as_slice())
                        };
                        let expected = decode_lattice_borrowed(
                            syllables,
                            &mut borrowed_lookup,
                            &options,
                            None,
                            None,
                        )
                        .expect("基线解码应返回整句")
                        .paths;

                        assert_eq!(
                            fast_paths.len(),
                            expected.len(),
                            "len={len} opens={opens_sentence} req={allow_request_action_prior} nbest={nbest}"
                        );
                        for (actual, exp) in fast_paths.iter().zip(&expected) {
                            assert_eq!(actual.sentence, exp.sentence);
                            assert_eq!(actual.key, exp.key);
                            assert_eq!(actual.words, exp.words);
                            assert_eq!(actual.typo_edges, exp.typo_edges);
                            assert!(
                                (actual.log_prob - exp.log_prob).abs() < 1e-12,
                                "得分漂移: {} vs {} ({})",
                                actual.log_prob,
                                exp.log_prob,
                                actual.sentence
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn fast_beam_prefix_cache_separates_opens_sentence_flag() {
        let offensive = OffensiveWords::default();
        let mut spans: HashMap<String, Vec<LatticeLexeme>> = HashMap::new();
        // 「吧」是句尾语气词，句首会被扣 SENTENCE_OPENING_PARTICLE_PENALTY，句中则不扣。
        spans.insert(
            "ba".into(),
            vec![lex("ba", "吧", 12_000), lex("ba", "爸", 9_000)],
        );
        spans.insert("tian".into(), vec![lex("tian", "天", 10_000)]);
        spans.insert("le".into(), vec![lex("le", "了", 10_000)]);

        let prefix: Vec<String> = ["ba", "tian"].into_iter().map(str::to_owned).collect();
        let extended: Vec<String> = ["ba", "tian", "le"]
            .into_iter()
            .map(str::to_owned)
            .collect();

        let mut fast_bigram = FastBigramCache::default();
        let mut fast_beam = FastBeamPrefixCache::default();

        let make_options = |opens_sentence: bool| LatticeOptions {
            beam: 8,
            nbest: 6,
            span_limit: 8,
            max_phrase_syllables: 2,
            offensive: offensive.clone(),
            opens_sentence,
            ..LatticeOptions::default()
        };

        let decode_with = |syllables: &[String],
                           options: &LatticeOptions<'_>,
                           fast_bigram: &mut FastBigramCache,
                           fast_beam: &mut FastBeamPrefixCache| {
            let len = syllables.len();
            let mut span_edges: HashMap<(usize, usize), Vec<FastSpanEdge>> = HashMap::new();
            for s in 0..len {
                for e in s + 1..=len.min(s + options.max_phrase_syllables) {
                    let k = syllables[s..e].join("'");
                    let rows = spans.get(&k).cloned().unwrap_or_default();
                    span_edges.insert(
                        (s, e),
                        FastSpanEdge::from_rows(rows, &syllables[s..e], options),
                    );
                }
            }
            let mut lookup = |s: usize, e: usize| -> &[FastSpanEdge] {
                span_edges.get(&(s, e)).map_or(&[], Vec::as_slice)
            };
            decode_lattice_fast(syllables, &mut lookup, options, fast_bigram, fast_beam, 1)
        };

        // 先在句首模式下填充前缀束缓存（不清空 fast_beam）。
        let opening_opts = make_options(true);
        let opening_prefix = decode_with(&prefix, &opening_opts, &mut fast_bigram, &mut fast_beam);
        assert_eq!(opening_prefix[0].sentence, "爸天");

        // 切换为句中模式并复用同一 fast_beam：不得误用句首缓存的扣分列。
        let mid_opts = make_options(false);
        let mid_extended = decode_with(&extended, &mid_opts, &mut fast_bigram, &mut fast_beam);
        assert_eq!(mid_extended[0].sentence, "吧天了");

        // 与冷启动基线解码完全一致。
        let spans_ref = &spans;
        let extended_ref = &extended;
        let keyed: Vec<(Vec<String>, Vec<LatticeLexeme>)> = (0..extended_ref.len())
            .flat_map(|s| {
                (s + 1..=extended_ref.len().min(s + mid_opts.max_phrase_syllables)).map(move |e| {
                    let part = extended_ref[s..e].to_vec();
                    let rows = spans_ref.get(&part.join("'")).cloned().unwrap_or_default();
                    (part, rows)
                })
            })
            .collect();
        let mut borrowed_lookup = |span: &[String]| -> &[LatticeLexeme] {
            keyed
                .iter()
                .find(|(part, _)| part.as_slice() == span)
                .map_or(&[], |(_, rows)| rows.as_slice())
        };
        let expected =
            decode_lattice_borrowed(&extended, &mut borrowed_lookup, &mid_opts, None, None)
                .expect("基线解码应返回整句")
                .paths;
        assert_eq!(mid_extended.len(), expected.len());
        for (actual, exp) in mid_extended.iter().zip(&expected) {
            assert_eq!(actual.sentence, exp.sentence);
            assert!((actual.log_prob - exp.log_prob).abs() < 1e-12);
        }
    }
}
