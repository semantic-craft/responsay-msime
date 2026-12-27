//! `QuanpinDictionary` (`R/quanpin/quanpin_dictionary.cpp`, quanpin.md §4, §6, §7.5-§7.7, §9.9, §11, §13, §14): the query pipeline and its caches, plus the canonical-pinyin phrase writer learning uses (pins, removals and frequency learning go through `user_dictionary` directly, see `ime::registry`).

use std::borrow::Cow;
use std::cell::RefCell;
use std::collections::hash_map::DefaultHasher;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::hash::{Hash, Hasher};
use std::ops::{Deref, DerefMut};
use std::path::{Path, PathBuf};
use std::sync::{Arc, RwLockReadGuard};
use std::time::Duration;

use crate::assets::{MAIN_DICTIONARY, NEURAL_MODEL_KEYBOARD, USER_JOURNAL};
use crate::cache::FifoCache;
use crate::dictionary::english::EnglishDictionary;
use crate::dictionary::overlay::SharedUserOverlay;
use crate::dictionary::pinyin::{PinyinDatabase, INSERTED_WEIGHT};
use crate::dictionary::DictRow;
use crate::error::{EngineError, Result};
use crate::format::quanpin_table;
use crate::ime::online_batch::{
    replace_cached_online_candidate_batch, replace_online_candidate_batch,
};
use crate::lattice::decode::{
    decode_pinned, BeamPrefixCache, BeamResume, BigramMemo, PinnedSpan, SentenceNgramTables,
    TypoSentence, SENTENCE_PATHS,
};
use crate::lattice::fast_decode::{
    decode_lattice_fast, FastBeamPrefixCache, FastBigramCache, FastSpanEdge,
};
use crate::lattice::merge::{
    decode_lattice, decode_lattice_borrowed, merge_decoded, merge_decoded_borrowed,
    whole_sentence_insert_position, DecodedSentences,
};
use crate::lattice::neural::{
    shared_sentence_model, NeuralReranker, CONTEXT_CHARACTERS, MAX_RERANK_PATHS,
};
use crate::lattice::personal::{PersonalNgram, PersonalTransition};
use crate::lattice::{SentencePath, TypoEdgeSource};
use crate::paths::RuntimePaths;
use crate::pinyin::fuzzy::{fuzzy_segmentations, fuzzy_variant_count, FUZZY_SEGMENTATION_LIMIT};
use crate::pinyin::graph::{
    build_syllable_graph, enumerate_complete_segmentations, SYLLABLE_GRAPH_PATH_LIMIT,
};
use crate::pinyin::jianpin::{split_initial_token_paths, QuerySource};
use crate::pinyin::segment::{
    cut_pinyin_by_mode, is_complete_pinyin_input, join_segments, split_segments, CutMode,
};
use crate::pinyin::syllables::{
    canonical_intact_piece, canonical_lattice_syllable, has_only_complete_pinyin_segments,
    intact_pinyin_set, is_intact, is_prefix, normalize_umlaut_aliases,
    sparse_pinyin_fallback_segments, MAX_SYLLABLE_LENGTH,
};
use crate::pinyin::typos::{keys_adjacent, syllable_typos, SyllableTypoKind};
use crate::session::cancellation;
use crate::shared_string::SharedString;
use crate::text::{count_han_chars, last_characters};
use crate::time::Instant;
use crate::touch::{touch_signature, touch_slice, KeyGeometry, KeyTouch, TouchTuning};
use crate::types::{
    autocorrect_type, CandidateSource, FirstPageRows, FuzzyPinyinOptions, PersonalDictionaryKind,
    SentenceAssociationOptions, WordItem,
};
use crate::user_dictionary::journal::{has_matching_user_weight, record_learned_insert};
use crate::user_dictionary::ngram_store::PersonalNgramStore;
use crate::user_dictionary::typo_profile::PersonalTypoProfile;

use super::fuzzy_completion_order::lead_whole_fuzzy_before_completion;
use super::series::{
    append_unique_words, defer_pooled_sentences, fold_reading, has_corrected_cut,
    lead_literal_abbreviation_phrases, mark_autocorrect_candidates, merge_alternative_rows,
    merge_alternative_segmentations, merge_series_by_coverage, resolve_series_query,
    resolve_series_query_with_touch, series_cache_key, SeriesResolution,
    ALTERNATIVE_SEGMENTATION_CANDIDATE_LIMIT, AUTOCORRECT_CUT_KBEST, LONGER_PHRASE_EXTRA_SYLLABLES,
    LONGER_PHRASE_LIMIT, MAX_SYLLABLES_FOR_MULTIPLE_SEGMENTATIONS,
};
use super::typo_edges::{
    collect_corrected_cut_typo_edges, collect_priced_quanpin_typo_edges, collect_typo_edges,
    priced_quanpin_variants, quanpin_touch_leads_correction, quanpin_touch_leads_correction_within,
    quanpin_touch_supports_correction, segments_align_with_raw, EditWindowCache, PricedQuanpinTypo,
    EDIT_WINDOW_CACHE_CAPACITY, QUANPIN_TYPO_PENALTY_SCALE, TYPO_ROWS_PER_KEY,
};

#[cfg(test)]
mod marking_buffer_tests;

mod mobile_prefix_pages;
mod page_copy;
mod path_page;

use path_page::PathPage;

pub const CACHE_CAPACITY: usize = 128;
pub const TYPO_SPAN_CACHE_CAPACITY: usize = 4096;
/// 词网格的跨度查询结果按跨度缓存的条数。九键每按一键要对几十条切分各解一次词网格，这些切分大量共用同样的跨度，下一键又会重复上一键的大部分跨度，所以容量按一次长输入里出现的不同跨度数来定。
pub const LATTICE_SPAN_CACHE_CAPACITY: usize = 4096;
/// 按切分缓存的词典原始行（`query_segments_keyed_flat`、单字母的 `query_initial`、`query_longer_phrases` 和模糊前缀的批量查询）每种的条数。`cache` 只有 128 条，九键一键的几十条切分会把它整个挤掉；这一层只存与查询方式无关的词典行，命中时与直接查库完全一样。
pub const ROW_CACHE_CAPACITY: usize = 512;
/// 按音节缓存的整句解码结果条数。九键每按一个数字要对二十条上下的切分各解一次整句，其中约三分之一是同一次刷新或上一个数字已经解过的音节串（同一条备选切分挂在好几条九键路径下）；一个长词打下来不同的音节串有两三百条。每条只存解码出的几条句子，内存很小。
pub const SENTENCE_DECODE_CACHE_CAPACITY: usize = 512;
/// `RowCacheBatch` 一段读事务最长持续的时间。词典的忙等待上限 `BUSY_TIMEOUT` 是 250 ms，这一段要远小于它，别的连接提交时才不会因为一次长刷新等到超时。
const ROW_CACHE_BATCH_SPAN: Duration = Duration::from_millis(20);
/// A single-letter query returns at most this many rows until `expand_initial_candidates`.
pub const INITIAL_CANDIDATE_LIMIT: usize = 24;
pub const SPARSE_FALLBACK_THRESHOLD: usize = 8;
/// Twice the series cache's capacity: more keys than that cannot all still be cached.
pub const PERSONAL_SCORED_KEY_LIMIT: usize = 256;
/// The reference's `INT_MAX` row limit, kept as a finite value so every `LIMIT` bind stays in range.
const UNLIMITED_ROWS: usize = i32::MAX as usize;
/// The budget of fuzzy paths one `fuzzy_candidates` call may query, shared by every prefix length (QD:1691).
const FUZZY_PATH_BUDGET: usize = 128;
const FUZZY_ROW_LIMIT: usize = 128;
// k-best 纠错切分去掉主切分后最多 8 条，再加上完整音节图最多 32 条。
const ALTERNATIVE_SEGMENTATION_SEEN_CAPACITY: usize =
    AUTOCORRECT_CUT_KBEST - 1 + SYLLABLE_GRAPH_PATH_LIMIT;
const MAX_EQUAL_COST_CORRECTED_LATTICE_CUTS: usize = AUTOCORRECT_CUT_KBEST - 1;
/// Only the top frequency-prior equal-cost cuts run a secondary lattice typo pass; rarer tail cuts still run literal lattice decoding.
const MAX_EQUAL_COST_CORRECTED_TYPO_CUTS: usize = 9;
const MAX_EQUAL_COST_CORRECTED_TYPO_CUTS_LONG: usize = 5;
const LONG_CORRECTED_TYPO_SEGMENTS: usize = 8;
/// Positive lead margin required for a secondary lattice typo on an already-corrected cut to displace its literal sentence at slot 0.
const CORRECTED_CUT_TYPO_LEAD_MARGIN: f64 = 1.0;

/// 九键直通路径返回的原始行：词典行只借用行缓存，整句行移交所有权。
pub(crate) enum NineKeyPathRow<'a> {
    Dict(&'a DictRow, &'a str),
    Sentence(WordItem),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SentenceTypoMode {
    Disabled,
    Clean,
    CorrectedPrimary,
    CorrectedAlternative(u64),
}
/// 纠错整句扣掉罚分后每处纠错比字面整句高出这么多，就坐第一条整句后面（第二位），不再排到整句块之后。胜过得更多的（`typo_lead_margin`，50）坐首位。整句块有好几条读法，块后的纠错句在手机候选栏上常常看不到：xianziawodayoduanhua 的「现在我打一段话」高出字面整句很多，却排在三条不成句的读法后面。罚分折扣 0.25（`QUANPIN_TYPO_PENALTY_SCALE`）下，10396 条原句里出纠错整句的 702 条、每处高出的中位数 4.4，超过 20 的 38 条，其中字面整句本来就是原句的只有 2 条（坐第二位不动首选，只把第二条字面读法往后挪一格）；1812 条合法拼音打错集里超过 20 的 503 条。
pub const TYPO_SECOND_SEAT_MARGIN: f64 = 20.0;
const QUANPIN_TOUCH_LEAD_MARGIN: f64 = 12.0 * QUANPIN_TYPO_PENALTY_SCALE;
const QUANPIN_BORDER_TOUCH_PENALTY: f64 = 13.6;
const QUANPIN_BORDER_TOUCH_LEAD_MARGIN: f64 = 14.0;
const TWO_SYLLABLE_TOUCH_PENALTY_CAP: f64 = 12.0;
/// The masks whose lists depend on the typo profile and carry typo sentences.
const TYPO_EDGE_TYPES: u32 = autocorrect_type::TRANSPOSITION
    | autocorrect_type::NEIGHBOR
    | autocorrect_type::MISSING_OR_EXTRA;

#[derive(Clone)]
struct CachedResolution {
    key: String,
    resolution: SeriesResolution,
}

#[derive(Clone)]
struct CachedFuzzyCandidates {
    rules: u32,
    segmentation: String,
    candidates: Vec<WordItem>,
}

#[derive(Clone)]
struct CachedFuzzyRows {
    rules: u32,
    /// 展开路径用的上限，经 [`fuzzy_row_key_limit`] 归一：路径不受上限截断时记作 `FUZZY_SEGMENTATION_LIMIT`，所以同一段读音在不同的剩余预算下仍是同一项。
    limit: usize,
    /// 这段读音，也是命中时每个候选的 `pinyin`：各候选与缓存共用这一份。
    typed: SharedString,
    /// 这一项查过的模糊路径条数。路径只由规则、上限和这段读音决定，所以命中时直接按它扣预算，不再把路径算一遍。
    path_count: usize,
    rows: Vec<FuzzyRow>,
}

/// 模糊前缀页的一行。文字字段是 `SharedString`，投影成候选时只加引用计数，候选与缓存页共用同一份字符串；任何一边原地改写时按写时复制先复制。
#[derive(Clone, Debug, PartialEq)]
struct FuzzyRow {
    key: SharedString,
    value: SharedString,
    weight: i64,
}

impl From<DictRow> for FuzzyRow {
    fn from(row: DictRow) -> Self {
        Self {
            key: row.key.into(),
            value: row.value.into(),
            weight: row.weight,
        }
    }
}

#[derive(Clone)]
struct CachedDecode {
    /// 解码时个人模型的版本；模型一变，条目作废。
    personal_version: u64,
    decoded: DecodedSentences,
}

#[derive(Clone)]
struct CachedLatticeSpan {
    span_limit: usize,
    span: String,
    rows: Vec<DictRow>,
}

/// 九键只读直通路径预计算的跨度图边缓存项（免去重复 `ln()` 与粗俗词二分）。
#[derive(Clone)]
struct CachedFastSpan {
    span_limit: usize,
    span: String,
    edges: Vec<FastSpanEdge>,
}

enum ColdRows {
    Transfer,
    Borrow,
}

enum ProjectedRows {
    Selected(Vec<WordItem>),
    /// 只供借用冷页使用，谓词已全部接受，尚未复制字段。
    All,
}

impl From<Vec<WordItem>> for ProjectedRows {
    fn from(rows: Vec<WordItem>) -> Self {
        Self::Selected(rows)
    }
}

impl ProjectedRows {
    fn selected(self) -> Vec<WordItem> {
        match self {
            Self::Selected(rows) => rows,
            Self::All => unreachable!("只有借用冷页可以延后复制"),
        }
    }
}

/// The reference answered a failed write with `ERROR_CODE` and no message; callers map any failure to their own diagnostic.
const DICTIONARY_UNAVAILABLE: &str = "Pinyin dictionary is unavailable";
const ENTRY_REJECTED: &str = "Pinyin does not spell the word one syllable per character";

/// `QuanpinDictionary::row_cache_batch` 开的批，通过它调用词典的方法；丢弃时（包括 panic 展开时）提交读事务、恢复逐条对版本。
pub struct RowCacheBatch<'a> {
    dictionary: &'a mut QuanpinDictionary,
}

impl Deref for RowCacheBatch<'_> {
    type Target = QuanpinDictionary;

    fn deref(&self) -> &QuanpinDictionary {
        self.dictionary
    }
}

impl DerefMut for RowCacheBatch<'_> {
    fn deref_mut(&mut self) -> &mut QuanpinDictionary {
        self.dictionary
    }
}

impl Drop for RowCacheBatch<'_> {
    fn drop(&mut self) {
        self.dictionary.row_cache_batch = None;
        self.dictionary.database.end_read();
    }
}

pub struct QuanpinDictionary {
    database: PinyinDatabase,
    read_only: bool,
    paths: RuntimePaths,
    extra_english_mmap: Option<PathBuf>,
    sentence_tables: SentenceNgramTables,
    typo_profile: Arc<PersonalTypoProfile>,
    /// The profile generation the cached lists were built under.
    typo_generation: u64,
    personal: Arc<PersonalNgramStore>,
    /// The personal model version the personal-scored lists were built under.
    personal_version: u64,
    /// Series keys whose lists were scored with the personal model, dropped when its version moves.
    personal_scored_keys: HashSet<String>,
    /// 每条切分的词典页，完整展开页保留原来的拥有型表示。
    cache: FifoCache<String, PathPage>,
    mobile_prefix_pages: Option<Box<mobile_prefix_pages::MobilePrefixPages>>,
    /// Whole answers per series key, including online rows.
    series_cache: FifoCache<String, Vec<WordItem>>,
    segmentation_cache: FifoCache<String, Vec<String>>,
    /// Survives `reset_cache`: a resolution depends only on the input and the static correction tables, never on dictionary rows.
    resolution_cache: FifoCache<u64, CachedResolution>,
    /// Fuzzy rows are dictionary-dependent, but their composite key is indexed by hash so a cache hit does not allocate a formatted string.
    fuzzy_cache: FifoCache<u64, CachedFuzzyCandidates>,
    /// Rows of typo-variant span keys, empty answers included. Dictionary rows only, so it is cleared with the other caches.
    typo_span_cache: FifoCache<String, Vec<DictRow>>,
    /// 字母级纠错每个窗口的改法；只取决于字面音节和纠错开关，词库换代也不用清。
    typo_edit_cache: EditWindowCache,
    /// 词网格每个跨度的 `query_lattice_span` 结果，空结果也存。哈希只做索引，命中后再核对上限和原样跨度，避免每次命中都拼接键字符串。
    lattice_span_cache: FifoCache<u64, CachedLatticeSpan>,
    /// 每条切分的 `query_segments_keyed_flat` 结果，键是切分本身；单字母首屏与完整 `query_initial` 行分别以前缀 `\u{1}`、`\u{2}` 区分。
    segment_row_cache: FifoCache<String, Vec<DictRow>>,
    /// 每条切分的 `query_longer_phrases` 结果，键是切分本身。
    longer_row_cache: FifoCache<String, Vec<DictRow>>,
    /// `fuzzy_candidates` 里每个前缀那一次批量查询的结果，键是模糊规则、路径上限和前缀切分；三者定下来，查的路径和返回的行就定了。
    fuzzy_row_cache: FifoCache<u64, CachedFuzzyRows>,
    /// 上面四个行缓存填入时的 `PRAGMA data_version`。它们只存词典行，随其他缓存一起清空；此外每次真正计算一个查询前都对一次版本，别的连接写过词典就先清掉，所以命中的行永远和此刻直接查库一样，不会像 `cache` 那样等到下次 `reset_cache_if_database_changed` 才更新。
    row_cache_version: Option<i64>,
    /// `RowCacheBatch` 存活期间为当前这段读事务开始的时刻及是否已核对过版本：版本在首次真正查库时对过一次后，段内的查询不再逐条对；一段超过 `ROW_CACHE_BATCH_SPAN` 就提交、重开并重新对版本。
    row_cache_batch: Option<(Instant, bool)>,
    /// 词网格解码查二元分的备忘，跨查询保留；表不变它就一直有效，见 `BigramMemo`。
    bigram_memo: RefCell<BigramMemo>,
    /// 整句解码结果，键见 `sentence_decode_key`。解码只取决于音节、词典行、n 元表、个人模型和整句选项：词典行变了随行缓存清空，个人模型按条目记的版本核对，整句选项和纠错资料变了在各自的 setter 里清空。
    sentence_decode_cache: FifoCache<String, CachedDecode>,
    /// 最近几张整句图的非末列束状态，没命中 `sentence_decode_cache` 的解码从共用前缀的那张图接着解（`BeamPrefixCache`）。与 `sentence_decode_cache` 一起清空，个人模型版本另在每张存档里核对。
    beam_prefixes: BeamPrefixCache,
    /// 九键只读直通解码专用的定长直映二元缓存、借用前缀束缓存与预计算跨度缓存；普通 26 键会话为 `None`（零额外内存）。
    fast_bigram: Option<FastBigramCache>,
    fast_beam_prefixes: Option<FastBeamPrefixCache>,
    fast_span_cache: Option<FifoCache<u64, CachedFastSpan>>,
    /// 九键直通路径复用的音节与跨度哈希缓冲，避免每条切分重复申请容器。
    nine_key_segments: Vec<String>,
    fast_span_hashes: Vec<u64>,
    #[cfg(any(test, feature = "sentence-prototype"))]
    compact_sentence: bool,
    rerankers: Vec<NeuralReranker>,
    /// 拼整句时给前缀打分的模型（`QueryRequest::sentence_scorer`），见 `lattice::decode::BeamModel`。换了就清掉整句缓存。
    sentence_scorer: crate::ordering::SentenceScorerHandle,
    /// 束搜索里模型分的备忘：文字 → 逐字平均对数概率，只对 `rescoring_context` 这一段上文和 `beam_model_owner` 这个模型成立，上文变了或换成另一个模型就清空。同一句话每次按键都重解一遍，前面几列的假设和上一键一样，备忘里都有，只有新的一列要跑模型。
    beam_model_memo: RefCell<HashMap<String, f32>>,
    /// 备忘里的分是哪个模型打的。拿掉打分器（换成 `None`）时备忘留着：跑不进逐键预算的设备上，模型只在停顿时挂上来重解（runtime 的 `settle_deferred_scorer`），一次停顿可能分几片才解完，每一片和下一次停顿都要接着用前面打过的分。只用来认出是不是同一个模型，所以是弱引用：「增强」关掉后模型照样放开，而弱引用还在时那块分配不会被新的模型占用，认不错。
    beam_model_owner: Option<std::sync::Weak<dyn crate::ordering::SentenceScorer>>,
    /// 这次查询的主读法的音节。整句打分器只进它的束搜索：同一串拼音的备选切分（`nian'gao` 之外的 `ni'an'ga'o`）每个都要整句解一遍，都让模型打分，一次按键要跑五六遍模型。
    beam_model_segments: Vec<String>,
    /// octagram `.gram` 语法模型；路径由 `set_sentence_association` 给定、经
    /// `GramDb::shared` 进程内共享，缺失或非法时为 `None` 退回无搭配打分。
    collocation_db: Option<Arc<crate::lattice::octagram::GramDb>>,
    sentence_alternatives: bool,
    /// 每条切分至少解出几条整句读法，0 为默认的 [`SENTENCE_PATHS`]；宿主挂了逐键打分器时由 runtime 经 `QueryRequest::sentence_pool` 给出。
    sentence_pool: usize,
    sentence_association: SentenceAssociationOptions,
    english_mixed_candidates: bool,
    english_dictionary: Option<EnglishDictionary>,
    /// 首页放得下几行，决定全长组的补全词是按权重并进来还是接在整组末尾；来自宿主的每页候选数（`QueryRequest::first_page_rows`）。存成 `FirstPageRows` 是为了让 0 在这里没有入口，全拼和九键的「0 当 1」只在 `FirstPageRows::new` 做一次。
    first_page_rows: FirstPageRows,
    rescoring_context: String,
    /// The reading and mask of the query being answered; marking and the typo edges read them within that query.
    pinyin_segmentation: String,
    /// Every non-primary correction cut, joined; marking compares against them on every query, cached or not.
    alternative_segmentations: Vec<String>,
    current_autocorrect_types: u32,
    key_touches: Vec<Option<KeyTouch>>,
    touch_input: String,
    key_geometry: Option<Arc<KeyGeometry>>,
    touch_tuning: TouchTuning,
    lead_allowed: bool,
    overlay: SharedUserOverlay,
    cache_generation: u64,
}

impl QuanpinDictionary {
    /// 这份词库的粗俗词表（词库带 `sentence_excluded` 时是那张表，否则是内嵌表），拼整句和候选排位读同一张。
    pub(crate) fn offensive_words(&self) -> &crate::lattice::offensive::OffensiveWords {
        self.sentence_tables.offensive_words()
    }

    /// Opens the generation's `msime-pinyin.db`, loads the n-gram tables, the personal context store and the typo profile off the keystroke path, and warms the statement cache (QD:231-268).
    #[cfg(test)]
    pub fn new(paths: &RuntimePaths) -> Self {
        Self::new_with_options(paths, false, SharedUserOverlay::default())
    }

    #[cfg(test)]
    pub fn new_with_options(
        paths: &RuntimePaths,
        read_only: bool,
        overlay: SharedUserOverlay,
    ) -> Self {
        Self::new_with_extra_mmap(paths, read_only, overlay, Path::new(""))
    }

    pub fn new_with_extra_mmap(
        paths: &RuntimePaths,
        read_only: bool,
        overlay: SharedUserOverlay,
        extra_dictionaries: &Path,
    ) -> Self {
        let database = PinyinDatabase::open_with_extra_mmap(
            &paths.dictionary(MAIN_DICTIONARY),
            read_only,
            overlay.clone(),
            crate::dictionary::extra_mmap_path(extra_dictionaries, MAIN_DICTIONARY).as_deref(),
        );
        database.warm_up();
        // 构造时预热并保留表；共享缓存淘汰不能让按键查询重新映射和检查整张表。
        let mut sentence_tables = SentenceNgramTables::load(paths);
        sentence_tables.set_offensive_words(database.offensive_words());
        let journal = if read_only {
            std::path::PathBuf::new()
        } else {
            paths.user(USER_JOURNAL)
        };
        let personal = PersonalNgramStore::for_journal(&journal);
        if !read_only {
            drop(personal.model());
        }
        let personal_version = personal.version();
        let typo_profile = PersonalTypoProfile::shared(&journal);
        let typo_generation = typo_profile.generation();
        let scale = if database.has_mmap() { 64 } else { 1 }; // 映射可重查，收紧只读缓存。
        let mut dictionary = Self {
            database,
            read_only,
            paths: paths.clone(),
            extra_english_mmap: crate::dictionary::extra_mmap_path(
                extra_dictionaries,
                crate::assets::ENGLISH_DICTIONARY,
            ),
            sentence_tables,
            typo_profile,
            typo_generation,
            personal,
            personal_version,
            personal_scored_keys: HashSet::new(),
            cache: FifoCache::new(CACHE_CAPACITY / scale),
            mobile_prefix_pages: None,
            series_cache: FifoCache::new(CACHE_CAPACITY / scale),
            segmentation_cache: FifoCache::new(CACHE_CAPACITY / scale),
            resolution_cache: FifoCache::new(CACHE_CAPACITY / scale),
            fuzzy_cache: FifoCache::new(CACHE_CAPACITY / scale),
            typo_span_cache: FifoCache::new(TYPO_SPAN_CACHE_CAPACITY),
            typo_edit_cache: EditWindowCache::new(EDIT_WINDOW_CACHE_CAPACITY / scale),
            lattice_span_cache: FifoCache::new(LATTICE_SPAN_CACHE_CAPACITY / scale),
            segment_row_cache: FifoCache::new(ROW_CACHE_CAPACITY / scale),
            longer_row_cache: FifoCache::new(ROW_CACHE_CAPACITY / scale),
            fuzzy_row_cache: FifoCache::new(ROW_CACHE_CAPACITY / scale),
            row_cache_version: None,
            row_cache_batch: None,
            bigram_memo: RefCell::default(),
            sentence_decode_cache: FifoCache::new(SENTENCE_DECODE_CACHE_CAPACITY / scale),
            beam_prefixes: BeamPrefixCache::default(),
            fast_bigram: None,
            fast_beam_prefixes: None,
            fast_span_cache: None,
            nine_key_segments: Vec::new(),
            fast_span_hashes: Vec::new(),
            #[cfg(any(test, feature = "sentence-prototype"))]
            compact_sentence: false,
            rerankers: Vec::new(),
            sentence_scorer: Default::default(),
            beam_model_memo: RefCell::default(),
            beam_model_owner: None,
            beam_model_segments: Vec::new(),
            collocation_db: None,
            sentence_alternatives: false,
            sentence_pool: 0,
            sentence_association: SentenceAssociationOptions::default(),
            english_mixed_candidates: false,
            english_dictionary: None,
            first_page_rows: FirstPageRows::default(),
            rescoring_context: String::new(),
            pinyin_segmentation: String::new(),
            alternative_segmentations: Vec::new(),
            current_autocorrect_types: 0,
            key_touches: Vec::new(),
            touch_input: String::new(),
            key_geometry: None,
            touch_tuning: TouchTuning::default(),
            lead_allowed: false,
            overlay,
            cache_generation: 0,
        };
        dictionary.reset_cache_if_database_changed();
        dictionary
    }

    /// `query_exact`, the fuzzy merge and letter-count sort, then autocorrect marking (QD:1711-1735). `segmentation` may be empty.
    pub fn query(
        &mut self,
        raw: &str,
        segmentation: &str,
        autocorrect_types: u32,
        fuzzy: FuzzyPinyinOptions,
    ) -> Vec<WordItem> {
        self.query_with_local_mlp(raw, segmentation, autocorrect_types, fuzzy, true)
    }

    fn query_with_local_mlp(
        &mut self,
        raw: &str,
        segmentation: &str,
        autocorrect_types: u32,
        fuzzy: FuzzyPinyinOptions,
        local_mlp: bool,
    ) -> Vec<WordItem> {
        let _stage = self
            .database
            .has_mmap()
            .then(|| cancellation::Scope::phase(2));
        let mut result = self.query_exact(raw, segmentation, autocorrect_types);
        #[cfg(test)]
        mmap_tests::AFTER_EXACT.with(|hook| {
            if let Some(hook) = hook.borrow_mut().take() {
                hook();
            }
        });
        let exact_cancelled = cancellation::cancelled();
        if fuzzy.rules != 0 && !raw.is_empty() && !cancellation::cancelled() {
            // Fuzzy rows are merged here, not in `query_exact`, so the ordinary cache slots stay free of preference-specific rows. The split is of the request's own segmentation, not the normalised one, so a typed `lue` expands under `lue` (quanpin.md §6).
            let normalized_segments = if segmentation.is_empty() {
                self.resolve_segments(raw, segmentation)
            } else {
                Vec::new()
            };
            let typed = fuzzy_segmentation(segmentation, &normalized_segments);
            let rows = self.fuzzy_candidates(typed.as_ref(), fuzzy);
            // 同词的字面前缀不能遮住覆盖更多输入的模糊整词。
            merge_series_by_coverage(&mut result, rows);
            let journal = (!self.read_only).then(|| self.paths.user(USER_JOURNAL));
            promote_learned_fuzzy_rows(&mut result, journal.as_deref().unwrap_or(Path::new("")));
            yield_stand_in_sentence_to_fuzzy_rows(&mut result);
            lead_whole_fuzzy_before_completion(&mut result, raw);
            // 按字母数重排会把多一个字母的删字纠错（shng → shang）排回字面简拼整词前面，哪怕模糊音一行也没查到；纠错在作用时把 `query_exact` 定下的先后和保座再做一遍（#9903）。
            if has_corrected_cut(
                raw,
                &self.pinyin_segmentation,
                &self.alternative_segmentations,
            ) {
                lead_literal_abbreviation_phrases(&mut result, raw, self.abbreviation_kept_seat());
            }
        }
        if self.english_mixed_candidates && !raw.is_empty() && !cancellation::cancelled() {
            self.inject_mixed_english(raw, &mut result);
        }
        if cancellation::cancelled() && !exact_cancelled {
            self.reset_cache();
            result = self.query_exact(raw, segmentation, autocorrect_types);
        }
        if local_mlp && !cancellation::stage1() && !cancellation::cancelled() {
            let options = self.sentence_tables.options(self.sentence_alternatives);
            if let Some(pick) =
                crate::ordering::local_mlp_pick(&result, raw, &self.rescoring_context, &options)
            {
                result[..=pick].rotate_right(1);
            }
        }
        // 即使完整纠错结果返回后才取消，也必须发布纠错来源；模糊合并同样在标记之前完成。
        mark_autocorrect_candidates(
            &mut result,
            raw,
            &self.pinyin_segmentation,
            &self.alternative_segmentations,
        );
        result
    }

    /// 九键专用词库在只读 mmap 下适度放宽跨度、整句与单段行缓存，避免单次刷新 24 条切分互相驱逐，
    /// 同时把常驻内存控制在 ~1.5 MiB 内，不影响 26 键只读会话的内存门槛。
    pub(crate) fn configure_nine_key_caches(&mut self) {
        if !self.database.has_mmap() {
            return;
        }
        self.mobile_prefix_pages = None;
        self.cache = FifoCache::new(128);
        self.series_cache = FifoCache::new(32);
        self.segmentation_cache = FifoCache::new(64);
        self.resolution_cache = FifoCache::new(64);
        self.lattice_span_cache = FifoCache::new(1024);
        self.segment_row_cache = FifoCache::new(256);
        self.sentence_decode_cache = FifoCache::new(256);
        self.fast_bigram = Some(FastBigramCache::default());
        self.fast_beam_prefixes = Some(FastBeamPrefixCache::default());
        self.fast_span_cache = Some(FifoCache::new(1024));
        #[cfg(any(test, feature = "sentence-prototype"))]
        {
            self.compact_sentence = false;
        }
    }

    /// 全拼整句会话直接复用已校验的共享只读映射与二/三元表，省去文件打开、锁探查、英文词表及无用纠错/模糊缓存分配。
    #[cfg(any(test, feature = "sentence-prototype"))]
    pub(crate) fn from_sentence_shared(
        paths: &RuntimePaths,
        store: Arc<crate::dictionary::pinyin_mmap::MmapPinyinStore>,
        bigram: Arc<crate::lattice::ngram::NgramTable>,
        trigram: Arc<crate::lattice::ngram::NgramTable>,
        lean: bool,
        mobile_recall: bool,
    ) -> Self {
        // 仅缩短移动端完整解码结果的 FIFO，不缩短用于逐键续算的前缀缓存。
        // 键入长句后清空时最多释放 8 组完整结果，常用的短距离退格仍可命中。
        let decode_capacity = if !lean {
            128
        } else if mobile_recall && crate::dictionary::fast_space_enabled() {
            8
        } else {
            32
        };
        let database = PinyinDatabase::from_shared_mmap(store);
        let sentence_tables =
            SentenceNgramTables::from_shared(bigram, trigram, database.offensive_words());
        let journal = std::path::PathBuf::new();
        let personal = PersonalNgramStore::for_journal(&journal);
        let personal_version = personal.version();
        let typo_profile = PersonalTypoProfile::shared(&journal);
        let typo_generation = typo_profile.generation();
        let mut dictionary = Self {
            database,
            read_only: true,
            paths: paths.clone(),
            extra_english_mmap: None,
            sentence_tables,
            typo_profile,
            typo_generation,
            personal,
            personal_version,
            personal_scored_keys: HashSet::new(),
            cache: FifoCache::new(if lean { 16 } else { 64 }),
            mobile_prefix_pages: None,
            series_cache: FifoCache::new(if lean { 4 } else { 16 }),
            segmentation_cache: FifoCache::new(if lean { 32 } else { 64 }),
            resolution_cache: FifoCache::new(64),
            fuzzy_cache: FifoCache::new(1),
            typo_span_cache: FifoCache::new(1),
            typo_edit_cache: EditWindowCache::new(1),
            lattice_span_cache: FifoCache::new(if lean { 32 } else { 256 }),
            segment_row_cache: FifoCache::new(if lean { 128 } else { 256 }),
            longer_row_cache: FifoCache::new(8),
            fuzzy_row_cache: FifoCache::new(1),
            row_cache_version: None,
            row_cache_batch: None,
            bigram_memo: RefCell::default(),
            sentence_decode_cache: FifoCache::new(decode_capacity),
            beam_prefixes: BeamPrefixCache::default(),
            fast_bigram: Some(FastBigramCache::with_slots(4096)),
            fast_beam_prefixes: Some(FastBeamPrefixCache::with_capacity(8)),
            fast_span_cache: Some(FifoCache::new(if lean { 160 } else { 512 })),
            nine_key_segments: Vec::new(),
            fast_span_hashes: Vec::new(),
            compact_sentence: lean,
            rerankers: Vec::new(),
            sentence_scorer: Default::default(),
            beam_model_memo: RefCell::default(),
            beam_model_owner: None,
            beam_model_segments: Vec::new(),
            collocation_db: None,
            sentence_alternatives: false,
            sentence_pool: 0,
            sentence_association: SentenceAssociationOptions::default(),
            english_mixed_candidates: false,
            english_dictionary: None,
            first_page_rows: FirstPageRows::default(),
            rescoring_context: String::new(),
            pinyin_segmentation: String::new(),
            alternative_segmentations: Vec::new(),
            current_autocorrect_types: 0,
            key_touches: Vec::new(),
            touch_input: String::new(),
            key_geometry: None,
            touch_tuning: TouchTuning::default(),
            lead_allowed: false,
            overlay: SharedUserOverlay::default(),
            cache_generation: 0,
        };
        dictionary.reset_cache_if_database_changed();
        dictionary
    }

    #[cfg(any(test, feature = "sentence-prototype"))]
    pub(crate) fn trim_sentence_caches(&mut self) {
        if !self.compact_sentence {
            return;
        }
        self.series_cache.clear();
        self.sentence_decode_cache.clear();
        self.clear_beam_prefixes();
        if let Some(prefixes) = &mut self.fast_beam_prefixes {
            prefixes.clear();
        }
        *self.bigram_memo.borrow_mut() = BigramMemo::default();
    }

    /// 九键只读直通路径查询的回调条目：词典原始行只借用缓存，整句行移交所有权。
    /// `queried_prefixes` 记录各前缀已发出的 `(行数, 最大路径音节数 full_len)`；只有当本次路径
    /// 音节数不超过已访问的最大 `full_len` 时才可安全跳过，避免短路径先访问前缀后遮蔽长路径下的补全词。
    pub(crate) fn visit_nine_key_path(
        &mut self,
        locked: &[String],
        path: &[String],
        key: &str,
        queried_prefixes: &mut HashMap<String, (usize, usize)>,
        mut visit: impl FnMut(NineKeyPathRow<'_>),
    ) {
        if key.is_empty() || cancellation::cancelled() {
            return;
        }
        let _stage = (self.database.has_mmap() && cancellation::is_active())
            .then(|| cancellation::Scope::phase(2));
        if cancellation::cancelled() {
            return;
        }
        self.current_autocorrect_types = 0;
        self.validate_row_caches();
        let mut segments = std::mem::take(&mut self.nine_key_segments);
        let total_segments = locked.len() + path.len();
        segments.truncate(total_segments);
        for (idx, src) in locked.iter().chain(path.iter()).enumerate() {
            if let Some(dst) = segments.get_mut(idx) {
                dst.clear();
                dst.push_str(src);
            } else {
                segments.push(src.clone());
            }
        }
        let mut normalized = false;
        for segment in &mut segments {
            let before_len = segment.len();
            let before_second = segment.as_bytes().get(1).copied();
            normalize_umlaut_aliases(std::slice::from_mut(segment));
            if segment.len() != before_len || segment.as_bytes().get(1).copied() != before_second {
                normalized = true;
            }
        }
        let normalized_owned = normalized.then(|| join_segments(&segments));
        let full_key = normalized_owned.as_deref().unwrap_or(key);

        let full_len = segments.len();
        let mut partial_segmentation = full_key;
        let mut emitted_rows = 0usize;
        let mut skipped_prefix_rows = 0usize;
        for count in (1..=full_len).rev() {
            if cancellation::cancelled() {
                self.nine_key_segments = segments;
                return;
            }
            if count < full_len {
                partial_segmentation = partial_segmentation
                    .rsplit_once('\'')
                    .map_or("", |(prefix, _)| prefix);
            }
            if let Some(&(prev_count, prev_max_full_len)) =
                queried_prefixes.get(partial_segmentation)
            {
                if prev_max_full_len >= full_len {
                    skipped_prefix_rows = skipped_prefix_rows.saturating_add(prev_count);
                    continue;
                }
            }
            let partial = &segments[..count];
            let rows = self.cached_segment_rows(partial, partial_segmentation);
            let row_count = rows.len();
            for row in rows {
                visit(NineKeyPathRow::Dict(row, partial_segmentation));
            }
            emitted_rows = emitted_rows.saturating_add(row_count);
            queried_prefixes.insert(partial_segmentation.to_owned(), (row_count, full_len));
        }

        if segments.len() >= 2 && Self::lattice_accepts_incomplete_segments(&segments) {
            let mut sentence_rows = Vec::new();
            if self.fast_bigram.is_some()
                && self.fast_beam_prefixes.is_some()
                && self.fast_span_cache.is_some()
                && self.rerankers.is_empty()
                && self.sentence_scorer.0.is_none()
                && (self.collocation_db.is_none()
                    || self.sentence_association.collocation_weight == 0.0)
            {
                self.merge_nine_key_sentences_fast(&mut sentence_rows, full_key, &segments, None);
            } else {
                self.merge_sentences_with_mode(
                    &mut sentence_rows,
                    key,
                    full_key,
                    &segments,
                    SentenceTypoMode::Disabled,
                );
            }
            for item in sentence_rows {
                visit(NineKeyPathRow::Sentence(item));
            }
        }

        if !cancellation::cancelled()
            && emitted_rows.saturating_add(skipped_prefix_rows) < SPARSE_FALLBACK_THRESHOLD
        {
            for fallback in sparse_pinyin_fallback_segments(&segments) {
                if fallback.is_empty() {
                    continue;
                }
                let fallback_segmentation = join_segments(&fallback);
                let rows = self.cached_segment_rows(&fallback, &fallback_segmentation);
                for row in rows {
                    visit(NineKeyPathRow::Dict(row, &fallback_segmentation));
                }
            }
        }
        self.nine_key_segments = segments;
    }

    /// 实验会话复用按音节查词的缓存和只读词图。此处只接收已解出的完整全拼。
    #[cfg(any(test, feature = "sentence-prototype"))]
    pub(crate) fn set_compact_sentence(&mut self, enabled: bool) {
        if self.compact_sentence == enabled {
            return;
        }
        self.compact_sentence = enabled;
        self.series_cache.clear();
        self.sentence_decode_cache.clear();
        self.clear_beam_prefixes();
    }

    #[cfg(any(test, feature = "sentence-prototype"))]
    pub(crate) fn sentence_alternatives_for(
        &mut self,
        reading: &str,
        limit: Option<usize>,
    ) -> Vec<WordItem> {
        let mut segments = std::mem::take(&mut self.nine_key_segments);
        let count = reading.split('\'').count();
        let mut iter = reading.split('\'');
        for slot in segments.iter_mut().take(count) {
            if let Some(part) = iter.next() {
                slot.clear();
                slot.push_str(part);
            }
        }
        for part in iter {
            segments.push(String::from(part));
        }
        segments.truncate(count);
        let mut rows = Vec::new();
        if self.fast_span_cache.is_some() && has_only_complete_pinyin_segments(&segments) {
            self.merge_nine_key_sentences_fast(&mut rows, reading, &segments, limit);
        }
        self.nine_key_segments = segments;
        rows
    }

    /// 九键只读直通整句解码：使用零拷贝借用图、直映二元缓存与借用前缀束缓存。
    fn merge_nine_key_sentences_fast(
        &mut self,
        result: &mut Vec<WordItem>,
        typed: &str,
        segments: &[String],
        limit: Option<usize>,
    ) {
        if cancellation::stage1() || cancellation::cancelled() {
            return;
        }
        if !self.sentence_association.word_lattice {
            return;
        }
        let personal = Arc::clone(&self.personal);
        let model = personal.model();
        let mut options = self.sentence_tables.options(self.sentence_alternatives);
        options.nbest = options.nbest.max(self.sentence_pool);
        // 只限制实验全拼的同音展开。配置切换时已清空整句、词边及前缀缓存。
        // 主解码的三错预算、六个不同前驱和最终备选条数均不变。
        #[cfg(any(test, feature = "sentence-prototype"))]
        if self.compact_sentence {
            options.beam = options.beam.min(16);
            options.span_limit = options.span_limit.min(12);
            options.max_phrase_syllables = options.max_phrase_syllables.min(6);
        }
        // emit 另行限制要复制成字符串的行数，不能把未投影的缓存路径删掉。
        if let Some(limit) = limit {
            if options.emit == 0 {
                options.emit = limit;
            }
        }
        options.include_lattice_best = true;
        options.include_collocation_best = false;
        options.show_next_on_duplicate = self.sentence_association.show_next_on_duplicate;
        options.personal = Some(&*model);
        options.opens_sentence = crate::lattice::decode::opens_sentence(&self.rescoring_context);

        let personal_version = personal.version();
        let decode_key = sentence_decode_key_with_touch(
            segments,
            0,
            SentenceTypoMode::Disabled,
            options.opens_sentence,
            None,
            None,
        );
        let cached = self
            .sentence_decode_cache
            .get_ref(&decode_key)
            .filter(|cached| cached.personal_version == personal_version);
        if let Some(cached) = cached {
            merge_decoded_borrowed(
                result,
                segments,
                typed,
                &options,
                &mut self.rerankers,
                &self.rescoring_context,
                &cached.decoded,
            );
        } else {
            let span_limit = options.span_limit;
            let max_len = options.max_phrase_syllables.max(1);
            let span_count = lattice_span_count(segments.len(), max_len);
            let fast_cap = self.fast_span_cache.as_ref().map_or(0, FifoCache::capacity);
            let paths = if span_count <= fast_cap {
                let fast_spans = self.fast_span_cache.as_mut().expect("fast span cache");
                let mut hashes = std::mem::take(&mut self.fast_span_hashes);
                warm_fast_span_cache(
                    &self.database,
                    fast_spans,
                    segments,
                    span_limit,
                    max_len,
                    &options,
                    &mut hashes,
                );
                let fast_spans = self.fast_span_cache.as_ref().expect("fast span cache");
                let mut hash_cursor = 0usize;
                let mut lookup = |start: usize, end: usize| -> &[FastSpanEdge] {
                    let hash = hashes[hash_cursor];
                    hash_cursor += 1;
                    let span = &segments[start..end];
                    fast_spans
                        .get_ref(&hash)
                        .filter(|cached| {
                            cached.span_limit == span_limit && span_key_matches(&cached.span, span)
                        })
                        .map_or(&[], |cached| cached.edges.as_slice())
                };
                let bigram_cache = self.fast_bigram.as_mut().expect("fast bigram initialized");
                let beam_cache = self
                    .fast_beam_prefixes
                    .as_mut()
                    .expect("fast beam cache initialized");
                let decoded_paths = decode_lattice_fast(
                    segments,
                    &mut lookup,
                    &options,
                    bigram_cache,
                    beam_cache,
                    personal_version,
                );
                self.fast_span_hashes = hashes;
                decoded_paths
            } else {
                let database = &self.database;
                let lattice_spans = &mut self.lattice_span_cache;
                let mut lookup = |span: &[String]| {
                    cached_lattice_span(database, lattice_spans, span, span_limit)
                };
                let mut resume = BeamResume {
                    syllables: segments,
                    cache: &mut self.beam_prefixes,
                    personal_version,
                };
                decode_lattice(segments, &mut lookup, &options, None, Some(&mut resume))
                    .map(|decoded| decoded.paths)
                    .unwrap_or_default()
            };
            let decoded = DecodedSentences { paths, typo: None };
            if !cancellation::cancelled() {
                self.sentence_decode_cache.insert(
                    decode_key,
                    CachedDecode {
                        personal_version,
                        decoded: decoded.clone(),
                    },
                );
            }
            merge_decoded(
                result,
                segments,
                typed,
                &options,
                &mut self.rerankers,
                &self.rescoring_context,
                decoded,
            );
        }
    }

    /// 借用或填充 `segment_row_cache`，供九键零拷贝直通路径使用。
    fn cached_segment_rows(&mut self, segments: &[String], segmentation: &str) -> &[DictRow] {
        if segments.len() == 1 && segments[0].len() == 1 {
            let key_bytes = [1, segments[0].as_bytes()[0]];
            let cache_key =
                std::str::from_utf8(&key_bytes).expect("单字节音节与缓存前缀必须是 ASCII");
            if self.segment_row_cache.get_ref_by(cache_key).is_none() {
                let rows = self
                    .database
                    .query_initial(&segments[0], INITIAL_CANDIDATE_LIMIT);
                self.segment_row_cache
                    .insert(format!("\u{1}{}", segments[0]), rows);
            }
            return self
                .segment_row_cache
                .get_ref_by(cache_key)
                .map_or(&[], Vec::as_slice);
        }
        if self.segment_row_cache.get_ref_by(segmentation).is_none() {
            let rows = self.database.query_segments_keyed_flat(
                segments,
                UNLIMITED_ROWS,
                QuerySource::Quanpin,
            );
            self.segment_row_cache.insert(segmentation.to_owned(), rows);
        }
        self.segment_row_cache
            .get_ref_by(segmentation)
            .map_or(&[], Vec::as_slice)
    }

    /// 九键同步借用完整行筛选；只有核对失效后的系列热页允许提前排名。
    pub(crate) fn query_filtered_rows(
        &mut self,
        raw: &str,
        segmentation: &str,
        fuzzy: FuzzyPinyinOptions,
        mut keep: impl FnMut(&WordItem, bool) -> bool,
    ) -> Vec<WordItem> {
        if fuzzy.rules != 0 {
            // 模糊合并的去重和站位必须先完成，避免被筛掉的词让另一条同文行复活。
            let mut rows = self.query_with_local_mlp(raw, segmentation, 0, fuzzy, false);
            rows.retain(|row| keep(row, false));
            return rows;
        }
        // 九键经 `query_filtered_rows` 逐切分查询：只读 mmap 下跳过阶段一重复快查，仍保持阶段二协作取消。
        let _stage = (self.database.has_mmap() && cancellation::is_active())
            .then(|| cancellation::Scope::phase(2));
        let mut result = self.query_exact_full(
            raw,
            segmentation,
            0,
            ColdRows::Borrow,
            |_| {},
            |rows, cached| {
                match rows {
                    Cow::Owned(mut rows) => {
                        rows.retain(|row| keep(row, cached));
                        ProjectedRows::Selected(rows)
                    }
                    Cow::Borrowed(rows) => {
                        if !cached {
                            // 谓词全部成功前不淘汰缓存；全留时留给外层复用旧页复制。
                            let Some(rejected) = rows.iter().position(|row| !keep(row, false))
                            else {
                                return ProjectedRows::All;
                            };
                            let mut result = Vec::with_capacity(rows.len());
                            result.extend_from_slice(&rows[..rejected]);
                            result.extend(
                                rows[rejected + 1..]
                                    .iter()
                                    .filter(|row| keep(row, false))
                                    .cloned(),
                            );
                            return ProjectedRows::Selected(result);
                        }
                        // 容器预留完整行数，只跳过拒绝行的字段复制。
                        let mut result = Vec::with_capacity(rows.len());
                        result.extend(rows.iter().filter(|row| keep(row, cached)).cloned());
                        ProjectedRows::Selected(result)
                    }
                }
            },
        );
        if cancellation::cancelled() {
            return result;
        }
        mark_autocorrect_candidates(
            &mut result,
            raw,
            &self.pinyin_segmentation,
            &self.alternative_segmentations,
        );
        result
    }

    /// 旧筛选接口只供冻结刷新与既有分配对照使用。
    #[cfg(test)]
    pub(crate) fn query_filtered(
        &mut self,
        raw: &str,
        segmentation: &str,
        fuzzy: FuzzyPinyinOptions,
        mut keep: impl FnMut(&str, &str, &str, bool) -> bool,
    ) -> Vec<WordItem> {
        self.query_filtered_rows(raw, segmentation, fuzzy, |row, _| {
            keep(&row.word, &row.pinyin, &row.canonical_pinyin, row.fuzzy)
        })
    }

    /// 个人上下文模型的只读视图（与同一份用户日志上的输入会话共用）。九键查一次简拼时取一次，按 `PersonalNgram::word_count` 把用户用过的简拼词排到前面（#6185）；拿着它时不要记录新的使用，记录要写锁。
    pub fn personal_model(&self) -> RwLockReadGuard<'_, PersonalNgram> {
        self.personal.model()
    }

    /// 把选中的词记进个人上下文模型，26 键也写进同一份。九键选词时调用（#6185）；只开放记录这一个写操作，不交出整个存储。
    pub fn record_personal_use(&self, transitions: &[PersonalTransition]) -> Result<()> {
        self.personal.record(transitions)
    }

    /// 简拼 `codes`（同样长度，一个字母一个音节）对应的词条，按权重从高到低最多 `limit` 行，见 `PinyinDatabase::query_jianpin_codes`。`pinyin` 和 `canonical_pinyin` 都是词条的全拼键，用户自己加的词（学习写进词库的整句、自造词）也在里面。
    pub fn query_jianpin_codes(&self, codes: &[String], limit: usize) -> Vec<WordItem> {
        initial_items(self.database.query_jianpin_codes(codes, limit))
    }

    /// 每张首字母表各取前 `table_limit` 行、合起来不再截断的简拼查询，见 `PinyinDatabase::query_jianpin_codes_per_table`。
    pub fn query_jianpin_codes_per_table(
        &self,
        codes: &[String],
        table_limit: usize,
    ) -> Vec<WordItem> {
        initial_items(
            self.database
                .query_jianpin_codes_per_table(codes, table_limit),
        )
    }

    /// 首字母的 24 行候选展开为全部行（QD:506-558），同时更新行缓存与产生该列表的查询槽。
    pub fn expand_initial_candidates(
        &mut self,
        raw: &str,
        segmentation: &str,
        autocorrect_types: u32,
        code: &str,
        candidates: &mut Vec<WordItem>,
    ) -> bool {
        if code.len() != 1 {
            return false;
        }
        let is_limited_initial =
            |item: &WordItem| item.source == CandidateSource::Database && item.pinyin == code;
        let limited_count = candidates
            .iter()
            .filter(|item| is_limited_initial(item))
            .count();
        // Exactly the cap: fewer rows means the initial has nothing more to give.
        if limited_count != INITIAL_CANDIDATE_LIMIT {
            return false;
        }
        let expanded = matched_items(self.database.query_initial(code, UNLIMITED_ROWS), code);
        self.merge_initial_candidates(
            raw,
            segmentation,
            autocorrect_types,
            code,
            candidates,
            expanded,
        )
    }

    /// 辅助码使用完整基础候选，不依赖屏幕上恰有 24 行；筛选后的结果不写回普通拼音缓存。
    pub(super) fn complete_initial_candidates(
        &mut self,
        raw: &str,
        segmentation: &str,
        autocorrect_types: u32,
        candidates: &mut Vec<WordItem>,
    ) {
        debug_assert_eq!(raw.len(), 1);
        self.validate_row_caches();
        let key_bytes = [2, raw.as_bytes()[0]];
        let key = std::str::from_utf8(&key_bytes).expect("单字母拼音必须是 ASCII");
        let expanded = if let Some(rows) = self.segment_row_cache.get_ref_by(key) {
            let present = candidates
                .iter()
                .filter(|item| item.source == CandidateSource::Database && item.pinyin == raw)
                .count();
            if rows.len() <= present {
                return;
            }
            matched_items(rows.iter().cloned(), raw)
        } else {
            let rows = self.database.query_initial(raw, UNLIMITED_ROWS);
            let expanded = matched_items(rows.iter().cloned(), raw);
            self.segment_row_cache.insert(key.to_owned(), rows);
            expanded
        };
        self.merge_initial_candidates(
            raw,
            segmentation,
            autocorrect_types,
            raw,
            candidates,
            expanded,
        );
    }

    /// 手动展开与辅助码补查共用词典行替换及基础缓存回写，保留其他来源候选的原有站位。
    fn merge_initial_candidates(
        &mut self,
        raw: &str,
        segmentation: &str,
        autocorrect_types: u32,
        code: &str,
        candidates: &mut Vec<WordItem>,
        expanded: Vec<WordItem>,
    ) -> bool {
        let is_limited_initial =
            |item: &WordItem| item.source == CandidateSource::Database && item.pinyin == code;
        let limited_count = candidates
            .iter()
            .filter(|item| is_limited_initial(item))
            .count();
        if expanded.len() <= limited_count {
            return false;
        }
        let first_limited = candidates.iter().position(is_limited_initial).unwrap_or(0);
        candidates.reserve_exact(expanded.len() - limited_count);
        let mut removed = 0;
        candidates.retain(|item| {
            if is_limited_initial(item) {
                removed += 1;
                false
            } else {
                true
            }
        });
        debug_assert_eq!(removed, limited_count);
        candidates.splice(first_limited..first_limited, expanded.iter().cloned());
        self.cache.insert(code.to_string(), expanded.into());
        // 按参考规则写入不带 `C:` 的槽（QD:554）：单字母不纠错。根据调用方查询重算键，避免第二次光标前缀查询把整段输入的展开列表写入自己的槽。
        let touch_sig = self.touch_signature(raw);
        let cache_key =
            self.project_resolution(raw, segmentation, autocorrect_types, |resolution| {
                series_cache_key(raw, &resolution.segmentation, autocorrect_types)
            });
        let key = self.series_slot_for(&cache_key, touch_sig.as_deref());
        self.series_cache.insert(key, candidates.clone());
        true
    }

    /// 切分的模糊候选按规则与读法缓存（QD:1680-1709），双拼也复用该路径。
    pub fn fuzzy_candidates(
        &mut self,
        segmentation: &str,
        options: FuzzyPinyinOptions,
    ) -> Vec<WordItem> {
        if options.rules == 0 || !self.database.is_open() {
            return Vec::new();
        }
        self.reset_cache_if_database_changed();
        let hash = fuzzy_cache_hash(options.rules, segmentation);
        if let Some(cached) = self.fuzzy_cache.get_ref(&hash) {
            if fuzzy_cache_key_matches(cached, options.rules, segmentation) {
                return cached.candidates.clone();
            }
        }
        self.validate_row_caches();
        let segments: Vec<CountedSyllable<'_>> = if segmentation.is_empty() {
            Vec::new()
        } else {
            let count = segmentation.bytes().filter(|&byte| byte == b'\'').count() + 1;
            let mut segments = Vec::with_capacity(count);
            let mut combinations = 1usize;
            segments.extend(segmentation.split('\'').map(|text| {
                combinations = combinations.saturating_mul(fuzzy_variant_count(text, options));
                CountedSyllable { text, combinations }
            }));
            segments
        };
        let mut result = Vec::new();
        let mut budget = FUZZY_PATH_BUDGET;
        let mut typed = segmentation;
        for count in (1..=segments.len()).rev() {
            if cancellation::cancelled() {
                break;
            }
            if budget <= 1 {
                break;
            }
            if count < segments.len() {
                typed = typed.rsplit_once('\'').map_or("", |(prefix, _)| prefix);
            }
            let combinations = segments[count - 1].combinations;
            // 每个音节都只有原读法：展开不出路径，原来也是展开后发现为空就跳过，行缓存里不会有这一项。
            if combinations <= 1 {
                continue;
            }
            let prefix = &segments[..count];
            let limit = FUZZY_SEGMENTATION_LIMIT.min(budget);
            let key_limit = fuzzy_row_key_limit(combinations, limit);
            // 行缓存的键（规则、归一后的上限、这段读音）已经定下了路径，命中时按记下的路径条数扣预算，不再展开路径；九键开着模糊音时每键要走二三十条切分，展开路径是模糊音多出来的开销里的一大块（#10457）。
            let uncached = match append_cached_fuzzy_rows(
                &mut self.fuzzy_row_cache,
                options.rules,
                key_limit,
                typed,
                &mut result,
            ) {
                Ok(path_count) => {
                    budget -= path_count;
                    continue;
                }
                Err(uncached) => uncached,
            };
            let paths = fuzzy_segmentations(prefix, options, limit);
            debug_assert_eq!(paths.len(), combinations.min(limit) - 1);
            budget -= paths.len();
            append_queried_fuzzy_rows(
                &self.database,
                &mut self.fuzzy_row_cache,
                &paths,
                options.rules,
                key_limit,
                uncached,
                &mut result,
            );
        }
        self.fuzzy_cache.insert(
            hash,
            CachedFuzzyCandidates {
                rules: options.rules,
                segmentation: segmentation.to_owned(),
                candidates: result.clone(),
            },
        );
        result
    }

    /// `replace_online_candidate_batch` on the series cache slot of `(raw, segmentation, autocorrect_types)` (QD:1737-1773).
    pub fn insert_online_words(
        &mut self,
        raw: &str,
        segmentation: &str,
        autocorrect_types: u32,
        words: &[String],
        source: CandidateSource,
    ) -> bool {
        if raw.is_empty() || words.is_empty() {
            return false;
        }
        // 按查询原规则重算键，使候选写入下次刷新读取的槽。
        let touch_sig = self.touch_signature(raw);
        let cache_key =
            self.project_resolution(raw, segmentation, autocorrect_types, |resolution| {
                match resolution {
                    Cow::Borrowed(resolution) => resolution.cache_key.clone(),
                    Cow::Owned(resolution) => resolution.cache_key,
                }
            });
        let key = self.series_slot_for(&cache_key, touch_sig.as_deref());
        if let Some(list) = self.series_cache.get_mut(&key) {
            return replace_cached_online_candidate_batch(list, raw, words, source);
        }
        let mut list = Vec::new();
        if !replace_online_candidate_batch(&mut list, raw, words, source) {
            return false;
        }
        self.series_cache.insert(key, list);
        true
    }

    /// Remove one provider's rows from every cached answer while retaining the other provider and dictionary rows.
    pub fn clear_online_candidates(&mut self, source: CandidateSource) {
        self.series_cache.retain_mut(|_, rows| {
            rows.retain(|item| item.source != source);
            !rows.is_empty()
        });
    }

    pub(crate) fn grid_tail_completions(&self, segments: &[String], key: &str) -> Vec<WordItem> {
        matched_items(
            self.database.query_grid_tail_completions(segments, key),
            key,
        )
    }

    pub fn find_candidate(&self, key: &str, value: &str) -> Option<WordItem> {
        self.database
            .find_weight(key, value)
            .map(|weight| WordItem::new(key, value, weight, CandidateSource::Database, key))
    }

    pub fn knows_han_char(&self, han: &str) -> bool {
        self.database.han_char_exists(han)
    }

    /// `keys`（以 `'` 连接的完整音节）各自最好那一行的权重；没有行的键不出现。滑行输入用它给一笔可能拼出的串排序。
    pub fn best_weights(&self, keys: &[String]) -> HashMap<String, i64> {
        self.database
            .query_exact_keys_per_key(keys, 1)
            .into_iter()
            .filter_map(|(key, rows)| rows.first().map(|row| (key, row.weight)))
            .collect()
    }

    /// 整句改字的候选：读音恰为 `span`（完整音节）的词条，按权重从高到低，至多 `limit` 条。
    pub fn conversion_rows(&mut self, span: &[String], limit: usize) -> Vec<DictRow> {
        self.validate_row_caches();
        cached_lattice_span(&self.database, &mut self.lattice_span_cache, span, limit)
    }

    /// 整句改字的重新转换：与整句候选同一套词网格、n 元表和个人模型，钉住的段原样保留（`decode_pinned`）。
    pub fn convert_pinned(&mut self, syllables: &[String], pins: &[PinnedSpan]) -> Vec<PinnedSpan> {
        self.validate_row_caches();
        let personal = Arc::clone(&self.personal);
        let model = personal.model();
        let mut options = self.sentence_tables.options(false);
        options.personal = Some(&*model);
        options.bigram_memo = Some(&self.bigram_memo);
        let span_limit = options.span_limit;
        let database = &self.database;
        let lattice_spans = &mut self.lattice_span_cache;
        let mut lookup =
            |span: &[String]| cached_lattice_span(database, lattice_spans, span, span_limit);
        decode_pinned(syllables, &mut lookup, &options, pins)
    }

    /// Umlaut-normalised canonical key, one complete syllable per Han character, no re-cut; an existing row is OK without a journal write (QD:1215-1268).
    #[cfg(test)]
    pub fn create_word_from_canonical_pinyin(&mut self, pinyin: &str, word: &str) -> Result<()> {
        self.create_word_from_canonical_pinyin_with(pinyin, word, true)
    }

    pub(crate) fn create_word_from_canonical_pinyin_with(
        &mut self,
        pinyin: &str,
        word: &str,
        user_inserted: bool,
    ) -> Result<()> {
        // Online rows arrive with the typed spelling; they are stored under the nve/lve/ju keys queries resolve to.
        let mut segments = split_segments(pinyin);
        normalize_umlaut_aliases(&mut segments);
        // The caller gave an explicit segmentation, and these checks already prove one complete syllable per character. Validating through a re-cut would erase the boundaries and cut qi'e'huan as qie'huan, rejecting a valid phrase.
        if segments.is_empty()
            || segments.len() != count_han_chars(word)
            || segments
                .iter()
                .any(|segment| segment.is_empty() || !is_complete_pinyin_input(segment))
        {
            return Err(EngineError::invalid(ENTRY_REJECTED));
        }
        self.insert_new_word(&join_segments(&segments), word, user_inserted)
    }

    /// A change clears the row and series caches.
    pub fn set_sentence_alternatives(&mut self, enabled: bool) {
        if self.sentence_alternatives == enabled {
            return;
        }
        self.sentence_alternatives = enabled;
        if let Some(pages) = self.mobile_prefix_pages.as_mut() {
            pages.clear();
        }
        // The cached lists were assembled under the previous answer.
        self.cache.clear();
        self.series_cache.clear();
        self.sentence_decode_cache.clear();
        self.clear_beam_prefixes();
    }

    /// 整句读法条数下限（[`crate::Session::set_sentence_pool`]）。改了就清掉按旧条数解出、拼好的整句和整条答案，同 `set_sentence_alternatives`；按切分查出的词库行与它无关，留着。
    pub fn set_sentence_pool(&mut self, paths: usize) {
        if self.sentence_pool == paths {
            return;
        }
        self.sentence_pool = paths;
        self.series_cache.clear();
        self.sentence_decode_cache.clear();
        self.clear_beam_prefixes();
    }

    /// 首页行数只决定补全词是按权重并进来还是接在整组末尾；改了就清掉按旧门槛组装的整条答案（照 `set_sentence_alternatives`）。`cache` 存的是按切分查出来的词库行，补全词是查完它才并进来的，所以这里动不了它，清掉只会白白丢掉 128 行、再查一次 SQLite。
    pub fn set_first_page_rows(&mut self, rows: FirstPageRows) {
        if self.first_page_rows == rows {
            return;
        }
        self.first_page_rows = rows;
        self.series_cache.clear();
    }

    pub fn set_english_mixed_candidates(&mut self, enabled: bool) {
        if self.english_mixed_candidates == enabled {
            return;
        }
        self.english_mixed_candidates = enabled;
        self.series_cache.clear();
    }

    /// 全辅音输入里原来打头的纠错候选最多退到的座位：首页最后一个，最小为 1（`lead_literal_abbreviation_phrases`）。
    fn abbreviation_kept_seat(&self) -> usize {
        self.first_page_rows.get().saturating_sub(1).max(1)
    }

    /// Loads the keyboard sentence model from the resource bundle when its switch is on. The desktop model is not the engine's: only the runtime's settled reranker runs it. A change resets the caches (neural-association.patch:2667-2682), as shuangpin does, so a cached online row does not come back after the options are switched away and back.
    pub fn set_sentence_association(&mut self, options: SentenceAssociationOptions) {
        if self.sentence_association == options {
            return;
        }
        // 模型路径为空或不可载时回退 `None`：与 `msime-bigram.bin` 缺失的既有降级一致。
        self.collocation_db = if options.collocation_model.as_os_str().is_empty() {
            None
        } else {
            crate::lattice::octagram::GramDb::shared(&options.collocation_model)
        };
        self.sentence_association = options.clone();
        self.rerankers.clear();
        if options.neural_keyboard {
            if let Some(model) = shared_sentence_model(&self.paths.resource(NEURAL_MODEL_KEYBOARD))
            {
                self.rerankers
                    .push(NeuralReranker::new(CandidateSource::NeuralKeyboard, model));
            }
        }
        self.reset_cache();
    }

    /// Keeps the part of the committed text the rerankers read; while they run it is part of every series slot (`series_slot`).
    pub fn set_rescoring_context(&mut self, context: &str) {
        // The models only ever see the last `CONTEXT_CHARACTERS`, so committed text beyond that window changes nothing.
        let trimmed = last_characters(context, CONTEXT_CHARACTERS);
        if self.rescoring_context != trimmed {
            self.rescoring_context = trimmed.to_string();
            self.beam_model_memo.borrow_mut().clear();
        }
    }

    /// 拼整句时给前缀打分的模型，见 [`crate::ordering::SentenceScorer`]。换了（按指针比较）就清掉按旧模型解出的整句；模型分备忘只在换成另一个模型时清掉，拿掉模型时留着，见 `beam_model_owner`。
    pub fn set_sentence_scorer(&mut self, scorer: &crate::ordering::SentenceScorerHandle) {
        if self.sentence_scorer == *scorer {
            return;
        }
        self.sentence_scorer = scorer.clone();
        self.series_cache.clear();
        self.sentence_decode_cache.clear();
        self.clear_beam_prefixes();
        if let Some(model) = &scorer.0 {
            let model = Arc::downgrade(model);
            if !self
                .beam_model_owner
                .as_ref()
                .is_some_and(|owner| owner.ptr_eq(&model))
            {
                self.beam_model_owner = Some(model);
                self.beam_model_memo.borrow_mut().clear();
            }
        }
    }

    pub fn set_key_touches(
        &mut self,
        touches: &[Option<KeyTouch>],
        input: &str,
        geometry: Option<&Arc<KeyGeometry>>,
        tuning: TouchTuning,
        lead_allowed: bool,
    ) {
        if self.touch_tuning != tuning {
            self.touch_tuning = tuning;
            self.series_cache.clear();
            self.sentence_decode_cache.clear();
            self.clear_beam_prefixes();
            self.personal_scored_keys.clear();
            self.resolution_cache.clear();
        }
        self.clear_key_touches();
        let Some(geometry) = geometry.filter(|_| {
            !touches.is_empty()
                && touches.len() == input.len()
                && touches.iter().any(Option::is_some)
        }) else {
            return;
        };
        self.key_touches.extend_from_slice(touches);
        self.touch_input.push_str(input);
        self.key_geometry = Some(Arc::clone(geometry));
        self.lead_allowed = lead_allowed;
    }

    pub fn clear_key_touches(&mut self) {
        self.key_touches.clear();
        self.touch_input.clear();
        self.key_geometry = None;
        self.lead_allowed = false;
    }

    fn touch_signature(&self, touched: &str) -> Option<String> {
        touch_signature(
            &self.key_touches,
            &self.touch_input,
            touched,
            self.key_geometry.as_deref(),
            self.lead_allowed,
        )
    }

    fn touched_slice<'a>(
        &'a self,
        text: &str,
    ) -> Option<(&'a [Option<KeyTouch>], &'a KeyGeometry)> {
        let geometry = self.key_geometry.as_deref()?;
        let slice = touch_slice(&self.key_touches, &self.touch_input, text)?;
        slice
            .iter()
            .any(Option::is_some)
            .then_some((slice, geometry))
    }

    /// The series cache slot of a resolution's key (overlays.md §1.6.2). The association switches decide which sentence rows a list carries, so they are always part of the slot. The reference bypassed the cache while a neural model ran, because its scores came from an asynchronous worker; scoring here is synchronous, so a reranked list is cached under the trimmed context it was scored with and a commit moves the next query to a fresh slot instead of clearing every list.
    #[cfg(test)]
    fn series_slot(&self, cache_key: &str) -> String {
        series_slot_key(
            cache_key,
            &self.sentence_association,
            !self.rerankers.is_empty() || self.sentence_scorer.0.is_some(),
            &self.rescoring_context,
        )
    }

    fn series_slot_for(&self, cache_key: &str, touch_sig: Option<&str>) -> String {
        series_slot_key_with_touch(
            cache_key,
            &self.sentence_association,
            !self.rerankers.is_empty() || self.sentence_scorer.0.is_some(),
            &self.rescoring_context,
            touch_sig,
        )
    }

    /// 返回九键快路径校验所需的 `(词库数据版本, 个人模型版本, 词库缓存代数)`。
    pub(crate) fn fast_cache_versions(&self) -> (Option<i64>, u64, u64) {
        (
            self.database.data_version(),
            self.personal.version(),
            self.cache_generation,
        )
    }

    pub(crate) fn set_mobile_prefix_cache(&mut self, enabled: bool) {
        if enabled && self.read_only && self.database.has_mmap() {
            self.mobile_prefix_pages.get_or_insert_with(Box::default);
        } else {
            self.mobile_prefix_pages = None;
        }
    }

    /// Clears everything except the resolution memo (QD:1400-1407).
    pub fn reset_cache(&mut self) {
        self.cache_generation = self.cache_generation.wrapping_add(1);
        self.cache.clear();
        self.series_cache.clear();
        self.personal_scored_keys.clear();
        self.segmentation_cache.clear();
        self.fuzzy_cache.clear();
        self.typo_span_cache.clear();
        if let Some(english) = &self.english_dictionary {
            english.clear_cache();
        }
        self.clear_row_caches();
    }

    fn clear_beam_prefixes(&mut self) {
        self.beam_prefixes.clear();
        if let Some(fast) = self.fast_beam_prefixes.as_mut() {
            fast.clear();
        }
    }

    fn clear_row_caches(&mut self) {
        if let Some(pages) = self.mobile_prefix_pages.as_mut() {
            pages.clear();
        }
        // 整句是从这些行解出来的。
        self.sentence_decode_cache.clear();
        self.clear_beam_prefixes();
        self.lattice_span_cache.clear();
        if let Some(fast_spans) = self.fast_span_cache.as_mut() {
            fast_spans.clear();
        }
        self.segment_row_cache.clear();
        self.longer_row_cache.clear();
        self.fuzzy_row_cache.clear();
    }

    /// 九键一次刷新要连着查几十条切分。批开始时开一个读事务（见 `PinyinDatabase::begin_read`），在事务里对一次版本，之后到返回的 `RowCacheBatch` 被丢弃为止的查询都读同一份快照，行缓存也不再逐条对版本。词典是回滚日志模式，读事务拿着共享锁时别的连接提交不了，只能在 `BUSY_TIMEOUT` 内忙等，所以每段事务最多持续 `ROW_CACHE_BATCH_SPAN`，到时在下一次真正计算查询前提交、重开并重新对版本，别的连接写词典最多多等这一段。批在 `Drop` 里结束，查询中途 panic（宿主在 FFI 边界 `catch_unwind` 后继续运行）也不会把事务和共享锁留在连接上。
    pub fn row_cache_batch(&mut self) -> RowCacheBatch<'_> {
        self.row_cache_batch = None;
        self.database.begin_read();
        self.validate_row_caches();
        self.row_cache_batch = Some((Instant::now(), true));
        RowCacheBatch { dictionary: self }
    }

    /// 延迟核对版本的读事务批：供全拼单次查询使用，热命中 `series_cache` 时不触发 `PRAGMA data_version`，未命中时首次 `validate_row_caches` 核对一次并共用同一只读快照。
    pub(crate) fn deferred_row_cache_batch(&mut self) -> RowCacheBatch<'_> {
        self.row_cache_batch = None;
        self.database.begin_read();
        self.row_cache_batch = Some((Instant::now(), false));
        RowCacheBatch { dictionary: self }
    }

    /// 只读当前版本号，不改 `database_changed` 记下的那份，所以其他缓存何时重置和以前完全一样。读不到版本（词典没打开或读取失败）时每次都清空，等于不缓存。
    fn validate_row_caches(&mut self) {
        if let Some((started, validated)) = self.row_cache_batch {
            if validated && started.elapsed() < ROW_CACHE_BATCH_SPAN {
                return;
            }
            if validated {
                // 这一段读事务够长了，让别的连接有机会提交，再从新快照接着读。
                self.database.end_read();
                self.database.begin_read();
            }
            self.row_cache_batch = Some((Instant::now(), true));
        }
        let version = self.database.data_version();
        if version.is_none() || version != self.row_cache_version {
            self.clear_row_caches();
            self.row_cache_version = version;
        }
    }

    /// QD:320-482.
    fn query_exact(&mut self, raw: &str, segmentation: &str, types: u32) -> Vec<WordItem> {
        self.query_exact_projected(raw, segmentation, types, ColdRows::Transfer, |rows, _| {
            rows.into_owned()
        })
    }

    /// 同步投影只能筛选、复制或移交原行，不改字段和顺序；冷页全保留时可交换副本与原页。
    /// 回调的布尔值只标识核对失效后的系列热命中，借用的冷页仍为 `false`。
    fn query_exact_projected<P: Into<ProjectedRows>>(
        &mut self,
        raw: &str,
        segmentation: &str,
        types: u32,
        cold: ColdRows,
        project: impl FnOnce(Cow<'_, [WordItem]>, bool) -> P,
    ) -> Vec<WordItem> {
        if !self.database.has_mmap() || !cancellation::is_active() {
            return self.query_exact_full(raw, segmentation, types, cold, |_| {}, project);
        }
        let mut fallback = None;
        let _stage = cancellation::Scope::phase(2);
        let full = self.query_exact_full(
            raw,
            segmentation,
            types,
            ColdRows::Transfer,
            |dictionary| {
                // 缓存未命中才启动快阶段；无取消作用域时只执行一次完整查询。
                let segments = cut_pinyin_by_mode(raw, CutMode::Greedy)
                    .into_iter()
                    .next()
                    .unwrap_or_default();
                let pinyin = join_segments(&segments);
                dictionary.current_autocorrect_types = 0;
                let _fast = cancellation::Scope::phase(1);
                let fast = dictionary.query_series(raw, &pinyin, &segments);
                dictionary.current_autocorrect_types = types;
                fallback = Some((fast, pinyin));
            },
            |rows, _| rows.into_owned(),
        );
        if let Some((fast, pinyin)) = fallback.filter(|_| cancellation::cancelled()) {
            self.reset_cache();
            self.resolution_cache.clear();
            self.typo_edit_cache.clear();
            self.beam_model_memo.borrow_mut().clear();
            self.pinyin_segmentation = pinyin;
            self.alternative_segmentations.clear();
            return project(Cow::Owned(fast), false).into().selected();
        }
        project(Cow::Owned(full), false).into().selected()
    }
    fn query_exact_full<P: Into<ProjectedRows>>(
        &mut self,
        raw: &str,
        segmentation: &str,
        types: u32,
        cold: ColdRows,
        prepare: impl FnOnce(&mut Self),
        project: impl FnOnce(Cow<'_, [WordItem]>, bool) -> P,
    ) -> Vec<WordItem> {
        if let Some(pages) = self.mobile_prefix_pages.as_mut() {
            pages.begin(self.database.data_version());
        }
        if raw.is_empty() || (!self.database.has_mmap() && cancellation::cancelled()) {
            return project(Cow::Owned(Vec::new()), false).into().selected();
        }
        self.current_autocorrect_types = types;
        if types & TYPO_EDGE_TYPES != 0 {
            // Only a stat per query unless the journal changed. Lists built without a mask never depend on the profile.
            self.typo_profile.refresh_if_changed();
            let generation = self.typo_profile.generation();
            if generation != self.typo_generation {
                self.typo_generation = generation;
                self.series_cache.clear();
                // 纠错整句按纠错资料规划。
                self.sentence_decode_cache.clear();
                self.beam_prefixes.clear();
                self.personal_scored_keys.clear();
            }
        }
        let touch_sig = self.touch_signature(raw);
        let mut segments = None;
        let segmentation_cache = &mut self.segmentation_cache;
        let association = self.sentence_association.clone();
        let has_rerankers = !self.rerankers.is_empty() || self.sentence_scorer.0.is_some();
        let context = &self.rescoring_context;
        let pinyin_segmentation = &mut self.pinyin_segmentation;
        let key_touches = &self.key_touches;
        let touch_input = &self.touch_input;
        let key_geometry = self.key_geometry.as_deref();
        let touch_tuning = self.touch_tuning;
        let (resolution_hash, (resolution, marking_alternatives, slot)) =
            project_cached_resolution_with_touch(
                &mut self.resolution_cache,
                raw,
                segmentation,
                types,
                touch_sig.as_deref(),
                || {
                    let segments = segments.get_or_insert_with(|| {
                        resolve_cached_segments(segmentation_cache, raw, segmentation)
                    });
                    if let Some((slice, geometry)) = touch_slice(key_touches, touch_input, raw)
                        .filter(|s| s.iter().any(Option::is_some))
                        .zip(key_geometry)
                    {
                        resolve_long_tail_query(
                            raw,
                            segments,
                            types,
                            slice,
                            Some(geometry),
                            &touch_tuning,
                        )
                    } else {
                        resolve_long_tail_query(raw, segments, types, &[], None, &touch_tuning)
                    }
                },
                |resolution| {
                    // 热命中也发布本次标记；高成本读法仍算纠错。
                    pinyin_segmentation.clone_from(&resolution.segmentation);
                    let alternatives = resolution
                        .alternative_corrected_cuts
                        .iter()
                        .chain(&resolution.costlier_corrected_cuts)
                        .map(|cut| join_segments(cut))
                        .collect();
                    let slot = series_slot_key_with_touch(
                        &resolution.cache_key,
                        &association,
                        has_rerankers,
                        context,
                        touch_sig.as_deref(),
                    );
                    let owned = match resolution {
                        Cow::Borrowed(_) => None,
                        Cow::Owned(resolution) => Some(resolution),
                    };
                    (owned, alternatives, slot)
                },
            );
        self.alternative_segmentations = marking_alternatives;
        self.drop_personal_scored_results();
        if self.series_cache.contains(&slot) {
            if self.database.database_changed() {
                // 清空切分备忘前取得重建需要的音节，保留原先的缓存复用与分配成本。
                segments.get_or_insert_with(|| self.resolve_segments(raw, segmentation));
                self.reset_cache();
            }
            if let Some(cached) = self.series_cache.get_ref(&slot) {
                return project(Cow::Borrowed(cached), true).into().selected();
            }
        }

        prepare(self);
        let segments = segments.unwrap_or_else(|| self.resolve_segments(raw, segmentation));

        // 候选槽失效不会改解析备忘；复用已核对的索引，避免重复哈希和完整键校验。
        let resolution = resolution.unwrap_or_else(|| {
            self.resolution_cache
                .get_ref(&resolution_hash)
                .expect("候选失效检查必须保留解析备忘")
                .resolution
                .clone()
        });

        if cancellation::cancelled() {
            return project(Cow::Owned(Vec::new()), false).into().selected();
        }
        // 下面每一次读词典都可能走行缓存，先确认它们还和库里一致。
        self.validate_row_caches();
        let alternatives = alternative_segmentations(raw, &segments, &resolution, types);
        let primary_segmentation = resolution.segmentation.as_str();
        // 不挂整句打分器时不记，冷查询的分配次数与以前相同。
        if self.sentence_scorer.0.is_some() {
            self.beam_model_segments
                .clone_from(if resolution.corrected_input {
                    &resolution.corrected
                } else {
                    &segments
                });
        }
        let mut result;
        if resolution.corrected_input {
            // The corrected reading is the primary key, so selection and weight updates land on the right rows; the literal reading stays behind it as a fallback tail.
            result = self.query_series_with_mode(
                raw,
                primary_segmentation,
                &resolution.corrected,
                SentenceTypoMode::CorrectedPrimary,
                None,
            );
            let literal = if segmentation.is_empty() {
                let literal_segmentation = join_segments(&segments);
                self.query_series(raw, &literal_segmentation, &segments)
            } else {
                self.query_series(raw, segmentation, &segments)
            };
            append_unique_words(&mut result, literal);
            // Same-cost readings of the typo compete with the primary cut on dictionary frequency, and the best keeps a protected slot near the top.
            if !alternatives.is_empty() {
                result = self.merge_alternatives(
                    raw,
                    primary_segmentation,
                    &resolution.corrected,
                    &alternatives,
                    result,
                );
            }
            // Equal-cost complete-syllable corrected cuts compete cleanly on actual lattice score without incumbency bias.
            self.merge_equal_cost_corrected_sentences(
                raw,
                primary_segmentation,
                &resolution.corrected,
                &resolution.alternative_corrected_cuts,
                &mut result,
            );
            // Costlier readings go below the whole primary tier, so a frequent dearer correction (gau -> gai, weight 13) never precedes the cheaper one (gau -> gua, weight 10). Keep their prefix dictionary lookups without triggering redundant longer-phrase, lattice, or typo-edge searches.
            if !resolution.costlier_corrected_cuts.is_empty() {
                let mut queried_prefixes = resolution
                    .costlier_corrected_cuts
                    .iter()
                    .any(|cut| cut.len() > 1)
                    .then(|| {
                        let mut set = HashSet::with_capacity(resolution.corrected.len());
                        for count in 1..=resolution.corrected.len() {
                            set.insert(join_segments(&resolution.corrected[..count]));
                        }
                        set
                    });
                for costlier in &resolution.costlier_corrected_cuts {
                    if cancellation::cancelled() {
                        break;
                    }
                    let rows = self.query_costlier_cut(
                        raw,
                        &join_segments(costlier),
                        costlier,
                        queried_prefixes.as_mut(),
                    );
                    append_unique_words(&mut result, rows);
                }
            }
            // 全辅音输入是简拼：字面简拼读满全部按键的多字词条排到纠错读法前面，打头的纠错候选最多退到首页最后一个座位，首位永远不让给它（#9903）。
            lead_literal_abbreviation_phrases(&mut result, raw, self.abbreviation_kept_seat());
        } else {
            let mode = if !is_complete_pinyin_input(raw)
                && reading_differs_beyond_umlaut_alias(raw, primary_segmentation)
            {
                SentenceTypoMode::CorrectedPrimary
            } else {
                SentenceTypoMode::Clean
            };
            result = self.query_series_with_mode(raw, primary_segmentation, &segments, mode, None);
            if !alternatives.is_empty() {
                result = self.merge_alternatives(
                    raw,
                    primary_segmentation,
                    &segments,
                    &alternatives,
                    result,
                );
            }
            self.rescue_two_syllable_touch_typo(
                raw,
                primary_segmentation,
                &segments,
                types,
                &mut result,
            );
            self.promote_short_omission(raw, &segments, types, &mut result);
            if segments.len() >= 4 {
                demote_compound_phrase_extensions(
                    &mut result,
                    primary_segmentation,
                    segments.len(),
                    raw.len(),
                );
            }
        }
        let (cached, projected) = match cold {
            ColdRows::Transfer => {
                let cached = result.clone();
                (
                    Some(cached),
                    project(Cow::Owned(result), false).into().selected(),
                )
            }
            ColdRows::Borrow => {
                match project(Cow::Borrowed(&result), false).into() {
                    ProjectedRows::All => (None, result),
                    ProjectedRows::Selected(projected) => {
                        if projected.len() == result.len() {
                            // 既有投影回调已复制的全页仍直接入缓存。
                            (Some(projected), result)
                        } else {
                            // 外层富余容量不随整页转移而长期留在 FIFO 中。
                            result.shrink_to_fit();
                            (Some(result), projected)
                        }
                    }
                }
            }
        };
        if cancellation::cancelled() {
            return projected;
        }
        // 单音节主路径也可能沿完整备选切分组句，需要跟随个人模型失效。
        let personal_scored = segments.len() >= 2
            || resolution.corrected.len() >= 2
            || alternatives
                .iter()
                .any(|path| path.len() >= 2 && is_literal_segmentation(raw, path));
        let personal_slot = personal_scored.then(|| slot.clone());
        if let Some(cached) = cached {
            self.series_cache.insert(slot, cached);
        } else {
            let (cached, previous) = self.series_cache.insert_with_previous(slot, Vec::new());
            *cached = page_copy::clone_rows_reusing(&projected, previous.unwrap_or_default());
        }
        if let Some(slot) = personal_slot {
            self.remember_personal_scored_key(slot);
        }
        projected
    }

    fn promote_short_omission(
        &self,
        raw: &str,
        segments: &[String],
        types: u32,
        result: &mut Vec<WordItem>,
    ) {
        if !self.sentence_association.word_lattice
            || types & autocorrect_type::MISSING_OR_EXTRA == 0
            || segments.len() != 2
            || raw.contains('\'')
            || !has_only_complete_pinyin_segments(segments)
        {
            return;
        }
        let literal_weight = self
            .database
            .query_lattice_span(segments, 1)
            .first()
            .map_or(0, |row| row.weight);
        if literal_weight > 2_000 {
            return;
        }
        let mut cuts = Vec::new();
        for (index, segment) in segments.iter().enumerate() {
            if cancellation::cancelled() {
                break;
            }
            for typo in syllable_typos(segment) {
                if typo.kind != SyllableTypoKind::MissingOrExtra
                    || typo.syllable.len() != segment.len() + 1
                {
                    continue;
                }
                let mut corrected = segments.to_vec();
                corrected[index] = typo.syllable.clone();
                cuts.push(corrected);
            }
        }
        let options = self.sentence_tables.options(self.sentence_alternatives);
        let Some(row) = self
            .database
            .query_exact_segmentations_keyed_flat(&cuts, 32)
            .into_iter()
            .find(|row| {
                row.weight >= 250_000
                    && row.weight >= literal_weight.max(1).saturating_mul(500)
                    && count_han_chars(&row.value) == 2
                    && !options.offensive.is_offensive(&row.value)
                    && result.first().is_none_or(|literal| {
                        let literal_score = if literal.sentence_association {
                            literal.weight as f64 / 1000.0
                        } else {
                            crate::lattice::decode::edge_log_prob(
                                literal.weight,
                                count_han_chars(&literal.word),
                                &options,
                            )
                        };
                        crate::lattice::decode::edge_log_prob(row.weight, 2, &options)
                            > literal_score + 4.0
                    })
            })
        else {
            return;
        };
        if let Some(index) = result.iter().position(|item| item.word == row.value) {
            let candidate = result.remove(index);
            result.insert(0, candidate);
        } else {
            let mut candidate = WordItem::new(
                raw,
                row.value,
                row.weight,
                CandidateSource::Database,
                row.key,
            );
            candidate.corrected_from = raw.into();
            result.insert(0, candidate);
        }
    }

    fn inject_mixed_english(&mut self, raw: &str, result: &mut Vec<WordItem>) {
        if !self.english_mixed_candidates || !self.sentence_association.word_lattice {
            return;
        }
        let paths = &self.paths;
        let overlay = &self.overlay;
        let english_dict = self.english_dictionary.get_or_insert_with(|| {
            EnglishDictionary::open_with_extra_mmap(
                &paths.dictionary(crate::assets::ENGLISH_DICTIONARY),
                Some(&paths.resource(crate::assets::TRANSLATIONS)),
                Some(&paths.user(crate::assets::LEARNED_GLOSSES)),
                overlay.clone(),
                self.database.is_read_only(),
                self.extra_english_mmap.as_deref(),
            )
        });
        let options = self.sentence_tables.options(self.sentence_alternatives);
        let mixed = crate::lattice::mixed_english::decode_mixed_english_quanpin(
            raw,
            &self.database,
            Some(english_dict),
            &options,
            self.current_autocorrect_types,
        );
        crate::lattice::mixed_english::merge_mixed_english_candidates(result, mixed);
    }

    fn rescue_two_syllable_touch_typo(
        &mut self,
        raw: &str,
        primary_segmentation: &str,
        segments: &[String],
        types: u32,
        result: &mut Vec<WordItem>,
    ) {
        if types & autocorrect_type::NEIGHBOR == 0
            || segments.len() != 2
            || !has_only_complete_pinyin_segments(segments)
        {
            return;
        }
        let Some((touches, geometry)) = self.touched_slice(raw) else {
            return;
        };
        if !touches.iter().all(Option::is_some) || !segments_align_with_raw(raw, segments, touches)
        {
            return;
        }
        let tuning = self.touch_tuning;
        let seg0_len = segments[0].len();
        let raw_bytes = raw.as_bytes();
        let mut candidate_keys: Vec<(String, f64)> = Vec::new();
        for b in 0..raw_bytes.len() {
            if cancellation::cancelled() {
                break;
            }
            let pressed = raw_bytes[b].to_ascii_lowercase();
            let Some(touch) = touches[b] else {
                return;
            };
            let (seg_slice, local_idx, cur_canon) = if b < seg0_len {
                (&raw_bytes[..seg0_len], b, segments[0].as_str())
            } else {
                (&raw_bytes[seg0_len..], b - seg0_len, segments[1].as_str())
            };
            if seg_slice.is_empty() || seg_slice.len() > MAX_SYLLABLE_LENGTH {
                continue;
            }
            let mut buf = [0u8; MAX_SYLLABLE_LENGTH];
            for (idx, &byte) in seg_slice.iter().enumerate() {
                buf[idx] = byte.to_ascii_lowercase();
            }
            for c_j in b'a'..=b'z' {
                if c_j == pressed {
                    continue;
                }
                let Some(raw_pen) = geometry.penalty(pressed, touch, c_j, &tuning) else {
                    continue;
                };
                if raw_pen > TWO_SYLLABLE_TOUCH_PENALTY_CAP {
                    continue;
                }
                if keys_adjacent(c_j, pressed) && !geometry.adjacent(pressed, touch, c_j) {
                    continue;
                }
                buf[local_idx] = c_j;
                let Some(canon_syl) = canonical_intact_piece(&buf[..seg_slice.len()]) else {
                    continue;
                };
                if canon_syl == cur_canon {
                    continue;
                }
                let key = if b < seg0_len {
                    format!("{canon_syl}'{}", segments[1])
                } else {
                    format!("{}'{canon_syl}", segments[0])
                };
                if let Some(existing) = candidate_keys.iter_mut().find(|(k, _)| k == &key) {
                    existing.1 = existing.1.min(raw_pen);
                } else {
                    candidate_keys.push((key, raw_pen));
                }
            }
        }
        if candidate_keys.is_empty() {
            return;
        }
        let mut misses: Vec<String> = Vec::new();
        for (key, _) in &candidate_keys {
            if self.typo_span_cache.get_ref(key).is_none() && !misses.contains(key) {
                misses.push(key.clone());
            }
        }
        if !misses.is_empty() {
            let mut fetched = self
                .database
                .query_exact_keys_per_key(&misses, TYPO_ROWS_PER_KEY);
            for key in misses {
                let rows = fetched.remove(&key).unwrap_or_default();
                self.typo_span_cache.insert(key, rows);
            }
        }

        let full_len = raw.len();
        let w_lit = result
            .iter()
            .filter(|row| {
                row.source.is_dictionary()
                    && row.corrected_from.is_empty()
                    && !row.fuzzy
                    && matched_letters(&row.canonical_pinyin) == full_len
            })
            .map(|row| row.weight.max(0))
            .max()
            .unwrap_or(0);

        struct BestRescue {
            word: String,
            canonical_key: String,
            weight: i64,
            leads: bool,
            rank_score: f64,
        }
        let mut best: Option<BestRescue> = None;
        for (key, raw_pen) in &candidate_keys {
            let Some(rows) = self.typo_span_cache.get_ref(key) else {
                continue;
            };
            for row in rows {
                if row.value.is_empty()
                    || self
                        .sentence_tables
                        .offensive_words()
                        .is_offensive(&row.value)
                    || result.iter().any(|existing| existing.word == row.value)
                {
                    continue;
                }
                let w_corr = row.weight.max(0);
                let leads = self.lead_allowed
                    && *raw_pen <= tuning.lead_penalty
                    && ((w_lit == 0 && w_corr >= 5_000)
                        || (w_corr >= w_lit.saturating_mul(50) && w_corr >= 20_000));
                let runner_up = *raw_pen <= TWO_SYLLABLE_TOUCH_PENALTY_CAP
                    && w_corr >= w_lit.saturating_mul(5).max(2_000);
                if !leads && !runner_up {
                    continue;
                }
                let rank_score = (w_corr.max(1) as f64).ln() - QUANPIN_TYPO_PENALTY_SCALE * raw_pen;
                let better = best.as_ref().is_none_or(|cur| {
                    (leads, rank_score)
                        .0
                        .cmp(&cur.leads)
                        .then_with(|| rank_score.total_cmp(&cur.rank_score))
                        .is_gt()
                });
                if better {
                    best = Some(BestRescue {
                        word: row.value.clone(),
                        canonical_key: row.key.clone(),
                        weight: row.weight,
                        leads,
                        rank_score,
                    });
                }
            }
        }
        let Some(best) = best else {
            return;
        };
        let mut item = WordItem::new(
            primary_segmentation,
            best.word,
            best.weight,
            CandidateSource::Database,
            best.canonical_key,
        );
        item.touch_supported = true;
        item.corrected_from = fold_reading(raw).into();
        if best.leads {
            item.confident_correction = true;
            result.insert(0, item);
        } else {
            let mut at = result
                .iter()
                .take_while(|row| {
                    row.source.is_dictionary()
                        && row.corrected_from.is_empty()
                        && !row.fuzzy
                        && matched_letters(&row.canonical_pinyin) == full_len
                })
                .count();
            if at == 0
                && result.first().is_some_and(|row| {
                    row.corrected_from.is_empty() && matched_letters(&row.pinyin) == full_len
                })
            {
                at = 1;
            }
            result.insert(at, item);
        }
    }

    /// 完整词继续按词频合并，字面备选另外补齐前缀和整句，不能叠加一层纠错。
    fn merge_alternatives(
        &mut self,
        raw: &str,
        primary_segmentation: &str,
        primary_segments: &[String],
        alternatives: &[Vec<String>],
        result: Vec<WordItem>,
    ) -> Vec<WordItem> {
        if cancellation::stage1() || cancellation::cancelled() {
            return result;
        }
        let mut result = self.merge_alternative_full(
            raw,
            primary_segmentation,
            primary_segments,
            alternatives,
            result,
        );
        let mut supplemental = Vec::new();
        // 相同音节前缀在多条完整路径中会重复出现；它们的行和消费范围相同，只查一次。
        let mut queried_prefixes = HashMap::new();
        if is_literal_segmentation(raw, primary_segments) {
            for count in 1..primary_segments.len() {
                let key = join_segments(&primary_segments[..count]);
                if let Some(rows) = self.cache.get_ref_by(&key) {
                    queried_prefixes.insert(key, rows.len());
                }
            }
        }
        for path in alternatives {
            if cancellation::cancelled() {
                break;
            }
            if is_literal_segmentation(raw, path) {
                let rows = self.query_series_with_typos(
                    raw,
                    &join_segments(path),
                    path,
                    false,
                    Some(&mut queried_prefixes),
                );
                supplemental.extend(rows);
            }
        }
        if !supplemental.is_empty() {
            merge_series_by_coverage(&mut result, supplemental);
            if primary_segments.len() >= 5 {
                rank_equal_syllable_literal_sentences(
                    &mut result,
                    raw.len(),
                    primary_segments.len(),
                );
            }
            if self.sentence_pool > SENTENCE_PATHS {
                defer_pooled_sentences(&mut result, raw, SENTENCE_PATHS);
            }
        }
        result
    }

    /// `merge_alternative_segmentations` 的完整词查询部分，升位与合并规则在 `series`。
    fn merge_equal_cost_corrected_sentences(
        &mut self,
        raw: &str,
        primary_segmentation: &str,
        primary_segments: &[String],
        alternative_corrected_cuts: &[Vec<String>],
        result: &mut Vec<WordItem>,
    ) {
        let has_collocation =
            self.collocation_db.is_some() && self.sentence_association.collocation_weight != 0.0;
        let include_collocation_best =
            self.sentence_association.collocation_rerank && has_collocation;
        if (!self.sentence_association.word_lattice
            && self.rerankers.is_empty()
            && !include_collocation_best)
            || primary_segments.len() < 2
            || !has_only_complete_pinyin_segments(primary_segments)
            || alternative_corrected_cuts.is_empty()
        {
            return;
        }
        let eligible_cuts: Vec<(&[String], String)> = alternative_corrected_cuts
            .iter()
            .filter(|cut| {
                cut.len() == primary_segments.len() && has_only_complete_pinyin_segments(cut)
            })
            .take(MAX_EQUAL_COST_CORRECTED_LATTICE_CUTS)
            .map(|cut| (cut.as_slice(), join_segments(cut)))
            .collect();
        if eligible_cuts.is_empty() {
            return;
        }
        let mut equal_cost_segs: Vec<&str> = Vec::with_capacity(eligible_cuts.len() + 1);
        equal_cost_segs.push(primary_segmentation);
        for (_, seg) in &eligible_cuts {
            equal_cost_segs.push(seg.as_str());
        }

        let typo_enabled = self.current_autocorrect_types & TYPO_EDGE_TYPES != 0
            && primary_segments.len() >= 3
            && !raw.contains('\'');
        let max_typo_cuts = if primary_segments.len() >= LONG_CORRECTED_TYPO_SEGMENTS {
            MAX_EQUAL_COST_CORRECTED_TYPO_CUTS_LONG
        } else {
            MAX_EQUAL_COST_CORRECTED_TYPO_CUTS
        };
        let mut extra_sentences: Vec<WordItem> = Vec::new();
        let mut extra_trailing_typos: Vec<WordItem> = Vec::new();
        for (cut_index, (cut, seg)) in eligible_cuts.iter().enumerate() {
            if cancellation::cancelled() {
                return;
            }
            let mut decoded_rows = Vec::new();
            let mode = if typo_enabled && cut_index < max_typo_cuts {
                let mut skip_mask = 0u64;
                for (index, (primary, alt)) in primary_segments.iter().zip(*cut).enumerate() {
                    if index < u64::BITS as usize && primary != alt {
                        skip_mask |= 1u64 << index;
                    }
                }
                SentenceTypoMode::CorrectedAlternative(skip_mask)
            } else {
                SentenceTypoMode::Disabled
            };
            self.merge_sentences_with_mode(&mut decoded_rows, raw, seg, cut, mode);
            let mut saw_literal = false;
            for row in decoded_rows {
                if row.source == CandidateSource::Generated && row.sentence_association {
                    if row.corrected_from.is_empty() {
                        saw_literal = true;
                        extra_sentences.push(row);
                    } else if !saw_literal {
                        extra_sentences.push(row);
                    } else {
                        extra_trailing_typos.push(row);
                    }
                }
            }
        }
        if extra_sentences.is_empty() && extra_trailing_typos.is_empty() {
            return;
        }

        let is_equal_cost_seg = |seg: &str| equal_cost_segs.contains(&seg);
        let dict_prefix_end = result
            .iter()
            .take_while(|item| {
                item.source.is_dictionary()
                    && !item.fuzzy
                    && item.corrected_from.is_empty()
                    && is_equal_cost_seg(&item.canonical_pinyin)
            })
            .count();

        let mut sentences = Vec::new();
        let mut trailing_typos = Vec::new();
        let mut remainder = Vec::with_capacity(result.len().saturating_sub(dict_prefix_end));
        let mut saw_primary_literal = false;
        for item in result.drain(dict_prefix_end..) {
            if item.source == CandidateSource::Generated
                && item.sentence_association
                && is_equal_cost_seg(&item.pinyin)
            {
                if item.corrected_from.is_empty() {
                    saw_primary_literal = true;
                    sentences.push(item);
                } else if !saw_primary_literal {
                    sentences.push(item);
                } else {
                    trailing_typos.push(item);
                }
            } else {
                remainder.push(item);
            }
        }
        sentences.extend(extra_sentences);
        sentences.sort_by_key(|item| std::cmp::Reverse(item.weight));
        trailing_typos.extend(extra_trailing_typos);
        trailing_typos.sort_by_key(|item| std::cmp::Reverse(item.weight));

        let mut ranked = Vec::with_capacity(sentences.len() + trailing_typos.len());
        let mut seen_words: HashSet<SharedString> =
            HashSet::with_capacity(dict_prefix_end + sentences.len() + trailing_typos.len());
        for item in &result[..dict_prefix_end] {
            seen_words.insert(item.word.clone());
        }
        for item in sentences {
            if seen_words.insert(item.word.clone()) {
                ranked.push(item);
            }
        }
        for item in trailing_typos {
            if seen_words.insert(item.word.clone()) {
                ranked.push(item);
            }
        }
        remainder.retain(|item| !seen_words.contains(&item.word));
        result.extend(ranked);
        result.extend(remainder);
    }

    fn merge_alternative_full(
        &mut self,
        raw: &str,
        primary_segmentation: &str,
        primary_segments: &[String],
        alternatives: &[Vec<String>],
        result: Vec<WordItem>,
    ) -> Vec<WordItem> {
        let rows = self.database.query_exact_segmentations_keyed_flat(
            alternatives,
            ALTERNATIVE_SEGMENTATION_CANDIDATE_LIMIT,
        );
        if rows.is_empty() {
            return result;
        }
        let cache_key = path_cache_key(raw, primary_segmentation);
        enum PrimaryPage<'a> {
            Cached(&'a PathPage),
            Owned(Vec<WordItem>),
        }
        let primary_full = if let Some(primary_full) = self.cache.get_ref_by(cache_key) {
            PrimaryPage::Cached(primary_full)
        } else {
            PrimaryPage::Owned(self.query_single_path_miss(
                cache_key,
                primary_segmentation,
                primary_segments,
            ))
        };
        let alternative_full = rows
            .into_iter()
            .map(|row| {
                WordItem::new(
                    row.key.clone(),
                    row.value,
                    row.weight,
                    CandidateSource::Database,
                    row.key,
                )
            })
            .collect();
        match primary_full {
            PrimaryPage::Cached(page) => {
                merge_alternative_rows(result, page.cloned_rows(cache_key), alternative_full)
            }
            PrimaryPage::Owned(rows) => {
                merge_alternative_segmentations(result, rows, alternative_full)
            }
        }
    }

    fn append_query_rows(result: &mut Vec<WordItem>, rows: Vec<WordItem>) {
        if result.is_empty() && result.capacity() == 0 {
            *result = rows;
            return;
        }
        result.reserve(rows.len());
        result.extend(rows);
    }

    /// 对应 QD:560-730：从长到短查前缀组，再合并词网格、纠错整句与稀疏回退。
    fn query_series(
        &mut self,
        raw: &str,
        segmentation: &str,
        segments: &[String],
    ) -> Vec<WordItem> {
        self.query_series_with_typos(raw, segmentation, segments, true, None)
    }

    /// 高成本纠错切分只补查其尚未查过的单路径前缀词条，不跑长词补全、整句词网格或二次纠错边。
    fn query_costlier_cut(
        &mut self,
        raw: &str,
        segmentation: &str,
        segments: &[String],
        mut queried_prefixes: Option<&mut HashSet<String>>,
    ) -> Vec<WordItem> {
        if segments.is_empty() {
            return self.query_single_path(raw, segmentation, segments);
        }
        let mut result = Vec::new();
        let prefix_key = series_prefix_key(segmentation, segments);
        let mut partial_segmentation = prefix_key.as_ref();
        for count in (1..=segments.len()).rev() {
            if cancellation::cancelled() {
                break;
            }
            if count < segments.len() {
                partial_segmentation = partial_segmentation
                    .rsplit_once('\'')
                    .map_or("", |(prefix, _)| prefix);
            }
            if let Some(prefixes) = queried_prefixes.as_deref_mut() {
                if !prefixes.insert(partial_segmentation.to_owned()) {
                    continue;
                }
            }
            let partial = &segments[..count];
            self.append_single_path(&mut result, raw, partial_segmentation, partial);
        }
        result
    }

    fn query_series_with_typos(
        &mut self,
        raw: &str,
        segmentation: &str,
        segments: &[String],
        include_typos: bool,
        queried_prefixes: Option<&mut HashMap<String, usize>>,
    ) -> Vec<WordItem> {
        let mode = if include_typos {
            SentenceTypoMode::Clean
        } else {
            SentenceTypoMode::Disabled
        };
        self.query_series_with_mode(raw, segmentation, segments, mode, queried_prefixes)
    }

    fn query_series_with_mode(
        &mut self,
        raw: &str,
        segmentation: &str,
        segments: &[String],
        typo_mode: SentenceTypoMode,
        mut queried_prefixes: Option<&mut HashMap<String, usize>>,
    ) -> Vec<WordItem> {
        #[cfg(test)]
        mmap_tests::SERIES_CALLS.with(|n| n.set(n.get() + 1));
        if segments.is_empty() {
            return self.query_single_path(raw, segmentation, segments);
        }
        let mut result = Vec::new();
        let mut skipped_prefix_rows = 0usize;
        let prefix_key = series_prefix_key(segmentation, segments);
        let mut partial_segmentation = prefix_key.as_ref();
        for count in (1..=segments.len()).rev() {
            if cancellation::cancelled() {
                return result;
            }
            if count < segments.len() {
                partial_segmentation = partial_segmentation
                    .rsplit_once('\'')
                    .map_or("", |(prefix, _)| prefix);
            }
            let partial = &segments[..count];
            if count < segments.len() {
                if let Some(prefixes) = queried_prefixes.as_deref_mut() {
                    if let Some(&count) = prefixes.get(partial_segmentation) {
                        skipped_prefix_rows = skipped_prefix_rows.saturating_add(count);
                        continue;
                    }
                }
                let before = result.len();
                self.append_single_path(&mut result, raw, partial_segmentation, partial);
                self.append_initial_split_rows(&mut result, raw, partial);
                if let Some(prefixes) = queried_prefixes.as_deref_mut() {
                    prefixes.insert(partial_segmentation.to_owned(), result.len() - before);
                }
                continue;
            }
            let mut rows = self.query_single_path(raw, partial_segmentation, partial);
            if self.append_initial_split_rows(&mut rows, raw, partial) {
                rows.sort_by_key(|item| std::cmp::Reverse(item.weight));
            }
            if count == segments.len() {
                let exact_rows = rows
                    .iter()
                    .filter(|item| item.canonical_pinyin == partial_segmentation)
                    .count();
                let longer = self.longer_phrase_candidates(partial_segmentation, partial);
                if !longer.is_empty() {
                    if exact_rows < self.first_page_rows.get() {
                        // `query_database` 和 `segment_row_cache` 都保持词典按权重降序的顺序；这里的页只来自这条路径，不能再被其它来源打乱，所以无需为长词合并重新排序。
                        let lead = usize::from(
                            rows.first()
                                .is_some_and(|item| item.canonical_pinyin == partial_segmentation),
                        );
                        rows.extend(longer);
                        rows[lead..].sort_by_key(|item| std::cmp::Reverse(item.weight));
                    } else {
                        rows.extend(longer);
                    }
                }
            }
            Self::append_query_rows(&mut result, rows);
        }

        if segments.len() >= 2 && Self::lattice_accepts_incomplete_segments(segments) {
            self.merge_sentences_with_mode(&mut result, raw, segmentation, segments, typo_mode);
        }

        if cancellation::cancelled() {
            return result;
        }
        // 跳过的重复行仍计入原路径的稀疏门槛，不能因此额外触发读音回退。
        if result.len().saturating_add(skipped_prefix_rows) < SPARSE_FALLBACK_THRESHOLD {
            for fallback in sparse_pinyin_fallback_segments(segments) {
                if fallback.is_empty() {
                    continue;
                }
                let fallback_segmentation = join_segments(&fallback);
                let rows = self.query_single_path(raw, &fallback_segmentation, &fallback);
                append_unique_words(&mut result, rows);
            }
        }
        result
    }

    fn lattice_accepts_incomplete_segments(segments: &[String]) -> bool {
        if segments.iter().all(|segment| is_intact(segment)) {
            return !segments.is_empty();
        }
        let incomplete = segments
            .iter()
            .filter(|segment| !is_intact(segment))
            .count();
        let complete = segments.len().saturating_sub(incomplete);
        segments.len() >= 3
            && incomplete >= 2
            && complete > 0
            && segments.iter().all(|segment| is_prefix(segment))
    }

    /// 自动切分里的双字母声母另试单字母读法；手动边界不改，完整音节不拆。
    fn append_initial_split_rows(
        &mut self,
        result: &mut Vec<WordItem>,
        raw: &str,
        segments: &[String],
    ) -> bool {
        // 单独的声母前缀仍只查单字，避免把错误拼写开头的 sh 扩成「上好」并遮住纠错关闭的边界。
        if segments.len() < 2 || raw.contains('\'') {
            return false;
        }
        let before = result.len();
        for path in split_initial_token_paths(segments, SYLLABLE_GRAPH_PATH_LIMIT) {
            let code = join_segments(&path);
            let rows = self.query_single_path(raw, &code, &path);
            append_unique_words(result, rows);
        }
        result.len() != before
    }

    /// The lattice sentence block and the typo sentence (QD:644-721, overlays.md §1.6.2). Both rank below a dictionary row that already answers the whole key, which is what `whole_sentence_insert_position` computes; inserting at index 0 once turned 百依百顺 into 白一百顺 and 颁布实施 into 版不是是.
    #[cfg(test)]
    fn merge_sentences(
        &mut self,
        result: &mut Vec<WordItem>,
        raw: &str,
        segmentation: &str,
        segments: &[String],
    ) {
        self.merge_sentences_with_mode(
            result,
            raw,
            segmentation,
            segments,
            SentenceTypoMode::Clean,
        );
    }

    #[cfg(test)]
    fn merge_sentences_with_typos(
        &mut self,
        result: &mut Vec<WordItem>,
        raw: &str,
        segmentation: &str,
        segments: &[String],
        include_typos: bool,
    ) {
        let mode = if include_typos {
            SentenceTypoMode::Clean
        } else {
            SentenceTypoMode::Disabled
        };
        self.merge_sentences_with_mode(result, raw, segmentation, segments, mode);
    }

    fn merge_sentences_with_mode(
        &mut self,
        result: &mut Vec<WordItem>,
        raw: &str,
        segmentation: &str,
        segments: &[String],
        typo_mode: SentenceTypoMode,
    ) {
        if cancellation::stage1() || cancellation::cancelled() {
            return;
        }
        let association = self.sentence_association.clone();
        let has_collocation =
            self.collocation_db.is_some() && association.collocation_weight != 0.0;
        // 〔搭配〕行即解码最优路径：模型在且显示开关开时才出。
        let include_collocation_best = association.collocation_rerank && has_collocation;
        if !association.word_lattice && self.rerankers.is_empty() && !include_collocation_best {
            return;
        }
        // Held for the whole merge: the options borrow the model.
        let personal = Arc::clone(&self.personal);
        let model = personal.model();
        let mut options = self.sentence_tables.options(self.sentence_alternatives);
        if !self.rerankers.is_empty() {
            options.nbest = MAX_RERANK_PATHS;
        }
        options.nbest = options.nbest.max(self.sentence_pool);
        options.include_lattice_best = association.word_lattice;
        options.include_collocation_best = include_collocation_best;
        options.show_next_on_duplicate = association.show_next_on_duplicate;
        options.personal = Some(&*model);
        options.bigram_memo = Some(&self.bigram_memo);
        options.opens_sentence = crate::lattice::decode::opens_sentence(&self.rescoring_context);
        // 挂着整句打分器时，束搜索里每一列都让模型打分，见 `lattice::decode::BeamModel`。
        let sentence_scorer = self
            .sentence_scorer
            .0
            .clone()
            .filter(|_| segments == self.beam_model_segments.as_slice());
        let model_context = self.rescoring_context.clone();
        options.beam_model =
            sentence_scorer
                .as_deref()
                .map(|scorer| crate::lattice::decode::BeamModel {
                    scorer,
                    context: &model_context,
                    weight: crate::lattice::decode::BEAM_MODEL_WEIGHT,
                    memo: &self.beam_model_memo,
                });
        // 搭配项逐边叠加字级搭配分，与二元/三元在同一 Viterbi 里竞争；
        // query() 是自然对数域，乘 LN_TO_LOG10 换到主分的域。
        let scorer;
        if has_collocation {
            let db = self.collocation_db.as_ref().expect("collocation db loaded");
            let config = association.collocation_grammar;
            scorer = move |tail: &str, word: &str, is_rear: bool| {
                db.query(tail, word, is_rear, &config) * std::f64::consts::LOG10_E
            };
            options.collocation_scorer = Some(&scorer);
            options.collocation_weight = association.collocation_weight;
        }

        let typed = if segmentation.is_empty() {
            raw
        } else {
            segmentation
        };
        let types = self.current_autocorrect_types;
        let typo_eligible = !cancellation::stage1()
            && typo_mode != SentenceTypoMode::Disabled
            && types & TYPO_EDGE_TYPES != 0
            && !raw.contains('\'');
        let is_corrected_mode = matches!(
            typo_mode,
            SentenceTypoMode::CorrectedPrimary | SentenceTypoMode::CorrectedAlternative(_)
        );
        options.allow_request_action_prior = typo_eligible && is_corrected_mode;
        let tuning = self.touch_tuning;
        let lead_allowed = self.lead_allowed;
        let touched_slice =
            if typo_eligible && typo_mode == SentenceTypoMode::Clean && segments.len() >= 3 {
                touch_slice(&self.key_touches, &self.touch_input, raw)
                    .filter(|touches| {
                        touches.iter().any(Option::is_some)
                            && segments_align_with_raw(raw, segments, touches)
                    })
                    .zip(self.key_geometry.as_deref())
            } else {
                None
            };
        let touch_sig = if touched_slice.is_some() {
            self.touch_signature(raw)
        } else {
            None
        };
        let mut priced_memo: Option<Vec<Vec<PricedQuanpinTypo>>> = None;
        let span_limit = options.span_limit;
        let database = &self.database;
        let span_cache = &mut self.typo_span_cache;
        let edit_cache = &mut self.typo_edit_cache;
        let profile = &*self.typo_profile;
        let mut typo_edges = |literal_best: &SentencePath| {
            if let Some((touches, geometry)) = touched_slice {
                let variants = priced_memo.get_or_insert_with(|| {
                    priced_quanpin_variants(
                        raw, segments, touches, geometry, &tuning, profile, types,
                    )
                });
                collect_priced_quanpin_typo_edges(
                    database,
                    span_cache,
                    edit_cache,
                    variants,
                    segments,
                    literal_best,
                    types,
                )
            } else {
                match typo_mode {
                    SentenceTypoMode::CorrectedPrimary => collect_corrected_cut_typo_edges(
                        database,
                        span_cache,
                        edit_cache,
                        profile,
                        segments,
                        literal_best,
                        types,
                        0,
                    ),
                    SentenceTypoMode::CorrectedAlternative(skip_mask) => {
                        collect_corrected_cut_typo_edges(
                            database,
                            span_cache,
                            edit_cache,
                            profile,
                            segments,
                            literal_best,
                            types,
                            skip_mask,
                        )
                    }
                    SentenceTypoMode::Clean | SentenceTypoMode::Disabled => collect_typo_edges(
                        database,
                        span_cache,
                        edit_cache,
                        profile,
                        segments,
                        literal_best,
                        types,
                    ),
                }
            }
        };
        let typo_source: Option<&mut TypoEdgeSource<'_>> = if typo_eligible {
            Some(&mut typo_edges)
        } else {
            None
        };
        // 模型已按需重载，此刻的版本就是这次解码用的版本。
        let personal_version = personal.version();
        let decode_types = if typo_eligible { types } else { 0 };
        let cache_mode = if typo_eligible {
            typo_mode
        } else {
            SentenceTypoMode::Disabled
        };
        let decode_key = sentence_decode_key_with_touch(
            segments,
            decode_types,
            cache_mode,
            options.opens_sentence,
            options.beam_model.map(|model| model.context),
            if typo_eligible {
                touch_sig.as_deref()
            } else {
                None
            },
        );
        let cached = self
            .sentence_decode_cache
            .get_ref(&decode_key)
            .filter(|cached| cached.personal_version == personal_version);
        let typo = if let Some(cached) = cached {
            merge_decoded_borrowed(
                result,
                segments,
                typed,
                &options,
                &mut self.rerankers,
                &self.rescoring_context,
                &cached.decoded,
            )
        } else {
            let span_count = lattice_span_count(segments.len(), options.max_phrase_syllables);
            let decoded = if span_count <= self.lattice_span_cache.capacity() {
                warm_lattice_span_cache(
                    database,
                    &mut self.lattice_span_cache,
                    segments,
                    span_limit,
                    options.max_phrase_syllables,
                );
                let lattice_spans = &self.lattice_span_cache;
                let mut lookup = |span: &[String]| {
                    cached_lattice_span_ref(lattice_spans, span, span_limit)
                        .expect("warmed lattice span cache entry")
                };
                let mut resume = BeamResume {
                    syllables: segments,
                    cache: &mut self.beam_prefixes,
                    personal_version,
                };
                decode_lattice_borrowed(
                    segments,
                    &mut lookup,
                    &options,
                    typo_source,
                    Some(&mut resume),
                )
            } else {
                let lattice_spans = &mut self.lattice_span_cache;
                let mut lookup = |span: &[String]| {
                    cached_lattice_span(database, lattice_spans, span, span_limit)
                };
                let mut resume = BeamResume {
                    syllables: segments,
                    cache: &mut self.beam_prefixes,
                    personal_version,
                };
                decode_lattice(
                    segments,
                    &mut lookup,
                    &options,
                    typo_source,
                    Some(&mut resume),
                )
            };
            if let Some(decoded) = &decoded {
                self.sentence_decode_cache.insert(
                    decode_key,
                    CachedDecode {
                        personal_version,
                        decoded: decoded.clone(),
                    },
                );
            }
            decoded.and_then(|decoded| {
                merge_decoded(
                    result,
                    segments,
                    typed,
                    &options,
                    &mut self.rerankers,
                    &self.rescoring_context,
                    decoded,
                )
            })
        };

        // A sentence that reads one or more syllables as a typo of another. It leads only when it beats the literal sentence by the lead margin per typo, sits right behind the first sentence row when it beats it by the second-seat margin, and otherwise follows the whole-sentence rows, so a weaker correction is offered without displacing what was typed.
        let Some(typo) = typo else {
            return;
        };
        if result.iter().any(|item| item.word == typo.sentence) {
            return;
        }
        let mut at = whole_sentence_insert_position(result, segments);
        let (touch_supported, confident) = if let Some((touches, geometry)) = touched_slice {
            let variants = priced_memo.get_or_insert_with(|| {
                priced_quanpin_variants(raw, segments, touches, geometry, &tuning, profile, types)
            });
            let supported = typo.score >= typo.literal_score - tuning.show_margin
                && quanpin_touch_supports_correction(variants, &tuning, segments, &typo.key);
            let full_len = raw.len();
            let w_lit = result[..at]
                .iter()
                .filter(|item| {
                    item.source.is_dictionary()
                        && item.corrected_from.is_empty()
                        && !item.fuzzy
                        && matched_letters(&item.canonical_pinyin) == full_len
                })
                .map(|item| item.weight.max(0))
                .max()
                .unwrap_or(0);
            let outweighs_literal_word = at == 0 || {
                let lit_equiv_50 = ((w_lit.max(1) as f64 * 50.0) / options.unigram_z).ln()
                    + (segments.len().saturating_sub(1) as f64) * options.phrase_length_bonus;
                typo.score >= lit_equiv_50
            };
            let seam_touch_leads = typo.leads(QUANPIN_TOUCH_LEAD_MARGIN)
                && quanpin_touch_leads_correction(variants, &tuning, segments, &typo.key);
            let border_touch_leads = typo.leads(QUANPIN_BORDER_TOUCH_LEAD_MARGIN)
                && quanpin_touch_leads_correction_within(
                    variants,
                    tuning.show_penalty.min(QUANPIN_BORDER_TOUCH_PENALTY),
                    segments,
                    &typo.key,
                );
            let leads_first = lead_allowed
                && supported
                && touches.iter().all(Option::is_some)
                && outweighs_literal_word
                && (seam_touch_leads || border_touch_leads);
            (supported, leads_first)
        } else {
            (false, false)
        };
        let touch_backed = touched_slice.is_some() && lead_allowed && touch_supported;
        let neighbor_slip_leads = (touched_slice.is_none() || touch_backed)
            && !raw.is_empty()
            && !raw.contains('\'')
            && at == 0
            && result.first().is_some_and(|literal| {
                quanpin_neighbor_slip_leads(&self.database, segments, literal, &typo, touch_backed)
            });
        let corrected_cut_leads = is_corrected_mode && typo.leads(CORRECTED_CUT_TYPO_LEAD_MARGIN);
        if confident || neighbor_slip_leads {
            at = 0;
        } else if !corrected_cut_leads && !typo.leads(options.typo_lead_margin) {
            if (typo.leads(TYPO_SECOND_SEAT_MARGIN) || touch_supported)
                && result.get(at).is_some_and(|item| item.sentence_association)
            {
                // 明显胜过字面整句的纠错句坐第一条整句后面；runtime 降位时保住这个座位（`ordering::runner_up_order_pinned`）。
                at += 1;
            } else {
                while at < result.len() && result[at].sentence_association {
                    at += 1;
                }
            }
        }
        let mut sentence = WordItem::new(
            typed,
            typo.sentence,
            (typo.score * 1000.0) as i64,
            CandidateSource::Generated,
            typo.key,
        );
        sentence.sentence_association = true;
        sentence.touch_supported = touch_supported;
        sentence.confident_correction = confident;
        sentence.sentence_words = typo.words;
        sentence.corrected_from = fold_reading(raw).into();
        result.insert(at, sentence);
    }

    /// 完整音节的长词续接（QD:732-749）：输入切分作为 `pinyin`，完整长键作为规范键。
    fn longer_phrase_candidates(
        &mut self,
        segmentation: &str,
        segments: &[String],
    ) -> Vec<WordItem> {
        if let Some(rows) = self.longer_row_cache.get_ref_by(segmentation) {
            return matched_items(rows.iter().cloned(), segmentation);
        }
        let rows = self.database.query_longer_phrases(
            segments,
            LONGER_PHRASE_EXTRA_SYLLABLES,
            LONGER_PHRASE_LIMIT,
        );
        self.longer_row_cache
            .insert(segmentation.to_owned(), rows.clone());
        matched_items(rows, segmentation)
    }

    /// 单条切分的词典页按原键缓存（QD:751-765），空查询仍为空。
    fn query_single_path(
        &mut self,
        raw: &str,
        segmentation: &str,
        segments: &[String],
    ) -> Vec<WordItem> {
        let cache_key = path_cache_key(raw, segmentation);
        if let Some(cached) = self.cache.get_ref_by(cache_key) {
            return cached.copy_rows(cache_key);
        }
        self.query_single_path_miss(cache_key, segmentation, segments)
    }

    /// 较短热前缀直接克隆到最终结果，避免建立随后立即搬走的中间候选页。
    fn append_single_path(
        &mut self,
        result: &mut Vec<WordItem>,
        raw: &str,
        segmentation: &str,
        segments: &[String],
    ) {
        if result.is_empty() && result.capacity() == 0 {
            *result = self.query_single_path(raw, segmentation, segments);
            return;
        }
        let cache_key = path_cache_key(raw, segmentation);
        if let Some(rows) = self.cache.get_ref_by(cache_key) {
            rows.append_to(cache_key, result);
            return;
        }
        let rows = self.query_single_path_miss(cache_key, segmentation, segments);
        Self::append_query_rows(result, rows);
    }

    /// 冷页仍保存紧凑副本并交出原查询结果；两个入口共用同一次未命中处理。
    fn query_single_path_miss(
        &mut self,
        cache_key: &str,
        segmentation: &str,
        segments: &[String],
    ) -> Vec<WordItem> {
        // 只复用未展开的基础词典行。命中也按原顺序写入两槽 FIFO，
        // 单字母展开页的淘汰时机不变，整句与纠错仍按本次输入计算。
        let share = self
            .mobile_prefix_pages
            .as_ref()
            .is_some_and(|pages| pages.accepts(cache_key, segmentation));
        if share {
            if let Some(rows) = self
                .mobile_prefix_pages
                .as_ref()
                .and_then(|p| p.get(cache_key))
            {
                self.cache.insert(cache_key.to_owned(), rows.clone().into());
                return rows.clone();
            }
        }
        let result = self.query_database(segments, segmentation);
        let page = if share
            && self
                .mobile_prefix_pages
                .as_mut()
                .is_some_and(|p| p.insert(cache_key, &result))
        {
            result.clone().into()
        } else {
            PathPage::from_dictionary(cache_key, &result)
        };
        self.cache.insert(cache_key.to_owned(), page);
        result
    }

    /// QD:830-869：单字母查首字母表，最多 24 行；其它输入走原级联查询。
    fn query_database(&mut self, segments: &[String], segmentation: &str) -> Vec<WordItem> {
        if segments.len() == 1 && segments[0].len() == 1 {
            let matched_code = if segmentation.is_empty() {
                segments[0].as_str()
            } else {
                segmentation
            };
            // 单字节 UTF-8 音节必为 ASCII；局部键只供查找，前缀与普通切分键分开。
            let key_bytes = [1, segments[0].as_bytes()[0]];
            let key = std::str::from_utf8(&key_bytes).expect("单字节音节与缓存前缀必须是 ASCII");
            if let Some(rows) = self.segment_row_cache.get_ref_by(key) {
                return self.mobile_matched_items(rows.iter().cloned(), matched_code);
            }
            let rows = self
                .database
                .query_initial(&segments[0], INITIAL_CANDIDATE_LIMIT);
            self.segment_row_cache
                .insert(format!("\u{1}{}", segments[0]), rows.clone());
            return self.mobile_matched_items(rows, matched_code);
        }
        // 音节已在 `resolve_segments` 规范化一次，直接使用标准键查找。
        let code = segmentation.is_empty().then(|| join_segments(segments));
        let key = code.as_deref().unwrap_or(segmentation);
        if let Some(rows) = self.segment_row_cache.get_ref_by(key) {
            return self.mobile_matched_items(rows.iter().cloned(), key);
        }
        let rows =
            self.database
                .query_segments_keyed_flat(segments, UNLIMITED_ROWS, QuerySource::Quanpin);
        self.segment_row_cache.insert(key.to_owned(), rows.clone());
        self.mobile_matched_items(rows, key)
    }

    fn mobile_matched_items(
        &self,
        rows: impl IntoIterator<Item = DictRow>,
        code: &str,
    ) -> Vec<WordItem> {
        if self.mobile_prefix_pages.as_ref().is_some_and(|p| p.active) {
            mobile_prefix_pages::shared_items(rows, code)
        } else {
            matched_items(rows, code)
        }
    }

    /// 显式和自动切分共用一次别名规范化，进入查询管线的音节保持标准拼写（QD:767-775）。
    fn resolve_segments(&mut self, raw: &str, segmentation: &str) -> Vec<String> {
        resolve_cached_segments(&mut self.segmentation_cache, raw, segmentation)
    }

    /// 拥有型解析入口只保留作旧查询的测试对照；产品按已核对的索引延迟取得副本。
    #[cfg(test)]
    fn resolution(
        &mut self,
        raw: &str,
        segmentation: &str,
        segments: &[String],
        types: u32,
    ) -> SeriesResolution {
        project_cached_resolution(
            &mut self.resolution_cache,
            raw,
            segmentation,
            segments,
            types,
            |resolution| resolution.into_owned(),
        )
        .1
    }

    /// 热投影不构造音节；冷未命中保留原音节备忘和解析副本，并交出计算结果。
    fn project_resolution<T>(
        &mut self,
        raw: &str,
        segmentation: &str,
        types: u32,
        project: impl FnOnce(Cow<'_, SeriesResolution>) -> T,
    ) -> T {
        let touch_sig = self.touch_signature(raw);
        let segmentation_cache = &mut self.segmentation_cache;
        let key_touches = &self.key_touches;
        let touch_input = &self.touch_input;
        let key_geometry = self.key_geometry.as_deref();
        let touch_tuning = self.touch_tuning;
        project_cached_resolution_with_touch(
            &mut self.resolution_cache,
            raw,
            segmentation,
            types,
            touch_sig.as_deref(),
            || {
                let segments = resolve_cached_segments(segmentation_cache, raw, segmentation);
                if let Some((slice, geometry)) = touch_slice(key_touches, touch_input, raw)
                    .filter(|s| s.iter().any(Option::is_some))
                    .zip(key_geometry)
                {
                    resolve_long_tail_query(
                        raw,
                        &segments,
                        types,
                        slice,
                        Some(geometry),
                        &touch_tuning,
                    )
                } else {
                    resolve_long_tail_query(raw, &segments, types, &[], None, &touch_tuning)
                }
            },
            project,
        )
        .1
    }

    /// Insert a row that is not there yet and journal it as the user's own (QD:1200-1212, QD:1234-1266). A row already present is success without a journal write.
    fn insert_new_word(&mut self, key: &str, word: &str, user_inserted: bool) -> Result<()> {
        if !self.database.is_open() {
            return Err(EngineError::failed(DICTIONARY_UNAVAILABLE));
        }
        if self.database.find_weight(key, word).is_some() {
            return Ok(());
        }
        self.database.insert_word(key, word)?;
        // The reference ignored a failed journal write. The row is in the working dictionary either way, so the caches are reset first; the error still reaches the caller, because a row missing from the journal is lost at the next generation.
        let journaled = record_learned_insert(
            &self.paths.user(USER_JOURNAL),
            PersonalDictionaryKind::Pinyin,
            key,
            word,
            INSERTED_WEIGHT,
            "",
            user_inserted,
        );
        self.reset_cache();
        journaled
    }

    /// QD:1409-1432.
    fn reset_cache_if_database_changed(&mut self) {
        if self.database.database_changed() {
            self.reset_cache();
        }
    }

    /// QD:283-293.
    fn drop_personal_scored_results(&mut self) {
        // Reading the model reloads it when another store or process changed the tables.
        drop(self.personal.model());
        let version = self.personal.version();
        if version == self.personal_version {
            return;
        }
        self.personal_version = version;
        for key in self.personal_scored_keys.drain() {
            self.series_cache.remove(&key);
        }
    }

    /// QD:271-281.
    fn remember_personal_scored_key(&mut self, key: String) {
        self.personal_scored_keys.insert(key);
        // The series cache evicts on its own, so keys it no longer holds are dropped here; otherwise the set grows for as long as the model's version stays put.
        if self.personal_scored_keys.len() > PERSONAL_SCORED_KEY_LIMIT {
            let series_cache = &self.series_cache;
            self.personal_scored_keys
                .retain(|key| series_cache.contains(key));
        }
    }
}

/// 模糊行默认留在字面候选之后；用户调频过的模糊行要和同覆盖的字典行按新权重比较，否则它永远跨不过字面候选组（#11321）。只在日志确认这条权重由用户写入时启用，保留未学习模糊候选的原有站位。
fn promote_learned_fuzzy_rows(rows: &mut [WordItem], user_db: &std::path::Path) {
    let learned = rows.iter().any(|row| {
        row.fuzzy
            && row.source.is_dictionary()
            && has_matching_user_weight(
                user_db,
                PersonalDictionaryKind::Pinyin,
                &row.canonical_pinyin,
                &row.word,
                row.weight,
            )
    });
    if !learned {
        return;
    }
    let mut start = 0;
    while start < rows.len() {
        let coverage = rows[start]
            .pinyin
            .bytes()
            .filter(|&byte| byte != b'\'')
            .count();
        let end = start
            + rows[start..]
                .iter()
                .take_while(|row| {
                    row.pinyin.bytes().filter(|&byte| byte != b'\'').count() == coverage
                })
                .count();
        let bucket = &mut rows[start..end];
        let positions: Vec<usize> = bucket
            .iter()
            .enumerate()
            .filter_map(|(index, row)| row.source.is_dictionary().then_some(index))
            .collect();
        let mut dictionary: Vec<WordItem> = positions
            .iter()
            .map(|&index| bucket[index].clone())
            .collect();
        dictionary.sort_by_key(|row| {
            let learned = !row.fuzzy
                || has_matching_user_weight(
                    user_db,
                    PersonalDictionaryKind::Pinyin,
                    &row.canonical_pinyin,
                    &row.word,
                    row.weight,
                );
            std::cmp::Reverse(if learned { row.weight } else { i64::MIN })
        });
        for (index, row) in positions.into_iter().zip(dictionary) {
            bucket[index] = row;
        }
        start = end;
    }
}

/// 按缓存字段拆分借用，使调用方能同时读取系列槽配置；完整键核对和冷副本规则集中保留。
#[cfg(test)]
fn project_cached_resolution<T>(
    cache: &mut FifoCache<u64, CachedResolution>,
    raw: &str,
    segmentation: &str,
    segments: &[String],
    types: u32,
    project: impl FnOnce(Cow<'_, SeriesResolution>) -> T,
) -> (u64, T) {
    project_cached_resolution_with(
        cache,
        raw,
        segmentation,
        types,
        || resolve_series_query(raw, segments, types),
        project,
    )
}

/// 解析热命中不调用构造闭包；常规查询因此可把音节拥有值延迟到真正未命中时。
#[cfg(test)]
fn project_cached_resolution_with<T>(
    cache: &mut FifoCache<u64, CachedResolution>,
    raw: &str,
    segmentation: &str,
    types: u32,
    resolve: impl FnOnce() -> SeriesResolution,
    project: impl FnOnce(Cow<'_, SeriesResolution>) -> T,
) -> (u64, T) {
    project_cached_resolution_with_touch(cache, raw, segmentation, types, None, resolve, project)
}

fn project_cached_resolution_with_touch<T>(
    cache: &mut FifoCache<u64, CachedResolution>,
    raw: &str,
    segmentation: &str,
    types: u32,
    touch_sig: Option<&str>,
    resolve: impl FnOnce() -> SeriesResolution,
    project: impl FnOnce(Cow<'_, SeriesResolution>) -> T,
) -> (u64, T) {
    let hash = resolution_cache_hash_with_touch(types, raw, segmentation, touch_sig);
    if let Some(cached) = cache.get_ref(&hash) {
        if resolution_cache_key_matches_with_touch(&cached.key, types, raw, segmentation, touch_sig)
        {
            return (hash, project(Cow::Borrowed(&cached.resolution)));
        }
    }
    let resolution = resolve();
    let key = match touch_sig {
        Some(sig) => format!("{types}\u{1f}{raw}\u{1f}{segmentation}\u{1f}{sig}"),
        None => format!("{types}\u{1f}{raw}\u{1f}{segmentation}"),
    };
    cache.insert(
        hash,
        CachedResolution {
            key,
            resolution: resolution.clone(),
        },
    );
    (hash, project(Cow::Owned(resolution)))
}

/// 直接构造拥有型候选；缓存行可用惰性克隆迭代，避免完整的中间行页。
fn matched_items(rows: impl IntoIterator<Item = DictRow>, matched_code: &str) -> Vec<WordItem> {
    rows.into_iter()
        .map(|row| {
            WordItem::new(
                matched_code,
                row.value,
                row.weight,
                CandidateSource::Database,
                row.key,
            )
        })
        .collect()
}

/// `tbl_1_<c>` 的行转成 `WordItem(key, value, weight, Database, key)`。
fn initial_items(rows: Vec<DictRow>) -> Vec<WordItem> {
    rows.into_iter()
        .map(|row| {
            WordItem::new(
                row.key.clone(),
                row.value,
                row.weight,
                CandidateSource::Database,
                row.key,
            )
        })
        .collect()
}

/// `query_lattice_span` 经过跨度缓存；哈希碰撞时重新查库，不混用不同跨度或上限的结果。
/// 跨度来自已切分的音节，每项不含撇号，因此分隔符编码能核对原样音节边界。
fn cached_lattice_span(
    database: &PinyinDatabase,
    cache: &mut FifoCache<u64, CachedLatticeSpan>,
    span: &[String],
    span_limit: usize,
) -> Vec<DictRow> {
    let hash = lattice_span_cache_hash(span_limit, span);
    if let Some(cached) = cache.get_ref(&hash) {
        if lattice_span_cache_key_matches(cached, span_limit, span) {
            return cached.rows.clone();
        }
    }
    let rows = if has_only_complete_pinyin_segments(span) {
        database.query_lattice_span(span, span_limit)
    } else {
        database.query_lattice_span_with_incomplete_segments(span, span_limit)
    };
    let mut key = String::with_capacity(span.iter().map(|syllable| syllable.len() + 1).sum());
    for syllable in span {
        key.push('\'');
        key.push_str(syllable);
    }
    cache.insert(
        hash,
        CachedLatticeSpan {
            span_limit,
            span: key,
            rows: rows.clone(),
        },
    );
    rows
}

#[cfg(test)]
fn ensure_cached_lattice_span(
    database: &PinyinDatabase,
    cache: &mut FifoCache<u64, CachedLatticeSpan>,
    span: &[String],
    span_limit: usize,
) {
    let hash = lattice_span_cache_hash(span_limit, span);
    if let Some(cached) = cache.get_ref(&hash) {
        if lattice_span_cache_key_matches(cached, span_limit, span) {
            // 预热批次可能命中上一轮缓存；把命中项移到队尾，避免后续冷跨度插入时把本轮早先命中的项驱逐，导致借用查询找不到刚预热的行。
            let cached = cache
                .remove(&hash)
                .expect("lattice span cache hit disappeared");
            cache.insert(hash, cached);
            return;
        }
    }
    let rows = if has_only_complete_pinyin_segments(span) {
        database.query_lattice_span(span, span_limit)
    } else {
        database.query_lattice_span_with_incomplete_segments(span, span_limit)
    };
    let mut key = String::with_capacity(span.iter().map(|syllable| syllable.len() + 1).sum());
    for syllable in span {
        key.push('\'');
        key.push_str(syllable);
    }
    cache.insert(
        hash,
        CachedLatticeSpan {
            span_limit,
            span: key,
            rows,
        },
    );
}

fn cached_lattice_span_ref<'a>(
    cache: &'a FifoCache<u64, CachedLatticeSpan>,
    span: &[String],
    span_limit: usize,
) -> Option<&'a [DictRow]> {
    let hash = lattice_span_cache_hash(span_limit, span);
    let cached = cache.get_ref(&hash)?;
    lattice_span_cache_key_matches(cached, span_limit, span).then_some(cached.rows.as_slice())
}

fn warm_lattice_span_cache(
    database: &PinyinDatabase,
    cache: &mut FifoCache<u64, CachedLatticeSpan>,
    syllables: &[String],
    span_limit: usize,
    max_phrase_syllables: usize,
) {
    let max_len = max_phrase_syllables.max(1);
    let max_spans = lattice_span_count(syllables.len(), max_len);
    let may_evict = cache.len().saturating_add(max_spans) > cache.capacity();
    let mut hits: Vec<u64> = Vec::new();
    let mut uncached_complete: Vec<(usize, usize, u64, String, String)> = Vec::new();
    let mut uncached_other: Vec<(usize, usize, u64)> = Vec::new();
    let mut intact = None;
    for start in 0..syllables.len() {
        if cancellation::cancelled() {
            break;
        }
        for end in start + 1..=syllables.len().min(start + max_len) {
            let span = &syllables[start..end];
            let hash = lattice_span_cache_hash(span_limit, span);
            if let Some(cached) = cache.get_ref(&hash) {
                if lattice_span_cache_key_matches(cached, span_limit, span) {
                    if may_evict {
                        hits.push(hash);
                    }
                    continue;
                }
            }
            if span_limit > 0 && has_only_complete_pinyin_segments(span) {
                let intact = *intact.get_or_insert_with(intact_pinyin_set);
                let mut normalized_ok = true;
                let mut norm_len = span.len().saturating_sub(1);
                for syllable in span {
                    let norm = canonical_lattice_syllable(syllable);
                    if !intact.contains(norm) {
                        normalized_ok = false;
                        break;
                    }
                    norm_len += norm.len();
                }
                if normalized_ok {
                    let first = canonical_lattice_syllable(&span[0])
                        .as_bytes()
                        .first()
                        .copied();
                    if let Some(table) = first.and_then(|byte| quanpin_table(span.len(), byte)) {
                        let mut norm_key = String::with_capacity(norm_len);
                        for (index, syllable) in span.iter().enumerate() {
                            if index > 0 {
                                norm_key.push('\'');
                            }
                            norm_key.push_str(canonical_lattice_syllable(syllable));
                        }
                        uncached_complete.push((start, end, hash, table, norm_key));
                        continue;
                    }
                }
            }
            uncached_other.push((start, end, hash));
        }
    }
    let total_uncached = uncached_complete.len() + uncached_other.len();
    if total_uncached == 0 {
        return;
    }
    if cache.len().saturating_add(total_uncached) > cache.capacity() {
        for hash in hits {
            cache.requeue(&hash);
        }
    }
    if !uncached_complete.is_empty() {
        let has_shared_table = !database.has_mmap()
            && uncached_complete.len() >= 2
            && uncached_complete
                .iter()
                .enumerate()
                .any(|(i, (_, _, _, t, _))| {
                    uncached_complete[i + 1..]
                        .iter()
                        .any(|(_, _, _, other, _)| other == t)
                });
        if has_shared_table {
            let mut keys_by_table: BTreeMap<String, Vec<&str>> = BTreeMap::new();
            for (_, _, _, table, norm_key) in &uncached_complete {
                let bucket = keys_by_table.entry(table.clone()).or_default();
                if !bucket.contains(&norm_key.as_str()) {
                    bucket.push(norm_key.as_str());
                }
            }
            let fetched = database.query_lattice_spans_batch(
                &keys_by_table,
                span_limit,
                uncached_complete.len(),
            );
            for (start, end, hash, _, norm_key) in uncached_complete {
                let span = &syllables[start..end];
                let rows = fetched.get(&norm_key).cloned().unwrap_or_default();
                let mut key =
                    String::with_capacity(span.iter().map(|syllable| syllable.len() + 1).sum());
                for syllable in span {
                    key.push('\'');
                    key.push_str(syllable);
                }
                cache.insert(
                    hash,
                    CachedLatticeSpan {
                        span_limit,
                        span: key,
                        rows,
                    },
                );
            }
        } else {
            for (start, end, hash, table, norm_key) in uncached_complete {
                let span = &syllables[start..end];
                let rows = database.query_exact_table_rows(&table, &norm_key, span_limit);
                let mut key =
                    String::with_capacity(span.iter().map(|syllable| syllable.len() + 1).sum());
                for syllable in span {
                    key.push('\'');
                    key.push_str(syllable);
                }
                cache.insert(
                    hash,
                    CachedLatticeSpan {
                        span_limit,
                        span: key,
                        rows,
                    },
                );
            }
        }
    }
    for (start, end, hash) in uncached_other {
        let span = &syllables[start..end];
        let rows = if has_only_complete_pinyin_segments(span) {
            database.query_lattice_span(span, span_limit)
        } else {
            database.query_lattice_span_with_incomplete_segments(span, span_limit)
        };
        let mut key = String::with_capacity(span.iter().map(|syllable| syllable.len() + 1).sum());
        for syllable in span {
            key.push('\'');
            key.push_str(syllable);
        }
        cache.insert(
            hash,
            CachedLatticeSpan {
                span_limit,
                span: key,
                rows,
            },
        );
    }
}

/// `sentence_decode_cache` 的键：音节串、这次查询的纠错类型、是否规划纠错整句、是不是一句话的开头，以及挂着整句打分器时的上文。纠错整句只在纠错类型和规划允许时才解，句首的语气词要扣分（`LatticeOptions::opens_sentence`），同一串音节在这些情况下的结果不同。
fn sentence_decode_key_with_touch(
    segments: &[String],
    types: u32,
    typo_mode: SentenceTypoMode,
    opens_sentence: bool,
    model_context: Option<&str>,
    touch_sig: Option<&str>,
) -> String {
    let touch_extra = touch_sig.map_or(0, |sig| sig.len() + 1);
    let mut key = String::with_capacity(
        segments
            .iter()
            .map(|segment| segment.len() + 1)
            .sum::<usize>()
            + 20
            + touch_extra,
    );
    for (index, segment) in segments.iter().enumerate() {
        if cancellation::cancelled() {
            break;
        }
        if index > 0 {
            key.push('\'');
        }
        key.push_str(segment);
    }
    key.push('\u{1f}');
    key.push_str(&types.to_string());
    match typo_mode {
        SentenceTypoMode::Disabled => key.push('-'),
        SentenceTypoMode::Clean => key.push('t'),
        SentenceTypoMode::CorrectedPrimary => key.push('p'),
        SentenceTypoMode::CorrectedAlternative(skip_mask) => {
            use std::fmt::Write;
            let _ = write!(&mut key, "a{skip_mask:x}");
        }
    }
    key.push(if opens_sentence { 's' } else { '-' });
    // 挂着整句打分器时，解出来的整句随上文而变。
    if let Some(context) = model_context {
        key.push('\u{1f}');
        key.push_str(context);
    }
    if let Some(sig) = touch_sig {
        key.push('\u{1f}');
        key.push_str(sig);
    }
    key
}

fn lattice_span_count(syllable_count: usize, max_phrase_syllables: usize) -> usize {
    let max_len = max_phrase_syllables.max(1);
    (0..syllable_count)
        .map(|start| syllable_count.min(start.saturating_add(max_len)) - start)
        .sum()
}

fn lattice_span_cache_hash(span_limit: usize, span: &[String]) -> u64 {
    let mut hasher = DefaultHasher::new();
    span_limit.hash(&mut hasher);
    span.hash(&mut hasher);
    hasher.finish()
}

fn span_key_matches(cached_span: &str, span: &[String]) -> bool {
    let mut remaining = cached_span;
    for syllable in span {
        let Some(rest) = remaining.strip_prefix('\'') else {
            return false;
        };
        let Some(rest) = rest.strip_prefix(syllable) else {
            return false;
        };
        remaining = rest;
    }
    remaining.is_empty()
}

fn lattice_span_cache_key_matches(
    cached: &CachedLatticeSpan,
    span_limit: usize,
    span: &[String],
) -> bool {
    cached.span_limit == span_limit && span_key_matches(&cached.span, span)
}

/// 预热九键预计算跨度缓存，并把每个跨度的哈希按 `(start, end)` 遍历序写入 `hashes` 供建图零重算读取。
fn warm_fast_span_cache(
    database: &PinyinDatabase,
    cache: &mut FifoCache<u64, CachedFastSpan>,
    syllables: &[String],
    span_limit: usize,
    max_len: usize,
    options: &crate::lattice::decode::LatticeOptions<'_>,
    hashes: &mut Vec<u64>,
) {
    let max_spans = lattice_span_count(syllables.len(), max_len);
    let may_evict = cache.len().saturating_add(max_spans) > cache.capacity();
    hashes.clear();
    hashes.reserve(max_spans);
    let mut hits: Vec<u64> = Vec::new();
    let mut misses: Vec<(usize, usize, u64)> = Vec::new();
    for start in 0..syllables.len() {
        if cancellation::cancelled() {
            break;
        }
        // 同一起点从短到长只多一个音节。桶键复用上一段的状态，
        // 命中仍逐音节核对完整拼写和条数上限。
        use crate::lattice::ngram::{fnv1a_mix, fnv1a_separate, fnv1a_words};
        let mut hash = fnv1a_words(&[]) ^ span_limit as u64;
        for end in start + 1..=syllables.len().min(start + max_len) {
            let span = &syllables[start..end];
            hash = fnv1a_mix(fnv1a_separate(hash), &syllables[end - 1]);
            hashes.push(hash);
            if let Some(cached) = cache.get_ref(&hash) {
                if cached.span_limit == span_limit && span_key_matches(&cached.span, span) {
                    if may_evict {
                        hits.push(hash);
                    }
                    continue;
                }
            }
            misses.push((start, end, hash));
        }
    }
    if misses.is_empty() {
        return;
    }
    if cache.len().saturating_add(misses.len()) > cache.capacity() {
        for hash in hits {
            cache.requeue(&hash);
        }
    }
    let mut intact = None;
    let mut norm_key = String::new();
    for (start, end, hash) in misses {
        if cancellation::cancelled() {
            break;
        }
        let span = &syllables[start..end];
        let rows = if span_limit > 0 && has_only_complete_pinyin_segments(span) {
            let intact = *intact.get_or_insert_with(intact_pinyin_set);
            let mut ok = true;
            for syllable in span {
                let norm = canonical_lattice_syllable(syllable);
                if !intact.contains(norm) {
                    ok = false;
                    break;
                }
            }
            if ok {
                let first = canonical_lattice_syllable(&span[0])
                    .as_bytes()
                    .first()
                    .copied();
                if let Some(table) = first.and_then(|byte| quanpin_table(span.len(), byte)) {
                    norm_key.clear();
                    for (idx, syllable) in span.iter().enumerate() {
                        if idx > 0 {
                            norm_key.push('\'');
                        }
                        norm_key.push_str(canonical_lattice_syllable(syllable));
                    }
                    database.query_exact_table_rows(&table, &norm_key, span_limit)
                } else {
                    database.query_lattice_span(span, span_limit)
                }
            } else {
                database.query_lattice_span(span, span_limit)
            }
        } else {
            database.query_lattice_span_with_incomplete_segments(span, span_limit)
        };
        let edges = FastSpanEdge::from_rows(rows, span, options);
        let mut key = String::with_capacity(span.iter().map(|s| s.len() + 1).sum());
        for syllable in span {
            key.push('\'');
            key.push_str(syllable);
        }
        cache.insert(
            hash,
            CachedFastSpan {
                span_limit,
                span: key,
                edges,
            },
        );
    }
}

// 只有参数字节恰好等于音节拼接结果才借用，保留空段、别名及嵌入撇号的旧键。
fn series_prefix_key<'a>(segmentation: &'a str, segments: &[String]) -> Cow<'a, str> {
    let mut remaining = segmentation;
    for (index, segment) in segments.iter().enumerate() {
        if cancellation::cancelled() {
            break;
        }
        if index != 0 {
            let Some(rest) = remaining.strip_prefix('\'') else {
                return Cow::Owned(join_segments(segments));
            };
            remaining = rest;
        }
        let Some(rest) = remaining.strip_prefix(segment.as_str()) else {
            return Cow::Owned(join_segments(segments));
        };
        remaining = rest;
    }
    if remaining.is_empty() {
        Cow::Borrowed(segmentation)
    } else {
        Cow::Owned(join_segments(segments))
    }
}

#[cfg(test)]
fn truncate_last_segment(segmentation: &mut String) {
    if let Some(boundary) = segmentation.rfind('\'') {
        segmentation.truncate(boundary);
    } else {
        segmentation.clear();
    }
}

#[cfg(test)]
fn series_slot_key(
    cache_key: &str,
    options: &SentenceAssociationOptions,
    has_rerankers: bool,
    rescoring_context: &str,
) -> String {
    series_slot_key_with_touch(cache_key, options, has_rerankers, rescoring_context, None)
}

fn series_slot_key_with_touch(
    cache_key: &str,
    options: &SentenceAssociationOptions,
    has_rerankers: bool,
    rescoring_context: &str,
    touch_sig: Option<&str>,
) -> String {
    let context_suffix = if has_rerankers {
        rescoring_context.len() + 1
    } else {
        0
    };
    let touch_suffix = touch_sig.map_or(0, |sig| sig.len() + 1);
    let mut slot = String::with_capacity(cache_key.len() + 5 + context_suffix + touch_suffix);
    slot.push_str(cache_key);
    slot.push('\u{1f}');
    slot.push('S');
    slot.push(if options.word_lattice { '1' } else { '0' });
    slot.push(if options.neural_keyboard { '1' } else { '0' });
    slot.push(if options.show_next_on_duplicate {
        '1'
    } else {
        '0'
    });
    if has_rerankers {
        slot.push('\u{1f}');
        slot.push_str(rescoring_context);
    }
    if let Some(sig) = touch_sig {
        slot.push('\u{1f}');
        slot.push_str(sig);
    }
    slot
}

fn fuzzy_segmentation<'a>(segmentation: &'a str, normalized_segments: &[String]) -> Cow<'a, str> {
    if segmentation.is_empty() {
        Cow::Owned(join_segments(normalized_segments))
    } else {
        Cow::Borrowed(segmentation)
    }
}

fn fuzzy_cache_hash(rules: u32, segmentation: &str) -> u64 {
    let mut hasher = DefaultHasher::new();
    rules.hash(&mut hasher);
    segmentation.hash(&mut hasher);
    hasher.finish()
}

fn fuzzy_cache_key_matches(cached: &CachedFuzzyCandidates, rules: u32, segmentation: &str) -> bool {
    cached.rules == rules && cached.segmentation == segmentation
}

/// 行缓存命中时把热页直接投影进结果，返回那一项记下的路径条数；没命中时什么也不做，把读音原样交回，给 [`append_queried_fuzzy_rows`] 去查。
fn append_cached_fuzzy_rows<'a>(
    cache: &mut FifoCache<u64, CachedFuzzyRows>,
    rules: u32,
    limit: usize,
    typed: impl Into<Cow<'a, str>>,
    result: &mut Vec<WordItem>,
) -> std::result::Result<usize, Cow<'a, str>> {
    let typed = typed.into();
    let hash = fuzzy_row_cache_hash(rules, limit, &typed);
    match cache.get_ref(&hash) {
        Some(cached) if fuzzy_row_cache_key_matches(cached, rules, limit, &typed) => {
            append_fuzzy_items(&cached.rows, &cached.typed, result);
            Ok(cached.path_count)
        }
        _ => Err(typed),
    }
}

/// 行缓存没命中：按展开好的路径查库，整页连同这段读音存进行缓存，再像命中时一样投影进结果，候选与缓存页共用文字字段。
fn append_queried_fuzzy_rows<'a>(
    database: &PinyinDatabase,
    cache: &mut FifoCache<u64, CachedFuzzyRows>,
    paths: &[Vec<String>],
    rules: u32,
    limit: usize,
    typed: impl Into<Cow<'a, str>>,
    result: &mut Vec<WordItem>,
) {
    // 按长度复制一份：缓存页一直留着它，调用方交来的缓冲区可能带着多余的容量。
    let typed = SharedString::from(typed.into().as_ref());
    let hash = fuzzy_row_cache_hash(rules, limit, &typed);
    let page = database.query_exact_segmentations_keyed_flat(paths, FUZZY_ROW_LIMIT);
    // 按行数申请：原地收集会沿用 SQLite 页按上限预留的整块缓冲区，缓存页就一直占着它。
    let mut rows = Vec::with_capacity(page.len());
    rows.extend(page.into_iter().map(FuzzyRow::from));
    append_fuzzy_items(&rows, &typed, result);
    cache.insert(
        hash,
        CachedFuzzyRows {
            rules,
            limit,
            typed,
            path_count: paths.len(),
            rows,
        },
    );
}

/// 把一页模糊行投影成候选：读音、完整拼音和词面都只加引用计数。
fn append_fuzzy_items(rows: &[FuzzyRow], typed: &SharedString, result: &mut Vec<WordItem>) {
    result.reserve(rows.len());
    result.extend(rows.iter().map(|row| WordItem {
        pinyin: typed.clone(),
        canonical_pinyin: row.key.clone(),
        word: row.value.clone(),
        weight: row.weight,
        source: CandidateSource::Database,
        fuzzy: true,
        ..WordItem::default()
    }));
}

/// 模糊合并切开的一个音节，连同到它为止的前缀的读法组合数（各音节读法个数饱和相乘），即这一前缀不受上限截断时能展开的路径条数加一。
struct CountedSyllable<'a> {
    text: &'a str,
    combinations: usize,
}

impl AsRef<str> for CountedSyllable<'_> {
    fn as_ref(&self) -> &str {
        self.text
    }
}

/// 行缓存键里的上限。同一组音节展开出的路径只取决于 `limit` 与读法组合数 `combinations` 中较小的那个（见 [`fuzzy_segmentations`]），所以不受上限截断（`combinations <= limit`）时一律记作 `FUZZY_SEGMENTATION_LIMIT`：九键一键的二三十条切分各自剩下的预算不同，同一段读音前缀原来会因为上限不同而反复查库（#10457）。受截断时保留实际上限。键里的数总是「用它展开会得到同样的路径」，所以命中项与重新查库完全相同。
fn fuzzy_row_key_limit(combinations: usize, limit: usize) -> usize {
    if combinations <= limit {
        FUZZY_SEGMENTATION_LIMIT
    } else {
        limit
    }
}

fn fuzzy_row_cache_hash(rules: u32, limit: usize, typed: &str) -> u64 {
    let mut hasher = DefaultHasher::new();
    rules.hash(&mut hasher);
    limit.hash(&mut hasher);
    typed.hash(&mut hasher);
    hasher.finish()
}

fn fuzzy_row_cache_key_matches(
    cached: &CachedFuzzyRows,
    rules: u32,
    limit: usize,
    typed: &str,
) -> bool {
    cached.rules == rules && cached.limit == limit && cached.typed == typed
}

fn path_cache_key<'a>(raw: &'a str, segmentation: &'a str) -> &'a str {
    if segmentation.is_empty() {
        raw
    } else {
        segmentation
    }
}

fn resolve_long_tail_query(
    raw: &str,
    segments: &[String],
    types: u32,
    touches: &[Option<KeyTouch>],
    geometry: Option<&KeyGeometry>,
    tuning: &TouchTuning,
) -> SeriesResolution {
    let result = if geometry.is_some() {
        resolve_series_query_with_touch(raw, segments, types, touches, geometry, tuning)
    } else {
        resolve_series_query(raw, segments, types)
    };
    if raw.len() <= 64
        || raw.len() > 128
        || raw.contains('\'')
        || types == 0
        || has_only_complete_pinyin_segments(segments)
    {
        return result;
    }
    let mut attempts = 0;
    for split in (raw.len().saturating_sub(64)..raw.len()).rev() {
        if !raw.is_char_boundary(split) {
            continue;
        }
        let prefix = crate::pinyin::segment::cut_one_piece_min_segments(&raw[..split], true);
        if prefix.is_empty() || !has_only_complete_pinyin_segments(&prefix) {
            continue;
        }
        if prefix
            .last()
            .is_some_and(|last| is_intact(&format!("{last}{}", raw.as_bytes()[split] as char)))
        {
            continue;
        }
        attempts += 1;
        if attempts > 8 {
            break;
        }
        let tail = crate::pinyin::segment::cut_one_piece_min_segments(&raw[split..], true);
        let mut corrected = resolve_series_query_with_touch(
            &raw[split..],
            &tail,
            types,
            touches.get(split..).unwrap_or_default(),
            geometry,
            tuning,
        );
        if !corrected.corrected_input {
            continue;
        }
        for cut in std::iter::once(&mut corrected.corrected)
            .chain(corrected.alternative_corrected_cuts.iter_mut())
            .chain(corrected.costlier_corrected_cuts.iter_mut())
        {
            cut.splice(0..0, prefix.iter().cloned());
        }
        corrected.segmentation = join_segments(&corrected.corrected);
        corrected.cache_key = format!(
            "C:{}",
            series_cache_key(raw, &corrected.segmentation, types)
        );
        return corrected;
    }
    result
}

/// 自动切分的冷副本先写入备忘，别名规范化只修改返回值，保留原有缓存容量与内容。
fn resolve_cached_segments(
    cache: &mut FifoCache<String, Vec<String>>,
    raw: &str,
    segmentation: &str,
) -> Vec<String> {
    let mut segments = if segmentation.is_empty() {
        if let Some(cached) = lookup_cached_segments(cache, raw) {
            cached
        } else {
            let segments = first_correction_cut(raw).unwrap_or_default();
            cache.insert(raw.to_owned(), segments.clone());
            segments
        }
    } else {
        split_segments(segmentation)
    };
    normalize_umlaut_aliases(&mut segments);
    segments
}

fn lookup_cached_segments(
    cache: &FifoCache<String, Vec<String>>,
    key: &str,
) -> Option<Vec<String>> {
    cache.get_ref_by(key).cloned()
}

#[cfg(test)]
fn resolution_cache_hash(types: u32, raw: &str, segmentation: &str) -> u64 {
    resolution_cache_hash_with_touch(types, raw, segmentation, None)
}

fn resolution_cache_hash_with_touch(
    types: u32,
    raw: &str,
    segmentation: &str,
    touch_sig: Option<&str>,
) -> u64 {
    let mut hasher = DefaultHasher::new();
    types.hash(&mut hasher);
    raw.hash(&mut hasher);
    segmentation.hash(&mut hasher);
    if let Some(sig) = touch_sig {
        sig.hash(&mut hasher);
    }
    hasher.finish()
}

#[cfg(test)]
fn resolution_cache_key_matches(key: &str, types: u32, raw: &str, segmentation: &str) -> bool {
    resolution_cache_key_matches_with_touch(key, types, raw, segmentation, None)
}

fn resolution_cache_key_matches_with_touch(
    key: &str,
    types: u32,
    raw: &str,
    segmentation: &str,
    touch_sig: Option<&str>,
) -> bool {
    let mut parts = key.split('\u{1f}');
    parts.next().and_then(|part| part.parse().ok()) == Some(types)
        && parts.next() == Some(raw)
        && parts.next() == Some(segmentation)
        && parts.next() == touch_sig
        && parts.next().is_none()
}

/// The readings that compete with the primary one (QD:394-443): with a mask, the same-cost corrections and then every correction-mode cut; for a short all-complete input, every complete segmentation of the letters. Deduplicated against the primary and the costlier cuts, at most 32.
fn alternative_segmentations(
    raw: &str,
    segments: &[String],
    resolution: &SeriesResolution,
    types: u32,
) -> Vec<Vec<String>> {
    let mut alternatives = Vec::new();
    // Seeding the costlier cuts keeps them out of the frequency-competing tier; they are appended after it.
    let mut seen: [Option<String>; ALTERNATIVE_SEGMENTATION_SEEN_CAPACITY] =
        std::array::from_fn(|_| None);
    let mut seen_length = 0;
    let primary_segmentation = resolution.segmentation.as_str();
    for cut in &resolution.costlier_corrected_cuts {
        remember_segmentation_key(
            &mut seen,
            &mut seen_length,
            primary_segmentation,
            join_segments(cut),
        );
    }
    let mut append = |candidate: Vec<String>| {
        let key = join_segments(&candidate);
        if !key.is_empty()
            && alternatives.len() < SYLLABLE_GRAPH_PATH_LIMIT
            && remember_segmentation_key(&mut seen, &mut seen_length, primary_segmentation, key)
        {
            if alternatives.is_empty() {
                alternatives.reserve(SYLLABLE_GRAPH_PATH_LIMIT);
            }
            alternatives.push(candidate);
        }
    };
    // Correction-mode alternatives follow the autocorrect switch; offering them unconditionally made a misspelled "sahng" produce the corrected word with autocorrection turned off. Correction alternatives go first: they explain the letters actually typed, which the alias readings after them do not.
    if types != 0 {
        for cut in &resolution.alternative_corrected_cuts {
            append(cut.to_vec());
        }
        for cut in cut_pinyin_by_mode(raw, CutMode::Correction) {
            append(cut);
        }
    } else if !raw.contains('\'')
        && segments.len() > MAX_SYLLABLES_FOR_MULTIPLE_SEGMENTATIONS
        && has_only_complete_pinyin_segments(segments)
    {
        // 长句超过全图枚举上限时，仍保留同音节数的字面重切（如 `fan'gan` 与 `fang'an`），不放开跨音节数的纠错切分。
        for cut in cut_pinyin_by_mode(raw, CutMode::Correction) {
            if cut.len() == segments.len() && is_literal_segmentation(raw, &cut) {
                append(cut);
            }
        }
    }
    if !raw.contains('\'')
        && segments.len() <= MAX_SYLLABLES_FOR_MULTIPLE_SEGMENTATIONS
        && has_only_complete_pinyin_segments(segments)
    {
        let graph = build_syllable_graph(raw);
        for path in enumerate_complete_segmentations(&graph, SYLLABLE_GRAPH_PATH_LIMIT) {
            append(path);
        }
    }
    alternatives
}

fn remember_segmentation_key(
    seen: &mut [Option<String>; ALTERNATIVE_SEGMENTATION_SEEN_CAPACITY],
    seen_length: &mut usize,
    primary: &str,
    key: String,
) -> bool {
    if key == primary
        || *seen_length == ALTERNATIVE_SEGMENTATION_SEEN_CAPACITY
        || seen[..*seen_length]
            .iter()
            .flatten()
            .any(|existing| existing == &key)
    {
        return false;
    }
    seen[*seen_length] = Some(key);
    *seen_length += 1;
    true
}

/// 仅接受没有手动边界、没有替换字母的完整切分。
fn is_literal_segmentation(raw: &str, segments: &[String]) -> bool {
    !raw.contains('\'')
        && has_only_complete_pinyin_segments(segments)
        && segments
            .iter()
            .flat_map(|segment| segment.bytes())
            .eq(raw.bytes())
}

/// 切分在忽略隔音符和 `u`/`v` 别名后仍与原始字母不同，说明 `CutMode::Correction` 已经修过一处错键。
fn reading_differs_beyond_umlaut_alias(raw: &str, segmentation: &str) -> bool {
    let fold = |byte: u8| match byte.to_ascii_lowercase() {
        b'v' => b'u',
        other => other,
    };
    !raw.contains('\'')
        && !raw
            .bytes()
            .filter(|&byte| byte != b'\'')
            .map(fold)
            .eq(segmentation.bytes().filter(|&byte| byte != b'\'').map(fold))
}

/// Letters of a row's matched code, what the fuzzy merge sorts by.
fn matched_letters(pinyin: &str) -> usize {
    pinyin.bytes().filter(|&byte| byte != b'\'').count()
}

fn syllable_count(pinyin: &str) -> usize {
    if pinyin.is_empty() {
        0
    } else {
        pinyin.bytes().filter(|&byte| byte == b'\'').count() + 1
    }
}

fn rank_equal_syllable_literal_sentences(
    result: &mut [WordItem],
    full_letters: usize,
    primary_syllables: usize,
) {
    let bucket_len = result
        .iter()
        .take_while(|item| matched_letters(&item.pinyin) == full_letters)
        .count();
    let is_target = |item: &WordItem| {
        item.source == CandidateSource::Generated
            && item.sentence_association
            && item.corrected_from.is_empty()
            && !item.fuzzy
            && syllable_count(&item.canonical_pinyin) == primary_syllables
    };
    for i in 1..bucket_len {
        if !is_target(&result[i]) {
            continue;
        }
        let mut cur = i;
        for prev in (0..i).rev() {
            if !is_target(&result[prev]) {
                continue;
            }
            if result[prev].weight < result[cur].weight {
                result.swap(prev, cur);
                cur = prev;
            } else {
                break;
            }
        }
    }
}

fn same_row_horizontal_neighbors(left: u8, right: u8) -> bool {
    const ROWS: [&[u8]; 3] = [b"qwertyuiop", b"asdfghjkl", b"zxcvbnm"];
    if left == right {
        return false;
    }
    for row in ROWS {
        if let (Some(li), Some(ri)) = (
            row.iter().position(|&b| b == left),
            row.iter().position(|&b| b == right),
        ) {
            return li.abs_diff(ri) == 1;
        }
    }
    false
}

/// 单处邻键滑音若把碎裂字面串恢复为全多字高频词句，允许升至首位；无触点时只放行声母同行水平邻键（如 `f`/`g`、`g`/`h`），有真实近邻触点支撑（`touch_backed`）时亦放行韵母/中间位邻键。
fn quanpin_neighbor_slip_leads(
    database: &PinyinDatabase,
    segments: &[String],
    literal: &WordItem,
    typo: &TypoSentence,
    touch_backed: bool,
) -> bool {
    if !literal.sentence_association
        || typo.edges != 1
        || typo.words.len() < 2
        || !typo.words.iter().all(|word| count_han_chars(word) >= 2)
    {
        return false;
    }
    let typo_segments = split_segments(&typo.key);
    if typo_segments.len() != segments.len() {
        return false;
    }
    let mut diff_syllable = None;
    for (idx, (lit_seg, corr_seg)) in segments.iter().zip(&typo_segments).enumerate() {
        if lit_seg == corr_seg {
            continue;
        }
        if diff_syllable.is_some() || lit_seg.len() != corr_seg.len() {
            return false;
        }
        let mut byte_diff = None;
        for (b_idx, (&lb, &cb)) in lit_seg
            .as_bytes()
            .iter()
            .zip(corr_seg.as_bytes())
            .enumerate()
        {
            if lb == cb {
                continue;
            }
            if byte_diff.is_some() {
                return false;
            }
            if touch_backed {
                if !keys_adjacent(lb, cb) {
                    return false;
                }
            } else if b_idx != 0 || !same_row_horizontal_neighbors(lb, cb) {
                return false;
            }
            byte_diff = Some((lb, cb));
        }
        if byte_diff.is_none() {
            return false;
        }
        diff_syllable = Some(idx);
    }
    let Some(diff_idx) = diff_syllable else {
        return false;
    };
    if typo.words.len() < literal.sentence_words.len() {
        return typo.leads(TYPO_SECOND_SEAT_MARGIN);
    }
    if typo.words.len() == literal.sentence_words.len() && typo.score > typo.literal_score + 2.0 {
        let total_chars: usize = typo.words.iter().map(|word| count_han_chars(word)).sum();
        if total_chars != typo_segments.len() {
            return false;
        }
        let mut start = 0usize;
        for word in &typo.words {
            let end = start + count_han_chars(word);
            if (start..end).contains(&diff_idx) {
                let w_corr = database
                    .query_lattice_span(&typo_segments[start..end], 1)
                    .first()
                    .map_or(0, |row| row.weight.max(0));
                let w_lit = database
                    .query_lattice_span(&segments[start..end], 1)
                    .first()
                    .map_or(0, |row| row.weight.max(0));
                return w_corr >= 1_000_000 && w_corr >= w_lit.max(1).saturating_mul(100);
            }
            start = end;
        }
    }
    false
}

/// 四音节及以上输入已有精确整词命中时，把未请求的长词补全与拆韵母多出的高音节整句排到多音节前缀词之后，保住第二三位给精确同音词与主前缀词。
fn demote_compound_phrase_extensions(
    result: &mut [WordItem],
    primary_segmentation: &str,
    primary_syllables: usize,
    full_letters: usize,
) {
    let has_exact_primary = result.first().is_some_and(|item| {
        item.source.is_dictionary()
            && !item.fuzzy
            && item.corrected_from.is_empty()
            && item.canonical_pinyin == primary_segmentation
    });
    if !has_exact_primary {
        return;
    }
    let is_longer_or_split = |item: &WordItem| {
        let longer_completion = item.source.is_dictionary()
            && matched_letters(&item.pinyin) == full_letters
            && item
                .canonical_pinyin
                .strip_prefix(item.pinyin.as_str())
                .is_some_and(|rest| rest.starts_with('\''));
        let split_sentence = item.source == CandidateSource::Generated
            && item.sentence_association
            && item.corrected_from.is_empty()
            && syllable_count(&item.canonical_pinyin) > primary_syllables;
        longer_completion || split_sentence
    };
    let is_equal_generated = |item: &WordItem| {
        item.source == CandidateSource::Generated
            && item.sentence_association
            && item.corrected_from.is_empty()
            && syllable_count(&item.canonical_pinyin) == primary_syllables
    };
    let split_index = result
        .iter()
        .position(|item| {
            !is_longer_or_split(item)
                && matched_letters(&item.pinyin) < full_letters
                && syllable_count(&item.pinyin) <= 1
        })
        .unwrap_or(result.len());
    let equal_generated_count = result[..split_index]
        .iter()
        .filter(|item| is_equal_generated(item))
        .count();
    if !result[..split_index].iter().any(is_longer_or_split) && equal_generated_count <= 1 {
        return;
    }
    let has_multi_syllable_prefix = result[..split_index].iter().any(|item| {
        !is_longer_or_split(item)
            && matched_letters(&item.pinyin) < full_letters
            && syllable_count(&item.pinyin) >= 2
    });
    let has_exact_homophone = result[1..split_index].iter().any(|item| {
        !is_longer_or_split(item)
            && !is_equal_generated(item)
            && matched_letters(&item.pinyin) == full_letters
    });
    if !has_multi_syllable_prefix && !has_exact_homophone {
        return;
    }
    let mut kept_equal_generated = 0usize;
    let mut deferred_flags = Vec::with_capacity(split_index);
    for item in &result[..split_index] {
        if is_longer_or_split(item) {
            deferred_flags.push(true);
        } else if is_equal_generated(item) {
            kept_equal_generated += 1;
            deferred_flags.push(kept_equal_generated > 1);
        } else {
            deferred_flags.push(false);
        }
    }
    let mut indices: Vec<usize> = (0..split_index).collect();
    indices.sort_by_key(|&idx| deferred_flags[idx]);
    let reordered: Vec<WordItem> = indices.into_iter().map(|idx| result[idx].clone()).collect();
    result[..split_index].clone_from_slice(&reordered);
}

/// 整句只按原拼音解码，`whole_sentence_insert_position` 把它放在原拼音覆盖整个输入的词库行之后；它排到首位，通常是因为原拼音没有这样的词，这时它只是替补。开了模糊音，按模糊读法覆盖整个输入的词库行就是这个输入的整词，替补要让给它：`zongguo` 开 z=zh 时「中国」排到整句「总国」前面。同一档里只要还有原拼音覆盖整个输入的精确词库行（整词、另一种切分的整词，哪怕排在更长的补全词后面），就一行也不动，精确仍先于模糊；补全出的更长词条不算覆盖。挪动只在覆盖整个输入的那一档里做，模糊行之间、其余行之间的先后都不变。不开模糊音时不经过这里。
fn yield_stand_in_sentence_to_fuzzy_rows(result: &mut [WordItem]) {
    let Some(first) = result.first() else {
        return;
    };
    if !first.sentence_association || first.confident_correction {
        return;
    }
    let letters = matched_letters(&first.pinyin);
    let bucket = result
        .iter()
        .take_while(|item| matched_letters(&item.pinyin) == letters)
        .count();
    let typed_reading_answers = result[..bucket].iter().any(|item| {
        !item.fuzzy
            && item.source.is_dictionary()
            && matched_letters(&item.canonical_pinyin) == letters
    });
    if typed_reading_answers {
        return;
    }
    // 稳定排序：模糊行整体挪到前面，各自内部的先后不变。
    result[..bucket].sort_by_key(|item| !item.fuzzy);
}

fn first_correction_cut(pinyin: &str) -> Option<Vec<String>> {
    cut_pinyin_by_mode(pinyin, CutMode::Correction)
        .into_iter()
        .next()
}

#[cfg(test)]
mod tests;

#[cfg(test)]
#[path = "dictionary/alternative_series_tests.rs"]
mod alternative_series_tests;

#[cfg(test)]
#[path = "dictionary/lattice_span_cache_tests.rs"]
mod lattice_span_cache_tests;

#[cfg(test)]
#[path = "dictionary/sentence_decode_cache_tests.rs"]
mod sentence_decode_cache_tests;

#[cfg(test)]
#[path = "dictionary/row_projection_tests.rs"]
mod row_projection_tests;

#[cfg(test)]
#[path = "dictionary/initial_expansion_projection_tests.rs"]
mod initial_expansion_projection_tests;

#[cfg(test)]
#[path = "dictionary/fuzzy_row_projection_tests.rs"]
mod fuzzy_row_projection_tests;

#[cfg(test)]
#[path = "dictionary/resolution_projection_tests.rs"]
mod resolution_projection_tests;

#[cfg(test)]
#[path = "dictionary/primary_segmentation_tests.rs"]
mod primary_segmentation_tests;

#[cfg(test)]
#[path = "dictionary/series_hit_resolution_tests.rs"]
mod series_hit_resolution_tests;

#[cfg(test)]
#[path = "dictionary/lazy_segments_tests.rs"]
mod lazy_segments_tests;

#[cfg(test)]
#[path = "dictionary/slot_key_ownership_tests.rs"]
mod slot_key_ownership_tests;

#[cfg(test)]
#[path = "dictionary/series_prefix_borrow_tests.rs"]
mod series_prefix_borrow_tests;

#[cfg(test)]
#[path = "dictionary/initial_row_key_tests.rs"]
mod initial_row_key_tests;

#[cfg(test)]
#[path = "dictionary/fuzzy_typed_borrow_tests.rs"]
mod fuzzy_typed_borrow_tests;

#[cfg(test)]
#[path = "dictionary/fuzzy_input_borrow_tests.rs"]
mod fuzzy_input_borrow_tests;

#[cfg(test)]
#[path = "dictionary/prefix_row_stream_tests.rs"]
mod prefix_row_stream_tests;

#[cfg(test)]
mod alternative_row_stream_tests;

#[cfg(test)]
mod filtered_query_tests;

#[cfg(test)]
mod empty_projection_tests;

#[cfg(test)]
mod evicted_page_tests;

#[cfg(test)]
mod online_cache_update_tests;

#[cfg(test)]
#[path = "dictionary/online_beam_context_tests.rs"]
mod online_beam_context_tests;

#[cfg(test)]
#[test]
fn audit_long_tail_preserves_complete_syllable_boundaries() {
    let raw = format!("{}wobangwouanchang", "shijian".repeat(9));
    let result = resolve_long_tail_query(
        &raw,
        &[],
        autocorrect_type::TRANSPOSITION
            | autocorrect_type::NEIGHBOR
            | autocorrect_type::MISSING_OR_EXTRA,
        &[],
        None,
        &TouchTuning::default(),
    );
    assert!(result.corrected_input);
    let prefix: Vec<String> = (0..9)
        .flat_map(|_| ["shi".to_owned(), "jian".to_owned()])
        .collect();
    assert!(
        result.corrected.starts_with(&prefix),
        "{}",
        result.segmentation
    );
}

#[cfg(test)]
#[path = "dictionary/mmap_tests.rs"]
mod mmap_tests;
