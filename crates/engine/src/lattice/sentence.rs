//! 26 键全拼的增量原型。每次追加只查以本键结束的词，前面各列的路径保持不动。
//! 反向拼音树允许在命中词条之前连续改键，词边与跨词路径共同使用三次预算。
mod advance;
mod asset;
mod colloc;
mod context;
mod frost;
mod gaps;
mod image;
mod memo;
mod pairs;
mod phrases;
mod semantic;
mod shorts;
pub use asset::{open_verified_mmap, sha256_digest};
pub use frost::FrostOptions;
mod worker;
pub use context::{ContextJob, ContextResult};
pub use worker::{ContextWorker, WorkerStats};

use crate::assets::{BIGRAM_TABLE, MAIN_DICTIONARY, TRIGRAM_TABLE};
use crate::dictionary::pinyin_mmap::MmapPinyinStore;
use crate::lattice::ngram::{NgramTable, SENTENCE_START};
use crate::quanpin::QuanpinDictionary;
use crate::touch::KeyTouch;
use crate::RuntimePaths;
use std::{path::Path, sync::Arc};

/// 与词库复用同一策略，模型加载器取得经过检查的只读句柄，再验证长度和摘要。
pub fn open_model_asset(path: &Path) -> std::io::Result<std::fs::File> {
    crate::paths::open_file_no_follow(path)
}

const MAX_EDITS: usize = 3;
const WIDTH: usize = 6;
const MAX_KEYS: usize = 128;
const MAX_WORD: usize = 12;
pub(super) const MAX_SENTENCE_CHARS: usize = 64;
pub(super) const MAX_SENTENCE_BYTES: usize = MAX_SENTENCE_CHARS * 3;

// 仅用于离线实验的权重。在开发集上固定，再在整句互斥的测试集上量误改。
// 每多切一个词付一次归一化成本。单字和多字词的频次标度不同。
const WORD_OFFSET: f32 = 21.;
const SINGLE_OFFSET: f32 = 1.;
const BIGRAM: f32 = 0.65;
const TRIGRAM: f32 = 0.75;
const CENTER: f32 = 6.;
const CLUSTER: f32 = 0.65;
const SAME_WORD_GAP: f32 = 1.25;

struct Word<S = Box<str>> {
    text: S,
    pinyin: S,
    prior: f32,
}

#[derive(Default, Clone)]
struct Node {
    mask: u32,
    base: u32,
    first: u32,
    end: u32,
}
impl Node {
    fn next(&self, b: u8) -> Option<usize> {
        let bit = 1u32 << (b - b'a');
        (self.mask & bit != 0).then(|| (self.base + (self.mask & (bit - 1)).count_ones()) as usize)
    }
}

type Spelling = [u8; MAX_WORD];

/// 同层的子节点连续存放，分支只需一个字母位图和一个偏移。
fn build(
    nodes: &mut Vec<Node>,
    index: usize,
    keys: &[Spelling],
    start: usize,
    end: usize,
    depth: usize,
) {
    let first_child = if depth == MAX_WORD {
        end
    } else {
        start + keys[start..end].partition_point(|s| s[depth] == 0)
    };
    let mut mask = 0;
    for s in &keys[first_child..end] {
        mask |= 1u32 << (s[depth] - b'a');
    }
    let base = nodes.len();
    nodes[index] = Node {
        mask,
        base: base as u32,
        first: start as u32,
        end: first_child as u32,
    };
    nodes.resize(base + mask.count_ones() as usize, Node::default());
    let mut left = first_child;
    for child in base..base + mask.count_ones() as usize {
        let right = left + keys[left..end].partition_point(|s| s[depth] == keys[left][depth]);
        build(nodes, child, keys, left, right, depth + 1);
        left = right;
    }
}

/// 移动端按已有后台截止时间补查同音词。所有模式都保留原来的前台候选和提交路径。
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum LocalRecall {
    /// 每个读音只查一个双音节位置。
    Single,
    /// 后台还有余量时，可另查一个位置。
    Adaptive,
}

/// 词库和语言模型只在初始化时打开，可供多个输入序列复用。
pub struct SentenceIndex {
    directory: std::path::PathBuf,
    neural: bool,
    lookahead: bool,
    stream: bool,
    predict_path: bool,
    single_key_priority: bool,
    mobile_recall: bool,
    local_recall: Option<LocalRecall>,
    standalone_distill: bool,
    capture: bool,
    structural: bool,
    gaps: Option<gaps::GapIndex>,
    pairs: Option<pairs::Pairs>,

    retain: bool,
    lean: bool,
    colloc: Option<colloc::Table>,
    frost: Option<frost::Frost>,
    phrases: Option<phrases::Table>,
    lex: image::Lexicon,
    subtree_max: Box<[i16]>,
    shorts: image::Block,
    store: Arc<MmapPinyinStore>,
    bigram: Arc<NgramTable>,
    trigram: Arc<NgramTable>,
}

#[inline]
pub(super) fn pack_upper(v: f32) -> i16 {
    if !v.is_finite() {
        return i16::MIN;
    }
    (v * 128.0)
        .ceil()
        .clamp((i16::MIN + 1) as f32, i16::MAX as f32) as i16
}

#[inline]
pub(super) fn unpack_upper(q: i16) -> f32 {
    if q == i16::MIN {
        f32::NEG_INFINITY
    } else {
        f32::from(q) * (1.0 / 128.0)
    }
}

fn build_subtree_max(
    lex: &image::Lexicon,
    pairs: Option<&pairs::Pairs>,
    max_bigram: f32,
) -> Box<[i16]> {
    let n = lex.nodes();
    let mut out = vec![i16::MIN; n].into_boxed_slice();
    for id in (0..n).rev() {
        let node = lex.node(id);
        let mut best = f32::NEG_INFINITY;
        for w in node.first..node.end {
            let word = w as usize;
            let prior = lex.prior_and_len(word).0;
            let bi = pairs.map_or(max_bigram, |p| p.bound(0, word).max(p.bound(1, word)));
            best = best.max(prior + BIGRAM * bi);
        }
        let mut packed = pack_upper(best);
        for child in node.base..node.base + node.mask.count_ones() {
            packed = packed.max(out[child as usize]);
        }
        out[id] = packed;
    }
    out
}

impl SentenceIndex {
    fn phrase_table(&self) -> Option<&phrases::Table> {
        self.phrases.as_ref().filter(|p| self.retain && p.hanzi)
    }

    fn local_context(&self) -> bool {
        self.retain && self.frost.as_ref().is_some_and(|f| f.options.local_context)
    }

    fn keep_compact(&self, p: &Prediction, full: &str, reading: &str, words: &[String]) -> bool {
        if !self.retain
            || !(12..=MAX_SENTENCE_BYTES).contains(&p.text.len())
            || p.pinyin != reading
            || p.text == full
        {
            return false;
        }
        if context::restores_long_phrase(&p.text, words)
            || self.missing_changed_lex_word(&p.text, words, reading)
        {
            return false;
        }
        if self
            .colloc
            .as_ref()
            .is_some_and(|table| table.prefer_compact(&p.text, full))
            || self
                .frost
                .as_ref()
                .is_some_and(|pack| pack.prefer_compact(&p.text, full))
        {
            return true;
        }
        let frost_diff = self
            .colloc
            .as_ref()
            .and_then(|table| table.grammar_delta(&p.text, full))
            .or_else(|| {
                self.frost
                    .as_ref()
                    .and_then(|pack| pack.grammar_delta(&p.text, full))
            })
            .unwrap_or(0.);
        let threshold = if p.edits == 0 && frost_diff < 0. {
            1.6
        } else {
            1.0
        };
        frost_diff >= -0.15
            && self
                .phrase_table()
                .and_then(|t| t.delta_up_to(full, &p.text, 6))
                .is_some_and(|diff| diff + 2. * frost_diff > threshold)
    }

    /// 完整词图命中的双字及以上词条若因精简词表截断而根本未收录进 `self.lex`，
    /// 主词图只能退化为单字拼接，此时绝不能把词表缺词误判为紧凑词图胜出。
    fn missing_changed_lex_word(&self, compact: &str, words: &[String], reading: &str) -> bool {
        let mut compact_chars = compact.chars();
        let mut syllables = reading.split('\'');
        let mut letters = [0u8; MAX_WORD];
        for word in words {
            let mut differs = false;
            let mut char_count = 0usize;
            let mut letter_len = 0usize;
            let mut over_max = false;
            for ch in word.chars() {
                char_count += 1;
                let Some(old) = compact_chars.next() else {
                    return true;
                };
                differs |= old != ch;
                let Some(syl) = syllables.next() else {
                    return true;
                };
                if letter_len + syl.len() <= MAX_WORD {
                    letters[letter_len..letter_len + syl.len()].copy_from_slice(syl.as_bytes());
                    letter_len += syl.len();
                } else {
                    over_max = true;
                }
            }
            if differs
                && char_count >= 2
                && (over_max || !self.lex_has_exact_word(&letters[..letter_len], word))
            {
                return true;
            }
        }
        false
    }

    fn lex_has_exact_word(&self, plain_letters: &[u8], text: &str) -> bool {
        if plain_letters.is_empty() || plain_letters.len() > MAX_WORD {
            return false;
        }
        let mut node = self.lex.node(0);
        for &b in plain_letters.iter().rev() {
            if !b.is_ascii_lowercase() {
                return false;
            }
            let Some(id) = node.next(b) else {
                return false;
            };
            node = self.lex.node(id);
        }
        (node.first..node.end).any(|w| self.lex.word(w as usize).text == text)
    }

    // 以主词图消歧后的音节为准，不再把连续拼音交给另一套切分器。
    // 保留短词的精确查询、固定短语优先级及精简词表拆出孤立鼻音或错拆 `-ue` 韵母的原拼回退。
    fn aligned(&self, p: &Prediction) -> bool {
        if !self.retain || p.pinyin.bytes().filter(|&b| b == b'\'').nth(1).is_none() {
            return false;
        }
        if p.edits == 0 {
            let mut prev = "";
            for (idx, s) in p.pinyin.split('\'').enumerate() {
                if idx > 0
                    && (matches!(s, "m" | "n" | "ng" | "hm" | "hng")
                        || (s == "e" && matches!(prev, "ju" | "qu" | "xu" | "yu" | "lu" | "nu")))
                {
                    return false;
                }
                prev = s;
            }
        }
        true
    }

    /// 只在后台的预测词图中开启逐音节神经解码。即时路径不运行模型。
    pub fn with_neural_search(mut self) -> Self {
        self.neural = true;
        self
    }

    /// 限于后台逐音节搜索。允许少量同音路径留到下一个词再作判断。
    pub fn with_lookahead(mut self) -> Self {
        self.lookahead = true;
        self
    }

    /// 工作线程优先复用已经打过分的词图前缀。无在线推理或额外的前台工作。
    pub fn with_streaming(mut self) -> Self {
        self.stream = true;
        self
    }

    /// 后台按已发生的编辑推进一份有界词图，验证候选末一或两键能否结束当前音节。
    pub fn with_path_forecast(mut self) -> Self {
        self.predict_path = true;
        self
    }

    /// 流式预测有多个可复用前缀时，优先交付首条单键，并为整批排序留出时间。
    /// 不延长截止时间，也不在输入线程评分。设置 RESPONSAY_NO_SINGLE_KEY_PRIORITY=1 可停用。
    pub fn with_single_key_priority(mut self) -> Self {
        self.single_key_priority = true;
        self
    }

    fn single_key_priority_enabled(&self) -> bool {
        self.stream
            && self.single_key_priority
            && std::env::var_os("RESPONSAY_NO_SINGLE_KEY_PRIORITY").as_deref()
                != Some(std::ffi::OsStr::new("1"))
    }

    /// 在移动端的多条纠错读音之间，用编辑分布和字序复核近分路径。
    /// 需要启用字序表的读音评分。整词和强偏触受保护。原拼仅复核句中孤立元音。
    pub fn with_mobile_recall(mut self) -> Self {
        self.mobile_recall = true;
        self
    }

    /// 只用于已开启移动精排与字序表的流式语义会话，不增加空格等待时间。
    /// 可用 RESPONSAY_NO_LOCAL_RECALL=1 动态恢复原候选预算。
    pub fn with_local_recall(mut self, policy: LocalRecall) -> Self {
        self.local_recall = Some(policy);
        self
    }

    /// 仅给无法启动语义工作线程的移动会话开启同音精排。复用已挂载的字序表，
    /// 不扩大纠错搜索、不挂载语义权重，也不改变主动关闭精排的普通会话。
    pub fn with_mobile_distill(mut self) -> Self {
        self.standalone_distill = true;
        self
    }

    /// 仅用于诊断匿名逐键回放。复制即时可选项本身有成本，不和正式测速混用。
    pub fn with_pool_trace(mut self) -> Self {
        self.capture = true;
        self
    }

    /// 让重复键、交换和漏键在一个词里按实际操作共用三次预算。
    pub fn with_structural_edits(mut self) -> Self {
        self.structural = true;
        self
    }

    /// 只在词库初始化阶段构建漏键索引。匹配仍由当前主解码器执行。
    pub fn with_missing_letters(mut self) -> Self {
        let lex = &self.lex;
        let pairs = self.pairs.as_ref();
        let max_bi = self.bigram.max_positive_score();
        let gaps = self.gaps.get_or_insert_with(|| gaps::GapIndex::new(lex));
        if !gaps.is_bound() {
            gaps.bind(lex, pairs, max_bi);
        }
        self
    }

    /// 对照组复用同一个只读索引与词库，关闭多漏键搜索，不以构建方式区分策略。
    pub fn without_missing_letters(mut self) -> Self {
        self.gaps = None;
        self
    }

    /// 主词图实验不依赖可选词包、神经模型或异步结果。
    pub fn with_history(mut self) -> Self {
        self.retain = true;
        self
    }

    /// 两个解码器只为当前句保留较小的独立缓存。
    pub fn with_compact_caches(mut self) -> Self {
        self.lean = true;
        self
    }

    /// 在按键线程外构建。目录须是同一代的只读词库和二、三元表。
    pub fn load(directory: &Path) -> Option<Self> {
        let store =
            MmapPinyinStore::shared(&directory.join(MAIN_DICTIONARY).with_extension("mmap"))?;
        let mut entries = Vec::new();
        store.sentence_rows(|pinyin, text, weight| {
            if pinyin.len() > u16::MAX as usize || text.len() > u16::MAX as usize {
                return;
            }
            let mut key = [0; MAX_WORD];
            for (i, b) in pinyin.bytes().rev().filter(|b| *b != b'\'').enumerate() {
                if i >= MAX_WORD {
                    return;
                }
                if !b.is_ascii_lowercase() {
                    return;
                }
                key[i] = b;
            }
            if key[0] != 0 {
                entries.push((
                    key,
                    Word {
                        text: text.into(),
                        pinyin: pinyin.into(),
                        prior: (weight as f32).ln()
                            - WORD_OFFSET
                            - if pinyin.contains('\'') {
                                0.
                            } else {
                                SINGLE_OFFSET
                            },
                    },
                ));
            }
        })?;
        if entries.is_empty() {
            return None;
        }
        entries.sort_unstable_by_key(|e| e.0);
        let (keys, words): (Vec<_>, Vec<_>) = entries.into_iter().unzip();
        let mut nodes = vec![Node::default()];
        build(&mut nodes, 0, &keys, 0, keys.len(), 0);
        let lex = image::Lexicon::build(nodes, words)?;
        Self::from_parts(directory, store, lex, None)
    }

    fn from_parts(
        directory: &Path,
        store: Arc<MmapPinyinStore>,
        lex: image::Lexicon,
        gaps: Option<gaps::GapIndex>,
    ) -> Option<Self> {
        let mut index = Self::from_parts_deferred(directory, store, lex, gaps)?;
        index.subtree_max = build_subtree_max(&index.lex, None, index.bigram.max_positive_score());
        Some(index)
    }

    fn from_parts_deferred(
        directory: &Path,
        store: Arc<MmapPinyinStore>,
        lex: image::Lexicon,
        gaps: Option<gaps::GapIndex>,
    ) -> Option<Self> {
        let bi_path = directory.join(BIGRAM_TABLE);
        let tri_path = directory.join(TRIGRAM_TABLE);
        let (bigram, trigram) = std::thread::scope(|scope| {
            let bi = scope.spawn(|| {
                let table = NgramTable::shared(&bi_path)?;
                let _ = table.sentence_fingerprint();
                Some(table)
            });
            let tri = NgramTable::shared(&tri_path).inspect(|table| {
                let _ = table.sentence_fingerprint();
            });
            (bi.join().ok().flatten(), tri)
        });
        let (bigram, trigram) = (bigram?, trigram?);
        Some(Self::from_loaded_parts(
            directory, store, bigram, trigram, lex, gaps,
        ))
    }

    fn from_loaded_parts(
        directory: &Path,
        store: Arc<MmapPinyinStore>,
        bigram: Arc<NgramTable>,
        trigram: Arc<NgramTable>,
        lex: image::Lexicon,
        gaps: Option<gaps::GapIndex>,
    ) -> Self {
        Self {
            directory: directory.to_owned(),
            neural: false,
            lookahead: false,
            stream: false,
            predict_path: false,
            single_key_priority: false,
            mobile_recall: false,
            local_recall: None,
            standalone_distill: false,
            capture: false,
            structural: false,
            gaps,
            pairs: None,
            shorts: Default::default(),
            retain: false,
            lean: false,
            colloc: None,
            frost: None,
            phrases: None,
            lex,
            subtree_max: Box::new([]),
            store,
            bigram,
            trigram,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct PathEnd {
    score: f32,
    word: usize,
    start: u8,
    previous: u8,
    adjustment: f32,
    changes: [Option<Change<u8>>; MAX_EDITS],
    concentrated: bool,
    gap_credit: f32,
}

type Column = [Vec<PathEnd>; MAX_EDITS + 1];

impl PathEnd {
    fn cluster(&self) -> bool {
        self.start > 0
            && (self.previous as usize) < WIDTH
            && matches!(
                self.changes,
                [
                    Some(Change::Replace(..)),
                    Some(Change::Replace(..)),
                    None | Some(Change::Replace(..))
                ]
            )
    }

    fn missing_cluster(&self) -> bool {
        self.start > 0
            && (self.previous as usize) < WIDTH
            && !self.cluster()
            && matches!(
                self.changes,
                [
                    Some(Change::Replace(..) | Change::Insert(..)),
                    Some(Change::Replace(..) | Change::Insert(..)),
                    None | Some(Change::Replace(..) | Change::Insert(..))
                ]
            )
    }

    fn unchanged(&self) -> bool {
        self.changes[0].is_none()
    }
}

/// 按起点、末词和前驱一起去重。同一末词的不同历史仍可能获得不同的三元加分。
fn offer(beam: &mut Vec<PathEnd>, path: PathEnd) {
    if beam.len() == WIDTH && beam[WIDTH - 1].score >= path.score {
        return;
    }
    // 宽度固定为 6。找插入点时一起检查同一前驱，只移动一次后缀。
    let mut at = beam.len();
    let mut last = beam.len().min(WIDTH - 1);
    for (i, p) in beam.iter().enumerate() {
        if p.score < path.score {
            at = at.min(i);
        }
        if p.word == path.word && p.start == path.start && p.previous == path.previous {
            if p.score >= path.score {
                return;
            }
            last = i;
            break;
        }
    }
    if last == beam.len() {
        beam.push(path);
        if at == last {
            return;
        }
    }
    beam.copy_within(at..last, at + 1);
    beam[at] = path;
}

/// 下标按原始字母序列计，漏键指向应补入字母前的边界，交换指向第一键。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Change<Position = usize> {
    Replace(Position, u8),
    Insert(Position, u8),
    Skip(Position),
    Swap(Position),
}

impl<P> Change<P> {
    fn map_position<Q>(self, f: impl FnOnce(P) -> Q) -> Change<Q> {
        match self {
            Self::Replace(at, key) => Change::Replace(f(at), key),
            Self::Insert(at, key) => Change::Insert(f(at), key),
            Self::Skip(at) => Change::Skip(f(at)),
            Self::Swap(at) => Change::Swap(f(at)),
        }
    }
}

const _: () = assert!(MAX_KEYS <= u8::MAX as usize);
const _: () = assert!(WIDTH * (MAX_EDITS + 1) <= u8::MAX as usize);
const _: () = assert!(std::mem::size_of::<PathEnd>() <= 32);

#[derive(Clone, Copy, Default)]
struct Edit {
    count: usize,
    cost: f32,
    structural: bool,
    extra: bool,
    missing: u8,
    changes: [Option<Change<u8>>; MAX_EDITS],
}
impl Edit {
    fn add(mut self, cost: f32, change: Change) -> Self {
        // 一列最多 128 键，递归搜索和保留路径只传递单字节位置。
        self.changes[self.count] = Some(change.map_position(|at| at as u8));
        self.count += 1;
        self.cost += cost;
        self.structural |= !matches!(change, Change::Replace(..));
        self.extra |= matches!(change, Change::Skip(..));
        self.missing += u8::from(matches!(change, Change::Insert(..)));
        self
    }
}

/// 标准 26 键同排邻键。落点为相对所按键的横向偏移，每格为键宽的 1/20。
fn neighbors(b: u8) -> [u8; 2] {
    const ROWS: &[u8] = b" qwertyuiop asdfghjkl zxcvbnm ";
    let i = ROWS.iter().position(|v| *v == b).unwrap();
    [ROWS[i - 1], ROWS[i + 1]]
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct Press {
    key: u8,
    adjacent: [u8; 2],
    dx: i8,
}

// 原生宿主可以跨调用拥有一个会话，不需要泄漏词库或伪造引用生命周期。
enum IndexRef<'a> {
    Borrowed(&'a SentenceIndex),
    Shared(Arc<SentenceIndex>),
}

impl std::ops::Deref for IndexRef<'_> {
    type Target = SentenceIndex;
    fn deref(&self) -> &Self::Target {
        match self {
            Self::Borrowed(index) => index,
            Self::Shared(index) => index,
        }
    }
}

/// 每个会话独占输入和回溯列。原始按键与纠正后的拼音分开保存。
pub struct SentenceDecoder<'a> {
    index: IndexRef<'a>,
    keys: Vec<Press>,
    columns: Vec<Column>,
    // 低位起依次标记当前以及更早的词界。每档预算可达与否只在一列完成后更新。
    reachable: Vec<[u16; MAX_EDITS + 1]>,
    memo: memo::Memo,
    phrase_cache: Vec<phrases::Column>,
}

/// 完整覆盖当前按键的解码结果。拼音音节以单引号分隔。
#[derive(Debug, PartialEq, Eq)]
pub struct Prediction {
    pub text: String,
    pub pinyin: String,
    pub edits: usize,
    pub changes: Vec<Change>,
    /// 原拼在句中多切出一个独立元音，移动端复核选择了少一个字的纠错路径。
    pub repaired_fragment: bool,
    /// 当前文字通过移动端同音复核。后台换成另一候选后撤销。
    pub distilled_homophone: bool,
}

impl<'a> SentenceDecoder<'a> {
    pub fn new(index: &'a SentenceIndex) -> Self {
        Self::from_index(IndexRef::Borrowed(index))
    }

    fn from_index(index: IndexRef<'a>) -> Self {
        let mut initial = Column::default();
        initial[0].push(PathEnd {
            score: 0.,
            word: usize::MAX,
            start: 0,
            previous: 0,
            adjustment: 0.,
            changes: [None; MAX_EDITS],
            concentrated: false,
            gap_credit: 0.,
        });
        Self {
            index,
            keys: Vec::new(),
            columns: vec![initial],
            reachable: vec![[1; MAX_EDITS + 1]],
            memo: memo::Memo::default(),
            phrase_cache: Vec::new(),
        }
    }

    /// 仅接收全拼小写字母，超过上限或不支持的键返回失败，宿主应转回普通查询。
    pub fn push(&mut self, key: u8, touch: Option<KeyTouch>) -> bool {
        if !key.is_ascii_lowercase() || self.keys.len() >= MAX_KEYS {
            return false;
        }
        self.keys.push(Press {
            key,
            adjacent: neighbors(key),
            dx: touch.map_or(0, |t| t.dx),
        });
        let mut column = std::array::from_fn(|_| Vec::with_capacity(WIDTH));
        // 根及起始漏键不消费实按，本列填完之前最低位必须为零。
        self.reachable
            .push(self.reachable.last().unwrap().map(|v| v << 1));
        let max_left = self.window_max_left();
        self.walk_with::<true>(0, self.keys.len(), Edit::default(), &max_left, &mut column);
        if let Some(gaps) = &self.index.gaps {
            gaps.extend(self, &max_left, &mut column);
        }
        // 束内只比较二元分，剪枝后给幸存路径各算一次三元增量。
        for path in column.iter_mut().flatten().filter(|p| p.start > 0) {
            let left = *self.previous(path);
            let prior = if left.start == 0 {
                usize::MAX
            } else {
                self.previous(&left).word
            };
            let (evidence, link) = self.memo.triple(prior, left.word, path.word, || {
                let before = if prior == usize::MAX {
                    SENTENCE_START
                } else {
                    self.index.lex.word(prior).text
                };
                let previous = self.index.lex.word(left.word).text;
                let after = self.index.lex.word(path.word).text;
                let evidence =
                    TRIGRAM * self.index.trigram.trigram(before, previous, after).max(0.);
                let link = if let Some(table) = self.index.colloc.as_ref().filter(|t| t.links) {
                    2. * table.link(before, previous, after)
                } else if let Some(pack) = self
                    .index
                    .frost
                    .as_ref()
                    .filter(|p| p.options.links && p.uses_grammar())
                {
                    2. * pack.link(before, previous, after)
                } else {
                    0.
                };
                (evidence, link)
            });
            if self.index.retain {
                // 本列已完成二元上界剪枝，下一列按累积搭配分作为前驱分继续。
                path.score += evidence;
                path.adjustment = if path.unchanged() {
                    left.adjustment
                } else {
                    0.
                };
                path.score += link;
                if !path.unchanged() {
                    continue;
                }
                let first = self.cluster_eligible(usize::from(path.start), &left);
                if !first
                    && !(left.unchanged()
                        && left.start != 0
                        && self.cluster_eligible(usize::from(left.start), self.previous(&left)))
                {
                    continue;
                }
                if let Some(table) = self.index.colloc.as_ref() {
                    let next_id = path.word;
                    let left_id = left.word;
                    let reward = if first {
                        self.memo.support(left_id, usize::MAX, next_id, || {
                            table.support(
                                self.index.lex.word(left_id).text,
                                "",
                                self.index.lex.word(next_id).text,
                            )
                        })
                    } else {
                        self.memo.support(prior, left_id, next_id, || {
                            table.support(
                                self.index.lex.word(prior).text,
                                self.index.lex.word(left_id).text,
                                self.index.lex.word(next_id).text,
                            )
                        })
                    };
                    if reward >= 0.75 {
                        path.adjustment = path.adjustment.max(CENTER * reward);
                    }
                } else if let Some(pack) = self.index.frost.as_ref().filter(|p| p.uses_grammar()) {
                    let next_id = path.word;
                    let left_id = left.word;
                    let reward = if first {
                        self.memo.support(left_id, usize::MAX, next_id, || {
                            pack.support(
                                self.index.lex.word(left_id).text,
                                "",
                                self.index.lex.word(next_id).text,
                            )
                        })
                    } else {
                        self.memo.support(prior, left_id, next_id, || {
                            pack.support(
                                self.index.lex.word(prior).text,
                                self.index.lex.word(left_id).text,
                                self.index.lex.word(next_id).text,
                            )
                        })
                    };
                    if reward >= 0.75 {
                        // 同一个词跨两处边界命中最多抵消一处邻键代价。
                        path.adjustment = path.adjustment.max(CENTER * reward);
                    }
                }
            } else {
                path.adjustment = left.adjustment + evidence;
            }
        }
        if self.index.retain {
            for beam in &mut column {
                beam.sort_by(|a, b| b.score.total_cmp(&a.score));
            }
        }
        if self.index.phrases.as_ref().is_some_and(|t| t.sounds) {
            self.phrase_cache.push(Default::default());
        }
        const _: () = assert!(MAX_WORD + MAX_EDITS <= u16::BITS as usize);
        let reachable = self.reachable.last_mut().unwrap();
        let mut any = false;
        for (mask, beam) in reachable.iter_mut().zip(&column) {
            any |= !beam.is_empty();
            *mask |= u16::from(any);
        }
        self.columns.push(column);
        true
    }

    fn previous(&self, path: &PathEnd) -> &PathEnd {
        let prev = usize::from(path.previous);
        &self.columns[usize::from(path.start)][prev / WIDTH][prev % WIDTH]
    }

    fn cluster_eligible(&self, word_end: usize, path: &PathEnd) -> bool {
        path.cluster()
            || (path.concentrated
                && path.missing_cluster()
                && self.columns.get(word_end).is_some_and(|c| c[0].is_empty())
                && !self.has_word(&self.keys[usize::from(path.start)..word_end])
                && self.touches_two_syllables(path))
    }

    pub fn pop(&mut self) -> bool {
        if self.keys.pop().is_none() {
            return false;
        }
        self.columns.pop();
        self.reachable.pop();
        self.phrase_cache.pop();
        true
    }

    pub fn raw(&self) -> String {
        self.keys.iter().map(|p| p.key as char).collect()
    }

    pub(super) fn window_max_left(&self) -> [f32; MAX_EDITS + 1] {
        let mut max_left = [f32::NEG_INFINITY; MAX_EDITS + 1];
        let from = self.keys.len().saturating_sub(MAX_WORD + MAX_EDITS);
        for col in &self.columns[from..self.keys.len()] {
            for (slot, beam) in max_left.iter_mut().zip(col) {
                if let Some(top) = beam.first() {
                    *slot = slot.max(top.score);
                }
            }
        }
        for i in 1..=MAX_EDITS {
            max_left[i] = max_left[i].max(max_left[i - 1]);
        }
        max_left
    }

    fn walk_with<const PRUNE: bool>(
        &self,
        id: usize,
        start: usize,
        edit: Edit,
        max_left: &[f32; MAX_EDITS + 1],
        out: &mut Column,
    ) {
        let mut starts = self.reachable[start][MAX_EDITS - edit.count];
        if starts == 0 {
            return;
        }
        if PRUNE && edit.count > 0 && self.index.subtree_max.len() == self.index.lex.nodes() {
            let gain = unpack_upper(self.index.subtree_max[id]);
            let min_cost = edit.cost.min(CENTER + CLUSTER);
            let competitive = (edit.count..=MAX_EDITS).any(|total| {
                let left = max_left[total - edit.count];
                left.is_finite()
                    && (out[total].len() < WIDTH
                        || left + gain - min_cost > out[total][WIDTH - 1].score)
            });
            if !competitive {
                return;
            }
        }
        if self.index.structural
            && (edit.count == MAX_EDITS || self.reachable[start][MAX_EDITS - edit.count - 1] == 0)
        {
            // 已用尽编辑预算，或没有任何可再付一次编辑代价的前驱。
            // 位图覆盖最长词再加三处多按。更左的起点无法与当前词尾相接。
            let mut node = self.index.lex.node(id);
            for pos in (0..=start).rev() {
                if pos < self.keys.len()
                    && self.keys.len() - pos >= edit.missing as usize
                    && starts & 1 != 0
                {
                    for w in node.first..node.end {
                        self.extend_if_competitive::<PRUNE>(pos, w as usize, edit, out);
                    }
                }
                starts >>= 1;
                if pos == 0 || starts == 0 {
                    break;
                }
                let Some(child) = node.next(self.keys[pos - 1].key) else {
                    break;
                };
                node = self.index.lex.node(child);
            }
            return;
        }
        let node = self.index.lex.node(id);
        if node.first != node.end
            && start < self.keys.len()
            && self.keys.len() - start >= edit.missing as usize
            && starts & 1 != 0
        {
            for w in node.first..node.end {
                self.extend_if_competitive::<PRUNE>(start, w as usize, edit, out);
            }
        }
        let allow = edit.count < MAX_EDITS;
        if start > 0 {
            let pos = start - 1;
            let press = self.keys[pos];
            if let Some(child) = node.next(press.key) {
                self.walk_with::<PRUNE>(child, pos, edit, max_left, out);
            }
            if !allow {
                return;
            }
            for (i, b) in press.adjacent.into_iter().enumerate() {
                if b == b' ' {
                    continue;
                }
                if let Some(child) = node.next(b) {
                    let dx = if i == 0 {
                        -(press.dx as f32)
                    } else {
                        press.dx as f32
                    };
                    self.walk_with::<PRUNE>(
                        child,
                        pos,
                        edit.add(
                            (CENTER * (1. - dx / 9.)).clamp(0.15, 9.),
                            Change::Replace(pos, b),
                        ),
                        max_left,
                        out,
                    );
                }
            }
            let repeated = pos > 0 && self.keys[pos - 1].key == press.key;
            if !edit.structural || (self.index.structural && repeated && edit.extra) {
                self.walk_with::<PRUNE>(
                    id,
                    pos,
                    edit.add(if repeated { 4. } else { 12. }, Change::Skip(pos)),
                    max_left,
                    out,
                );
            }
            if !edit.structural || (self.index.structural && !edit.extra) {
                if let Some(next) = pos
                    .checked_sub(1)
                    .filter(|&p| !self.index.structural || self.keys[p].key != press.key)
                    .and_then(|p| node.next(self.keys[p].key))
                    .and_then(|child| self.index.lex.node(child).next(press.key))
                {
                    self.walk_with::<PRUNE>(
                        next,
                        pos - 1,
                        edit.add(4.5, Change::Swap(pos - 1)),
                        max_left,
                        out,
                    );
                }
            }
        }
        // 漏键只沿实际存在的子分支补入。可与不相交的交换并用。
        if allow
            && (!edit.structural || (self.index.structural && !edit.extra && edit.missing == 0))
        {
            let mut letters = node.mask;
            for child in node.base..node.base + node.mask.count_ones() {
                let b = b'a' + letters.trailing_zeros() as u8;
                letters &= letters - 1;
                self.walk_with::<PRUNE>(
                    child as usize,
                    start,
                    edit.add(CENTER, Change::Insert(start, b)),
                    max_left,
                    out,
                );
            }
        }
    }

    #[cfg(test)]
    fn extend(&self, start: usize, word: usize, edit: Edit, out: &mut Column) {
        self.extend_if_competitive::<true>(start, word, edit, out);
    }

    fn extend_if_competitive<const PRUNE: bool>(
        &self,
        start: usize,
        word: usize,
        edit: Edit,
        out: &mut Column,
    ) {
        let lex = &self.index.lex;
        let (prior, spelling_len) = lex.prior_and_len(word);
        // 每个词尾都按无分隔符的拼写索引。替换、交换不改变长度。
        let pressed_len = self.keys.len() - start;
        let plain_len = pressed_len + usize::from(edit.missing);
        let multiple = edit.count > 1
            && if edit.extra {
                lex.word(word).pinyin.contains('\'')
            } else {
                spelling_len > plain_len
            };
        let long_single_rime = !multiple && !edit.extra && plain_len >= 5 && pressed_len >= 3;
        if edit.missing >= 2 && !(multiple || long_single_rime) {
            return;
        }
        // 同一词内的连续偏移有相关性。仍逐次消耗预算，多按键不能借此吞掉音节。
        let same_word_span = multiple || long_single_rime;
        let cost = if edit.count > 0 && same_word_span && !edit.extra {
            let delta = if edit.missing >= 2 {
                SAME_WORD_GAP
            } else if edit.structural {
                1.65
            } else {
                CLUSTER
            };
            edit.cost.min(CENTER + delta * (edit.count - 1) as f32)
        } else {
            edit.cost
        };
        let same_spot_double_insert = matches!(
            edit.changes,
            [Some(Change::Insert(i, _)), Some(Change::Insert(j, _)), _] if i == j
        );
        // 在完整词尾一次补出两个字母更像前缀补全。不能借连续漏键的
        // 折扣，把有实按证据的另一种读音完全挤出这一列。
        let cost = if edit.missing >= 2
            && same_spot_double_insert
            && matches!(edit.changes[0], Some(Change::Insert(i, _)) if i as usize == self.keys.len())
        {
            cost + 2. * SAME_WORD_GAP
        } else {
            cost
        };
        // 独立鼻音和感叹词不应轻易拆走前一音节的韵尾。独立输入仍按原词频处理。
        let cost = if self.index.retain
            && start != 0
            && spelling_len <= 3
            && matches!(lex.word(word).pinyin, "m" | "n" | "ng" | "hm" | "hng")
        {
            cost + 6.
        } else {
            cost
        };
        // 交换的位置已作为一次独立操作解释。不能再把交换和随后的
        // 误触合并打折，也不允许利用多按一个字母吞掉别的音节。
        let concentrated = self.index.retain
            && multiple
            && !edit.extra
            && !edit
                .changes
                .iter()
                .any(|c| matches!(c, Some(Change::Swap(_))));
        let upper = self.index.pairs.as_ref().map_or_else(
            || self.index.bigram.max_positive_score(),
            |pairs| pairs.bound(start, word),
        );
        // 同一词的不同历史共享二元搭配，但各自保留三元上下文。
        let mut last_pair: Option<(usize, f32)> = None;
        for (spent, beam) in self.columns[start]
            .iter()
            .take(MAX_EDITS + 1 - edit.count)
            .enumerate()
        {
            let dest = &mut out[spent + edit.count];
            // 同词分处漏键前面另有误触时追加跨词代价；同一位置连补两字母则按独立漏键计。
            let cost = if spent > 0 && edit.missing >= 2 {
                if same_word_span && !same_spot_double_insert {
                    cost + 2.2 * SAME_WORD_GAP
                } else {
                    edit.cost.max(f32::from(edit.missing) * CENTER)
                }
            } else {
                cost
            };
            for (rank, prev) in beam.iter().enumerate() {
                // 前驱按二元分降序。即使给满表内最高搭配分也进不了束，余下前驱一并跳过。
                let base = prev.score + prior - cost;
                if PRUNE && dest.len() == WIDTH && base + BIGRAM * upper <= dest[WIDTH - 1].score {
                    break;
                }
                let bi = if let Some((_, score)) = last_pair.filter(|(word, _)| *word == prev.word)
                {
                    score
                } else {
                    let score = if let Some(pairs) = &self.index.pairs {
                        pairs.score(prev.word, word)
                    } else {
                        self.memo.pair(prev.word, word, || {
                            let left = if start == 0 {
                                SENTENCE_START
                            } else {
                                self.index.lex.word(prev.word).text
                            };
                            self.index.bigram.bigram(left, lex.word(word).text)
                        })
                    };
                    last_pair = Some((prev.word, score));
                    score
                };
                // 后面又出现第三处错误时同样撤回折扣。只减不加，故上界仍成立。
                let revoked = if edit.count != 0 { prev.gap_credit } else { 0. };
                let score = base + BIGRAM * bi.max(0.) - revoked;
                offer(
                    dest,
                    PathEnd {
                        score,
                        word,
                        start: start as u8,
                        previous: (spent * WIDTH + rank) as u8,
                        adjustment: 0.,
                        changes: edit.changes,
                        concentrated: (spent == 0 && concentrated)
                            || (edit.count == 0 && prev.concentrated),
                        gap_credit: if edit.count == 0 {
                            prev.gap_credit
                        } else if spent == 0 && edit.missing == 2 {
                            let full_gap =
                                (edit.cost.max(f32::from(edit.missing) * CENTER) - cost).max(0.);
                            if same_word_span && !same_spot_double_insert {
                                (2.2 * SAME_WORD_GAP).min(full_gap)
                            } else {
                                full_gap
                            }
                        } else {
                            0.
                        },
                    },
                );
            }
        }
    }

    /// 仅读取已完成的列，不在空格时重新搜索。
    pub fn best(&self) -> Option<Prediction> {
        self.best_at(self.keys.len())
    }

    // 不能从某列幸存的词边推断完整原拼不存在。更高分的拆分可能已经挤掉整词。
    fn has_word(&self, keys: &[Press]) -> bool {
        if keys.len() > MAX_WORD {
            return false;
        }
        let mut node = self.index.lex.node(0);
        for p in keys.iter().rev() {
            let Some(id) = node.next(p.key) else {
                return false;
            };
            node = self.index.lex.node(id);
        }
        node.first < node.end
    }

    // 交换和重复实按已有明确解释。只为涉及替换或漏键的歧义比较字序。
    fn ambiguous<'b>(&'b self, mut tail: &'b PathEnd) -> bool {
        loop {
            if tail
                .changes
                .iter()
                .flatten()
                .any(|c| matches!(c, Change::Replace(..) | Change::Insert(..)))
            {
                return true;
            }
            if tail.start == 0 {
                return false;
            }
            tail = self.previous(tail);
        }
    }

    fn best_at(&self, end: usize) -> Option<Prediction> {
        if end == 0 {
            return None;
        }
        let keys = self.keys.get(..end)?;
        let column = self.columns.get(end)?;
        // 有字面路径时整串命中的词不换音。整句里的近音只有支付全部代价后
        // 仍明显领先，或同词多错且有后文支持时，才进入下方的原拼保护检查。
        let literal = !column[0].is_empty() && keys.iter().all(|p| p.dx.unsigned_abs() < 7);
        let protect = literal && (!self.index.retain || self.has_word(keys));
        let rank = |p: &PathEnd| {
            // 没有可信原拼时，优先解释为同一词附近的连续偏移。保留全部编辑位置。
            // 额外的路径偏好只在多错候选间生效，不越过分数更好的单次漏键。
            let credit = if !literal
                && p.concentrated
                && column[1]
                    .first()
                    .is_none_or(|single| p.score > single.score)
            {
                CENTER * 0.25
            } else {
                0.
            };
            p.score + p.adjustment.max(credit)
        };
        let isolated_literal = literal
            && self
                .index
                .phrases
                .as_ref()
                .is_some_and(|t| t.sounds && !self.intact_reading(end));
        let literal_margin = if isolated_literal {
            0.72 * CENTER
        } else {
            CENTER
        };
        let (mut edits, slot, mut path) = column
            .iter()
            .enumerate()
            .take(if protect { 1 } else { MAX_EDITS + 1 })
            .flat_map(|(i, b)| b.iter().enumerate().map(move |(slot, p)| (i, slot, p)))
            .filter(|(i, _, p)| {
                !literal
                    || *i == 0
                    || (self.index.structural
                        && end >= 12
                        && p.score > column[0][0].score + literal_margin)
                    || (p.concentrated
                        && (p.adjustment > 0. || p.score > column[0][0].score + literal_margin))
            })
            .max_by(|a, b| rank(a.2).total_cmp(&rank(b.2)))?;
        if literal && edits != 0 {
            if let Some(table) = self.index.phrases.as_ref().filter(|t| t.sounds) {
                let original = &column[0][0];
                let lead = rank(path) - rank(original);
                if !self.supports_revision(table, end, edits * WIDTH + slot, lead, path) {
                    (edits, path) = (0, original);
                }
            }
        }
        // 字序只在近分分支之间起作用。单靠这项证据不能推翻合法原拼、
        // 拆散同词集中错误，或把高置信偏移改判为少一次实按。
        if let Some(table) = self
            .index
            .phrases
            .as_ref()
            .filter(|t| t.sounds && !literal && end >= 9 && edits > 0)
        {
            let lead = rank(path);
            let clustered = path.concentrated;
            let budget = edits;
            let edge = keys
                .iter()
                .filter(|p| p.dx.unsigned_abs() >= 7)
                .count()
                .min(budget);
            let mut review = Some(edits * WIDTH + slot);
            let has_ambiguous_peer = self.ambiguous(path)
                || column.iter().skip(edits + 1).any(|b| {
                    b.first()
                        .is_some_and(|t| rank(t) >= lead - CENTER * 0.5 && self.ambiguous(t))
                });
            if has_ambiguous_peer {
                let mut top = f32::NEG_INFINITY;
                let mut selected = None;
                let step_penalty = if clustered { 0.85 } else { 0.4 };
                'eligible: for (used, beam) in column.iter().enumerate().skip(edge) {
                    let extra = step_penalty * used.saturating_sub(budget) as f32;
                    for (i, tail) in beam.iter().enumerate() {
                        let initial = rank(tail) - extra;
                        if initial < lead - CENTER * 0.5 || (clustered && !tail.concentrated) {
                            continue;
                        }
                        let Some(context) = self.phrase_score(table, end, used * WIDTH + i) else {
                            // 非汉字路径没有可比的分数，不把缺失值当作高分。
                            selected = None;
                            break 'eligible;
                        };
                        let value = initial + 0.2 * context;
                        if value >= top {
                            top = value;
                            selected = Some((used, i, tail));
                        }
                    }
                }
                review = selected.map(|(used, i, word)| {
                    (edits, path) = (used, word);
                    used * WIDTH + i
                });
            }
            if let Some(baseline) = review
                .filter(|_| edge == 0)
                .and_then(|id| self.review_alignment(table, end, id))
            {
                (edits, path) = (
                    baseline / WIDTH,
                    &column[baseline / WIDTH][baseline % WIDTH],
                );
                if self.index.mobile_recall && edits == MAX_EDITS {
                    if let Some(id) = self.review_mobile(table, end, baseline) {
                        // 新路径也必须通过禁词检查。失败时仍可展示原来的合法结果。
                        if let Some(result) =
                            self.prediction(id / WIDTH, &column[id / WIDTH][id % WIDTH])
                        {
                            return Some(result);
                        }
                    }
                }
            }
        }
        if self.index.mobile_recall && literal && !protect && edits == 0 && end >= 9 {
            if let Some((count, candidate)) = self.repair_fragment(end, path) {
                if let Some(mut result) = self.prediction(count, candidate) {
                    result.repaired_fragment = true;
                    return Some(result);
                }
            }
        }
        self.prediction(edits, path)
    }

    fn prediction<'b>(&'b self, edits: usize, mut path: &'b PathEnd) -> Option<Prediction> {
        let mut changes = Vec::with_capacity(edits);
        let mut words = Vec::new();
        let mut syllables = Vec::new();
        loop {
            let word = self.index.lex.word(path.word);
            changes.extend(
                path.changes
                    .iter()
                    .flatten()
                    .map(|c| c.map_position(usize::from)),
            );
            words.push(word.text.to_string());
            syllables.push(word.pinyin);
            if path.start == 0 {
                break;
            }
            path = self.previous(path);
        }
        changes.reverse();
        words.reverse();
        syllables.reverse();
        let text = words.concat();
        if self.index.store.excludes_sentence(&words, &text) {
            return None;
        }
        Some(Prediction {
            text,
            pinyin: syllables.join("'"),
            edits,
            changes,
            repaired_fragment: false,
            distilled_homophone: false,
        })
    }
}

/// 同一代的只读全拼词典负责原拼的同音选词。纠错路径只走增量搜索。
/// 构造一次后用 clear 开下一句，词典缓存可复用。空格只读 best 的结果。
pub struct SentenceSession<'a> {
    decoder: SentenceDecoder<'a>,
    literal: QuanpinDictionary,
    result: Option<Prediction>,
    contextual: bool,
    beam: semantic::SemanticBeam,
    pending: Option<ContextJob>,
    revision: Option<Arc<()>>,
    preceding: Arc<str>,
    prefix: Option<context::Prefix>,
    advance: Option<advance::Advance>,
    snapshot: Option<context::Snapshot>,
}

impl<'a> SentenceSession<'a> {
    pub fn new(index: &'a SentenceIndex) -> Self {
        Self::from_index(IndexRef::Borrowed(index))
    }

    /// 宿主与后台工作线程共享一份词库。未提供工作线程时只使用主解码。
    pub fn shared(
        index: Arc<SentenceIndex>,
        worker: Option<&ContextWorker>,
    ) -> Option<SentenceSession<'static>> {
        if worker.is_some_and(|w| !w.uses_index(&index)) {
            return None;
        }
        let mut session = SentenceSession::from_index(IndexRef::Shared(index));
        if worker.is_some() {
            session.enable_incremental();
        }
        Some(session)
    }

    fn from_index(index: IndexRef<'a>) -> Self {
        let paths = RuntimePaths {
            dictionaries: index.directory.clone(),
            resources: index.directory.clone(),
            ..Default::default()
        };
        let mut literal = QuanpinDictionary::from_sentence_shared(
            &paths,
            index.store.clone(),
            index.bigram.clone(),
            index.trigram.clone(),
            index.retain && index.lean,
            index.mobile_recall || index.standalone_distill,
        );
        if index.local_context() || index.phrase_table().is_some() {
            literal.set_sentence_alternatives(true);
            literal.set_sentence_pool(3);
        }
        Self {
            decoder: SentenceDecoder::from_index(index),
            literal,
            result: None,
            contextual: false,
            beam: Default::default(),
            prefix: None,
            advance: None,
            snapshot: None,
            pending: None,
            revision: None,
            preceding: Arc::from(""),
        }
    }

    pub fn clear(&mut self) {
        self.decoder.memo.clear();
        self.beam.clear();
        self.literal.trim_sentence_caches();
        self.preceding = Arc::from("");
        self.truncate_buffered(0);
    }

    /// 已排队的按键都保留实际触点，只在本批最后一次刷新候选。中间状态不能作为首选。
    pub fn push_buffered(&mut self, key: u8, touch: Option<KeyTouch>) -> bool {
        if !self.decoder.push(key, touch) {
            return false;
        }
        self.discard_choice();
        self.buffered_append();
        true
    }

    /// 回删只保留未改变的原始前缀，避免重做即将删除的多列选词。
    pub fn truncate_buffered(&mut self, keep: usize) {
        self.decoder.keys.truncate(keep);
        self.decoder.phrase_cache.truncate(keep);
        self.decoder.columns.truncate(self.decoder.keys.len() + 1);
        self.decoder.reachable.truncate(self.decoder.keys.len() + 1);
        self.discard_choice();
        self.invalidate_boundaries();
    }

    pub fn flush_buffered(&mut self) {
        if self.result.is_none() && !self.decoder.keys.is_empty() {
            self.refresh();
        }
    }

    fn discard_choice(&mut self) {
        self.snapshot = None;
        self.result = None;
        self.pending = None;
        self.revision = None;
        self.prefix = None;
    }

    pub fn push(&mut self, key: u8, touch: Option<KeyTouch>) -> bool {
        if !self.decoder.push(key, touch) {
            return false;
        }
        self.remember();
        self.refresh();
        true
    }

    pub fn pop(&mut self) -> bool {
        if !self.decoder.pop() {
            return false;
        }
        self.prefix = None;
        self.invalidate_boundaries();
        self.refresh();
        true
    }

    fn refresh(&mut self) {
        self.snapshot = None;
        self.result = self.decoder.best();
        // 局部修复依赖前后原字不变。完整词图、已算好的末键预测与后台同音词
        // 都不得再改写这一次的结果。释放语义线程之后也走同一条路径。
        if self.result.as_ref().is_some_and(|p| p.repaired_fragment) {
            self.pending = None;
            self.revision = None;
            self.prefix = None;
            self.invalidate_boundaries();
            return;
        }
        if !self.contextual && self.advance.is_some() {
            let hit = self.promote();
            self.advance = None;
            if hit {
                return;
            }
        }
        if self.contextual {
            if self.promote() {
                return;
            }
            self.refresh_context();
            return;
        }
        let Some(prediction) = self.result.as_mut() else {
            return;
        };
        if self.decoder.index.aligned(prediction) {
            let mut rows = self.literal.sentence_alternatives_for(
                &prediction.pinyin,
                if self.decoder.index.phrase_table().is_some() {
                    None
                } else {
                    Some(context::LOCAL_ROWS)
                },
            );
            if let Some(table) = self.decoder.index.phrase_table() {
                table.choose(&self.decoder.index, prediction, &mut rows);
            } else if self.decoder.index.local_context() {
                context::local_rerank(
                    &self.decoder.index,
                    &mut self.beam.sequence,
                    prediction,
                    &mut rows,
                );
            }
            if let Some(row) = rows.first().filter(|r| {
                r.sentence_association
                    && r.canonical_pinyin.as_str() == prediction.pinyin
                    && r.word.chars().count() == prediction.text.chars().count()
                    && r.corrected_from.is_empty()
                    && !r.fuzzy
                    && r.fixed_position == 0
                    && !self.decoder.index.keep_compact(
                        prediction,
                        &r.word,
                        &r.canonical_pinyin,
                        &r.sentence_words,
                    )
                    && !self
                        .decoder
                        .index
                        .store
                        .excludes_sentence(&r.sentence_words, &r.word)
            }) {
                context::preview::adopt(&self.decoder.index, prediction, row, &rows[1..]);
            }
            return;
        }
        if prediction.edits != 0 || self.decoder.index.short_head(prediction) {
            return;
        }
        let raw = self.decoder.raw();
        // 只复用字面词网格的全长候选，关掉二次纠错。简拼、部分候选不得顶替整句。
        let rows = self.literal.query(&raw, "", 0, Default::default());
        if let Some(row) = rows.first().filter(|r| {
            r.corrected_from.is_empty()
                && !r.fuzzy
                && !r.word.is_empty()
                && r.canonical_pinyin
                    .bytes()
                    .filter(|b| *b != b'\'')
                    .eq(raw.bytes())
        }) {
            if row.sentence_association
                && row.fixed_position == 0
                && self.decoder.index.keep_compact(
                    prediction,
                    &row.word,
                    &row.canonical_pinyin,
                    &row.sentence_words,
                )
            {
                return;
            }
            context::preview::adopt(&self.decoder.index, prediction, row, &rows[1..]);
            prediction.pinyin = row.canonical_pinyin.to_string();
        }
    }

    pub fn best(&self) -> Option<&Prediction> {
        self.result.as_ref()
    }

    pub fn ready_pool(&self) -> (&'static str, &[String]) {
        self.snapshot
            .as_ref()
            .map_or(("main", &[][..]), |s| (s.stage, s.texts.as_ref()))
    }

    /// 仅供显式开启的离线回放。标注答案不传给解码器，逐列对齐在回放结束后进行。
    pub fn trace_final(&mut self, out: &mut dyn std::io::Write) -> std::io::Result<()> {
        let d = &self.decoder;
        if d.keys.is_empty() {
            return Ok(());
        }
        if let Some(p) = &self.result {
            for r in self.literal.sentence_alternatives_for(&p.pinyin, None) {
                writeln!(
                    out,
                    "LATTICE\t{}\t{}\t{}\t{}",
                    r.word,
                    r.weight,
                    r.canonical_pinyin,
                    r.sentence_words.join("|")
                )?;
            }
        }
        for (edits, beam) in d.columns.last().unwrap().iter().enumerate() {
            for (rank, tail) in beam.iter().enumerate() {
                let mut path = tail;
                let mut parts = Vec::new();
                let mut end = d.keys.len();
                loop {
                    let word = d.index.lex.word(path.word);
                    parts.push(format!(
                        "{}:{}:{}:{}:{:.3}:{:?}",
                        path.start, end, word.pinyin, word.text, word.prior, path.changes
                    ));
                    if path.start == 0 {
                        break;
                    }
                    end = usize::from(path.start);
                    path = d.previous(path);
                }
                parts.reverse();
                writeln!(
                    out,
                    "FINAL\t{edits}\t{rank}\t{}\t{}\t{}",
                    tail.score,
                    tail.adjustment,
                    parts.join("\t")
                )?;
            }
        }
        Ok(())
    }

    /// 逐列导出仅在离线定位首次分歧时启用。
    pub fn trace_graph(&mut self, out: &mut dyn std::io::Write) -> std::io::Result<()> {
        self.beam.trace = Some(Default::default());
        let d = &self.decoder;
        for (end, column) in d.columns.iter().enumerate().skip(1) {
            for (edits, beam) in column.iter().enumerate() {
                for (rank, path) in beam.iter().enumerate() {
                    let w = d.index.lex.word(path.word);
                    writeln!(
                        out,
                        "EDGE\t{end}\t{edits}\t{rank}\t{}\t{}\t{}\t{}\t{}\t{:?}\t{}\t{}\t{}",
                        path.start,
                        usize::from(path.previous) / WIDTH,
                        usize::from(path.previous) % WIDTH,
                        w.pinyin,
                        w.text,
                        path.changes,
                        path.score,
                        path.adjustment,
                        w.prior
                    )?;
                }
            }
        }
        if let Some(p) = self.best() {
            writeln!(out, "READ\t{}\t{}\t{:?}", p.pinyin, p.text, p.changes)?;
        }
        if let Some(job) = &self.pending {
            for text in job.alternatives() {
                writeln!(out, "POOL\t{text}")?;
            }
        }
        Ok(())
    }

    /// 仅离线诊断保留当前一行的剪枝记录。不开启时不产生文本输出。
    pub fn flush_trace(&mut self, out: &mut dyn std::io::Write) -> std::io::Result<()> {
        if let Some(buffer) = self.beam.trace.take() {
            out.write_all(&buffer.into_inner())?;
        }
        Ok(())
    }

    pub fn raw(&self) -> String {
        self.decoder.raw()
    }
}

#[cfg(test)]
mod tests;
