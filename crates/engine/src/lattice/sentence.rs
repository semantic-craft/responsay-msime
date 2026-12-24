//! 26 键全拼的增量原型。每次追加只查以本键结束的词，前面各列的路径保持不动。
//! 反向拼音树允许在命中词条之前连续改键，词边与跨词路径共同使用三次预算。
mod advance;
mod context;
mod frost;
mod semantic;
pub use frost::FrostOptions;
mod worker;
pub use context::{ContextJob, ContextResult};
pub use worker::ContextWorker;

use crate::assets::{BIGRAM_TABLE, MAIN_DICTIONARY, TRIGRAM_TABLE};
use crate::dictionary::pinyin_mmap::MmapPinyinStore;
use crate::lattice::ngram::{NgramTable, SENTENCE_START};
use crate::quanpin::QuanpinDictionary;
use crate::touch::KeyTouch;
use crate::RuntimePaths;
use std::{path::Path, sync::Arc};

const MAX_EDITS: usize = 3;
const WIDTH: usize = 6;
const MAX_KEYS: usize = 128;
const MAX_WORD: usize = 12;

// 仅用于离线实验的权重。在开发集上固定，再在整句互斥的测试集上量误改。
// 每多切一个词付一次归一化成本。单字和多字词的频次标度不同。
const WORD_OFFSET: f32 = 21.;
const SINGLE_OFFSET: f32 = 1.;
const BIGRAM: f32 = 0.65;
const TRIGRAM: f32 = 0.75;
const CENTER: f32 = 6.;
const CLUSTER: f32 = 0.65;

struct Word {
    text: Box<str>,
    pinyin: Box<str>,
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

/// 词库和语言模型只在初始化时打开，可供多个输入序列复用。
pub struct SentenceIndex {
    directory: std::path::PathBuf,
    neural: bool,
    frost: Option<frost::Frost>,
    nodes: Vec<Node>,
    words: Vec<Word>,
    store: Arc<MmapPinyinStore>,
    bigram: Arc<NgramTable>,
    trigram: Arc<NgramTable>,
}

impl SentenceIndex {
    /// 只在后台的预测词图中开启逐音节神经解码。即时路径不运行模型。
    pub fn with_neural_search(mut self) -> Self {
        self.neural = true;
        self
    }

    /// 在按键线程外构建。目录须是同一代的只读词库和二、三元表。
    pub fn load(directory: &Path) -> Option<Self> {
        let store =
            MmapPinyinStore::shared(&directory.join(MAIN_DICTIONARY).with_extension("mmap"))?;
        let bigram = NgramTable::shared(&directory.join(BIGRAM_TABLE))?;
        let trigram = NgramTable::shared(&directory.join(TRIGRAM_TABLE))?;
        let mut entries = Vec::new();
        store.sentence_rows(|pinyin, text, weight| {
            let mut key = [0; MAX_WORD];
            for (i, b) in pinyin.bytes().rev().filter(|b| *b != b'\'').enumerate() {
                if i >= MAX_WORD {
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
        Some(Self {
            directory: directory.to_owned(),
            neural: false,
            frost: None,
            nodes,
            words,
            store,
            bigram,
            trigram,
        })
    }
}

#[derive(Clone, Copy)]
struct PathEnd {
    score: f32,
    word: usize,
    start: usize,
    previous: usize,
    adjustment: f32,
    changes: [Option<Change>; MAX_EDITS],
}

type Column = [Vec<PathEnd>; MAX_EDITS + 1];

/// 按起点、末词和前驱一起去重。同一末词的不同历史仍可能获得不同的三元加分。
fn offer(beam: &mut Vec<PathEnd>, path: PathEnd) {
    if beam.len() == WIDTH && beam[WIDTH - 1].score >= path.score {
        return;
    }
    if let Some(i) = beam
        .iter()
        .position(|p| p.word == path.word && p.start == path.start && p.previous == path.previous)
    {
        if beam[i].score >= path.score {
            return;
        }
        beam.remove(i);
    }
    let at = beam.partition_point(|p| p.score >= path.score);
    if beam.len() == WIDTH {
        beam.pop();
    }
    beam.insert(at, path);
}

/// 下标按原始字母序列计，漏键指向应补入字母前的边界，交换指向第一键。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Change {
    Replace(usize, u8),
    Insert(usize, u8),
    Skip(usize),
    Swap(usize),
}

#[derive(Clone, Copy, Default)]
struct Edit {
    count: usize,
    cost: f32,
    structural: bool,
    extra: bool,
    changes: [Option<Change>; MAX_EDITS],
}
impl Edit {
    fn add(mut self, cost: f32, change: Change) -> Self {
        self.changes[self.count] = Some(change);
        self.count += 1;
        self.cost += cost;
        self.structural |= !matches!(change, Change::Replace(..));
        self.extra |= matches!(change, Change::Skip(..));
        self
    }
}

/// 标准 26 键同排邻键。落点为相对所按键的横向偏移，每格为键宽的 1/20。
fn neighbors(b: u8) -> [u8; 2] {
    const ROWS: &[u8] = b" qwertyuiop asdfghjkl zxcvbnm ";
    let i = ROWS.iter().position(|v| *v == b).unwrap();
    [ROWS[i - 1], ROWS[i + 1]]
}

#[derive(Clone, Copy)]
struct Press {
    key: u8,
    adjacent: [u8; 2],
    dx: i8,
}

/// 每个会话独占输入和回溯列。原始按键与纠正后的拼音分开保存。
pub struct SentenceDecoder<'a> {
    index: &'a SentenceIndex,
    keys: Vec<Press>,
    columns: Vec<Column>,
}

/// 完整覆盖当前按键的解码结果。拼音音节以单引号分隔。
#[derive(Debug, PartialEq, Eq)]
pub struct Prediction {
    pub text: String,
    pub pinyin: String,
    pub edits: usize,
    pub changes: Vec<Change>,
}

impl<'a> SentenceDecoder<'a> {
    pub fn new(index: &'a SentenceIndex) -> Self {
        let mut initial = Column::default();
        initial[0].push(PathEnd {
            score: 0.,
            word: usize::MAX,
            start: 0,
            previous: 0,
            adjustment: 0.,
            changes: [None; MAX_EDITS],
        });
        Self {
            index,
            keys: Vec::new(),
            columns: vec![initial],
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
        let mut column = Column::default();
        self.walk(0, self.keys.len(), Edit::default(), &mut column);
        // 束内只比较二元分。剪枝后给幸存路径各算一次三元增量，只用于终点排序。
        for path in column.iter_mut().flatten().filter(|p| p.start > 0) {
            let left = self.previous(path);
            let before = if left.start == 0 {
                SENTENCE_START
            } else {
                &self.index.words[self.previous(left).word].text
            };
            let tri = self.index.trigram.trigram(
                before,
                &self.index.words[left.word].text,
                &self.index.words[path.word].text,
            );
            path.adjustment = left.adjustment + TRIGRAM * tri.max(0.);
        }
        self.columns.push(column);
        true
    }

    fn previous(&self, path: &PathEnd) -> &PathEnd {
        &self.columns[path.start][path.previous / WIDTH][path.previous % WIDTH]
    }

    pub fn pop(&mut self) -> bool {
        if self.keys.pop().is_none() {
            return false;
        }
        self.columns.pop();
        true
    }

    pub fn raw(&self) -> String {
        self.keys.iter().map(|p| p.key as char).collect()
    }

    fn walk(&self, id: usize, start: usize, edit: Edit, out: &mut Column) {
        let node = &self.index.nodes[id];
        if start < self.keys.len() {
            for w in node.first..node.end {
                self.extend(start, w as usize, edit, out);
            }
        }
        let allow = edit.count < MAX_EDITS;
        if start > 0 {
            let pos = start - 1;
            let press = self.keys[pos];
            if let Some(child) = node.next(press.key) {
                self.walk(child, pos, edit, out);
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
                    self.walk(
                        child,
                        pos,
                        edit.add(
                            (CENTER * (1. - dx / 9.)).clamp(0.15, 9.),
                            Change::Replace(pos, b),
                        ),
                        out,
                    );
                }
            }
            if !edit.structural {
                let repeated = pos > 0 && self.keys[pos - 1].key == press.key;
                self.walk(
                    id,
                    pos,
                    edit.add(if repeated { 4. } else { 12. }, Change::Skip(pos)),
                    out,
                );
                if let Some(next) = pos
                    .checked_sub(1)
                    .and_then(|p| node.next(self.keys[p].key))
                    .and_then(|child| self.index.nodes[child].next(press.key))
                {
                    self.walk(next, pos - 1, edit.add(4.5, Change::Swap(pos - 1)), out);
                }
            }
        }
        // 漏键只沿词库中实际存在的子分支补一次，不能形成零长词边。
        if allow && !edit.structural {
            let mut letters = node.mask;
            for child in node.base..node.base + node.mask.count_ones() {
                let b = b'a' + letters.trailing_zeros() as u8;
                letters &= letters - 1;
                self.walk(
                    child as usize,
                    start,
                    edit.add(6., Change::Insert(start, b)),
                    out,
                );
            }
        }
    }

    fn extend(&self, start: usize, word: usize, edit: Edit, out: &mut Column) {
        let w = &self.index.words[word];
        // 同一词内的连续偏移有相关性。仍逐次消耗预算，多按键不能借此吞掉音节。
        let cost = if edit.count > 1 && !edit.extra && w.pinyin.contains('\'') {
            let delta = if edit.structural { 1.65 } else { CLUSTER };
            edit.cost.min(CENTER + delta * (edit.count - 1) as f32)
        } else {
            edit.cost
        };
        for (spent, beam) in self.columns[start]
            .iter()
            .take(MAX_EDITS + 1 - edit.count)
            .enumerate()
        {
            let dest = &mut out[spent + edit.count];
            for (rank, prev) in beam.iter().enumerate() {
                // 前驱按二元分降序。即使给满表内最高搭配分也进不了束，余下前驱一并跳过。
                let base = prev.score + w.prior - cost;
                if dest.len() == WIDTH
                    && base + BIGRAM * self.index.bigram.max_positive_score()
                        <= dest[WIDTH - 1].score
                {
                    break;
                }
                let left = if start == 0 {
                    SENTENCE_START
                } else {
                    &self.index.words[prev.word].text
                };
                let bi = self.index.bigram.bigram(left, &w.text);
                let score = base + BIGRAM * bi.max(0.);
                offer(
                    dest,
                    PathEnd {
                        score,
                        word,
                        start,
                        previous: spent * WIDTH + rank,
                        adjustment: 0.,
                        changes: edit.changes,
                    },
                );
            }
        }
    }

    /// 仅读取已完成的列，不在空格时重新搜索。
    pub fn best(&self) -> Option<Prediction> {
        if self.keys.is_empty() {
            return None;
        }
        // 键心输入已能全长成词时保护原读音。边界落点才允许纠错与字面路径竞争。
        let literal = !self.columns.last()?[0].is_empty()
            && self.keys.iter().all(|p| p.dx.unsigned_abs() < 7);
        let (edits, mut path) = self
            .columns
            .last()?
            .iter()
            .enumerate()
            .take(if literal { 1 } else { MAX_EDITS + 1 })
            .flat_map(|(i, b)| b.iter().map(move |p| (i, p)))
            .max_by(|a, b| (a.1.score + a.1.adjustment).total_cmp(&(b.1.score + b.1.adjustment)))?;
        let mut changes = Vec::with_capacity(edits);
        let mut words = Vec::new();
        let mut syllables = Vec::new();
        loop {
            let word = &self.index.words[path.word];
            changes.extend(path.changes.iter().flatten().copied());
            words.push(word.text.to_string());
            syllables.push(word.pinyin.as_ref());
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
}

impl<'a> SentenceSession<'a> {
    pub fn new(index: &'a SentenceIndex) -> Self {
        let paths = RuntimePaths {
            dictionaries: index.directory.clone(),
            resources: index.directory.clone(),
            ..Default::default()
        };
        Self {
            decoder: SentenceDecoder::new(index),
            literal: QuanpinDictionary::new_with_extra_mmap(
                &paths,
                true,
                Default::default(),
                Path::new(""),
            ),
            result: None,
            contextual: false,
            beam: Default::default(),
            prefix: None,
            advance: None,
            pending: None,
            revision: None,
            preceding: Arc::from(""),
        }
    }

    pub fn clear(&mut self) {
        self.beam = Default::default();
        self.decoder.keys.clear();
        self.decoder.columns.truncate(1);
        self.result = None;
        self.pending = None;
        self.revision = None;
        self.preceding = Arc::from("");
        self.prefix = None;
        if let Some(a) = &mut self.advance {
            *a = Default::default();
        }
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
        self.prefix = None;
        if let Some(a) = &mut self.advance {
            *a = Default::default();
        }
        if !self.decoder.pop() {
            return false;
        }
        self.refresh();
        true
    }

    fn refresh(&mut self) {
        self.result = self.decoder.best();
        if self.contextual {
            if self.promote() {
                return;
            }
            self.refresh_context();
            return;
        }
        let Some(prediction) = self.result.as_mut().filter(|r| r.edits == 0) else {
            return;
        };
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
            prediction.text = row.word.to_string();
            prediction.pinyin = row.canonical_pinyin.to_string();
        }
    }

    pub fn best(&self) -> Option<&Prediction> {
        self.result.as_ref()
    }
    pub fn raw(&self) -> String {
        self.decoder.raw()
    }
}

#[cfg(test)]
mod tests;
