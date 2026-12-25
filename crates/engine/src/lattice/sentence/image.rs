//! 在构建机生成只读索引。扩展不遍历词库、不排序，也不为每个词分配字符串。
//! 记录均按小端读取，不依赖指针宽度、结构体布局或对齐。
use super::{
    asset::{open_self_hashed_mmap, sha256_digest},
    gaps::GapIndex,
    Node, SentenceIndex, Word, MAX_WORD,
};
use crate::dictionary::pinyin_mmap::MmapPinyinStore;
use memmap2::Mmap;
use std::io::{self, Write};
use std::{ops::Range, path::Path, sync::Arc};

const MAGIC: &[u8] = b"MSQPIN03";
const MAX_BYTES: usize = 128 << 20;
const DIGEST: usize = 32;
const HEADER: usize = MAGIC.len() + DIGEST;
type Image = Arc<Mmap>;

pub(super) enum Block {
    Built(Vec<u8>),
    View(Image, Range<usize>),
}

impl Default for Block {
    fn default() -> Self {
        Self::Built(Vec::new())
    }
}

impl Block {
    #[inline]
    pub(super) fn bytes(&self) -> &[u8] {
        match self {
            Self::Built(v) => v,
            Self::View(image, range) => &image[range.clone()],
        }
    }
    #[inline]
    pub(super) fn words(&self) -> &[[u8; 8]] {
        self.bytes().as_chunks().0
    }
    #[inline]
    pub(super) fn ids(&self) -> &[[u8; 4]] {
        self.bytes().as_chunks().0
    }
}

pub(super) struct Reader {
    image: Image,
    at: usize,
}

impl Reader {
    pub(super) fn next(&mut self, stride: usize) -> Option<Block> {
        let size =
            u32::from_le_bytes(self.image.get(self.at..self.at + 4)?.try_into().ok()?) as usize;
        if !size.is_multiple_of(stride) {
            return None;
        }
        let start = self.at + 4;
        self.at = start.checked_add(size)?;
        (self.at <= self.image.len() - DIGEST)
            .then(|| Block::View(self.image.clone(), start..self.at))
    }
}

pub(super) struct Lexicon {
    nodes: Block,
    words: Block,
    strings: Block,
}

impl Lexicon {
    pub(super) fn build(nodes: Vec<Node>, words: Vec<Word>) -> Option<Self> {
        if nodes.len() > MAX_BYTES / 16 || words.len() > MAX_BYTES / 12 {
            return None;
        }
        let mut trie = Vec::with_capacity(nodes.len() * 16);
        for node in nodes {
            for field in [node.mask, node.base, node.first, node.end] {
                trie.extend_from_slice(&field.to_le_bytes());
            }
        }
        let mut table = Vec::with_capacity(words.len() * 12);
        let mut strings = Vec::new();
        for word in words {
            if strings
                .len()
                .checked_add(word.text.len())?
                .checked_add(word.pinyin.len())?
                > MAX_BYTES
                || word.text.len() > u16::MAX as usize
                || word.pinyin.len() > u16::MAX as usize
            {
                return None;
            }
            table.extend_from_slice(&(strings.len() as u32).to_le_bytes());
            table.extend_from_slice(&(word.text.len() as u16).to_le_bytes());
            table.extend_from_slice(&(word.pinyin.len() as u16).to_le_bytes());
            table.extend_from_slice(&word.prior.to_le_bytes());
            strings.extend_from_slice(word.text.as_bytes());
            strings.extend_from_slice(word.pinyin.as_bytes());
        }
        Some(Self {
            nodes: Block::Built(trie),
            words: Block::Built(table),
            strings: Block::Built(strings),
        })
    }

    pub(super) fn nodes(&self) -> usize {
        self.nodes.bytes().len() / 16
    }
    pub(super) fn words(&self) -> usize {
        self.words.bytes().len() / 12
    }
    #[inline]
    pub(super) fn node(&self, id: usize) -> Node {
        let b = &self.nodes.bytes().as_chunks::<16>().0[id];
        let get = |n: usize| u32::from_le_bytes(b[n..n + 4].try_into().unwrap());
        Node {
            mask: get(0),
            base: get(4),
            first: get(8),
            end: get(12),
        }
    }

    // 大多数词边在前驱的上界比较时就会淘汰。直接从定长表读先验分和
    // 带分隔符的拼音长度，只有需要查搭配时才访问字符串区。
    #[inline]
    pub(super) fn prior_and_len(&self, id: usize) -> (f32, usize) {
        let b = &self.words.bytes().as_chunks::<12>().0[id];
        (
            f32::from_le_bytes(b[8..].try_into().unwrap()),
            u16::from_le_bytes([b[6], b[7]]) as usize,
        )
    }

    #[inline]
    fn record(&self, id: usize) -> (usize, usize, usize, f32) {
        let b = &self.words.bytes().as_chunks::<12>().0[id];
        let at = u32::from_le_bytes(b[..4].try_into().unwrap()) as usize;
        let middle = at.saturating_add(u16::from_le_bytes([b[4], b[5]]) as usize);
        let end = middle.saturating_add(u16::from_le_bytes([b[6], b[7]]) as usize);
        (
            at,
            middle,
            end,
            f32::from_le_bytes(b[8..].try_into().unwrap()),
        )
    }

    #[inline(always)]
    #[allow(unsafe_code)]
    pub(super) fn word(&self, id: usize) -> Word<&str> {
        let (start, mid, end, prior) = self.record(id);
        // SAFETY: 内存版只拼接有效字符串，映射版在发布前逐条检查两段的 UTF-8
        // 与边界。数据持有者在返回引用的生命周期内不变，磁盘文件只能原子替换。
        let text = unsafe { std::str::from_utf8_unchecked(self.strings.bytes()) };
        Word {
            text: &text[start..mid],
            pinyin: &text[mid..end],
            prior,
        }
    }

    fn validate(&self) -> Option<()> {
        let count = self.nodes();
        if count == 0 || self.words() == 0 {
            return None;
        }
        let s = std::str::from_utf8(self.strings.bytes()).ok()?;
        let mut offset = 0;
        for i in 0..self.words() {
            let (start, mid, end, prior) = self.record(i);
            let spelling = s.get(mid..end)?;
            if start != offset
                || s.get(start..mid)?.is_empty()
                || !prior.is_finite()
                || !spelling
                    .bytes()
                    .all(|b| b.is_ascii_lowercase() || b == b'\'')
                || !(1..=MAX_WORD).contains(&spelling.bytes().filter(|&b| b != b'\'').count())
            {
                return None;
            }
            offset = end;
        }
        if offset != s.len() {
            return None;
        }
        let (mut next, mut word) = (1, 0);
        self.verify_branch(0, &mut [0; MAX_WORD], 0, &mut next, &mut word)?;
        (next == count && word == self.words()).then_some(())
    }

    /// 供已通过整文件 SHA-256 校验的 `sentence.idx` 快速完成结构边界与 UTF-8 核验，
    /// 保留与 `verify_branch` 完全一致的深度优先分区不变量，省去逐词反转拼音字节扫描。
    fn validate_mapped(&self) -> Option<()> {
        let count = self.nodes();
        let word_count = self.words();
        if count == 0 || word_count == 0 {
            return None;
        }
        let s = std::str::from_utf8(self.strings.bytes()).ok()?;
        let s_bytes = s.as_bytes();
        let is_char_boundary = |idx: usize| -> bool {
            idx == s_bytes.len() || (idx < s_bytes.len() && (s_bytes[idx] as i8) >= -0x40)
        };
        let (mut next, mut word) = (1usize, 0usize);
        self.verify_tree_structure(0, 0, &mut next, &mut word)?;
        if next != count || word != word_count {
            return None;
        }
        let mut offset = 0usize;
        for i in 0..word_count {
            let (start, mid, end, prior) = self.record(i);
            if start != offset
                || mid <= start
                || end <= mid
                || end > s_bytes.len()
                || !is_char_boundary(mid)
                || !is_char_boundary(end)
                || !prior.is_finite()
            {
                return None;
            }
            offset = end;
        }
        (offset == s_bytes.len()).then_some(())
    }

    fn verify_tree_structure(
        &self,
        id: usize,
        depth: usize,
        next: &mut usize,
        word: &mut usize,
    ) -> Option<()> {
        let n = self.node(id);
        if n.mask >> 26 != 0
            || n.base as usize != *next
            || n.first as usize != *word
            || n.end < n.first
            || n.end as usize > self.words()
            || (depth == MAX_WORD && n.mask != 0)
        {
            return None;
        }
        *word = n.end as usize;
        *next = next.checked_add(n.mask.count_ones() as usize)?;
        if *next > self.nodes() {
            return None;
        }
        let kids = n.mask.count_ones() as usize;
        let base = n.base as usize;
        for offset in 0..kids {
            self.verify_tree_structure(base + offset, depth + 1, next, word)?;
        }
        Some(())
    }

    /// 与 build 的深度优先分配顺序相同。子节点不能重叠、跳号或指向前驱。
    fn verify_branch(
        &self,
        id: usize,
        spelling: &mut [u8; MAX_WORD],
        depth: usize,
        next: &mut usize,
        word: &mut usize,
    ) -> Option<()> {
        let n = self.node(id);
        if n.mask >> 26 != 0
            || n.base as usize != *next
            || n.first as usize != *word
            || n.end < n.first
            || n.end as usize > self.words()
            || (depth == MAX_WORD && n.mask != 0)
        {
            return None;
        }
        for i in n.first..n.end {
            if !self
                .word(i as usize)
                .pinyin
                .bytes()
                .rev()
                .filter(|b| *b != b'\'')
                .eq(spelling[..depth].iter().copied())
            {
                return None;
            }
        }
        *word = n.end as usize;
        *next += n.mask.count_ones() as usize;
        if *next > self.nodes() {
            return None;
        }
        let mut children = n.mask;
        let mut child = n.base as usize;
        while children != 0 {
            spelling[depth] = b'a' + children.trailing_zeros() as u8;
            self.verify_branch(child, spelling, depth + 1, next, word)?;
            children &= children - 1;
            child += 1;
        }
        Some(())
    }
}

impl SentenceIndex {
    /// 主机构建入口。临时文件先写完再原子替换，正在使用旧映射的会话不受影响。
    pub fn compile(directory: &Path, target: &Path) -> io::Result<()> {
        let bad = || io::Error::new(io::ErrorKind::InvalidData, "拼音索引无法构建");
        let index = Self::load(directory)
            .ok_or_else(bad)?
            .with_missing_letters();
        let lex = &index.lex;
        lex.validate().ok_or_else(bad)?;
        let pairs = super::pairs::Pairs::build(lex, &index.bigram);
        let mut output = tempfile::NamedTempFile::new_in(target.parent().ok_or_else(bad)?)?;
        let mut staging = Vec::new();
        let mut push = |bytes: &[u8]| -> io::Result<()> {
            staging.extend_from_slice(bytes);
            output.write_all(bytes)
        };
        push(MAGIC)?;
        push(index.store.sentence_fingerprint())?;
        for b in [&lex.nodes, &lex.words, &lex.strings]
            .into_iter()
            .chain(index.gaps.as_ref().unwrap().blocks())
        {
            let buf = b.bytes();
            let len = u32::try_from(buf.len()).map_err(|_| bad())?;
            push(&len.to_le_bytes())?;
            push(buf)?;
        }
        // 短读音首选依赖完整词库和两张搭配表，即使没有正二元边也必须核对。
        push(&64u32.to_le_bytes())?;
        push(&index.bigram.sentence_fingerprint())?;
        push(&index.trigram.sentence_fingerprint())?;
        if let Some(pairs) = pairs {
            push(&4u32.to_le_bytes())?;
            push(&1u32.to_le_bytes())?;
            for block in pairs.blocks() {
                let buf = block.bytes();
                push(&u32::try_from(buf.len()).map_err(|_| bad())?.to_le_bytes())?;
                push(buf)?;
            }
        } else {
            push(&0u32.to_le_bytes())?;
        }
        let heads = super::shorts::build(&index.with_history().with_compact_caches());
        let b = heads.bytes();
        push(&u32::try_from(b.len()).map_err(|_| bad())?.to_le_bytes())?;
        push(b)?;
        output.write_all(&sha256_digest(&staging))?;
        if output.as_file().metadata()?.len() > MAX_BYTES as u64 {
            return Err(bad());
        }
        output.persist(target)?;
        Ok(())
    }

    /// 只接受与当前主词库同代、完整且结构正确的索引。失败时由宿主退回现有输入法，
    /// 不在键盘进程里重新构建。
    pub fn mapped(directory: &Path, file: &Path) -> Option<Self> {
        use crate::lattice::ngram::NgramTable;
        let dict_path = directory
            .join(super::MAIN_DICTIONARY)
            .with_extension("mmap");
        let bi_path = directory.join(super::BIGRAM_TABLE);
        let tri_path = directory.join(super::TRIGRAM_TABLE);
        let large_asset = std::fs::metadata(file).is_ok_and(|m| m.len() >= (1 << 20));
        let parse_and_preverify = |image: Image| {
            let end = image.len() - DIGEST;
            let mut reader = Reader {
                image: image.clone(),
                at: HEADER,
            };
            let lex = Lexicon {
                nodes: reader.next(16)?,
                words: reader.next(12)?,
                strings: reader.next(1)?,
            };
            let gaps = GapIndex::read_mapped(&mut reader, &lex)?;
            let stamp = reader.next(1)?;
            if stamp.bytes().len() != 64 {
                return None;
            }
            let flags = reader.next(4)?;
            let pairs = if !flags.ids().is_empty() {
                if flags.ids() != [1u32.to_le_bytes()] {
                    return None;
                }
                Some(super::pairs::Pairs::read_unvalidated(&mut reader)?)
            } else {
                None
            };
            let shorts = reader.next(4)?;
            if reader.at != end {
                return None;
            }
            lex.validate_mapped()?;
            if !super::shorts::valid(&shorts) {
                return None;
            }
            Some((image, lex, gaps, stamp, pairs, shorts))
        };
        let (store, parsed, bigram, trigram) = if large_asset {
            let (store_opt, parsed_opt, bi_opt, tri_opt) = std::thread::scope(|scope| {
                let s = scope.spawn(|| MmapPinyinStore::shared(&dict_path));
                let img = scope.spawn(|| {
                    let raw = open_self_hashed_mmap(file, HEADER + DIGEST, MAX_BYTES, MAGIC)?;
                    parse_and_preverify(raw)
                });
                let bi = scope.spawn(|| {
                    let t = NgramTable::shared(&bi_path)?;
                    let _ = t.sentence_fingerprint();
                    Some(t)
                });
                let tri = NgramTable::shared(&tri_path).inspect(|t| {
                    let _ = t.sentence_fingerprint();
                });
                (
                    s.join().ok().flatten(),
                    img.join().ok().flatten(),
                    bi.join().ok().flatten(),
                    tri,
                )
            });
            (store_opt?, parsed_opt?, bi_opt?, tri_opt?)
        } else {
            let store = MmapPinyinStore::shared(&dict_path)?;
            let raw = open_self_hashed_mmap(file, HEADER + DIGEST, MAX_BYTES, MAGIC)?;
            let parsed = parse_and_preverify(raw)?;
            let bigram = NgramTable::shared(&bi_path)?;
            let _ = bigram.sentence_fingerprint();
            let trigram = NgramTable::shared(&tri_path)?;
            let _ = trigram.sentence_fingerprint();
            (store, parsed, bigram, trigram)
        };
        let (image, lex, mut gaps, stamp, pairs, shorts) = parsed;
        if &image[MAGIC.len()..HEADER] != store.sentence_fingerprint()
            || stamp.bytes()[..32] != bigram.sentence_fingerprint()
            || stamp.bytes()[32..] != trigram.sentence_fingerprint()
        {
            return None;
        }
        let max_bi = bigram.max_positive_score();
        let subtree_max = if large_asset {
            let (pairs_ok, sub_opt) = std::thread::scope(|scope| {
                let lex_ref = &lex;
                let pairs_ref = pairs.as_ref();
                let gaps_mut = &mut gaps;
                let v_pairs = scope.spawn(move || {
                    pairs_ref.is_none_or(|p| p.validate_mapped(lex_ref.words(), max_bi).is_some())
                });
                let sub = scope.spawn(move || super::build_subtree_max(lex_ref, pairs_ref, max_bi));
                gaps_mut.bind(lex_ref, pairs_ref, max_bi);
                (v_pairs.join().unwrap_or(false), sub.join().ok())
            });
            if !pairs_ok {
                return None;
            }
            sub_opt?
        } else {
            if let Some(p) = &pairs {
                p.validate_mapped(lex.words(), max_bi)?;
            }
            gaps.bind(&lex, pairs.as_ref(), max_bi);
            super::build_subtree_max(&lex, pairs.as_ref(), max_bi)
        };
        let mut index = Self::from_loaded_parts(directory, store, bigram, trigram, lex, Some(gaps));
        index.pairs = pairs;
        index.subtree_max = subtree_max;
        index.shorts = shorts;
        Some(index)
    }
}
