//! 不枚举补入字母。一个机器字的每一位代表一个词库拼写，
//! 三处漏键用四个可达状态。只对真正匹配的拼写重建原串坐标。
use super::{
    image::{Block, Lexicon, Reader},
    Change, Column, Edit, SentenceDecoder, CENTER, MAX_WORD,
};

#[derive(Clone, Copy, PartialEq, Eq)]
enum Missing {
    Two,
    Three,
    Mixed,
}

#[derive(Default)]
struct Group {
    terminals: Block,
    positions: Block,
    // 两枚实按足以排除大部分位块。每块只占一位，不存储删除组合。
    prefix_blocks: Block,
    max_init: f32,
    max_cont: f32,
    upper: Box<[[i16; 2]]>,
}

fn pair(a: u8, b: u8) -> usize {
    usize::from(a - b'a') * 26 + usize::from(b - b'a')
}

pub(super) struct GapIndex {
    lengths: [Group; MAX_WORD + 1],
    singles: [Group; 7],
    global_max_gain: f32,
}

fn build_group(lex: &Lexicon, len: usize, ids: &[u32]) -> Group {
    let blocks = ids.len().div_ceil(64);
    let mut positions = vec![0u64; len * 26 * blocks];
    let pages = blocks.div_ceil(64);
    let mut prefix_blocks = vec![0u64; 26 * 26 * pages];
    for (i, &id) in ids.iter().enumerate() {
        let spelling = lex.word(lex.node(id as usize).first as usize).pinyin;
        let mut prefix = [0u8; 5];
        for (pos, b) in spelling.bytes().rev().filter(|&b| b != b'\'').enumerate() {
            if pos < prefix.len() {
                for &a in &prefix[..pos] {
                    prefix_blocks[pair(a, b) * pages + i / 4096] |= 1 << ((i / 64) % 64);
                }
                prefix[pos] = b;
            }
            positions[(pos * 26 + usize::from(b - b'a')) * blocks + i / 64] |= 1 << (i % 64);
        }
    }
    Group {
        positions: Block::Built(positions.into_iter().flat_map(u64::to_le_bytes).collect()),
        prefix_blocks: Block::Built(
            prefix_blocks
                .into_iter()
                .flat_map(u64::to_le_bytes)
                .collect(),
        ),
        terminals: Block::Built(ids.iter().copied().flat_map(u32::to_le_bytes).collect()),
        ..Default::default()
    }
}

fn build_singles(lex: &Lexicon) -> [Group; 7] {
    let mut single_ids: [Vec<u32>; 7] = Default::default();
    if lex.nodes() <= 4096 {
        for id in 0..lex.nodes() {
            let node = lex.node(id);
            if node.first >= node.end {
                continue;
            }
            if (node.first..node.end).any(|i| lex.word(i as usize).pinyin.contains('\'')) {
                continue;
            }
            let len = lex.word(node.first as usize).pinyin.len();
            if (5..=6).contains(&len) {
                single_ids[len].push(id as u32);
            }
        }
    } else {
        for &syl in crate::pinyin::syllables::intact_pinyin_list() {
            let len = syl.len();
            if !(5..=6).contains(&len) {
                continue;
            }
            let mut cur = 0usize;
            let mut ok = true;
            for b in syl.bytes().rev() {
                if let Some(next) = lex.node(cur).next(b) {
                    cur = next;
                } else {
                    ok = false;
                    break;
                }
            }
            if !ok {
                continue;
            }
            let node = lex.node(cur);
            if node.first < node.end
                && !(node.first..node.end).any(|i| lex.word(i as usize).pinyin.contains('\''))
            {
                single_ids[len].push(cur as u32);
            }
        }
        for ids in &mut single_ids[5..=6] {
            ids.sort_unstable();
            ids.dedup();
        }
    }
    let mut singles: [Group; 7] = Default::default();
    for len in 5..=6 {
        if !single_ids[len].is_empty() {
            singles[len] = build_group(lex, len, &single_ids[len]);
        }
    }
    singles
}

impl GapIndex {
    pub(super) fn new(lex: &Lexicon) -> Self {
        let mut lengths: [Group; MAX_WORD + 1] = Default::default();
        let mut terminals: [Vec<u32>; MAX_WORD + 1] = Default::default();
        let mut single_ids: [Vec<u32>; 7] = Default::default();
        for id in 0..lex.nodes() {
            let node = lex.node(id);
            if node.first >= node.end {
                continue;
            }
            if let Some(word) = (node.first..node.end)
                .map(|i| lex.word(i as usize))
                .find(|w| w.pinyin.contains('\''))
            {
                let len = word.pinyin.bytes().filter(|&b| b != b'\'').count();
                if len >= 4 {
                    terminals[len].push(id as u32);
                }
            } else {
                let len = lex.word(node.first as usize).pinyin.len();
                if (5..=6).contains(&len) {
                    single_ids[len].push(id as u32);
                }
            }
        }
        for (len, g) in lengths.iter_mut().enumerate() {
            *g = build_group(lex, len, &terminals[len]);
        }
        let mut singles: [Group; 7] = Default::default();
        for len in 5..=6 {
            if !single_ids[len].is_empty() {
                singles[len] = build_group(lex, len, &single_ids[len]);
            }
        }
        Self {
            lengths,
            singles,
            global_max_gain: f32::INFINITY,
        }
    }

    pub(super) fn blocks(&self) -> impl Iterator<Item = &Block> {
        self.lengths
            .iter()
            .flat_map(|g| [&g.terminals, &g.positions, &g.prefix_blocks])
    }

    pub(super) fn read_mapped(reader: &mut Reader, lex: &Lexicon) -> Option<Self> {
        let node_count = lex.nodes();
        let mut lengths: [Group; MAX_WORD + 1] = Default::default();
        for (len, g) in lengths.iter_mut().enumerate() {
            g.terminals = reader.next(4)?;
            g.positions = reader.next(8)?;
            g.prefix_blocks = reader.next(8)?;
            let ids = g.terminals.ids();
            let blocks = ids.len().div_ceil(64);
            let pages = blocks.div_ceil(64);
            if (len < 4 && !ids.is_empty())
                || g.positions.words().len() != len * 26 * blocks
                || g.prefix_blocks.words().len() != 26 * 26 * pages
            {
                return None;
            }
            if pages != 0
                && !blocks.is_multiple_of(64)
                && g.prefix_blocks
                    .words()
                    .chunks_exact(pages)
                    .any(|p| u64::from_le_bytes(p[pages - 1]) >> (blocks % 64) != 0)
            {
                return None;
            }
            for bytes in ids {
                let id = u32::from_le_bytes(*bytes) as usize;
                if id >= node_count {
                    return None;
                }
                let n = lex.node(id);
                if n.first >= n.end {
                    return None;
                }
            }
        }
        Some(Self {
            lengths,
            singles: Default::default(),
            global_max_gain: f32::INFINITY,
        })
    }

    pub(super) fn is_bound(&self) -> bool {
        self.lengths.iter().any(|g| !g.upper.is_empty())
            || self.singles.iter().any(|g| !g.upper.is_empty())
    }

    /// 预计算每个拼写终点及长度组的词频加二元搭配上界，不改变磁盘映射格式。
    pub(super) fn bind(
        &mut self,
        lex: &Lexicon,
        pairs: Option<&super::pairs::Pairs>,
        max_bigram: f32,
    ) {
        if self.singles.iter().all(|g| g.terminals.ids().is_empty()) {
            self.singles = build_singles(lex);
        }
        let mut global_max = f32::NEG_INFINITY;
        for g in self.lengths.iter_mut().chain(self.singles.iter_mut()) {
            let ids = g.terminals.ids();
            if ids.is_empty() {
                continue;
            }
            let mut max_init = f32::NEG_INFINITY;
            let mut max_cont = f32::NEG_INFINITY;
            let upper: Vec<[i16; 2]> = ids
                .iter()
                .map(|bytes| {
                    let node = lex.node(u32::from_le_bytes(*bytes) as usize);
                    let mut init = f32::NEG_INFINITY;
                    let mut cont = f32::NEG_INFINITY;
                    for word in node.first..node.end {
                        let w = word as usize;
                        let prior = lex.prior_and_len(w).0;
                        let (b0, b1) = pairs
                            .map_or((max_bigram, max_bigram), |p| (p.bound(0, w), p.bound(1, w)));
                        init = init.max(prior + super::BIGRAM * b0);
                        cont = cont.max(prior + super::BIGRAM * b1);
                    }
                    max_init = max_init.max(init);
                    max_cont = max_cont.max(cont);
                    [super::pack_upper(init), super::pack_upper(cont)]
                })
                .collect();
            g.max_init = max_init;
            g.max_cont = max_cont;
            global_max = global_max.max(max_init).max(max_cont);
            g.upper = upper.into_boxed_slice();
        }
        if global_max.is_finite() {
            self.global_max_gain = global_max;
        }
    }

    pub(super) fn extend(
        &self,
        d: &SentenceDecoder<'_>,
        max_left: &[f32; super::MAX_EDITS + 1],
        out: &mut Column,
    ) {
        self.matches_with::<true>(d, out, max_left, |g, out, start, block, mask, mixed| {
            g.offer::<true>(d, out, start, block, mask, mixed)
        });
    }

    #[cfg(test)]
    fn matches(
        &self,
        d: &SentenceDecoder<'_>,
        mut visit: impl FnMut(&Group, usize, usize, u64, Missing),
    ) {
        let mut dummy = Column::default();
        let unpruned = [f32::INFINITY; super::MAX_EDITS + 1];
        self.matches_with::<false>(
            d,
            &mut dummy,
            &unpruned,
            |g, _, start, block, mask, mixed| visit(g, start, block, mask, mixed),
        );
    }

    #[inline]
    fn matches_with<const PRUNE: bool>(
        &self,
        d: &SentenceDecoder<'_>,
        out: &mut Column,
        max_left: &[f32; super::MAX_EDITS + 1],
        mut visit: impl FnMut(&Group, &mut Column, usize, usize, u64, Missing),
    ) {
        let end = d.keys.len();
        if end == 0 {
            return;
        }
        if PRUNE
            && self.global_max_gain.is_finite()
            && out[2].len() == super::WIDTH
            && out[3].len() == super::WIDTH
        {
            let best_two = (max_left[0] + self.global_max_gain - (CENTER + super::SAME_WORD_GAP))
                .max(max_left[1] + self.global_max_gain - (CENTER + 3.2 * super::SAME_WORD_GAP));
            let best_three = best_two
                .max(max_left[0] + self.global_max_gain - (CENTER + 2. * super::SAME_WORD_GAP));
            if best_two <= out[2][super::WIDTH - 1].score
                && best_three <= out[3][super::WIDTH - 1].score
            {
                return;
            }
        }
        let can_group = |g: &Group, out: &Column, start: usize, spent: usize, count: usize| {
            let Some(left) = d.columns[start][spent].first() else {
                return false;
            };
            if !PRUNE || g.upper.is_empty() {
                return true;
            };
            let dest = &out[spent + count];
            if dest.len() < super::WIDTH {
                return true;
            }
            let gain = if start == 0 { g.max_init } else { g.max_cont };
            let minimum = if spent > 0 {
                CENTER + 3.2 * super::SAME_WORD_GAP
            } else {
                CENTER + super::SAME_WORD_GAP * (count - 1) as f32
            };
            left.score + gain - minimum > dest[super::WIDTH - 1].score
        };
        // 4 字母双音节词三处漏键只剩 1 枚实按字母：直接对 4 个位置的位图求并集，不跨前驱词读取前缀对。
        {
            let g4 = &self.lengths[4];
            let blocks4 = g4.terminals.ids().len().div_ceil(64);
            if blocks4 > 0 && can_group(g4, out, end - 1, 0, 3) {
                let k = usize::from(d.keys[end - 1].key - b'a');
                let stride4 = 26 * blocks4;
                let words = g4.positions.words();
                let base = k * blocks4;
                for block in 0..blocks4 {
                    let mask = u64::from_le_bytes(words[base + block])
                        | u64::from_le_bytes(words[base + stride4 + block])
                        | u64::from_le_bytes(words[base + 2 * stride4 + block])
                        | u64::from_le_bytes(words[base + 3 * stride4 + block]);
                    if mask != 0 {
                        visit(g4, out, end - 1, block, mask, Missing::Three);
                    }
                }
            }
        }
        if end < 2 {
            return;
        }
        let prefix = pair(d.keys[end - 1].key, d.keys[end - 2].key);
        let mut adjacent_prefix = [prefix; 4];
        for (i, key) in d.keys[end - 1].adjacent.into_iter().enumerate() {
            if key != b' ' {
                adjacent_prefix[i] = pair(key, d.keys[end - 2].key);
            }
        }
        for (i, key) in d.keys[end - 2].adjacent.into_iter().enumerate() {
            if key != b' ' {
                adjacent_prefix[2 + i] = pair(d.keys[end - 1].key, key);
            }
        }
        let mut scan_group = |g: &Group, len: usize, allow_three: bool, min_pressed: usize| {
            let blocks = g.terminals.ids().len().div_ceil(64);
            if blocks == 0 {
                return;
            }
            let pure_two = end + 2 >= len
                && len >= min_pressed + 2
                && (can_group(g, out, end + 2 - len, 0, 2)
                    || can_group(g, out, end + 2 - len, 1, 2));
            let three = allow_three
                && len >= 5
                && len >= min_pressed + 3
                && end + 3 >= len
                && can_group(g, out, end + 3 - len, 0, 3);
            let mixed = end + 2 >= len
                && len >= min_pressed + 2
                && (len == 4 || end >= 3)
                && d.index.structural
                && can_group(g, out, end + 2 - len, 0, 3)
                && !d.has_word(&d.keys[end + 2 - len..]);
            let two = pure_two || mixed;
            if !(two || three) {
                return;
            }
            // 左侧词已用掉的编辑预算必须计入。两种长度共用前 len - 3 次匹配。
            let mut rows = [&[][..]; MAX_WORD];
            let mut near = [[&[][..]; 2]; MAX_WORD];
            for (pos, key) in d.keys.iter().rev().take(len - 2).enumerate() {
                let row = |k: u8| {
                    let offset = (pos * 26 + usize::from(k - b'a')) * blocks;
                    &g.positions.words()[offset..]
                };
                rows[pos] = row(key.key);
                if mixed {
                    let [l, r] = key.adjacent;
                    near[pos] = [
                        row(if l == b' ' { r } else { l }),
                        row(if r == b' ' { l } else { r }),
                    ];
                }
            }
            let stride = 26 * blocks;
            let pages = blocks.div_ceil(64);
            for (page, &bits) in g.prefix_blocks.words()[pages * prefix..pages * (prefix + 1)]
                .iter()
                .enumerate()
            {
                let mut candidates = u64::from_le_bytes(bits);
                if mixed {
                    let bitmap =
                        |p: usize| u64::from_le_bytes(g.prefix_blocks.words()[pages * p + page]);
                    let [a, b, c, e] = adjacent_prefix;
                    if len == 4 {
                        candidates |= bitmap(a) | bitmap(b) | bitmap(c) | bitmap(e);
                    } else {
                        // 三次实按中若有一个邻键，另外两个必定按原顺序同时出现在前五个字母中。
                        let third = d.keys[end - 3].key;
                        candidates |=
                            (bitmap(a) | bitmap(b)) & bitmap(pair(d.keys[end - 2].key, third));
                        candidates |=
                            (bitmap(c) | bitmap(e)) & bitmap(pair(d.keys[end - 1].key, third));
                    }
                }
                while candidates != 0 {
                    let block = page * 64 + candidates.trailing_zeros() as usize;
                    candidates &= candidates - 1;
                    let (mut a, mut b, mut c, mut e) = (!0u64, 0u64, 0u64, 0u64);
                    let (mut x, mut y, mut z) = (0u64, 0u64, 0u64);
                    for (pos, &row) in rows[..len - 3].iter().enumerate() {
                        let ab = a | b;
                        let abc = ab | c;
                        // 一次邻键只能由尚未替换的路径进入。复用已有位置位图，
                        // 避免把所有差一字母的拼写取出逐字核对。
                        if mixed {
                            let [l, r] = near[pos];
                            let allowed =
                                |at: usize| u64::from_le_bytes(l[at]) | u64::from_le_bytes(r[at]);
                            z = ((x | y | z) & u64::from_le_bytes(row[block + 2 * stride]))
                                | (abc & allowed(block + 2 * stride));
                            y = ((x | y) & u64::from_le_bytes(row[block + stride]))
                                | (ab & allowed(block + stride));
                            x = (x & u64::from_le_bytes(row[block])) | (a & allowed(block));
                        }
                        e = (abc | e) & u64::from_le_bytes(row[block + 3 * stride]);
                        c = abc & u64::from_le_bytes(row[block + 2 * stride]);
                        b = ab & u64::from_le_bytes(row[block + stride]);
                        a &= u64::from_le_bytes(row[block]);
                        if a | b | c | e | x | y | z == 0 {
                            break;
                        }
                    }
                    if three && a | b | c | e != 0 {
                        visit(g, out, end + 3 - len, block, a | b | c | e, Missing::Three);
                    }
                    if two && a | b | c | x | y | z != 0 {
                        let row = rows[len - 3];
                        let mask = (a & u64::from_le_bytes(row[block]))
                            | ((a | b) & u64::from_le_bytes(row[block + stride]))
                            | ((a | b | c) & u64::from_le_bytes(row[block + 2 * stride]));
                        if pure_two && mask != 0 {
                            visit(g, out, end + 2 - len, block, mask, Missing::Two);
                        }
                        if mixed {
                            let [l, r] = near[len - 3];
                            let allowed =
                                |at: usize| u64::from_le_bytes(l[at]) | u64::from_le_bytes(r[at]);
                            let maybe = (a & allowed(block))
                                | ((a | b) & allowed(block + stride))
                                | ((a | b | c) & allowed(block + 2 * stride))
                                | (x & u64::from_le_bytes(row[block]))
                                | ((x | y) & u64::from_le_bytes(row[block + stride]))
                                | ((x | y | z) & u64::from_le_bytes(row[block + 2 * stride]));
                            if maybe & !mask != 0 {
                                visit(g, out, end + 2 - len, block, maybe & !mask, Missing::Mixed);
                            }
                        }
                    }
                }
            }
        };
        for (len, g) in self
            .lengths
            .iter()
            .enumerate()
            .take(MAX_WORD.min(end + 3) + 1)
            .skip(4)
        {
            scan_group(g, len, len >= 5, 1);
        }
        if end >= 3 {
            for (len, g) in self.singles.iter().enumerate().skip(5) {
                scan_group(g, len, len >= 6, 3);
            }
        }
    }
}

#[inline]
fn upper_bound(
    d: &SentenceDecoder<'_>,
    start: usize,
    word: usize,
    prefix: f32,
    spent: usize,
    used: usize,
) -> f32 {
    let prior = d.index.lex.prior_and_len(word).0;
    let minimum = if spent > 0 {
        CENTER + 3.2 * super::SAME_WORD_GAP
    } else {
        CENTER + super::SAME_WORD_GAP * (used - 1) as f32
    };
    let upper = d.index.pairs.as_ref().map_or_else(
        || d.index.bigram.max_positive_score(),
        |pairs| pairs.bound(start, word),
    );
    prefix + prior - minimum + super::BIGRAM * upper
}
impl Group {
    fn offer<const PRUNE: bool>(
        &self,
        d: &SentenceDecoder<'_>,
        out: &mut Column,
        start: usize,
        block: usize,
        mut mask: u64,
        kind: Missing,
    ) {
        // 先计算分数上界。漏键至少两处，集中情形已按最优惠代价计，
        // 剩下的惩罚和已使用过的折扣都只能减分。上界也不能入束时，
        // 不读取拼写、不重建每个漏键位置。
        let count = if kind == Missing::Two { 2 } else { 3 };
        let possible = |word: usize, out: &Column| {
            (0..=super::MAX_EDITS - count).any(|spent| {
                let Some(left) = d.columns[start][spent].first() else {
                    return false;
                };
                let dest = &out[spent + count];
                dest.len() < super::WIDTH
                    || upper_bound(d, start, word, left.score, spent, count)
                        > dest[super::WIDTH - 1].score
            })
        };
        let possible_gain = |gain: f32, out: &Column| {
            (0..=super::MAX_EDITS - count).any(|spent| {
                let Some(left) = d.columns[start][spent].first() else {
                    return false;
                };
                let dest = &out[spent + count];
                let minimum = if spent > 0 {
                    CENTER + 3.2 * super::SAME_WORD_GAP
                } else {
                    CENTER + super::SAME_WORD_GAP * (count - 1) as f32
                };
                dest.len() < super::WIDTH
                    || left.score + gain - minimum > dest[super::WIDTH - 1].score
            })
        };
        'candidate: while mask != 0 {
            let slot = 64 * block + mask.trailing_zeros() as usize;
            mask &= mask - 1;
            if PRUNE {
                if let Some(&[init, cont]) = self.upper.get(slot) {
                    let bound = super::unpack_upper(if start == 0 { init } else { cont });
                    if !possible_gain(bound, out) {
                        continue;
                    }
                }
            }
            let Some(&id) = self.terminals.ids().get(slot) else {
                break;
            };
            let node = d.index.lex.node(u32::from_le_bytes(id) as usize);
            if PRUNE
                && self.upper.is_empty()
                && !(node.first..node.end).any(|word| possible(word as usize, out))
            {
                continue;
            }
            let mut pos = d.keys.len();
            let mut edit = Edit::default();
            let spelling = d.index.lex.word(node.first as usize).pinyin;
            if kind == Missing::Mixed {
                if let Some(m) = mixed_edit(&d.keys, start, spelling) {
                    for word in node.first..node.end {
                        d.extend_if_competitive::<PRUNE>(start, word as usize, m, out);
                    }
                }
                continue;
            }
            for b in spelling.bytes().rev().filter(|&b| b != b'\'') {
                if pos > start && d.keys[pos - 1].key == b {
                    pos -= 1;
                } else {
                    if edit.count == super::MAX_EDITS {
                        continue 'candidate;
                    }
                    edit = edit.add(CENTER, Change::Insert(pos, b));
                }
            }
            if pos != start {
                continue;
            }
            for word in node.first..node.end {
                d.extend_if_competitive::<PRUNE>(start, word as usize, edit, out);
            }
        }
    }
}

// 长度差已固定为二。匹配相同字母时可贪心消费（往后跳过相同字母
// 不会使剩余匹配更难）。遇到不同字母才分支，校验最多一个真实邻键。
fn mixed_edit(keys: &[super::Press], start: usize, spelling: &str) -> Option<Edit> {
    fn align(keys: &[super::Press], start: usize, remaining: &[u8], edit: Edit) -> Option<Edit> {
        let Some((&b, tail)) = remaining.split_last() else {
            return (keys.len() == start && edit.missing == 2 && edit.count == 3).then_some(edit);
        };
        if b == b'\'' {
            return align(keys, start, tail, edit);
        }
        let pos = keys.len();
        if pos > start {
            let press = keys[pos - 1];
            if b == press.key {
                return align(&keys[..pos - 1], start, tail, edit);
            }
            if edit.count == edit.missing as usize && press.adjacent.contains(&b) {
                let dx = if press.adjacent[0] == b {
                    -(press.dx as f32)
                } else {
                    press.dx as f32
                };
                let next = edit.add(
                    (CENTER * (1. - dx / 9.)).clamp(0.15, 9.),
                    Change::Replace(pos - 1, b),
                );
                if let Some(found) = align(&keys[..pos - 1], start, tail, next) {
                    return Some(found);
                }
            }
        }
        if edit.missing < 2 {
            return align(keys, start, tail, edit.add(CENTER, Change::Insert(pos, b)));
        }
        None
    }
    align(keys, start, spelling.as_bytes(), Edit::default())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lattice::sentence::{Node, Press, Word};

    #[test]
    fn prior_pruning_preserves_every_competitive_missing_and_mixed_path() {
        // 使用真实前驱列，分别放入未占满和恰在胜者两侧的满束。
        // 还要覆盖前一词已用一次预算，此时漏键不再享受集中折扣。
        let mut kinds = [false; 3];
        let mut spent = false;
        for retain in [false, true] {
            let mut data = super::super::tests::index()
                .with_structural_edits()
                .with_missing_letters();
            data.retain = retain;
            let gaps = data.gaps.as_ref().unwrap();
            for left in ["", "wo", "wi", "woshishi"] {
                for raw in [
                    "m", "mi", "ming", "mingti", "migtia", "migti", "nngtin", "mingim", "minian",
                    "mingtia",
                ] {
                    let mut d = SentenceDecoder::new(&data);
                    for b in left.bytes().chain(raw.bytes()) {
                        assert!(d.push(b, None));
                    }
                    let mut reference = Column::default();
                    gaps.matches(&d, |g, start, block, bits, kind| {
                        kinds[kind as usize] = true;
                        g.offer::<false>(&d, &mut reference, start, block, bits, kind);
                    });
                    spent |= reference[3]
                        .iter()
                        .any(|path| usize::from(path.previous) >= super::super::WIDTH);
                    let max_left = d.window_max_left();
                    let mut empty = Column::default();
                    gaps.extend(&d, &max_left, &mut empty);
                    assert_eq!(empty, reference, "{left}{raw}");
                    for delta in [-0.05, 0., 0.05, 100.] {
                        let mut dest = Column::default();
                        for (slot, beam) in dest.iter_mut().zip(&reference) {
                            if let Some(top) = beam.first() {
                                let mut filler = d.columns[0][0][0];
                                filler.score = top.score + delta;
                                slot.resize(super::super::WIDTH, filler);
                            }
                        }
                        let mut full = dest.clone();
                        gaps.matches(&d, |g, start, block, bits, kind| {
                            g.offer::<false>(&d, &mut full, start, block, bits, kind)
                        });
                        gaps.extend(&d, &max_left, &mut dest);
                        assert_eq!(dest, full, "{left}{raw} {delta}");
                    }
                }
            }
        }
        assert_eq!(kinds, [true; 3]);
        assert!(spent);
    }

    #[test]
    fn two_and_three_gaps_agree_with_exhaustive_subsequences_across_slots_and_pages() {
        // 合成一组跨第二页的同长度拼写。覆盖连续漏键、首末漏键和重复字母。
        let mut data = super::super::tests::index();
        let mut nodes = Vec::new();
        let mut words = Vec::new();
        let mut plain = Vec::new();
        for i in 0u32..4113 {
            let mut letters = *b"aaaabba";
            for (pos, key) in letters[..4].iter_mut().enumerate() {
                *key += ((i >> (pos * 4)) & 15) as u8;
            }
            let mut pinyin = String::from_utf8(letters.to_vec()).unwrap();
            pinyin.insert(3, '\'');
            nodes.push(Node {
                first: i,
                end: i + 1,
                ..Default::default()
            });
            words.push(Word {
                text: "测试".into(),
                pinyin: pinyin.into(),
                prior: 0.,
            });
            plain.push(letters);
        }
        data.lex = Lexicon::build(nodes, words).unwrap();
        let gaps = GapIndex::new(&data.lex);
        let mut decoder = SentenceDecoder::new(&data);
        for sample in [0, 63, 64, 127, 128, 4095, 4096, 4112] {
            for removed in (0u8..128).filter(|bits| matches!(bits.count_ones(), 2 | 3)) {
                let raw: Vec<_> = plain[sample]
                    .iter()
                    .enumerate()
                    .filter(|(i, _)| removed & (1 << i) == 0)
                    .map(|(_, k)| *k)
                    .collect();
                decoder.keys = raw
                    .iter()
                    .map(|&key| Press {
                        key,
                        adjacent: super::super::neighbors(key),
                        dx: 0,
                    })
                    .collect();
                decoder.columns.resize_with(raw.len() + 1, Column::default);
                let mut actual = Vec::new();
                gaps.matches(&decoder, |_, start, block, mut bits, kind| {
                    let mixed = kind == Missing::Mixed;
                    assert!(!mixed);
                    assert_eq!(start, 0);
                    while bits != 0 {
                        actual.push(block * 64 + bits.trailing_zeros() as usize);
                        bits &= bits - 1;
                    }
                });
                let expected: Vec<_> = plain
                    .iter()
                    .enumerate()
                    .filter_map(|(id, spelling)| {
                        let mut keys = spelling.iter();
                        raw.iter().all(|k| keys.any(|b| b == k)).then_some(id)
                    })
                    .collect();
                assert!(actual.contains(&sample));
                assert_eq!(actual, expected, "slot={sample} gaps={removed:07b}");
            }
        }
        drop(decoder);
        data.structural = true;
        let mut decoder = SentenceDecoder::new(&data);
        // 独立穷举删除位置。邻键轮流落在前两键、内部和末尾，跨词块与页界。
        for (sample, skip) in [
            (63, 0b1000001),
            (64, 0b0100010),
            (4095, 0b0001100),
            (4096, 3),
        ] {
            let raw: Vec<_> = plain[sample]
                .iter()
                .enumerate()
                .filter_map(|(i, &b)| (skip & (1 << i) == 0).then_some(b))
                .collect();
            for changed in 0..raw.len() {
                let mut input = raw.clone();
                let [left, right] = super::super::neighbors(input[changed]);
                input[changed] = if left == b' ' { right } else { left };
                decoder.keys = input
                    .iter()
                    .map(|&key| Press {
                        key,
                        adjacent: super::super::neighbors(key),
                        dx: 0,
                    })
                    .collect();
                decoder
                    .columns
                    .resize_with(input.len() + 1, Column::default);
                let mut actual = vec![None; plain.len()];
                gaps.matches(&decoder, |_, start, block, mut bits, kind| {
                    let mixed = kind == Missing::Mixed;
                    assert_eq!(start, 0);
                    while bits != 0 {
                        let i = block * 64 + bits.trailing_zeros() as usize;
                        if mixed {
                            let word = data.lex.word(i);
                            assert!(mixed_edit(&decoder.keys, start, word.pinyin).is_some());
                        }
                        assert!(actual[i].replace(mixed).is_none());
                        bits &= bits - 1;
                    }
                });
                for (i, word) in plain.iter().enumerate() {
                    let expected = (0u8..128)
                        .filter(|bits| bits.count_ones() == 2)
                        .filter_map(|bits| {
                            let mut neighbor = false;
                            let kept = word
                                .iter()
                                .enumerate()
                                .filter(|(k, _)| bits & (1 << k) == 0);
                            for ((_, letter), press) in kept.zip(&decoder.keys) {
                                if *letter != press.key {
                                    if neighbor || !press.adjacent.contains(letter) {
                                        return None;
                                    }
                                    neighbor = true;
                                }
                            }
                            Some(neighbor)
                        })
                        .min();
                    assert_eq!(actual[i], expected, "slot={i}, raw={input:?}");
                }
            }
        }
    }

    #[test]
    fn five_letter_three_and_mixed_gaps_agree_with_exhaustive_subsequences() {
        let mut data = super::super::tests::index();
        data.structural = true;
        let samples = [
            *b"juede", *b"wenti", *b"kaish", *b"women", *b"zhege", *b"suoyi", *b"zenme", *b"xuyao",
            *b"ruguo", *b"dajia",
        ];
        let mut nodes = Vec::new();
        let mut words = Vec::new();
        for (i, letters) in samples.iter().enumerate() {
            let mut pinyin = String::from_utf8(letters.to_vec()).unwrap();
            pinyin.insert(3, '\'');
            nodes.push(Node {
                first: i as u32,
                end: (i + 1) as u32,
                ..Default::default()
            });
            words.push(Word {
                text: "双字".into(),
                pinyin: pinyin.into(),
                prior: 0.,
            });
        }
        data.lex = Lexicon::build(nodes, words).unwrap();
        let gaps = GapIndex::new(&data.lex);
        let mut decoder = SentenceDecoder::new(&data);
        for (idx, word) in samples.iter().enumerate() {
            for removed in (0u8..32).filter(|bits| bits.count_ones() == 3) {
                let raw: Vec<_> = word
                    .iter()
                    .enumerate()
                    .filter(|(i, _)| removed & (1 << i) == 0)
                    .map(|(_, &k)| k)
                    .collect();
                decoder.keys = raw
                    .iter()
                    .map(|&key| Press {
                        key,
                        adjacent: super::super::neighbors(key),
                        dx: 0,
                    })
                    .collect();
                decoder.columns.resize_with(raw.len() + 1, Column::default);
                let mut found = Vec::new();
                gaps.matches(&decoder, |_, start, block, mut bits, kind| {
                    if kind == Missing::Three {
                        assert_eq!(start, 0);
                        while bits != 0 {
                            found.push(block * 64 + bits.trailing_zeros() as usize);
                            bits &= bits - 1;
                        }
                    }
                });
                assert!(found.contains(&idx), "three-gap missed 5-letter word {idx}");
            }
            for removed in (0u8..32).filter(|bits| bits.count_ones() == 2) {
                let kept: Vec<_> = word
                    .iter()
                    .enumerate()
                    .filter(|(i, _)| removed & (1 << i) == 0)
                    .map(|(_, &k)| k)
                    .collect();
                for changed in 0..kept.len() {
                    let mut raw = kept.clone();
                    let [l, r] = super::super::neighbors(raw[changed]);
                    raw[changed] = if l == b' ' { r } else { l };
                    decoder.keys = raw
                        .iter()
                        .map(|&key| Press {
                            key,
                            adjacent: super::super::neighbors(key),
                            dx: 0,
                        })
                        .collect();
                    decoder.columns.resize_with(raw.len() + 1, Column::default);
                    let mut hits = vec![None; samples.len()];
                    gaps.matches(&decoder, |_, start, block, mut bits, kind| {
                        if matches!(kind, Missing::Two | Missing::Mixed) {
                            assert_eq!(start, 0);
                            while bits != 0 {
                                let i = block * 64 + bits.trailing_zeros() as usize;
                                hits[i] = Some(kind == Missing::Mixed);
                                bits &= bits - 1;
                            }
                        }
                    });
                    assert!(
                        hits[idx].is_some(),
                        "mixed/two-gap missed 5-letter word {idx} raw={raw:?}"
                    );
                }
            }
        }
    }

    #[test]
    fn four_letter_disyllabic_and_long_rime_single_syllable_gaps_agree_with_exhaustive() {
        let mut data = super::super::tests::index();
        data.structural = true;
        let disyllabic_4: [&[u8]; 6] = [b"dazi", b"keyi", b"yiqi", b"shil", b"jilu", b"ruhe"];
        let single_rimes: [&[u8]; 6] = [
            b"xiang", b"zhong", b"cheng", b"zhuang", b"chuang", b"shuang",
        ];
        let mut nodes = Vec::new();
        let mut words = Vec::new();
        for letters in disyllabic_4 {
            let idx = nodes.len() as u32;
            let mut pinyin = String::from_utf8(letters.to_vec()).unwrap();
            pinyin.insert(2, '\'');
            nodes.push(Node {
                first: idx,
                end: idx + 1,
                ..Default::default()
            });
            words.push(Word {
                text: "四母".into(),
                pinyin: pinyin.into(),
                prior: 0.,
            });
        }
        for letters in single_rimes {
            let idx = nodes.len() as u32;
            let pinyin = String::from_utf8(letters.to_vec()).unwrap();
            nodes.push(Node {
                first: idx,
                end: idx + 1,
                ..Default::default()
            });
            words.push(Word {
                text: "长韵".into(),
                pinyin: pinyin.into(),
                prior: 0.,
            });
        }
        data.lex = Lexicon::build(nodes, words).unwrap();
        let mut gaps = GapIndex::new(&data.lex);
        gaps.bind(&data.lex, None, 1.0);
        let mut decoder = SentenceDecoder::new(&data);

        for (idx, &word) in disyllabic_4.iter().enumerate() {
            for removed in (0u8..16).filter(|bits| bits.count_ones() == 3) {
                let raw: Vec<_> = word
                    .iter()
                    .enumerate()
                    .filter(|(i, _)| removed & (1 << i) == 0)
                    .map(|(_, &k)| k)
                    .collect();
                decoder.keys = raw
                    .iter()
                    .map(|&key| Press {
                        key,
                        adjacent: super::super::neighbors(key),
                        dx: 0,
                    })
                    .collect();
                decoder.columns.resize_with(raw.len() + 1, Column::default);
                let mut found = Vec::new();
                gaps.matches(&decoder, |_, start, block, mut bits, kind| {
                    if kind == Missing::Three {
                        assert_eq!(start, 0);
                        while bits != 0 {
                            found.push(block * 64 + bits.trailing_zeros() as usize);
                            bits &= bits - 1;
                        }
                    }
                });
                assert!(found.contains(&idx), "4-letter three-gap missed {idx}");
            }
            for removed in (0u8..16).filter(|bits| bits.count_ones() == 2) {
                let kept: Vec<_> = word
                    .iter()
                    .enumerate()
                    .filter(|(i, _)| removed & (1 << i) == 0)
                    .map(|(_, &k)| k)
                    .collect();
                for changed in 0..kept.len() {
                    let mut raw = kept.clone();
                    let [l, r] = super::super::neighbors(raw[changed]);
                    raw[changed] = if l == b' ' { r } else { l };
                    decoder.keys = raw
                        .iter()
                        .map(|&key| Press {
                            key,
                            adjacent: super::super::neighbors(key),
                            dx: 0,
                        })
                        .collect();
                    decoder.columns.resize_with(raw.len() + 1, Column::default);
                    let mut matched = false;
                    gaps.matches(&decoder, |g, start, block, mut bits, kind| {
                        if matches!(kind, Missing::Two | Missing::Mixed) && start == 0 {
                            while bits != 0 {
                                let slot = block * 64 + bits.trailing_zeros() as usize;
                                bits &= bits - 1;
                                if let Some(&id) = g.terminals.ids().get(slot) {
                                    if u32::from_le_bytes(id) as usize == idx {
                                        matched = true;
                                    }
                                }
                            }
                        }
                    });
                    assert!(matched, "4-letter mixed/two-gap missed {idx} raw={raw:?}");
                }
            }
        }

        for (offset, &word) in single_rimes.iter().enumerate() {
            let node_id = disyllabic_4.len() + offset;
            let max_drop = if word.len() >= 6 { 3 } else { 2 };
            for drop_count in 2..=max_drop {
                for removed in
                    (0u8..(1u8 << word.len())).filter(|b| b.count_ones() as usize == drop_count)
                {
                    let raw: Vec<_> = word
                        .iter()
                        .enumerate()
                        .filter(|(i, _)| removed & (1 << i) == 0)
                        .map(|(_, &k)| k)
                        .collect();
                    decoder.keys = raw
                        .iter()
                        .map(|&key| Press {
                            key,
                            adjacent: super::super::neighbors(key),
                            dx: 0,
                        })
                        .collect();
                    decoder.columns.resize_with(raw.len() + 1, Column::default);
                    let mut matched = false;
                    gaps.matches(&decoder, |g, start, block, mut bits, _| {
                        if start == 0 {
                            while bits != 0 {
                                let slot = block * 64 + bits.trailing_zeros() as usize;
                                bits &= bits - 1;
                                if let Some(&id) = g.terminals.ids().get(slot) {
                                    if u32::from_le_bytes(id) as usize == node_id {
                                        matched = true;
                                    }
                                }
                            }
                        }
                    });
                    assert!(
                        matched,
                        "single-syllable long-rime gap missed word={:?} raw={:?}",
                        std::str::from_utf8(word),
                        raw
                    );
                }
            }
        }
    }
}
