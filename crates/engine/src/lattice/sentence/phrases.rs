//! 只读的字序与句界统计。按完整键精确比较，同一散列桶内的词不能互相借分。
//! 所有分数已在构建时平滑并量化。输入时只增加末字引入的 1–4 字窗口。
mod distill;
pub(super) mod focus;
mod fusion;
mod recall;

use super::{
    asset::{decode_hex_32, open_verified_mmap},
    SentenceDecoder, SentenceIndex, MAX_EDITS, WIDTH,
};
use memmap2::Mmap;
use std::cell::OnceCell;
use std::io;
use std::path::Path;
use std::sync::Arc;

const DIGEST: [u8; 32] =
    decode_hex_32(b"a7bf9e0615a0686264608e4922e1b188f304d8b85d302d2c32fbfa1ff8438df0");
const ENDINGS: usize = 8_332_016;
const SIZE: usize = 8_393_488;
const SINGLE: usize = 8;
const BUCKET: usize = SINGLE + 4 * 0x5201;
const RECORD: usize = BUCKET + 4 * 65537;

// 即时学生和后台整句补查共享同一套指代判断。
pub(super) fn pronoun_code(ch: char) -> u8 {
    match ch {
        '他' => 1,
        '她' => 2,
        '它' => 3,
        _ => 0,
    }
}

pub(super) fn is_pronoun(unit: u16) -> bool {
    char::from_u32(unit.into()).is_some_and(|c| pronoun_code(c) != 0)
}

#[derive(Clone)]
pub(super) struct Table {
    data: Arc<Mmap>,
    pub(super) sounds: bool,
    pub(super) hanzi: bool,
}

impl SentenceIndex {
    /// 供多核并发启动预热只读字序表摘要与映射缓存，调用方保持返回值存活至挂载完成即可直接复用。
    pub fn prewarm_phrases(path: &Path) -> Option<Arc<Mmap>> {
        open_verified_mmap(path, SIZE, &DIGEST, "字序表版本或摘要不匹配").ok()
    }

    /// 可选统计表只绑定到一个词图快照，文件缺失或不匹配时由调用者回退。
    pub fn with_phrases(mut self, path: &Path, sounds: bool, hanzi: bool) -> io::Result<Self> {
        let data = open_verified_mmap(path, SIZE, &DIGEST, "字序表版本或摘要不匹配")?;
        self.phrases = Some(Table {
            data,
            sounds,
            hanzi,
        });
        Ok(self)
    }
}

// 只遍历覆盖变字的 1–4 字窗口。增量词频差和移动端精排共用同一套字界。
struct Difference {
    left: [u16; super::MAX_SENTENCE_CHARS],
    right: [u16; super::MAX_SENTENCE_CHARS],
    len: usize,
    changed: u64,
}

impl Difference {
    fn new(head: &str, other: &str, limit: u32) -> Option<Self> {
        if head.len() != other.len() || head.len() > super::MAX_SENTENCE_BYTES {
            return None;
        }
        let len = head.len() / 3;
        let mut left = [0u16; super::MAX_SENTENCE_CHARS];
        let mut right = left;
        let mut changed = 0u64;
        for (i, (x, y)) in head.chars().zip(other.chars()).enumerate() {
            if !('一'..='\u{9fff}').contains(&x) || !('一'..='\u{9fff}').contains(&y) || i >= len
            {
                return None;
            }
            left[i] = x as u16;
            right[i] = y as u16;
            if x != y {
                changed |= 1u64 << i;
            }
        }
        if changed == 0 || changed.count_ones() > limit {
            return None;
        }
        Some(Self {
            left,
            right,
            len,
            changed,
        })
    }

    fn visit(&self, table: &Table, mut add: impl FnMut(usize, usize, [u32; 2])) {
        let changed = self.changed;
        let mut starts = changed | (changed >> 1) | (changed >> 2) | (changed >> 3);
        while starts != 0 {
            let i = starts.trailing_zeros() as usize;
            starts &= starts - 1;
            let (mut a, mut b) = (0, 0);
            for j in i..self.len.min(i + 4) {
                a |= u64::from(self.left[j] - 0x4dff) << (15 * (j - i));
                b |= u64::from(self.right[j] - 0x4dff) << (15 * (j - i));
                if a != b {
                    add(i, j, [table.get(a), table.get(b)]);
                }
            }
        }
    }
}

impl Table {
    /// 后台排序提示来自相同的训练集，6 个单键和 4 个双键。零填充，不作为音节。
    pub(super) fn endings(&self, tail: &[u8]) -> Option<&[u8; 14]> {
        let last = tail.get(tail.len().checked_sub(3)?..)?;
        if !last.iter().all(u8::is_ascii_lowercase) {
            return None;
        }
        let row = last.iter().fold(0, |n, c| n * 26 + usize::from(*c - b'a'));
        let at = ENDINGS + 2 * row;
        let slot = u16::from_le_bytes(self.data[at..at + 2].try_into().ok()?);
        let start = ENDINGS + 2 * 26usize.pow(3) + 14 * usize::from(slot);
        self.data.get(start..start + 14)?.try_into().ok()
    }

    #[inline]
    fn narrow(&self, at: usize) -> u32 {
        u32::from_le_bytes(self.data[at..at + 4].try_into().unwrap())
    }
    #[inline]
    fn get(&self, key: u64) -> u32 {
        if key < 32768 {
            return self.narrow(SINGLE + 4 * key as usize);
        }
        // 60 位内乘奇数是双射。高 16 位选桶，剩余 44 位和 20 位分数共用一个记录。
        let p = key.wrapping_mul(0x9e3779b97f4a7c15) & ((1 << 60) - 1);
        let bucket = BUCKET + 4 * (p >> 44) as usize;
        let mut lo = self.narrow(bucket) as usize;
        let mut hi = self.narrow(bucket + 4) as usize;
        let seek = p << 20 >> 20;
        while lo < hi {
            let i = (lo + hi) / 2;
            let start = RECORD + 8 * i;
            let x = u64::from_le_bytes(self.data[start..start + 8].try_into().unwrap());
            match (x >> 20).cmp(&seek) {
                std::cmp::Ordering::Less => lo = i + 1,
                std::cmp::Ordering::Equal => return x as u32,
                std::cmp::Ordering::Greater => hi = i,
            }
        }
        0
    }
}

#[derive(Clone, Copy, Default)]
pub(super) struct State {
    tail: u64,
    interior: i32,
    last: i16,
    count: u8,
    isolated: bool,
}

impl State {
    #[inline]
    fn push(&mut self, table: &Table, c: char) {
        if self.count == u8::MAX || !('一'..='\u{9fff}').contains(&c) {
            self.count = u8::MAX;
            return;
        }
        self.tail = (self.tail >> 15) | ((c as u64 - 0x4dff) << 45);
        self.count += 1;
        self.last = 0;
        for n in 1..=self.count.min(4) {
            let packed = table.get(self.tail >> ((4 - n) * 15));
            self.interior += i32::from((packed >> 12) as i8);
            // 首尾两项量化单位为 1/4，换算成同一 1/8 单位。旧句尾不能重复累计。
            if n == self.count {
                self.interior += i32::from(((packed >> 4) as i8) >> 2) * 2;
            }
            self.last += i16::from(((packed << 2) as i8) >> 2) * 2;
        }
    }
    fn total(&self) -> Option<f32> {
        if self.count == u8::MAX {
            return None;
        }
        Some((self.interior + i32::from(self.last)) as f32 / 8.)
    }
}
fn isolated(sound: &str) -> bool {
    matches!(sound, "m" | "n" | "ng" | "hm" | "hng" | "a" | "e" | "o")
}

pub(super) type Column = [OnceCell<State>; WIDTH * (MAX_EDITS + 1)];
impl SentenceDecoder<'_> {
    fn phrase_state(&self, table: &Table, end: usize, slot: usize) -> State {
        if end == 0 {
            return State::default();
        }
        *self.phrase_cache[end - 1][slot].get_or_init(|| {
            let path = &self.columns[end][slot / WIDTH][slot % WIDTH];
            let mut state =
                self.phrase_state(table, usize::from(path.start), usize::from(path.previous));
            let word = self.index.lex.word(path.word);
            state.isolated |= isolated(word.pinyin);
            for c in word.text.chars() {
                state.push(table, c)
            }
            state
        })
    }
    // 纠错前后仍有合法切分，单靠常见词的高频不应改写原音。保留两种可核对的例外。
    // 1. 同词跨音节的连续偏移，词级后文和独立的局部字序均强烈支持。
    // 2. 重按等造成的额外孤立音节，纠错后少切了字且搭配优势足够大。
    pub(super) fn supports_revision(
        &self,
        table: &Table,
        end: usize,
        slot: usize,
        lead: f32,
        path: &super::PathEnd,
    ) -> bool {
        let original = self.phrase_state(table, end, 0);
        let next = self.phrase_state(table, end, slot);
        let (Some(a), Some(b)) = (original.total(), next.total()) else {
            return false;
        };
        let context = b - a;
        let limit = super::CENTER;
        if path.concentrated
            && path.adjustment >= 0.90 * limit
            && lead > 1.
            && context > 3. * limit
            && self.touches_two_syllables(path)
        {
            return true;
        }
        let non_intact = original.isolated && !self.intact_reading(end);
        let isolated_floor = if non_intact { 0.72 * limit } else { limit };
        let inserts = if non_intact && !next.isolated {
            self.insert_only_allowance(path)
        } else {
            0
        };
        let allowed_count = next.count < original.count
            || (inserts > 0 && next.count <= original.count.saturating_add(inserts));
        if original.isolated
            && !next.isolated
            && allowed_count
            && lead > isolated_floor
            && context > limit
            && lead + 0.2 * context > if non_intact { 2.4 * limit } else { 3. * limit }
            && (next.count < original.count
                && self.interior_fragment(end, &self.columns[end][0][0])
                || inserts > 0)
        {
            return true;
        }
        original.isolated
            && allowed_count
            && lead > isolated_floor
            && context > 0.
            && lead + 0.2 * context > 2. * limit
            && (self.repeated_twice(path) || non_intact)
    }

    /// 漏键补回音节时字数不会比原串孤立鼻音误切更少，仅在非完整原拼下按实际补键数放行。
    fn insert_only_allowance<'b>(&'b self, mut path: &'b super::PathEnd) -> u8 {
        let mut inserts = 0u8;
        loop {
            for change in path.changes.iter().flatten() {
                match change {
                    super::Change::Insert(..) => inserts = inserts.saturating_add(1),
                    super::Change::Skip(..) => return 0,
                    _ => {}
                }
            }
            if path.start == 0 {
                return inserts;
            }
            path = self.previous(path);
        }
    }

    // 句首/句尾的语气词、反复的“嗯嗯”常为本意。只放宽句中多切出单音、
    // 且主路与双向字序同时强烈支持缩短的情形。孤立鼻音仍须排除完整异切。
    fn interior_fragment<'b>(&'b self, end: usize, mut p: &'b super::PathEnd) -> bool {
        let mut nasal = 0;
        let mut fragment = false;
        let mut last = true;
        loop {
            let sound = self.index.lex.word(p.word).pinyin;
            if isolated(sound) {
                if last || p.start == 0 {
                    return false;
                }
                fragment = true;
                nasal += u8::from(!matches!(sound, "a" | "e" | "o"));
            }
            if p.start == 0 {
                break;
            }
            last = false;
            p = self.previous(p);
        }
        fragment && (nasal == 0 || (nasal == 1 && !self.intact_reading(end)))
    }

    // 集中落在同一词内且跨越至少两个音节的替换或漏键，避免把单音节合法词换为高频词。
    pub(super) fn touches_two_syllables<'b>(&'b self, mut path: &'b super::PathEnd) -> bool {
        while path.unchanged() && path.start > 0 {
            path = self.previous(path);
        }
        if !(path.cluster() || path.missing_cluster()) {
            return false;
        }
        let pinyin = self.index.lex.word(path.word).pinyin;
        let target_letters = pinyin.bytes().filter(|&b| b != b'\'').count();
        let mut count = 0usize;
        let mut inserts = 0usize;
        let mut changes = [super::Change::Skip(0u8); super::MAX_EDITS];
        for c in path.changes.into_iter().flatten() {
            if matches!(c, super::Change::Insert(..)) {
                inserts += 1;
            }
            changes[count] = c;
            count += 1;
        }
        if target_letters < inserts {
            return false;
        }
        let start = usize::from(path.start);
        let mut raw_pos = start + (target_letters - inserts);
        if raw_pos > self.keys.len() {
            return false;
        }
        let mut idx = 0;
        let mut syllable = 0u32;
        let mut touched_mask = 0u64;
        for b in pinyin.bytes().rev() {
            if b == b'\'' {
                syllable = (syllable + 1).min(63);
                continue;
            }
            if idx < count {
                match changes[idx] {
                    super::Change::Insert(pos, ch) if usize::from(pos) == raw_pos && ch == b => {
                        touched_mask |= 1u64 << syllable;
                        idx += 1;
                        continue;
                    }
                    super::Change::Replace(pos, ch)
                        if usize::from(pos) + 1 == raw_pos && ch == b =>
                    {
                        touched_mask |= 1u64 << syllable;
                        idx += 1;
                        raw_pos -= 1;
                        continue;
                    }
                    _ => {}
                }
            }
            if raw_pos <= start {
                return false;
            }
            raw_pos -= 1;
        }
        idx == count && raw_pos == start && touched_mask.count_ones() >= 2
    }

    fn repeated_twice<'b>(&'b self, mut path: &'b super::PathEnd) -> bool {
        let mut repeats = 0;
        loop {
            for change in path.changes.iter().flatten() {
                if let super::Change::Skip(pos) = *change {
                    let i = usize::from(pos);
                    if i > 0 && self.keys[i - 1].key == self.keys[i].key {
                        repeats += 1;
                        if repeats >= 2 {
                            return true;
                        }
                    }
                }
            }
            if path.start == 0 {
                return false;
            }
            path = self.previous(path);
        }
    }

    // 低频完整音节可能不在紧凑词图里。只有改动能消除额外孤立音时，
    // 再按音节表检查原串，不以词频替代合法性。这里允许单独成音的元音。
    pub(super) fn intact_reading(&self, end: usize) -> bool {
        use crate::pinyin::syllables::{intact_piece, MAX_SYLLABLE_LENGTH};
        let mut raw = [0u8; super::MAX_KEYS];
        for (out, p) in raw.iter_mut().zip(self.keys.iter().take(end)) {
            *out = p.key;
        }
        let mut valid = [false; super::MAX_KEYS + 1];
        valid[0] = true;
        for i in 1..=end {
            valid[i] = (i.saturating_sub(MAX_SYLLABLE_LENGTH)..i).any(|j| {
                valid[j]
                    && intact_piece(&raw[j..i])
                        .is_some_and(|s| !matches!(s, "n" | "m" | "ng" | "hm" | "hng"))
            });
        }
        valid[end]
    }

    // 只比较已入束、没有可信原拼和明显偏触的近分读音。每档最多两条。
    // 不生成新候选，字序缓存按列复用。差距不够就保留原先的判断。
    pub(super) fn review_alignment(&self, table: &Table, end: usize, slot: usize) -> Option<usize> {
        let column = &self.columns[end];
        let incumbent = &column[slot / WIDTH][slot % WIDTH];
        let floor = incumbent.score + incumbent.adjustment - 8.;
        let mut best = None;
        let mut winner = None;
        for (edits, beam) in column.iter().enumerate().skip(1) {
            for (j, p) in beam.iter().take(2).enumerate() {
                let id = edits * WIDTH + j;
                if id == slot || p.score + p.adjustment < floor {
                    continue;
                }
                let threshold = match best {
                    Some(value) => value,
                    None => self.alignment_score(table, end, slot)? + 2.,
                };
                let value = self.alignment_score(table, end, id)?;
                if value > threshold {
                    best = Some(value);
                    winner = Some(id);
                } else {
                    best = Some(threshold);
                }
            }
        }
        Some(winner.unwrap_or(slot))
    }

    fn alignment_score(&self, table: &Table, end: usize, slot: usize) -> Option<f32> {
        use super::Change;
        let edits = slot / WIDTH;
        let mut p = &self.columns[end][edits][slot % WIDTH];
        let state = self.phrase_state(table, end, slot);
        let prior = p.score + p.adjustment;
        let mut rest = edits;
        let mut touched = 0;
        let mut missing = 0;
        let mut extra = 0;
        let mut nonrepeat = 0;
        let mut swaps = 0;
        let mut mixed = 0;
        loop {
            if !p.unchanged() {
                let mut kinds = 0u8;
                for change in p.changes.iter().flatten() {
                    rest -= 1;
                    match *change {
                        Change::Insert(..) => {
                            kinds |= 1;
                            missing += 1;
                        }
                        Change::Replace(..) => kinds |= 2,
                        Change::Swap(_) => {
                            kinds |= 4;
                            swaps += 1;
                        }
                        Change::Skip(at) => {
                            kinds |= 8;
                            extra += 1;
                            let i = at as usize;
                            let key = self.keys[i].key;
                            if !(i > 0 && self.keys[i - 1].key == key
                                || i + 1 < end && self.keys[i + 1].key == key)
                            {
                                nonrepeat += 1;
                            }
                        }
                    }
                }
                touched += 1;
                mixed += usize::from(kinds.count_ones() > 1);
            }
            if rest == 0 || p.start == 0 {
                break;
            }
            p = self.previous(p);
        }
        // 以词图分为单位。独立的一、二、三错回放联合校准，避免只见多错时
        // 把一次重按解释成两三次修改。错键总数相同还要区分涉及几个词。
        let pattern = match (edits, touched) {
            (1, 1) => 0.,
            (2, 1) => -0.64,
            (2, 2) => -2.69,
            (3, 1) => -0.78,
            (3, 2) => -4.42,
            (3, 3) => -1.64,
            _ => return None,
        };
        let gap = match missing {
            2 => -1.73,
            3 => -0.86,
            _ => 0.,
        };
        let bias = pattern - 1.09 * nonrepeat as f32 - 1.61 * mixed as f32 - 0.58 * extra as f32
            + 0.12 * swaps as f32
            - 0.08 * missing as f32
            + gap;
        Some(prior + 0.2 * state.total()? - 0.43 * f32::from(state.count) + bias)
    }

    pub(super) fn phrase_score(&self, table: &Table, end: usize, slot: usize) -> Option<f32> {
        self.phrase_state(table, end, slot).total()
    }
}

impl Table {
    // 同音竞争通常只相差一两个字。只访问覆盖变动位置的窗口，
    // 其余项完全相同。句首窗口和句尾窗口分别加一次边界分。
    fn delta(&self, head: &str, other: &str) -> Option<f32> {
        self.delta_up_to(head, other, 3)
    }

    pub(super) fn delta_up_to(&self, head: &str, other: &str, max_changed: u32) -> Option<f32> {
        let pair = Difference::new(head, other, max_changed)?;
        let mut delta = 0i32;
        pair.visit(self, |i, j, [a, b]| {
            let score = |w: u32| {
                let mut v = i32::from((w >> 12) as i8);
                if i == 0 {
                    v += i32::from(((w >> 4) as i8) >> 2) * 2;
                }
                if j + 1 == pair.len {
                    v += i32::from(((w << 2) as i8) >> 2) * 2;
                }
                v
            };
            delta += score(b) - score(a);
        });
        Some(delta as f32 / 8.)
    }

    #[cfg(test)]
    fn text_score(&self, text: &str) -> Option<f32> {
        let mut a = State::default();
        for c in text.chars() {
            a.push(self, c)
        }
        a.total()
    }

    // 只在同一音节序列内修正局部同音歧义。字数、精确匹配和屏蔽词照旧。
    pub(super) fn choose(
        &self,
        index: &SentenceIndex,
        p: &super::Prediction,
        rows: &mut [crate::types::WordItem],
    ) {
        if rows.len() < 2 || !(12..=super::MAX_SENTENCE_BYTES).contains(&p.text.len()) {
            return;
        }
        let valid = |r: &crate::types::WordItem| {
            r.sentence_association
                && r.canonical_pinyin.as_str() == p.pinyin
                && r.corrected_from.is_empty()
                && !r.fuzzy
                && r.fixed_position == 0
                && r.word.len() == p.text.len()
        };
        let head = &rows[0];
        if !valid(head)
            || index.keep_compact(p, &head.word, &head.canonical_pinyin, &head.sentence_words)
        {
            return;
        }
        let mut winner = 0;
        let mut margin = 0.5;
        for (i, r) in rows.iter().enumerate().skip(1).take(5) {
            if !valid(r) {
                continue;
            }
            let Some(context) = self.delta(&head.word, &r.word) else {
                continue;
            };
            let gain = (r.weight as f32 - head.weight as f32) / 1000. + 0.25 * context;
            if gain > margin && !index.store.excludes_sentence(&r.sentence_words, &r.word) {
                margin = gain;
                winner = i;
            }
        }
        rows.swap(0, winner);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lattice::sentence::{tests::index, SentenceSession};
    use std::fs::File;

    #[test]
    fn foreign_or_short_statistics_cannot_activate_the_table() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("sentence.local");
        let file = File::create(&path).unwrap();
        for n in [5, SIZE, SIZE + 1] {
            file.set_len(n as u64).unwrap();
            assert!(matches!(index().with_phrases(&path, true, true),
                Err(e) if e.kind() == io::ErrorKind::InvalidData));
        }
    }

    #[test]
    #[ignore = "需要 FROST_DIR 下由公开训练集编译的 sentence.local"]
    fn incremental_windows_equal_complete_scores_at_both_edges_and_after_edits() {
        let path = std::path::PathBuf::from(std::env::var_os("FROST_DIR").unwrap());
        let data = index()
            .with_phrases(&path.join("sentence.local"), true, true)
            .unwrap();
        let t = data.phrases.as_ref().unwrap();
        assert!(t.endings(b"an").is_none());
        assert!(t.endings(b"Aia").is_none());
        assert_eq!(&t.endings(b"woshinungyianl").unwrap()[6..8], b"ai");
        for a in b'a'..=b'z' {
            for b in b'a'..=b'z' {
                for c in b'a'..=b'z' {
                    let row = t.endings(&[a, b, c]).unwrap();
                    assert!(row.iter().all(|&v| v.is_ascii_lowercase() || v == 0));
                    assert!(row[6..]
                        .as_chunks::<2>()
                        .0
                        .iter()
                        .all(|k| (k[0] == 0) == (k[1] == 0)));
                }
            }
        }
        assert_eq!(t.text_score("在a明天"), None);
        assert_eq!(t.delta("明天来", "明天a"), None);
        assert_eq!(t.delta("明天来", "明天。"), None);
        assert_eq!(t.delta("我明天来", "大后日去"), None);
        assert_eq!(t.delta("明天来", "明天来"), None);
        let alphabet = "昨天下午加班到很晚我打算明天和我的朋友到附近吃火锅然后一起散步到天黑再回家";
        let mut any = false;
        for n in 1..=32 {
            let text: String = alphabet.chars().take(n).collect();
            for i in 0..n {
                for positions in [vec![i], vec![i, (i + 1) % n], vec![i, n / 2, n - 1]] {
                    let other: String = text
                        .chars()
                        .enumerate()
                        .map(|(j, c)| {
                            if positions.contains(&j) && c != '是' {
                                '是'
                            } else {
                                c
                            }
                        })
                        .collect();
                    let diff = t.text_score(&other).unwrap() - t.text_score(&text).unwrap();
                    assert_eq!(t.delta(&text, &other), Some(diff), "{text} -> {other}");
                    any |= diff != 0.;
                }
            }
        }
        assert!(any);
        let mut session = SentenceSession::new(&data);
        for suffix in ["mingtianlai", "shilai", "mingtian", "shishi", "lai"] {
            session.truncate_buffered(2);
            if session.raw().is_empty() {
                for b in b"wo" {
                    assert!(session.push(*b, None));
                }
            }
            for b in suffix.bytes() {
                assert!(session.push(b, None));
            }
            let d = &session.decoder;
            let end = d.keys.len();
            assert_eq!(d.phrase_cache.len(), end);
            let predicted = d.phrase_score(t, end, 0);
            let mut text = String::new();
            let mut s = &d.columns[end][0][0];
            loop {
                text.insert_str(0, data.lex.word(s.word).text);
                if s.start == 0 {
                    break;
                }
                s = d.previous(s);
            }
            assert_eq!(predicted, t.text_score(&text));
            assert!(session.decoder.pop());
            assert_eq!(session.decoder.phrase_cache.len(), end - 1);
        }
        session.clear();
        assert!(session.decoder.phrase_cache.is_empty());
    }
}
