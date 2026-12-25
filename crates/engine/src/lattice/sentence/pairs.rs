//! 构建时把主词图可用的正二元分按两端词编号排好。大小写、同形异音、
//! 未命中及重复项均沿用原表的查分。端侧只映射分桶行，不建立散列表。
use super::{
    image::{Block, Lexicon, Reader},
    NgramTable, SENTENCE_START,
};

const DOMAIN: usize = 1 << 16;
const PER_BUCKET: usize = 6;
// 编译机也限制极端稠密表的空间，超过预算时整张表走原查分。
const MAX_EDGES: usize = 1 << 22;

pub(super) struct Pairs {
    rows: Block,
    buckets: Block,
    bos: Block,
    upper: Block,
    edges: Block,
}

fn bucket(word: usize, count: usize) -> usize {
    word * count / DOMAIN
}

fn at(b: &Block, i: usize) -> usize {
    u32::from_le_bytes(b.ids()[i]) as usize
}

fn packed(values: Vec<u32>) -> Block {
    Block::Built(values.into_iter().flat_map(u32::to_le_bytes).collect())
}

fn successor(entry: &[u8; 8]) -> usize {
    u32::from_le_bytes(entry[..4].try_into().unwrap()) as usize
}

fn weight(entry: &[u8; 8]) -> f32 {
    f32::from_le_bytes(entry[4..].try_into().unwrap())
}

impl Pairs {
    pub(super) fn build(lex: &Lexicon, model: &NgramTable) -> Option<Self> {
        let n = lex.words();
        // 更大词库依然可用，保留原始只读查表，避免构建量随词库无界增长。
        if n == 0 || n > DOMAIN || model.max_positive_score() == 0. {
            return None;
        }
        let words: Vec<_> = (0..n).map(|i| lex.word(i).text).collect();
        let bos = packed(
            words
                .iter()
                .map(|w| model.bigram(SENTENCE_START, w).max(0.).to_bits())
                .collect(),
        );
        let mut rows = Vec::with_capacity(n + 1);
        let mut buckets = Vec::new();
        let mut edges = Vec::new();
        let mut upper = vec![0u32; n];
        // 仅主机编译器调用。按起点顺序合并各段，输出与线程数无关。
        let parts = std::thread::available_parallelism()
            .map_or(1, usize::from)
            .min(6);
        let remaining = std::sync::atomic::AtomicUsize::new(MAX_EDGES);
        let blocks = std::thread::scope(|scope| {
            let words = &words;
            let remaining = &remaining;
            words
                .chunks(n.div_ceil(parts))
                .map(|section| {
                    scope.spawn(move || {
                        let mut rows = Vec::with_capacity(section.len());
                        for left in section {
                            let mut row = Vec::new();
                            if let Some(prefix) = model.bigram_prefix(left) {
                                for (i, right) in words.iter().enumerate() {
                                    let value =
                                        model.score(prefix.key(right).expect("词图中的词不能为空"));
                                    if value > 0. {
                                        row.push((i as u32, value.to_bits()));
                                    }
                                }
                            }
                            use std::sync::atomic::Ordering;
                            let mut current = remaining.load(Ordering::Relaxed);
                            loop {
                                let next = current.checked_sub(row.len())?;
                                match remaining.compare_exchange_weak(
                                    current,
                                    next,
                                    Ordering::Relaxed,
                                    Ordering::Relaxed,
                                ) {
                                    Ok(_) => break,
                                    Err(observed) => current = observed,
                                }
                            }
                            rows.push(row);
                        }
                        Some(rows)
                    })
                })
                .collect::<Vec<_>>()
                .into_iter()
                .map(|t| t.join().unwrap_or_else(|e| std::panic::resume_unwind(e)))
                .collect::<Option<Vec<_>>>()
        })?;
        for row in blocks.into_iter().flatten() {
            rows.push(u32::try_from(buckets.len()).ok()?);
            let count = row.len().div_ceil(PER_BUCKET);
            let mut next = 0;
            for (right, value) in row {
                let word = right as usize;
                while next <= bucket(word, count) {
                    buckets.push(u32::try_from(edges.len() / 2).ok()?);
                    next += 1;
                }
                upper[word] = upper[word].max(value);
                edges.extend([right, value]);
            }
            while next < count {
                buckets.push(u32::try_from(edges.len() / 2).ok()?);
                next += 1;
            }
        }
        rows.push(u32::try_from(buckets.len()).ok()?);
        buckets.push(u32::try_from(edges.len() / 2).ok()?);
        Some(Self {
            rows: packed(rows),
            buckets: packed(buckets),
            bos,
            upper: packed(upper),
            edges: packed(edges),
        })
    }

    pub(super) fn blocks(&self) -> [&Block; 5] {
        [
            &self.rows,
            &self.buckets,
            &self.bos,
            &self.upper,
            &self.edges,
        ]
    }

    pub(super) fn read_unvalidated(reader: &mut Reader) -> Option<Self> {
        Some(Self {
            rows: reader.next(4)?,
            buckets: reader.next(4)?,
            bos: reader.next(4)?,
            upper: reader.next(4)?,
            edges: reader.next(8)?,
        })
    }

    pub(super) fn validate_mapped(&self, n: usize, max: f32) -> Option<()> {
        let edges_len = self.edges.words().len();
        if n > DOMAIN
            || edges_len > MAX_EDGES
            || self.rows.ids().len() != n + 1
            || self.bos.ids().len() != n
            || self.upper.ids().len() != n
            || self.buckets.ids().is_empty()
            || at(&self.rows, 0) != 0
            || at(&self.buckets, 0) != 0
        {
            return None;
        }
        let slots = self.buckets.ids().len() - 1;
        if at(&self.rows, n) != slots || at(&self.buckets, slots) != edges_len {
            return None;
        }
        for b in [&self.bos, &self.upper] {
            if b.ids()
                .iter()
                .any(|x| !(0.0..=max).contains(&f32::from_le_bytes(*x)))
            {
                return None;
            }
        }
        let max_buckets = n.div_ceil(PER_BUCKET);
        for pair in self.rows.ids().windows(2) {
            let lo = u32::from_le_bytes(pair[0]) as usize;
            let hi = u32::from_le_bytes(pair[1]) as usize;
            if hi < lo || hi > slots || hi - lo > max_buckets {
                return None;
            }
        }
        for pair in self.buckets.ids().windows(2) {
            let lo = u32::from_le_bytes(pair[0]) as usize;
            let hi = u32::from_le_bytes(pair[1]) as usize;
            if hi < lo || hi > edges_len {
                return None;
            }
        }
        for entry in self.edges.words() {
            if successor(entry) >= n || !(0.0..=max).contains(&weight(entry)) {
                return None;
            }
        }
        Some(())
    }

    #[cfg(test)]
    fn validate(&self, n: usize, max: f32) -> Option<()> {
        if n > DOMAIN
            || self.edges.words().len() > MAX_EDGES
            || self.rows.ids().len() != n + 1
            || self.bos.ids().len() != n
            || self.upper.ids().len() != n
            || self.buckets.ids().is_empty()
            || at(&self.rows, 0) != 0
            || at(&self.buckets, 0) != 0
        {
            return None;
        }
        let slots = self.buckets.ids().len() - 1;
        if at(&self.rows, n) != slots || at(&self.buckets, slots) != self.edges.words().len() {
            return None;
        }
        for b in [&self.bos, &self.upper] {
            if b.ids()
                .iter()
                .any(|x| !(0.0..=max).contains(&f32::from_le_bytes(*x)))
            {
                return None;
            }
        }
        for i in 0..n {
            let lo = at(&self.rows, i);
            let hi = at(&self.rows, i + 1);
            let count = hi.checked_sub(lo)?;
            if hi > slots || count > n.div_ceil(PER_BUCKET) {
                return None;
            }
            let mut previous = None;
            for b in lo..hi {
                let range = at(&self.buckets, b)..at(&self.buckets, b + 1);
                for entry in self.edges.words().get(range)? {
                    let right = successor(entry);
                    if right >= n
                        || bucket(right, count) != b - lo
                        || previous.is_some_and(|last| last >= right)
                        || !(0.0..=self.bound(1, right)).contains(&weight(entry))
                    {
                        return None;
                    }
                    previous = Some(right);
                }
            }
        }
        Some(())
    }

    #[inline]
    pub(super) fn bound(&self, start: usize, right: usize) -> f32 {
        let data = if start == 0 { &self.bos } else { &self.upper };
        f32::from_le_bytes(data.ids()[right])
    }

    #[inline]
    pub(super) fn score(&self, left: usize, right: usize) -> f32 {
        if left == usize::MAX {
            return self.bound(0, right);
        }
        let lo = at(&self.rows, left);
        let count = at(&self.rows, left + 1) - lo;
        if count == 0 {
            return 0.;
        }
        let i = lo + bucket(right, count);
        let range = at(&self.buckets, i)..at(&self.buckets, i + 1);
        for entry in &self.edges.words()[range] {
            if successor(entry) == right {
                return weight(entry);
            }
        }
        0.
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lattice::ngram::tests::pair_table;
    use crate::lattice::sentence::{tests::index, SentenceIndex};
    use std::path::PathBuf;

    fn exact_rows(lex: &Lexicon, model: &NgramTable, pairs: &Pairs) {
        let n = lex.words();
        let mut maxima = vec![0f32; n];
        for right in 0..n {
            let text = lex.word(right).text;
            let expected = model.bigram(SENTENCE_START, text).max(0.);
            assert_eq!(pairs.score(usize::MAX, right), expected);
            assert_eq!(pairs.bound(0, right), expected);
            if n <= 100 {
                for left in 0..n {
                    let expected = model.bigram(lex.word(left).text, text).max(0.);
                    assert_eq!(pairs.score(left, right), expected);
                }
            }
        }
        for left in 0..n {
            let start = at(&pairs.buckets, at(&pairs.rows, left));
            let end = at(&pairs.buckets, at(&pairs.rows, left + 1));
            let before = lex.word(left).text;
            for entry in &pairs.edges.words()[start..end] {
                let right = successor(entry);
                assert_eq!(weight(entry), model.bigram(before, lex.word(right).text));
                assert_eq!(pairs.score(left, right), weight(entry));
                maxima[right] = maxima[right].max(weight(entry));
            }
            for k in 1..=12 {
                let right = (left * 31 + k * 1129) % n;
                assert_eq!(
                    pairs.score(left, right),
                    model.bigram(before, lex.word(right).text).max(0.)
                );
            }
        }
        for (right, value) in maxima.into_iter().enumerate() {
            assert_eq!(pairs.bound(1, right), value)
        }
    }

    #[test]
    fn preserve_first_duplicate_exclude_negative_and_check_bounds() {
        let data = index();
        let dir = tempfile::tempdir().unwrap();
        let pairs = pair_table(
            dir.path(),
            "test.bin",
            &[
                (SENTENCE_START, "我", 2.5),
                ("我", "明天", 1.25),
                ("我", "明天", 1.75),
                ("来", "市", -1.),
                ("市", "试", 0.5),
                ("试", "市", 0.25),
            ],
        );
        let lex = &data.lex;
        let t = || Pairs::build(lex, &pairs).unwrap();
        let valid = |table: &Pairs| {
            table
                .validate(lex.words(), pairs.max_positive_score())
                .is_some()
        };
        let mut z = t();
        assert!(valid(&z));
        exact_rows(lex, &pairs, &z);
        z.upper = packed(vec![0; lex.words()]);
        assert!(!valid(&z));
        z = t();
        z.bos = packed(vec![f32::NAN.to_bits(); lex.words()]);
        assert!(!valid(&z));
        z = t();
        z.buckets = packed(vec![0, u32::MAX]);
        assert!(!valid(&z));
        z = t();
        if let Block::Built(bytes) = &mut z.edges {
            bytes[..4].fill(255);
        }
        assert!(!valid(&z));
        z = t();
        if let Block::Built(bytes) = &mut z.rows {
            bytes[4..8].fill(255);
        }
        assert!(!valid(&z));
        let empty = pair_table(dir.path(), "empty.bin", &[("我", "试", -2.)]);
        assert!(Pairs::build(lex, &empty).is_none());
    }

    #[test]
    #[ignore = "需 LEX、FROST_DIR 下同代只读词图和搭配表"]
    fn mapped_positive_edges_and_pruning_bounds_agree_with_source_table() {
        let lex = PathBuf::from(std::env::var_os("LEX").unwrap());
        let file = PathBuf::from(std::env::var_os("FROST_DIR").unwrap()).join("sentence.idx");
        let data = SentenceIndex::mapped(&lex, &file).unwrap();
        let pairs = data.pairs.as_ref().unwrap();
        assert!(pairs
            .rows
            .ids()
            .windows(2)
            .any(|p| u32::from_le_bytes(p[1]) - u32::from_le_bytes(p[0]) > 2));
        exact_rows(&data.lex, &data.bigram, pairs);
    }
}
