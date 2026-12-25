//! 短句不走长句语义搜索。构建时用相同的只读完整词库、固定短语和禁词规则
//! 缓存一、二音节的精确首选。切分不同、非汉字和复杂句子仍走原查询。
use super::{image::Block, Prediction, SentenceIndex, SentenceSession};
use crate::pinyin::syllables::intact_pinyin_list;
use crate::types::WordItem;

const ASSOCIATION: u32 = 1 << 31;
const KEEP: u32 = 1 << 30;
const MASK: u32 = (1 << 15) - 1;
const BASE: u32 = 0x4dff;

fn label(reading: &str) -> Option<usize> {
    let list = intact_pinyin_list();
    let find = |p: &str| list.binary_search(&p).ok();
    let (first, second) = if let Some((a, b)) = reading.split_once('\'') {
        (find(a)?, find(b)? + 1)
    } else {
        (find(reading)?, 0)
    };
    Some(first * (list.len() + 1) + second)
}

fn encode(index: &SentenceIndex, raw: &str, reading: &str, head: Option<&WordItem>) -> u32 {
    let Some(head) = head else { return 0 };
    if !head.corrected_from.is_empty()
        || head.fuzzy
        || head.word.is_empty()
        || !head
            .canonical_pinyin
            .bytes()
            .filter(|b| *b != b'\'')
            .eq(raw.bytes())
    {
        return KEEP;
    }
    if head.canonical_pinyin.as_str() != reading
        || index
            .store
            .excludes_sentence(&head.sentence_words, &head.word)
    {
        return 0;
    }
    let mut bits = if head.sentence_association && head.fixed_position == 0 {
        ASSOCIATION
    } else {
        0
    };
    let mut n = 0;
    for c in head.word.chars() {
        if n == 2 || !('一'..='\u{9fff}').contains(&c) {
            return 0;
        }
        bits |= (c as u32 - BASE) << (n * 15);
        n += 1;
    }
    if n != 1 + usize::from(reading.contains('\'')) {
        return 0;
    }
    bits
}

pub(super) fn build(index: &SentenceIndex) -> Block {
    let list = intact_pinyin_list();
    assert!(list.is_sorted());
    let mut words = vec![false; list.len()];
    for i in 0..index.lex.words() {
        for part in index.lex.word(i).pinyin.split('\'') {
            if let Ok(k) = list.binary_search(&part) {
                words[k] = true
            }
        }
    }
    let mut data = vec![0u8; 4 * list.len() * (list.len() + 1)];
    let mut session = SentenceSession::incremental(index);
    for (i, &a) in list.iter().enumerate() {
        if !words[i] {
            continue;
        }
        for j in 0..=list.len() {
            if j > 0 && !words[j - 1] {
                continue;
            }
            let (raw, canonical) = if j == 0 {
                (a.to_string(), a.to_string())
            } else {
                let b = list[j - 1];
                (format!("{a}{b}"), format!("{a}'{b}"))
            };
            let rows = session.literal.query(&raw, "", 0, Default::default());
            let packed = encode(index, &raw, &canonical, rows.first());
            let offset = 4 * (i * (list.len() + 1) + j);
            data[offset..offset + 4].copy_from_slice(&packed.to_le_bytes());
        }
    }
    Block::Built(data)
}

pub(super) fn valid(b: &Block) -> bool {
    let n = intact_pinyin_list().len();
    b.ids().len() == n * (n + 1)
        && b.ids().iter().enumerate().all(|(i, &value)| {
            let v = u32::from_le_bytes(value);
            if v == 0 || v == KEEP {
                return true;
            }
            let second = (v >> 15) & MASK;
            v & KEEP == 0
                && (1..=0x5200).contains(&(v & MASK))
                && if i % (n + 1) == 0 {
                    second == 0
                } else {
                    (1..=0x5200).contains(&second)
                }
        })
}

impl SentenceIndex {
    /// 仅在单一、固定的只读词库快照上使用。不能跳过有个性化输入的完整查询。
    pub(super) fn short_head(&self, p: &mut Prediction) -> bool {
        if !(self.retain && self.lean && self.phrase_table().is_some() && p.edits == 0) {
            return false;
        }
        let Some(cell) = label(&p.pinyin).and_then(|i| self.shorts.ids().get(i)) else {
            return false;
        };
        let v = u32::from_le_bytes(*cell);
        if v == 0 {
            return false;
        }
        if v == KEEP {
            return true;
        }
        let mut word = String::with_capacity(6);
        for k in [v & MASK, (v >> 15) & MASK] {
            if k != 0 {
                let Some(c) = char::from_u32(BASE + k) else {
                    return false;
                };
                word.push(c);
            }
        }
        if v & ASSOCIATION == 0 || !self.keep_compact(p, &word, &p.pinyin, &[]) {
            p.text = word;
        }
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    #[test]
    fn space_is_bounded_and_malformed_entries_do_not_load() {
        let list = intact_pinyin_list();
        assert!(list.is_sorted());
        let size = list.len() * (list.len() + 1) * 4;
        assert!(size <= 704 * 1024);
        assert_eq!(label("zuo'zuo"), Some(size / 4 - 1));
        assert_eq!(
            label("chi"),
            list.iter()
                .position(|&x| x == "chi")
                .map(|i| i * (list.len() + 1))
        );
        assert!(label("chi'fan'le").is_none());
        assert!(label("chi'").is_none());
        assert!(!valid(&Block::Built(vec![0; size - 4])));
        for code in [1 << 31, 1 << 15, KEEP | 1, 0x5201] {
            let mut b = vec![0; size];
            b[..4].copy_from_slice(&code.to_le_bytes());
            assert!(!valid(&Block::Built(b)));
        }
    }

    #[test]
    #[ignore = "需 LEX、FROST_DIR。逆序逐项核对一二音节首选和词库原始结果"]
    fn cached_short_heads_match_full_query_in_another_order() {
        let root = PathBuf::from(std::env::var_os("LEX").unwrap());
        let packed = PathBuf::from(std::env::var_os("FROST_DIR").unwrap()).join("sentence.idx");
        let index = SentenceIndex::mapped(&root, &packed)
            .unwrap()
            .with_history()
            .with_compact_caches();
        let mut s = SentenceSession::incremental(&index);
        let list = intact_pinyin_list();
        let mut checked = 0;
        for (i, &packed) in index.shorts.ids().iter().enumerate().rev() {
            let v = u32::from_le_bytes(packed);
            if v == 0 {
                continue;
            }
            let a = list[i / (list.len() + 1)];
            let j = i % (list.len() + 1);
            let (raw, py) = if j == 0 {
                (a.to_owned(), a.to_owned())
            } else {
                let b = list[j - 1];
                (format!("{a}{b}"), format!("{a}'{b}"))
            };
            assert_eq!(label(&py), Some(i));
            let rows = s.literal.query(&raw, "", 0, Default::default());
            assert_eq!(encode(&index, &raw, &py, rows.first()), v, "{py}");
            checked += 1;
        }
        assert!(checked > 100000, "需完整同代拼音词库");
    }
}
