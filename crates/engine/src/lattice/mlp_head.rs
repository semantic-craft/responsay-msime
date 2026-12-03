//! Stage-2 的定长量化重排头；输入只含路径结构、n 元统计和读音编辑距离。
use super::{
    decode::PHRASE_LENGTH_BONUS,
    ngram::{NgramTable, SENTENCE_START},
};
use crate::{session::cancellation, WordItem};

pub(crate) const FEATURE_COUNT: usize = 16;
const HIDDEN: usize = 16;

/// Q4 输入；词表、文本和输入键均不进入权重表。
#[derive(Clone, Copy, Debug)]
pub(crate) struct Features(pub [i16; FEATURE_COUNT]);

struct Weights {
    input: [[i8; FEATURE_COUNT]; HIDDEN],
    bias: [i32; HIDDEN],
    output: [i8; HIDDEN],
    output_bias: i32,
}

// Q6 权重、Q10 偏置；离线校准过程及隔离评测见决策笔记。
static WEIGHTS: Weights = Weights {
    input: [
        [0, 0, 2, 8, 2, 0, 3, 0, 1, 0, -1, 0, 0, 0, -1, 0],
        [0, -1, 6, 21, 8, 0, 9, 0, 5, -1, -2, 0, 0, 0, -2, 0],
        [0, -1, 4, 14, 4, 0, 5, 0, 2, -1, -2, 0, 0, 0, -1, 0],
        [0, -1, 3, 21, 7, 0, 8, 0, 5, -1, -1, 0, 0, 0, -3, 0],
        [0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        [0, 0, 0, -1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        [0, -1, 4, 16, 5, 0, 6, 0, 3, -1, -1, 0, 0, 0, -1, 0],
        [0, 0, 0, -1, 0, 0, 3, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        [0, 0, 2, 7, 3, 0, 3, 0, 2, 0, -1, 0, 0, 0, -1, 0],
        [0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        [0, -1, 5, 20, 4, 0, 7, 0, 4, -1, -2, 0, 0, 0, -2, 0],
        [0, -1, 6, 26, 7, 0, 8, 0, 5, -1, -2, 0, 0, 0, -2, 0],
        [0, -1, 6, 15, 8, 0, 8, 0, 5, -1, -2, 0, 0, 0, -2, 0],
        [0, -1, 5, 20, 7, 0, 8, 0, 4, -1, -2, 0, 0, 0, -1, 0],
        [0, -1, 5, 22, 6, 0, 7, 0, 3, -1, -2, 0, 0, 0, -2, 0],
        [0, -1, 5, 26, 6, 0, 7, 0, 4, -1, -2, 0, 0, 0, -2, 0],
    ],
    bias: [
        50, 50, 50, 50, 53, 75, 50, 68, 52, 51, 50, 50, 50, 51, 50, 50,
    ],
    output: [9, 26, 15, 24, 1, 0, 17, 1, 9, 1, 20, 24, 25, 22, 21, 21],
    output_bias: 0,
};
const _: () = assert!(std::mem::size_of::<Weights>() <= 32768);

#[cfg(test)]
thread_local! { pub(crate) static STATIC_ONLY: std::cell::Cell<bool> = const { std::cell::Cell::new(false) }; }

pub(crate) struct MlpHead;
impl MlpHead {
    /// 仅 Stage-2 调用；整数累加固定顺序，不分配、不依赖 SIMD 或浮点归约。
    pub(crate) fn score(features: &Features) -> Option<f32> {
        if cancellation::stage1() || cancellation::cancelled() {
            return None;
        }
        #[cfg(test)]
        if STATIC_ONLY.with(|flag| flag.get()) {
            return Some(f32::from(features.0[0]) / 16.0);
        }
        let mut hidden = [0i32; HIDDEN];
        for (h, value) in hidden.iter_mut().enumerate() {
            if cancellation::cancelled() {
                return None;
            }
            let sum = features
                .0
                .iter()
                .zip(WEIGHTS.input[h])
                .fold(WEIGHTS.bias[h], |s, (&x, w)| {
                    s + i32::from(x) * i32::from(w)
                });
            *value = (sum / 64).clamp(0, 1024);
        }
        let residual = hidden
            .iter()
            .zip(WEIGHTS.output)
            .fold(WEIGHTS.output_bias, |s, (&x, w)| s + x * i32::from(w));
        Some(f32::from(features.0[0]) / 16.0 + (residual / 64).clamp(-64, 64) as f32 / 16.0)
    }

    pub(crate) fn single_omission(raw: &str, key: &str) -> bool {
        let mut typed = raw.bytes().filter(u8::is_ascii_alphabetic).peekable();
        let mut skipped = false;
        for b in key.bytes().filter(u8::is_ascii_alphabetic) {
            if typed.peek() == Some(&b) {
                typed.next();
            } else if skipped {
                return false;
            } else {
                skipped = true;
            }
        }
        skipped && typed.next().is_none()
    }

    /// 特征窗口最多 64 字/128 键，和宿主的 64B 上文兼容；超长候选放弃重排。
    pub(crate) fn features(
        row: &WordItem,
        raw: &str,
        context: &str,
        bigram: &NgramTable,
        trigram: Option<&NgramTable>,
    ) -> Option<Features> {
        if cancellation::stage1() || cancellation::cancelled() || !row.sentence_association {
            return None;
        }
        let mut chars = [""; 64];
        let mut count = 0;
        for (at, ch) in row.word.char_indices() {
            if count == chars.len() {
                return None;
            }
            chars[count] = &row.word[at..at + ch.len_utf8()];
            count += 1;
        }
        if count < 3 || row.sentence_words.is_empty() {
            return None;
        }
        let n = count as f32;
        let mut f = [0.0f32; FEATURE_COUNT];
        // 先减去每字 20 的统一基线；保留旧解码的相对分差，不修改出厂常量。
        f[0] = row.weight as f32 / (1000.0 * n) - PHRASE_LENGTH_BONUS as f32;
        f[1] = row.sentence_words.len() as f32 / n;
        let mut previous = SENTENCE_START;
        let mut before = SENTENCE_START;
        for word in &row.sentence_words {
            if cancellation::cancelled() {
                return None;
            }
            let len = word.chars().count();
            f[2] += f32::from(len == 1) / n;
            f[3] = f[3].max(len as f32);
            f[4] += bigram.bigram(previous, word).max(0.0) / n;
            f[5] += trigram
                .map_or(0.0, |t| t.trigram(before, previous, word))
                .max(0.0)
                / n;
            before = previous;
            previous = word;
        }
        let context = crate::ordering::rerank_context(context, 64, 0);
        let tail = context
            .char_indices()
            .next_back()
            .map(|(at, _)| &context[at..]);
        f[11] = tail.map_or(0.0, |tail| bigram.bigram(tail, chars[0]));
        f[14] = 0.0;
        for i in 0..count {
            if cancellation::cancelled() {
                return None;
            }
            let previous = if i == 0 { SENTENCE_START } else { chars[i - 1] };
            let before = if i < 2 { SENTENCE_START } else { chars[i - 2] };
            let b = bigram.bigram(previous, chars[i]);
            f[6] += b.max(0.0) / n;
            f[7] += trigram
                .map_or(0.0, |t| t.trigram(before, previous, chars[i]))
                .max(0.0)
                / n;
            f[14] = f[14].min(b);
            f[12] += f32::from(chars[i].is_ascii()) / n;
            // 跨英文跨度后比较两侧汉字的搭配，词本身不进入特征。
            if i > 0 && !chars[i].is_ascii() && chars[i - 1].is_ascii() {
                if let Some(j) = (0..i).rev().find(|&j| !chars[j].is_ascii()) {
                    f[13] += bigram.bigram(chars[j], chars[i]).max(0.0);
                }
            }
        }
        let mut key = [0u8; 128];
        let mut len = 0;
        for b in row.canonical_pinyin.bytes().filter(u8::is_ascii_alphabetic) {
            if len == key.len() {
                return None;
            }
            key[len] = b;
            len += 1;
        }
        if len > 0 {
            let mut typed = [0u8; 128];
            let mut typed_len = 0;
            for b in raw.bytes().filter(u8::is_ascii_alphabetic) {
                if typed_len == typed.len() {
                    return None;
                }
                typed[typed_len] = b;
                typed_len += 1;
            }
            let typed = &typed[..typed_len];
            let edits = edit_distance(typed, &key[..len])?;
            f[8] = len.abs_diff(typed_len) as f32 / n;
            f[9] = f32::from(
                edits == 1
                    && len == typed_len
                    && typed
                        .iter()
                        .zip(&key[..len])
                        .filter(|(a, b)| a != b)
                        .count()
                        == 2,
            ) / n;
            f[10] = edits as f32 / n;
        }
        f[15] = n / 16.0;
        Some(Features(
            f.map(|x| (x * 16.0).round().clamp(-512.0, 512.0) as i16),
        ))
    }
}

fn edit_distance(a: &[u8], b: &[u8]) -> Option<usize> {
    if a.len() > 128 || b.len() > 128 {
        return None;
    }
    let mut before = [0u8; 129];
    let mut last = std::array::from_fn::<_, 129, _>(|i| i as u8);
    for (i, &x) in a.iter().enumerate() {
        if cancellation::cancelled() {
            return None;
        }
        let mut next = [0u8; 129];
        next[0] = (i + 1) as u8;
        for (j, &y) in b.iter().enumerate() {
            next[j + 1] = (last[j + 1] + 1)
                .min(next[j] + 1)
                .min(last[j] + u8::from(x != y));
            if i > 0 && j > 0 && x == b[j - 1] && a[i - 1] == y {
                next[j + 1] = next[j + 1].min(before[j - 1] + 1);
            }
        }
        before = last;
        last = next;
    }
    Some(usize::from(last[b.len()]))
}

#[cfg(test)]
#[path = "mlp_head_tests.rs"]
pub(crate) mod tests;

#[cfg(test)]
#[path = "mlp_head_probe.rs"]
mod probe;
