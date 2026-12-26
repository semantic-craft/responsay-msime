//! 复核原拼多切出一个独立元音的情况。只在已有路径之间打分，
//! 词图仍负责找词，后台语义线程仍负责同音选择。
use super::super::{Change, PathEnd};
use super::{SentenceDecoder, WIDTH};
use std::ffi::OsStr;

// 合成错键训练的 16 → 8 → 1 网络。隐藏层最后一列是偏置。
// 两层分别做对称 int8 量化，ReLU 允许合并两个正尺度。
const HIDDEN: [[i8; 17]; 8] = [
    [
        35, 2, 24, -54, 22, -32, -11, -71, -41, -95, 15, 25, 18, 22, -24, 38, -15,
    ],
    [2, 0, 3, 3, 1, -3, -2, 6, 3, 0, 3, -1, 0, 0, -1, 4, -8],
    [
        48, 8, -65, -15, 14, -20, 16, 60, 40, 16, 22, -29, 14, 5, 11, -22, -60,
    ],
    [
        -78, -9, 21, 11, -14, 46, -6, 89, 1, 124, 34, 18, -29, 1, 34, 2, 8,
    ],
    [5, 1, 1, 6, -2, -6, 0, -3, -8, -3, 5, -4, -2, 2, -4, -1, -4],
    [
        17, 65, -1, 15, -15, -42, 48, 111, 3, -19, -22, -6, -84, -4, -42, -6, 23,
    ],
    [
        26, 11, -13, -61, 44, -8, -113, -50, 16, 127, 56, -19, 26, 9, 118, -2, -18,
    ],
    [
        -94, -21, 11, -6, 40, -50, -23, -44, -37, 23, 48, -10, 7, -4, 28, -2, -4,
    ],
];
const OUTPUT: [i8; 8] = [-86, -1, -67, -100, 0, 91, 127, -73];
const SCALE: f32 = 0.0004389731;
const BIAS: f32 = 0.3732029;

fn evidence(input: [f32; 16]) -> f32 {
    let mut score = 0.;
    for (row, weight) in HIDDEN.iter().zip(OUTPUT) {
        let activation = input
            .iter()
            .zip(row)
            .fold(f32::from(row[16]), |s, (x, w)| s + x * f32::from(*w));
        score += f32::from(weight) * activation.max(0.);
    }
    score * SCALE + BIAS
}

#[derive(Default)]
struct Segmentation {
    words: f32,
    singles: f32,
    prior: f32,
    changed: f32,
    inserts: f32,
    skips: f32,
    swaps: f32,
    changed_singles: f32,
    last: bool,
    first: bool,
}

impl SentenceDecoder<'_> {
    fn describe<'a>(&'a self, mut path: &'a PathEnd, out: &mut [u16]) -> Segmentation {
        let mut s = Segmentation::default();
        let mut dest = out.iter_mut().rev();
        loop {
            let word = self.index.lex.word(path.word);
            for (c, dst) in word.text.chars().rev().zip(dest.by_ref()) {
                *dst = c as u16;
            }
            let single = word.text.len() == 3;
            s.words += 1.;
            s.singles += u8::from(single) as f32;
            s.prior += word.prior;
            if !path.unchanged() {
                s.changed += 1.;
                s.changed_singles += u8::from(single) as f32;
                s.last |= s.words == 1.;
                s.first |= path.start == 0;
                for change in path.changes.iter().flatten() {
                    match *change {
                        Change::Replace(..) => {}
                        Change::Insert(..) => s.inserts += 1.,
                        Change::Skip(..) => s.skips += 1.,
                        Change::Swap(..) => s.swaps += 1.,
                    }
                }
            }
            if path.start == 0 {
                break;
            }
            path = self.previous(path);
        }
        s
    }

    // 原拼中的单字元音可能是语气词或名字。要求它位于句中，且候选实际修复
    // 这一段。句末语气、称呼前缀以及独立鼻音不参与本轮比较。
    fn vowel_position<'a>(&'a self, mut path: &'a PathEnd, mut count: usize) -> Option<usize> {
        let mut position = None;
        let mut last = true;
        loop {
            let word = self.index.lex.word(path.word);
            count = count.checked_sub(word.text.len() / 3)?;
            if super::isolated(word.pinyin) {
                if last
                    || path.start == 0
                    || position.is_some()
                    || !matches!(word.pinyin, "a" | "e" | "o")
                    || word.text == "阿"
                {
                    return None;
                }
                position = Some(count);
            }
            if path.start == 0 {
                return position;
            }
            last = false;
            path = self.previous(path);
        }
    }

    pub(in crate::lattice::sentence) fn repair_fragment<'a>(
        &'a self,
        end: usize,
        base: &'a PathEnd,
    ) -> Option<(usize, &'a PathEnd)> {
        let table = self.index.phrases.as_ref().filter(|t| t.sounds)?;
        let col = &self.columns[end];
        if !std::ptr::eq(base, col[0].first()?) {
            return None;
        }
        let state = self.phrase_state(table, end, 0);
        if !state.isolated || state.count < 5 {
            return None;
        }
        let total = state.total()?;
        let n = usize::from(state.count);
        if n > super::super::MAX_SENTENCE_CHARS {
            return None;
        }
        let vowel = self.vowel_position(base, n)?;
        if std::env::var_os("RESPONSAY_NO_FRAGMENT_REPAIR").as_deref() == Some(OsStr::new("1")) {
            return None;
        }
        // 字序表已验证每字都是基本汉字。复用栈空间，不在按键路径上拼接候选字符串。
        let mut before = [0u16; super::super::MAX_SENTENCE_CHARS];
        let mut after = [0u16; super::super::MAX_SENTENCE_CHARS];
        let orig = self.describe(base, &mut before[..n]);
        let mut winner = None;
        let mut best = 0.;
        for (edits, beam) in col.iter().enumerate().take(3).skip(1) {
            for (slot, path) in beam.iter().enumerate() {
                let lead = path.score + path.adjustment - base.score - base.adjustment;
                if lead < 0. {
                    continue;
                }
                let alt = self.phrase_state(table, end, edits * WIDTH + slot);
                if alt.isolated || usize::from(alt.count) + 1 != n {
                    continue;
                }
                let Some(alternate) = alt.total() else {
                    continue;
                };
                let context = alternate - total;
                if context <= 0. {
                    continue;
                }
                let s = self.describe(path, &mut after[..n - 1]);
                let prefix = before[..n]
                    .iter()
                    .zip(&after[..n - 1])
                    .take_while(|(a, b)| a == b)
                    .count();
                let suffix = before[prefix..n]
                    .iter()
                    .rev()
                    .zip(after[prefix..n - 1].iter().rev())
                    .take_while(|(a, b)| a == b)
                    .count();
                let damage = n - 1 - prefix - suffix;
                if vowel < prefix || vowel >= n - suffix || damage == 0 || damage > edits {
                    continue;
                }
                let x = [
                    lead / 12.,
                    context / 20.,
                    -1.,
                    (s.words - orig.words) / 3.,
                    (s.singles - orig.singles) / 3.,
                    (s.prior - orig.prior) / 14.,
                    edits as f32 - 1.,
                    s.changed - 1.,
                    s.inserts / 2.,
                    s.skips / 2.,
                    s.swaps,
                    s.changed_singles,
                    damage as f32 / 4.,
                    u8::from(s.first || s.last) as f32,
                    u8::from(path.concentrated) as f32,
                    1.,
                ];
                let score = evidence(x.map(|v| v.clamp(-1., 1.)));
                // 两处编辑必须有更强的模型证据，不让弱候选压过原拼。
                if score > best && (edits == 1 || score > 2.) {
                    best = score;
                    winner = Some((edits, path));
                }
            }
        }
        winner
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lattice::sentence::{SentenceIndex, SentenceSession};

    #[test]
    fn lone_vowel_must_be_internal_and_not_a_name_prefix() {
        let dir = tempfile::tempdir().unwrap();
        crate::dictionary::mmap_tests::rows_fixture(
            dir.path(),
            &[
                ("ren'fu", "人夫", 10_000),
                ("o", "哦", 100_000),
                ("a", "阿", 100_000),
                ("mei'shi", "没事", 100_000),
            ],
        );
        crate::lattice::ngram::tests::pair_table(dir.path(), crate::assets::BIGRAM_TABLE, &[]);
        crate::lattice::ngram::tests::triple_table(dir.path(), crate::assets::TRIGRAM_TABLE, &[]);
        let data = SentenceIndex::load(dir.path()).unwrap();
        for (input, len, position) in [
            ("renfuomeishi", 5, Some(2)),
            ("renfuameishi", 5, None),
            ("renfumeishio", 5, None),
            ("orenfumeishi", 5, None),
            ("renfuoomeishi", 6, None),
        ] {
            let mut decoder = SentenceDecoder::new(&data);
            for key in input.bytes() {
                assert!(decoder.push(key, None));
            }
            let path = &decoder.columns[input.len()][0][0];
            assert_eq!(decoder.vowel_position(path, len), position, "{input}");
            let mut text = [0; 6];
            let s = decoder.describe(path, &mut text[..len]);
            assert_eq!(s.singles as usize, len - 4);
            assert_eq!(s.changed, 0.);
            if position.is_some() {
                assert_eq!(String::from_utf16(&text[..len]).unwrap(), "人夫哦没事");
            }
        }
    }

    #[test]
    fn quantized_network_matches_the_exported_pair() {
        let x = [
            4.099 / 12.,
            3.75 / 20.,
            -1.,
            -1. / 3.,
            -1. / 3.,
            10.099 / 14.,
            0.,
            0.,
            0.,
            0.,
            0.,
            0.,
            0.25,
            1.,
            0.,
            1.,
        ];
        let logit = evidence(x);
        assert!((logit - 0.491_962_3).abs() < 1e-5, "{logit}");
        assert!(evidence([0.; 16]).is_finite());
    }

    #[test]
    #[ignore = "requires DICT_PATH with the mobile sentence pack"]
    fn repair_survives_retiring_semantics_and_preserves_complete_readings() {
        let dir = std::path::PathBuf::from(std::env::var_os("DICT_PATH").unwrap());
        let mut index = SentenceIndex::mapped(&dir, &dir.join("sentence.idx"))
            .unwrap()
            .with_history()
            .with_compact_caches()
            .with_structural_edits()
            .with_missing_letters();
        index
            .mount_collocations(&dir.join("sentence.colloc"), true)
            .unwrap();
        let index = index
            .with_phrases(&dir.join("sentence.local"), true, true)
            .unwrap()
            .with_neural_search()
            .with_lookahead()
            .with_streaming()
            .with_path_forecast();
        let enabled =
            std::env::var_os("RESPONSAY_NO_FRAGMENT_REPAIR").as_deref() != Some(OsStr::new("1"));
        let mut data = index;
        for mobile in [false, true] {
            if mobile {
                data = data.with_mobile_recall();
            }
            for (input, expected) in [
                ("renfuomeishi", true),
                ("renduomeishi", false),
                ("qizhongkaoshi", false),
                ("woxiangzhoumodaiajiequchi", false),
                ("wozhidaolea", false),
                ("woelexiangchifan", false),
            ] {
                let mut session = SentenceSession::new(&data);
                session.enable_incremental();
                for (i, key) in input.bytes().enumerate() {
                    if i == 5 {
                        session.retire_semantics();
                    }
                    assert!(session.push_buffered(key, None));
                }
                session.flush_buffered();
                let result = session.best().unwrap();
                assert_eq!(
                    result.repaired_fragment,
                    expected && enabled && mobile,
                    "{input}: {result:?}"
                );
                if result.repaired_fragment {
                    assert_eq!(result.text, "人多没事");
                    assert_eq!(result.pinyin, "ren'duo'mei'shi");
                    assert_eq!(result.edits, 1);
                    assert!(session.pending.is_none() && session.revision.is_none());
                    session.decoder.keys[0].dx = 7;
                    assert!(!session.decoder.best().unwrap().repaired_fragment);
                }
            }
        }
    }
}
