//! 离线编译法言自有精简只读搭配表（`MSQCLM01`）。
//! 仅读取校验过摘要的开源万象 LTS `wanxiang-lts-zh-hans.gram` 与 `msime-pinyin.mmap`，
//! 不依赖 Rime 运行时、不读取 `.lokeypack`，不接触任何评测词句。
use std::collections::{HashMap, HashSet};
use std::fs::{self, File};
use std::io::{self, BufWriter, Write};
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};

const MAGIC: &[u8; 8] = b"MSQCLM01";
const BLOCK_SHIFT: u32 = 6;
const BLOCK_SIZE: usize = 1 << BLOCK_SHIFT;

const BARE_PARTICLES: &[&str] = &[
    "的", "地", "得", "在", "再", "了", "着", "过", "吗", "呢", "吧", "啊", "呀", "哇", "啦", "嘛",
    "哦", "噢", "喔", "呗", "哈", "嘿", "呐", "哟", "咯", "喽",
];
const BRIDGE_SUFFIXES: &[char] = &[
    '的', '地', '得', '了', '在', '上', '下', '中', '里', '后', '前', '和', '与', '等',
];
const LEAD_PREFIXES: &[char] = &[
    '在', '对', '把', '被', '从', '向', '比', '跟', '和', '与', '为', '给', '不', '没', '很', '更',
    '最', '太', '是', '有', '去', '来',
];
const LEXICAL_2CHAR_DE: &[&str] = &[
    "目的", "标的", "有的", "真的", "别的", "新的", "好的", "是的", "的确", "打的",
];
const LEXICAL_2CHAR_PARTICLE_END: &[&str] = &[
    "为了", "除了", "了解", "明了", "知了", "算了", "完了", "罢了", "酒吧", "网吧", "贴吧", "氧吧",
    "嘴巴", "尾巴", "下巴", "泥巴", "大巴", "中巴", "哑巴", "干嘛", "喇嘛", "执着", "沉着", "衣着",
    "附着", "显著", "原著", "名著", "专著", "土著", "跟着", "随着", "沿着", "本着", "趁着", "接着",
    "存在", "现在", "正在", "实在", "内在", "外在", "潜在", "健在", "自在", "所在", "好在", "意在",
    "旨在",
];
const UNSEGMENTED_GLUE_2CHAR: &[&str] = &[
    "我是", "你是", "他是", "她是", "它是", "都很", "是很", "也很", "还很", "就会", "也会", "还会",
    "都会", "但会", "会对", "就像", "也像", "很像", "在一", "在找", "在看", "在想", "在做", "在说",
    "在吃", "在用", "并已", "生在", "生吧",
];
const CLITIC_2CHAR_TAILS: &[char] = &[
    '了', '着', '吧', '吗', '呢', '啊', '呀', '哇', '啦', '嘛', '哦', '噢', '喔', '呗', '在',
];
const PRONOUN_TAILS: &[char] = &['我', '你', '他', '她', '它'];
const PRONOUN_LEADS: &[char] = &[
    '让', '给', '对', '向', '跟', '和', '与', '把', '被', '替', '帮', '陪', '找', '看', '问', '了',
    '但', '比', '使', '叫', '请',
];

fn is_cjk_bmp(s: &str) -> bool {
    !s.is_empty() && s.chars().all(|c| ('\u{4e00}'..='\u{9fff}').contains(&c))
}

fn is_bare_particle(s: &str) -> bool {
    BARE_PARTICLES.contains(&s)
}

fn is_noisy_unsegmented_target(tgt: &str) -> bool {
    let mut chars = tgt.chars();
    let (Some(c0), Some(c1), None) = (chars.next(), chars.next(), chars.next()) else {
        return false;
    };
    if UNSEGMENTED_GLUE_2CHAR.contains(&tgt) {
        return true;
    }
    if c1 == '的' {
        return !LEXICAL_2CHAR_DE.contains(&tgt);
    }
    if CLITIC_2CHAR_TAILS.contains(&c1) {
        return !LEXICAL_2CHAR_PARTICLE_END.contains(&tgt);
    }
    PRONOUN_TAILS.contains(&c1) && PRONOUN_LEADS.contains(&c0)
}

fn pack_context_key64(ctx: &str) -> Option<u64> {
    let mut codes = [0u64; 4];
    let mut n = 0usize;
    for ch in ctx.chars() {
        if n >= 4 || !('\u{4e00}'..='\u{9fff}').contains(&ch) {
            return None;
        }
        codes[n] = (ch as u64) - 0x4dff;
        n += 1;
    }
    if n == 0 {
        return None;
    }
    Some(
        ((n as u64) << 60)
            | (codes[0] << 45)
            | (codes[1] << 30)
            | (codes[2] << 15)
            | codes[3],
    )
}

/// 运行时查询右词长度仅为 1..=3 字。
fn pack_target_key48(tgt: &str) -> Option<u64> {
    let mut codes = [0u64; 3];
    let mut n = 0usize;
    for ch in tgt.chars() {
        if n >= 3 || !('\u{4e00}'..='\u{9fff}').contains(&ch) {
            return None;
        }
        codes[n] = (ch as u64) - 0x4dff;
        n += 1;
    }
    match n {
        1 => Some((1 << 45) | codes[0]),
        2 => Some((2 << 45) | (codes[0] << 15) | codes[1]),
        3 => Some((3 << 45) | (codes[0] << 30) | (codes[1] << 15) | codes[2]),
        _ => None,
    }
}

fn encode_octagram_char(ch: char) -> Option<(u8, u8)> {
    let u = ch as u32;
    if (0x4000..0xa000).contains(&u) {
        let b0 = ((u >> 8) + 0x40) as u8;
        let b1 = (u & 0xff) as u8;
        if b1 == 0 {
            Some((0xe1, b0))
        } else {
            Some((b0, b1))
        }
    } else {
        None
    }
}

fn encode_octagram_bytes(s: &str, out: &mut Vec<u8>) -> bool {
    out.clear();
    for ch in s.chars() {
        let u = ch as u32;
        if u < 0x80 {
            out.push(u as u8);
        } else if let Some((b0, b1)) = encode_octagram_char(ch) {
            out.push(b0);
            out.push(b1);
        } else {
            return false;
        }
    }
    true
}

struct GramReader {
    da: Vec<u32>,
}

impl GramReader {
    fn open(path: &Path) -> io::Result<Self> {
        let raw = fs::read(path)?;
        if raw.len() < 48 || !raw.starts_with(b"Rime::Grammar/1.0\0") {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "invalid grammar header",
            ));
        }
        let count = u32::from_le_bytes(raw[36..40].try_into().unwrap()) as usize;
        let rel = i32::from_le_bytes(raw[40..44].try_into().unwrap()) as isize;
        let begin = (40isize + rel) as usize;
        if begin < 40 || begin + count * 4 > raw.len() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "invalid double-array bounds",
            ));
        }
        let da: Vec<u32> = raw[begin..begin + count * 4]
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        Ok(Self { da })
    }

    #[inline]
    fn traverse(&self, bytes: &[u8], mut pos: usize) -> Option<usize> {
        let n = self.da.len();
        for &b in bytes {
            let u = self.da[pos];
            let off = ((u >> 10) as usize) << (((u & 0x200) >> 6) as usize);
            let nxt = pos ^ off ^ (b as usize);
            if nxt >= n || (self.da[nxt] & 0x8000_00ff) != u32::from(b) {
                return None;
            }
            pos = nxt;
        }
        Some(pos)
    }

    #[inline]
    fn leaf_value(&self, pos: usize) -> Option<f64> {
        let u = self.da[pos];
        if (u & 0x100) == 0 {
            return None;
        }
        let off = ((u >> 10) as usize) << (((u & 0x200) >> 6) as usize);
        let leaf = pos ^ off;
        (leaf < self.da.len()).then(|| f64::from(self.da[leaf] & 0x7fff_ffff) * 0.0001)
    }

    fn query_rear_dollar(&self, ctx_pos: usize) -> Option<f64> {
        let p = self.traverse(b"$", ctx_pos)?;
        self.leaf_value(p)
    }
}

#[derive(Default)]
struct TrieBuildNode {
    children: HashMap<(u8, u8), TrieBuildNode>,
    word: Option<(Box<str>, usize, f64)>,
}

struct FrozenTrieNode {
    edges: Vec<(u8, Vec<(u8, usize)>)>,
    word: Option<(Box<str>, usize, f64)>,
}

fn freeze_trie(root: TrieBuildNode) -> Vec<FrozenTrieNode> {
    fn visit(node: TrieBuildNode, arena: &mut Vec<FrozenTrieNode>) -> usize {
        let id = arena.len();
        arena.push(FrozenTrieNode {
            edges: Vec::new(),
            word: node.word,
        });
        let mut by_b0: HashMap<u8, Vec<(u8, TrieBuildNode)>> = HashMap::new();
        for ((b0, b1), child) in node.children {
            by_b0.entry(b0).or_default().push((b1, child));
        }
        let mut b0_keys: Vec<u8> = by_b0.keys().copied().collect();
        b0_keys.sort_unstable();
        let mut frozen_edges = Vec::with_capacity(b0_keys.len());
        for b0 in b0_keys {
            let mut b1_list = by_b0.remove(&b0).unwrap();
            b1_list.sort_unstable_by_key(|(b1, _)| *b1);
            let mut compiled = Vec::with_capacity(b1_list.len());
            for (b1, child) in b1_list {
                let child_id = visit(child, arena);
                compiled.push((b1, child_id));
            }
            frozen_edges.push((b0, compiled));
        }
        arena[id].edges = frozen_edges;
        id
    }
    let mut arena = Vec::new();
    visit(root, &mut arena);
    arena
}

fn quantize_gram_bonus_q8(ctx_len: usize, tgt_len: usize, log_val: f64, tgt_weight: f64) -> i32 {
    let is_ceiling = log_val >= 22.0;
    let log_w = tgt_weight.max(1.0).log10().clamp(0.0, 4.8);
    if tgt_len == 1 {
        if is_ceiling {
            return (135.0 + 22.0 * log_w).round() as i32;
        }
        if log_val < 13.8 {
            return 0;
        }
        return (((log_val - 13.8) * 68.0).round() as i32).clamp(45, 260);
    }
    if ctx_len == 1 {
        if is_ceiling {
            if tgt_weight < 40.0 {
                return 0;
            }
            return (155.0 + 24.0 * log_w).round() as i32;
        }
        if log_val < 12.4 {
            return 0;
        }
        return (((log_val - 12.4) * 84.0).round() as i32).clamp(45, 310);
    }
    if ctx_len == 2 {
        if is_ceiling {
            if tgt_weight < 45.0 {
                return 0;
            }
            return ((172.0 + 24.0 * log_w).round() as i32).clamp(165, 285);
        }
        if log_val < 14.35 {
            return 0;
        }
        return (((log_val - 14.35) * 86.0).round() as i32).clamp(45, 370);
    }
    if is_ceiling {
        if tgt_weight < 18.0 {
            return 0;
        }
        return ((312.0 + 22.0 * log_w).round() as i32).clamp(320, 420);
    }
    if log_val < 14.4 {
        return 0;
    }
    (((log_val - 14.4) * 86.0).round() as i32).clamp(55, 400)
}

struct LexiconData {
    word_max_w: HashMap<String, f64>,
    cn_entries: Vec<(String, String, f64)>,
    simp_chars: HashSet<char>,
}

fn load_lexicon(path: &Path) -> io::Result<LexiconData> {
    let raw = fs::read(path)?;
    if raw.len() < 160 || &raw[..4] != b"MSQP" {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "invalid msime-pinyin.mmap",
        ));
    }
    let section = |idx: usize| -> &[u8] {
        let off = 64 + idx * 16;
        let at = u64::from_le_bytes(raw[off..off + 8].try_into().unwrap()) as usize;
        let len = u64::from_le_bytes(raw[off + 8..off + 16].try_into().unwrap()) as usize;
        &raw[at..at + len]
    };
    let keys = section(2);
    let words = section(3);
    let entries = section(4);
    let hanzi = section(5);

    let mut word_max_w: HashMap<String, f64> = HashMap::new();
    let mut cn_entries: Vec<(String, String, f64)> = Vec::new();
    let mut simp_chars: HashSet<char> = HashSet::new();

    let mut chunks = words.chunks_exact(12);
    let first_rec = chunks.next().unwrap();
    let mut start = u32::from_le_bytes(first_rec[0..4].try_into().unwrap()) as usize;
    let mut first = u32::from_le_bytes(first_rec[4..8].try_into().unwrap()) as usize;

    for rec in chunks {
        let end = u32::from_le_bytes(rec[0..4].try_into().unwrap()) as usize;
        let last = u32::from_le_bytes(rec[4..8].try_into().unwrap()) as usize;
        if let Ok(pinyin) = std::str::from_utf8(&keys[start..end]) {
            if !pinyin.is_empty()
                && pinyin
                    .bytes()
                    .all(|b| b.is_ascii_lowercase() || b == b'\'')
            {
                let syl_count = pinyin.bytes().filter(|&b| b == b'\'').count() + 1;
                if (1..=5).contains(&syl_count) {
                    for e in entries[8 * first..8 * last].chunks_exact(8) {
                        let packed = u32::from_le_bytes(e[0..4].try_into().unwrap());
                        let raw_w = u32::from_le_bytes(e[4..8].try_into().unwrap());
                        if raw_w == 0 {
                            continue;
                        }
                        let at = (packed >> 8) as usize;
                        let size = ((packed & 255) >> 1) as usize;
                        let Ok(text) = std::str::from_utf8(&hanzi[at..at + size]) else {
                            continue;
                        };
                        let char_len = text.chars().count();
                        if char_len != syl_count || !is_cjk_bmp(text) {
                            continue;
                        }
                        let wt = f64::from(raw_w) / 1000.0;
                        if char_len == 1 {
                            simp_chars.insert(text.chars().next().unwrap());
                        }
                        let cur = word_max_w.entry(text.to_owned()).or_insert(0.0);
                        if wt > *cur {
                            *cur = wt;
                        }
                        cn_entries.push((text.to_owned(), pinyin.to_owned(), wt));
                    }
                }
            }
        }
        start = end;
        first = last;
    }
    Ok(LexiconData {
        word_max_w,
        cn_entries,
        simp_chars,
    })
}

fn is_ctx_homophone_active(ctx: &str, homo_active: &HashSet<String>) -> bool {
    if homo_active.contains(ctx) {
        return true;
    }
    let chars: Vec<char> = ctx.chars().collect();
    if chars.len() == 3 {
        if BRIDGE_SUFFIXES.contains(&chars[2]) {
            let head: String = chars[..2].iter().collect();
            if homo_active.contains(&head) {
                return true;
            }
        }
        if LEAD_PREFIXES.contains(&chars[0]) {
            let tail: String = chars[1..].iter().collect();
            if homo_active.contains(&tail) {
                return true;
            }
        }
    }
    false
}

fn prune_ctx_edges(
    ctx: &str,
    tgt_map: &HashMap<String, i32>,
    close_top1: &HashSet<String>,
    non_top1: &HashSet<String>,
    ctx_is_homo: bool,
    ctx_is_high_freq: bool,
    attested_compounds: &HashSet<String>,
) -> Vec<(String, i32)> {
    let clen = ctx.chars().count();
    let (lane_a_cap, lane_b_cap) = if clen == 2 {
        (
            if ctx_is_high_freq { 36 } else { 18 },
            if ctx_is_homo {
                if ctx_is_high_freq { 18 } else { 8 }
            } else if ctx_is_high_freq {
                6
            } else {
                4
            },
        )
    } else if clen == 1 {
        (
            if ctx_is_high_freq { 20 } else { 8 },
            if ctx_is_high_freq { 8 } else { 4 },
        )
    } else {
        (
            if ctx_is_high_freq { 28 } else { 14 },
            if ctx_is_homo {
                if ctx_is_high_freq { 12 } else { 6 }
            } else {
                4
            },
        )
    };

    let mut lane_a: Vec<(i32, i32, &str)> = Vec::new();
    let mut lane_b: Vec<(i32, i32, &str)> = Vec::new();
    let min_lane_b = if ctx_is_homo { 130 } else { 190 };
    let mut compound_buf = String::with_capacity(24);

    for (tgt, &bq8) in tgt_map {
        if bq8 < 75 || is_bare_particle(tgt) || is_noisy_unsegmented_target(tgt) {
            continue;
        }
        let is_non = non_top1.contains(tgt.as_str());
        let is_close = !is_non && close_top1.contains(tgt.as_str());
        compound_buf.clear();
        compound_buf.push_str(ctx);
        compound_buf.push_str(tgt);
        let is_attested = attested_compounds.contains(&compound_buf);
        if is_non || is_close {
            let pri = bq8 + if is_non { 36 } else { 12 } + if is_attested { 16 } else { 0 };
            lane_a.push((pri, bq8, tgt.as_str()));
        } else if bq8 >= min_lane_b {
            let pri_b = bq8 + if is_attested { 165 } else { 0 };
            lane_b.push((pri_b, bq8, tgt.as_str()));
        }
    }

    lane_a.sort_unstable_by(|a, b| b.0.cmp(&a.0).then(b.1.cmp(&a.1)).then(a.2.cmp(b.2)));
    let mut kept: Vec<(String, i32)> = lane_a
        .iter()
        .take(lane_a_cap)
        .map(|&(_, bq8, tgt)| (tgt.to_owned(), bq8))
        .collect();

    if lane_a.len() > lane_a_cap {
        for &(_, bq8, tgt) in &lane_a[lane_a_cap..] {
            if bq8 >= min_lane_b {
                compound_buf.clear();
                compound_buf.push_str(ctx);
                compound_buf.push_str(tgt);
                let is_attested = attested_compounds.contains(&compound_buf);
                lane_b.push((bq8 + if is_attested { 165 } else { 0 }, bq8, tgt));
            }
        }
    }

    if !lane_b.is_empty() && lane_b_cap > 0 {
        lane_b.sort_unstable_by(|a, b| b.0.cmp(&a.0).then(b.1.cmp(&a.1)).then(a.2.cmp(b.2)));
        for &(_, bq8, tgt) in lane_b.iter().take(lane_b_cap) {
            kept.push((tgt.to_owned(), bq8));
        }
    }
    kept
}

fn main() -> io::Result<()> {
    let mut args = std::env::args_os().skip(1);
    let gram_path = args.next().expect("usage: build <gram> <lexicon> <output>");
    let lex_path = args.next().expect("missing lexicon path");
    let out_path = args.next().expect("missing output path");

    let lex = load_lexicon(Path::new(&lex_path))?;
    let mut by_reading: HashMap<&str, Vec<(&str, f64)>> = HashMap::new();
    for (txt, py, wt) in &lex.cn_entries {
        let clen = txt.chars().count();
        if (1..=4).contains(&clen) {
            by_reading
                .entry(py.as_str())
                .or_default()
                .push((txt.as_str(), *wt));
        }
    }

    let mut homo_active: HashSet<String> = HashSet::new();
    let mut close_top1: HashSet<String> = HashSet::new();
    let mut non_top1: HashSet<String> = HashSet::new();
    for (py, mut items) in by_reading {
        let syls = py.bytes().filter(|&b| b == b'\'').count() + 1;
        items.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(b.0)));
        if syls == 1 {
            let top_wt = items.first().map_or(0.0, |x| x.1);
            if items.len() >= 2 && items[1].1 >= top_wt * 0.12 {
                close_top1.insert(items[0].0.to_owned());
            }
            for (idx, &(txt, wt)) in items.iter().take(16).enumerate() {
                if wt >= (top_wt * 0.012).max(80.0) {
                    homo_active.insert(txt.to_owned());
                    if idx >= 1 {
                        non_top1.insert(txt.to_owned());
                    }
                }
            }
            continue;
        }
        if items.len() < 2 {
            continue;
        }
        let top_wt = items[0].1;
        let second_wt = items[1].1;
        if top_wt <= 0.0 || second_wt >= top_wt * 0.04 {
            homo_active.insert(items[0].0.to_owned());
        }
        if top_wt <= 0.0 || second_wt >= top_wt * 0.08 {
            close_top1.insert(items[0].0.to_owned());
        }
        for &(txt, wt) in &items[1..] {
            if wt >= (top_wt * 0.0012).max(10.0) {
                homo_active.insert(txt.to_owned());
                non_top1.insert(txt.to_owned());
            }
        }
    }

    let attested_compounds: HashSet<String> = lex
        .word_max_w
        .iter()
        .filter(|(w, &wt)| {
            let l = w.chars().count();
            (4..=5).contains(&l) && wt >= 10.0 && is_cjk_bmp(w)
        })
        .map(|(w, _)| w.clone())
        .collect();

    let mut w1_ranked: Vec<(&str, f64)> = lex
        .word_max_w
        .iter()
        .filter(|(w, _)| w.chars().count() == 1 && is_cjk_bmp(w))
        .map(|(w, &wt)| (w.as_str(), wt))
        .collect();
    w1_ranked.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(b.0)));

    let mut w2_ranked: Vec<(&str, f64)> = lex
        .word_max_w
        .iter()
        .filter(|(w, &wt)| {
            w.chars().count() == 2 && wt >= 8.0 && w.chars().all(|c| lex.simp_chars.contains(&c))
        })
        .map(|(w, &wt)| (w.as_str(), wt))
        .collect();
    w2_ranked.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(b.0)));

    let mut w3_ranked: Vec<(&str, f64)> = lex
        .word_max_w
        .iter()
        .filter(|(w, &wt)| {
            w.chars().count() == 3 && wt >= 5.0 && w.chars().all(|c| lex.simp_chars.contains(&c))
        })
        .map(|(w, &wt)| (w.as_str(), wt))
        .collect();
    w3_ranked.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(b.0)));

    let mut high_freq_ctx: HashSet<String> = HashSet::new();
    for &(w, _) in w1_ranked.iter().take(600) {
        high_freq_ctx.insert(w.to_owned());
    }
    for &(w, _) in w2_ranked.iter().take(8_500) {
        high_freq_ctx.insert(w.to_owned());
        high_freq_ctx.insert(format!("{w}的"));
        high_freq_ctx.insert(format!("{w}了"));
        high_freq_ctx.insert(format!("{w}地"));
    }

    // 目标词仅需 1..=3 字（运行时 link/support/transition 均只查 1..=3 字右词）。
    let mut trie_root = TrieBuildNode::default();
    let mut valid_targets = 0usize;
    for (w, &wt) in &lex.word_max_w {
        let wlen = w.chars().count();
        if !(1..=3).contains(&wlen)
            || !is_cjk_bmp(w)
            || !w.chars().all(|c| lex.simp_chars.contains(&c))
        {
            continue;
        }
        let keep = match wlen {
            1 => !is_bare_particle(w) && wt >= 150.0,
            2 => wt >= 10.0 && !is_noisy_unsegmented_target(w),
            3 => wt >= 22.0,
            _ => false,
        };
        if !keep {
            continue;
        }
        let mut cur = &mut trie_root;
        let mut ok = true;
        for ch in w.chars() {
            let Some(pair) = encode_octagram_char(ch) else {
                ok = false;
                break;
            };
            cur = cur.children.entry(pair).or_default();
        }
        if ok {
            cur.word = Some((w.clone().into_boxed_str(), wlen, wt));
            valid_targets += 1;
        }
    }
    let arena = freeze_trie(trie_root);

    let mut edges_by_ctx: HashMap<String, HashMap<String, i32>> = HashMap::new();
    let mut rear_by_ctx: HashMap<String, i32> = HashMap::new();

    // 词典内嵌的 4 字复合词与 5 字虚词桥接搭配。
    for (txt, _, wt) in &lex.cn_entries {
        if *wt < 20.0 || !txt.chars().all(|c| lex.simp_chars.contains(&c)) {
            continue;
        }
        let chars: Vec<char> = txt.chars().collect();
        if chars.len() == 4 {
            let c2: String = chars[..2].iter().collect();
            let t2: String = chars[2..].iter().collect();
            if lex.word_max_w.get(&c2).copied().unwrap_or(0.0) >= 15.0
                && lex.word_max_w.get(&t2).copied().unwrap_or(0.0) >= 15.0
                && (homo_active.contains(&c2) || homo_active.contains(&t2))
                && !is_bare_particle(&t2)
                && !is_noisy_unsegmented_target(&t2)
            {
                let sc = ((115.0 + 38.0 * (*wt + 1.0).log10()).round() as i32).clamp(145, 260);
                let prev = edges_by_ctx
                    .entry(c2)
                    .or_default()
                    .entry(t2)
                    .or_insert(0);
                *prev = (*prev).max(sc);
            }
        } else if chars.len() == 5 && BRIDGE_SUFFIXES.contains(&chars[2]) {
            let c2: String = chars[..2].iter().collect();
            let c3: String = chars[..3].iter().collect();
            let t2: String = chars[3..].iter().collect();
            if lex.word_max_w.get(&c2).copied().unwrap_or(0.0) >= 15.0
                && lex.word_max_w.get(&t2).copied().unwrap_or(0.0) >= 15.0
                && (homo_active.contains(&c2) || homo_active.contains(&t2))
                && !is_bare_particle(&t2)
                && !is_noisy_unsegmented_target(&t2)
            {
                let sc = ((115.0 + 38.0 * (*wt + 1.0).log10()).round() as i32).clamp(145, 260);
                let prev = edges_by_ctx
                    .entry(c3)
                    .or_default()
                    .entry(t2)
                    .or_insert(0);
                *prev = (*prev).max(sc);
            }
        }
    }

    let mut candidate_contexts: HashSet<String> = HashSet::new();
    for &(w, _) in w1_ranked.iter().take(1_500) {
        if !["的", "地", "得", "吗", "呢", "吧", "啊", "呀", "啦"].contains(&w) {
            candidate_contexts.insert(w.to_owned());
        }
    }
    let top_w2: Vec<&str> = w2_ranked.iter().take(20_000).map(|&(w, _)| w).collect();
    for &w in &top_w2 {
        candidate_contexts.insert(w.to_owned());
    }
    for &lead in LEAD_PREFIXES {
        for &(ch, _) in w1_ranked.iter().take(300) {
            candidate_contexts.insert(format!("{lead}{ch}"));
        }
    }
    for &w2 in top_w2.iter().take(10_000) {
        candidate_contexts.insert(format!("{w2}的"));
        candidate_contexts.insert(format!("{w2}了"));
        candidate_contexts.insert(format!("{w2}等"));
    }
    for &w2 in top_w2.iter().take(3_500) {
        for suf in ["地", "得", "在", "上", "下", "中", "里", "后", "前", "和", "与"] {
            candidate_contexts.insert(format!("{w2}{suf}"));
        }
    }
    for &lead in LEAD_PREFIXES {
        for &w2 in top_w2.iter().take(2_000) {
            candidate_contexts.insert(format!("{lead}{w2}"));
        }
    }
    for &(w3, _) in w3_ranked.iter().take(14_000) {
        candidate_contexts.insert(w3.to_owned());
        let mut it = w3.chars();
        let _ = it.next();
        let tail2: String = it.collect();
        if tail2.chars().count() == 2 {
            candidate_contexts.insert(format!("{tail2}的"));
            candidate_contexts.insert(format!("{tail2}了"));
            candidate_contexts.insert(format!("{tail2}等"));
        }
    }

    let mut sorted_cands: Vec<String> = candidate_contexts.into_iter().collect();
    sorted_cands.sort_unstable();

    let gram = GramReader::open(Path::new(&gram_path))?;
    let workers = std::thread::available_parallelism()
        .map_or(4, usize::from)
        .clamp(1, 8);
    let next_idx = AtomicUsize::new(0);
    let chunk_size = 2_048usize;

    let worker_results: Vec<Vec<(String, i32, Vec<(String, i32)>)>> = std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(workers);
        let gram_ref = &gram;
        let arena_ref = &arena;
        let homo_ref = &homo_active;
        let close_ref = &close_top1;
        let non_ref = &non_top1;
        let hf_ref = &high_freq_ctx;
        let att_ref = &attested_compounds;
        let cands_ref = &sorted_cands;
        let next_ref = &next_idx;

        for _ in 0..workers {
            handles.push(scope.spawn(move || {
                let mut out = Vec::new();
                let mut key_buf = Vec::with_capacity(16);
                let mut stack = Vec::with_capacity(64);
                let mut local_map: HashMap<String, i32> = HashMap::new();
                loop {
                    let start = next_ref.fetch_add(chunk_size, Ordering::Relaxed);
                    if start >= cands_ref.len() {
                        break;
                    }
                    let end = (start + chunk_size).min(cands_ref.len());
                    for ctx in &cands_ref[start..end] {
                        if !encode_octagram_bytes(ctx, &mut key_buf) {
                            continue;
                        }
                        let Some(c_pos) = gram_ref.traverse(&key_buf, 0) else {
                            continue;
                        };
                        let clen = ctx.chars().count();
                        let max_tlen = if clen == 1 {
                            2
                        } else {
                            3.min(5usize.saturating_sub(clen))
                        };
                        if max_tlen == 0 {
                            continue;
                        }
                        let rear_q8 = if clen <= 3 {
                            gram_ref
                                .query_rear_dollar(c_pos)
                                .filter(|&v| (12.5..22.0).contains(&v))
                                .map_or(0, |v| (((v - 12.5) * 28.0).round() as i32).clamp(20, 180))
                        } else {
                            0
                        };

                        local_map.clear();
                        stack.clear();
                        stack.push((c_pos, 0usize, 0usize));
                        let n_da = gram_ref.da.len();
                        while let Some((pos, node_id, depth)) = stack.pop() {
                            let u = gram_ref.da[pos];
                            let off = ((u >> 10) as usize) << (((u & 0x200) >> 6) as usize);
                            let next_depth = depth + 1;
                            let allow_deeper = next_depth < max_tlen;
                            for &(b0, ref b1_list) in &arena_ref[node_id].edges {
                                let p1 = pos ^ off ^ (b0 as usize);
                                if p1 >= n_da || (gram_ref.da[p1] & 0x8000_00ff) != u32::from(b0) {
                                    continue;
                                }
                                let u1 = gram_ref.da[p1];
                                let off1 = ((u1 >> 10) as usize) << (((u1 & 0x200) >> 6) as usize);
                                for &(b1, child_id) in b1_list {
                                    let p2 = p1 ^ off1 ^ (b1 as usize);
                                    if p2 < n_da && (gram_ref.da[p2] & 0x8000_00ff) == u32::from(b1)
                                    {
                                        let child = &arena_ref[child_id];
                                        if let Some((ref word, wlen, tw)) = child.word {
                                            if !(clen == 1 && wlen == 1)
                                                && word.as_ref() != ctx.as_str()
                                            {
                                                if let Some(lval) = gram_ref.leaf_value(p2) {
                                                    let bq8 =
                                                        quantize_gram_bonus_q8(clen, wlen, lval, tw);
                                                    if bq8 >= 45 {
                                                        let e = local_map
                                                            .entry(word.to_string())
                                                            .or_insert(0);
                                                        *e = (*e).max(bq8);
                                                    }
                                                }
                                            }
                                        }
                                        if allow_deeper && !child.edges.is_empty() {
                                            stack.push((p2, child_id, next_depth));
                                        }
                                    }
                                }
                            }
                        }

                        if !local_map.is_empty() {
                            let is_homo = is_ctx_homophone_active(ctx, homo_ref);
                            let pruned = prune_ctx_edges(
                                ctx,
                                &local_map,
                                close_ref,
                                non_ref,
                                is_homo,
                                hf_ref.contains(ctx),
                                att_ref,
                            );
                            if !pruned.is_empty() {
                                out.push((ctx.clone(), rear_q8, pruned));
                            }
                        }
                    }
                }
                out
            }));
        }
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });

    for chunk in worker_results {
        for (ctx, rq8, pruned) in chunk {
            if rq8 > 0 {
                rear_by_ctx.insert(ctx.clone(), rq8);
            }
            let bkt = edges_by_ctx.entry(ctx).or_default();
            for (tgt, bq8) in pruned {
                let e = bkt.entry(tgt).or_insert(0);
                *e = (*e).max(bq8);
            }
        }
    }

    let mut packed_contexts: Vec<(u64, i16, Vec<(u64, u16)>)> = Vec::new();
    for (ctx, tgt_map) in edges_by_ctx {
        let Some(ckey) = pack_context_key64(&ctx) else {
            continue;
        };
        let is_homo = is_ctx_homophone_active(&ctx, &homo_active);
        let pruned = prune_ctx_edges(
            &ctx,
            &tgt_map,
            &close_top1,
            &non_top1,
            is_homo,
            high_freq_ctx.contains(&ctx),
            &attested_compounds,
        );
        if pruned.is_empty() || (!is_homo && pruned[0].1 < 95) {
            continue;
        }
        let mut by_tkey: HashMap<u64, u16> = HashMap::new();
        for (tgt, bq8) in pruned {
            let Some(tkey) = pack_target_key48(&tgt) else {
                continue;
            };
            let w = u16::try_from(bq8.clamp(0, i32::from(i16::MAX))).unwrap();
            let e = by_tkey.entry(tkey).or_insert(0);
            *e = (*e).max(w);
        }
        if by_tkey.is_empty() {
            continue;
        }
        let mut sorted_edges: Vec<(u64, u16)> = by_tkey.into_iter().collect();
        sorted_edges.sort_unstable_by_key(|&(k, _)| k);
        let rear = rear_by_ctx
            .get(&ctx)
            .copied()
            .unwrap_or(0)
            .clamp(i32::from(i16::MIN), i32::from(i16::MAX)) as i16;
        packed_contexts.push((ckey, rear, sorted_edges));
    }
    packed_contexts.sort_unstable_by_key(|&(k, _, _)| k);

    let context_count = packed_contexts.len();
    let block_count = context_count.div_ceil(BLOCK_SIZE);
    let blk_off = 48u32;
    let row_off = blk_off + (block_count * 8) as u32;
    let edge_off = row_off + (context_count * 16) as u32;
    let mut total_edges = 0u32;
    let mut max_bonus_seen = 0u16;
    for (_, _, edges) in &packed_contexts {
        let n = edges.len().min(usize::from(u16::MAX));
        total_edges = total_edges.checked_add(n as u32).unwrap();
        for &(_, w) in &edges[..n] {
            max_bonus_seen = max_bonus_seen.max(w);
        }
    }
    let scale = max_bonus_seen.max(1);

    let mut out = BufWriter::new(File::create(Path::new(&out_path))?);
    out.write_all(MAGIC)?;
    out.write_all(&1u32.to_le_bytes())?;
    out.write_all(&BLOCK_SHIFT.to_le_bytes())?;
    out.write_all(&(context_count as u32).to_le_bytes())?;
    out.write_all(&(block_count as u32).to_le_bytes())?;
    out.write_all(&blk_off.to_le_bytes())?;
    out.write_all(&row_off.to_le_bytes())?;
    out.write_all(&edge_off.to_le_bytes())?;
    out.write_all(&total_edges.to_le_bytes())?;
    out.write_all(&scale.to_le_bytes())?;
    out.write_all(&82u16.to_le_bytes())?;
    out.write_all(&0u32.to_le_bytes())?;

    for b_idx in 0..block_count {
        let first_key = packed_contexts[b_idx * BLOCK_SIZE].0;
        out.write_all(&first_key.to_le_bytes())?;
    }

    let mut edge_cursor = 0u32;
    for &(ckey, rear, ref edges) in &packed_contexts {
        let ecnt = edges.len().min(usize::from(u16::MAX)) as u16;
        out.write_all(&ckey.to_le_bytes())?;
        out.write_all(&edge_cursor.to_le_bytes())?;
        out.write_all(&ecnt.to_le_bytes())?;
        out.write_all(&rear.to_le_bytes())?;
        edge_cursor += u32::from(ecnt);
    }

    for (_, _, edges) in &packed_contexts {
        let ecnt = edges.len().min(usize::from(u16::MAX));
        for &(tkey, w) in &edges[..ecnt] {
            let raw = (tkey << 16) | u64::from(w);
            out.write_all(&raw.to_le_bytes())?;
        }
    }
    out.flush()?;
    eprintln!(
        "targets={valid_targets} contexts={context_count} blocks={block_count} edges={total_edges} scale={scale}"
    );
    Ok(())
}
