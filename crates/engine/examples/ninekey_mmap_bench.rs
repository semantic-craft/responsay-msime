//! 只读 mmap 词库下的九键延迟与准确度基准。
//!
//! 同时衡量：
//! 1. 7 组典型词/长句（含 26 键与 47 键长句）在热快缓存命中、退格快缓存、每轮清空缓存（冷快缓存）下的单键耗时分位；
//! 2. `sentences-nine-key-v1.tsv`（81 句、1791 键）上的单键耗时分位与 Top-1 / Top-3 / Top-5 / Found；
//! 3. 模拟高速连打时开启 `character_with_defer(..., true)` 跳帧路径（热缓存与冷缓存）的端到端每键耗时。

use msime_engine::{KeyGrid, RuntimePaths, SchemeSet, SchemeType, Session, SessionOptions};
use std::path::{Path, PathBuf};
use std::time::Instant;

const WORDS: [&str; 7] = [
    "64426",
    "96636",
    "5468426842674",
    "436426",
    "5468426842674436426",
    "42658394269244248464948633",
    "42658394269244248464948633966366464842694747878",
];

fn letter_to_t9(byte: u8) -> Option<u8> {
    match byte.to_ascii_lowercase() {
        b'a'..=b'c' => Some(b'2'),
        b'd'..=b'f' => Some(b'3'),
        b'g'..=b'i' => Some(b'4'),
        b'j'..=b'l' => Some(b'5'),
        b'm'..=b'o' => Some(b'6'),
        b'p'..=b's' => Some(b'7'),
        b't'..=b'v' => Some(b'8'),
        b'w'..=b'z' => Some(b'9'),
        _ => None,
    }
}

fn report(label: &str, samples: &mut [f64]) {
    if samples.is_empty() {
        return;
    }
    samples.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let at = |q: f64| samples[((samples.len() - 1) as f64 * q).round() as usize];
    let mean = samples.iter().sum::<f64>() / samples.len() as f64;
    println!(
        "{label:<18} n={:<5} mean={:6.3}ms p50={:6.3}ms p95={:6.3}ms p99={:6.3}ms max={:6.3}ms",
        samples.len(),
        mean,
        at(0.50),
        at(0.95),
        at(0.99),
        at(1.00)
    );
}

fn make_session(lexicon_dir: &Path, state_dir: &Path) -> Session {
    let user_dir = state_dir.join("user");
    let cache_dir = state_dir.join("cache");
    std::fs::create_dir_all(&user_dir).unwrap();
    std::fs::create_dir_all(&cache_dir).unwrap();
    let paths = RuntimePaths {
        resources: lexicon_dir.to_path_buf(),
        user_data: user_dir,
        cache: cache_dir,
        dictionaries: lexicon_dir.to_path_buf(),
    };
    let mut options = SessionOptions::new(paths);
    options.scheme = SchemeType::Quanpin;
    options.enabled_schemes = SchemeSet::of(&[SchemeType::Quanpin]);
    options.learning = false;
    options.personal_context = false;
    options.learn_english_on_enter = false;
    options.next_word_prediction = false;
    options.first_page_rows = 6;
    options.sentence_alternatives = true;
    options.english.mixed_candidates = true;
    options.english.minimum_prefix = 5;
    options.english.first_page_count = 1;
    let mut session = Session::new(options).expect("open read-only mmap session");
    session.set_key_grid(Some(KeyGrid::NineKey));
    session
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().collect();
    let lexicon_dir = PathBuf::from(
        args.get(1)
            .ok_or("usage: ninekey_mmap_bench <lexicon-dir> [sentences.tsv]")?,
    );
    let tsv_path = args.get(2).map(PathBuf::from);
    let state = tempfile::tempdir()?;
    let mut session = make_session(&lexicon_dir, state.path());

    let rounds: usize = std::env::var("NINEKEY_ROUNDS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(10);

    // 1. 7 组代表词与 47 键长句单键耗时（热缓存命中、未命中冷快缓存、退格缓存与连打跳帧）
    let mut word_samples = Vec::new();
    let mut short_samples = Vec::new();
    let mut long_samples = Vec::new();
    let mut burst_samples = Vec::new();
    let mut backspace_samples = Vec::new();

    for round in 0..rounds {
        for word in WORDS {
            for (pos, digit) in word.bytes().enumerate() {
                let t0 = Instant::now();
                session.character(digit, false);
                let snap = session.display_snapshot();
                let ms = t0.elapsed().as_secs_f64() * 1000.0;
                assert!(!snap.candidates.is_empty(), "{word}@{pos} empty");
                if round > 0 {
                    word_samples.push(ms);
                    if pos < 3 {
                        short_samples.push(ms);
                    } else if pos >= 20 {
                        long_samples.push(ms);
                    }
                }
            }
            // 退格回退至第 1 键，衡量退格快路径命中耗时
            for _ in 1..word.len() {
                let t0 = Instant::now();
                session.command(msime_engine::Command::Backspace);
                let snap = session.display_snapshot();
                let ms = t0.elapsed().as_secs_f64() * 1000.0;
                assert!(!snap.candidates.is_empty(), "{word} backspace empty");
                if round > 0 {
                    backspace_samples.push(ms);
                }
            }
            session.command(msime_engine::Command::Cancel);
        }

        // 模拟连打跳帧：除最后一位外全部传 defer_candidates=true
        for word in WORDS {
            let bytes = word.as_bytes();
            let t0 = Instant::now();
            for (i, &digit) in bytes.iter().enumerate() {
                let defer = i + 1 < bytes.len();
                session.character_with_defer(digit, false, defer);
            }
            let snap = session.display_snapshot();
            let ms = t0.elapsed().as_secs_f64() * 1000.0;
            assert!(!snap.candidates.is_empty());
            if round > 0 {
                burst_samples.push(ms / bytes.len() as f64);
            }
            session.command(msime_engine::Command::Cancel);
        }
    }

    // 1b. 禁用跨轮快缓存命中（每轮前清空缓存），衡量真实逐键解码与冷缓存连打耗时
    let mut cold_word_samples = Vec::new();
    let mut cold_short_samples = Vec::new();
    let mut cold_long_samples = Vec::new();
    let mut cold_burst_samples = Vec::new();
    let cold_rounds = rounds.clamp(2, 5);
    for round in 0..cold_rounds {
        session.reset_cache();
        for word in WORDS {
            for (pos, digit) in word.bytes().enumerate() {
                let t0 = Instant::now();
                session.character(digit, false);
                let snap = session.display_snapshot();
                let ms = t0.elapsed().as_secs_f64() * 1000.0;
                assert!(!snap.candidates.is_empty(), "cold {word}@{pos} empty");
                if round > 0 {
                    cold_word_samples.push(ms);
                    if pos < 3 {
                        cold_short_samples.push(ms);
                    } else if pos >= 20 {
                        cold_long_samples.push(ms);
                    }
                }
            }
            session.command(msime_engine::Command::Cancel);
        }
        session.reset_cache();
        for word in WORDS {
            let bytes = word.as_bytes();
            let t0 = Instant::now();
            for (i, &digit) in bytes.iter().enumerate() {
                let defer = i + 1 < bytes.len();
                session.character_with_defer(digit, false, defer);
            }
            let snap = session.display_snapshot();
            let ms = t0.elapsed().as_secs_f64() * 1000.0;
            assert!(!snap.candidates.is_empty());
            if round > 0 {
                cold_burst_samples.push(ms / bytes.len() as f64);
            }
            session.command(msime_engine::Command::Cancel);
        }
    }

    println!(
        "=== WORDS (rounds={rounds}, warm={}) ===",
        rounds.saturating_sub(1)
    );
    report("all digits", &mut word_samples);
    report("digits 1..3", &mut short_samples);
    report("digits 21..47", &mut long_samples);
    report("backspace cache", &mut backspace_samples);
    report("burst avg/key", &mut burst_samples);
    println!(
        "=== WORDS uncached (reset_cache/round, measured={}) ===",
        cold_rounds.saturating_sub(1)
    );
    report("cold all digits", &mut cold_word_samples);
    report("cold digits 1..3", &mut cold_short_samples);
    report("cold digits 21..47", &mut cold_long_samples);
    report("cold burst/key", &mut cold_burst_samples);

    // 2. 81 句九键语料准确度与延迟
    if let Some(tsv) = tsv_path {
        let content = std::fs::read_to_string(&tsv)?;
        let mut cases: Vec<(String, String, String)> = Vec::new();
        for line in content.lines() {
            if line.is_empty() || line.starts_with('#') || line.starts_with("id\t") {
                continue;
            }
            let cols: Vec<&str> = line.split('\t').collect();
            if cols.len() >= 3 {
                let digits: String = cols[1]
                    .bytes()
                    .filter_map(letter_to_t9)
                    .map(|b| b as char)
                    .collect();
                cases.push((cols[0].to_string(), digits, cols[2].to_string()));
            }
        }
        // 预热 5 句
        for (_, digits, _) in cases.iter().take(5) {
            for b in digits.bytes() {
                session.character(b, false);
                let _ = session.display_snapshot();
            }
            session.command(msime_engine::Command::Cancel);
        }

        let mut corpus_samples = Vec::new();
        let mut top1 = 0usize;
        let mut top3 = 0usize;
        let mut top5 = 0usize;
        let mut found = 0usize;
        let mut mrr_sum = 0.0f64;

        for (_, digits, gold) in &cases {
            for b in digits.bytes() {
                let t0 = Instant::now();
                session.character(b, false);
                let _ = session.display_snapshot();
                corpus_samples.push(t0.elapsed().as_secs_f64() * 1000.0);
            }
            let snap = session.display_snapshot();
            if let Some(rank) = snap.candidates.iter().position(|c| c.word == *gold) {
                found += 1;
                if rank == 0 {
                    top1 += 1;
                }
                if rank < 3 {
                    top3 += 1;
                }
                if rank < 5 {
                    top5 += 1;
                }
                mrr_sum += 1.0 / (rank + 1) as f64;
            }
            session.command(msime_engine::Command::Cancel);
        }
        let n = cases.len();
        println!(
            "\n=== sentences-nine-key-v1 (n={n}) ===\ntop1={top1}/{n} ({:.2}%) top3={top3}/{n} ({:.2}%) top5={top5}/{n} ({:.2}%) found={found}/{n} ({:.2}%) mrr={:.4}",
            top1 as f64 * 100.0 / n as f64,
            top3 as f64 * 100.0 / n as f64,
            top5 as f64 * 100.0 / n as f64,
            found as f64 * 100.0 / n as f64,
            mrr_sum / n as f64,
        );
        report("corpus key", &mut corpus_samples);
    }
    Ok(())
}
