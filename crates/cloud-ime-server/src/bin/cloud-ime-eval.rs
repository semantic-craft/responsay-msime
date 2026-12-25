use msime_engine::{Command, RuntimePaths, SchemeSet, SchemeType, Session, SessionOptions};
use serde::Serialize;
use std::{
    collections::BTreeMap,
    fs,
    io::{BufRead, BufReader, Read, Write},
    net::TcpStream,
    path::{Path, PathBuf},
    time::{Duration, Instant},
};

struct Case {
    slice: String,
    pinyin: String,
    expected: String,
    context: String,
}

#[derive(Default)]
struct Accum {
    total: usize,
    top1: usize,
    top2: usize,
    top8: usize,
    latencies: Vec<f64>,
}

#[derive(Serialize)]
struct SliceStats {
    total: usize,
    top1_rate: f64,
    top2_rate: f64,
    top8_rate: f64,
    p50_ms: f64,
    p95_ms: f64,
}

#[derive(Serialize)]
struct ColumnReport {
    total: usize,
    overall: SliceStats,
    by_slice: BTreeMap<String, SliceStats>,
}

#[derive(Serialize)]
struct CloudColumnReport {
    total: usize,
    errors: usize,
    slot0_top1_rate: f64,
    slot0_slot1_top2_rate: f64,
    cloud_top1_rate: f64,
    server_p50_ms: f64,
    server_p95_ms: f64,
    e2e_p50_ms: f64,
    e2e_p95_ms: f64,
    by_slice_top2_rate: BTreeMap<String, f64>,
}

#[derive(Serialize)]
struct Scorecard {
    corpus_path: String,
    corpus_cases: usize,
    local_base: ColumnReport,
    local_plus_extra_mmap: Option<ColumnReport>,
    cloud_slot0_slot1: Option<CloudColumnReport>,
}

fn percentile(values: &[f64], p: usize) -> f64 {
    if values.is_empty() {
        return 0.0;
    }
    let mut sorted = values.to_vec();
    sorted.sort_by(f64::total_cmp);
    let idx = (sorted.len() * p).div_ceil(100).saturating_sub(1);
    sorted[idx.min(sorted.len() - 1)]
}

fn round4(v: f64) -> f64 {
    (v * 10_000.0).round() / 10_000.0
}

fn round2(v: f64) -> f64 {
    (v * 100.0).round() / 100.0
}

impl Accum {
    fn record(&mut self, expected: &str, candidates: &[String], ms: f64) {
        self.total += 1;
        if candidates.first().is_some_and(|w| w == expected) {
            self.top1 += 1;
        }
        if candidates.iter().take(2).any(|w| w == expected) {
            self.top2 += 1;
        }
        if candidates.iter().take(8).any(|w| w == expected) {
            self.top8 += 1;
        }
        self.latencies.push(ms);
    }

    fn finish(&self) -> SliceStats {
        let denom = self.total.max(1) as f64;
        SliceStats {
            total: self.total,
            top1_rate: round4(self.top1 as f64 / denom),
            top2_rate: round4(self.top2 as f64 / denom),
            top8_rate: round4(self.top8 as f64 / denom),
            p50_ms: round2(percentile(&self.latencies, 50)),
            p95_ms: round2(percentile(&self.latencies, 95)),
        }
    }
}

fn build_session(lexicon: &Path, extra_mmap: Option<&Path>) -> Result<Session, String> {
    let base = fs::canonicalize(lexicon).map_err(|e| e.to_string())?;
    let paths = RuntimePaths {
        resources: base.clone(),
        dictionaries: base.clone(),
        user_data: base.join("eval-unused-user"),
        cache: base.join("eval-unused-cache"),
    };
    let mut options = SessionOptions::new(paths);
    options.local_modes = msime_engine::LocalModeOptions {
        unicode: false,
        date_time: false,
        date_time_inline: false,
        date_time_menu: false,
        quick_phrase: false,
        emoji: false,
        kaomoji: false,
        super_jianpin: false,
        super_jianpin_slash: false,
        temporary_english: false,
        temporary_japanese: false,
        expression: false,
        command: false,
        mention: false,
        chaizi: false,
        symbol: false,
        shift_letter_entry: false,
    };
    options.learning = false;
    options.personal_context = false;
    options.english.mixed_candidates = true;
    options.enabled_schemes = SchemeSet::of(&[SchemeType::Quanpin]);
    options.autocorrect_types = msime_engine::request_autocorrect_mask(true, false);
    options.sentence_alternatives = true;
    if let Some(extra) = extra_mmap {
        options.extra_dictionaries = fs::canonicalize(extra).map_err(|e| e.to_string())?;
    }
    let mut session = Session::new(options).map_err(|e| format!("session init: {e:?}"))?;
    msime_engine::warm_quanpin_autocorrect();
    for b in b"nihao" {
        session.character_with_defer(*b, false, true);
    }
    session.flush_deferred_candidates();
    session.command(Command::Cancel);
    Ok(session)
}

fn query_local(session: &mut Session, pinyin: &str, context: &str) -> (Vec<String>, f64) {
    let start = Instant::now();
    session.command(Command::Cancel);
    session.reset_context();
    session.set_rescoring_context(context);
    for byte in pinyin.to_ascii_lowercase().replace(' ', "'").bytes() {
        session.character_with_defer(byte, false, true);
    }
    session.flush_deferred_candidates();
    let words: Vec<String> = session
        .snapshot()
        .candidates
        .into_iter()
        .take(8)
        .map(|row| row.word.into_string())
        .collect();
    session.command(Command::Cancel);
    (words, start.elapsed().as_secs_f64() * 1000.0)
}

fn eval_local(
    lexicon: &Path,
    extra_mmap: Option<&Path>,
    cases: &[Case],
) -> Result<ColumnReport, String> {
    let mut session = build_session(lexicon, extra_mmap)?;
    let mut overall = Accum::default();
    let mut by_slice: BTreeMap<String, Accum> = BTreeMap::new();
    for case in cases {
        let (words, ms) = query_local(&mut session, &case.pinyin, &case.context);
        overall.record(&case.expected, &words, ms);
        by_slice
            .entry(case.slice.clone())
            .or_default()
            .record(&case.expected, &words, ms);
    }
    Ok(ColumnReport {
        total: overall.total,
        overall: overall.finish(),
        by_slice: by_slice.into_iter().map(|(k, v)| (k, v.finish())).collect(),
    })
}

fn post_cloud_http(
    addr: &str,
    token: &str,
    pinyin: &str,
    context: &str,
    req_id: &str,
) -> Result<(Vec<String>, f64, f64), String> {
    let started = Instant::now();
    let mut stream = TcpStream::connect(addr).map_err(|e| e.to_string())?;
    stream
        .set_read_timeout(Some(Duration::from_secs(2)))
        .map_err(|e| e.to_string())?;
    stream.set_nodelay(true).map_err(|e| e.to_string())?;
    let body = serde_json::json!({
        "pinyin": pinyin,
        "raw": pinyin,
        "scheme": "quanpin",
        "segments": [],
        "limit": 8,
        "context": context,
        "client_req": req_id,
    })
    .to_string();
    let req = format!(
        "POST /v1/ime/cloud-candidates HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\nContent-Type: application/json\r\nAuthorization: Bearer {token}\r\nContent-Length: {}\r\n\r\n{body}",
        body.len()
    );
    stream
        .write_all(req.as_bytes())
        .map_err(|e| e.to_string())?;
    let mut raw = String::new();
    stream.read_to_string(&mut raw).map_err(|e| e.to_string())?;
    let (headers, resp_body) = raw
        .split_once("\r\n\r\n")
        .ok_or("malformed HTTP response")?;
    let status: u16 = headers
        .split_whitespace()
        .nth(1)
        .and_then(|s| s.parse().ok())
        .ok_or("missing HTTP status")?;
    if status != 200 {
        return Err(format!("HTTP {status}: {resp_body}"));
    }
    let json: serde_json::Value = serde_json::from_str(resp_body).map_err(|e| e.to_string())?;
    let server_ms = json["latency_ms"].as_f64().unwrap_or(0.0);
    let words: Vec<String> = json["candidates"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(|c| c["text"].as_str().map(str::to_owned))
        .collect();
    Ok((words, server_ms, started.elapsed().as_secs_f64() * 1000.0))
}

fn eval_cloud(
    lexicon: &Path,
    extra_mmap: Option<&Path>,
    cases: &[Case],
    addr: &str,
    token: &str,
    sample_total: usize,
) -> Result<CloudColumnReport, String> {
    let mut by_slice: BTreeMap<&str, Vec<usize>> = BTreeMap::new();
    for (idx, c) in cases.iter().enumerate() {
        by_slice.entry(c.slice.as_str()).or_default().push(idx);
    }
    let slice_count = by_slice.len().max(1);
    let per_slice = (sample_total / slice_count).max(1);
    let mut sampled: Vec<usize> = Vec::new();
    for indices in by_slice.values() {
        let take_count = per_slice.min(indices.len());
        for i in 0..take_count {
            let pos = if take_count <= 1 {
                0
            } else {
                (i * (indices.len() - 1)) / (take_count - 1)
            };
            sampled.push(indices[pos]);
        }
    }

    let mut local_session = build_session(lexicon, extra_mmap)?;
    let mut total = 0_usize;
    let mut errors = 0_usize;
    let mut slot0_top1 = 0_usize;
    let mut slot0_slot1_top2 = 0_usize;
    let mut cloud_top1 = 0_usize;
    let mut server_latencies = Vec::with_capacity(sampled.len());
    let mut e2e_latencies = Vec::with_capacity(sampled.len());
    let mut slice_hits: BTreeMap<String, (usize, usize)> = BTreeMap::new();

    for (n, idx) in sampled.into_iter().enumerate() {
        let case = &cases[idx];
        let (local_words, _) = query_local(&mut local_session, &case.pinyin, &case.context);
        let slot0 = local_words.first().cloned().unwrap_or_default();
        let (cloud_words, srv_ms, e2e_ms) = match post_cloud_http(
            addr,
            token,
            &case.pinyin,
            &case.context,
            &format!("eval-{n}"),
        ) {
            Ok(v) => v,
            Err(_) => {
                errors += 1;
                continue;
            }
        };
        total += 1;
        server_latencies.push(srv_ms);
        e2e_latencies.push(e2e_ms);
        if slot0 == case.expected {
            slot0_top1 += 1;
        }
        if cloud_words.first().is_some_and(|w| w == &case.expected) {
            cloud_top1 += 1;
        }
        // Apply exact Slot 0 immutability + Slot 1 cloud rescue contract.
        let slot1 = cloud_words
            .iter()
            .find(|w| w.as_str() != slot0.as_str())
            .cloned()
            .or_else(|| local_words.get(1).cloned())
            .unwrap_or_default();
        let hit2 = slot0 == case.expected || slot1 == case.expected;
        if hit2 {
            slot0_slot1_top2 += 1;
        }
        let entry = slice_hits.entry(case.slice.clone()).or_insert((0, 0));
        entry.0 += usize::from(hit2);
        entry.1 += 1;
    }

    let denom = total.max(1) as f64;
    Ok(CloudColumnReport {
        total,
        errors,
        slot0_top1_rate: round4(slot0_top1 as f64 / denom),
        slot0_slot1_top2_rate: round4(slot0_slot1_top2 as f64 / denom),
        cloud_top1_rate: round4(cloud_top1 as f64 / denom),
        server_p50_ms: round2(percentile(&server_latencies, 50)),
        server_p95_ms: round2(percentile(&server_latencies, 95)),
        e2e_p50_ms: round2(percentile(&e2e_latencies, 50)),
        e2e_p95_ms: round2(percentile(&e2e_latencies, 95)),
        by_slice_top2_rate: slice_hits
            .into_iter()
            .map(|(k, (h, t))| (k, round4(h as f64 / t.max(1) as f64)))
            .collect(),
    })
}

fn load_corpus(path: &Path) -> Result<Vec<Case>, String> {
    let file = fs::File::open(path).map_err(|e| format!("open {}: {e}", path.display()))?;
    let mut cases = Vec::new();
    for line in BufReader::new(file).lines() {
        let line = line.map_err(|e| e.to_string())?;
        if line.trim().is_empty() || line.starts_with('#') {
            continue;
        }
        let parts: Vec<&str> = line.split('\t').collect();
        if parts.len() < 3 {
            continue;
        }
        cases.push(Case {
            slice: parts[0].to_owned(),
            pinyin: parts[1].to_owned(),
            expected: parts[2].to_owned(),
            context: parts.get(3).copied().unwrap_or("").to_owned(),
        });
    }
    if cases.is_empty() {
        return Err("corpus is empty".into());
    }
    Ok(cases)
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut lexicon: Option<PathBuf> = None;
    let mut extra_mmap: Option<PathBuf> = None;
    let mut corpus: Option<PathBuf> = None;
    let mut cloud_addr: Option<String> = None;
    let mut cloud_token_env = "CLOUD_IME_BEARER_TOKEN".to_owned();
    let mut cloud_sample = 500_usize;
    let mut out_path: Option<PathBuf> = None;

    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--lexicon" => lexicon = Some(PathBuf::from(args.next().ok_or("missing --lexicon")?)),
            "--extra-mmap" => {
                extra_mmap = Some(PathBuf::from(args.next().ok_or("missing --extra-mmap")?))
            }
            "--corpus" => corpus = Some(PathBuf::from(args.next().ok_or("missing --corpus")?)),
            "--cloud-addr" => cloud_addr = Some(args.next().ok_or("missing --cloud-addr")?),
            "--cloud-token-env" => {
                cloud_token_env = args.next().ok_or("missing --cloud-token-env")?
            }
            "--cloud-sample" => {
                cloud_sample = args.next().ok_or("missing --cloud-sample")?.parse()?
            }
            "--out" => out_path = Some(PathBuf::from(args.next().ok_or("missing --out")?)),
            _ => {
                return Err(
                    "usage: cloud-ime-eval --lexicon DIR --corpus TSV [--extra-mmap DIR] [--cloud-addr HOST:PORT] [--cloud-token-env VAR] [--cloud-sample N] [--out JSON]"
                        .into(),
                )
            }
        }
    }

    let lexicon = lexicon.ok_or("--lexicon required")?;
    let corpus_path = corpus.ok_or("--corpus required")?;
    let cases = load_corpus(&corpus_path)?;
    eprintln!(
        "loaded {} eval cases from {}",
        cases.len(),
        corpus_path.display()
    );

    let local_base = eval_local(&lexicon, None, &cases)?;
    eprintln!(
        "col1 local_base: top1={:.2}% top2={:.2}% p50={:.2}ms p95={:.2}ms",
        local_base.overall.top1_rate * 100.0,
        local_base.overall.top2_rate * 100.0,
        local_base.overall.p50_ms,
        local_base.overall.p95_ms
    );

    let local_plus_extra_mmap = if let Some(extra) = extra_mmap.as_deref() {
        let report = eval_local(&lexicon, Some(extra), &cases)?;
        eprintln!(
            "col2 local+extra_mmap: top1={:.2}% top2={:.2}% p50={:.2}ms p95={:.2}ms",
            report.overall.top1_rate * 100.0,
            report.overall.top2_rate * 100.0,
            report.overall.p50_ms,
            report.overall.p95_ms
        );
        Some(report)
    } else {
        None
    };

    let cloud_slot0_slot1 = if let Some(addr) = cloud_addr.as_deref() {
        let token = std::env::var(&cloud_token_env).unwrap_or_default();
        let report = eval_cloud(
            &lexicon,
            extra_mmap.as_deref(),
            &cases,
            addr,
            &token,
            cloud_sample,
        )?;
        eprintln!(
            "col3 cloud (n={}, err={}): slot0_top1={:.2}% slot0+slot1_top2={:.2}% cloud_top1={:.2}% srv_p95={:.2}ms",
            report.total,
            report.errors,
            report.slot0_top1_rate * 100.0,
            report.slot0_slot1_top2_rate * 100.0,
            report.cloud_top1_rate * 100.0,
            report.server_p95_ms
        );
        Some(report)
    } else {
        None
    };

    let scorecard = Scorecard {
        corpus_path: corpus_path.display().to_string(),
        corpus_cases: cases.len(),
        local_base,
        local_plus_extra_mmap,
        cloud_slot0_slot1,
    };
    let json = serde_json::to_string_pretty(&scorecard)?;
    if let Some(out) = out_path {
        if let Some(parent) = out.parent() {
            fs::create_dir_all(parent)?;
        }
        let tmp = out.with_extension(format!("tmp.{}", std::process::id()));
        fs::write(&tmp, &json)?;
        fs::rename(&tmp, &out)?;
    }
    println!("{json}");
    Ok(())
}
