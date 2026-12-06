mod protocol;
use axum::{
    body::to_bytes,
    extract::{Request, State},
    http::StatusCode,
    routing::{get, post},
    Json, Router,
};
use lru::LruCache;
use msime_engine::{
    assets, Command, RuntimePaths, SchemeSet, SchemeType, Session, SessionOptions,
};
use protocol::{Answer, Candidate, Health, Query};
use std::{
    collections::{HashSet, VecDeque},
    io::Read,
    num::NonZeroUsize,
    path::{Path, PathBuf},
    sync::{
        atomic::{AtomicU64, AtomicUsize, Ordering},
        Arc, Mutex,
    },
    time::{Duration, Instant},
};
use tokio::sync::Semaphore;

type CacheKey = (String, protocol::Scheme, String, u64, u64);
type Failure = (StatusCode, &'static str);
const INTERNAL: Failure = (StatusCode::SERVICE_UNAVAILABLE, "unavailable");
const DEFAULT_TIMEOUT_MS: u64 = 220;
const DEFAULT_POOL_SIZE: usize = 2;
const DEFAULT_ORT_THREADS: usize = 2;
const DEFAULT_RERANK_POOL: usize = 16;
const METRICS_WINDOW: usize = 256;

struct LatencyMetrics {
    requests_total: AtomicU64,
    recent_ms: Mutex<VecDeque<f64>>,
}

impl LatencyMetrics {
    fn new() -> Self {
        Self {
            requests_total: AtomicU64::new(0),
            recent_ms: Mutex::new(VecDeque::with_capacity(METRICS_WINDOW)),
        }
    }

    fn record(&self, ms: f64) {
        self.requests_total.fetch_add(1, Ordering::Relaxed);
        if let Ok(mut window) = self.recent_ms.lock() {
            if window.len() == METRICS_WINDOW {
                window.pop_front();
            }
            window.push_back(ms);
        }
    }

    fn snapshot(&self) -> (u64, f64, f64) {
        let total = self.requests_total.load(Ordering::Relaxed);
        let Ok(window) = self.recent_ms.lock() else {
            return (total, 0.0, 0.0);
        };
        if window.is_empty() {
            return (total, 0.0, 0.0);
        }
        let mut sorted: Vec<f64> = window.iter().copied().collect();
        sorted.sort_by(f64::total_cmp);
        let p50 = percentile(&sorted, 50);
        let p95 = percentile(&sorted, 95);
        (total, p50, p95)
    }
}

fn percentile(sorted: &[f64], p: usize) -> f64 {
    let index = (sorted.len() * p).div_ceil(100).saturating_sub(1);
    sorted[index.min(sorted.len() - 1)]
}

struct Worker {
    session: Session,
    #[cfg(feature = "onnx-rerank")]
    reranker: Option<msime_onnx_rerank::OnnxScorer>,
}

struct WorkerPool {
    workers: Vec<Mutex<Worker>>,
    available: Mutex<Vec<usize>>,
    permits: Arc<Semaphore>,
}

impl WorkerPool {
    fn new(workers: Vec<Worker>) -> Self {
        let size = workers.len();
        Self {
            workers: workers.into_iter().map(Mutex::new).collect(),
            available: Mutex::new((0..size).rev().collect()),
            permits: Arc::new(Semaphore::new(size)),
        }
    }

    fn size(&self) -> usize {
        self.workers.len()
    }

    fn checkout(&self) -> Result<usize, Failure> {
        self.available
            .lock()
            .map_err(|_| INTERNAL)?
            .pop()
            .ok_or(INTERNAL)
    }

    fn checkin(&self, index: usize) {
        if let Ok(mut available) = self.available.lock() {
            available.push(index);
        }
    }

    fn reload_overlay(&self, json: &str) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
        // 固定按升序持有全部 worker 锁，确保热词切换与 epoch 递增原子的同时避免死锁。
        let mut guards = Vec::with_capacity(self.workers.len());
        for worker in &self.workers {
            guards.push(worker.lock().map_err(|_| "session unavailable")?);
        }
        for guard in &mut guards {
            guard.session.set_user_overlay_json(json)?;
        }
        Ok(())
    }
}

struct WorkerSlotGuard<'a> {
    pool: &'a WorkerPool,
    index: usize,
}

impl Drop for WorkerSlotGuard<'_> {
    fn drop(&mut self) {
        self.pool.checkin(self.index);
    }
}

struct App {
    pool: WorkerPool,
    cache: Mutex<LruCache<CacheKey, Vec<Candidate>>>,
    epoch: AtomicU64,
    terms: AtomicUsize,
    token: Option<[u8; 32]>,
    timeout: Duration,
    rerank_pool: usize,
    reranker_mode: &'static str,
    metrics: LatencyMetrics,
}

#[cfg(feature = "onnx-rerank")]
struct SnapshotOrderRows<'a> {
    snapshot: &'a msime_engine::SessionSnapshot,
}

#[cfg(feature = "onnx-rerank")]
impl<'a> msime_engine::ordering::OrderRowSource<'a> for SnapshotOrderRows<'a> {
    fn len(&self) -> usize {
        self.snapshot.candidates.len()
    }

    fn get(&self, index: usize) -> msime_engine::ordering::OrderRow<'a> {
        let row = &self.snapshot.candidates[index];
        msime_engine::ordering::OrderRow {
            text: row.word.as_str(),
            source: row.source as u8,
            answers_key: self
                .snapshot
                .candidate_answers_key
                .get(index)
                .copied()
                .unwrap_or(false),
            corrected: !row.corrected_from.is_empty(),
        }
    }

    fn static_evidence(&self, index: usize) -> Option<msime_engine::ordering::StaticEvidence> {
        self.snapshot.candidates.get(index)?.static_evidence()
    }

    fn contest(&self, index: usize) -> u8 {
        self.snapshot
            .candidate_contest
            .get(index)
            .copied()
            .unwrap_or(msime_engine::ordering::CONTEST_NONE)
    }
}

fn key(query: &Query, epoch: u64) -> CacheKey {
    (
        query.pinyin.clone(),
        query.scheme,
        query.context.clone(),
        epoch,
        query.limit,
    )
}

async fn health(State(app): State<Arc<App>>) -> Result<Json<Health>, Failure> {
    let (requests_total, latency_p50_ms, latency_p95_ms) = app.metrics.snapshot();
    Ok(Json(Health {
        status: "ok",
        lexicon_loaded: true,
        reranker_mode: app.reranker_mode,
        trending_terms_count: app.terms.load(Ordering::Acquire),
        cache_entries: app.cache.lock().map_err(|_| INTERNAL)?.len(),
        pool_size: app.pool.size(),
        requests_total,
        latency_p50_ms,
        latency_p95_ms,
    }))
}

async fn candidates(
    State(app): State<Arc<App>>,
    request: Request,
) -> Result<Json<Answer>, Failure> {
    let started = Instant::now();
    if let Some(token) = &app.token {
        let supplied = request
            .headers()
            .get("authorization")
            .and_then(|h| h.to_str().ok())
            .and_then(|h| h.strip_prefix("Bearer "))
            .unwrap_or("");
        if !protocol::authorized(token, supplied.as_bytes()) {
            return Err((StatusCode::UNAUTHORIZED, "unauthorized"));
        }
    }
    let budget = app.timeout;
    let metrics_app = app.clone();
    let result = tokio::time::timeout(budget, async move {
        let bytes = to_bytes(request.into_body(), 16 * 1024)
            .await
            .map_err(|_| (StatusCode::BAD_REQUEST, "invalid_request"))?;
        let query = serde_json::from_slice::<Query>(&bytes)
            .ok()
            .and_then(|q| q.validate().ok())
            .ok_or((StatusCode::BAD_REQUEST, "invalid_request"))?;
        let cache_key = key(&query, app.epoch.load(Ordering::Acquire));
        let cached = app
            .cache
            .lock()
            .map_err(|_| INTERNAL)?
            .get(&cache_key)
            .cloned();
        let cache_hit = cached.is_some();
        let rows = if let Some(rows) = cached {
            rows
        } else {
            let permit = app
                .pool
                .permits
                .clone()
                .acquire_owned()
                .await
                .map_err(|_| INTERNAL)?;
            let worker_app = app.clone();
            let (cache_key, rows) = tokio::task::spawn_blocking(move || {
                let _permit = permit;
                let slot = worker_app.pool.checkout()?;
                let _slot_guard = WorkerSlotGuard {
                    pool: &worker_app.pool,
                    index: slot,
                };
                let mut worker = worker_app.pool.workers[slot].lock().map_err(|_| INTERNAL)?;
                let cache_key = key(&query, worker_app.epoch.load(Ordering::Acquire));
                let rows = decode_candidates(&mut worker, &query, worker_app.rerank_pool)?;
                Ok::<_, Failure>((cache_key, rows))
            })
            .await
            .map_err(|_| INTERNAL)??;
            app.cache
                .lock()
                .map_err(|_| INTERNAL)?
                .put(cache_key, rows.clone());
            rows
        };
        let latency_ms = started.elapsed().as_secs_f64() * 1000.0;
        let answer = Answer {
            candidates: rows,
            latency_ms,
            source: "msime-engine",
            cache_hit,
        };
        if serde_json::to_vec(&answer).map_err(|_| INTERNAL)?.len() > 4096 {
            return Err(INTERNAL);
        }
        Ok(Json(answer))
    })
    .await
    .map_err(|_| (StatusCode::GATEWAY_TIMEOUT, "timeout"))?;
    if let Ok(Json(answer)) = &result {
        metrics_app.metrics.record(answer.latency_ms);
    }
    result
}

fn prioritize_sentence_shapes(snapshot: &mut msime_engine::SessionSnapshot) {
    // 词典、热词与英文候选保留原位；仅在连续整句区块内提升不同分词结构，
    // 使其在进入 ONNX 有限比较池之前不被同结构同音变体挤出。
    let mut shapes = HashSet::new();
    let (mut group, mut previous) = (0_usize, false);
    let mut keyed: Vec<((usize, bool), usize)> = snapshot
        .candidates
        .iter()
        .enumerate()
        .map(|(index, row)| {
            let sentence = row.sentence_association || !row.sentence_words.is_empty();
            if sentence != previous {
                group += 1;
                shapes.clear();
            }
            previous = sentence;
            let shape: Vec<_> = row
                .sentence_words
                .iter()
                .map(|s| s.chars().count())
                .collect();
            ((group, sentence && !shapes.insert(shape)), index)
        })
        .collect();
    keyed.sort_by_key(|(rank, _)| *rank);
    let order: Vec<usize> = keyed.into_iter().map(|(_, index)| index).collect();
    let count = snapshot.candidates.len();
    msime_engine::ordering::apply_order(&mut snapshot.candidates, &order);
    if snapshot.candidate_answers_key.len() == count {
        msime_engine::ordering::apply_order(&mut snapshot.candidate_answers_key, &order);
    }
    if snapshot.candidate_contest.len() == count {
        msime_engine::ordering::apply_order(&mut snapshot.candidate_contest, &order);
    }
}

fn decode_candidates(
    worker: &mut Worker,
    query: &Query,
    rerank_pool: usize,
) -> Result<Vec<Candidate>, Failure> {
    worker.session.command(Command::Cancel);
    worker.session.reset_context();
    worker.session.set_rescoring_context(&query.context);
    worker.session.set_sentence_pool(6);
    for byte in query.pinyin.to_ascii_lowercase().replace(' ', "'").bytes() {
        worker.session.character_with_defer(byte, false, true);
    }
    worker.session.flush_deferred_candidates();
    let mut snapshot = worker.session.snapshot();
    if snapshot.candidates.first().is_some_and(|r| {
        r.sentence_association
            && r.canonical_pinyin.replace('\'', "")
                == query.pinyin.replace(['\'', ' '], "").to_ascii_lowercase()
    }) {
        worker.session.set_sentence_pool(64);
        worker.session.recompute_candidates();
        snapshot = worker.session.snapshot();
    }

    prioritize_sentence_shapes(&mut snapshot);

    #[cfg(not(feature = "onnx-rerank"))]
    let _ = rerank_pool;
    #[cfg(feature = "onnx-rerank")]
    if let Some(reranker) = worker.reranker.as_mut() {
        let rows = SnapshotOrderRows {
            snapshot: &snapshot,
        };
        if let Some(promote) = msime_engine::ordering::rerank_pick_within(
            reranker,
            &query.context,
            snapshot.scheme as u8,
            snapshot.answered_by_pinyin_fallback,
            &rows,
            rerank_pool,
        ) {
            msime_engine::ordering::rotate_to_front(&mut snapshot.candidates, promote);
        }
    }

    let mut rows = Vec::new();
    let mut output_bytes = 0;
    for row in snapshot.candidates {
        let candidate = Candidate {
            text: row.word.to_string(),
            pinyin: if row.canonical_pinyin.is_empty() {
                row.pinyin.to_string()
            } else {
                row.canonical_pinyin.to_string()
            },
            score: row.weight,
        };
        if !candidate.valid() {
            continue;
        }
        let size = serde_json::to_vec(&candidate).map_err(|_| INTERNAL)?.len() + 1;
        if output_bytes + size > 3800 {
            continue;
        }
        output_bytes += size;
        rows.push(candidate);
        if rows.len() >= query.limit as usize {
            break;
        }
    }
    worker.session.command(Command::Cancel);
    worker.session.reset_context();
    Ok(rows)
}

fn trending(path: &Path) -> Result<(String, usize), Box<dyn std::error::Error + Send + Sync>> {
    const MAX_TSV_BYTES: usize = 524_288;
    const MAX_OVERLAY_JSON_BYTES: usize = 524_288;
    let mut bytes = Vec::new();
    std::fs::File::open(path)?
        .take((MAX_TSV_BYTES + 1) as u64)
        .read_to_end(&mut bytes)?;
    if bytes.len() > MAX_TSV_BYTES {
        return Err("trending file too large".into());
    }
    let mut entries = Vec::new();
    for line in std::str::from_utf8(&bytes)?
        .lines()
        .filter(|s| !s.trim().is_empty())
    {
        let fields: Vec<_> = line.split('\t').collect();
        if fields.len() != 3
            || !protocol::printable(fields[0], 128)
            || !fields[0]
                .bytes()
                .all(|b| b.is_ascii_lowercase() || b == b'\'')
            || fields[1].is_empty()
            || fields[1].len() > 512
            || fields[1].chars().any(char::is_control)
        {
            return Err("invalid trending row".into());
        }
        let weight: i64 = fields[2].parse()?;
        if weight <= 0 || entries.len() >= 8192 {
            return Err("invalid trending weight/count".into());
        }
        entries.push(serde_json::json!({"dictionary":"pinyin", "key":fields[0],
            "value":fields[1], "weight":weight, "operation":"upsert"}));
    }
    let count = entries.len();
    let json = serde_json::json!({"version":1,"entries":entries}).to_string();
    if json.len() > MAX_OVERLAY_JSON_BYTES {
        return Err("trending overlay too large".into());
    }
    Ok((json, count))
}

fn reload(app: &App, path: &Path) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    let (json, count) = trending(path)?;
    app.pool.reload_overlay(&json)?;
    app.terms.store(count, Ordering::Release);
    app.epoch.fetch_add(1, Ordering::AcqRel);
    Ok(())
}

fn stamp(path: &Path) -> Option<(std::time::SystemTime, u64)> {
    std::fs::metadata(path)
        .ok()
        .and_then(|m| m.modified().ok().map(|t| (t, m.len())))
}

async fn watch_trending(
    app: Arc<App>,
    path: PathBuf,
    mut previous: Option<(std::time::SystemTime, u64)>,
    #[cfg(unix)] mut hup: tokio::signal::unix::Signal,
) {
    loop {
        #[cfg(unix)]
        let signaled = tokio::select! {
            _ = tokio::time::sleep(Duration::from_millis(500)) => false,
            _ = hup.recv() => true,
        };
        #[cfg(not(unix))]
        let signaled = {
            tokio::time::sleep(Duration::from_millis(500)).await;
            false
        };
        let app = app.clone();
        let path = path.clone();
        if let Ok(next) = tokio::task::spawn_blocking(move || {
            let stamp = stamp(&path);
            if (signaled || stamp != previous) && reload(&app, &path).is_err() {
                eprintln!("trending reload rejected");
            }
            stamp
        })
        .await
        {
            previous = next;
        }
    }
}

fn parse_bounded_usize(
    name: &str,
    default: usize,
    min: usize,
    max: usize,
) -> Result<usize, Box<dyn std::error::Error + Send + Sync>> {
    let value = std::env::var(name).map_or(Ok(default), |s| s.parse::<usize>())?;
    if !(min..=max).contains(&value) {
        return Err(format!("invalid {name} configuration").into());
    }
    Ok(value)
}

#[cfg(feature = "onnx-rerank")]
fn resolve_rerank_dir(explicit: Option<&Path>, lexicon: &Path) -> Option<PathBuf> {
    let candidate = explicit
        .map(Path::to_path_buf)
        .unwrap_or_else(|| lexicon.join("rerank-model"));
    let ready = ["lm_step.ort", "model.json", "vocab.json"]
        .into_iter()
        .all(|name| candidate.join(name).is_file());
    ready.then_some(candidate)
}

#[cfg(feature = "onnx-rerank")]
fn load_onnx_reranker(
    dir: &Path,
    threads: usize,
    rerank_pool: usize,
) -> Result<(msime_onnx_rerank::OnnxScorer, &'static str), Box<dyn std::error::Error + Send + Sync>>
{
    let model_json = std::fs::read_to_string(dir.join("model.json"))?;
    let vocab_json = std::fs::read_to_string(dir.join("vocab.json"))?;
    let info: msime_onnx_rerank::ModelInfo = serde_json::from_str(&model_json)?;
    let mode = if info.layers >= 8 && info.width >= 448 {
        "onnx_large"
    } else {
        "onnx_small"
    };
    let mut scorer = msime_onnx_rerank::OnnxScorer::load_file(
        &dir.join("lm_step.ort"),
        &model_json,
        &vocab_json,
        threads,
        true,
    )?;
    scorer.set_sentence_pool(rerank_pool);
    Ok((scorer, mode))
}

fn build_session(lexicon: &Path) -> Result<Session, Box<dyn std::error::Error + Send + Sync>> {
    let paths = RuntimePaths {
        resources: lexicon.to_path_buf(),
        dictionaries: lexicon.to_path_buf(),
        user_data: lexicon.join("cloud-unused-user"),
        cache: lexicon.join("cloud-unused-cache"),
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
    options.sentence_association.neural_keyboard =
        lexicon.join("sentence-model.safetensors").is_file();
    Ok(Session::new(options)?)
}

#[tokio::main(worker_threads = 2)]
async fn main() -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    #[cfg(unix)]
    let hup = tokio::signal::unix::signal(tokio::signal::unix::SignalKind::hangup())?;
    let mut listen = "127.0.0.1:8787".to_owned();
    let mut overlay = None;
    let mut rerank_model_dir = std::env::var_os("CLOUD_IME_RERANK_MODEL_DIR").map(PathBuf::from);
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--listen" => listen = args.next().ok_or("missing listen address")?,
            "--trending-tsv" => {
                overlay = Some(PathBuf::from(args.next().ok_or("missing TSV path")?))
            }
            "--rerank-model-dir" => {
                rerank_model_dir = Some(PathBuf::from(
                    args.next().ok_or("missing rerank model dir")?,
                ))
            }
            _ => {
                return Err(
                    "usage: cloud-ime-server [--listen ADDRESS] [--trending-tsv PATH] [--rerank-model-dir PATH]"
                        .into(),
                )
            }
        }
    }
    let lexicon = std::fs::canonicalize(
        std::env::var_os("MSIME_LEXICON_DIR").ok_or("MSIME_LEXICON_DIR required")?,
    )?;
    let token = std::env::var_os("CLOUD_IME_BEARER_TOKEN")
        .map(|s| s.into_string().map_err(|_| "invalid bearer configuration"))
        .transpose()?;
    if token
        .as_ref()
        .is_some_and(|s| !protocol::printable(s, 4096) || s.contains(' '))
    {
        return Err("invalid bearer configuration".into());
    }
    let timeout =
        std::env::var("CLOUD_IME_TIMEOUT_MS").map_or(Ok(DEFAULT_TIMEOUT_MS), |s| s.parse())?;
    if !(1..=5000).contains(&timeout) {
        return Err("invalid timeout configuration".into());
    }
    let pool_size = parse_bounded_usize("CLOUD_IME_POOL_SIZE", DEFAULT_POOL_SIZE, 1, 8)?;
    let ort_threads = parse_bounded_usize("CLOUD_IME_ORT_THREADS", DEFAULT_ORT_THREADS, 1, 8)?;
    let rerank_pool = parse_bounded_usize(
        "CLOUD_IME_RERANK_POOL",
        DEFAULT_RERANK_POOL,
        msime_engine::ordering::SENTENCE_POOL,
        msime_engine::ordering::MAX_SENTENCE_POOL,
    )?;
    let _ = (&rerank_model_dir, ort_threads);

    let app = tokio::task::spawn_blocking(move || {
        if !has_lexicon(&lexicon) {
            return Err("missing lexicon".into());
        }
        #[cfg(feature = "onnx-rerank")]
        let resolved_rerank = resolve_rerank_dir(rerank_model_dir.as_deref(), &lexicon);
        #[cfg_attr(not(feature = "onnx-rerank"), allow(unused_mut))]
        let mut reranker_mode = "engine_native";
        let mut workers = Vec::with_capacity(pool_size);
        msime_engine::warm_quanpin_autocorrect();
        for _ in 0..pool_size {
            let session = build_session(&lexicon)?;
            #[cfg(feature = "onnx-rerank")]
            let reranker = if let Some(dir) = resolved_rerank.as_deref() {
                let (scorer, mode) = load_onnx_reranker(dir, ort_threads, rerank_pool)?;
                reranker_mode = mode;
                Some(scorer)
            } else {
                None
            };
            let mut worker = Worker {
                session,
                #[cfg(feature = "onnx-rerank")]
                reranker,
            };
            // 预热引擎静态表、ONNX 会话与首轮查词，均发生在监听之前。
            let warmup = Query {
                pinyin: "nihao".into(),
                raw: "nihao".into(),
                scheme: protocol::Scheme::Quanpin,
                segments: Vec::new(),
                limit: 8,
                context: String::new(),
                client_req: None,
            };
            let _ = decode_candidates(&mut worker, &warmup, rerank_pool);
            workers.push(worker);
        }
        Ok::<_, Box<dyn std::error::Error + Send + Sync>>(Arc::new(App {
            pool: WorkerPool::new(workers),
            cache: Mutex::new(LruCache::new(NonZeroUsize::new(16_384).unwrap())),
            epoch: AtomicU64::new(0),
            terms: AtomicUsize::new(0),
            token: token.map(|s| protocol::token_digest(s.as_bytes())),
            timeout: Duration::from_millis(timeout),
            rerank_pool,
            reranker_mode,
            metrics: LatencyMetrics::new(),
        }))
    })
    .await??;
    if let Some(path) = overlay {
        let initial = app.clone();
        let initial_path = path.clone();
        let (result, stamp) = tokio::task::spawn_blocking(move || {
            let stamp = stamp(&initial_path);
            (reload(&initial, &initial_path), stamp)
        })
        .await?;
        result?;
        tokio::spawn(watch_trending(
            app.clone(),
            path,
            stamp,
            #[cfg(unix)]
            hup,
        ));
    }
    let router = Router::new()
        .route("/healthz", get(health))
        .route("/v1/ime/cloud-candidates", post(candidates))
        .with_state(app);
    let listener = tokio::net::TcpListener::bind(listen).await?;
    println!("listening {}", listener.local_addr()?);
    axum::serve(listener, router).await?;
    Ok(())
}

fn has_lexicon(lexicon: &Path) -> bool {
    [assets::MAIN_DICTIONARY, assets::ENGLISH_DICTIONARY]
        .into_iter()
        .all(|name| {
            let path = lexicon.join(name);
            path.with_extension("mmap").is_file() || path.is_file()
        })
}

#[cfg(test)]
mod tests {
    use super::{has_lexicon, LatencyMetrics};
    use std::fs::{create_dir, write};

    #[test]
    fn lexicon_accepts_mmap_sqlite_and_mixed_formats() {
        for pinyin in ["msime-pinyin.mmap", "msime-pinyin.db"] {
            for english in ["msime-english.mmap", "msime-english.db"] {
                let lexicon = tempfile::tempdir().unwrap();
                write(lexicon.path().join(pinyin), []).unwrap();
                assert!(!has_lexicon(lexicon.path()));
                create_dir(lexicon.path().join(english)).unwrap();
                assert!(!has_lexicon(lexicon.path()));
                std::fs::remove_dir(lexicon.path().join(english)).unwrap();
                write(lexicon.path().join(english), []).unwrap();
                assert!(has_lexicon(lexicon.path()), "{pinyin} + {english}");
            }
        }
    }

    #[test]
    fn latency_metrics_tracks_total_and_percentiles() {
        let metrics = LatencyMetrics::new();
        assert_eq!(metrics.snapshot(), (0, 0.0, 0.0));
        for i in 1..=100 {
            metrics.record(i as f64);
        }
        let (total, p50, p95) = metrics.snapshot();
        assert_eq!(total, 100);
        assert_eq!(p50, 50.0);
        assert_eq!(p95, 95.0);
    }
}
