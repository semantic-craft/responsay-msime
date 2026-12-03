mod protocol;
use axum::{
    body::to_bytes,
    extract::{Request, State},
    http::StatusCode,
    routing::{get, post},
    Json, Router,
};
use lru::LruCache;
use msime_engine::{assets, Command, RuntimePaths, SchemeSet, SchemeType, Session, SessionOptions};
use protocol::{Answer, Candidate, Health, Query};
use std::{
    collections::HashSet,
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
struct App {
    session: Mutex<Session>,
    permits: Arc<Semaphore>,
    cache: Mutex<LruCache<CacheKey, Vec<Candidate>>>,
    epoch: AtomicU64,
    terms: AtomicUsize,
    token: Option<[u8; 32]>,
    timeout: Duration,
}
type Failure = (StatusCode, &'static str);
const INTERNAL: Failure = (StatusCode::SERVICE_UNAVAILABLE, "unavailable");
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
    Ok(Json(Health {
        status: "ok",
        lexicon_loaded: true,
        reranker_mode: "engine_native",
        trending_terms_count: app.terms.load(Ordering::Acquire),
        cache_entries: app.cache.lock().map_err(|_| INTERNAL)?.len(),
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
    tokio::time::timeout(budget, async move {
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
                .permits
                .clone()
                .acquire_owned()
                .await
                .map_err(|_| INTERNAL)?;
            let worker = app.clone();
            let (cache_key, rows) = tokio::task::spawn_blocking(move || {
                let _permit = permit;
                let mut session = worker.session.lock().map_err(|_| INTERNAL)?;
                let cache_key = key(&query, worker.epoch.load(Ordering::Acquire));
                session.command(Command::Cancel);
                session.reset_context();
                session.set_rescoring_context(&query.context);
                session.set_sentence_pool(6);
                for byte in query.pinyin.to_ascii_lowercase().replace(' ', "'").bytes() {
                    session.character_with_defer(byte, false, true);
                }
                session.flush_deferred_candidates();
                let mut candidates = session.snapshot().candidates;
                if candidates.first().is_some_and(|r| {
                    r.sentence_association
                        && r.canonical_pinyin.replace('\'', "")
                            == query.pinyin.replace(['\'', ' '], "").to_ascii_lowercase()
                }) {
                    session.set_sentence_pool(64);
                    session.recompute_candidates();
                    candidates = session.snapshot().candidates;
                }
                let mut rows = Vec::new();
                let mut output_bytes = 0;
                // 词典、热词与英文候选保留原位；仅在连续整句区块内提升不同分词结构。
                let mut shapes = HashSet::new();
                let (mut group, mut previous) = (0, false);
                let mut ranked: Vec<_> = candidates
                    .into_iter()
                    .map(|row| {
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
                        ((group, sentence && !shapes.insert(shape)), row)
                    })
                    .collect();
                ranked.sort_by_key(|(rank, _)| *rank);
                for (_, row) in ranked {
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
                session.command(Command::Cancel);
                session.reset_context();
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
        let answer = Answer {
            candidates: rows,
            latency_ms: started.elapsed().as_secs_f64() * 1000.0,
            source: "msime-engine",
            cache_hit,
        };
        if serde_json::to_vec(&answer).map_err(|_| INTERNAL)?.len() > 4096 {
            return Err(INTERNAL);
        }
        Ok(Json(answer))
    })
    .await
    .map_err(|_| (StatusCode::GATEWAY_TIMEOUT, "timeout"))?
}
fn trending(path: &Path) -> Result<(String, usize), Box<dyn std::error::Error + Send + Sync>> {
    let mut bytes = Vec::new();
    std::fs::File::open(path)?
        .take(524_289)
        .read_to_end(&mut bytes)?;
    if bytes.len() > 524_288 {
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
    if json.len() > 524_288 {
        return Err("trending overlay too large".into());
    }
    Ok((json, count))
}
fn reload(app: &App, path: &Path) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    let (json, count) = trending(path)?;
    let mut session = app.session.lock().map_err(|_| "session unavailable")?;
    // 公开 API 内部原子替换 SharedUserOverlay；同一锁内发布 epoch，避免新词落进旧缓存。
    session.set_user_overlay_json(&json)?;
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
#[tokio::main(worker_threads = 2)]
async fn main() -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    #[cfg(unix)]
    let hup = tokio::signal::unix::signal(tokio::signal::unix::SignalKind::hangup())?;
    let mut listen = "127.0.0.1:8787".to_owned();
    let mut overlay = None;
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--listen" => listen = args.next().ok_or("missing listen address")?,
            "--trending-tsv" => {
                overlay = Some(PathBuf::from(args.next().ok_or("missing TSV path")?))
            }
            _ => {
                return Err(
                    "usage: cloud-ime-server [--listen ADDRESS] [--trending-tsv PATH]".into(),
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
    let timeout = std::env::var("CLOUD_IME_TIMEOUT_MS").map_or(Ok(120_u64), |s| s.parse())?;
    if !(1..=5000).contains(&timeout) {
        return Err("invalid timeout configuration".into());
    }
    let app = tokio::task::spawn_blocking(move || {
        if !has_lexicon(&lexicon) {
            return Err("missing lexicon".into());
        }
        let paths = RuntimePaths {
            resources: lexicon.clone(),
            dictionaries: lexicon.clone(),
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
        let mut session = Session::new(options)?;
        session.set_sentence_pool(6);
        // 预热引擎静态表和首轮查词，均发生在监听之前。
        msime_engine::warm_quanpin_autocorrect();
        for byte in b"nihao" {
            session.character_with_defer(*byte, false, true);
        }
        session.flush_deferred_candidates();
        session.command(Command::Cancel);
        Ok::<_, Box<dyn std::error::Error + Send + Sync>>(Arc::new(App {
            session: Mutex::new(session),
            permits: Arc::new(Semaphore::new(1)),
            cache: Mutex::new(LruCache::new(NonZeroUsize::new(16_384).unwrap())),
            epoch: AtomicU64::new(0),
            terms: AtomicUsize::new(0),
            token: token.map(|s| protocol::token_digest(s.as_bytes())),
            timeout: Duration::from_millis(timeout),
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
    use super::has_lexicon;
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
}
