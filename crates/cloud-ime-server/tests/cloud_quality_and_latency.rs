use serde_json::{json, Value};
use std::io::{Read, Write};
use std::net::{SocketAddr, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

static TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

struct Server {
    child: Child,
    address: SocketAddr,
    _work: tempfile::TempDir,
    trending: PathBuf,
}
impl Drop for Server {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}
impl Server {
    fn start(lexicon: Option<&Path>, timeout: u64) -> Self {
        Self::start_config(lexicon, timeout, Some("synthetic-test-token"))
    }
    fn start_config(lexicon: Option<&Path>, timeout: u64, token: Option<&str>) -> Self {
        let work = tempfile::tempdir().unwrap();
        let lexicon = lexicon.map(Path::to_path_buf).unwrap_or_else(|| {
            let path = work.path().join("lexicon");
            std::fs::create_dir(&path).unwrap();
            let db = rusqlite::Connection::open(path.join("msime-pinyin.db")).unwrap();
            db.execute_batch(
                "CREATE TABLE tbl_1_n(key TEXT,jp TEXT,value TEXT,weight INTEGER);
                INSERT INTO tbl_1_n VALUES('ni','n','你',100);
                INSERT INTO tbl_1_n VALUES('ni','n','拟',80);
                CREATE TABLE tbl_1_h(key TEXT,jp TEXT,value TEXT,weight INTEGER);
                INSERT INTO tbl_1_h VALUES('hao','h','好',100);
                INSERT INTO tbl_1_h VALUES('hao','h','号',80);
                CREATE TABLE tbl_2_n(key TEXT,jp TEXT,value TEXT,weight INTEGER);
                INSERT INTO tbl_2_n VALUES('ni''hao','nh','你好',1000);
                CREATE TABLE tbl_2_j(key TEXT,jp TEXT,value TEXT,weight INTEGER);
                INSERT INTO tbl_2_j VALUES('jin''tian','jt','今天',1000);
                CREATE TABLE tbl_2_r(key TEXT,jp TEXT,value TEXT,weight INTEGER);
                INSERT INTO tbl_2_r VALUES('ri''qi','rq','日期',1000);",
            )
            .unwrap();
            msime_engine::ensure_english_schema(&path.join("msime-english.db")).unwrap();
            rusqlite::Connection::open(path.join("msime-english.db"))
                .unwrap()
                .execute(
                    "INSERT INTO english_words(word,display,weight) VALUES('mac','Mac',80000000)",
                    [],
                )
                .unwrap();
            path
        });
        let trending = work.path().join("trending.tsv");
        std::fs::write(&trending, "").unwrap();
        let mut command = Command::new(env!("CARGO_BIN_EXE_cloud-ime-server"));
        command.env_remove("CLOUD_IME_BEARER_TOKEN");
        if let Some(token) = token {
            command.env("CLOUD_IME_BEARER_TOKEN", token);
        }
        let child = command
            .args(["--listen", "127.0.0.1:0", "--trending-tsv"])
            .arg(&trending)
            .env("MSIME_LEXICON_DIR", lexicon)
            .env("CLOUD_IME_TIMEOUT_MS", timeout.to_string())
            .stdout(Stdio::piped())
            .spawn()
            .unwrap();
        let mut server = Self {
            child,
            address: "127.0.0.1:0".parse().unwrap(),
            _work: work,
            trending,
        };
        let stdout = server.child.stdout.take().unwrap();
        let (tx, rx) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            use std::io::BufRead;
            let mut line = String::new();
            std::io::BufReader::new(stdout)
                .read_line(&mut line)
                .unwrap();
            let _ = tx.send(line);
        });
        let line = rx
            .recv_timeout(Duration::from_secs(30))
            .expect("服务启动超时");
        server.address = line
            .trim()
            .strip_prefix("listening ")
            .expect("服务未启动")
            .parse()
            .unwrap();
        server
    }
    fn post(&self, body: Value) -> Value {
        let (status, response) = request(
            self.address,
            "POST",
            Some(body.to_string()),
            Some("synthetic-test-token"),
        );
        assert_eq!(status, 200, "{response}");
        serde_json::from_str(&response).unwrap()
    }
    fn health(&self) -> Value {
        let (status, response) = request(self.address, "GET", None, None);
        assert_eq!(status, 200);
        serde_json::from_str(&response).unwrap()
    }
}
fn request(
    address: SocketAddr,
    method: &str,
    body: Option<String>,
    token: Option<&str>,
) -> (u16, String) {
    let mut stream = TcpStream::connect_timeout(&address, Duration::from_secs(2)).unwrap();
    stream
        .set_read_timeout(Some(Duration::from_secs(5)))
        .unwrap();
    stream.set_nodelay(true).unwrap();
    let body = body.unwrap_or_default();
    let auth = token
        .map(|s| format!("Authorization: Bearer {s}\r\n"))
        .unwrap_or_default();
    let path = if method == "GET" {
        "/healthz"
    } else {
        "/v1/ime/cloud-candidates"
    };
    let request = format!("{method} {path} HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\nContent-Type: application/json\r\n{auth}Content-Length: {}\r\n\r\n{body}", body.len());
    stream.write_all(request.as_bytes()).unwrap();
    let mut response = String::new();
    stream.read_to_string(&mut response).unwrap();
    let (headers, body) = response.split_once("\r\n\r\n").unwrap();
    let status = headers.split_whitespace().nth(1).unwrap().parse().unwrap();
    (status, body.to_owned())
}
fn cached_request(stream: &mut TcpStream, body: &str) -> Value {
    use std::io::BufRead;
    let request = format!("POST /v1/ime/cloud-candidates HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nAuthorization: Bearer synthetic-test-token\r\nContent-Length: {}\r\n\r\n{body}", body.len());
    stream.write_all(request.as_bytes()).unwrap();
    let mut reader = std::io::BufReader::new(stream);
    let mut status = String::new();
    reader.read_line(&mut status).unwrap();
    assert!(status.starts_with("HTTP/1.1 200"), "{status}");
    let mut length = None;
    loop {
        let mut line = String::new();
        assert!(reader.read_line(&mut line).unwrap() > 0);
        if line == "\r\n" {
            break;
        }
        if let Some((name, value)) = line.split_once(':') {
            if name.eq_ignore_ascii_case("content-length") {
                length = Some(value.trim().parse::<usize>().unwrap());
            }
        }
    }
    let mut bytes = vec![0; length.expect("JSON 响应须带长度")];
    reader.read_exact(&mut bytes).unwrap();
    serde_json::from_slice(&bytes).unwrap()
}
fn query(pinyin: &str) -> Value {
    json!({"pinyin":pinyin,"raw":pinyin,"scheme":"quanpin","segments":[],"limit":16,"context":"","client_req":"synthetic"})
}
fn has_word(response: &Value, word: &str) -> bool {
    response["candidates"]
        .as_array()
        .unwrap()
        .iter()
        .any(|row| row["text"] == word)
}
fn percentile(values: &mut [f64], percentile: usize) -> f64 {
    values.sort_by(f64::total_cmp);
    values[(values.len() * percentile).div_ceil(100) - 1]
}

#[test]
fn contract_auth_cache_reload_and_concurrency() {
    let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let server = Server::start(None, 120);
    let health = server.health();
    assert_eq!(health["status"], "ok");
    assert_eq!(health["lexicon_loaded"], true);
    assert_eq!(health["trending_terms_count"], 0);
    for token in [
        None,
        Some("wrong"),
        Some("synthetic-test-toke"),
        Some("synthetic-test-tokenx"),
    ] {
        assert_eq!(
            request(
                server.address,
                "POST",
                Some(query("nihao").to_string()),
                token
            )
            .0,
            401
        );
    }
    for field in ["pinyin", "raw"] {
        for bad in [
            "x".repeat(500),
            "\n".into(),
            "".into(),
            "你".into(),
            "\u{7f}".into(),
        ] {
            let mut input = query("nihao");
            input[field] = json!(bad);
            let (status, body) = request(
                server.address,
                "POST",
                Some(input.to_string()),
                Some("synthetic-test-token"),
            );
            assert_eq!(status, 400, "{body}");
            assert!(!body.contains(&bad) || bad.is_empty());
        }
    }
    for malformed in ["{", "[]", "{}", "{\"pinyin\":123}", &"x".repeat(20_000)] {
        assert_eq!(
            request(
                server.address,
                "POST",
                Some(malformed.into()),
                Some("synthetic-test-token")
            )
            .0,
            400
        );
    }
    for (field, value) in [
        ("pinyin", json!("   ")),
        ("context", json!("坏\n上下文")),
        ("scheme", json!("wubi")),
        ("segments", json!(["ni\n"])),
        ("client_req", json!("bad\u{7f}")),
        ("limit", json!(-1)),
    ] {
        let mut input = query("nihao");
        input[field] = value;
        assert_eq!(
            request(
                server.address,
                "POST",
                Some(input.to_string()),
                Some("synthetic-test-token")
            )
            .0,
            400
        );
    }
    let first = server.post(query("nihao"));
    assert!(has_word(&first, "你好"), "{first}");
    assert_eq!(first["cache_hit"], false);
    let mut times = Vec::new();
    let mut service_times = Vec::new();
    // 复用 HTTP 连接，与实际客户端连接池一致，排除每次建连的调度成本。
    let mut stream = TcpStream::connect(server.address).unwrap();
    stream.set_nodelay(true).unwrap();
    stream
        .set_read_timeout(Some(Duration::from_secs(5)))
        .unwrap();
    let body = query("nihao").to_string();
    for _ in 0..100 {
        let start = Instant::now();
        let response = cached_request(&mut stream, &body);
        times.push(start.elapsed().as_secs_f64() * 1000.0);
        assert_eq!(response["cache_hit"], true);
        service_times.push(response["latency_ms"].as_f64().unwrap());
        assert!(response.to_string().len() <= 4096);
        for row in response["candidates"].as_array().unwrap() {
            assert!(!row["text"].as_str().unwrap().chars().any(char::is_control));
        }
    }
    let p50 = percentile(&mut times, 50);
    let p95 = percentile(&mut times, 95);
    println!("cache HTTP (100): P50={p50:.3} ms P95={p95:.3} ms");
    assert!(percentile(&mut service_times, 95) < 1.0);
    assert!(p95 < 5.0);
    std::thread::sleep(Duration::from_millis(650));
    assert_eq!(
        server.post(query("nihao"))["cache_hit"],
        true,
        "未改热词文件不能使缓存失效"
    );
    let mut small = query("nihao");
    small["limit"] = json!(0);
    assert_eq!(
        server.post(small)["candidates"].as_array().unwrap().len(),
        1
    );
    let mut long_context = query("nihao");
    long_context["context"] = json!("文".repeat(100));
    assert_eq!(server.post(long_context.clone())["cache_hit"], false);
    long_context["context"] = json!("文".repeat(64));
    assert_eq!(server.post(long_context)["cache_hit"], true);
    std::fs::write(&server.trending, "ni'hao\t拟好云端\t9000000\n").unwrap();
    let start = Instant::now();
    loop {
        let response = server.post(query("nihao"));
        if has_word(&response, "拟好云端") {
            break;
        }
        assert!(
            start.elapsed() < Duration::from_secs(2),
            "热更新超时：{response}"
        );
        std::thread::sleep(Duration::from_millis(20));
    }
    assert_eq!(server.health()["trending_terms_count"], 1);
    let mut single = query("nihao");
    single["limit"] = json!(1);
    for _ in 0..2 {
        let response = server.post(single.clone());
        assert_eq!(response["candidates"][0]["text"], "拟好云端", "{response}");
    }
    assert_eq!(
        server.post(query("nihao"))["candidates"][0]["text"],
        "拟好云端"
    );

    // 非法文件保留旧代次；移除词条也必须让已缓存的热词消失。
    std::fs::write(&server.trending, "bad TSV").unwrap();
    std::thread::sleep(Duration::from_millis(650));
    assert!(has_word(&server.post(query("nihao")), "拟好云端"));
    std::fs::write(&server.trending, "").unwrap();
    let start = Instant::now();
    while has_word(&server.post(query("nihao")), "拟好云端") {
        assert!(start.elapsed() < Duration::from_secs(2));
        std::thread::sleep(Duration::from_millis(20));
    }
    std::thread::scope(|scope| {
        let handles: Vec<_> = (0..20)
            .map(|i| {
                let server = &server;
                scope.spawn(move || {
                    let mut input = query("nihao");
                    input["context"] = json!(format!("合成上下文{i}"));
                    assert!(has_word(&server.post(input), "你好"));
                })
            })
            .collect();
        for handle in handles {
            handle.join().unwrap();
        }
    });
    assert_eq!(server.health()["status"], "ok");
}

#[test]
fn exact_dictionary_and_trending_candidates_keep_the_lead() {
    let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let server = Server::start(None, 120);
    let mut single = query("nihao");
    single["limit"] = json!(1);
    assert_eq!(server.post(single.clone())["candidates"][0]["text"], "你好");
    let mut english = query("mac");
    english["limit"] = json!(1);
    assert_eq!(server.post(english)["candidates"][0]["text"], "Mac");
    std::fs::write(&server.trending, "ni'hao\t拟好云端\t9000000\n").unwrap();
    let start = Instant::now();
    while server.health()["trending_terms_count"] != 1 {
        assert!(start.elapsed() < Duration::from_secs(2));
        std::thread::sleep(Duration::from_millis(10));
    }
    for _ in 0..2 {
        let response = server.post(single.clone());
        assert_eq!(response["candidates"][0]["text"], "拟好云端", "{response}");
    }
}

#[test]
fn output_is_bounded_and_filters_control_characters() {
    let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let fixture = Server::start(None, 120);
    let lexicon = fixture._work.path().join("lexicon");
    let db = rusqlite::Connection::open(lexicon.join("msime-pinyin.db")).unwrap();
    for i in 0..20 {
        db.execute(
            "INSERT INTO tbl_2_n VALUES('ni''hao','nh',?1,?2)",
            (format!("合成{i}{}", "词".repeat(100)), 5000 - i),
        )
        .unwrap();
    }
    db.execute(
        "INSERT INTO tbl_2_n VALUES('ni''hao','nh',?1,9000)",
        ["合成\n控制"],
    )
    .unwrap();
    drop(db);
    let server = Server::start(Some(&lexicon), 120);
    let response = server.post(query("nihao"));
    let rows = response["candidates"].as_array().unwrap();
    assert!(
        rows.len() > 1 && rows.len() < 16,
        "输出预算必须实际生效：{response}"
    );
    assert!(response.to_string().len() <= 4096);
    for row in rows {
        for field in ["text", "pinyin"] {
            assert!(!row[field].as_str().unwrap().chars().any(char::is_control));
        }
    }
}

#[test]
fn body_deadline_and_optional_auth() {
    let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let server = Server::start_config(None, 30, None);
    assert_eq!(
        request(
            server.address,
            "POST",
            Some(query("nihao").to_string()),
            None
        )
        .0,
        200
    );
    let mut stream = TcpStream::connect(server.address).unwrap();
    stream
        .set_read_timeout(Some(Duration::from_secs(2)))
        .unwrap();
    write!(stream, "POST /v1/ime/cloud-candidates HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\nContent-Length: 100\r\n\r\n{{").unwrap();
    let start = Instant::now();
    let mut response = [0_u8; 1024];
    let size = stream.read(&mut response).unwrap();
    assert!(String::from_utf8_lossy(&response[..size]).starts_with("HTTP/1.1 504"));
    assert!(start.elapsed() < Duration::from_secs(1));
    assert_eq!(server.health()["status"], "ok");
    assert!(has_word(&server.post(query("nihao")), "你好"));
}

#[cfg(unix)]
#[test]
fn non_utf8_bearer_configuration_fails_closed() {
    let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    use std::os::unix::ffi::OsStringExt;
    let fixture = Server::start(None, 120);
    assert_rejected_token(&fixture, std::ffi::OsString::from_vec(vec![0xff]));
}
fn assert_rejected_token(fixture: &Server, token: impl AsRef<std::ffi::OsStr>) {
    let child = Command::new(env!("CARGO_BIN_EXE_cloud-ime-server"))
        .args(["--listen", "127.0.0.1:0"])
        .env("MSIME_LEXICON_DIR", fixture._work.path().join("lexicon"))
        .env("CLOUD_IME_BEARER_TOKEN", token)
        .stdout(Stdio::null())
        .spawn()
        .unwrap();
    let mut probe = Server {
        child,
        address: fixture.address,
        _work: tempfile::tempdir().unwrap(),
        trending: PathBuf::new(),
    };
    let start = Instant::now();
    loop {
        if let Some(status) = probe.child.try_wait().unwrap() {
            assert!(!status.success());
            break;
        }
        assert!(
            start.elapsed() < Duration::from_secs(2),
            "非法令牌应拒绝启动，不得关闭鉴权"
        );
        std::thread::sleep(Duration::from_millis(10));
    }
}
#[test]
fn blank_or_spaced_bearer_configuration_fails_closed() {
    let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let fixture = Server::start(None, 120);
    for token in ["", "   ", " leading", "trailing ", "in ternal", "\t"] {
        assert_rejected_token(&fixture, token);
    }
}
#[test]
fn cloud_queries_exclude_local_modes() {
    let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let server = Server::start(None, 120);
    for pinyin in ["jintian", "riqi", "sj"] {
        let response = server.post(query(pinyin));
        for row in response["candidates"].as_array().unwrap() {
            assert!(
                !row["pinyin"].as_str().unwrap().starts_with("menu:"),
                "{response}"
            );
            assert!(!row["text"].as_str().unwrap().contains('📅'), "{response}");
            assert!(
                !row["text"]
                    .as_str()
                    .unwrap()
                    .chars()
                    .any(|c| c.is_ascii_digit()),
                "不缓存时钟日期：{response}"
            );
        }
    }
}
#[cfg(unix)]
#[test]
fn sighup_immediately_after_listen_keeps_server_alive() {
    let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    for _ in 0..10 {
        let server = Server::start(None, 120);
        assert!(Command::new("kill")
            .args(["-HUP", &server.child.id().to_string()])
            .status()
            .unwrap()
            .success());
        assert_eq!(server.health()["status"], "ok");
    }
}

#[cfg(unix)]
#[test]
fn sighup_refreshes_even_when_mtime_is_unchanged() {
    let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let server = Server::start(None, 120);
    // 等首轮轮询记录文件戳，再写等长新内容且恢复时间戳。
    std::thread::sleep(Duration::from_millis(600));
    std::fs::write(&server.trending, "ni'hao\t拟好云端\t9000000\n").unwrap();
    let wait = Instant::now();
    while server.health()["trending_terms_count"] != 1 {
        assert!(wait.elapsed() < Duration::from_secs(2));
        std::thread::sleep(Duration::from_millis(20));
    }
    assert!(has_word(&server.post(query("nihao")), "拟好云端"));
    let mtime = std::fs::metadata(&server.trending)
        .unwrap()
        .modified()
        .unwrap();
    std::fs::write(&server.trending, "ni'hao\t拟好新词\t9000000\n").unwrap();
    std::fs::File::options()
        .write(true)
        .open(&server.trending)
        .unwrap()
        .set_times(std::fs::FileTimes::new().set_modified(mtime))
        .unwrap();
    assert!(Command::new("kill")
        .args(["-HUP", &server.child.id().to_string()])
        .status()
        .unwrap()
        .success());
    let start = Instant::now();
    loop {
        let response = server.post(query("nihao"));
        if has_word(&response, "拟好新词") {
            assert!(!has_word(&response, "拟好云端"));
            break;
        }
        assert!(start.elapsed() < Duration::from_secs(2));
        std::thread::sleep(Duration::from_millis(10));
    }
}

#[test]
fn health_reports_pool_metrics_and_concurrent_pool_reload() {
    let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let server = Server::start(None, 220);
    let initial = server.health();
    assert_eq!(initial["pool_size"], 2);
    assert_eq!(initial["reranker_mode"], "engine_native");
    assert_eq!(initial["requests_total"], 0);
    assert_eq!(initial["latency_p50_ms"], 0.0);
    assert_eq!(initial["latency_p95_ms"], 0.0);

    std::fs::write(&server.trending, "ni'hao\t拟好池测\t9000000\n").unwrap();
    let wait = Instant::now();
    while server.health()["trending_terms_count"] != 1 {
        assert!(wait.elapsed() < Duration::from_secs(2));
        std::thread::sleep(Duration::from_millis(10));
    }

    std::thread::scope(|scope| {
        let handles: Vec<_> = (0..16)
            .map(|i| {
                let server = &server;
                scope.spawn(move || {
                    let mut input = query("nihao");
                    input["context"] = json!(format!("并发池{i}"));
                    let response = server.post(input);
                    assert_eq!(response["candidates"][0]["text"], "拟好池测", "{response}");
                })
            })
            .collect();
        for handle in handles {
            handle.join().unwrap();
        }
    });

    let after = server.health();
    assert_eq!(after["pool_size"], 2);
    assert_eq!(after["requests_total"], 16);
    assert!(after["latency_p50_ms"].as_f64().unwrap() > 0.0);
    assert!(
        after["latency_p95_ms"].as_f64().unwrap() >= after["latency_p50_ms"].as_f64().unwrap()
    );
}

#[test]
fn real_lexicon_quality_and_latency() {
    let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let lexicon = std::env::var_os("MSIME_LEXICON_DIR")
        .map(PathBuf::from)
        .or_else(|| {
            let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                .join("../../../responsay-ios/build/Lexicon");
            path.is_dir().then_some(path)
        });
    let Some(lexicon) = lexicon else {
        println!("SKIP: 未提供真实词库；合成词库验收仍运行");
        return;
    };
    let expected_mode = if cfg!(feature = "onnx-rerank")
        && lexicon.join("rerank-model/lm_step.ort").is_file()
    {
        "onnx_large"
    } else {
        "engine_native"
    };
    let cases = [
        ("woyongmac", "我用Mac"),
        ("qingninlaibangwouanchang", "请您来帮我关窗"),
        ("qukanhuahaihaishiquhuachuan", "去看花海还是去划船"),
        ("qukanhuahaishiquhuachuan", "去看花还是去划船"),
    ];
    let mut times = Vec::new();
    for (pinyin, expected) in cases {
        let mut case_times = Vec::new();
        for iteration in 0..20 {
            // 每个样本启动独立真实服务，排除引擎内部整句缓存。
            let server = Server::start(Some(&lexicon), 220);
            assert_eq!(server.health()["reranker_mode"], expected_mode);
            let mut input = query(pinyin);
            input["context"] = json!(format!("合成测试{iteration}"));
            let response = server.post(input);
            assert_eq!(response["cache_hit"], false);
            if iteration == 0 {
                println!("quality {pinyin}: {response}");
            }
            assert!(
                has_word(&response, expected),
                "期望 {expected}，实际 {response}"
            );
            if pinyin.starts_with("qukanhua") {
                for row in response["candidates"].as_array().unwrap() {
                    assert_eq!(
                        row["pinyin"].as_str().unwrap().replace('\'', ""),
                        pinyin,
                        "完整拼音不得多出或丢失音节：{row}"
                    );
                }
            }
            case_times.push(response["latency_ms"].as_f64().unwrap());
            times.push(response["latency_ms"].as_f64().unwrap());
        }
        let p50 = percentile(&mut case_times, 50);
        let p95 = percentile(&mut case_times, 95);
        println!("cold {pinyin} (20): P50={p50:.3} ms P95={p95:.3} ms");
    }
    let p50 = percentile(&mut times, 50);
    let p95 = percentile(&mut times, 95);
    println!("real decode (80 cold): P50={p50:.3} ms P95={p95:.3} ms");
    // Debug 只验行为，性能门禁在 release 上执行。
    if !cfg!(debug_assertions) {
        let budget = if expected_mode == "onnx_large" {
            100.0
        } else {
            35.0
        };
        assert!(p95 < budget, "P95={p95:.3} ms (budget {budget:.1} ms)");
    }
}

#[cfg(feature = "onnx-rerank")]
#[test]
fn onnx_reranker_loads_and_reports_onnx_large() {
    let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let Some(model_dir) = std::env::var_os("CLOUD_IME_TEST_RERANK_MODEL_DIR").map(PathBuf::from)
    else {
        println!("SKIP: 未提供 CLOUD_IME_TEST_RERANK_MODEL_DIR");
        return;
    };
    let work = tempfile::tempdir().unwrap();
    let lexicon = work.path().join("lexicon");
    std::fs::create_dir(&lexicon).unwrap();
    let db = rusqlite::Connection::open(lexicon.join("msime-pinyin.db")).unwrap();
    db.execute_batch(
        "CREATE TABLE tbl_1_n(key TEXT,jp TEXT,value TEXT,weight INTEGER);
        INSERT INTO tbl_1_n VALUES('ni','n','你',100);
        CREATE TABLE tbl_1_h(key TEXT,jp TEXT,value TEXT,weight INTEGER);
        INSERT INTO tbl_1_h VALUES('hao','h','好',100);
        CREATE TABLE tbl_2_n(key TEXT,jp TEXT,value TEXT,weight INTEGER);
        INSERT INTO tbl_2_n VALUES('ni''hao','nh','你好',1000);",
    )
    .unwrap();
    msime_engine::ensure_english_schema(&lexicon.join("msime-english.db")).unwrap();
    let trending = work.path().join("trending.tsv");
    std::fs::write(&trending, "").unwrap();
    let child = Command::new(env!("CARGO_BIN_EXE_cloud-ime-server"))
        .args(["--listen", "127.0.0.1:0", "--trending-tsv"])
        .arg(&trending)
        .arg("--rerank-model-dir")
        .arg(&model_dir)
        .env("MSIME_LEXICON_DIR", &lexicon)
        .env("CLOUD_IME_BEARER_TOKEN", "synthetic-test-token")
        .env("CLOUD_IME_TIMEOUT_MS", "220")
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();
    let mut server = Server {
        child,
        address: "127.0.0.1:0".parse().unwrap(),
        _work: work,
        trending,
    };
    let stdout = server.child.stdout.take().unwrap();
    let (tx, rx) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        use std::io::BufRead;
        let mut line = String::new();
        std::io::BufReader::new(stdout)
            .read_line(&mut line)
            .unwrap();
        let _ = tx.send(line);
    });
    let line = rx.recv_timeout(Duration::from_secs(30)).unwrap();
    server.address = line
        .trim()
        .strip_prefix("listening ")
        .unwrap()
        .parse()
        .unwrap();
    let health = server.health();
    assert_eq!(health["status"], "ok");
    assert_eq!(health["reranker_mode"], "onnx_large");
    assert_eq!(health["pool_size"], 2);
    assert!(has_word(&server.post(query("nihao")), "你好"));
}
