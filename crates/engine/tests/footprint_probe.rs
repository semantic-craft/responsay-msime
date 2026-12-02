#![cfg(target_os = "macos")]

use std::{path::Path, process::Command as ProcessCommand};

use msime_engine::{
    autocorrect_type, warm_quanpin_autocorrect, Command, RuntimePaths, SchemeSet, SchemeType,
    Session, SessionOptions,
};

#[allow(unsafe_code)]
fn footprint_mib() -> f64 {
    let mut info = std::mem::MaybeUninit::<libc::rusage_info_v4>::zeroed();
    // SAFETY: 缓冲区按 v4 分配并对齐；只在系统调用成功后读取。
    let result = unsafe {
        libc::proc_pid_rusage(
            libc::getpid(),
            libc::RUSAGE_INFO_V4,
            info.as_mut_ptr().cast(),
        )
    };
    assert_eq!(
        result,
        0,
        "proc_pid_rusage: {}",
        std::io::Error::last_os_error()
    );
    unsafe { info.assume_init().ri_phys_footprint as f64 / (1024.0 * 1024.0) }
}

fn type_quanpin(session: &mut Session, text: &str) {
    for byte in text.bytes() {
        assert!(session.character(byte, false).handled);
    }
}

#[test]
fn engine_footprint() {
    let Ok(source) = std::env::var("MSIME_LEXICON_DIR") else {
        println!("跳过：设置 MSIME_LEXICON_DIR 后运行实库门禁");
        return;
    };
    let temp = tempfile::tempdir().unwrap();
    let names = ["msime-pinyin.mmap", "msime-english.mmap"];
    let maps = if names
        .iter()
        .all(|name| Path::new(&source).join(name).is_file())
    {
        Path::new(&source).to_path_buf()
    } else {
        let maps = temp.path().join("maps");
        let binary = std::env::current_exe()
            .unwrap()
            .parent()
            .unwrap()
            .parent()
            .unwrap()
            .join("msime-dict-build");
        let built = ProcessCommand::new(binary)
            .args(["--only", "mmap", "--mmap-source", &source, "--out"])
            .arg(&maps)
            .output()
            .expect("先运行 cargo build --release -p msime-dict-builder");
        assert!(
            built.status.success(),
            "{}",
            String::from_utf8_lossy(&built.stderr)
        );
        maps
    };
    for name in names {
        let bytes = std::fs::metadata(maps.join(name)).unwrap().len();
        println!(
            "LEXICON {name}: {bytes} bytes ({:.2} MiB)",
            bytes as f64 / 1048576.0
        );
    }
    let mut results = Vec::new();
    let mut cold_samples = Vec::new();
    for mode in ["db", "mmap"] {
        let root = temp.path().join(mode);
        std::fs::create_dir(&root).unwrap();
        for entry in std::fs::read_dir(&source).unwrap().flatten() {
            let path = entry.path();
            if path.is_file() && path.extension().is_none_or(|e| e != "mmap") {
                std::fs::hard_link(&path, root.join(entry.file_name())).unwrap();
            }
        }
        if mode == "mmap" {
            for name in ["msime-pinyin.mmap", "msime-english.mmap"] {
                std::fs::hard_link(maps.join(name), root.join(name)).unwrap();
            }
        }
        if mode == "mmap" {
            for _ in 0..9 {
                let output = ProcessCommand::new(std::env::current_exe().unwrap())
                    .args(["--exact", "cold_open_worker", "--ignored", "--nocapture"])
                    .env("MSIME_PROBE_DIR", &root)
                    .output()
                    .unwrap();
                assert!(
                    output.status.success(),
                    "{}\n{}",
                    String::from_utf8_lossy(&output.stdout),
                    String::from_utf8_lossy(&output.stderr)
                );
                let stdout = String::from_utf8(output.stdout).unwrap();
                let ms = stdout
                    .split("COLD_OPEN_MS=")
                    .nth(1)
                    .unwrap()
                    .lines()
                    .next()
                    .unwrap()
                    .parse::<f64>()
                    .unwrap();
                cold_samples.push(ms);
            }
        }
        let output = ProcessCommand::new(std::env::current_exe().unwrap())
            .args(["--exact", "footprint_worker", "--ignored", "--nocapture"])
            .env("MSIME_PROBE_DIR", &root)
            .env("MSIME_PROBE_MODE", mode)
            .output()
            .unwrap();
        assert!(
            output.status.success(),
            "{}\n{}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
        let stdout = String::from_utf8(output.stdout).unwrap();
        println!("{mode}: {stdout}");
        let json = stdout
            .split("ENGINE_FOOTPRINT_JSON_BEGIN\n")
            .nth(1)
            .unwrap()
            .split("\nENGINE_FOOTPRINT_JSON_END")
            .next()
            .unwrap();
        results.push(serde_json::from_str::<serde_json::Value>(json).unwrap());
    }
    let db = results[0]["total_delta_mib"].as_f64().unwrap();
    let mmap = results[1]["total_delta_mib"].as_f64().unwrap();
    println!(
        "FOOTPRINT_COMPARISON {}",
        serde_json::json!({"db":results[0],"mmap":results[1],"reduction_percent":100.0*(db-mmap)/db})
    );
    cold_samples.sort_by(f64::total_cmp);
    let median = cold_samples[cold_samples.len() / 2];
    println!("COLD_SESSION_NEW_MS: median={median:.3}, samples={cold_samples:?}");
    assert!(median < 5.0, "冷启动超出 5 ms：{median:.3}");
    assert!(mmap <= db * 0.5, "净增下降不足 50%：db={db}, mmap={mmap}");
    let db = results[0]["open_delta_mib"].as_f64().unwrap();
    let mmap = results[1]["open_delta_mib"].as_f64().unwrap();
    assert!(
        mmap <= db * 0.5,
        "打开净增下降不足 50%：db={db}, mmap={mmap}"
    );
}

#[test]
#[ignore = "由父测试在隔离子进程运行"]
fn footprint_worker() {
    let (options, _user) = probe_options();
    let baseline_mib = footprint_mib();
    let mut session = Session::new(options).unwrap();
    let after_session_open_mib = footprint_mib();
    warm_quanpin_autocorrect();
    let after_warmup_mib = footprint_mib();

    session.set_deferred_prediction(true);
    let sentences = [
        "nihaoma",
        "wohenhao",
        "zaoshanghao",
        "wanshanghao",
        "mingtianjian",
        "xiexieni",
        "buyongxie",
        "duibuqi",
        "meiguanxi",
        "wozhidao",
        "woaini",
        "woxiangqu",
        "qubeijing",
        "woxihuan",
        "chifanle",
        "hechashui",
        "kanyikan",
        "tingyiting",
        "xuezhongwen",
        "xiexie",
        "nihao",
        "zaijian",
        "haode",
        "keyi",
        "shide",
    ];
    assert_eq!(sentences.iter().map(|text| text.len()).sum::<usize>(), 200);
    for text in sentences {
        type_quanpin(&mut session, text);
        assert!(
            session.command(Command::CommitCandidate).commit.is_some(),
            "{text}"
        );
        assert!(session.snapshot().editing_text.is_empty(), "{text}");
    }
    let after_200_keys_mib = footprint_mib();

    session.reset_context();
    session.set_deferred_prediction(false);
    for (pinyin, word) in [("jintian", "今天"), ("simayi", "司马懿")] {
        type_quanpin(&mut session, pinyin);
        let snapshot = session.snapshot();
        let index = snapshot
            .candidates
            .iter()
            .position(|row| row.word == word)
            .unwrap();
        assert_eq!(session.select(index).commit.as_deref(), Some(word));
        let predicted = session.snapshot();
        assert!(predicted.editing_text.is_empty());
        assert!(predicted.prediction, "{word} 未产生上屏后联想");
        println!("PREDICTION {word}: {}", predicted.candidates.len());
        if std::env::var("MSIME_PROBE_MODE").unwrap() == "mmap" {
            assert_eq!(
                predicted.candidates.len(),
                if word == "今天" { 16 } else { 8 },
                "{word} 续词数量不符合实库 v1"
            );
        }
    }
    let after_prediction_mib = footprint_mib();

    let descriptors = ProcessCommand::new("lsof")
        .args(["-p", &std::process::id().to_string(), "-Fn"])
        .output()
        .unwrap();
    assert!(descriptors.status.success());
    let db_fds = String::from_utf8_lossy(&descriptors.stdout)
        .lines()
        .filter(|line| line.starts_with('n') && line.ends_with(".db"))
        .count();
    if std::env::var("MSIME_PROBE_MODE").unwrap() == "mmap" {
        assert_eq!(
            db_fds,
            0,
            "仍有 SQLite 文件描述符：{}",
            String::from_utf8_lossy(&descriptors.stdout)
        );
    }
    println!("ENGINE_FOOTPRINT_JSON_BEGIN");
    println!(
        "{}",
        serde_json::json!({
            "db_fds":db_fds,
            "baseline_mib": baseline_mib,
            "after_session_open_mib": after_session_open_mib,
            "after_warmup_mib": after_warmup_mib,
            "after_200_keys_mib": after_200_keys_mib,
            "after_prediction_mib": after_prediction_mib,
            "open_delta_mib": after_session_open_mib - baseline_mib,
            "warmup_delta_mib": after_warmup_mib - after_session_open_mib,
            "decode_delta_mib": after_200_keys_mib - after_warmup_mib,
            "prediction_delta_mib": after_prediction_mib - after_200_keys_mib,
            "total_delta_mib": after_prediction_mib - baseline_mib,
        })
    );
    println!("ENGINE_FOOTPRINT_JSON_END");
}

fn probe_options() -> (SessionOptions, tempfile::TempDir) {
    let root = std::env::var("MSIME_PROBE_DIR").unwrap();
    let lexicon = Path::new(&root);
    let user = tempfile::tempdir().unwrap();
    let mut options = SessionOptions::new(RuntimePaths {
        resources: lexicon.to_path_buf(),
        dictionaries: lexicon.to_path_buf(),
        user_data: user.path().to_path_buf(),
        cache: user.path().to_path_buf(),
    });
    options.scheme = SchemeType::Quanpin;
    options.enabled_schemes = SchemeSet::of(&[SchemeType::Quanpin]);
    options.learning = false;
    options.personal_context = false;
    options.next_word_prediction = true;
    options.sentence_alternatives = true;
    options.caret_edit_suffix = true;
    options.first_page_rows = 24;
    options.autocorrect_types = autocorrect_type::TRANSPOSITION
        | autocorrect_type::NEIGHBOR
        | autocorrect_type::MISSING_OR_EXTRA;

    (options, user)
}

#[test]
#[ignore = "由父测试在全新进程测量，避免共享映射和进程内初始化缓存"]
fn cold_open_worker() {
    let (options, _user) = probe_options();
    // 每个样本独占新进程与 Session，既没有存活的 Arc 映射，也没有进程内预热。
    // 不清空系统文件缓存；计时仅包含 Session::new，不含子进程启动和 lsof。
    let start = std::time::Instant::now();
    let session = Session::new(options).unwrap();
    let ms = start.elapsed().as_secs_f64() * 1000.0;
    let descriptors = ProcessCommand::new("lsof")
        .args(["-p", &std::process::id().to_string(), "-Fn"])
        .output()
        .unwrap();
    assert!(descriptors.status.success());
    let descriptors = String::from_utf8(descriptors.stdout).unwrap();
    assert!(!descriptors
        .lines()
        .any(|line| line.starts_with('n') && line.ends_with(".db")));
    // 英文库由首次英文查询惰性打开；Session::new 这里只要求拼音库实际映射。
    assert!(
        descriptors
            .lines()
            .any(|line| line.starts_with('n') && line.ends_with("msime-pinyin.mmap")),
        "冷启动未使用拼音 mmap"
    );
    drop(session);
    println!("COLD_OPEN_MS={ms}");
}
