use super::*;
#[test]
fn ordinary_host_configuration_does_not_initialize_nine_key() {
    let dir = tempfile::tempdir().unwrap();
    crate::dictionary::mmap_tests::fixture(dir.path());
    let mut options = SessionOptions::new(crate::RuntimePaths {
        resources: dir.path().into(),
        dictionaries: dir.path().into(),
        user_data: dir.path().join("user"),
        cache: dir.path().join("cache"),
    });
    options.learning = false;
    options.enabled_schemes = crate::SchemeSet::of(&[SchemeType::Quanpin]);
    options.local_modes.date_time_inline = true;
    let mut session = Session::new(options).unwrap();
    session.set_clock(Clock::default());
    session.set_first_page_rows(FirstPageRows::new(24));
    session.set_rescoring_context("合成上下文");
    let (_, usage) = crate::ime::personal_rerank::allocations::measure(|| {
        for _ in 0..8192 {
            session.set_rescoring_context("合成上下文");
        }
    });
    assert!(
        usage.remaining_bytes < 4096,
        "未启用九键时配置更新应保持有界：{usage:?}"
    );
    session.set_key_grid(None);
    session
        .set_user_overlay_json("{\"version\":1,\"entries\":[]}")
        .unwrap();
    for b in b"nihao" {
        session.character(*b, false);
    }
    assert!(session.nine_key.value.as_ref().is_none());
    session.set_nine_key_enabled(true);
    for b in b"64426" {
        session.character(*b, false);
    }
    assert!(session.nine_key.value.as_ref().is_some());
}

#[test]
fn stage_two_cancellation_returns_within_half_a_millisecond() {
    use std::{
        sync::{
            atomic::{AtomicU64, Ordering},
            mpsc, Mutex,
        },
        time::{Duration, Instant},
    };
    let dir = tempfile::tempdir().unwrap();
    crate::dictionary::mmap_tests::fixture(dir.path());
    let mut options = SessionOptions::new(crate::RuntimePaths {
        resources: dir.path().into(),
        dictionaries: dir.path().into(),
        user_data: dir.path().join("user"),
        cache: dir.path().join("cache"),
    });
    options.learning = false;
    options.personal_context = false;
    options.enabled_schemes = crate::SchemeSet::of(&[SchemeType::Quanpin]);
    options.autocorrect_types = 7;
    let mut session = Session::new(options).unwrap();
    let token = session.cancel_token();
    // 预热一次性纠错表，门槛测热态引擎计算，不计外部回调和初始化。
    crate::warm_quanpin_autocorrect();
    for b in b"nihaonihaoxianziawodayoduanhua" {
        session.character_with_defer(*b, false, true);
    }
    session.flush_deferred_candidates();
    session.command(Command::Cancel);
    session.reset_cache();
    let (send, receive) = mpsc::channel();
    let sent = Arc::new(Mutex::new(Instant::now()));
    let hits = Arc::new(AtomicU64::new(0));
    let worker = {
        let token = token.clone();
        let sent = sent.clone();
        std::thread::spawn(move || {
            while receive.recv().is_ok() {
                std::thread::sleep(Duration::from_micros(200));
                *sent.lock().unwrap() = Instant::now();
                token.fetch_add(1, Ordering::Relaxed);
            }
        })
    };
    let mut maximum = Duration::ZERO;
    for round in 0..500 {
        for b in b"nihaonihaoxianziawodayoduanhua" {
            session.character_with_defer(*b, false, true);
        }
        let epoch = token.load(Ordering::Relaxed);
        let sender = send.clone();
        let token = token.clone();
        let hits = hits.clone();
        let mut fired = false;
        let mut polls = 0;
        cancellation::HOOK.with(|hook| {
            *hook.borrow_mut() = Some(Box::new(move || {
                polls += 1;
                if !fired && polls == 5 {
                    fired = true;
                    sender.send(()).unwrap();
                    while token.load(Ordering::Relaxed) == epoch {
                        std::hint::spin_loop();
                    }
                    hits.fetch_add(1, Ordering::Relaxed);
                }
            }))
        });
        session.flush_deferred_candidates();
        let elapsed = sent.lock().unwrap().elapsed();
        maximum = maximum.max(elapsed);
        cancellation::HOOK.with(|hook| {
            hook.borrow_mut().take();
        });
        assert!(
            elapsed < Duration::from_micros(500),
            "第 {round} 轮取消到返回耗时 {elapsed:?}"
        );
        assert!(!session.snapshot().editing_text.is_empty());
        session.command(Command::Cancel);
    }
    assert_eq!(hits.load(Ordering::Relaxed), 500);
    drop(send);
    worker.join().unwrap();
    println!("STAGE2_CANCEL_MAX_US={}", maximum.as_secs_f64() * 1e6);
}

#[cfg(feature = "sentence-prototype")]
#[test]
fn sentence_hosts_recognize_a_real_user_overlay_leader() {
    let dir = tempfile::tempdir().unwrap();
    crate::dictionary::mmap_tests::fixture(dir.path());
    let mut options = SessionOptions::new(crate::RuntimePaths {
        resources: dir.path().into(),
        dictionaries: dir.path().into(),
        user_data: dir.path().join("user"),
        cache: dir.path().join("cache"),
    });
    options.learning = false;
    options.enabled_schemes = crate::SchemeSet::of(&[SchemeType::Quanpin]);
    let mut session = Session::new(options).unwrap();
    session.set_user_overlay_json(r#"{"version":1,"entries":[{"dictionary":"pinyin","key":"ni'hao","value":"泥嚎测试","operation":"upsert","weight":999999999}]}"#).unwrap();
    for b in b"nihao" {
        session.character(*b, false);
    }
    let snapshot = session.display_snapshot();
    assert_eq!(snapshot.candidates[0].word.as_str(), "泥嚎测试");
    assert_eq!(snapshot.candidates[0].source, CandidateSource::UserDatabase);
    assert_eq!(snapshot.candidate_sources[0], CandidateSource::UserDatabase);
    session
        .set_user_overlay_json(r#"{"version":1,"entries":[]}"#)
        .unwrap();
    let cleared = session.display_snapshot();
    assert!(!cleared
        .candidates
        .iter()
        .any(|r| r.word.as_str() == "泥嚎测试"));
    assert_ne!(
        cleared.candidate_sources.first(),
        Some(&CandidateSource::UserDatabase)
    );
}
