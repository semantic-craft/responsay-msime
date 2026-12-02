#![cfg(target_os = "macos")]

use std::path::Path;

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
    let lexicon = Path::new("/Users/xianweizhang/Projects/responsay-ios/build/Lexicon");
    if !lexicon.join("msime-pinyin.db").is_file() {
        println!("跳过 footprint_probe：本机 iOS Lexicon 不存在，CI 无需安装词库。");
        return;
    }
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

    let baseline_mib = footprint_mib();
    let mut session = Session::new(options).unwrap();
    warm_quanpin_autocorrect();
    let after_session_open_mib = footprint_mib();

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
    }
    let after_prediction_mib = footprint_mib();

    println!("ENGINE_FOOTPRINT_JSON_BEGIN");
    println!(
        "{}",
        serde_json::json!({
            "baseline_mib": baseline_mib,
            "after_session_open_mib": after_session_open_mib,
            "after_200_keys_mib": after_200_keys_mib,
            "after_prediction_mib": after_prediction_mib,
            "open_delta_mib": after_session_open_mib - baseline_mib,
            "decode_delta_mib": after_200_keys_mib - after_session_open_mib,
            "prediction_delta_mib": after_prediction_mib - after_200_keys_mib,
            "total_delta_mib": after_prediction_mib - baseline_mib,
        })
    );
    println!("ENGINE_FOOTPRINT_JSON_END");
}
