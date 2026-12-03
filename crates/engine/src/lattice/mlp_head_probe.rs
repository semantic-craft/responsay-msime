use crate as msime_engine;
use msime_engine::{
    autocorrect_type, Clock, Command, FrequencyAdjustmentMode, FrequencyAdjustmentOptions,
    LocalDateTime, RuntimePaths, SchemeSet, SchemeType, Session, SessionOptions,
    ShuangpinProfileKind,
};
use serde_json::{json, Value};
use std::{path::Path, sync::Arc, time::Instant};
fn build_ios_session(
    lexicon: &Path,
    user_dir: &Path,
    autocorrect: u32,
    alternatives: bool,
) -> Session {
    let paths = RuntimePaths {
        resources: lexicon.to_path_buf(),
        user_data: user_dir.to_path_buf(),
        cache: user_dir.to_path_buf(),
        dictionaries: lexicon.to_path_buf(),
    };
    let mut options = SessionOptions::new(paths);
    options.enabled_schemes = SchemeSet::of(&[SchemeType::Quanpin, SchemeType::Shuangpin]);
    options.shuangpin_profile = ShuangpinProfileKind::Xiaohe;
    options.learning = false;
    options.personal_context = false;
    options.learn_english_on_enter = false;
    options.next_word_prediction = false;
    options.first_page_rows = 24;
    options.sentence_alternatives = alternatives;
    options.mixed_candidates = true;
    options.english.mixed_candidates = true;
    options.english.minimum_prefix = 5;
    options.english.first_page_count = 1;
    options.quick_phrase_candidates = true;
    options.local_modes.unicode = false;
    options.local_modes.date_time = false;
    options.local_modes.date_time_inline = true;
    options.local_modes.date_time_menu = true;
    options.local_modes.quick_phrase = false;
    options.local_modes.emoji = false;
    options.local_modes.kaomoji = false;
    options.local_modes.super_jianpin = false;
    options.local_modes.temporary_english = false;
    options.local_modes.temporary_japanese = false;
    options.local_modes.expression = false;
    options.local_modes.command = false;
    options.local_modes.mention = false;
    options.local_modes.chaizi = false;
    options.local_modes.symbol = false;
    options.local_modes.shift_letter_entry = true;
    options.autocorrect_types = autocorrect;
    options.frequency = FrequencyAdjustmentOptions {
        mode: FrequencyAdjustmentMode::Disabled,
        trigger_count: 1,
        linear_step: 1,
    };
    let mut session = Session::new(options).expect("session");
    session.set_clock(Clock {
        local: Arc::new(|| LocalDateTime {
            year: 2026,
            month: 11,
            day: 26,
            weekday: 4,
            hour: 10,
            minute: 30,
            second: 0,
        }),
        ..Clock::default()
    });
    session
}

#[test]
fn external_corpora() {
    let Ok(root) = std::env::var("MSIME_W3_FIXTURES") else {
        return;
    };
    let lexicon = std::env::var("MSIME_LEXICON_DIR").expect("MSIME_LEXICON_DIR");
    let temp = tempfile::tempdir().unwrap();

    super::STATIC_ONLY.with(|flag| flag.set(std::env::var_os("MSIME_W3_ABLATION").is_some()));
    let mut summary = Vec::new();
    let bigram = msime_engine::lattice::ngram::NgramTable::shared(
        &Path::new(&lexicon).join("msime-bigram.bin"),
    )
    .unwrap();
    let trigram = msime_engine::lattice::ngram::NgramTable::shared(
        &Path::new(&lexicon).join("msime-trigram.bin"),
    );
    for name in [
        "blind-typing-holdout.json",
        "lexicon-eval-corpus.json",
        "w3-unseen.json",
        "w3-train.json",
        "w3-chat-test.json",
    ] {
        let path = Path::new(&root).join(name);
        if !path.is_file() {
            continue;
        }
        let data: Value = serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap();
        let mut session =
            build_ios_session(Path::new(&lexicon), temp.path(), 7, name == "w3-train.json");
        let cases = data
            .as_array()
            .or_else(|| data["cases"].as_array())
            .unwrap();
        let (mut top1, mut top3, mut clean) = (0, 0, 0);
        let mut rows = Vec::new();
        for case in cases {
            session.command(Command::Cancel);
            session.reset_context();
            session.set_english_mixed_candidates(
                case["mixed_english_candidates"].as_bool().unwrap_or(true),
            );
            let scheme = case["scheme"].as_str().unwrap_or("quanpin");
            session.set_dedicated_english(scheme == "english");
            session
                .switch_scheme(if scheme == "shuangpin" {
                    SchemeType::Shuangpin
                } else {
                    SchemeType::Quanpin
                })
                .unwrap();
            let input = case["input"].as_str().unwrap();
            for b in input.bytes() {
                session.character(b, false);
            }
            if session.snapshot().candidates.len() < 24 {
                session.expand_initial_candidates();
            }
            let snap = session.snapshot();
            let candidates: Vec<_> = snap.candidates.iter().take(24).map(|r| json!({"word":r.word.as_str(),"weight":r.weight,"source":format!("{:?}",r.source),"key":r.canonical_pinyin.as_str(),"corrected":r.corrected_from.as_str(),"words":r.sentence_words,"features":msime_engine::lattice::mlp_head::MlpHead::features(r,input,"", &bigram, trigram.as_deref()).map(|f|f.0)})).collect();
            let expected = case["expected"].as_str().unwrap();
            let rank = candidates
                .iter()
                .position(|r| r["word"] == expected)
                .map(|i| i + 1);
            let hit = rank == Some(1);
            top1 += usize::from(hit);
            top3 += usize::from(rank.is_some_and(|r| r <= 3));
            if case["category"] == "clean_guard" {
                clean += usize::from(hit);
            }
            rows.push(json!({"id":case["id"],"input":input,"expected":expected,"rank":rank,"candidates":candidates}));
        }
        println!(
            "W3 {name}: top1={top1}/{} top3={top3} clean_guard={clean}",
            cases.len()
        );
        match name {
            "blind-typing-holdout.json" => {
                assert!(top1 >= 29);
                assert_eq!(clean, 10);
            }
            "lexicon-eval-corpus.json" => assert!(top1 >= 240),
            "w3-unseen.json" => assert!(top1 >= 15),
            _ => {}
        }
        summary.push(json!({"name":name,"top1":top1,"top3":top3,"clean_guard":clean,"cases":rows}));
    }
    super::STATIC_ONLY.with(|flag| flag.set(false));
    if let Ok(output) = std::env::var("MSIME_W3_OUTPUT") {
        std::fs::write(output, serde_json::to_vec_pretty(&summary).unwrap()).unwrap();
    }
}

#[test]
fn decode_200_keys() {
    let Ok(lexicon) = std::env::var("MSIME_LEXICON_DIR") else {
        return;
    };
    let temp = tempfile::tempdir().unwrap();
    let mut session = build_ios_session(
        Path::new(&lexicon),
        temp.path(),
        autocorrect_type::TRANSPOSITION
            | autocorrect_type::NEIGHBOR
            | autocorrect_type::MISSING_OR_EXTRA,
        false,
    );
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
    assert_eq!(sentences.iter().map(|s| s.len()).sum::<usize>(), 200);
    let mut samples = Vec::new();
    for _ in 0..5 {
        session.reset_cache();
        for text in sentences {
            for b in text.bytes() {
                let now = Instant::now();
                session.character(b, false);
                samples.push(now.elapsed().as_secs_f64() * 1000.0);
            }
            session.command(Command::Cancel);
        }
    }
    samples.sort_by(f64::total_cmp);
    println!(
        "DECODE_200_KEYS_MS p50={:.6} p95={:.6}",
        samples[samples.len() / 2],
        samples[samples.len() * 95 / 100]
    );
}
