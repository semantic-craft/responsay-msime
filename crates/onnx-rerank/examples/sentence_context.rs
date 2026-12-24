//! 离线逐键重放。只在分开的诊断阶段等模型，用两列分别报告即时、语义首选。
use msime_engine::sentence::{ContextWorker, SentenceIndex, SentenceSession};
use msime_engine::touch::KeyTouch;
use msime_onnx_rerank::OnnxScorer;
use std::sync::Arc;
use std::{env, fs, io::Write, path::PathBuf, time::Instant};

fn touches(row: &[&str]) -> Vec<KeyTouch> {
    let keyboard = b" qwertyuiop asdfghjkl zxcvbnm ";
    let pos = |key: u8| keyboard.iter().position(|k| *k == key).unwrap() as i8;
    row[3]
        .bytes()
        .enumerate()
        .map(|(i, b)| {
            let dx = if row[1].starts_with("edge") && i >= row[4].parse().unwrap() {
                (pos(row[2].as_bytes()[i]) - pos(b)) * 9
            } else {
                0
            };
            KeyTouch { dx, dy: 0, copy: 0 }
        })
        .collect()
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let directory = PathBuf::from(env::var("MODEL")?);
    let model = OnnxScorer::load_file(
        &directory.join("lm_step.ort"),
        &fs::read_to_string(directory.join("model.json"))?,
        &fs::read_to_string(directory.join("vocab.json"))?,
        1,
        true,
    )?;
    let index = SentenceIndex::load(&PathBuf::from(env::var("LEX")?)).ok_or("读取词库失败")?;
    let index = if env::var_os("NEURAL").is_some() {
        index.with_neural_search()
    } else {
        index
    };
    let index = if let Some(dir) = env::var_os("FROST_DIR") {
        index.with_frost(
            &PathBuf::from(dir),
            msime_engine::sentence::FrostOptions {
                words: env::var_os("FROST_WORDS").is_some(),
                wanxiang: env::var_os("WANXIANG").is_some(),
                semantic: env::var_os("LNS6").is_some(),
            },
        )?
    } else {
        index
    };
    let index = Arc::new(index);
    let incremental = env::var_os("INCREMENTAL").is_some();
    let tail = env::var("TAIL_KEYS")
        .ok()
        .map(|v| v.parse::<usize>())
        .transpose()?
        .unwrap_or(usize::MAX);
    let mut out = std::io::BufWriter::new(fs::File::create(env::var("OUTPUT")?)?);
    let baseline = env::var_os("BASELINE").is_some();
    // GAP_US 模拟末键到空格的固定间隔，期间不查模型是否完成。零表示立即空格。
    let gap = env::var("GAP_US")
        .ok()
        .map(|v| v.parse::<u64>())
        .transpose()?;
    let mut model = Some(model);
    let pace = env::var("PACE_US")
        .ok()
        .map(|v| v.parse::<u64>())
        .transpose()?
        .unwrap_or(0);
    let worker = if gap.is_some() && !baseline {
        let model = Box::new(model.take().unwrap());
        Some(if incremental {
            ContextWorker::incremental(model, index.clone())?
        } else {
            ContextWorker::start(model)?
        })
    } else {
        None
    };
    let timing = env::var_os("TIMING").is_some();
    let mut session = if baseline {
        SentenceSession::new(&index)
    } else if incremental {
        SentenceSession::incremental(&index)
    } else {
        SentenceSession::contextual(&index)
    };
    for line in fs::read_to_string(env::var("REPLAY")?)?.lines().skip(1) {
        let row: Vec<_> = line.split('\t').collect();
        session.clear();
        let mut times = Vec::new();
        let mut last = Instant::now();
        let mut interval = 0;
        let mut previous = last;
        for (i, (key, touch)) in row[3].bytes().zip(touches(&row)).enumerate() {
            if i > 0 && pace > 0 && row[3].len() - i <= tail {
                std::thread::sleep(
                    std::time::Duration::from_micros(pace).saturating_sub(previous.elapsed()),
                );
            }
            let start = Instant::now();
            interval = (start - previous).as_nanos();
            previous = start;
            if let Some(worker) = &worker {
                worker.poll(&mut session);
            }
            assert!(session.push(key, Some(touch)));
            if let Some(worker) = &worker {
                worker.submit(&mut session);
            }
            std::hint::black_box(session.best());
            last = Instant::now();
            times.push((last - start).as_nanos());
        }
        // 立即空格先轮询，再复制首选和读音，统计工作不给模型额外的时间。
        let mut elapsed = 0;
        let mut applied = false;
        let mut poll_ns = 0;
        if gap == Some(0) {
            let start = Instant::now();
            elapsed = (start - last).as_nanos();
            if let Some(worker) = &worker {
                applied = worker.poll(&mut session);
            }
            std::hint::black_box(session.best());
            poll_ns = start.elapsed().as_nanos();
        }
        let advanced = session.advanced();
        let fast = session.best().map(|p| p.text.clone()).unwrap_or_default();
        let canonical = session
            .best()
            .map(|p| p.pinyin.replace('\'', ""))
            .unwrap_or_default();
        let mut pool = String::new();
        if let Some(us) = gap {
            if us > 0 {
                std::thread::sleep(
                    std::time::Duration::from_micros(us).saturating_sub(last.elapsed()),
                );
                elapsed = last.elapsed().as_nanos();
                let start = Instant::now();
                if let Some(worker) = &worker {
                    applied = worker.poll(&mut session);
                }
                std::hint::black_box(session.best());
                poll_ns = start.elapsed().as_nanos();
            }
        } else if let Some(mut job) = session.take_job() {
            let start = Instant::now();
            session.prepare_semantic(&mut job, model.as_mut().unwrap());
            pool = job.alternatives().collect::<Vec<_>>().join("|");
            let updated = job.score(model.as_mut().unwrap()).ok_or("模型打分失败")?;
            assert!(session.apply(updated));
            elapsed = start.elapsed().as_nanos();
        }
        let best = session.best().map_or("", |p| p.text.as_str());
        let extra = if timing {
            format!("\t{advanced}\t{interval}")
        } else {
            String::new()
        };
        writeln!(
            out,
            "{fast}\t{}\t{canonical}\t{best}\t{elapsed}\t{pool}\t{applied}\t{poll_ns}{extra}",
            times
                .iter()
                .map(u128::to_string)
                .collect::<Vec<_>>()
                .join(",")
        )?;
    }
    if let Some(worker) = worker {
        worker.shutdown().map_err(|_| "语义工作线程异常退出")?;
    }
    out.flush()?;
    Ok(())
}
