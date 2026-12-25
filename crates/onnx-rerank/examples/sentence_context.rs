//! 离线逐键重放。只在分开的诊断阶段等模型，用两列分别报告即时、语义首选。
use msime_engine::ordering::CandidateScorer;
use msime_engine::sentence::{ContextWorker, SentenceIndex, SentenceSession};
use msime_engine::touch::KeyTouch;
use msime_onnx_rerank::{slim::MappedScorer, OnnxScorer};
use std::sync::Arc;
use std::{env, fs, io::Write, path::PathBuf, time::Instant};

fn touches(row: &[&str]) -> Result<Vec<KeyTouch>, &'static str> {
    if let Some(offsets) = row.get(6).filter(|s| !s.is_empty()) {
        let touches = offsets
            .split(',')
            .map(|value| {
                let dx = value.parse::<i8>().map_err(|_| "落点格式错误")?;
                if dx.unsigned_abs() > 10 {
                    return Err("落点超出键宽");
                }
                Ok(KeyTouch { dx, dy: 0, copy: 0 })
            })
            .collect::<Result<Vec<_>, _>>()?;
        if touches.len() != row[3].len() {
            return Err("按键与落点数量不匹配");
        }
        return Ok(touches);
    }
    // 旧回放只在生成触点时使用标注，模型和词图仅接收实按与偏移。
    let keyboard = b" qwertyuiop asdfghjkl zxcvbnm ";
    let pos = |key: u8| keyboard.iter().position(|k| *k == key).unwrap() as i8;
    Ok(row[3]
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
        .collect())
}

fn flag(name: &str) -> Result<bool, String> {
    match env::var(name).as_deref() {
        Ok("1") => Ok(true),
        Ok("0") | Err(env::VarError::NotPresent) => Ok(false),
        _ => Err(format!("{name} 只接受 0 或 1")),
    }
}

// tail 限制有节拍的结尾范围。burst 是末尾不再等待的键间隔数，不含空格。
fn paced(i: usize, len: usize, tail: usize, burst: usize) -> bool {
    i > 0 && len - i <= tail && len - i > burst
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    #[cfg(target_vendor = "apple")]
    #[allow(unsafe_code)]
    {
        extern "C" {
            fn pthread_set_qos_class_self_np(qos_class: u32, relative_priority: i32) -> i32;
        }
        // QOS_CLASS_USER_INTERACTIVE (0x21)：对齐真实键盘主线程调度优先级，避免后台守护进程抢占测速核。
        unsafe {
            let _ = pthread_set_qos_class_self_np(0x21, 0);
        }
    }
    let directory = PathBuf::from(env::var("LEX")?);
    if let Some(target) = env::var_os("COMPILE_INDEX") {
        SentenceIndex::compile(&directory, &PathBuf::from(target))?;
        return Ok(());
    }
    let baseline = flag("BASELINE")?;
    let arena = !flag("TRIM_ARENA")?;
    let edges = flag("EDGES")?;
    let prefix_limit = env::var("PREFIX_LIMIT").map_or(Ok(512usize), |n| n.parse())?;
    if !(64..=512).contains(&prefix_limit) {
        return Err("PREFIX_LIMIT 必须介于 64 和 512".into());
    }
    eprintln!(
        "model={} arena={} prefix_limit={}",
        !baseline,
        !baseline && arena && env::var_os("MAPPED_WEIGHTS").is_none(),
        if baseline { 0 } else { prefix_limit }
    );
    let loading = Instant::now();
    let weights = env::var_os("MAPPED_WEIGHTS");
    let mapped = env::var_os("SENTENCE_INDEX");
    let frost_prewarm = env::var_os("FROST_DIR").map(PathBuf::from);
    let colloc_prewarm = env::var_os("COLLOC_TABLE").map(PathBuf::from);
    let phrase_prewarm = env::var_os("PHRASE_TABLE").map(PathBuf::from);
    let frost_words = flag("FROST_WORDS")?;
    let (model_res, index_opt, _warm_colloc, _warm_frost, _warm_phrase) =
        std::thread::scope(|scope| {
            let colloc_task = colloc_prewarm
                .as_deref()
                .map(|p| scope.spawn(move || SentenceIndex::prewarm_collocations(p)));
            let frost_task = frost_prewarm.as_deref().map(|dir| {
                scope.spawn(move || SentenceIndex::prewarm_frost_with_words(dir, frost_words))
            });
            let phrase_task = phrase_prewarm
                .as_deref()
                .map(|p| scope.spawn(move || SentenceIndex::prewarm_phrases(p)));
            let index_task = scope.spawn(|| match mapped.as_ref() {
                Some(path) => SentenceIndex::mapped(&directory, &PathBuf::from(path)),
                None => SentenceIndex::load(&directory),
            });
            let model_res: Result<Option<Box<dyn CandidateScorer>>, Box<dyn std::error::Error>> =
                (|| {
                    if baseline {
                        if edges || weights.is_some() {
                            return Err("BASELINE 不能使用神经模型参数".into());
                        }
                        Ok(None)
                    } else if let Some(path) = weights {
                        if edges || prefix_limit > 256 {
                            return Err("映射版自带边缓存，须显式设置 PREFIX_LIMIT≤256".into());
                        }
                        eprintln!("weights=mapped");
                        let mut mapped = MappedScorer::open_with_storage(
                            &PathBuf::from(path),
                            prefix_limit,
                            flag("BF16_KV")?,
                        )?;
                        mapped.diagnostics = flag("WEIGHT_STATS")?;
                        if env::var_os("COMPACT_KV").is_some() {
                            mapped.compact = flag("COMPACT_KV")?;
                        }
                        Ok(Some(Box::new(mapped) as Box<dyn CandidateScorer>))
                    } else {
                        let directory = PathBuf::from(env::var("MODEL")?);
                        let scorer = OnnxScorer::load_file(
                            &directory.join("lm_step.ort"),
                            &fs::read_to_string(directory.join("model.json"))?,
                            &fs::read_to_string(directory.join("vocab.json"))?,
                            1,
                            arena,
                        )?
                        .with_prefix_limit(prefix_limit);
                        Ok(Some(Box::new(if edges {
                            scorer.with_edge_memo()
                        } else {
                            scorer
                        }) as Box<dyn CandidateScorer>))
                    }
                })();
            let warm_c = colloc_task.and_then(|t| t.join().ok().flatten());
            let warm_f = frost_task.and_then(|t| t.join().ok().flatten());
            let warm_p = phrase_task.and_then(|t| t.join().ok().flatten());
            let idx = index_task.join().ok().flatten();
            (model_res, idx, warm_c, warm_f, warm_p)
        });
    let mut model = model_res?;
    eprintln!("edges={edges}");
    let index = index_opt.ok_or("读取词库或整句索引失败")?;
    let trace = flag("GRAPH_TRACE")?;
    let finalists = flag("FINAL_TRACE")?;
    let mut diagnostic = std::io::BufWriter::new(std::io::stderr());
    let row_ids = flag("ROW_IDS")?;
    let capture = flag("READY_POOL")?;
    let index = if capture {
        index.with_pool_trace()
    } else {
        index
    };
    let neural = flag("NEURAL")?;
    let index = if neural {
        index.with_neural_search()
    } else {
        index
    };
    let lookahead = flag("LOOKAHEAD")?;
    let stream = flag("STREAM")?;
    if stream && !neural {
        return Err("STREAM 需要 NEURAL".into());
    }
    let index = if stream {
        index.with_streaming()
    } else {
        index
    };
    let retain = flag("RETAIN")?;
    let predict = flag("PREDICT_PATH")?;
    if predict && !(stream && retain) {
        return Err("PREDICT_PATH 需要 STREAM 和 RETAIN".into());
    }
    let index = if predict {
        index.with_path_forecast()
    } else {
        index
    };
    eprintln!("predict_path={predict}");
    let structural = flag("MULTI")?;
    let gaps = flag("GAPS")?;
    eprintln!("gaps={gaps} mapped={}", mapped.is_some());
    let index = if gaps {
        index.with_missing_letters()
    } else {
        index.without_missing_letters()
    };
    let index = if structural {
        index.with_structural_edits()
    } else {
        index
    };
    let index = if retain { index.with_history() } else { index };
    let index = if flag("LEAN")? {
        index.with_compact_caches()
    } else {
        index
    };
    if lookahead && !neural {
        return Err("LOOKAHEAD 需要 NEURAL".into());
    }
    let index = if lookahead {
        index.with_lookahead()
    } else {
        index
    };
    let options = msime_engine::sentence::FrostOptions {
        words: flag("FROST_WORDS")?,
        wanxiang: flag("WANXIANG")?,
        links: flag("LINKS")?,
        local_context: flag("LOCAL_CONTEXT")?,
        semantic: flag("LNS6")?,
        forward: flag("LNLM")?,
        backward: flag("LNBR")?,
        sequence: flag("SEQUENCE")?,
        concepts: flag("CONCEPTS")?,
        early_context: flag("EARLY_CONTEXT")?,
    };
    if options.local_context && !(options.wanxiang && options.concepts && retain) {
        return Err("LOCAL_CONTEXT 需要 WANXIANG、CONCEPTS 和 RETAIN".into());
    }
    if options.links && !options.wanxiang {
        return Err("LINKS 需要 WANXIANG".into());
    }
    if options.early_context && !(options.sequence || options.concepts) {
        return Err("EARLY_CONTEXT 需要 SEQUENCE 或 CONCEPTS".into());
    }
    let sequence = options.sequence || options.concepts;
    eprintln!(
        "sequence={} concepts={} early_context={}",
        options.sequence, options.concepts, options.early_context
    );
    let requested = options.words
        || sequence
        || options.wanxiang
        || options.semantic
        || options.forward
        || options.backward;
    let has_colloc = env::var_os("COLLOC_TABLE").is_some();
    if (requested && env::var_os("FROST_DIR").is_none() && !has_colloc)
        || (has_colloc
            && (options.words
                || options.sequence
                || options.concepts
                || options.semantic
                || options.forward
                || options.backward))
        || (!neural
            && (options.words
                || options.sequence
                || (options.concepts && !options.local_context)
                || options.semantic
                || options.forward
                || options.backward
                || (options.wanxiang && !retain)))
    {
        return Err("请为外部数据指定 FROST_DIR 或 COLLOC_TABLE 和对应的词图策略".into());
    }
    eprintln!(
        "words={} grammar={} colloc={} semantic={} forward={} backward={}",
        options.words,
        options.wanxiang,
        has_colloc,
        options.semantic,
        options.forward,
        options.backward
    );
    let index = if let Some(path) = env::var_os("COLLOC_TABLE") {
        index.with_collocations(&PathBuf::from(path), options.links)?
    } else if let Some(dir) = env::var_os("FROST_DIR") {
        index.with_frost(&PathBuf::from(dir), options)?
    } else {
        index
    };
    let index = if let Some(path) = env::var_os("PHRASE_TABLE") {
        let sounds = !flag("NO_PHRASE_SOUNDS")?;
        let hanzi = !flag("NO_PHRASE_HANZI")?;
        eprintln!("phrase_sounds={sounds} phrase_hanzi={hanzi}");
        index.with_phrases(&PathBuf::from(path), sounds, hanzi)?
    } else {
        index
    };
    let index = Arc::new(index);
    drop((_warm_colloc, _warm_frost, _warm_phrase));
    eprintln!(
        "load_us={} capture={capture} finalists={finalists}",
        loading.elapsed().as_micros()
    );
    let incremental = !baseline && flag("INCREMENTAL")?;
    let tail = env::var("TAIL_KEYS")
        .ok()
        .map(|v| v.parse::<usize>())
        .transpose()?
        .unwrap_or(usize::MAX);
    let burst = env::var("BURST_TAIL").map_or(Ok(0usize), |n| n.parse())?;
    let fresh = flag("FRESH_SESSION")?;
    let intervals = flag("TRACE_INTERVALS")?;
    if burst > 0 && tail != usize::MAX {
        return Err("BURST_TAIL 与 TAIL_KEYS 用于不同节拍，请分开运行".into());
    }
    let mut out = std::io::BufWriter::new(fs::File::create(env::var("OUTPUT")?)?);
    // GAP_US 模拟末键到空格的固定间隔，期间不查模型是否完成。零表示立即空格。
    let gap = env::var("GAP_US")
        .ok()
        .map(|v| v.parse::<u64>())
        .transpose()?;
    let pace = env::var("PACE_US")
        .ok()
        .map(|v| v.parse::<u64>())
        .transpose()?
        .unwrap_or(0);
    if burst > 0 && pace == 0 {
        return Err("BURST_TAIL 需要正的 PACE_US".into());
    }
    let worker = if gap.is_some() && !baseline {
        let model = model.take().unwrap();
        Some(if incremental {
            ContextWorker::incremental(model, index.clone())?
        } else {
            ContextWorker::start(model)?
        })
    } else {
        None
    };
    let timing = flag("TIMING")?;
    let offline_trace = trace && gap.is_none();
    if row_ids && (!timing || (gap != Some(0) && !offline_trace)) {
        return Err("ROW_IDS 需要 TIMING=1 以及 GAP_US=0 或独立 GRAPH_TRACE".into());
    }
    if (trace || finalists) && gap.is_some() {
        return Err("词图诊断与计时须分别运行".into());
    }
    if capture && (gap != Some(0) || !row_ids) {
        return Err("READY_POOL 仅供 GAP_US=0 ROW_IDS=1 的单独诊断".into());
    }
    if (baseline || (gap.is_some() && !incremental)) && neural {
        return Err("逐音节搜索需要离线模式或增量预测，不能与纯主解码同时开启".into());
    }
    eprintln!("baseline={baseline} incremental={incremental} neural={neural} lookahead={lookahead} retain={retain} multi={structural} stream={stream} gap_us={gap:?} pace_us={pace} trace={trace}");
    eprintln!(
        "fresh_session={fresh} tail_keys={tail} burst_tail={burst} trace_intervals={intervals}"
    );
    let new_session = || {
        if baseline {
            SentenceSession::new(&index)
        } else if incremental {
            SentenceSession::incremental(&index)
        } else {
            SentenceSession::contextual(&index)
        }
    };
    let mut session = new_session();
    let mut committed_buf = String::with_capacity(256);
    for (id, line) in fs::read_to_string(env::var("REPLAY")?)?
        .lines()
        .skip(1)
        .enumerate()
    {
        let row: Vec<_> = line.split('\t').collect();
        if row.len() < 5 || row[3].is_empty() || !row[3].bytes().all(|k| k.is_ascii_lowercase()) {
            return Err(format!("实按输入无效，行号 {}", id + 1).into());
        }
        if row_ids && row.get(6).is_none_or(|dx| dx.is_empty()) {
            return Err(format!(
                "带行号回放必须提供实测或预先冻结的逐键落点，行号 {}",
                id + 1
            )
            .into());
        }
        if let Some(worker) = &worker {
            worker.reset(&mut session);
        } else {
            session.clear();
            if let Some(model) = model.as_deref_mut() {
                model.context_changed("");
            }
        }
        // 只重建主会话。进程、映射页和工作线程保持存活，不能当作键盘冷启动。
        if fresh && id != 0 {
            session = new_session();
        }
        let mut gaps = intervals.then(|| Vec::with_capacity(row[3].len()));
        let mut times = Vec::with_capacity(row[3].len());
        let mut last = Instant::now();
        let mut interval = 0;
        let mut previous = last;
        for (i, (key, touch)) in row[3].bytes().zip(touches(&row)?).enumerate() {
            if pace > 0 && paced(i, row[3].len(), tail, burst) {
                std::thread::sleep(
                    std::time::Duration::from_micros(pace).saturating_sub(previous.elapsed()),
                );
            }
            let start = Instant::now();
            interval = (start - previous).as_nanos();
            if i > 0 {
                if let Some(log) = &mut gaps {
                    log.push(interval);
                }
            }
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
        let mut has_committed = false;
        if gap == Some(0) {
            committed_buf.clear();
            let start = Instant::now();
            if let Some(worker) = &worker {
                applied = worker.poll_ready(&mut session);
            }
            let picked = session.best().map_or("", |p| p.text.as_str());
            std::hint::black_box(picked);
            poll_ns = start.elapsed().as_nanos();
            elapsed = (start - last).as_nanos();
            committed_buf.push_str(picked);
            has_committed = true;
        }
        let advanced = session.advanced();
        let fast = if has_committed {
            committed_buf.clone()
        } else {
            session.best().map(|p| p.text.clone()).unwrap_or_default()
        };
        let canonical = session
            .best()
            .map(|p| p.pinyin.replace('\'', ""))
            .unwrap_or_default();
        let mut pool = String::new();
        if trace || finalists {
            writeln!(diagnostic, "ROW\t{}", id + 1)?;
            if trace {
                session.trace_graph(&mut diagnostic)?;
            }
            if finalists {
                session.trace_final(&mut diagnostic)?;
            }
        }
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
                std::hint::black_box(session.best().map(|p| p.text.clone()));
                poll_ns = start.elapsed().as_nanos();
            }
        } else if let Some(mut job) = session.take_job() {
            let start = Instant::now();
            session.prepare_semantic(&mut job, model.as_deref_mut().unwrap());
            pool = job.alternatives().collect::<Vec<_>>().join("|");
            let updated = if trace {
                session.flush_trace(&mut diagnostic)?;
                job.score_with_trace(model.as_deref_mut().unwrap(), Some(&mut diagnostic))
            } else {
                job.score(model.as_deref_mut().unwrap())
            };
            if let Some(updated) = updated {
                assert!(session.apply(updated));
            } else {
                eprintln!("row={} semantic_fallback=true", id + 1);
            }
            elapsed = start.elapsed().as_nanos();
        }
        if let Some(gaps) = gaps {
            eprintln!("INTERVALS {} {gaps:?}", id + 1);
        }
        let best = session.best().map_or("", |p| p.text.as_str());
        let mut extra = if timing {
            format!("\t{advanced}\t{interval}")
        } else {
            String::new()
        };
        if row_ids {
            extra.push_str(&format!("\t{}\t{}", id + 1, row[3]));
        }
        if row_ids && offline_trace {
            // 标记独立的离线诊断，不能被严格的十二列即时计时报告接受。
            extra.push_str("\toffline");
        }
        if capture {
            let (stage, available) = session.ready_pool();
            // 无快照时只能确认首选，不能把它当成一个完整的候选池。
            let stage = if available.is_empty() {
                "headOnly"
            } else {
                stage
            };
            pool = available.join("|");
            extra.push_str(&format!("\t{stage}"));
        }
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
        let stats = worker.finish().map_err(|_| "语义工作线程异常退出")?;
        eprintln!("{stats:?}");
    }
    out.flush()?;
    diagnostic.flush()?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::paced;
    #[test]
    fn the_last_pair_can_have_no_artificial_gap_without_shortening_the_lead_in() {
        let waits = |len, tail, burst| {
            (0..len)
                .filter(|&i| paced(i, len, tail, burst))
                .collect::<Vec<_>>()
        };
        assert_eq!(waits(5, usize::MAX, 0), [1, 2, 3, 4]);
        assert_eq!(waits(5, usize::MAX, 1), [1, 2, 3]);
        assert_eq!(waits(5, 1, 0), [4]);
        assert!(waits(1, usize::MAX, 0).is_empty());
        assert!(waits(2, usize::MAX, 1).is_empty());
    }
}
