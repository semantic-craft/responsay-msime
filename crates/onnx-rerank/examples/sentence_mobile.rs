//! 只供原生实验宿主回放的独立库，不替换键盘发布版的 ABI。
//! 由宿主串行调用。传入实际按键与触点，返回当前整句，接口中没有目标答案。
#![allow(unsafe_code)]
#![deny(unsafe_op_in_unsafe_fn)]

use msime_engine::sentence::{ContextWorker, FrostOptions, SentenceIndex, SentenceSession};
use msime_engine::touch::KeyTouch;
use msime_onnx_rerank::slim::MappedScorer;
#[cfg(feature = "runtime")]
use msime_onnx_rerank::OnnxScorer;
use std::{
    ffi::{c_char, CStr},
    panic::{catch_unwind, AssertUnwindSafe},
    path::Path,
    sync::Arc,
};

pub struct Mobile {
    session: SentenceSession<'static>,
    worker: Option<ContextWorker>,
    raw: Vec<u8>,
    epoch: u64,
    failed: bool,
    active: u32,
    buffered: bool,
    #[cfg(test)]
    pushed: usize,
}

impl Mobile {
    fn open(lexicon: &Path, pack: &Path, model: &Path, flags: u32) -> Option<Self> {
        if pack.as_os_str().is_empty() || flags >= 12 || flags & 3 != 0 && !model.is_file() {
            return None;
        }
        let compact = flags & 1 != 0;
        let semantic = flags & 2 != 0;
        let local = flags & 4 != 0;
        let phrases = flags & 8 != 0;
        let phrase_path = pack.join("sentence.local");
        let colloc_path = pack.join("sentence.colloc");
        let idx_path = pack.join("sentence.idx");
        let use_colloc = colloc_path.is_file() && !semantic && !local;
        let (index_opt, scorer, _warm_colloc, _warm_frost, _warm_phrase) =
            std::thread::scope(|scope| {
                let colloc_task = use_colloc.then(|| {
                    let p = colloc_path.as_path();
                    scope.spawn(move || SentenceIndex::prewarm_collocations(p))
                });
                let frost_task =
                    (!use_colloc).then(|| scope.spawn(|| SentenceIndex::prewarm_frost(pack)));
                let phrase_task = phrases.then(|| {
                    let p = phrase_path.as_path();
                    scope.spawn(move || SentenceIndex::prewarm_phrases(p))
                });
                let idx_task = scope.spawn(|| SentenceIndex::mapped(lexicon, &idx_path));
                let scorer = Self::model(model, compact);
                let warm_c = colloc_task.and_then(|t| t.join().ok().flatten());
                let warm_f = frost_task.and_then(|t| t.join().ok().flatten());
                let warm_p = phrase_task.and_then(|t| t.join().ok().flatten());
                (
                    idx_task.join().ok().flatten(),
                    scorer,
                    warm_c,
                    warm_f,
                    warm_p,
                )
            });
        let mut index = index_opt?
            .with_history()
            .with_compact_caches()
            .with_structural_edits()
            .with_missing_letters();
        let grammar_mounted = if use_colloc {
            index.mount_collocations(&colloc_path, phrases).is_ok()
        } else {
            index
                .mount_frost(
                    pack,
                    FrostOptions {
                        wanxiang: true,
                        sequence: semantic,
                        concepts: semantic || local,
                        local_context: local,
                        links: local || phrases,
                        ..Default::default()
                    },
                )
                .is_ok()
        };
        let mut active = u32::from(grammar_mounted);
        if local && active != 0 {
            active |= 32;
        }
        if phrases {
            index = index.with_phrases(&phrase_path, true, true).ok()?;
            active |= 64;
        }
        drop((_warm_colloc, _warm_frost, _warm_phrase));
        if scorer.is_some() {
            index = index.with_neural_search().with_lookahead().with_streaming();
            if local || phrases {
                index = index.with_path_forecast();
            }
        }
        let index = Arc::new(index);
        let worker = scorer.and_then(|(scorer, flag)| {
            let w = ContextWorker::incremental(scorer, index.clone()).ok()?;
            active |= flag;
            if semantic && active & 1 != 0 {
                active |= 16;
            }
            Some(w)
        });
        let session = SentenceSession::shared(index, worker.as_ref())?;
        Some(Self {
            session,
            worker,
            raw: Vec::new(),
            epoch: 0,
            failed: false,
            active,
            buffered: false,
            #[cfg(test)]
            pushed: 0,
        })
    }

    fn model(
        path: &Path,
        compact: bool,
    ) -> Option<(Box<dyn msime_engine::ordering::CandidateScorer>, u32)> {
        if path.as_os_str().is_empty() {
            return None;
        }
        if path.is_file() {
            if compact {
                let mut scorer = MappedScorer::open_with_storage(path, 192, true).ok()?;
                scorer.compact = true;
                return Some((Box::new(scorer), 4 | 8));
            }
            return Some((Box::new(MappedScorer::open(path, 192).ok()?), 4));
        }
        #[cfg(feature = "runtime")]
        {
            let scorer = OnnxScorer::load_file(
                &path.join("lm_step.ort"),
                &std::fs::read_to_string(path.join("model.json")).ok()?,
                &std::fs::read_to_string(path.join("vocab.json")).ok()?,
                1,
                false,
            )
            .ok()?
            .with_prefix_limit(192)
            .with_edge_memo();
            return Some((Box::new(scorer), 2));
        }
        #[cfg(not(feature = "runtime"))]
        None
    }

    fn retire(&mut self) {
        if let Some(worker) = self.worker.take() {
            worker.poll(&mut self.session);
        }
        self.session.retire_semantics();
        self.active &= 1 | 64;
    }

    fn clear(&mut self) {
        self.buffered = false;
        if let Some(w) = &self.worker {
            w.reset(&mut self.session);
        } else {
            self.session.clear();
        }
        self.raw.clear();
    }

    fn update(&mut self, epoch: u64, raw: &[u8], dx: i8) -> Option<&str> {
        self.edit(epoch, raw, dx, true)
    }

    fn edit(&mut self, epoch: u64, raw: &[u8], dx: i8, publish: bool) -> Option<&str> {
        let invalid = raw.is_empty()
            || raw.len() > 128
            || !raw.iter().all(u8::is_ascii_lowercase)
            || dx.unsigned_abs() > 10;
        if epoch != self.epoch || invalid {
            self.clear();
            self.epoch = epoch;
            if invalid {
                return None;
            }
        }
        // 多键合批的第一个实按也要接收上个前缀已完成的分数。后续只追加并
        // 验证，不在批内投递中间任务，也不为下一键或空格等待神经线程。
        if !self.buffered {
            if let Some(w) = &self.worker {
                w.poll(&mut self.session);
            }
        }
        // 同串只读取已经完成的结果。回删与句中编辑保留未改变部分的实触落点。
        let changed = self.buffered || raw != self.raw;
        if !raw.starts_with(&self.raw) {
            let shared = self.raw.iter().zip(raw).take_while(|(a, b)| a == b).count();
            self.raw.truncate(shared);
            self.session.truncate_buffered(shared);
            self.buffered = true;
        }
        for &key in &raw[self.raw.len()..] {
            let last = self.raw.len() + 1 == raw.len();
            let touch = Some(KeyTouch {
                dx: if last { dx } else { 0 },
                dy: 0,
                copy: 0,
            });
            self.buffered = !last || !publish;
            let ok = if self.buffered {
                self.session.push_buffered(key, touch)
            } else {
                self.session.push(key, touch)
            };
            if !ok {
                self.clear();
                return None;
            }
            self.raw.push(key);
            #[cfg(test)]
            {
                self.pushed += 1;
            }
        }
        if !publish {
            return None;
        }
        if self.buffered {
            self.session.flush_buffered();
            self.buffered = false;
        }
        if changed {
            if let Some(w) = &self.worker {
                w.submit(&mut self.session);
                w.poll(&mut self.session);
            }
        }
        self.session.best().map(|p| p.text.as_str())
    }
}

/// # Safety
/// 路径在调用期间有效，以零结尾且为 UTF-8。词库和只读索引目录必填，模型参数传空串、原模型目录或只读 sentence.weights 文件。
#[no_mangle]
pub unsafe extern "C" fn sentence_mobile_open(
    lexicon: *const c_char,
    pack: *const c_char,
    model: *const c_char,
) -> *mut Mobile {
    // SAFETY: 兼容当前回放宿主，指针有效性与下方入口相同。
    unsafe { sentence_mobile_open_with_flags(lexicon, pack, model, 0) }
}

/// # Safety
/// 三个指针必须指向调用期间有效、零结尾的 UTF-8 路径。
/// 1 启用 BF16 及节点回收，2 启用白霜序列和词义分，两者都要求映射权重。
/// 4 在主路使用白霜词义，8 在主路使用量化字序表，两者互斥。
/// 启用位 64 表示字序表通过校验，降级时随主解码保留到本句结束。
#[no_mangle]
pub unsafe extern "C" fn sentence_mobile_open_with_flags(
    lexicon: *const c_char,
    pack: *const c_char,
    model: *const c_char,
    flags: u32,
) -> *mut Mobile {
    if lexicon.is_null() || pack.is_null() || model.is_null() {
        return std::ptr::null_mut();
    }
    catch_unwind(|| {
        // SAFETY: 三个路径在此同步调用内有效，构造完成后不会保留外部指针。
        let (lexicon, pack, model) = unsafe {
            (
                CStr::from_ptr(lexicon),
                CStr::from_ptr(pack),
                CStr::from_ptr(model),
            )
        };
        Mobile::open(
            Path::new(lexicon.to_str().ok()?),
            Path::new(pack.to_str().ok()?),
            Path::new(model.to_str().ok()?),
            flags,
        )
    })
    .ok()
    .flatten()
    .map_or(std::ptr::null_mut(), |m| Box::into_raw(Box::new(m)))
}

/// 只读诊断，不等待模型和线程。
#[no_mangle]
pub extern "C" fn sentence_mobile_live_workers() -> usize {
    ContextWorker::live_count()
}

/// # Safety
/// 仅传入存活的独占句柄。返回万象 1、原图 2、只读权重 4、压缩缓存 8、序列与词义 16。
#[no_mangle]
pub unsafe extern "C" fn sentence_mobile_active(handle: *const Mobile) -> u32 {
    // SAFETY: 句柄由调用者独占，只读标志不访问后台工作线程。
    unsafe { handle.as_ref() }.map_or(0, |m| m.active)
}

/// # Safety
/// 仅限按键串行队列上的独占句柄。注销在途工作，无需等待线程退出。
#[no_mangle]
pub unsafe extern "C" fn sentence_mobile_retire(handle: *mut Mobile) {
    // SAFETY: 句柄在调用期间存活且不与更新、关闭重叠。
    let Some(state) = (unsafe { handle.as_mut() }) else {
        return;
    };
    if catch_unwind(AssertUnwindSafe(|| state.retire())).is_err() {
        state.failed = true;
    }
}

/// # Safety
/// 只记录排队中的中间按键。按键串有效且以零结尾，独占句柄直到返回。
#[no_mangle]
pub unsafe extern "C" fn sentence_mobile_stage(
    handle: *mut Mobile,
    epoch: u64,
    raw: *const c_char,
    dx: i8,
) {
    if handle.is_null() || raw.is_null() {
        return;
    }
    // SAFETY: 调用者保证句柄和按键串有效且互不重叠。
    let state = unsafe { &mut *handle };
    if !state.failed
        && catch_unwind(AssertUnwindSafe(|| {
            // SAFETY: 按键串只在这次同步调用期间借用。
            let keys = unsafe { CStr::from_ptr(raw) }.to_bytes();
            state.edit(epoch, keys, dx, false);
        }))
        .is_err()
    {
        state.failed = true;
    }
}

/// # Safety
/// 独占有效句柄。输入为有效的零结尾 ASCII 串，输出指向可写的独立字节区。
/// 返回实际写入的 UTF-8 字节数，不含结束符。空输入清空当前段。
#[no_mangle]
pub unsafe extern "C" fn sentence_mobile_update(
    handle: *mut Mobile,
    epoch: u64,
    raw: *const c_char,
    dx: i8,
    output: *mut u8,
    cap: usize,
) -> usize {
    if handle.is_null() || raw.is_null() || output.is_null() {
        return 0;
    }
    catch_unwind(AssertUnwindSafe(|| {
        // SAFETY: 调用者保证串行独占，输入串与输出区在返回前保持有效。
        let (state, keys) = unsafe { (&mut *handle, CStr::from_ptr(raw).to_bytes()) };
        if state.failed {
            return 0;
        }
        let Some(text) = state.update(epoch, keys, dx) else {
            return 0;
        };
        if text.len() > cap {
            return 0;
        }
        // SAFETY: 已验证写入长度，结果只存在于独立的引擎内存，宿主不持有该引用。
        unsafe { std::ptr::copy_nonoverlapping(text.as_ptr(), output, text.len()) }
        text.len()
    }))
    .unwrap_or_else(|_| {
        // SAFETY: 此时已离开捕获区，句柄仍归调用者独占。异常后不再使用部分更新的状态。
        unsafe {
            (*handle).failed = true;
        }
        0
    })
}

/// # Safety
/// 句柄来自本库的 open，所有调用均已结束，只能释放一次。卸载在回放结束后执行。
#[no_mangle]
pub unsafe extern "C" fn sentence_mobile_close(handle: *mut Mobile) {
    if handle.is_null() {
        return;
    }
    let _ = catch_unwind(AssertUnwindSafe(|| {
        // SAFETY: 恢复由 open 移交给宿主的唯一所有权。
        // 工作线程的析构函数只发退出信号，内存警告时禁止阻塞按键等待模型。
        drop(unsafe { Box::from_raw(handle) });
    }));
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    #[ignore = "需要 LEX 和包含 sentence.idx、sentence.local、白霜包的 FROST_DIR"]
    fn repeated_reads_and_partial_erase_keep_real_prefix_touches() {
        let lex = std::env::var_os("LEX").unwrap();
        let pack = std::env::var_os("FROST_DIR").unwrap();
        let mut m = Mobile::open(Path::new(&lex), Path::new(&pack), Path::new(""), 0).unwrap();
        assert_eq!(m.active, 1);
        let mut local = Mobile::open(Path::new(&lex), Path::new(&pack), Path::new(""), 4).unwrap();
        assert_eq!(local.active, 33);
        assert!(local.worker.is_none());
        let text = b"wojuedezuizhongyaodeshifaxideshihoubuyongtingxialai";
        assert_eq!(
            local.update(7, text, 0),
            Some("我觉得最重要的是打字的时候不用停下来")
        );
        local.retire();
        assert_eq!(local.active, 1);
        assert_eq!(
            local.update(7, text, 0),
            Some("我觉得最重要的是打字的时候不用停下来")
        );
        let mut phrases =
            Mobile::open(Path::new(&lex), Path::new(&pack), Path::new(""), 8).unwrap();
        assert_eq!(phrases.active, 65);
        assert!(phrases.worker.is_none());
        assert_eq!(
            phrases.update(13, text, 0),
            Some("我觉得最重要的是打字的时候不用停下来")
        );
        phrases.retire();
        assert_eq!(phrases.active, 65);
        let mut plain = Mobile::open(
            Path::new(&lex),
            Path::new(&pack),
            &Path::new(&pack).join("sentence.idx"),
            0,
        )
        .unwrap();
        assert_eq!(plain.active, 1);
        let weights = Path::new(&pack).join("sentence.weights");
        if weights.is_file() {
            for (flags, expected) in [
                (0, 5),
                (1, 13),
                (2, 21),
                (3, 29),
                (4, 37),
                (5, 45),
                (6, 53),
                (7, 61),
                (8, 69),
                (9, 77),
                (10, 85),
                (11, 93),
            ] {
                let mut mapped =
                    Mobile::open(Path::new(&lex), Path::new(&pack), &weights, flags).unwrap();
                assert_eq!(mapped.active, expected);
                assert!(mapped.update(1, b"wo", 0).is_some());
                let raw = b"wojuedezuizhongyaodeshifsxideshihoubuyongtingxialai";
                mapped.edit(1, &raw[..raw.len() - 1], 0, false);
                let before = mapped.pushed;
                mapped.retire();
                mapped.retire();
                assert_eq!(mapped.active, expected & (1 | 64));
                assert!(mapped.worker.is_none());
                assert_eq!(
                    mapped.update(1, raw, 0),
                    Some("我觉得最重要的是打字的时候不用停下来")
                );
                assert_eq!(mapped.pushed, before + 1);
                mapped.clear();
                assert!(mapped.session.best().is_none());
            }
            assert!(Mobile::open(Path::new(&lex), Path::new(&pack), &weights, 12).is_none());
        }
        assert!(plain.update(1, b"wo", 0).is_some());
        let a = m.update(1, b"w", 9).map(str::to_owned);
        assert_eq!(m.update(1, b"w", 0), a.as_deref());
        m.update(1, b"wo", -8);
        m.update(1, b"wom", 0);
        m.update(1, b"wo", 0);
        assert_eq!(m.pushed, 3);
        m.update(1, b"wox", 0);
        assert_eq!(m.pushed, 4);
        m.update(1, b"wom", 0);
        assert_eq!(m.pushed, 5);
        m.update(2, b"wom", 0);
        assert_eq!(m.pushed, 8);
        assert!(m.update(2, b"wom", 11).is_none());
        assert!(m.raw.is_empty());
        assert!(m.session.best().is_none());
        let raw = b"wojuedezuizhongyaodeshifsxideshihoubuyongtingxialai";
        for i in 1..=raw.len() {
            assert!(m.edit(4, &raw[..i], 0, false).is_none());
            assert!(m.session.best().is_none());
        }
        let before = m.pushed;
        assert_eq!(
            m.update(4, raw, 0),
            Some("我觉得最重要的是打字的时候不用停下来")
        );
        assert_eq!(before, m.pushed);
        assert_eq!(m.update(4, &raw[..7], 0), Some("我觉得"));
    }
}
