//! 一份正在计算的任务、一份可覆盖的待处理任务。输入端永不等候模型或锁。
use super::advance::{Forecast, Request};
use super::{ContextJob, ContextResult, SentenceIndex, SentenceSession};
use crate::ordering::CandidateScorer;
use std::sync::{
    atomic::{AtomicBool, AtomicI32, AtomicUsize, Ordering},
    Arc, Mutex,
};
use std::thread::{self, JoinHandle, Thread};
use std::time::{Duration, Instant};

// 仅在启动和退出时计数。卸载实验必须区分“前台已断开”和“模型已释放”。
static LIVE: AtomicUsize = AtomicUsize::new(0);

// 生命周期计数由整个进程共享。只隔离启动真实工作线程的测试，
// 保留各自的并发输入、取消、回调阻塞和卸载断言。
#[cfg(test)]
pub(super) static WORKER_TEST: Mutex<()> = Mutex::new(());
struct Lifetime;
impl Drop for Lifetime {
    fn drop(&mut self) {
        LIVE.fetch_sub(1, Ordering::Release);
    }
}

struct Work {
    current: Option<ContextJob>,
    next: Option<Request>,
    queued: Instant,
}

#[derive(Debug, Default)]
pub struct WorkerStats {
    pub started: usize,
    pub replaced: usize,
    pub cancelled: usize,
    pub expired: usize,
    pub max_queue_us: u128,
    pub current_ready: usize,
    pub batches_ready: usize,
}

#[derive(Default)]
struct Mailbox {
    pending: Option<Work>,
    ready: Option<ContextResult>,
    settled: Option<ContextResult>,
    next: Option<(std::sync::Weak<()>, Vec<Forecast>)>,
    replaced: usize,
}

#[repr(align(128))]
#[derive(Default)]
struct OutputFlag {
    any: AtomicBool,
    ready: AtomicBool,
}

impl OutputFlag {
    #[inline]
    fn clear_if_set(&self) {
        if self.ready.load(Ordering::Relaxed) {
            self.ready.store(false, Ordering::Release);
        }
        if self.any.load(Ordering::Relaxed) {
            self.any.store(false, Ordering::Release);
        }
    }
}

#[repr(align(128))]
#[derive(Default)]
struct Control {
    mailbox: Mutex<Mailbox>,
    stop: AtomicBool,
    reset: AtomicBool,
}

/// 动态读取 Android 工作线程提权回退开关；禁止缓存到静态变量。
#[cfg(any(target_os = "android", test))]
fn worker_priority_disabled() -> bool {
    std::env::var_os("RESPONSAY_NO_WORKER_PRIORITY").as_deref() == Some(std::ffi::OsStr::new("1"))
}

#[derive(Default)]
struct SharedState {
    // 独占 Apple Silicon 128B 一致性扇区，后台抢占邮箱互斥量时绝不使前台快路径缓存行失效。
    has_output: OutputFlag,
    control: Control,
    // 后台语义线程的 Linux/Android 内核 TID（非 Android/Linux 或线程尚未记录时为 0），供宿主注册 ADPF。
    worker_tid: AtomicI32,
}

/// 一个输入会话使用一个语义工作线程。卸载时不在按键线程等待计算完成。
pub struct ContextWorker {
    shared: Arc<SharedState>,
    thread: Thread,
    handle: Option<JoinHandle<WorkerStats>>,
    index: Option<Arc<SentenceIndex>>,
}

impl ContextWorker {
    /// 实验进程内尚未释放模型的工作线程数。主线程不得轮询等待。
    pub fn live_count() -> usize {
        LIVE.load(Ordering::Acquire)
    }

    /// 返回后台语义工作线程的 Linux/Android 内核 TID（非 Android/Linux 或尚未就绪时返回 `None`）。
    pub fn worker_tid(&self) -> Option<i32> {
        let tid = self.shared.worker_tid.load(Ordering::Acquire);
        (tid > 0).then_some(tid)
    }

    pub(super) fn uses_index(&self, index: &SentenceIndex) -> bool {
        self.index
            .as_deref()
            .is_some_and(|registered| std::ptr::eq(registered, index))
    }
    /// 宿主在按键线程外装载模型并显式启用。
    pub fn start(model: Box<dyn CandidateScorer>) -> std::io::Result<Self> {
        Self::launch(model, None)
    }

    pub fn incremental(
        model: Box<dyn CandidateScorer>,
        index: Arc<SentenceIndex>,
    ) -> std::io::Result<Self> {
        Self::launch(model, Some(index))
    }

    fn launch(
        model: Box<dyn CandidateScorer>,
        index: Option<Arc<SentenceIndex>>,
    ) -> std::io::Result<Self> {
        let shared = Arc::new(SharedState::default());
        let worker_shared = shared.clone();
        let snapshot = index.clone();
        LIVE.fetch_add(1, Ordering::Relaxed);
        let lifetime = Lifetime;
        let handle = thread::Builder::new()
            .name("sentence-context".into())
            .spawn(move || {
                #[cfg(any(target_os = "android", target_os = "linux"))]
                #[allow(unsafe_code)]
                {
                    // 记录 Linux/Android 内核线程 ID，供宿主将其注册进 Android ADPF 性能提示会话。
                    let tid = unsafe { libc::syscall(libc::SYS_gettid) as i32 };
                    if tid > 0 {
                        worker_shared.worker_tid.store(tid, Ordering::Release);
                    }
                }
                #[cfg(target_os = "android")]
                #[allow(unsafe_code)]
                {
                    if !worker_priority_disabled() {
                        // 对齐 Apple 端 QOS_CLASS_USER_INITIATED，避免 Android 将 8M 神经整句线程压到受限小核。
                        unsafe {
                            let _ = libc::setpriority(libc::PRIO_PROCESS, 0, -8);
                        }
                    }
                }
                #[cfg(target_vendor = "apple")]
                #[allow(unsafe_code)]
                {
                    extern "C" {
                        fn pthread_set_qos_class_self_np(
                            qos_class: u32,
                            relative_priority: i32,
                        ) -> i32;
                    }
                    // QOS_CLASS_USER_INITIATED (0x19)：保证增量语义预测不被系统降级至能效核。
                    unsafe {
                        let _ = pthread_set_qos_class_self_np(0x19, 0);
                    }
                }
                // 局部变量逆序销毁，含工作线程提前退出和错误路径。
                let _lifetime = lifetime;
                let mut model = model;
                let (snapshot, shared) = (snapshot, worker_shared);
                let control = &shared.control;
                let output_flag = &shared.has_output;
                let mut preview = snapshot.as_deref().map(SentenceSession::contextual);
                let stream = snapshot.as_deref().is_some_and(|i| i.stream);
                let mut stats = WorkerStats::default();
                let mut burst = false;
                thread::park();
                while !control.stop.load(Ordering::Acquire) {
                    // 先取任务再检查清理标记。新会话的首个任务不可能在清理之前执行。
                    let pending = control.mailbox.lock().unwrap().pending.take();
                    if control.reset.swap(false, Ordering::AcqRel) {
                        burst = false;
                        if let Some(session) = &mut preview {
                            session.clear();
                        }
                        model.context_changed("");
                        let mut slot = control.mailbox.lock().unwrap();
                        slot.settled = None;
                        if slot.ready.as_ref().is_some_and(|r| !r.current()) {
                            slot.ready = None;
                        }
                        if slot
                            .next
                            .as_ref()
                            .is_some_and(|(r, _)| r.strong_count() == 0)
                        {
                            slot.next = None;
                        }
                        if slot.ready.is_none() && slot.next.is_none() {
                            output_flag.clear_if_set();
                        }
                        // 模型回调可能自行等待并消耗唤醒许可。用已持有的邮箱锁复核，
                        // 避免断连、再次重置或新任务到达后仍然停驻。
                        if pending.is_none()
                            && snapshot.as_deref().is_some_and(|i| i.mobile_recall)
                            && (control.stop.load(Ordering::Acquire)
                                || control.reset.load(Ordering::Acquire)
                                || slot.pending.is_some())
                        {
                            continue;
                        }
                    }
                    let Some(mut work) = pending else {
                        burst = false;
                        thread::park();
                        continue;
                    };
                    if burst {
                        let mut superseded = false;
                        while let Some(rem) =
                            Duration::from_micros(200).checked_sub(work.queued.elapsed())
                        {
                            if control.stop.load(Ordering::Acquire)
                                || control.reset.load(Ordering::Acquire)
                            {
                                break;
                            }
                            if control.mailbox.lock().unwrap().pending.is_some() {
                                superseded = true;
                                break;
                            }
                            thread::park_timeout(rem);
                        }
                        if superseded || control.mailbox.lock().unwrap().pending.is_some() {
                            stats.cancelled += 1;
                            continue;
                        }
                    }
                    stats.started += 1;
                    stats.max_queue_us = stats.max_queue_us.max(work.queued.elapsed().as_micros());
                    if work.next.as_ref().is_some_and(Request::expired) {
                        stats.expired += 1;
                        burst = false;
                        continue;
                    }
                    if work.current.as_ref().is_some_and(|j| !j.current())
                        || work.next.as_ref().is_some_and(|r| !r.alive())
                    {
                        stats.cancelled += 1;
                        burst = true;
                        continue;
                    }
                    let mut cancelled = false;
                    // 流式路径先用当前已有词图的有限候选交付结果。前台不消费
                    // 未完成的预测，模型调用间检查版本与排队时开始的截止时间。
                    let had_current = work.current.is_some();
                    if stream {
                        if let Some(job) = work.current.take() {
                            let deadline = work.next.as_ref().and_then(|r| r.deadline);
                            if deliver(
                                job,
                                &mut *model,
                                &control.mailbox,
                                output_flag,
                                &control.stop,
                                snapshot.as_deref(),
                                deadline,
                            ) {
                                stats.current_ready += 1;
                            }
                        }
                    }
                    if let (Some(session), Some(request)) = (&mut preview, work.next) {
                        if request.current() {
                            let mut publish = |forecasts: Vec<Forecast>| {
                                if !forecasts.is_empty()
                                    && request.current()
                                    && !control.stop.load(Ordering::Acquire)
                                {
                                    let mut slot = control.mailbox.lock().unwrap();
                                    if slot.pending.is_none() && request.current() {
                                        slot.next = Some((request.revision.clone(), forecasts));
                                        output_flag.any.store(true, Ordering::Release);
                                        stats.batches_ready += 1;
                                    }
                                }
                            };
                            let forecasts = session.forecast(&request, &mut *model, &mut publish);
                            publish(forecasts);
                            // 已交付的普通首选和下一键预测不等待复核。若已有结果已被取走，也不再投递。
                            let allowed = !had_current
                                || request.settle.as_ref().is_some_and(|s| {
                                    control.mailbox.try_lock().is_ok_and(|slot| {
                                        slot.pending.is_none()
                                            && slot
                                                .ready
                                                .as_ref()
                                                .is_some_and(|r| r.leaves_unchanged(&s.displayed))
                                    })
                                });
                            if let Some(full) = allowed
                                .then(|| session.refine(&request, &mut *model, &control.stop))
                                .flatten()
                            {
                                let mut slot = control.mailbox.lock().unwrap();
                                if slot.pending.is_none()
                                    && request.current()
                                    && !control.stop.load(Ordering::Acquire)
                                    && full.current()
                                    && slot.ready.is_some() == had_current
                                {
                                    slot.settled = Some(full);
                                    output_flag.ready.store(true, Ordering::Release);
                                }
                            }
                        }
                        if !request.alive() {
                            stats.cancelled += 1;
                            cancelled = true;
                        } else if request.expired() {
                            stats.expired += 1;
                        }
                    }
                    if let Some(job) = work.current {
                        if deliver(
                            job,
                            &mut *model,
                            &control.mailbox,
                            output_flag,
                            &control.stop,
                            snapshot.as_deref(),
                            None,
                        ) {
                            stats.current_ready += 1;
                        } else if control.mailbox.lock().unwrap().pending.is_some() {
                            cancelled = true;
                        }
                    }
                    burst = cancelled;
                }
                stats.replaced = control.mailbox.lock().unwrap().replaced;
                stats
            })?;
        #[cfg(any(target_os = "android", target_os = "linux"))]
        {
            // 等待新线程写入首条 gettid（通常数微秒），避免宿主启动后立即查询 worker_tid 偶发落空。
            let deadline = Instant::now() + Duration::from_millis(20);
            while shared.worker_tid.load(Ordering::Acquire) == 0 && Instant::now() < deadline {
                thread::yield_now();
            }
        }
        Ok(Self {
            shared,
            thread: handle.thread().clone(),
            handle: Some(handle),
            index,
        })
    }

    /// 仅在回放结束或后台卸载时等待模型释放，输入端直接丢弃工作线程即可。
    pub fn shutdown(self) -> thread::Result<()> {
        self.finish().map(|_| ())
    }

    pub fn finish(mut self) -> thread::Result<WorkerStats> {
        self.signal_stop();
        self.handle.take().unwrap().join()
    }

    fn signal_stop(&self) {
        self.shared.control.stop.store(true, Ordering::Release);
        self.thread.unpark();
    }

    /// 上屏、换输入框、取消组字时立即作废旧版本。后台清空前缀，不等待正在执行的推理。
    pub fn reset(&self, session: &mut SentenceSession<'_>) {
        session.clear();
        self.shared.has_output.clear_if_set();
        self.shared.control.reset.store(true, Ordering::Release);
        self.thread.unpark();
    }

    /// 每次编辑后调用，任务拥塞时继续使用已经完成的首选。
    pub fn submit(&self, session: &mut SentenceSession<'_>) -> bool {
        let queued = Instant::now();
        let next = if let Some(index) = &self.index {
            if !std::ptr::eq(&**index, &*session.decoder.index) {
                return false;
            }
            session.request()
        } else {
            None
        };
        let current = session.take_job();
        if current.is_none() && next.is_none() {
            return false;
        }
        let Ok(mut slot) = self.shared.control.mailbox.try_lock() else {
            if let Some(job) = current {
                session.restore_job(job);
            }
            return false;
        };
        let old = slot.pending.replace(Work {
            current,
            next,
            queued,
        });
        slot.replaced += usize::from(old.is_some());
        let discard = (slot.ready.take(), slot.next.take(), slot.settled.take());
        self.shared.has_output.clear_if_set();
        drop(slot);
        self.thread.unpark();
        drop((old, discard));
        true
    }

    /// 刷新候选时只读取已完成且仍匹配的结果。无新结果时无锁快速返回，避免跨核争抢互斥量缓存行。
    pub fn poll(&self, session: &mut SentenceSession<'_>) -> bool {
        if !self.shared.has_output.any.load(Ordering::Acquire) {
            return false;
        }
        let Ok(mut slot) = self.shared.control.mailbox.try_lock() else {
            return false;
        };
        let next = slot.next.take();
        let result = slot.ready.take();
        let discarded = slot.settled.take();
        self.shared.has_output.clear_if_set();
        drop(slot);
        drop(discarded);
        if let Some((revision, forecasts)) = next {
            session.accept(&revision, forecasts);
        }
        result.is_some_and(|result| session.apply(result))
    }

    /// 前台查词期间已经送评。首次展示只取能改变首选或可继承前缀的普通结果。
    /// 保留中性结果和完整复核供宿主落定，下一键的预测仍在真正追加前读取。
    pub fn poll_changed(&self, session: &mut SentenceSession<'_>) -> bool {
        if !self.shared.has_output.ready.load(Ordering::Acquire) {
            return false;
        }
        let Some(displayed) = session.best() else {
            return false;
        };
        let Ok(mut slot) = self.shared.control.mailbox.try_lock() else {
            return false;
        };
        let Some(result) = slot.ready.take_if(|r| !r.leaves_unchanged(&displayed.text)) else {
            return false;
        };
        if slot.settled.is_none() {
            self.shared.has_output.ready.store(false, Ordering::Release);
            if slot.next.is_none() {
                self.shared.has_output.any.store(false, Ordering::Release);
            }
        }
        drop(slot);
        session.apply(result)
    }

    /// 空格提交快路径：仅当当前键的整句重排结果已就绪时才取锁消费，绝不在空格上搬运或析构下一键预测批次。
    #[inline]
    pub fn poll_ready(&self, session: &mut SentenceSession<'_>) -> bool {
        if !self.shared.has_output.ready.load(Ordering::Acquire) {
            return false;
        }
        let Ok(mut slot) = self.shared.control.mailbox.try_lock() else {
            return false;
        };
        let result = slot.ready.take();
        let settled = slot.settled.take();
        self.shared.has_output.ready.store(false, Ordering::Release);
        if slot.next.is_none() {
            self.shared.has_output.any.store(false, Ordering::Release);
        }
        drop(slot);
        session.apply_ready(result, settled)
    }
}

fn deliver(
    mut job: ContextJob,
    model: &mut dyn CandidateScorer,
    shared: &Mutex<Mailbox>,
    output_flag: &OutputFlag,
    stopping: &AtomicBool,
    index: Option<&SentenceIndex>,
    deadline: Option<Instant>,
) -> bool {
    let live = || !stopping.load(Ordering::Acquire) && deadline.is_none_or(|d| Instant::now() < d);
    if !live() || !job.current() {
        return false;
    }
    job.prepare_current(index, deadline);
    if !live() || !job.current() {
        return false;
    }
    let Some(result) = job.score(model) else {
        return false;
    };
    let mut slot = shared.lock().unwrap();
    if live() && slot.pending.is_none() && result.current() {
        slot.ready = Some(result);
        output_flag.ready.store(true, Ordering::Release);
        output_flag.any.store(true, Ordering::Release);
        return true;
    }
    false
}

impl Drop for ContextWorker {
    fn drop(&mut self) {
        self.signal_stop();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lattice::sentence::tests::index;

    #[test]
    fn mobile_reset_releases_worker_after_blocked_callback() {
        let _scope = WORKER_TEST.lock().unwrap();
        use std::sync::mpsc;
        struct Blocked(mpsc::Sender<()>, mpsc::Receiver<()>);
        impl CandidateScorer for Blocked {
            fn context_length(&self) -> usize {
                64
            }
            fn context_changed(&mut self, _: &str) {
                self.0.send(()).unwrap();
                self.1.recv_timeout(Duration::from_secs(5)).unwrap();
            }
            fn log_probabilities(&mut self, _: &str, words: &[&str]) -> Vec<f32> {
                vec![0.; words.len()]
            }
        }
        let data = Arc::new(
            index()
                .with_history()
                .with_compact_caches()
                .with_mobile_recall(),
        );
        let (start, started) = mpsc::channel();
        let (release, wait) = mpsc::channel();
        let worker =
            ContextWorker::incremental(Box::new(Blocked(start, wait)), data.clone()).unwrap();
        let shared = Arc::downgrade(&worker.shared);
        assert_eq!(ContextWorker::live_count(), 1);
        let mut session = SentenceSession::shared(data, Some(&worker)).unwrap();
        worker.reset(&mut session);
        started.recv_timeout(Duration::from_secs(5)).unwrap();
        for key in b"woshilai" {
            assert!(session.push(*key, None));
        }
        worker.reset(&mut session);
        assert!(session.raw().is_empty() && session.best().is_none());
        // 断连不得等待模型回调，也不能把旧数据留给下一会话。
        drop(worker);
        release.send(()).unwrap();
        let deadline = Instant::now() + Duration::from_secs(5);
        while shared.strong_count() != 0 || ContextWorker::live_count() != 0 {
            assert!(Instant::now() < deadline);
            thread::yield_now();
        }
    }

    #[test]
    fn display_poll_preserves_neutral_answers_and_defers_settlement_to_the_host() {
        let _scope = WORKER_TEST.lock().unwrap();
        use crate::lattice::sentence::tests::PrefixModel;
        let index = index().with_history();
        let target = "我市来";
        let worker = ContextWorker::start(Box::new(PrefixModel { calls: 0, target })).unwrap();
        for slot_kind in ["neutral", "changed", "settled", "cancelled"] {
            let mut session = SentenceSession::contextual(&index);
            for &key in b"woshilai" {
                assert!(session.push(key, None));
            }
            let old = session.best().unwrap().text.clone();
            assert_ne!(old, target);
            let neutral = slot_kind == "neutral";
            let mut model = PrefixModel {
                calls: 0,
                target: if neutral { "" } else { target },
            };
            let result = session.take_job().unwrap().score(&mut model).unwrap();
            assert_eq!(result.leaves_unchanged(&old), neutral);
            {
                let mut slot = worker.shared.control.mailbox.lock().unwrap();
                if slot_kind == "settled" {
                    slot.settled = Some(result);
                } else {
                    slot.ready = Some(result);
                }
                // 模拟同一轮同时收到下一键预测。当前展示和落定都不能先消费它。
                slot.next = Some((std::sync::Weak::new(), vec![]));
                worker
                    .shared
                    .has_output
                    .ready
                    .store(true, Ordering::Release);
                worker.shared.has_output.any.store(true, Ordering::Release);
                assert!(!worker.poll_changed(&mut session));
            }
            if slot_kind == "cancelled" {
                session.set_context("上文已经改变");
            }
            assert_eq!(worker.poll_changed(&mut session), slot_kind == "changed");
            assert_eq!(
                session.best().unwrap().text,
                if slot_kind == "changed" { target } else { &old }
            );
            assert_eq!(
                worker.poll_ready(&mut session),
                neutral || slot_kind == "settled"
            );
            assert_eq!(
                session.best().unwrap().text,
                if neutral || slot_kind == "cancelled" {
                    &old
                } else {
                    target
                }
            );
            assert!(!worker.poll_ready(&mut session));
            assert!(worker.shared.control.mailbox.lock().unwrap().next.is_some());
            assert!(worker.shared.has_output.any.load(Ordering::Acquire));
            assert!(!worker.poll(&mut session));
            assert!(!worker.shared.has_output.any.load(Ordering::Acquire));
        }
        worker.shutdown().unwrap();
    }

    #[test]
    fn continued_typing_never_accepts_the_settlement_slot() {
        let _scope = WORKER_TEST.lock().unwrap();
        use crate::lattice::sentence::tests::PrefixModel;
        let index = index().with_history();
        let target = "我市来";
        let mut model = PrefixModel { calls: 0, target };
        let worker = ContextWorker::start(Box::new(PrefixModel { calls: 0, target })).unwrap();
        for action in 0..4 {
            let mut session = SentenceSession::contextual(&index);
            for &key in b"woshilai" {
                assert!(session.push(key, None));
            }
            let old = session.best().unwrap().text.clone();
            let result = session.take_job().unwrap().score(&mut model).unwrap();
            worker.shared.control.mailbox.lock().unwrap().settled = Some(result);
            worker
                .shared
                .has_output
                .ready
                .store(true, Ordering::Release);
            worker.shared.has_output.any.store(true, Ordering::Release);
            match action {
                0 => {
                    assert!(worker.poll_ready(&mut session));
                    assert_eq!(session.best().unwrap().text, target);
                }
                1 => {
                    assert!(!worker.poll(&mut session));
                    assert_eq!(session.best().unwrap().text, old);
                }
                2 => {
                    session.set_context("新上文");
                    assert!(!worker.poll_ready(&mut session));
                }
                _ => {
                    worker.reset(&mut session);
                    assert!(session.best().is_none());
                }
            }
            assert!(!worker.poll_ready(&mut session));
        }
        worker.shutdown().unwrap();
    }

    struct EnvGuard {
        key: &'static str,
        prev: Option<std::ffi::OsString>,
    }

    impl EnvGuard {
        fn set(key: &'static str, value: Option<&str>) -> Self {
            let prev = std::env::var_os(key);
            match value {
                Some(v) => std::env::set_var(key, v),
                None => std::env::remove_var(key),
            }
            Self { key, prev }
        }
    }

    impl Drop for EnvGuard {
        fn drop(&mut self) {
            match &self.prev {
                Some(v) => std::env::set_var(self.key, v),
                None => std::env::remove_var(self.key),
            }
        }
    }

    #[test]
    fn worker_tid_reports_platform_value_and_filters_non_positive_tids() {
        let _scope = WORKER_TEST.lock().unwrap();
        use crate::lattice::sentence::tests::PrefixModel;
        let worker = ContextWorker::start(Box::new(PrefixModel {
            calls: 0,
            target: "",
        }))
        .unwrap();

        #[cfg(any(target_os = "android", target_os = "linux"))]
        assert!(worker.worker_tid().is_some_and(|tid| tid > 0));
        #[cfg(not(any(target_os = "android", target_os = "linux")))]
        assert_eq!(worker.worker_tid(), None);

        // 验证 worker_tid 对正数与非正数原子值的边界过滤。
        let saved = worker.shared.worker_tid.load(Ordering::Acquire);
        worker.shared.worker_tid.store(0, Ordering::Release);
        assert_eq!(worker.worker_tid(), None);
        worker.shared.worker_tid.store(-1, Ordering::Release);
        assert_eq!(worker.worker_tid(), None);
        worker.shared.worker_tid.store(4242, Ordering::Release);
        assert_eq!(worker.worker_tid(), Some(4242));
        worker.shared.worker_tid.store(saved, Ordering::Release);

        worker.shutdown().unwrap();
    }

    #[test]
    fn worker_priority_rollback_switch_is_dynamic() {
        let _scope = WORKER_TEST.lock().unwrap();
        use crate::lattice::sentence::tests::PrefixModel;

        let _guard = EnvGuard::set("RESPONSAY_NO_WORKER_PRIORITY", None);
        assert!(!worker_priority_disabled());

        std::env::set_var("RESPONSAY_NO_WORKER_PRIORITY", "1");
        assert!(worker_priority_disabled());

        // 开启回退开关后仍可正常启动与关闭后台线程。
        let worker = ContextWorker::start(Box::new(PrefixModel {
            calls: 0,
            target: "",
        }))
        .unwrap();
        #[cfg(any(target_os = "android", target_os = "linux"))]
        assert!(worker.worker_tid().is_some_and(|tid| tid > 0));
        #[cfg(not(any(target_os = "android", target_os = "linux")))]
        assert_eq!(worker.worker_tid(), None);
        worker.shutdown().unwrap();

        // 动态改回与再次置 1，确认未冻结在静态变量中。
        std::env::set_var("RESPONSAY_NO_WORKER_PRIORITY", "0");
        assert!(!worker_priority_disabled());
        std::env::set_var("RESPONSAY_NO_WORKER_PRIORITY", "1");
        assert!(worker_priority_disabled());
    }
}
