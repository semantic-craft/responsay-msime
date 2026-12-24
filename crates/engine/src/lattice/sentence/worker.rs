//! 一份正在计算的任务、一份可覆盖的待处理任务。输入端永不等候模型或锁。
use super::{ContextJob, ContextResult, SentenceSession};
use crate::ordering::CandidateScorer;
use std::sync::{
    atomic::{AtomicBool, Ordering},
    Arc, Mutex,
};
use std::thread::{self, JoinHandle, Thread};

#[derive(Default)]
struct Mailbox {
    pending: Option<ContextJob>,
    ready: Option<ContextResult>,
}

/// 一个输入会话使用一个语义工作线程。卸载时不在按键线程等待计算完成。
pub struct ContextWorker {
    mailbox: Arc<Mutex<Mailbox>>,
    stop: Arc<AtomicBool>,
    thread: Thread,
    handle: Option<JoinHandle<()>>,
}

impl ContextWorker {
    /// 宿主在按键线程外装载模型并显式启用。
    pub fn start(mut model: Box<dyn CandidateScorer>) -> std::io::Result<Self> {
        let mailbox = Arc::new(Mutex::new(Mailbox::default()));
        let shared = mailbox.clone();
        let stop = Arc::new(AtomicBool::new(false));
        let stopping = stop.clone();
        let handle = thread::Builder::new()
            .name("sentence-context".into())
            .spawn(move || {
                // 第一份任务先投递再取，启动时不与输入端争锁。
                thread::park();
                while !stopping.load(Ordering::Acquire) {
                    let pending = shared.lock().unwrap().pending.take();
                    let Some(mut job) = pending else {
                        thread::park();
                        continue;
                    };
                    if !job.current() {
                        continue;
                    }
                    job.expand();
                    if !job.current() || stopping.load(Ordering::Acquire) {
                        continue;
                    }
                    if let Some(result) = job.score(&mut *model) {
                        let mut slot = shared.lock().unwrap();
                        if slot.pending.is_none() {
                            slot.ready = Some(result);
                        }
                    }
                }
            })?;
        Ok(Self {
            mailbox,
            stop,
            thread: handle.thread().clone(),
            handle: Some(handle),
        })
    }

    /// 仅在回放结束或后台卸载时等待模型释放，输入端直接丢弃工作线程即可。
    pub fn shutdown(mut self) -> thread::Result<()> {
        self.signal_stop();
        self.handle.take().unwrap().join()
    }

    fn signal_stop(&self) {
        self.stop.store(true, Ordering::Release);
        self.thread.unpark();
    }

    /// 每次编辑后调用，任务拥塞时继续使用已经完成的首选。
    pub fn submit(&self, session: &mut SentenceSession<'_>) -> bool {
        let Some(job) = session.take_job() else {
            return false;
        };
        let Ok(mut slot) = self.mailbox.try_lock() else {
            return false;
        };
        slot.pending = Some(job);
        slot.ready = None;
        drop(slot);
        self.thread.unpark();
        true
    }

    /// 刷新候选时只读取已完成且仍匹配的结果。上屏后必须清空会话。
    pub fn poll(&self, session: &mut SentenceSession<'_>) -> bool {
        self.mailbox
            .try_lock()
            .ok()
            .and_then(|mut slot| slot.ready.take())
            .is_some_and(|result| session.apply(result))
    }
}

impl Drop for ContextWorker {
    fn drop(&mut self) {
        self.signal_stop();
    }
}
