//! 一份正在计算的任务、一份可覆盖的待处理任务。输入端永不等候模型或锁。
use super::advance::{Forecast, Request};
use super::{ContextJob, ContextResult, SentenceIndex, SentenceSession};
use crate::ordering::CandidateScorer;
use std::sync::{
    atomic::{AtomicBool, Ordering},
    Arc, Mutex,
};
use std::thread::{self, JoinHandle, Thread};

struct Work {
    current: Option<ContextJob>,
    next: Option<Request>,
}

#[derive(Default)]
struct Mailbox {
    pending: Option<Work>,
    ready: Option<ContextResult>,
    next: Option<(std::sync::Weak<()>, Vec<Forecast>)>,
}

/// 一个输入会话使用一个语义工作线程。卸载时不在按键线程等待计算完成。
pub struct ContextWorker {
    mailbox: Arc<Mutex<Mailbox>>,
    stop: Arc<AtomicBool>,
    thread: Thread,
    handle: Option<JoinHandle<()>>,
    index: Option<Arc<SentenceIndex>>,
}

impl ContextWorker {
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
        mut model: Box<dyn CandidateScorer>,
        index: Option<Arc<SentenceIndex>>,
    ) -> std::io::Result<Self> {
        let mailbox = Arc::new(Mutex::new(Mailbox::default()));
        let shared = mailbox.clone();
        let stop = Arc::new(AtomicBool::new(false));
        let stopping = stop.clone();
        let snapshot = index.clone();
        let handle = thread::Builder::new()
            .name("sentence-context".into())
            .spawn(move || {
                let mut preview = snapshot.as_deref().map(SentenceSession::contextual);
                thread::park();
                while !stopping.load(Ordering::Acquire) {
                    let pending = shared.lock().unwrap().pending.take();
                    let Some(work) = pending else {
                        thread::park();
                        continue;
                    };
                    if work.current.as_ref().is_some_and(|j| !j.current()) {
                        continue;
                    }
                    if let (Some(session), Some(request)) = (&mut preview, work.next) {
                        if request.current() {
                            let publish = |forecasts: Vec<Forecast>| {
                                if !forecasts.is_empty() && request.current() {
                                    let mut slot = shared.lock().unwrap();
                                    if slot.pending.is_none() && request.current() {
                                        slot.next = Some((request.revision.clone(), forecasts));
                                    }
                                }
                            };
                            let forecasts = session.forecast(&request, &mut *model, publish);
                            publish(forecasts);
                        }
                    }
                    let Some(mut job) = work.current else {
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
            index,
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
        let next = if let Some(index) = &self.index {
            if !std::ptr::eq(&**index, session.decoder.index) {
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
        let Ok(mut slot) = self.mailbox.try_lock() else {
            return false;
        };
        slot.pending = Some(Work { current, next });
        slot.ready = None;
        slot.next = None;
        drop(slot);
        self.thread.unpark();
        true
    }

    /// 刷新候选时只读取已完成且仍匹配的结果。上屏后必须清空会话。
    pub fn poll(&self, session: &mut SentenceSession<'_>) -> bool {
        let Ok(mut slot) = self.mailbox.try_lock() else {
            return false;
        };
        let next = slot.next.take();
        let result = slot.ready.take();
        drop(slot);
        if let Some((revision, forecasts)) = next {
            session.accept(&revision, forecasts);
        }
        result.is_some_and(|result| session.apply(result))
    }
}

impl Drop for ContextWorker {
    fn drop(&mut self) {
        self.signal_stop();
    }
}
