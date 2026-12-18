//! Single-threaded deterministic async executor and paused logical `SimClock`.
//!
//! Task poll order and timer wakeup order depend strictly on logical timestamps
//! and monotonic sequence numbers — never on OS threads or wall-clock time.

use std::collections::{BTreeMap, VecDeque};
use std::future::Future;
use std::pin::Pin;
use std::sync::{Arc, Mutex};
use std::task::{Context, Poll, Wake, Waker};
use std::time::Duration;

use tinytpuf_core::{Clock, SimInstant};

type BoxFuture = Pin<Box<dyn Future<Output = ()> + Send + 'static>>;

#[derive(Debug)]
struct SchedulerState {
    now: SimInstant,
    next_timer_seq: u64,
    ready: VecDeque<usize>,
    queued: Vec<bool>,
    timers: BTreeMap<(SimInstant, u64), Vec<Waker>>,
}

impl SchedulerState {
    fn new() -> Self {
        Self {
            now: SimInstant::ZERO,
            next_timer_seq: 0,
            ready: VecDeque::new(),
            queued: Vec::new(),
            timers: BTreeMap::new(),
        }
    }

    fn enqueue_task(&mut self, task_id: usize) {
        if let Some(is_queued) = self.queued.get_mut(task_id)
            && !*is_queued
        {
            *is_queued = true;
            self.ready.push_back(task_id);
        }
    }

    fn register_timer(&mut self, wake_at: SimInstant, waker: Waker) {
        let seq = self.next_timer_seq;
        self.next_timer_seq += 1;
        self.timers.entry((wake_at, seq)).or_default().push(waker);
    }
}

/// Deterministic logical clock bound to a `SimExecutor`.
#[derive(Debug, Clone)]
pub struct SimClock {
    state: Arc<Mutex<SchedulerState>>,
}

impl SimClock {
    fn new(state: Arc<Mutex<SchedulerState>>) -> Self {
        Self { state }
    }
}

impl Clock for SimClock {
    fn now(&self) -> SimInstant {
        match self.state.lock() {
            Ok(guard) => guard.now,
            Err(poisoned) => poisoned.into_inner().now,
        }
    }

    fn sleep(&self, duration: Duration) -> impl Future<Output = ()> + Send {
        let wake_at = self.now().saturating_add(duration);
        SimSleep {
            state: Arc::clone(&self.state),
            wake_at,
            registered: false,
        }
    }
}

struct SimSleep {
    state: Arc<Mutex<SchedulerState>>,
    wake_at: SimInstant,
    registered: bool,
}

impl Future for SimSleep {
    type Output = ();

    fn poll(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Self::Output> {
        let this = self.as_mut().get_mut();
        let mut guard = match this.state.lock() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        if guard.now >= this.wake_at {
            return Poll::Ready(());
        }
        if !this.registered {
            guard.register_timer(this.wake_at, cx.waker().clone());
            this.registered = true;
        }
        Poll::Pending
    }
}

struct TaskWaker {
    task_id: usize,
    state: Arc<Mutex<SchedulerState>>,
}

impl Wake for TaskWaker {
    fn wake(self: Arc<Self>) {
        self.wake_by_ref();
    }

    fn wake_by_ref(self: &Arc<Self>) {
        let mut guard = match self.state.lock() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        guard.enqueue_task(self.task_id);
    }
}

/// Handle capturing the output of a spawned simulation task.
#[derive(Debug)]
pub struct JoinHandle<T> {
    slot: Arc<Mutex<Option<T>>>,
}

impl<T> JoinHandle<T> {
    /// Take the task's completed output after `SimExecutor::run_until_idle`.
    pub fn take_output(&self) -> Option<T> {
        match self.slot.lock() {
            Ok(mut guard) => guard.take(),
            Err(poisoned) => poisoned.into_inner().take(),
        }
    }
}

/// Single-threaded deterministic async runtime for DST scenarios.
pub struct SimExecutor {
    state: Arc<Mutex<SchedulerState>>,
    tasks: Vec<Option<BoxFuture>>,
}

impl std::fmt::Debug for SimExecutor {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let active_tasks = self.tasks.iter().filter(|t| t.is_some()).count();
        f.debug_struct("SimExecutor")
            .field("active_tasks", &active_tasks)
            .field("now", &self.clock().now())
            .finish()
    }
}

impl Default for SimExecutor {
    fn default() -> Self {
        Self::new()
    }
}

impl SimExecutor {
    /// Construct a fresh deterministic executor starting at `SimInstant::ZERO`.
    pub fn new() -> Self {
        Self {
            state: Arc::new(Mutex::new(SchedulerState::new())),
            tasks: Vec::new(),
        }
    }

    /// Return a handle to this executor's logical `SimClock`.
    pub fn clock(&self) -> SimClock {
        SimClock::new(Arc::clone(&self.state))
    }

    /// Spawn a future onto the deterministic run queue.
    pub fn spawn<F, T>(&mut self, future: F) -> JoinHandle<T>
    where
        F: Future<Output = T> + Send + 'static,
        T: Send + 'static,
    {
        let slot: Arc<Mutex<Option<T>>> = Arc::new(Mutex::new(None));
        let slot_writer = Arc::clone(&slot);
        let task_id = self.tasks.len();
        self.tasks.push(Some(Box::pin(async move {
            let result = future.await;
            let mut guard = match slot_writer.lock() {
                Ok(g) => g,
                Err(poisoned) => poisoned.into_inner(),
            };
            *guard = Some(result);
        })));

        let mut guard = match self.state.lock() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        guard.queued.push(false);
        guard.enqueue_task(task_id);
        JoinHandle { slot }
    }

    /// Drive all spawned tasks to completion, advancing the logical clock deterministically.
    ///
    /// Returns an error if unfinished tasks remain with no pending timers (deadlock).
    pub fn run_until_idle(&mut self) -> Result<SimInstant, String> {
        loop {
            while let Some(task_id) = self.pop_ready() {
                let waker = Waker::from(Arc::new(TaskWaker {
                    task_id,
                    state: Arc::clone(&self.state),
                }));
                let mut cx = Context::from_waker(&waker);
                if let Some(future) = self.tasks[task_id].as_mut()
                    && future.as_mut().poll(&mut cx).is_ready()
                {
                    self.tasks[task_id] = None;
                }
            }

            let next_wakers = {
                let mut guard = match self.state.lock() {
                    Ok(g) => g,
                    Err(poisoned) => poisoned.into_inner(),
                };
                if let Some(((wake_at, _seq), _)) = guard.timers.first_key_value() {
                    let wake_at = *wake_at;
                    guard.now = wake_at;
                    let mut due = Vec::new();
                    while let Some(((t, _), _)) = guard.timers.first_key_value() {
                        if *t > wake_at {
                            break;
                        }
                        if let Some((_, mut wakers)) = guard.timers.pop_first() {
                            due.append(&mut wakers);
                        }
                    }
                    due
                } else {
                    Vec::new()
                }
            };

            if next_wakers.is_empty() {
                let remaining = self.tasks.iter().filter(|t| t.is_some()).count();
                if remaining > 0 {
                    return Err(format!(
                        "deterministic simulation deadlock: {remaining} unfinished tasks with no pending timers"
                    ));
                }
                return Ok(self.clock().now());
            }

            for waker in next_wakers {
                waker.wake();
            }
        }
    }

    fn pop_ready(&self) -> Option<usize> {
        let mut guard = match self.state.lock() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        let task_id = guard.ready.pop_front()?;
        if let Some(flag) = guard.queued.get_mut(task_id) {
            *flag = false;
        }
        Some(task_id)
    }
}
