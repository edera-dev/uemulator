//! `eventfd` and `timerfd`.

use core::any::Any;

use super::errno::Errno;
use super::file::FileObject;
use super::host::{ClockKind, FileKind, Metadata, PollEvents};
use super::kernel::Kernel;
use super::wait_queue::{Changes, WaitQueue, Watcher};
#[cfg(freestanding)]
use crate::prelude::*;
use crate::sync::{Arc, Mutex, Weak};

const COUNTER_BYTES: usize = 8;
/// The counter never gets to `u64::MAX`, which in Linux only an overflow in the kernel makes.
const MAX_COUNT: u64 = u64::MAX - 1;

/// What `fstat` says of an object with no file behind it.
pub(crate) fn anonymous_metadata() -> Metadata {
    Metadata {
        kind: FileKind::Anonymous,
        permissions: 0o600,
        links: 1,
        ..Default::default()
    }
}

/// The 8 bytes both objects are read by.
fn put_counter(buffer: &mut [u8], value: u64) -> Result<usize, Errno> {
    let bytes = buffer.get_mut(..COUNTER_BYTES).ok_or(Errno::EINVAL)?;
    bytes.copy_from_slice(&value.to_le_bytes());
    Ok(COUNTER_BYTES)
}

pub(crate) struct EventCounter {
    count: Mutex<u64>,
    /// A read takes one, not all.
    is_semaphore: bool,
    queue: WaitQueue,
}

impl EventCounter {
    pub fn new(count: u64, is_semaphore: bool) -> Self {
        EventCounter {
            count: Mutex::new(count),
            is_semaphore,
            queue: WaitQueue::default(),
        }
    }
}

impl FileObject for EventCounter {
    fn read(&self, buffer: &mut [u8]) -> Result<usize, Errno> {
        if buffer.len() < COUNTER_BYTES {
            return Err(Errno::EINVAL);
        }
        let mut count = self.count.lock().unwrap();
        let taken = match *count {
            0 => return Err(Errno::EAGAIN),
            _ if self.is_semaphore => 1,
            all => all,
        };
        *count -= taken;
        drop(count);
        self.queue.notify(PollEvents::OUT);
        put_counter(buffer, taken)
    }

    fn write(&self, bytes: &[u8]) -> Result<usize, Errno> {
        let value = bytes
            .first_chunk()
            .map(|&bytes| u64::from_le_bytes(bytes))
            .filter(|&value| value != u64::MAX)
            .ok_or(Errno::EINVAL)?;
        let mut count = self.count.lock().unwrap();
        if value > MAX_COUNT - *count {
            return Err(Errno::EAGAIN);
        }
        *count += value;
        drop(count);
        self.queue.notify(PollEvents::IN);
        Ok(COUNTER_BYTES)
    }

    fn metadata(&self) -> Result<Metadata, Errno> {
        Ok(anonymous_metadata())
    }

    fn poll(&self) -> PollEvents {
        let count = *self.count.lock().unwrap();
        let mut events = PollEvents::default();
        if count > 0 {
            events = events | PollEvents::IN;
        }
        if count < MAX_COUNT {
            events = events | PollEvents::OUT;
        }
        events
    }

    fn notifies(&self) -> bool {
        true
    }

    fn watch(&self, watcher: &Watcher) {
        self.queue.watch(watcher);
    }

    fn changes(&self) -> Option<Changes> {
        Some(self.queue.changes())
    }
}

#[derive(Default)]
struct TimerState {
    /// When it expires next and on which clock; `None` while disarmed.
    expiry: Option<(ClockKind, u64)>,
    /// 0: once.
    interval_ns: u64,
    expirations: u64,
}

pub(crate) struct Timer {
    /// What its absolute times are on.
    pub clock: ClockKind,
    state: Mutex<TimerState>,
    queue: WaitQueue,
}

impl Timer {
    /// Returns what is left until the next expiry (0: disarmed) and the interval, as they were.
    pub fn set(
        &self,
        expiry: Option<(ClockKind, u64)>,
        interval_ns: u64,
        now: impl Fn(ClockKind) -> u64,
    ) -> (u64, u64) {
        let old = self.remaining(now);
        *self.state.lock().unwrap() = TimerState {
            expiry,
            interval_ns,
            expirations: 0,
        };
        old
    }

    pub fn remaining(&self, now: impl Fn(ClockKind) -> u64) -> (u64, u64) {
        let state = self.state.lock().unwrap();
        // An armed timer never reports 0, which means disarmed.
        let left = state
            .expiry
            .map_or(0, |(clock, at)| at.saturating_sub(now(clock)).max(1));
        (left, state.interval_ns)
    }

    fn fire(&self, now: &impl Fn(ClockKind) -> u64) {
        let mut state = self.state.lock().unwrap();
        let Some((clock, at)) = state.expiry else {
            return;
        };
        let Some(late) = now(clock).checked_sub(at) else {
            return;
        };
        let missed = late.checked_div(state.interval_ns);
        state.expirations = state
            .expirations
            .saturating_add(missed.unwrap_or(0).saturating_add(1));
        state.expiry = missed.map(|missed| {
            let periods = missed.saturating_add(1);
            (
                clock,
                at.saturating_add(periods.saturating_mul(state.interval_ns)),
            )
        });
        drop(state);
        self.queue.notify(PollEvents::IN);
    }
}

impl FileObject for Arc<Timer> {
    fn read(&self, buffer: &mut [u8]) -> Result<usize, Errno> {
        if buffer.len() < COUNTER_BYTES {
            return Err(Errno::EINVAL);
        }
        match core::mem::take(&mut self.state.lock().unwrap().expirations) {
            0 => Err(Errno::EAGAIN),
            count => put_counter(buffer, count),
        }
    }

    fn metadata(&self) -> Result<Metadata, Errno> {
        Ok(anonymous_metadata())
    }

    fn poll(&self) -> PollEvents {
        if self.state.lock().unwrap().expirations > 0 {
            PollEvents::IN
        } else {
            PollEvents::default()
        }
    }

    fn notifies(&self) -> bool {
        true
    }

    fn watch(&self, watcher: &Watcher) {
        self.queue.watch(watcher);
    }

    fn changes(&self) -> Option<Changes> {
        Some(self.queue.changes())
    }

    fn as_any(&self) -> Option<&dyn Any> {
        Some(self)
    }
}

/// Every timer a descriptor leads to. They have no clock of their own: the kernel fires them
/// before each system call and whenever it looks for tasks to wake.
#[derive(Default)]
pub(crate) struct TimerFiles {
    timers: Vec<Weak<Timer>>,
}

impl TimerFiles {
    pub fn add(&mut self, clock: ClockKind) -> Arc<Timer> {
        let timer = Arc::new(Timer {
            clock,
            state: Mutex::default(),
            queue: WaitQueue::default(),
        });
        self.timers.push(Arc::downgrade(&timer));
        timer
    }
}

impl Kernel {
    pub fn fire_timer_files(&mut self) {
        self.timer_files.timers.retain(|timer| {
            let Some(timer) = timer.upgrade() else {
                return false;
            };
            timer.fire(&|clock| self.host.now_ns(clock));
            true
        });
    }

    /// When the next one expires, as `Kernel::now_ns` counts.
    pub fn next_timer_file_ns(&self) -> Option<u64> {
        let armed = self.timer_files.timers.iter().filter_map(|timer| {
            let timer = timer.upgrade()?;
            let (clock, at) = timer.state.lock().unwrap().expiry?;
            Some(match clock {
                ClockKind::Monotonic => at,
                ClockKind::Realtime => {
                    let left = at.saturating_sub(self.host.now_ns(clock));
                    self.now_ns().saturating_add(left)
                }
            })
        });
        armed.min()
    }

    /// Asks everything `wait` is for to tell when it changes, and has the task looked at once
    /// more in case something did before.
    pub fn watch(&mut self, task: super::task::TaskId, wait: &super::task::Wait) {
        self.register(task, wait);
        self.notified.lock().unwrap().push(task);
    }

    /// Does the same for a task that sleeps on, if it does.
    pub fn watch_again(&self, task: super::task::TaskId) {
        if let Some(wait) = self.tasks.get(&task).and_then(|task| task.wait.as_ref()) {
            self.register(task, wait);
        }
    }

    fn register(&self, task: super::task::TaskId, wait: &super::task::Wait) {
        let watcher = Watcher {
            task,
            notified: self.notified.clone(),
        };
        for (file, _) in &wait.files {
            file.object.watch(&watcher);
        }
    }
}
