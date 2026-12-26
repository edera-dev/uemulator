//! Timers that send signals: `alarm`, `setitimer` and `timer_create`. Between two turns the
//! kernel looks which have run out; asleep, it wakes for the next.

use alloc::collections::BTreeMap;

use super::kernel::Kernel;
use super::signal::{SIGALRM, SIGPROF, SIGVTALRM, SignalInfo};
use super::task::{Process, Task, TaskId};
#[cfg(freestanding)]
use crate::prelude::*;

/// Timers one process may have, as RLIMIT_SIGPENDING limits them.
pub(crate) const MAX_TIMERS: usize = 8192;

/// What a timer runs on. A program's real-time clocks are the monotonic one here: their deadlines
/// are converted when they are set.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum TimerClock {
    Monotonic,
    /// Time the process has run.
    Process,
    /// Time one task has run.
    Task(TaskId),
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct Countdown {
    /// When it runs out, on its clock; `None` while it is off.
    pub deadline_ns: Option<u64>,
    /// How long after that again; 0: never.
    pub interval_ns: u64,
}

impl Countdown {
    /// How often it has run out by `now`; moves on past `now`.
    pub fn expire(&mut self, now: u64) -> u64 {
        let Some(deadline) = self.deadline_ns.filter(|&deadline| deadline <= now) else {
            return 0;
        };
        let Some(more) = (now - deadline).checked_div(self.interval_ns) else {
            self.deadline_ns = None;
            return 1;
        };
        let times = more + 1;
        self.deadline_ns = times
            .checked_mul(self.interval_ns)
            .and_then(|passed| deadline.checked_add(passed));
        times
    }

    pub fn left_ns(&self, now: u64) -> u64 {
        // An armed timer never says 0, which would mean that it is off.
        self.deadline_ns
            .map_or(0, |deadline| deadline.saturating_sub(now).max(1))
    }
}

/// What `timer_create`'s timer does when it runs out.
#[derive(Debug, Clone, Copy)]
pub(crate) enum Expiry {
    /// SIGEV_NONE: nothing, the program asks for the time left.
    Nothing,
    Signal {
        number: u8,
        /// `None`: any task of the process.
        target: Option<TaskId>,
        value: u64,
    },
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct Timer {
    pub clock: TimerClock,
    /// Its absolute times are the real-time clock's.
    pub is_realtime: bool,
    pub countdown: Countdown,
    pub expiry: Expiry,
    /// Expirations since the signal was queued, which it does not count yet.
    missed: u64,
    /// `timer_getoverrun`: what the last signal taken said.
    pub overrun: i32,
}

impl Timer {
    pub fn new(clock: TimerClock, is_realtime: bool, expiry: Expiry) -> Timer {
        Timer {
            clock,
            is_realtime,
            countdown: Countdown::default(),
            expiry,
            missed: 0,
            overrun: 0,
        }
    }

    pub fn set(&mut self, countdown: Countdown) {
        self.countdown = countdown;
        self.missed = 0;
        self.overrun = 0;
    }
}

/// The kinds of `setitimer`, by its first argument: clock and signal.
pub(crate) const INTERVAL_TIMERS: [(TimerClock, u8); 3] = [
    (TimerClock::Monotonic, SIGALRM),
    // Processor time is not split into the program's and the kernel's.
    (TimerClock::Process, SIGVTALRM),
    (TimerClock::Process, SIGPROF),
];

/// A process's timers. `execve` keeps the interval timers and deletes the others; `fork` starts
/// with none.
#[derive(Default)]
pub(crate) struct Timers {
    pub interval: [Countdown; INTERVAL_TIMERS.len()],
    pub posix: BTreeMap<i32, Timer>,
    pub next_id: i32,
}

impl Timers {
    fn is_idle(&self) -> bool {
        self.posix.is_empty() && self.interval.iter().all(|it| it.deadline_ns.is_none())
    }
}

/// Processor time of the tasks that are gone and of those in `tasks`, where the running one is not.
fn past_cpu_ns(process: &Process, tasks: &BTreeMap<TaskId, Box<Task>>) -> u64 {
    let living = process.tasks.iter().filter_map(|id| tasks.get(id));
    process.usage.cpu_ns + living.map(|task| task.usage.cpu_ns).sum::<u64>()
}

impl Kernel {
    /// Time the running task has run.
    pub(crate) fn task_cpu_ns(&self, task: &Task) -> u64 {
        task.usage.cpu_ns + self.now_ns().saturating_sub(self.turn_started_ns)
    }

    /// Time the running task's process has run.
    pub(crate) fn process_cpu_ns(&self, task: &Task) -> u64 {
        let others = self
            .processes
            .get(&task.process)
            .map_or(0, |process| past_cpu_ns(process, &self.tasks));
        others + self.task_cpu_ns(task)
    }

    /// Reads the clock of one of the running task's timers.
    pub(super) fn timer_now_ns(&self, task: &Task, clock: TimerClock) -> u64 {
        match clock {
            TimerClock::Monotonic => self.now_ns(),
            TimerClock::Process => self.process_cpu_ns(task),
            TimerClock::Task(id) if id == task.id => self.task_cpu_ns(task),
            TimerClock::Task(id) => self.tasks.get(&id).map_or(0, |task| task.usage.cpu_ns),
        }
    }

    /// Sends the signals of timers that have run out. No task is running.
    pub(super) fn expire_timers(&mut self) {
        let mut due = Vec::new();
        for (&id, process) in &mut self.processes {
            if process.signals.timers.is_idle() {
                continue;
            }
            let cpu_ns = past_cpu_ns(process, &self.tasks);
            let timers = &mut process.signals.timers;
            let monotonic = self.host.now_ns(super::host::ClockKind::Monotonic);
            let now = |clock| match clock {
                TimerClock::Monotonic => monotonic,
                TimerClock::Process => cpu_ns,
                TimerClock::Task(id) => self.tasks.get(&id).map_or(0, |task| task.usage.cpu_ns),
            };
            for (countdown, (clock, number)) in timers.interval.iter_mut().zip(INTERVAL_TIMERS) {
                if countdown.expire(now(clock)) > 0 {
                    due.push((id, None, SignalInfo::kernel(number)));
                }
            }
            let pending = process.signals.pending.lock().unwrap();
            for (&timer_id, timer) in &mut timers.posix {
                let times = timer.countdown.expire(now(timer.clock));
                if times == 0 {
                    continue;
                }
                let Expiry::Signal {
                    number,
                    target,
                    value,
                } = timer.expiry
                else {
                    continue;
                };
                if pending.has_timer(timer_id) {
                    timer.missed = timer.missed.saturating_add(times);
                } else {
                    timer.missed = times - 1;
                    due.push((id, target, SignalInfo::timer(number, timer_id, value)));
                }
            }
        }
        for (process, target, info) in due {
            // A full queue loses it, as on Linux.
            let _ = match target {
                Some(task) => self.send_to_task(process, task, info),
                None => self.send_to_process(process, info),
            };
        }
    }

    /// A timer's signal is being taken: it says how many expirations it stands for.
    pub(super) fn note_timer_delivery(&mut self, process: TaskId, info: &mut SignalInfo) {
        if let Some(id) = info.timer_id()
            && let Some(process) = self.processes.get_mut(&process)
            && let Some(timer) = process.signals.timers.posix.get_mut(&id)
        {
            timer.overrun = i32::try_from(timer.missed).unwrap_or(i32::MAX);
            timer.missed = 0;
            info.set_overrun(timer.overrun);
        }
    }

    /// When the kernel has to be awake for a timer. Those on processor time stand still while
    /// everything sleeps.
    pub(super) fn next_timer_ns(&self) -> Option<u64> {
        let monotonic = |(clock, countdown): (TimerClock, Countdown)| {
            countdown
                .deadline_ns
                .filter(|_| clock == TimerClock::Monotonic)
        };
        self.processes
            .values()
            .flat_map(|process| {
                let timers = &process.signals.timers;
                let interval = timers.interval.iter().zip(INTERVAL_TIMERS);
                interval
                    .map(|(&countdown, (clock, _))| (clock, countdown))
                    .chain(timers.posix.values().map(|it| (it.clock, it.countdown)))
            })
            .filter_map(monotonic)
            .min()
    }
}
