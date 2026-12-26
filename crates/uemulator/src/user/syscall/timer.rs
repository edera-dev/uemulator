//! `alarm`, `setitimer` and the `timer_*` calls (`user/timer.rs` runs the timers).

use super::SyscallResult;
use super::time::{
    CLOCK_PROCESS_CPUTIME, CLOCK_THREAD_CPUTIME, NS_PER_MICROSECOND, NS_PER_SECOND, TIMER_ABSTIME,
    clock_kind,
};
#[cfg(freestanding)]
use crate::prelude::*;
use crate::user::errno::Errno;
use crate::user::host::ClockKind;
use crate::user::kernel::Kernel;
use crate::user::signal::{SIGALRM, signal_number};
use crate::user::task::{Task, TaskId};
use crate::user::timer::{
    Countdown, Expiry, INTERVAL_TIMERS, MAX_TIMERS, Timer, TimerClock, Timers,
};

const MICROSECONDS_PER_SECOND: u64 = 1_000_000;
const ITIMER_REAL: usize = 0;
/// `struct itimerval` and `struct itimerspec`: the interval, then the time to the first.
const TIMER_BYTES: usize = 32;
const SIGEV_SIGNAL: u32 = 0;
const SIGEV_NONE: u32 = 1;
/// The kernel sees SIGEV_THREAD as a signal: the C library makes the thread.
const SIGEV_THREAD: u32 = 2;
const SIGEV_THREAD_ID: u32 = 4;

fn words(bytes: &[u8; TIMER_BYTES]) -> [u64; 4] {
    core::array::from_fn(|index| {
        u64::from_le_bytes(bytes[index * 8..index * 8 + 8].try_into().unwrap())
    })
}

/// Seconds and a fraction of which `units` make a second.
fn duration_ns(seconds: u64, fraction: u64, units: u64) -> Result<u64, Errno> {
    if seconds > i64::MAX as u64 || fraction >= units {
        return Err(Errno::EINVAL);
    }
    Ok(seconds
        .saturating_mul(NS_PER_SECOND)
        .saturating_add(fraction * (NS_PER_SECOND / units)))
}

impl Kernel {
    fn timers(&mut self, task: &Task) -> Result<&mut Timers, Errno> {
        let process = self.processes.get_mut(&task.process).ok_or(Errno::ESRCH)?;
        Ok(&mut process.signals.timers)
    }

    fn timer(&mut self, task: &Task, id: u64) -> Result<&mut Timer, Errno> {
        let timers = self.timers(task)?;
        timers.posix.get_mut(&(id as i32)).ok_or(Errno::EINVAL)
    }

    /// Seconds left of the one before, rounded, but not to 0.
    pub(super) fn sys_alarm(&mut self, task: &Task, seconds: u64) -> SyscallResult {
        let now = self.now_ns();
        let after = (seconds as u32 as u64) * NS_PER_SECOND;
        let countdown = &mut self.timers(task)?.interval[ITIMER_REAL];
        let left = countdown.left_ns(now);
        *countdown = Countdown {
            deadline_ns: (after != 0).then(|| now.saturating_add(after)),
            interval_ns: 0,
        };
        let rounded = left.saturating_add(NS_PER_SECOND / 2) / NS_PER_SECOND;
        Ok(if left != 0 { rounded.max(1) } else { 0 })
    }

    pub(super) fn sys_getitimer(&mut self, task: &Task, which: u64, at: u64) -> SyscallResult {
        let which = which as u32 as usize;
        let &(clock, _) = INTERVAL_TIMERS.get(which).ok_or(Errno::EINVAL)?;
        let now = self.timer_now_ns(task, clock);
        let countdown = self.timers(task)?.interval[which];
        self.write_countdown(task, at, countdown, now, NS_PER_MICROSECOND)?;
        Ok(0)
    }

    pub(super) fn sys_setitimer(
        &mut self,
        task: &Task,
        which: u64,
        new: u64,
        old: u64,
    ) -> SyscallResult {
        let mut bytes = [0; TIMER_BYTES];
        // Linux takes a null pointer for zeros here.
        if new != 0 {
            self.read(task, new, &mut bytes)?;
        }
        let [interval, interval_fraction, first, first_fraction] = words(&bytes);
        let interval_ns = duration_ns(interval, interval_fraction, MICROSECONDS_PER_SECOND)?;
        let first_ns = duration_ns(first, first_fraction, MICROSECONDS_PER_SECOND)?;
        let which = which as u32 as usize;
        let &(clock, _) = INTERVAL_TIMERS.get(which).ok_or(Errno::EINVAL)?;
        let now = self.timer_now_ns(task, clock);
        let slot = &mut self.timers(task)?.interval[which];
        let previous = core::mem::replace(
            slot,
            Countdown {
                deadline_ns: (first_ns != 0).then(|| now.saturating_add(first_ns)),
                interval_ns,
            },
        );
        if old != 0 {
            self.write_countdown(task, old, previous, now, NS_PER_MICROSECOND)?;
        }
        Ok(0)
    }

    /// `unit_ns`: what the fractions of a second are counted in.
    fn write_countdown(
        &mut self,
        task: &Task,
        at: u64,
        countdown: Countdown,
        now: u64,
        unit_ns: u64,
    ) -> Result<(), Errno> {
        // Rounded up, so that an armed timer does not look like one that is off.
        let left_ns = countdown
            .left_ns(now)
            .checked_next_multiple_of(unit_ns)
            .unwrap_or(u64::MAX);
        let mut bytes = [0; TIMER_BYTES];
        for (index, ns) in [countdown.interval_ns, left_ns].into_iter().enumerate() {
            let seconds = (ns / NS_PER_SECOND).to_le_bytes();
            let fraction = (ns % NS_PER_SECOND / unit_ns).to_le_bytes();
            bytes[index * 16..index * 16 + 8].copy_from_slice(&seconds);
            bytes[index * 16 + 8..index * 16 + 16].copy_from_slice(&fraction);
        }
        self.write(task, at, &bytes)
    }

    pub(super) fn sys_timer_create(
        &mut self,
        task: &Task,
        clock: u64,
        event: u64,
        id_at: u64,
    ) -> SyscallResult {
        let is_realtime = matches!(clock_kind(clock as u32 as u64), Ok(ClockKind::Realtime));
        let clock = match clock as u32 as u64 {
            CLOCK_PROCESS_CPUTIME => TimerClock::Process,
            CLOCK_THREAD_CPUTIME => TimerClock::Task(task.id),
            other => clock_kind(other).map(|_| TimerClock::Monotonic)?,
        };
        let id = self.timers(task)?.next_id;
        let expiry = if event == 0 {
            Expiry::Signal {
                number: SIGALRM,
                target: None,
                value: id as u64,
            }
        } else {
            let value = self.read_u64(task, event)?;
            let signal = self.read_u32(task, event.wrapping_add(8))?;
            let kind = self.read_u32(task, event.wrapping_add(12))?;
            let target = match kind {
                SIGEV_NONE => None,
                SIGEV_SIGNAL | SIGEV_THREAD => None,
                SIGEV_THREAD_ID => {
                    let target = self.read_u32(task, event.wrapping_add(16))?;
                    Some(self.task_of_process(task, target)?)
                }
                _ => return Err(Errno::EINVAL.into()),
            };
            if kind == SIGEV_NONE {
                Expiry::Nothing
            } else {
                Expiry::Signal {
                    number: signal_number(signal as u64)?,
                    target,
                    value,
                }
            }
        };
        if self.timers(task)?.posix.len() >= MAX_TIMERS {
            return Err(Errno::EAGAIN.into());
        }
        self.write(task, id_at, &id.to_le_bytes())?;
        let timers = self.timers(task)?;
        timers
            .posix
            .insert(id, Timer::new(clock, is_realtime, expiry));
        // Numbers of deleted timers come round again only after all the others.
        while timers.posix.contains_key(&timers.next_id) {
            timers.next_id = timers.next_id.checked_add(1).unwrap_or(0);
        }
        Ok(0)
    }

    fn task_of_process(&self, task: &Task, id: TaskId) -> Result<TaskId, Errno> {
        let process = self.processes.get(&task.process).ok_or(Errno::ESRCH)?;
        if process.tasks.contains(&id) {
            Ok(id)
        } else {
            Err(Errno::EINVAL)
        }
    }

    pub(super) fn sys_timer_settime(
        &mut self,
        task: &Task,
        id: u64,
        flags: u64,
        new: u64,
        old: u64,
    ) -> SyscallResult {
        if new == 0 {
            return Err(Errno::EINVAL.into());
        }
        let mut bytes = [0; TIMER_BYTES];
        self.read(task, new, &mut bytes)?;
        let [interval, interval_fraction, first, first_fraction] = words(&bytes);
        let interval_ns = duration_ns(interval, interval_fraction, NS_PER_SECOND)?;
        let first_ns = duration_ns(first, first_fraction, NS_PER_SECOND)?;
        let timer = *self.timer(task, id)?;
        let now = self.timer_now_ns(task, timer.clock);
        let deadline_ns = (first_ns != 0).then(|| {
            if flags & TIMER_ABSTIME == 0 {
                now.saturating_add(first_ns)
            } else if timer.is_realtime {
                let until = first_ns.saturating_sub(self.host.now_ns(ClockKind::Realtime));
                now.saturating_add(until)
            } else {
                first_ns
            }
        });
        let slot = self.timer(task, id)?;
        slot.set(Countdown {
            deadline_ns,
            interval_ns,
        });
        if old != 0 {
            self.write_countdown(task, old, timer.countdown, now, 1)?;
        }
        Ok(0)
    }

    pub(super) fn sys_timer_gettime(&mut self, task: &Task, id: u64, at: u64) -> SyscallResult {
        let timer = *self.timer(task, id)?;
        let now = self.timer_now_ns(task, timer.clock);
        self.write_countdown(task, at, timer.countdown, now, 1)?;
        Ok(0)
    }

    pub(super) fn sys_timer_getoverrun(&mut self, task: &Task, id: u64) -> SyscallResult {
        Ok(self.timer(task, id)?.overrun as u64)
    }

    pub(super) fn sys_timer_delete(&mut self, task: &Task, id: u64) -> SyscallResult {
        let removed = self.timers(task)?.posix.remove(&(id as i32));
        removed.map(|_| 0).ok_or(Errno::EINVAL.into())
    }
}
