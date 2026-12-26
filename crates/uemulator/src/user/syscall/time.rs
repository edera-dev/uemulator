//! Clocks and sleeping.

use super::{SyscallEnd, SyscallResult};
#[cfg(freestanding)]
use crate::prelude::*;
use crate::user::errno::Errno;
use crate::user::host::ClockKind;
use crate::user::kernel::Kernel;
use crate::user::task::{Resumed, Task, Wait};

pub(super) const NS_PER_SECOND: u64 = 1_000_000_000;
pub(super) const NS_PER_MICROSECOND: u64 = 1000;
const CLOCK_REALTIME: u64 = 0;
const CLOCK_MONOTONIC: u64 = 1;
pub(super) const CLOCK_PROCESS_CPUTIME: u64 = 2;
pub(super) const CLOCK_THREAD_CPUTIME: u64 = 3;
const CLOCK_MONOTONIC_RAW: u64 = 4;
const CLOCK_REALTIME_COARSE: u64 = 5;
const CLOCK_MONOTONIC_COARSE: u64 = 6;
const CLOCK_BOOTTIME: u64 = 7;
pub(super) const TIMER_ABSTIME: u64 = 1;

pub(super) fn clock_kind(clock: u64) -> Result<ClockKind, Errno> {
    match clock {
        CLOCK_REALTIME | CLOCK_REALTIME_COARSE => Ok(ClockKind::Realtime),
        CLOCK_MONOTONIC | CLOCK_MONOTONIC_RAW | CLOCK_MONOTONIC_COARSE | CLOCK_BOOTTIME => {
            Ok(ClockKind::Monotonic)
        }
        _ => Err(Errno::EINVAL),
    }
}

impl Kernel {
    pub(in crate::user) fn write_timespec(
        &mut self,
        task: &Task,
        at: u64,
        ns: u64,
    ) -> Result<(), Errno> {
        let mut bytes = [0; 16];
        bytes[..8].copy_from_slice(&(ns / NS_PER_SECOND).to_le_bytes());
        bytes[8..].copy_from_slice(&(ns % NS_PER_SECOND).to_le_bytes());
        self.write(task, at, &bytes)
    }

    /// A `struct timespec` in nanoseconds.
    pub(super) fn read_timespec(&mut self, task: &Task, at: u64) -> Result<u64, Errno> {
        let seconds = self.read_u64(task, at)?;
        let ns = self.read_u64(task, at.wrapping_add(8))?;
        if seconds > i64::MAX as u64 || ns >= NS_PER_SECOND {
            return Err(Errno::EINVAL);
        }
        Ok(seconds.saturating_mul(NS_PER_SECOND).saturating_add(ns))
    }

    pub(super) fn sys_clock_gettime(&mut self, task: &Task, clock: u64, at: u64) -> SyscallResult {
        let now = match clock {
            CLOCK_PROCESS_CPUTIME => self.process_usage(task).cpu_ns,
            CLOCK_THREAD_CPUTIME => self.task_usage(task).cpu_ns,
            _ => self.host.now_ns(clock_kind(clock)?),
        };
        self.write_timespec(task, at, now)?;
        Ok(0)
    }

    pub(super) fn sys_clock_getres(&mut self, task: &Task, clock: u64, at: u64) -> SyscallResult {
        if !matches!(clock, CLOCK_PROCESS_CPUTIME | CLOCK_THREAD_CPUTIME) {
            clock_kind(clock)?;
        }
        if at != 0 {
            self.write_timespec(task, at, 1)?;
        }
        Ok(0)
    }

    pub(super) fn sys_gettimeofday(&mut self, task: &Task, at: u64, zone: u64) -> SyscallResult {
        let now = self.host.now_ns(ClockKind::Realtime);
        if at != 0 {
            let microseconds = now % NS_PER_SECOND / NS_PER_MICROSECOND;
            self.write(task, at, &(now / NS_PER_SECOND).to_le_bytes())?;
            self.write(task, at.wrapping_add(8), &microseconds.to_le_bytes())?;
        }
        if zone != 0 {
            self.write(task, zone, &[0; 8])?;
        }
        Ok(0)
    }

    pub(super) fn sys_time(&mut self, task: &Task, at: u64) -> SyscallResult {
        let seconds = self.host.now_ns(ClockKind::Realtime) / NS_PER_SECOND;
        if at != 0 {
            self.write(task, at, &seconds.to_le_bytes())?;
        }
        Ok(seconds)
    }

    pub(super) fn sys_nanosleep(
        &mut self,
        task: &mut Task,
        request: u64,
        rest: u64,
    ) -> SyscallResult {
        self.sys_clock_nanosleep(task, CLOCK_MONOTONIC, 0, request, rest)
    }

    /// The time left when a signal ends it is `Kernel::end_interrupted_call`'s to write.
    pub(super) fn sys_clock_nanosleep(
        &mut self,
        task: &mut Task,
        clock: u64,
        flags: u64,
        request: u64,
        _rest: u64,
    ) -> SyscallResult {
        let kind = clock_kind(clock)?;
        if task.resumed == Some(Resumed::Deadline) {
            return Ok(0);
        }
        let deadline = match task.sleep_deadline_ns {
            Some(deadline) => deadline,
            None => {
                let time = self.read_timespec(task, request)?;
                let duration = if flags & TIMER_ABSTIME != 0 {
                    time.saturating_sub(self.host.now_ns(kind))
                } else {
                    time
                };
                self.now_ns().saturating_add(duration)
            }
        };
        task.sleep_deadline_ns = Some(deadline);
        Err(SyscallEnd::Sleep(Wait {
            files: Vec::new(),
            deadline_ns: Some(deadline),
        }))
    }
}
