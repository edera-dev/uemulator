//! Waiting for descriptors: `poll`, `select`, epoll, and the descriptors that exist to be waited
//! for.

use super::{SyscallEnd, SyscallResult};
#[cfg(freestanding)]
use crate::prelude::*;
use crate::sync::Arc;
use crate::user::epoll::{Epoll, can_be_polled};
use crate::user::errno::Errno;
use crate::user::event_files::{EventCounter, Timer};
use crate::user::file::{
    FileObject, FileTable, MAX_DESCRIPTORS, O_CLOEXEC, O_NONBLOCK, O_RDWR, OpenFile,
};
use crate::user::host::{ClockKind, PollEvents};
use crate::user::kernel::Kernel;
use crate::user::task::{Resumed, Task, Wait};

const NS_PER_SECOND: u64 = 1_000_000_000;
const NS_PER_MILLISECOND: u64 = 1_000_000;
const NS_PER_MICROSECOND: u64 = 1000;
const US_PER_SECOND: u64 = 1_000_000;
const SIGNAL_SET_BYTES: u64 = 8;

const POLL_ENTRY_BYTES: usize = 8;

const BITS_PER_WORD: usize = 64;
const SELECT_SETS: usize = 3;
/// What makes a descriptor readable, writable and exceptional to `select` (Linux's POLLIN_SET,
/// POLLOUT_SET and POLLEX_SET).
const SELECT_EVENTS: [PollEvents; SELECT_SETS] = [
    PollEvents(PollEvents::IN.0 | PollEvents::HUP.0 | PollEvents::ERR.0),
    PollEvents(PollEvents::OUT.0 | PollEvents::ERR.0),
    PollEvents::PRI,
];

const EPOLL_CTL_ADD: u64 = 1;
const EPOLL_CTL_DEL: u64 = 2;
const EPOLL_CTL_MOD: u64 = 3;
/// `struct epoll_event` is packed on x86-64.
const EPOLL_EVENT_BYTES: usize = 12;
/// Most events one `epoll_wait` returns, to bound the buffer; callers ask again.
const MAX_EPOLL_EVENTS: usize = 4096;

const EFD_SEMAPHORE: u32 = 1;

const CLOCK_REALTIME: u64 = 0;
const CLOCK_MONOTONIC: u64 = 1;
const CLOCK_BOOTTIME: u64 = 7;
const CLOCK_REALTIME_ALARM: u64 = 8;
const CLOCK_BOOTTIME_ALARM: u64 = 9;
const TFD_TIMER_ABSTIME: u64 = 1;
/// Cancels reads when the clock is set. TODO(time): the host's clock is not watched for that.
const TFD_TIMER_CANCEL_ON_SET: u64 = 2;
/// `struct itimerspec`: the interval, then the first expiry.
const ITIMERSPEC_VALUE: u64 = 16;

/// How a call says how long it waits, and where it is told what is left of it.
#[derive(Clone, Copy)]
enum Timeout {
    /// `int` milliseconds, negative for ever.
    Milliseconds(u64),
    /// The address of a `struct timespec`, 0 for ever.
    Timespec(u64),
    /// The address of a `struct timeval`, 0 for ever.
    Timeval(u64),
}

/// `select` ignores what is behind the end of Linux's descriptor table, which starts with 64
/// places and doubles. In front of it a closed descriptor is an error.
fn select_limit(files: &FileTable) -> u32 {
    const SMALLEST_TABLE: u32 = 64;
    let end = files.numbers().last().map_or(0, |last| last + 1);
    end.next_power_of_two().max(SMALLEST_TABLE)
}

impl Kernel {
    /// When the calling task gives up (`Kernel::now_ns`). Read from the program only the first
    /// time the call runs.
    fn give_up_at(&mut self, task: &mut Task, timeout: Timeout) -> Result<Option<u64>, Errno> {
        if task.resumed.is_some() {
            return Ok(task.sleep_deadline_ns);
        }
        let duration = match timeout {
            Timeout::Milliseconds(ms) => {
                let ms = ms as i32;
                (ms >= 0).then(|| ms as u64 * NS_PER_MILLISECOND)
            }
            Timeout::Timespec(0) | Timeout::Timeval(0) => None,
            Timeout::Timespec(at) => Some(self.read_timespec(task, at)?),
            Timeout::Timeval(at) => {
                let seconds = self.read_u64(task, at)?;
                let us = self.read_u64(task, at.wrapping_add(8))?;
                if seconds > i64::MAX as u64 || us > i64::MAX as u64 {
                    return Err(Errno::EINVAL);
                }
                // Linux carries microseconds of more than a second over.
                Some(
                    seconds
                        .saturating_add(us / US_PER_SECOND)
                        .saturating_mul(NS_PER_SECOND)
                        .saturating_add(us % US_PER_SECOND * NS_PER_MICROSECOND),
                )
            }
        };
        task.sleep_deadline_ns = duration.map(|ns| self.now_ns().saturating_add(ns));
        Ok(task.sleep_deadline_ns)
    }

    /// Sleeps until one of `files` is ready or the time is up: `None` if it is.
    fn wait_until(
        &mut self,
        task: &Task,
        files: Vec<(Arc<OpenFile>, PollEvents)>,
        deadline_ns: Option<u64>,
    ) -> Option<SyscallEnd> {
        let is_over = task.resumed == Some(Resumed::Deadline)
            || deadline_ns.is_some_and(|at| at <= self.now_ns());
        (!is_over).then_some(SyscallEnd::Sleep(Wait { files, deadline_ns }))
    }

    /// Tells the program what is left of its timeout. A failure is ignored, as in Linux: the
    /// timeout may be a constant.
    fn write_time_left(&mut self, task: &Task, timeout: Timeout) {
        let left = task
            .sleep_deadline_ns
            .map_or(0, |at| at.saturating_sub(self.now_ns()));
        let (at, unit) = match timeout {
            Timeout::Timespec(at) => (at, 1),
            Timeout::Timeval(at) => (at, NS_PER_MICROSECOND),
            Timeout::Milliseconds(_) => return,
        };
        if at != 0 {
            let mut bytes = [0; 16];
            bytes[..8].copy_from_slice(&(left / NS_PER_SECOND).to_le_bytes());
            bytes[8..].copy_from_slice(&(left % NS_PER_SECOND / unit).to_le_bytes());
            let _ = self.write(task, at, &bytes);
        }
    }

    /// The signal mask that `ppoll` and the like put in place while they sleep.
    fn sleep_with_mask(&mut self, task: &mut Task, mask: u64, size: u64) -> Result<(), Errno> {
        if mask != 0 {
            if size != SIGNAL_SET_BYTES {
                return Err(Errno::EINVAL);
            }
            let mask = self.read_signal_set(task, mask)?;
            self.set_temporary_mask(task, mask);
        }
        Ok(())
    }

    pub(super) fn sys_poll(
        &mut self,
        task: &mut Task,
        entries: u64,
        count: u64,
        timeout: u64,
    ) -> SyscallResult {
        self.poll_entries(task, entries, count, Timeout::Milliseconds(timeout))
    }

    pub(super) fn sys_ppoll(
        &mut self,
        task: &mut Task,
        entries: u64,
        count: u64,
        timeout: u64,
        mask: u64,
        mask_size: u64,
    ) -> SyscallResult {
        self.sleep_with_mask(task, mask, mask_size)?;
        self.poll_entries(task, entries, count, Timeout::Timespec(timeout))
    }

    fn poll_entries(
        &mut self,
        task: &mut Task,
        at: u64,
        count: u64,
        timeout: Timeout,
    ) -> SyscallResult {
        let count = count as u32;
        if count > MAX_DESCRIPTORS {
            return Err(Errno::EINVAL.into());
        }
        let deadline = self.give_up_at(task, timeout)?;
        let mut entries = vec![0; count as usize * POLL_ENTRY_BYTES];
        self.read(task, at, &mut entries)?;
        let mut ready = 0;
        let mut files = Vec::new();
        for entry in entries.as_chunks_mut::<POLL_ENTRY_BYTES>().0 {
            let number = i32::from_le_bytes([entry[0], entry[1], entry[2], entry[3]]);
            let wanted = PollEvents(u16::from_le_bytes([entry[4], entry[5]]));
            let found = if number < 0 {
                PollEvents::default()
            } else if let Ok(file) = self.file(task, number as u64) {
                let always = PollEvents::ERR | PollEvents::HUP;
                let found = file.object.poll().with_aliases() & (wanted | always);
                files.push((file, wanted.without_aliases()));
                found
            } else {
                PollEvents::NVAL
            };
            entry[6..].copy_from_slice(&found.0.to_le_bytes());
            ready += (found != PollEvents::default()) as u64;
        }
        if ready == 0
            && let Some(end) = self.wait_until(task, files, deadline)
        {
            return Err(end);
        }
        // Only `revents`: another thread may be changing the rest.
        for (index, entry) in entries.as_chunks::<POLL_ENTRY_BYTES>().0.iter().enumerate() {
            let revents = at.wrapping_add((index * POLL_ENTRY_BYTES + 6) as u64);
            self.write(task, revents, &entry[6..])?;
        }
        self.write_time_left(task, timeout);
        Ok(ready)
    }

    pub(super) fn sys_select(
        &mut self,
        task: &mut Task,
        limit: u64,
        sets: [u64; SELECT_SETS],
        timeout: u64,
    ) -> SyscallResult {
        self.select(task, limit, sets, Timeout::Timeval(timeout))
    }

    /// `mask`: the address of the signal set's address and size.
    pub(super) fn sys_pselect6(
        &mut self,
        task: &mut Task,
        limit: u64,
        sets: [u64; SELECT_SETS],
        timeout: u64,
        mask: u64,
    ) -> SyscallResult {
        if mask != 0 {
            let set = self.read_u64(task, mask)?;
            let size = self.read_u64(task, mask.wrapping_add(8))?;
            self.sleep_with_mask(task, set, size)?;
        }
        self.select(task, limit, sets, Timeout::Timespec(timeout))
    }

    fn select(
        &mut self,
        task: &mut Task,
        limit: u64,
        sets: [u64; SELECT_SETS],
        timeout: Timeout,
    ) -> SyscallResult {
        let deadline = self.give_up_at(task, timeout)?;
        let limit = u32::try_from(limit as i32)
            .map_err(|_| Errno::EINVAL)?
            .min(select_limit(&task.files.lock().unwrap())) as usize;
        let words = limit.div_ceil(BITS_PER_WORD);
        let mut wanted = [const { Vec::new() }; SELECT_SETS];
        for (set, &at) in wanted.iter_mut().zip(&sets) {
            *set = vec![0u64; words];
            if at != 0 {
                for (index, word) in set.iter_mut().enumerate() {
                    *word = self.read_u64(task, at.wrapping_add(index as u64 * 8))?;
                }
            }
        }
        let mut found = wanted.clone().map(|set| vec![0u64; set.len()]);
        let mut ready = 0;
        let mut files = Vec::new();
        for number in 0..limit {
            let (word, bit) = (number / BITS_PER_WORD, 1 << (number % BITS_PER_WORD));
            let mut events = PollEvents::default();
            for (set, &these) in wanted.iter().zip(&SELECT_EVENTS) {
                if set[word] & bit != 0 {
                    events = events | these;
                }
            }
            if events == PollEvents::default() {
                continue;
            }
            let file = self.file(task, number as u64)?;
            let state = file.object.poll();
            for ((result, set), &these) in found.iter_mut().zip(&wanted).zip(&SELECT_EVENTS) {
                if set[word] & bit != 0 && state.intersects(these) {
                    result[word] |= bit;
                    ready += 1;
                }
            }
            // A hang-up ends every wait, but it is not news for one set in here: waiting for it
            // again would not sleep.
            if !state.intersects(PollEvents::HUP | PollEvents::ERR) {
                files.push((file, events));
            }
        }
        if ready == 0
            && let Some(end) = self.wait_until(task, files, deadline)
        {
            return Err(end);
        }
        for (set, &at) in found.iter().zip(&sets) {
            if at != 0 {
                for (index, word) in set.iter().enumerate() {
                    let at = at.wrapping_add(index as u64 * 8);
                    self.write(task, at, &word.to_le_bytes())?;
                }
            }
        }
        self.write_time_left(task, timeout);
        Ok(ready)
    }

    /// Opens a descriptor to something without a file. `flags` are O_CLOEXEC and O_NONBLOCK.
    fn open_object(
        &mut self,
        task: &Task,
        object: Box<dyn FileObject>,
        path: &[u8],
        flags: u32,
    ) -> SyscallResult {
        let file = OpenFile::new(object, path, O_RDWR | (flags & O_NONBLOCK));
        let mut files = task.files.lock().unwrap();
        Ok(files.insert(file, flags & O_CLOEXEC != 0, 0)?.into())
    }

    pub(super) fn sys_epoll_create(&mut self, task: &Task, size: u64) -> SyscallResult {
        if size as i32 <= 0 {
            return Err(Errno::EINVAL.into());
        }
        self.sys_epoll_create1(task, 0)
    }

    pub(super) fn sys_epoll_create1(&mut self, task: &Task, flags: u64) -> SyscallResult {
        if flags as u32 & !O_CLOEXEC != 0 {
            return Err(Errno::EINVAL.into());
        }
        let object = Box::new(Epoll::default());
        self.open_object(task, object, b"anon_inode:[eventpoll]", flags as u32)
    }

    pub(super) fn sys_epoll_ctl(
        &mut self,
        task: &Task,
        instance: u64,
        operation: u64,
        fd: u64,
        event: u64,
    ) -> SyscallResult {
        let mut entry = [0; EPOLL_EVENT_BYTES];
        if operation != EPOLL_CTL_DEL {
            self.read(task, event, &mut entry)?;
        }
        let events = u32::from_le_bytes([entry[0], entry[1], entry[2], entry[3]]);
        let data = entry[4..]
            .first_chunk()
            .map_or(0, |&bytes| u64::from_le_bytes(bytes));
        let instance = self.file(task, instance)?;
        let file = self.file(task, fd)?;
        if !can_be_polled(&file) {
            return Err(Errno::EPERM.into());
        }
        let epoll = instance.object_as::<Epoll>().ok_or(Errno::EINVAL)?;
        if Arc::ptr_eq(&instance, &file) {
            return Err(Errno::EINVAL.into());
        }
        let number = fd as u32;
        match operation {
            EPOLL_CTL_ADD => epoll.add(number, &file, events, data)?,
            EPOLL_CTL_MOD => epoll.modify(number, &file, events, data)?,
            EPOLL_CTL_DEL => epoll.remove(number, &file)?,
            _ => return Err(Errno::EINVAL.into()),
        }
        Ok(0)
    }

    pub(super) fn sys_epoll_wait(
        &mut self,
        task: &mut Task,
        instance: u64,
        at: u64,
        limit: u64,
        timeout: u64,
    ) -> SyscallResult {
        self.epoll_wait(task, instance, at, limit, Timeout::Milliseconds(timeout))
    }

    pub(super) fn sys_epoll_pwait(
        &mut self,
        task: &mut Task,
        arguments: [u64; 6],
    ) -> SyscallResult {
        let [instance, at, limit, timeout, mask, mask_size] = arguments;
        self.sleep_with_mask(task, mask, mask_size)?;
        self.epoll_wait(task, instance, at, limit, Timeout::Milliseconds(timeout))
    }

    pub(super) fn sys_epoll_pwait2(
        &mut self,
        task: &mut Task,
        arguments: [u64; 6],
    ) -> SyscallResult {
        let [instance, at, limit, timeout, mask, mask_size] = arguments;
        self.sleep_with_mask(task, mask, mask_size)?;
        self.epoll_wait(task, instance, at, limit, Timeout::Timespec(timeout))
    }

    fn epoll_wait(
        &mut self,
        task: &mut Task,
        instance: u64,
        at: u64,
        limit: u64,
        timeout: Timeout,
    ) -> SyscallResult {
        let deadline = self.give_up_at(task, timeout)?;
        let limit = usize::try_from(limit as i32)
            .ok()
            .filter(|&limit| limit > 0 && limit <= i32::MAX as usize / EPOLL_EVENT_BYTES)
            .ok_or(Errno::EINVAL)?;
        let instance = self.file(task, instance)?;
        let epoll = instance.object_as::<Epoll>().ok_or(Errno::EINVAL)?;
        let ready = epoll.take_ready(limit.min(MAX_EPOLL_EVENTS));
        if ready.is_empty() {
            let files = vec![(instance.clone(), PollEvents::IN)];
            return self
                .wait_until(task, files, deadline)
                .map_or(Ok(0), SyscallResult::Err);
        }
        let mut bytes = Vec::with_capacity(ready.len() * EPOLL_EVENT_BYTES);
        for event in &ready {
            bytes.extend_from_slice(&event.events.to_le_bytes());
            bytes.extend_from_slice(&event.data.to_le_bytes());
        }
        self.write(task, at, &bytes)?;
        Ok(ready.len() as u64)
    }

    pub(super) fn sys_eventfd2(&mut self, task: &Task, count: u64, flags: u64) -> SyscallResult {
        let flags = flags as u32;
        if flags & !(EFD_SEMAPHORE | O_CLOEXEC | O_NONBLOCK) != 0 {
            return Err(Errno::EINVAL.into());
        }
        let counter = EventCounter::new(count as u32 as u64, flags & EFD_SEMAPHORE != 0);
        self.open_object(task, Box::new(counter), b"anon_inode:[eventfd]", flags)
    }

    pub(super) fn sys_timerfd_create(
        &mut self,
        task: &Task,
        clock: u64,
        flags: u64,
    ) -> SyscallResult {
        let flags = flags as u32;
        if flags & !(O_CLOEXEC | O_NONBLOCK) != 0 {
            return Err(Errno::EINVAL.into());
        }
        let clock = match clock {
            CLOCK_REALTIME | CLOCK_REALTIME_ALARM => ClockKind::Realtime,
            CLOCK_MONOTONIC | CLOCK_BOOTTIME | CLOCK_BOOTTIME_ALARM => ClockKind::Monotonic,
            _ => return Err(Errno::EINVAL.into()),
        };
        let timer = self.timer_files.add(clock);
        self.open_object(task, Box::new(timer), b"anon_inode:[timerfd]", flags)
    }

    fn timer_file(&self, task: &Task, fd: u64) -> Result<Arc<Timer>, Errno> {
        let file = self.file(task, fd)?;
        let timer = file.object_as::<Arc<Timer>>().ok_or(Errno::EINVAL)?;
        Ok(timer.clone())
    }

    pub(super) fn sys_timerfd_settime(
        &mut self,
        task: &Task,
        fd: u64,
        flags: u64,
        new: u64,
        old: u64,
    ) -> SyscallResult {
        if flags & !(TFD_TIMER_ABSTIME | TFD_TIMER_CANCEL_ON_SET) != 0 {
            return Err(Errno::EINVAL.into());
        }
        let interval = self.read_timespec(task, new)?;
        let value = self.read_timespec(task, new.wrapping_add(ITIMERSPEC_VALUE))?;
        let timer = self.timer_file(task, fd)?;
        let expiry = if value == 0 {
            None
        } else if flags & TFD_TIMER_ABSTIME != 0 {
            Some((timer.clock, value))
        } else {
            // Setting the clock does not move what was relative.
            Some((ClockKind::Monotonic, self.now_ns().saturating_add(value)))
        };
        let before = timer.set(expiry, interval, |clock| self.host.now_ns(clock));
        self.fire_timer_files();
        if old != 0 {
            self.write_itimerspec(task, old, before)?;
        }
        Ok(0)
    }

    pub(super) fn sys_timerfd_gettime(&mut self, task: &Task, fd: u64, at: u64) -> SyscallResult {
        let timer = self.timer_file(task, fd)?;
        let now = timer.remaining(|clock| self.host.now_ns(clock));
        self.write_itimerspec(task, at, now)?;
        Ok(0)
    }

    fn write_itimerspec(
        &mut self,
        task: &Task,
        at: u64,
        (left, interval): (u64, u64),
    ) -> Result<(), Errno> {
        self.write_timespec(task, at, interval)?;
        self.write_timespec(task, at.wrapping_add(ITIMERSPEC_VALUE), left)
    }
}
