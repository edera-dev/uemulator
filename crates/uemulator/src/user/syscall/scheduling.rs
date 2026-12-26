//! Processors, priorities, resource limits and what has been used.

use super::SyscallResult;
use super::process::usage_bytes;
use crate::user::credentials::CAP_SYS_RESOURCE;
use crate::user::errno::Errno;
use crate::user::exec::CLOCK_TICKS_PER_SECOND;
use crate::user::file::MOST_DESCRIPTORS;
use crate::user::kernel::Kernel;
use crate::user::memory::PAGE_BYTES;
use crate::user::task::{
    LIMIT_COUNT, Limit, RLIMIT_AS, RLIMIT_DATA, RLIMIT_NOFILE, RLIMIT_STACK, Scheduling, Task,
    TaskId, Usage,
};

const NS_PER_SECOND: u64 = 1_000_000_000;
const NS_PER_TICK: u64 = NS_PER_SECOND / CLOCK_TICKS_PER_SECOND;
/// Programs get affinity masks in units of these.
const MASK_WORD_BYTES: u64 = 8;
/// There is one vCPU.
const PROCESSORS: u64 = 1;

const RUSAGE_SELF: i32 = 0;
const RUSAGE_CHILDREN: i32 = -1;
const RUSAGE_THREAD: i32 = 1;

const SCHED_OTHER: u32 = 0;
const SCHED_FIFO: u32 = 1;
const SCHED_RR: u32 = 2;
const SCHED_BATCH: u32 = 3;
const SCHED_IDLE: u32 = 5;
const SCHED_DEADLINE: u32 = 6;
const SCHED_RESET_ON_FORK: u32 = 0x4000_0000;
const REAL_TIME_PRIORITIES: core::ops::RangeInclusive<u32> = 1..=99;
/// Linux's default `sched_rr_timeslice_ms`, in nanoseconds.
const ROUND_ROBIN_NS: u64 = 100_000_000;

const PRIO_PROCESS: u64 = 0;
const PRIO_PGRP: u64 = 1;
const PRIO_USER: u64 = 2;
const NICE_LOWEST: i32 = -20;
const NICE_HIGHEST: i32 = 19;
/// `getpriority` returns this minus the nice value, so that it is never an error number.
const NICE_BASE: i32 = 20;

const MEMBARRIER_QUERY: u32 = 0;
const MEMBARRIER_GLOBAL: u32 = 1 << 0;
const MEMBARRIER_GLOBAL_EXPEDITED: u32 = 1 << 1;
const MEMBARRIER_REGISTER_GLOBAL_EXPEDITED: u32 = 1 << 2;
const MEMBARRIER_PRIVATE_EXPEDITED: u32 = 1 << 3;
const MEMBARRIER_REGISTER_PRIVATE_EXPEDITED: u32 = 1 << 4;
const MEMBARRIER_PRIVATE_EXPEDITED_SYNC_CORE: u32 = 1 << 5;
const MEMBARRIER_REGISTER_PRIVATE_EXPEDITED_SYNC_CORE: u32 = 1 << 6;
const MEMBARRIER_COMMANDS: u32 = (1 << 7) - 1;

const SYSINFO_BYTES: usize = 112;

impl Kernel {
    /// The running task's usage up to now.
    pub fn task_usage(&self, task: &Task) -> Usage {
        let mut usage = task.usage;
        usage.cpu_ns += self.now_ns().saturating_sub(self.turn_started_ns);
        usage
    }

    /// The same for its whole process.
    pub fn process_usage(&self, task: &Task) -> Usage {
        let mut usage = self.task_usage(task);
        if let Some(process) = self.processes.get(&task.process) {
            usage += process.usage;
            for other in process.tasks.iter().filter_map(|id| self.tasks.get(id)) {
                usage += other.usage;
            }
        }
        usage
    }

    fn children_usage(&self, task: &Task) -> Usage {
        self.processes
            .get(&task.process)
            .map_or(Usage::default(), |process| process.children_usage)
    }

    pub(super) fn sys_getrusage(&mut self, task: &Task, who: u64, at: u64) -> SyscallResult {
        let usage = match who as i32 {
            RUSAGE_SELF => self.process_usage(task),
            RUSAGE_CHILDREN => self.children_usage(task),
            RUSAGE_THREAD => self.task_usage(task),
            _ => return Err(Errno::EINVAL.into()),
        };
        self.write(task, at, &usage_bytes(&usage))?;
        Ok(0)
    }

    pub(super) fn sys_times(&mut self, task: &Task, at: u64) -> SyscallResult {
        if at != 0 {
            let own = self.process_usage(task).cpu_ns / NS_PER_TICK;
            let children = self.children_usage(task).cpu_ns / NS_PER_TICK;
            let mut bytes = [0; 32];
            bytes[..8].copy_from_slice(&own.to_le_bytes());
            bytes[16..24].copy_from_slice(&children.to_le_bytes());
            self.write(task, at, &bytes)?;
        }
        Ok(self.now_ns() / NS_PER_TICK)
    }

    pub(super) fn sys_getrlimit(&mut self, task: &Task, resource: u64, at: u64) -> SyscallResult {
        self.sys_prlimit64(task, 0, resource, 0, at)
    }

    pub(super) fn sys_setrlimit(&mut self, task: &Task, resource: u64, at: u64) -> SyscallResult {
        if at == 0 {
            return Err(Errno::EFAULT.into());
        }
        self.sys_prlimit64(task, 0, resource, at, 0)
    }

    pub(super) fn sys_prlimit64(
        &mut self,
        task: &Task,
        process: u64,
        resource: u64,
        new: u64,
        old: u64,
    ) -> SyscallResult {
        let resource = resource as u32 as usize;
        if resource >= LIMIT_COUNT {
            return Err(Errno::EINVAL.into());
        }
        let id = match process as TaskId {
            0 => task.process,
            id if id == task.id => task.process,
            id => match self.tasks.get(&id) {
                Some(other) => other.process,
                None => return Err(Errno::ESRCH.into()),
            },
        };
        let wanted = if new != 0 {
            Some(Limit {
                soft: self.read_u64(task, new)?,
                hard: self.read_u64(task, new.wrapping_add(8))?,
            })
        } else {
            None
        };
        let process = self.processes.get_mut(&id).ok_or(Errno::ESRCH)?;
        let limit = &mut process.limits.0[resource];
        let before = *limit;
        if let Some(wanted) = wanted {
            if wanted.soft > wanted.hard {
                return Err(Errno::EINVAL.into());
            }
            if wanted.hard > before.hard && !task.credentials.is_capable(CAP_SYS_RESOURCE)
                || resource == RLIMIT_NOFILE && wanted.hard > MOST_DESCRIPTORS
            {
                return Err(Errno::EPERM.into());
            }
            *limit = wanted;
            let tasks = process.tasks.iter().filter_map(|id| self.tasks.get(id));
            let own = (id == task.process).then_some(task);
            // The running task is not in `tasks`.
            for member in own.into_iter().chain(tasks.map(|task| &**task)) {
                let limits = &mut member.address_space.lock().unwrap().limits;
                match resource {
                    RLIMIT_DATA => limits.data = wanted.soft,
                    RLIMIT_STACK => limits.stack = wanted.soft,
                    RLIMIT_NOFILE => {
                        member.files.lock().unwrap().limit = wanted.soft as u32;
                    }
                    RLIMIT_AS => limits.address_space = wanted.soft,
                    _ => {}
                }
            }
        }
        if old != 0 {
            self.write(task, old, &before.soft.to_le_bytes())?;
            self.write(task, old.wrapping_add(8), &before.hard.to_le_bytes())?;
        }
        Ok(0)
    }

    pub(super) fn sys_sysinfo(&mut self, task: &Task, at: u64) -> SyscallResult {
        let (free, total) = self.memory.free_and_total_pages();
        let processes = self.processes.values();
        let tasks: usize = processes.map(|process| process.tasks.len()).sum();
        let mut bytes = [0; SYSINFO_BYTES];
        let mut put = |at: usize, value: &[u8]| bytes[at..at + value.len()].copy_from_slice(value);
        put(0, &(self.now_ns() / NS_PER_SECOND).to_le_bytes());
        put(32, &(total * PAGE_BYTES).to_le_bytes());
        put(40, &(free * PAGE_BYTES).to_le_bytes());
        put(80, &(tasks as u16).to_le_bytes());
        // The unit of the sizes, in bytes.
        put(104, &1u32.to_le_bytes());
        self.write(task, at, &bytes)?;
        Ok(0)
    }

    pub(super) fn sys_sched_yield(&mut self) -> SyscallResult {
        self.yield_requested = true;
        Ok(0)
    }

    pub(super) fn sys_getcpu(&mut self, task: &Task, processor: u64, node: u64) -> SyscallResult {
        for at in [processor, node] {
            if at != 0 {
                self.write(task, at, &0u32.to_le_bytes())?;
            }
        }
        Ok(0)
    }

    /// The settings of a task by its id, 0 being the caller.
    fn scheduling_of<'a>(
        &'a mut self,
        task: &'a mut Task,
        id: u64,
    ) -> Result<&'a mut Scheduling, Errno> {
        match id as i32 {
            ..0 => Err(Errno::EINVAL),
            0 => Ok(&mut task.scheduling),
            id if id as TaskId == task.id => Ok(&mut task.scheduling),
            id => match self.tasks.get_mut(&(id as TaskId)) {
                Some(other) => Ok(&mut other.scheduling),
                None => Err(Errno::ESRCH),
            },
        }
    }

    pub(super) fn sys_sched_getaffinity(
        &mut self,
        task: &mut Task,
        id: u64,
        size: u64,
        at: u64,
    ) -> SyscallResult {
        let size = size as u32 as u64;
        if size == 0 || !size.is_multiple_of(MASK_WORD_BYTES) {
            return Err(Errno::EINVAL.into());
        }
        self.scheduling_of(task, id).map_err(|_| Errno::ESRCH)?;
        self.write(task, at, &((1 << PROCESSORS) - 1u64).to_le_bytes())?;
        Ok(MASK_WORD_BYTES)
    }

    pub(super) fn sys_sched_setaffinity(
        &mut self,
        task: &mut Task,
        id: u64,
        size: u64,
        at: u64,
    ) -> SyscallResult {
        let mut word = [0; MASK_WORD_BYTES as usize];
        let size = (size as u32 as usize).min(word.len());
        self.read(task, at, &mut word[..size])?;
        self.scheduling_of(task, id).map_err(|_| Errno::ESRCH)?;
        if u64::from_le_bytes(word) & ((1 << PROCESSORS) - 1) == 0 {
            return Err(Errno::EINVAL.into());
        }
        Ok(0)
    }

    pub(super) fn sys_sched_getscheduler(&mut self, task: &mut Task, id: u64) -> SyscallResult {
        Ok(self.scheduling_of(task, id)?.policy as u64)
    }

    pub(super) fn sys_sched_getparam(
        &mut self,
        task: &mut Task,
        id: u64,
        at: u64,
    ) -> SyscallResult {
        let priority = self.scheduling_of(task, id)?.priority;
        self.write(task, at, &priority.to_le_bytes())?;
        Ok(0)
    }

    /// Policies and priorities are kept for whoever asks; tasks take turns whatever they say.
    /// `policy` is `None` to keep it.
    pub(super) fn sys_sched_setscheduler(
        &mut self,
        task: &mut Task,
        id: u64,
        policy: Option<u64>,
        at: u64,
    ) -> SyscallResult {
        if (id as i32) < 0 || policy.is_some_and(|policy| (policy as i32) < 0) || at == 0 {
            return Err(Errno::EINVAL.into());
        }
        let priority = self.read_u32(task, at)?;
        let scheduling = self.scheduling_of(task, id)?;
        let policy = policy.map_or(scheduling.policy, |policy| policy as u32);
        let is_valid = match policy & !SCHED_RESET_ON_FORK {
            SCHED_OTHER | SCHED_BATCH | SCHED_IDLE => priority == 0,
            SCHED_FIFO | SCHED_RR => REAL_TIME_PRIORITIES.contains(&priority),
            _ => false,
        };
        if !is_valid {
            return Err(Errno::EINVAL.into());
        }
        scheduling.policy = policy;
        scheduling.priority = priority;
        Ok(0)
    }

    pub(super) fn sys_sched_priority_limit(&mut self, policy: u64, highest: bool) -> SyscallResult {
        match policy as u32 {
            SCHED_FIFO | SCHED_RR if highest => Ok(*REAL_TIME_PRIORITIES.end() as u64),
            SCHED_FIFO | SCHED_RR => Ok(*REAL_TIME_PRIORITIES.start() as u64),
            SCHED_OTHER | SCHED_BATCH | SCHED_IDLE | SCHED_DEADLINE => Ok(0),
            _ => Err(Errno::EINVAL.into()),
        }
    }

    pub(super) fn sys_sched_rr_get_interval(
        &mut self,
        task: &mut Task,
        id: u64,
        at: u64,
    ) -> SyscallResult {
        let ns = match self.scheduling_of(task, id)?.policy {
            SCHED_FIFO => 0,
            _ => ROUND_ROBIN_NS,
        };
        self.write_timespec(task, at, ns)?;
        Ok(0)
    }

    /// The nice values that `getpriority` and `setpriority` are about.
    fn for_nice_values(
        &mut self,
        task: &mut Task,
        which: u64,
        who: u64,
        mut visit: impl FnMut(&mut i32),
    ) -> Result<(), Errno> {
        let who = who as u32;
        let own_group = self.group_of(task);
        let processes = &self.processes;
        let is_meant = |other: &Task, own: &Task| match which {
            PRIO_PROCESS => other.id == if who == 0 { own.id } else { who },
            PRIO_PGRP => processes
                .get(&other.process)
                .is_some_and(|process| process.group == if who == 0 { own_group } else { who }),
            _ => {
                let user = if who == 0 {
                    own.credentials.user.real
                } else {
                    who
                };
                other.credentials.user.real == user
            }
        };
        if !matches!(which, PRIO_PROCESS | PRIO_PGRP | PRIO_USER) {
            return Err(Errno::EINVAL);
        }
        let mut found = false;
        for other in self.tasks.values_mut() {
            if is_meant(other, task) {
                visit(&mut other.scheduling.nice);
                found = true;
            }
        }
        if is_meant(task, task) {
            visit(&mut task.scheduling.nice);
            found = true;
        }
        if found { Ok(()) } else { Err(Errno::ESRCH) }
    }

    pub(super) fn sys_getpriority(
        &mut self,
        task: &mut Task,
        which: u64,
        who: u64,
    ) -> SyscallResult {
        let mut best = NICE_HIGHEST;
        self.for_nice_values(task, which, who, |nice| best = best.min(*nice))?;
        Ok((NICE_BASE - best) as u64)
    }

    pub(super) fn sys_setpriority(
        &mut self,
        task: &mut Task,
        which: u64,
        who: u64,
        value: u64,
    ) -> SyscallResult {
        let value = (value as i32).clamp(NICE_LOWEST, NICE_HIGHEST);
        let may_raise = task.credentials.may_raise_priority();
        let mut refused = false;
        self.for_nice_values(task, which, who, |nice| {
            if value < *nice && !may_raise {
                refused = true;
            } else {
                *nice = value;
            }
        })?;
        if refused {
            return Err(Errno::EACCES.into());
        }
        Ok(0)
    }

    /// One vCPU sees its own accesses in order, and a change of task is a barrier for the host,
    /// so there is only the bookkeeping to do.
    pub(super) fn sys_membarrier(
        &mut self,
        task: &Task,
        command: u64,
        flags: u64,
    ) -> SyscallResult {
        let command = command as u32;
        if flags as u32 != 0 {
            return Err(Errno::EINVAL.into());
        }
        let process = self.processes.get_mut(&task.process).ok_or(Errno::ESRCH)?;
        let needed = match command {
            MEMBARRIER_QUERY => return Ok(MEMBARRIER_COMMANDS as u64),
            MEMBARRIER_GLOBAL | MEMBARRIER_GLOBAL_EXPEDITED => 0,
            MEMBARRIER_REGISTER_GLOBAL_EXPEDITED
            | MEMBARRIER_REGISTER_PRIVATE_EXPEDITED
            | MEMBARRIER_REGISTER_PRIVATE_EXPEDITED_SYNC_CORE => {
                process.registered_barriers |= command;
                0
            }
            MEMBARRIER_PRIVATE_EXPEDITED => MEMBARRIER_REGISTER_PRIVATE_EXPEDITED,
            MEMBARRIER_PRIVATE_EXPEDITED_SYNC_CORE => {
                MEMBARRIER_REGISTER_PRIVATE_EXPEDITED_SYNC_CORE
            }
            _ => return Err(Errno::EINVAL.into()),
        };
        if process.registered_barriers & needed != needed {
            return Err(Errno::EPERM.into());
        }
        Ok(0)
    }
}
