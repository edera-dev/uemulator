//! Tasks (threads) and the processes they make up.

use super::UserExit;
use core::sync::atomic::AtomicBool;

use super::address_space::AddressSpace;
use super::context::Context;
use super::credentials::Credentials;
use super::file::{FileTable, OpenFile};
use super::futex::FutexSleep;
use super::host::PollEvents;
use super::signal::{ProcessSignals, SignalHandlers, SignalSet, TaskSignals};
#[cfg(freestanding)]
use crate::prelude::*;
use crate::sync::{Arc, Mutex};

pub(crate) type TaskId = u32;

/// What `clone` may share between tasks.
pub(crate) type Shared<T> = Arc<Mutex<T>>;

pub(crate) fn shared<T>(value: T) -> Shared<T> {
    Arc::new(Mutex::new(value))
}

#[derive(Clone)]
pub(crate) struct Filesystem {
    pub working_directory: Vec<u8>,
    pub umask: u16,
}

/// Why a task sleeps in a system call. When any of it comes true the call is executed again from
/// the start (`rip` still points at it) with `Task::resumed` saying which; it must not have had
/// effects yet. It may also run again for no reason: `Kernel::wake` says only that something changed.
#[derive(Clone, Default)]
pub(crate) struct Wait {
    pub files: Vec<(Arc<OpenFile>, PollEvents)>,
    /// `Kernel::now_ns` at which to give up.
    pub deadline_ns: Option<u64>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Resumed {
    /// One of `Wait::files` may be ready.
    File,
    /// `Wait::deadline_ns` passed.
    Deadline,
    /// Another task called `Kernel::wake`.
    Woken,
    /// There is a signal. The call may still find what it waits for; if it sleeps again, the
    /// signal ends it (`Kernel::interrupts_sleep`).
    Signal,
}

/// `clone` copies one of these and changes what is the child's own, so a field added here is
/// inherited unless `Kernel::create_task` says otherwise.
#[derive(Clone)]
pub(crate) struct Task {
    pub id: TaskId,
    /// The process, which is the id of its first task.
    pub process: TaskId,
    /// Its registers, valid while it does not run.
    pub context: Context,
    pub address_space: Shared<AddressSpace>,
    pub files: Shared<FileTable>,
    pub filesystem: Shared<Filesystem>,
    pub signal_handlers: Shared<SignalHandlers>,
    pub blocked_signals: SignalSet,
    pub signals: TaskSignals,
    /// Set while it sleeps.
    pub wait: Option<Wait>,
    /// Set when the system call about to run slept before; `None` the first time.
    pub resumed: Option<Resumed>,
    /// The deadline of a sleeping call, kept over its restarts.
    pub sleep_deadline_ns: Option<u64>,
    /// What a sleeping call has moved already, bytes or messages, kept over its restarts. If a
    /// signal ends the call, this is its result unless it is 0, which makes it EINTR.
    pub transferred: u64,
    /// The end of a FIFO whose `open` sleeps until the other one is opened.
    pub opened_fifo: Option<Arc<OpenFile>>,
    /// Where to write 0 and wake a futex when it exits (`CLONE_CHILD_CLEARTID`).
    pub clear_child_tid: u64,
    /// `comm`, at most `MAX_NAME` bytes.
    pub name: Vec<u8>,
    pub credentials: Credentials,
    pub usage: Usage,
    /// It sleeps in `wait4` or `waitid`, or did: `Kernel::child_changed` wakes it.
    pub awaits_child: bool,
    /// The child its `vfork` made, until that child has let it go. The sleep of such a call cannot
    /// be ended by a signal: the child is using its stack.
    pub vfork_child: Option<TaskId>,
    /// The task that sleeps until this one runs another program or exits.
    pub vfork_parent: Option<TaskId>,
    /// Set from the moment a futex call sleeps until it returns.
    pub futex: Option<FutexSleep>,
    /// The program's list of robust futexes it holds (`struct robust_list_head`), or 0.
    pub robust_list: u64,
    pub scheduling: Scheduling,
    /// PR_SET_PDEATHSIG.
    pub parent_death_signal: u8,
}

/// Longest `comm`, without its terminating zero.
pub(crate) const MAX_NAME: usize = 15;

pub(crate) fn task_name(path: &[u8]) -> Vec<u8> {
    let name = super::kernel::file_name(path);
    name[..name.len().min(MAX_NAME)].to_vec()
}

/// Kept for the program to read back; every task gets its turn whatever it says.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct Scheduling {
    pub policy: u32,
    /// Of the real-time policies.
    pub priority: u32,
    pub nice: i32,
}

/// What `getrusage` counts.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct Usage {
    /// Time on the vCPU, system calls included.
    pub cpu_ns: u64,
    pub page_faults: u64,
    /// Turns that ended asleep.
    pub voluntary_switches: u64,
    /// Turns that ended because the time was up.
    pub involuntary_switches: u64,
}

impl core::ops::AddAssign for Usage {
    fn add_assign(&mut self, other: Usage) {
        self.cpu_ns += other.cpu_ns;
        self.page_faults += other.page_faults;
        self.voluntary_switches += other.voluntary_switches;
        self.involuntary_switches += other.involuntary_switches;
    }
}

/// What a parent's `wait4` can hear of a child.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum ChildChange {
    Ended(UserExit),
    /// By this signal.
    Stopped(u8),
    Continued,
}

pub(crate) struct Process {
    /// `INIT` or another id that is not in `Kernel::processes`: nobody waits for it.
    pub parent: TaskId,
    /// The parent's thread that made it, for `__WNOTHREAD`.
    pub creator: TaskId,
    pub group: TaskId,
    pub session: TaskId,
    /// Living tasks. Empty: a zombie, and `exit` is set.
    pub tasks: Vec<TaskId>,
    pub name: Vec<u8>,
    pub executable: Vec<u8>,
    pub signals: ProcessSignals,
    /// `argv`, each with its terminating zero, as in `/proc/PID/cmdline`.
    pub command_line: Vec<u8>,
    /// The same as every task's.
    pub signal_handlers: Shared<SignalHandlers>,
    /// What the parent is sent when it ends; 0 for nothing.
    pub exit_signal: u8,
    pub exit: Option<UserExit>,
    /// The same for PID file descriptors, which outlive this structure.
    pub has_ended: Arc<AtomicBool>,
    /// How the first task ended, while others live on: it decides the process's status.
    pub leader_exit: Option<UserExit>,
    /// Set while it is stopped, with the signal that did it.
    pub stopped: Option<u8>,
    /// A stop or a continuation the parent has not waited for yet.
    pub unreported: Option<ChildChange>,
    /// Tasks that would have a turn if it were not stopped.
    pub held: Vec<TaskId>,
    /// Of the tasks that are gone.
    pub usage: Usage,
    /// Of the children that were waited for.
    pub children_usage: Usage,
    /// The real user of the last task alive.
    pub user: u32,
    /// After `execve` the parent may not change its group any more.
    pub has_executed: bool,
    /// Its orphaned descendants become its children (`PR_SET_CHILD_SUBREAPER`).
    pub child_subreaper: bool,
    pub limits: Limits,
    pub is_dumpable: bool,
    /// `membarrier` commands it registered for.
    pub registered_barriers: u32,
}

impl Process {
    pub fn new(id: TaskId, parent: TaskId, signal_handlers: Shared<SignalHandlers>) -> Process {
        Process {
            parent,
            creator: parent,
            group: id,
            session: id,
            tasks: vec![id],
            signals: ProcessSignals::default(),
            name: Vec::new(),
            executable: Vec::new(),
            command_line: Vec::new(),
            signal_handlers,
            exit_signal: 0,
            exit: None,
            has_ended: Arc::default(),
            leader_exit: None,
            stopped: None,
            unreported: None,
            held: Vec::new(),
            usage: Usage::default(),
            children_usage: Usage::default(),
            user: 0,
            has_executed: false,
            child_subreaper: false,
            limits: Limits::default(),
            is_dumpable: true,
            registered_barriers: 0,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Limit {
    pub soft: u64,
    pub hard: u64,
}

pub(crate) const LIMIT_COUNT: usize = 16;
pub(crate) const RLIMIT_DATA: usize = 2;
pub(crate) const RLIMIT_STACK: usize = 3;
pub(crate) const RLIMIT_CORE: usize = 4;
pub(crate) const RLIMIT_NOFILE: usize = 7;
pub(crate) const RLIMIT_AS: usize = 9;
pub(crate) const UNLIMITED: u64 = u64::MAX;

/// By `RLIMIT_*`. They are kept and inherited. TODO(files): RLIMIT_NOFILE should bound
/// `FileTable`; until then its hard limit is what the table holds.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Limits(pub [Limit; LIMIT_COUNT]);

impl Default for Limits {
    fn default() -> Self {
        let limit = |soft, hard| Limit { soft, hard };
        let mut limits = [limit(UNLIMITED, UNLIMITED); LIMIT_COUNT];
        limits[RLIMIT_STACK].soft = super::address_space::DEFAULT_STACK_LIMIT;
        limits[RLIMIT_CORE].soft = 0;
        let descriptors = super::file::MAX_DESCRIPTORS as u64;
        limits[RLIMIT_NOFILE] = limit(descriptors, descriptors);
        Limits(limits)
    }
}
