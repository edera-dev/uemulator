//! Tasks (threads) and the processes they make up.

use super::address_space::AddressSpace;
use super::context::Context;
use super::file::{FileTable, OpenFile};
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
/// effects yet.
#[derive(Default)]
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
    /// Where to write 0 and wake a futex when it exits (`CLONE_CHILD_CLEARTID`).
    pub clear_child_tid: u64,
    /// Time it has run, up to its last turn.
    pub cpu_ns: u64,
}

pub(crate) struct Process {
    pub parent: TaskId,
    pub group: TaskId,
    pub session: TaskId,
    /// Living tasks.
    pub tasks: Vec<TaskId>,
    pub name: Vec<u8>,
    pub executable: Vec<u8>,
    pub signals: ProcessSignals,
    /// Time its tasks have run, up to the last turn.
    pub cpu_ns: u64,
}
