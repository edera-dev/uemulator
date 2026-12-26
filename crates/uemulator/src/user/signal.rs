//! Signals: what is pending where, sending, and what a task does with them when its turn comes.
//! The frame a handler runs on is `signal_frame.rs`, the system calls are `syscall/signal.rs`.
//!
//! Everything that is sent goes into its process's one queue, so sending needs no `&mut Task` and
//! works for the running task too. A task takes signals from the queue between two of its
//! instructions: at the start of its turn, after each system call and after a fault.

use super::UserExit;
use super::errno::Errno;
use super::exec::USER_ID;
use super::kernel::{FIRST_PROCESS, Kernel, R10, RAX, RDX, RSI, Turn};
use super::task::{Process, Resumed, Shared, Task, TaskId, shared};
use super::timer::Timers;
#[cfg(freestanding)]
use crate::prelude::*;

pub(crate) const SIGHUP: u8 = 1;
pub(crate) const SIGINT: u8 = 2;
pub(crate) const SIGQUIT: u8 = 3;
pub(crate) const SIGILL: u8 = 4;
pub(crate) const SIGTRAP: u8 = 5;
pub(crate) const SIGABRT: u8 = 6;
pub(crate) const SIGBUS: u8 = 7;
pub(crate) const SIGFPE: u8 = 8;
pub(crate) const SIGKILL: u8 = 9;
pub(crate) const SIGUSR1: u8 = 10;
pub(crate) const SIGSEGV: u8 = 11;
pub(crate) const SIGUSR2: u8 = 12;
pub(crate) const SIGPIPE: u8 = 13;
pub(crate) const SIGALRM: u8 = 14;
pub(crate) const SIGTERM: u8 = 15;
pub(crate) const SIGCHLD: u8 = 17;
pub(crate) const SIGCONT: u8 = 18;
pub(crate) const SIGSTOP: u8 = 19;
pub(crate) const SIGTSTP: u8 = 20;
pub(crate) const SIGTTIN: u8 = 21;
pub(crate) const SIGTTOU: u8 = 22;
pub(crate) const SIGURG: u8 = 23;
pub(crate) const SIGVTALRM: u8 = 26;
pub(crate) const SIGPROF: u8 = 27;
pub(crate) const SIGWINCH: u8 = 28;
pub(crate) const SIGSYS: u8 = 31;
/// The first real-time signal: from here on every one sent is delivered, in order.
const SIGRTMIN: u8 = 32;
pub(crate) const SIGNAL_COUNT: usize = 64;

pub(crate) const SIG_DFL: u64 = 0;
pub(crate) const SIG_IGN: u64 = 1;

pub(crate) const SA_NOCLDSTOP: u64 = 0x1;
pub(crate) const SA_NOCLDWAIT: u64 = 0x2;
pub(crate) const SA_SIGINFO: u64 = 0x4;
pub(crate) const SA_EXPOSE_TAGBITS: u64 = 0x800;
pub(crate) const SA_RESTORER: u64 = 0x0400_0000;
pub(crate) const SA_ONSTACK: u64 = 0x0800_0000;
pub(crate) const SA_RESTART: u64 = 0x1000_0000;
pub(crate) const SA_NODEFER: u64 = 0x4000_0000;
pub(crate) const SA_RESETHAND: u64 = 0x8000_0000;

/// `si_code`s.
pub(crate) const SI_USER: i32 = 0;
/// The kernel sent it without saying more.
pub(crate) const SI_KERNEL: i32 = 0x80;
pub(crate) const SI_TIMER: i32 = -2;
pub(crate) const SI_TKILL: i32 = -6;
pub(crate) const CLD_EXITED: i32 = 1;
pub(crate) const CLD_KILLED: i32 = 2;
pub(crate) const CLD_STOPPED: i32 = 5;
pub(crate) const CLD_CONTINUED: i32 = 6;

pub(crate) const SS_ONSTACK: u32 = 1;
pub(crate) const SS_DISABLE: u32 = 2;
pub(crate) const SS_AUTODISARM: u32 = 1 << 31;

/// The calls signals treat specially, whoever implements them (`syscall::number` has only those
/// that exist).
mod number {
    pub const WRITE: u64 = 1;
    pub const POLL: u64 = 7;
    pub const PWRITE64: u64 = 18;
    pub const WRITEV: u64 = 20;
    pub const SELECT: u64 = 23;
    pub const PAUSE: u64 = 34;
    pub const NANOSLEEP: u64 = 35;
    pub const SENDFILE: u64 = 40;
    pub const SENDTO: u64 = 44;
    pub const SENDMSG: u64 = 46;
    pub const WAIT4: u64 = 61;
    pub const RT_SIGTIMEDWAIT: u64 = 128;
    pub const RT_SIGSUSPEND: u64 = 130;
    pub const CLOCK_NANOSLEEP: u64 = 230;
    pub const EPOLL_WAIT: u64 = 232;
    pub const WAITID: u64 = 247;
    pub const PSELECT6: u64 = 270;
    pub const PPOLL: u64 = 271;
    pub const SPLICE: u64 = 275;
    pub const TEE: u64 = 276;
    pub const VMSPLICE: u64 = 278;
    pub const EPOLL_PWAIT: u64 = 281;
    pub const PWRITEV: u64 = 296;
    pub const SENDMMSG: u64 = 307;
    pub const PWRITEV2: u64 = 328;
    pub const EPOLL_PWAIT2: u64 = 441;
}

/// Signals one process may have queued, as RLIMIT_SIGPENDING.
const MAX_QUEUED: usize = 8192;

/// Bit `n - 1` is signal `n`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct SignalSet(pub u64);

impl SignalSet {
    pub const UNBLOCKABLE: SignalSet = SignalSet::of(&[SIGKILL, SIGSTOP]);
    const STOPPING: SignalSet = SignalSet::of(&[SIGSTOP, SIGTSTP, SIGTTIN, SIGTTOU]);
    const IGNORED_BY_DEFAULT: SignalSet = SignalSet::of(&[SIGCHLD, SIGCONT, SIGURG, SIGWINCH]);
    /// What instructions cause; taken before anything else, so that the frame of another
    /// signal's handler does not hide the instruction that failed.
    const SYNCHRONOUS: SignalSet =
        SignalSet::of(&[SIGSEGV, SIGBUS, SIGILL, SIGTRAP, SIGFPE, SIGSYS]);

    const fn of(numbers: &[u8]) -> SignalSet {
        let mut set = 0;
        let mut index = 0;
        while index < numbers.len() {
            set |= 1 << (numbers[index] - 1);
            index += 1;
        }
        SignalSet(set)
    }

    pub fn single(number: u8) -> SignalSet {
        SignalSet::of(&[number])
    }

    pub fn contains(self, number: u8) -> bool {
        self.intersects(SignalSet::single(number))
    }

    pub fn intersects(self, other: SignalSet) -> bool {
        self.0 & other.0 != 0
    }

    pub fn union(self, other: SignalSet) -> SignalSet {
        SignalSet(self.0 | other.0)
    }

    pub fn without(self, other: SignalSet) -> SignalSet {
        SignalSet(self.0 & !other.0)
    }

    fn lowest(self) -> Option<u8> {
        (self.0 != 0).then(|| self.0.trailing_zeros() as u8 + 1)
    }
}

/// One signal's disposition, as `rt_sigaction` reads and writes it.
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct SignalAction {
    pub handler: u64,
    pub flags: u64,
    pub restorer: u64,
    pub mask: SignalSet,
}

impl SignalAction {
    pub fn ignores(&self, number: u8) -> bool {
        self.handler == SIG_IGN
            || self.handler == SIG_DFL && SignalSet::IGNORED_BY_DEFAULT.contains(number)
    }
}

#[derive(Clone)]
pub(crate) struct SignalHandlers {
    pub actions: Vec<SignalAction>,
}

impl Default for SignalHandlers {
    fn default() -> Self {
        SignalHandlers {
            actions: vec![SignalAction::default(); SIGNAL_COUNT],
        }
    }
}

impl SignalHandlers {
    pub fn action(&self, number: u8) -> SignalAction {
        self.actions[number as usize - 1]
    }

    pub fn action_mut(&mut self, number: u8) -> &mut SignalAction {
        &mut self.actions[number as usize - 1]
    }

    /// What `execve` leaves: what was ignored still is.
    pub fn after_exec(&self) -> SignalHandlers {
        let keep = |action: &SignalAction| SignalAction {
            handler: if action.handler == SIG_IGN {
                SIG_IGN
            } else {
                SIG_DFL
            },
            ..Default::default()
        };
        SignalHandlers {
            actions: self.actions.iter().map(keep).collect(),
        }
    }
}

const INFO_BYTES: usize = 128;
/// Where the fields that depend on the signal start.
const INFO_FIELDS: usize = 16;

/// A `siginfo_t`, in its layout.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct SignalInfo {
    pub bytes: [u8; INFO_BYTES],
}

impl SignalInfo {
    fn with_fields(number: u8, code: i32, fields: &[&[u8]]) -> SignalInfo {
        let mut info = SignalInfo {
            bytes: [0; INFO_BYTES],
        };
        info.bytes[0] = number;
        info.bytes[8..12].copy_from_slice(&code.to_le_bytes());
        let mut at = INFO_FIELDS;
        for field in fields {
            info.bytes[at..at + field.len()].copy_from_slice(field);
            at += field.len();
        }
        info
    }

    /// From the kernel, with nothing to say.
    pub fn kernel(number: u8) -> SignalInfo {
        SignalInfo::with_fields(number, SI_KERNEL, &[])
    }

    /// `code` is `SI_USER` or `SI_TKILL`, `sender` a process.
    pub fn user(number: u8, code: i32, sender: TaskId) -> SignalInfo {
        SignalInfo::with_fields(
            number,
            code,
            &[&sender.to_le_bytes(), &USER_ID.to_le_bytes()],
        )
    }

    pub fn fault(number: u8, code: i32, address: u64) -> SignalInfo {
        SignalInfo::with_fields(number, code, &[&address.to_le_bytes()])
    }

    /// SIGCHLD. `status` is the exit status or the signal, by `code` (`CLD_*`).
    pub fn child(code: i32, child: TaskId, status: i32) -> SignalInfo {
        SignalInfo::with_fields(
            SIGCHLD,
            code,
            &[
                &child.to_le_bytes(),
                &USER_ID.to_le_bytes(),
                &status.to_le_bytes(),
            ],
        )
    }

    pub fn timer(number: u8, timer: i32, value: u64) -> SignalInfo {
        let no_overrun = 0i32;
        SignalInfo::with_fields(
            number,
            SI_TIMER,
            &[
                &timer.to_le_bytes(),
                &no_overrun.to_le_bytes(),
                &value.to_le_bytes(),
            ],
        )
    }

    pub fn number(&self) -> u8 {
        self.bytes[0]
    }

    pub fn code(&self) -> i32 {
        self.word(8) as i32
    }

    pub fn word(&self, at: usize) -> u32 {
        u32::from_le_bytes(self.bytes[at..at + 4].try_into().unwrap())
    }

    /// The id of the POSIX timer that sent it.
    pub fn timer_id(&self) -> Option<i32> {
        (self.code() == SI_TIMER).then(|| self.word(INFO_FIELDS) as i32)
    }

    pub fn set_overrun(&mut self, overrun: i32) {
        self.bytes[INFO_FIELDS + 4..INFO_FIELDS + 8].copy_from_slice(&overrun.to_le_bytes());
    }
}

struct QueuedSignal {
    /// `None`: for any task of the process.
    target: Option<TaskId>,
    info: SignalInfo,
}

/// What was sent to a process and not taken yet, oldest first.
#[derive(Default)]
pub(crate) struct PendingSignals {
    queue: Vec<QueuedSignal>,
}

impl PendingSignals {
    /// A standard signal that is already there is not added again. EAGAIN when the queue is full.
    fn push(&mut self, target: Option<TaskId>, info: SignalInfo) -> Result<(), Errno> {
        let number = info.number();
        let is_there =
            |queued: &QueuedSignal| queued.target == target && queued.info.number() == number;
        if number < SIGRTMIN && self.queue.iter().any(is_there) {
            return Ok(());
        }
        if self.queue.len() >= MAX_QUEUED {
            return Err(Errno::EAGAIN);
        }
        self.queue.push(QueuedSignal { target, info });
        Ok(())
    }

    pub fn is_empty(&self) -> bool {
        self.queue.is_empty()
    }

    /// Every signal pending for `task`, or for any of the process's with `None`.
    pub fn set(&self, task: Option<TaskId>) -> SignalSet {
        let mut set = SignalSet::default();
        for queued in &self.queue {
            if queued.target.is_none() || task.is_none() || queued.target == task {
                set = set.union(SignalSet::single(queued.info.number()));
            }
        }
        set
    }

    /// Takes the next of `wanted` for `task` (`None`: for any): its own before the process's, the
    /// lowest number first.
    pub fn take(&mut self, task: Option<TaskId>, wanted: SignalSet) -> Option<SignalInfo> {
        for private in [true, false] {
            let is_candidate = |queued: &QueuedSignal| {
                wanted.contains(queued.info.number())
                    && match queued.target {
                        Some(target) => private && task.is_none_or(|task| task == target),
                        None => !private,
                    }
            };
            let mut set = SignalSet::default();
            for queued in self.queue.iter().filter(|queued| is_candidate(queued)) {
                set = set.union(SignalSet::single(queued.info.number()));
            }
            let urgent = SignalSet(set.0 & SignalSet::SYNCHRONOUS.0);
            if let Some(number) = urgent.lowest().or(set.lowest()) {
                let index = self
                    .queue
                    .iter()
                    .position(|queued| is_candidate(queued) && queued.info.number() == number)?;
                return Some(self.queue.remove(index).info);
            }
        }
        None
    }

    pub fn discard(&mut self, signals: SignalSet) {
        self.queue
            .retain(|queued| !signals.contains(queued.info.number()));
    }

    /// Forgets what was for one task, which is gone.
    pub fn discard_task(&mut self, task: TaskId) {
        self.queue.retain(|queued| queued.target != Some(task));
    }

    pub fn has_timer(&self, timer: i32) -> bool {
        self.queue
            .iter()
            .any(|queued| queued.info.timer_id() == Some(timer))
    }
}

/// `sigaltstack`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct AlternateStack {
    pub base: u64,
    pub size: u64,
    /// `SS_AUTODISARM` and what `sigaltstack` was given, which `ucontext_t` shows.
    pub flags: u32,
}

impl AlternateStack {
    pub const NONE: AlternateStack = AlternateStack {
        base: 0,
        size: 0,
        flags: SS_DISABLE,
    };

    /// With `SS_AUTODISARM` a handler may leave the stack for good, so nobody is ever "on" it.
    pub fn is_on(&self, pointer: u64) -> bool {
        self.flags & SS_AUTODISARM == 0 && self.contains(pointer)
    }

    /// The top itself is on the stack: that is where an empty one points.
    pub fn contains(&self, pointer: u64) -> bool {
        pointer > self.base && pointer - self.base <= self.size
    }
}

/// The last exception of a task, which `sigcontext` reports.
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct Trap {
    pub number: u64,
    pub error_code: u64,
    /// CR2 of the last page fault.
    pub address: u64,
}

/// A task's signal state, besides `Task::blocked_signals`.
#[derive(Debug, Clone, Copy)]
pub(crate) struct TaskSignals {
    /// The mask to go back to when the system call that set another one ends (`rt_sigsuspend`,
    /// `ppoll`): see `Kernel::set_temporary_mask`.
    pub saved_mask: Option<SignalSet>,
    /// What `rt_sigtimedwait` sleeps for.
    pub awaited: SignalSet,
    pub alternate_stack: AlternateStack,
    pub trap: Trap,
    /// A system call that would sleep, but there is a signal: with its deadline.
    interrupted_call: Option<Option<u64>>,
}

impl Default for TaskSignals {
    /// What `execve` leaves, too.
    fn default() -> Self {
        TaskSignals {
            saved_mask: None,
            awaited: SignalSet::default(),
            alternate_stack: AlternateStack::NONE,
            trap: Trap::default(),
            interrupted_call: None,
        }
    }
}

impl TaskSignals {
    /// `sigaltstack` with the stack pointer at `pointer`.
    pub fn set_alternate_stack(
        &mut self,
        stack: AlternateStack,
        pointer: u64,
    ) -> Result<(), Errno> {
        const SMALLEST_STACK: u64 = 2048;
        if self.alternate_stack.is_on(pointer) {
            return Err(Errno::EPERM);
        }
        self.alternate_stack = match stack.flags & !SS_AUTODISARM {
            SS_DISABLE => AlternateStack {
                base: 0,
                size: 0,
                ..stack
            },
            0 | SS_ONSTACK if stack.size < SMALLEST_STACK => return Err(Errno::ENOMEM),
            0 | SS_ONSTACK => stack,
            _ => return Err(Errno::EINVAL),
        };
        Ok(())
    }

    /// For the child of a `clone`, which keeps the alternate stack unless it shares the memory
    /// without borrowing the parent's place (`CLONE_VM` without `CLONE_VFORK`).
    pub fn for_clone(&self, keep_alternate_stack: bool) -> TaskSignals {
        TaskSignals {
            alternate_stack: if keep_alternate_stack {
                self.alternate_stack
            } else {
                AlternateStack::NONE
            },
            ..Default::default()
        }
    }
}

/// What a parent has not waited for yet.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum StopReport {
    /// `WUNTRACED`, with the signal.
    Stopped(u8),
    /// `WCONTINUED`.
    Continued,
}

/// A process's signal state. A forked child starts with the default.
pub(crate) struct ProcessSignals {
    pub pending: Shared<PendingSignals>,
    pub timers: Timers,
    /// The signal that stopped it, while it is stopped.
    pub stopped: Option<u8>,
    /// For `wait4`, which takes it out unless WNOWAIT.
    pub stop_report: Option<StopReport>,
    /// The parent has yet to get the SIGCHLD about it running again.
    announce_continued: bool,
    /// Tasks that could run if it were not stopped.
    parked: Vec<TaskId>,
}

impl Default for ProcessSignals {
    fn default() -> Self {
        ProcessSignals {
            pending: shared(PendingSignals::default()),
            timers: Timers::default(),
            stopped: None,
            stop_report: None,
            announce_continued: false,
            parked: Vec::new(),
        }
    }
}

/// A signal the running instruction caused.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct FaultSignal {
    pub number: u8,
    /// `si_code`.
    pub code: i32,
    /// `si_addr`.
    pub address: u64,
}

/// A valid signal number.
pub(crate) fn signal_number(value: u64) -> Result<u8, Errno> {
    // The argument is an `int`.
    match value as u32 {
        number if (1..=SIGNAL_COUNT as u32).contains(&number) => Ok(number as u8),
        _ => Err(Errno::EINVAL),
    }
}

/// Calls that a handler ends with EINTR even if it has SA_RESTART, whether or not they have a
/// deadline (signal(7)).
fn is_never_restarted(call: u64) -> bool {
    matches!(
        call,
        number::PAUSE
            | number::RT_SIGSUSPEND
            | number::RT_SIGTIMEDWAIT
            | number::NANOSLEEP
            | number::CLOCK_NANOSLEEP
            | number::POLL
            | number::PPOLL
            | number::SELECT
            | number::PSELECT6
            | number::EPOLL_WAIT
            | number::EPOLL_PWAIT
            | number::EPOLL_PWAIT2
    )
}

impl Kernel {
    /// Sends to a process: any of its tasks that does not block the signal takes it.
    pub fn send_to_process(&mut self, process: TaskId, info: SignalInfo) -> Result<(), Errno> {
        self.post(process, None, info)
    }

    /// Sends to one task.
    pub fn send_to_task(
        &mut self,
        process: TaskId,
        task: TaskId,
        info: SignalInfo,
    ) -> Result<(), Errno> {
        self.post(process, Some(task), info)
    }

    /// Sends to every process of a group. ESRCH if there is none.
    pub fn send_to_group(&mut self, group: TaskId, info: SignalInfo) -> Result<(), Errno> {
        let is_member =
            |(&id, process): (&TaskId, &Process)| (process.group == group).then_some(id);
        let members: Vec<TaskId> = self.processes.iter().filter_map(is_member).collect();
        if members.is_empty() {
            return Err(Errno::ESRCH);
        }
        for process in members {
            self.post(process, None, info)?;
        }
        Ok(())
    }

    fn post(&mut self, id: TaskId, target: Option<TaskId>, info: SignalInfo) -> Result<(), Errno> {
        let number = info.number();
        let process = self.processes.get_mut(&id).ok_or(Errno::ESRCH)?;
        let pending = process.signals.pending.clone();
        // Stopping and continuing cancel each other when they are sent, blocked or not.
        if SignalSet::STOPPING.contains(number) {
            pending.lock().unwrap().discard(SignalSet::single(SIGCONT));
        } else if number == SIGCONT {
            pending.lock().unwrap().discard(SignalSet::STOPPING);
            self.continue_process(id, true);
        } else if number == SIGKILL {
            self.continue_process(id, false);
        }
        let candidates = match (target, self.processes.get(&id)) {
            (Some(task), _) => vec![task],
            (None, Some(process)) => process.tasks.clone(),
            (None, None) => return Err(Errno::ESRCH),
        };
        // Dropped now, it cannot end a sleep. The running task is not in `tasks`; it drops the
        // signal itself, right after the call that sent it.
        let is_dropped = candidates
            .first()
            .and_then(|task| self.tasks.get(task))
            .is_some_and(|task| {
                !task.blocked_signals.contains(number)
                    && !task.signals.awaited.contains(number)
                    && task
                        .signal_handlers
                        .lock()
                        .unwrap()
                        .action(number)
                        .ignores(number)
            });
        if is_dropped {
            return Ok(());
        }
        let queued = pending.lock().unwrap().push(target, info);
        if queued.is_err() && info.code() < 0 && info.code() != SI_TKILL {
            // Only `sigqueue` promises to deliver every one.
            return queued;
        }
        let takes = |task: &&Task| {
            task.signals.awaited.contains(number) || !task.blocked_signals.contains(number)
        };
        let taker = candidates
            .iter()
            .filter_map(|task| self.tasks.get(task))
            .find(takes)
            .map(|task| (task.id, task.signals.awaited.contains(number)));
        if let Some((task, is_awaited)) = taker {
            // Does nothing to one that is not asleep: it looks before it runs.
            self.resume(
                task,
                if is_awaited {
                    Resumed::Woken
                } else {
                    Resumed::Signal
                },
            );
        }
        Ok(())
    }

    /// Lets a stopped process run. `report`: as SIGCONT does, and not SIGKILL.
    fn continue_process(&mut self, id: TaskId, report: bool) {
        let Some(process) = self.processes.get_mut(&id) else {
            return;
        };
        if process.signals.stopped.take().is_none() {
            return;
        }
        for task in core::mem::take(&mut process.signals.parked) {
            self.ready.push_back(task);
        }
        process.signals.stop_report = None;
        if !report {
            return;
        }
        process.signals.stop_report = Some(StopReport::Continued);
        process.signals.announce_continued = true;
        // One of its tasks has to run to tell the parent.
        for task in process.tasks.clone() {
            self.resume(task, Resumed::Signal);
        }
    }

    fn stop_process(&mut self, id: TaskId, number: u8) {
        if let Some(process) = self.processes.get_mut(&id) {
            process.signals.stopped = Some(number);
            process.signals.stop_report = Some(StopReport::Stopped(number));
            process.signals.announce_continued = false;
            self.tell_parent(id, CLD_STOPPED, number);
        }
    }

    /// SIGCHLD about a process that stopped or runs again, and whoever waits for that.
    fn tell_parent(&mut self, child: TaskId, code: i32, status: u8) {
        let Some(process) = self.processes.get(&child) else {
            return;
        };
        let parent = process.parent;
        let Some(process) = self.processes.get(&parent) else {
            return;
        };
        let waiting: Vec<TaskId> = process
            .tasks
            .iter()
            .copied()
            .filter(|task| {
                self.tasks.get(task).is_some_and(|task| {
                    matches!(task.context.gpr[RAX], number::WAIT4 | number::WAITID)
                })
            })
            .collect();
        let wants_no_signal = process
            .tasks
            .first()
            .and_then(|task| self.tasks.get(task))
            .is_some_and(|task| {
                let handlers = task.signal_handlers.lock().unwrap();
                handlers.action(SIGCHLD).flags & SA_NOCLDSTOP != 0
            });
        for task in waiting {
            self.wake(task);
        }
        if !wants_no_signal {
            let info = SignalInfo::child(code, child, status as i32);
            // The queue has room for a standard signal or has it already.
            let _ = self.send_to_process(parent, info);
        }
    }

    /// Whether the task just taken from the ready queue must not run. It comes back when its
    /// process is continued.
    pub fn park_if_stopped(&mut self, id: TaskId) -> bool {
        let Some(task) = self.tasks.get(&id) else {
            return false;
        };
        match self.processes.get_mut(&task.process) {
            Some(process) if process.signals.stopped.is_some() => {
                process.signals.parked.push(id);
                true
            }
            _ => false,
        }
    }

    /// The whole program is stopped: stops the emulator too, so the shell that started it sees
    /// that, and goes on when the shell continues it.
    pub fn stop_with_host(&mut self) {
        let stopped = |process: &Process| process.signals.stopped;
        let is_stopped = self
            .processes
            .values()
            .all(|process| process.tasks.is_empty() || stopped(process).is_some());
        let signal = self.processes.get(&FIRST_PROCESS).and_then(stopped);
        if let Some(signal) = signal
            && is_stopped
            && self.host.stop(signal)
        {
            let _ = self.send_to_group_of_terminal(SignalInfo::kernel(SIGCONT));
        }
    }

    fn send_to_group_of_terminal(&mut self, info: SignalInfo) -> Result<(), Errno> {
        self.send_to_group(self.foreground_group, info)
            .or_else(|_| self.send_to_process(FIRST_PROCESS, info))
    }

    /// Passes on what the host's signals say, and what timers have run out.
    pub fn raise_due_signals(&mut self) {
        while let Some(number) = self.host.take_signal() {
            if signal_number(number as u64).is_err() {
                continue;
            }
            let info = SignalInfo::kernel(number);
            // The terminal's go to the group in its foreground, as the host's did.
            let _ = if matches!(number, SIGINT | SIGQUIT | SIGTSTP | SIGWINCH | SIGCONT) {
                self.send_to_group_of_terminal(info)
            } else {
                self.send_to_process(FIRST_PROCESS, info)
            };
        }
        self.expire_timers();
    }

    fn has_attention(&self, task: &Task) -> bool {
        let Some(process) = self.processes.get(&task.process) else {
            return false;
        };
        let pending = process.signals.pending.lock().unwrap();
        !pending.is_empty()
            && pending
                .set(Some(task.id))
                .intersects(SignalSet(!task.blocked_signals.0))
            || process.signals.announce_continued
    }

    /// Runs the system call with another signal mask until it returns or a handler has been set
    /// up, which returns to the old one. Calling it again when the call is restarted is right.
    pub fn set_temporary_mask(&mut self, task: &mut Task, mask: SignalSet) {
        let before = task.blocked_signals;
        task.signals.saved_mask.get_or_insert(before);
        task.blocked_signals = mask.without(SignalSet::UNBLOCKABLE);
    }

    /// Whether a system call that has to sleep must not, because a signal ends it. The next
    /// `take_signals` decides how.
    pub fn interrupts_sleep(&mut self, task: &mut Task, deadline_ns: Option<u64>) -> bool {
        let interrupts = self.has_attention(task);
        if interrupts {
            task.signals.interrupted_call = Some(deadline_ns);
        }
        interrupts
    }

    /// Acts on every signal the running task has and does not block. `None`: it goes on, maybe
    /// in a handler.
    pub fn take_signals(&mut self, task: &mut Task) -> Option<Turn> {
        while self.has_attention(task) {
            let process = self.processes.get_mut(&task.process)?;
            if core::mem::take(&mut process.signals.announce_continued) {
                self.tell_parent(task.process, CLD_CONTINUED, SIGCONT);
                continue;
            }
            let deliverable = SignalSet(!task.blocked_signals.0);
            let mut pending = process.signals.pending.lock().unwrap();
            let taken = pending
                .take(Some(task.id), SignalSet::single(SIGKILL))
                .or_else(|| pending.take(Some(task.id), deliverable));
            drop(pending);
            let Some(mut info) = taken else {
                break;
            };
            self.note_timer_delivery(task.process, &mut info);
            if let Some(turn) = self.act_on_signal(task, &info) {
                return Some(turn);
            }
        }
        // No handler ran: the call starts over, and still knows its deadline.
        task.signals.interrupted_call = None;
        None
    }

    fn act_on_signal(&mut self, task: &mut Task, info: &SignalInfo) -> Option<Turn> {
        let number = info.number();
        let action = {
            let mut handlers = task.signal_handlers.lock().unwrap();
            let action = handlers.action(number);
            if action.handler > SIG_IGN && action.flags & SA_RESETHAND != 0 {
                handlers.action_mut(number).handler = SIG_DFL;
            }
            action
        };
        if action.ignores(number) {
            return None;
        }
        if action.handler == SIG_DFL {
            if SignalSet::STOPPING.contains(number) {
                self.stop_process(task.process, number);
                return Some(Turn::Preempted);
            }
            self.host.log(&format!(
                "process {} ends by signal {number} (code {}, address {:#x}) at {:#x}",
                task.process,
                info.code(),
                info.word(INFO_FIELDS) as u64 | (info.word(INFO_FIELDS + 4) as u64) << 32,
                self.memory.cpu.rip,
            ));
            self.exit_process(task, UserExit::Signaled(number));
            return Some(Turn::Exited);
        }
        if let Some(deadline_ns) = task.signals.interrupted_call.take() {
            self.end_interrupted_call(task, deadline_ns, action.flags & SA_RESTART != 0);
        }
        if self.push_signal_frame(task, &action, info).is_err() {
            self.unblock_forced(task, SIGSEGV, number == SIGSEGV);
            return self.act_on_signal(task, &SignalInfo::kernel(SIGSEGV));
        }
        task.blocked_signals = task.blocked_signals.union(action.mask);
        if action.flags & SA_NODEFER == 0 {
            task.blocked_signals = task.blocked_signals.union(SignalSet::single(number));
        }
        None
    }

    /// A handler is about to run in the middle of a system call that sleeps: what the call returns
    /// after it. A call that starts over is left with `rip` on it.
    fn end_interrupted_call(&mut self, task: &mut Task, deadline_ns: Option<u64>, restart: bool) {
        task.sleep_deadline_ns = None;
        let gpr = &self.memory.cpu.gpr;
        let call = gpr[RAX];
        // The deadline is gone with the call, so what has one cannot start over.
        if restart && deadline_ns.is_none() && !is_never_restarted(call) {
            return;
        }
        const TIMER_ABSTIME: u64 = 1;
        let rest = match call {
            number::NANOSLEEP => gpr[RSI],
            number::CLOCK_NANOSLEEP if gpr[RSI] & TIMER_ABSTIME == 0 => gpr[R10],
            _ => 0,
        };
        let mut errno = Errno::EINTR;
        if rest != 0
            && let Some(deadline_ns) = deadline_ns
        {
            let left = deadline_ns.saturating_sub(self.now_ns());
            if let Err(error) = self.write_timespec(task, rest, left) {
                errno = error;
            }
        }
        self.return_from_call(errno.as_return_value());
    }

    /// Makes a signal one that the running task cannot refuse: blocked or ignored, it ends the
    /// process. `fatal`: it always does.
    fn unblock_forced(&mut self, task: &mut Task, number: u8, fatal: bool) {
        let mut handlers = task.signal_handlers.lock().unwrap();
        let action = handlers.action_mut(number);
        if fatal || task.blocked_signals.contains(number) || action.handler == SIG_IGN {
            action.handler = SIG_DFL;
        }
        drop(handlers);
        task.blocked_signals = task.blocked_signals.without(SignalSet::single(number));
    }

    /// The running instruction failed.
    pub fn raise_fault(&mut self, task: &mut Task, signal: FaultSignal) -> Option<Turn> {
        let info = if signal.code == SI_KERNEL {
            SignalInfo::kernel(signal.number)
        } else {
            SignalInfo::fault(signal.number, signal.code, signal.address)
        };
        self.unblock_forced(task, signal.number, false);
        self.act_on_signal(task, &info)
            .or_else(|| self.take_signals(task))
    }

    /// A system call found the program's state unusable (`rt_sigreturn` of a bad frame): SIGSEGV
    /// when it returns.
    pub fn force_segmentation_fault(&mut self, task: &mut Task) {
        self.unblock_forced(task, SIGSEGV, false);
        let _ = self.send_to_task(task.process, task.id, SignalInfo::kernel(SIGSEGV));
    }

    /// SIGPIPE for a write that found nobody reading, unless it said MSG_NOSIGNAL.
    pub fn raise_broken_pipe(&mut self, task: &Task, call: u64) {
        const MSG_NOSIGNAL: u64 = 0x4000;
        let gpr = &self.memory.cpu.gpr;
        let flags = match call {
            number::WRITE
            | number::WRITEV
            | number::PWRITE64
            | number::PWRITEV
            | number::PWRITEV2
            | number::SENDFILE
            | number::SPLICE
            | number::TEE
            | number::VMSPLICE => 0,
            number::SENDTO | number::SENDMMSG => gpr[R10],
            number::SENDMSG => gpr[RDX],
            _ => return,
        };
        if flags & MSG_NOSIGNAL == 0 {
            let info = SignalInfo::user(SIGPIPE, SI_USER, task.process);
            let _ = self.send_to_task(task.process, task.id, info);
        }
    }
}
