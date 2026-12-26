//! The hosted kernel: tasks, and the loop that runs them in turn on one vCPU.

use alloc::collections::{BTreeMap, BTreeSet, VecDeque};
use core::time::Duration;

use super::address_space::{Access, AccessFault, USER_END};
use super::context::{Context, SYSCALL_INSTRUCTION};
use super::credentials::Credentials;
use super::errno::Errno;
use super::event_files::TimerFiles;
use super::exec::{ProgramRequest, absolute};
use super::file::{FileTable, O_RDWR, OpenFile};
use super::futex::FutexTable;
use super::host::{ClockKind, PollEvents, UserHost};
use super::lock::LockTable;
use super::memory::Memory;
use super::pipe::PipeRegistry;
use super::process::{FIRST_PROCESS, INIT};
use super::signal::{
    FaultSignal, SI_KERNEL, SIG_IGN, SIGBUS, SIGFPE, SIGILL, SIGKILL, SIGNAL_COUNT, SIGSEGV,
    SIGTRAP, SignalHandlers, SignalSet, TaskSignals, Trap,
};
use super::socket::SocketRegistry;
use super::syscall::{self, SyscallEnd};
use super::task::{
    Filesystem, Limit, Process, RLIMIT_NOFILE, Resumed, Scheduling, Task, TaskId, Usage, Wait,
    shared, task_name,
};
use super::terminal::{TerminalControl, Terminals};
use super::vfs::Caller;
use super::wait_queue::Notified;
use super::{UserConfig, UserExit};
use crate::cpu::flags::TF;
use crate::cpu::{Cpu, Exception};
#[cfg(freestanding)]
use crate::prelude::*;
use crate::ram::{GuestRam, flat_bytes};
use crate::{Error, JitMode};

/// Instructions a task runs before the next one gets its turn.
const QUANTUM_INSTRUCTIONS: u64 = 200_000;
/// How often the host is asked about the files that sleeping tasks wait for, while others run: each
/// file costs it a system call.
const HOST_POLL_INTERVAL_NS: u64 = Duration::from_millis(1).as_nanos() as u64;
/// Longest sleep on the host with nothing to wake for, so a lost wake-up is a delay and not a hang.
const LONGEST_SLEEP_NS: u64 = Duration::from_secs(1).as_nanos() as u64;

pub(super) const RAX: usize = 0;
pub(super) const RCX: usize = 1;
pub(super) const RDX: usize = 2;
pub(super) const RSI: usize = 6;
pub(super) const RDI: usize = 7;
pub(super) const R8: usize = 8;
pub(super) const R9: usize = 9;
pub(super) const R10: usize = 10;
pub(super) const R11: usize = 11;

const VECTOR_DIVIDE: u8 = 0;
const VECTOR_DEBUG: u8 = 1;
const VECTOR_BREAKPOINT: u8 = 3;
const VECTOR_OVERFLOW: u8 = 4;
const VECTOR_INVALID_OPCODE: u8 = 6;
const VECTOR_STACK: u8 = 12;
const VECTOR_GENERAL_PROTECTION: u8 = 13;
const VECTOR_PAGE_FAULT: u8 = 14;
const VECTOR_X87: u8 = 16;
const VECTOR_ALIGNMENT: u8 = 17;
const VECTOR_SIMD: u8 = 19;
const PAGE_FAULT_PROTECTION: u32 = 1 << 0;
const PAGE_FAULT_WRITE: u32 = 1 << 1;
const PAGE_FAULT_FETCH: u32 = 1 << 4;

const SEGV_MAPERR: i32 = 1;
const SEGV_ACCERR: i32 = 2;
const BUS_ADRALN: i32 = 1;
const BUS_ADRERR: i32 = 2;
const ILL_ILLOPN: i32 = 2;
const TRAP_BRKPT: i32 = 1;
const TRAP_TRACE: i32 = 2;
const FPE_INTDIV: i32 = 1;
/// By the exception bits of the x87 status word and MXCSR, which are the same six; the first that
/// applies, as in Linux's `fpu__exception_code`. A denormal operand counts as an underflow.
const FPE_CODES: [(u16, i32); 5] = [
    (1 << 0, 7),
    (1 << 2, 3),
    (1 << 3, 4),
    ((1 << 4) | (1 << 1), 5),
    (1 << 5, 6),
];
/// MXCSR's masks are this far above its flags.
const MXCSR_MASK_SHIFT: u32 = 7;

fn fpe_code(exceptions: u16) -> i32 {
    FPE_CODES
        .iter()
        .find(|(bits, _)| exceptions & bits != 0)
        .map_or(SI_KERNEL, |&(_, code)| code)
}

/// How a task's turn ended.
pub(crate) enum Turn {
    /// Its time is up; it goes to the back of the queue.
    Preempted,
    Blocked(Wait),
    Exited,
}

pub(crate) struct Kernel {
    pub memory: Memory,
    pub host: Box<dyn UserHost>,
    /// Every task but the running one, which its handler holds.
    pub tasks: BTreeMap<TaskId, Box<Task>>,
    /// Zombies included.
    pub processes: BTreeMap<TaskId, Process>,
    pub sockets: SocketRegistry,
    /// Tasks that can run, next first. Some may be gone.
    pub(super) ready: VecDeque<TaskId>,
    /// `Wait::deadline_ns` of every sleeping task that has one.
    timers: BTreeSet<(u64, TaskId)>,
    /// Sleeping tasks with files that do not say when they change (`FileObject::notifies`).
    file_waiters: BTreeSet<TaskId>,
    next_host_poll_ns: u64,
    /// When the running task's turn began.
    pub turn_started_ns: u64,
    /// The running task gives up the rest of its turn when its system call is done.
    pub yield_requested: bool,
    pub next_id: TaskId,
    /// Ids have come round, so one may be in use.
    pub ids_wrapped: bool,
    pub futexes: FutexTable,
    /// Tasks a watched object has changed for since the last look.
    pub notified: Notified,
    pub pipes: PipeRegistry,
    pub timer_files: TimerFiles,
    pub terminals: Terminals,
    /// Set when the first process has ended.
    pub exit: Option<UserExit>,
    /// Whose system call runs, for the paths that depend on it (`/proc/self`).
    pub caller: Caller,
    pub locks: LockTable,
}

impl Kernel {
    pub fn new(config: UserConfig) -> Result<Self, Error> {
        let ram = GuestRam::zeroed(flat_bytes((config.memory_mib as u64) << 20) as usize)
            .ok_or_else(|| Error::BadConfig("not enough host memory".into()))?;
        let mut cpu = Box::new(Cpu::new(
            ram,
            Default::default(),
            Default::default(),
            Default::default(),
            None,
            Default::default(),
        ));
        cpu.enter_hosted_user_mode();
        if config.jit != JitMode::Off {
            cpu.jit = crate::jit::Jit::with_code_memory(true, None).map(Box::new);
            if cpu.jit.is_none() && config.jit == JitMode::On {
                return Err(Error::JitUnavailable);
            }
        }
        if let Some(jit) = &mut cpu.jit {
            jit.interpret_first(config.cold_runs);
            cpu.shrink_decode_cache();
        }
        let mut kernel = Kernel {
            memory: Memory::new(cpu),
            host: config.host,
            tasks: BTreeMap::new(),
            processes: BTreeMap::new(),
            sockets: SocketRegistry::default(),
            notified: Default::default(),
            pipes: Default::default(),
            timer_files: Default::default(),
            terminals: Default::default(),
            ready: VecDeque::new(),
            timers: BTreeSet::new(),
            file_waiters: BTreeSet::new(),
            next_host_poll_ns: 0,
            turn_started_ns: 0,
            yield_requested: false,
            next_id: FIRST_PROCESS + 1,
            ids_wrapped: false,
            futexes: FutexTable::default(),
            exit: None,
            caller: Caller::default(),
            locks: LockTable::default(),
        };
        let credentials = Credentials::new(kernel.host.identity());
        let image = kernel
            .load_program(&ProgramRequest {
                path: &absolute(&config.working_directory, &config.path),
                given_path: &config.path,
                arguments: &config.arguments,
                environment: &config.environment,
                working_directory: &config.working_directory,
                credentials: &credentials,
            })
            .map_err(|errno| {
                let path = String::from_utf8_lossy(&config.path).into_owned();
                Error::BadConfig(format!("cannot run {path}: error {}", errno.0))
            })?;
        let mut files = FileTable::new(config.descriptor_limits.0);
        for number in 0..3 {
            if let Some(stream) = kernel.host.standard_stream(number) {
                let path = stream.path().unwrap_or_default();
                if stream.terminal().is_some() {
                    kernel.terminals.host = TerminalControl {
                        session: Some(FIRST_PROCESS),
                        foreground: FIRST_PROCESS,
                    };
                }
                files.replace(
                    number,
                    OpenFile::new(Box::new(stream), &path, O_RDWR),
                    false,
                );
            }
        }
        let mut signal_handlers = SignalHandlers::default();
        let ignored = SignalSet(kernel.host.ignored_signals());
        for number in 1..=SIGNAL_COUNT as u8 {
            if ignored.contains(number) {
                signal_handlers.action_mut(number).handler = SIG_IGN;
            }
        }
        let name = task_name(&config.path);
        let signal_handlers = shared(signal_handlers);
        let mut process = Process::new(FIRST_PROCESS, INIT, signal_handlers.clone());
        process.name = name.clone();
        process.executable = image.executable;
        process.command_line = image.command_line;
        process.user = credentials.user.real;
        let (soft, hard) = config.descriptor_limits;
        process.limits.0[RLIMIT_NOFILE] = Limit {
            soft: soft.into(),
            hard: hard.into(),
        };
        kernel.processes.insert(FIRST_PROCESS, process);
        let task = Task {
            id: FIRST_PROCESS,
            process: FIRST_PROCESS,
            context: image.context,
            address_space: shared(image.address_space),
            files: shared(files),
            filesystem: shared(Filesystem {
                working_directory: config.working_directory,
                umask: config.umask,
            }),
            signal_handlers,
            blocked_signals: SignalSet::default(),
            signals: TaskSignals::default(),
            wait: None,
            resumed: None,
            sleep_deadline_ns: None,
            transferred: 0,
            opened_fifo: None,
            clear_child_tid: 0,
            name,
            credentials,
            usage: Usage::default(),
            awaits_child: false,
            vfork_child: None,
            vfork_parent: None,
            futex: None,
            robust_list: 0,
            scheduling: Scheduling::default(),
            parent_death_signal: 0,
        };
        kernel.tasks.insert(FIRST_PROCESS, Box::new(task));
        kernel.make_ready(FIRST_PROCESS);
        Ok(kernel)
    }

    pub fn now_ns(&self) -> u64 {
        self.host.now_ns(ClockKind::Monotonic)
    }

    pub fn make_ready(&mut self, task: TaskId) {
        self.ready.push_back(task);
    }

    /// Ends a task's sleep. Its system call runs again with `Resumed::Woken`.
    pub fn wake(&mut self, task: TaskId) {
        self.resume(task, Resumed::Woken);
    }

    pub(super) fn resume(&mut self, id: TaskId, resumed: Resumed) {
        if let Some(task) = self.tasks.get_mut(&id)
            && let Some(wait) = task.wait.take()
        {
            task.resumed = Some(resumed);
            self.forget_wait(id, &wait);
            self.make_ready(id);
        }
    }

    fn forget_wait(&mut self, id: TaskId, wait: &Wait) {
        if let Some(deadline) = wait.deadline_ns {
            self.timers.remove(&(deadline, id));
        }
        if !wait.files.is_empty() {
            self.file_waiters.remove(&id);
        }
    }

    /// Takes a task that does not run out of the scheduler for good.
    pub fn remove_task(&mut self, id: TaskId) -> Option<Box<Task>> {
        let mut task = self.tasks.remove(&id)?;
        if let Some(wait) = task.wait.take() {
            self.forget_wait(id, &wait);
        }
        self.leave_futex(&mut task);
        Some(task)
    }

    pub(super) fn put_to_sleep(&mut self, mut task: Box<Task>, wait: Wait) {
        if let Some(deadline) = wait.deadline_ns {
            self.timers.insert((deadline, task.id));
        }
        if wait.files.iter().any(|(file, _)| !file.object.notifies()) {
            self.file_waiters.insert(task.id);
        }
        task.wait = Some(wait);
        self.tasks.insert(task.id, task);
    }

    pub fn run(&mut self) -> UserExit {
        loop {
            if let Some(exit) = self.exit.clone() {
                self.memory.write_back_everything();
                return exit;
            }
            self.raise_due_signals();
            let Some(id) = self.ready.pop_front() else {
                self.sleep();
                continue;
            };
            // Killed while it waited for its turn.
            let Some(mut task) = self.tasks.remove(&id) else {
                continue;
            };
            if let Some(process) = self.processes.get_mut(&task.process)
                && process.stopped.is_some()
            {
                process.held.push(id);
                self.tasks.insert(id, task);
                continue;
            }
            let root = task.address_space.lock().unwrap().root;
            self.memory.cpu.switch_page_tables(root);
            task.context.load(&mut self.memory.cpu);
            self.turn_started_ns = self.now_ns();
            let turn = self.take_turn(&mut task);
            // `execve` in a thread changes the id.
            let id = task.id;
            match turn {
                Turn::Preempted => {
                    task.context = Context::save(&self.memory.cpu);
                    self.charge_time(&mut task);
                    task.usage.involuntary_switches += 1;
                    self.tasks.insert(id, task);
                    self.make_ready(id);
                }
                Turn::Blocked(wait) => {
                    task.context = Context::save(&self.memory.cpu);
                    self.charge_time(&mut task);
                    task.usage.voluntary_switches += 1;
                    self.watch(id, &wait);
                    self.put_to_sleep(task, wait);
                }
                Turn::Exited => {
                    self.release_memory(&task);
                    // Its descriptors and locks end with it.
                    drop(task);
                }
            }
            self.wake_lock_waiters();
            self.resume_sleepers(false);
        }
    }

    /// Adds the running task's time since the last call to its usage.
    pub fn charge_time(&mut self, task: &mut Task) {
        let now = self.now_ns();
        task.usage.cpu_ns += now.saturating_sub(self.turn_started_ns);
        self.turn_started_ns = now;
    }

    /// Resumes the tasks whose wait is over. Files of the host are looked at only every
    /// `HOST_POLL_INTERVAL_NS` unless `poll_host`. Returns whether there were any.
    pub(super) fn resume_sleepers(&mut self, poll_host: bool) -> bool {
        self.fire_timer_files();
        let mut any = self.resume_notified();
        if self.timers.is_empty() && self.file_waiters.is_empty() {
            return any;
        }
        let now = self.now_ns();
        let poll_host = poll_host || now >= self.next_host_poll_ns;
        if poll_host {
            self.next_host_poll_ns = now + HOST_POLL_INTERVAL_NS;
        }
        let is_looked_at = |file: &OpenFile| {
            !file.object.notifies() && (poll_host || file.object.host_token().is_none())
        };
        let is_over = |id: &&TaskId| {
            let wait = self.tasks.get(id).and_then(|task| task.wait.as_ref());
            wait.is_some_and(|wait| has_ready_file(wait, is_looked_at))
        };
        let with_file: Vec<TaskId> = self.file_waiters.iter().filter(is_over).copied().collect();
        any |= !with_file.is_empty();
        for id in with_file {
            self.resume(id, Resumed::File);
        }
        while let Some(&(deadline, id)) = self.timers.first()
            && deadline <= now
        {
            self.timers.pop_first();
            self.resume(id, Resumed::Deadline);
            any = true;
        }
        any
    }

    /// The same for the tasks that a watched file has told of a change.
    fn resume_notified(&mut self) -> bool {
        let mut notified = core::mem::take(&mut *self.notified.lock().unwrap());
        notified.sort_unstable();
        notified.dedup();
        let mut any = false;
        for id in notified {
            let Some(wait) = self.tasks.get(&id).and_then(|task| task.wait.clone()) else {
                continue;
            };
            if has_ready_file(&wait, |_| true) {
                self.resume(id, Resumed::File);
                any = true;
            } else {
                // The file told it once and forgot it.
                self.watch_again(id);
                // A Unix socket becomes the host's, which does not tell, when it connects there.
                if wait.files.iter().any(|(file, _)| !file.object.notifies()) {
                    self.file_waiters.insert(id);
                }
            }
        }
        any
    }

    /// Nothing can run: waits on the host for a file or a deadline.
    fn sleep(&mut self) {
        if self.resume_sleepers(true) {
            return;
        }
        self.stop_with_host();
        if !self.ready.is_empty() {
            return;
        }
        let mut requests = Vec::new();
        for id in &self.file_waiters {
            let wait = self.tasks.get(id).and_then(|task| task.wait.as_ref());
            for (file, events) in wait.iter().flat_map(|wait| &wait.files) {
                file.object.host_requests(*events, &mut requests);
            }
        }
        let deadline = self.timers.first().map(|&(at, _)| at);
        let deadline = deadline
            .into_iter()
            .chain(self.next_timer_ns())
            .chain(self.next_timer_file_ns())
            .min();
        let timeout = deadline.map_or(LONGEST_SLEEP_NS, |at| {
            at.saturating_sub(self.now_ns()).min(LONGEST_SLEEP_NS)
        });
        self.host.wait(&requests, Some(timeout));
    }

    fn take_turn(&mut self, task: &mut Task) -> Turn {
        // A call that was woken runs before the signals: it may have what it slept for.
        if task.resumed.is_none()
            && let Some(turn) = self.take_signals(task)
        {
            return turn;
        }
        let others_wait = !self.ready.is_empty();
        let cpu = &mut self.memory.cpu;
        cpu.begin_quantum(QUANTUM_INSTRUCTIONS, others_wait);
        loop {
            let ended = match self.memory.cpu.run_quantum() {
                Ok(()) => return Turn::Preempted,
                Err(Exception::HostedSystemCall) => self.system_call(task),
                Err(Exception::Fault {
                    vector,
                    error_code,
                    software,
                }) => {
                    task.usage.page_faults += (vector == VECTOR_PAGE_FAULT) as u64;
                    self.fault(task, vector, error_code, software)
                }
                Err(other) => {
                    self.host.log(&format!("the vCPU stopped: {other:?}"));
                    let signal = FaultSignal {
                        number: SIGKILL,
                        code: SI_KERNEL,
                        address: 0,
                    };
                    self.raise_fault(task, signal)
                }
            };
            if let Some(turn) = ended {
                return turn;
            }
        }
    }

    /// `rip` is on the instruction until the call is done, so one that has to sleep is restarted by
    /// leaving `rip` alone. `None`: the task goes on.
    fn system_call(&mut self, task: &mut Task) -> Option<Turn> {
        self.fire_timer_files();
        let gpr = &self.memory.cpu.gpr;
        let number = gpr[RAX];
        let arguments = [gpr[RDI], gpr[RSI], gpr[RDX], gpr[R10], gpr[R8], gpr[R9]];
        self.caller.update(task);
        let result = syscall::dispatch(self, task, number, arguments);
        let value = match result {
            Ok(value) => value,
            Err(SyscallEnd::Error(errno)) => {
                if errno == Errno::EPIPE {
                    self.raise_broken_pipe(task, number);
                }
                errno.as_return_value()
            }
            Err(SyscallEnd::Sleep(wait)) => {
                task.resumed = None;
                if self.interrupts_sleep(task, wait.deadline_ns) {
                    return self.take_signals(task);
                }
                return Some(Turn::Blocked(wait));
            }
            Err(SyscallEnd::ContextReplaced) => {
                task.resumed = None;
                return self.take_signals(task);
            }
            Err(SyscallEnd::Exited) => return Some(Turn::Exited),
        };
        self.send_terminal_signals();
        task.resumed = None;
        task.sleep_deadline_ns = None;
        task.transferred = 0;
        task.opened_fifo = None;
        if let Some(mask) = task.signals.saved_mask.take() {
            task.blocked_signals = mask;
        }
        self.return_from_call(value);
        let yields = core::mem::take(&mut self.yield_requested);
        self.take_signals(task)
            .or(yields.then_some(Turn::Preempted))
    }

    /// Moves on from the `syscall` instruction at `rip`.
    pub(super) fn return_from_call(&mut self, value: u64) {
        let flags = self.memory.cpu.eflags_full();
        let cpu = &mut self.memory.cpu;
        cpu.rip += SYSCALL_INSTRUCTION.len() as u64;
        cpu.gpr[RAX] = value;
        cpu.gpr[RCX] = cpu.rip;
        cpu.gpr[R11] = flags;
    }

    /// `None`: the task goes on, maybe in a signal handler.
    fn fault(
        &mut self,
        task: &mut Task,
        vector: u8,
        error_code: Option<u32>,
        software: bool,
    ) -> Option<Turn> {
        let mut trap = Trap {
            number: vector as u64,
            error_code: error_code.unwrap_or(0) as u64,
            address: task.signals.trap.address,
        };
        if vector == VECTOR_PAGE_FAULT {
            trap.address = self.memory.cpu.cr2;
            if trap.address >= USER_END {
                trap.error_code |= PAGE_FAULT_PROTECTION as u64;
            }
        } else if software && !matches!(vector, VECTOR_BREAKPOINT | VECTOR_OVERFLOW) {
            // `int n` through a gate that programs may not use, or that does not exist: a #GP
            // of the instruction, which `rip` has passed. TODO: `int 0x80`, i386's calls.
            const IDT_ERROR_CODE: u64 = 2;
            const INT_N_BYTES: u64 = 2;
            self.memory.cpu.rip = self.memory.cpu.rip.wrapping_sub(INT_N_BYTES);
            trap.number = VECTOR_GENERAL_PROTECTION as u64;
            trap.error_code = vector as u64 * 8 + IDT_ERROR_CODE;
        }
        let signal = self.resolve_fault(task, trap)?;
        task.signals.trap = trap;
        self.raise_fault(task, signal)
    }

    /// `None`: nothing was wrong, or no longer is.
    fn resolve_fault(&mut self, task: &Task, trap: Trap) -> Option<FaultSignal> {
        let cpu = &self.memory.cpu;
        let rip = cpu.rip;
        let signal = |number, code, address| {
            Some(FaultSignal {
                number,
                code,
                address,
            })
        };
        match trap.number as u8 {
            VECTOR_PAGE_FAULT => {
                let error_code = trap.error_code as u32;
                let access = if error_code & PAGE_FAULT_FETCH != 0 {
                    Access::Execute
                } else if error_code & PAGE_FAULT_WRITE != 0 {
                    Access::Write
                } else {
                    Access::Read
                };
                let address = trap.address;
                let mut space = task.address_space.lock().unwrap();
                match space.touch(&mut self.memory, address, access) {
                    Ok(_) => None,
                    Err(AccessFault::Unmapped) => signal(SIGSEGV, SEGV_MAPERR, address),
                    Err(AccessFault::Forbidden) => signal(SIGSEGV, SEGV_ACCERR, address),
                    Err(AccessFault::Bus) => signal(SIGBUS, BUS_ADRERR, address),
                    Err(AccessFault::OutOfMemory) => signal(SIGKILL, SI_KERNEL, 0),
                }
            }
            VECTOR_INVALID_OPCODE => signal(SIGILL, ILL_ILLOPN, rip),
            VECTOR_DIVIDE => signal(SIGFPE, FPE_INTDIV, rip),
            VECTOR_X87 => signal(SIGFPE, fpe_code(cpu.fsw & !cpu.fcw), rip),
            VECTOR_SIMD => {
                let unmasked = !(cpu.mxcsr >> MXCSR_MASK_SHIFT) & cpu.mxcsr;
                signal(SIGFPE, fpe_code(unmasked as u16), rip)
            }
            VECTOR_BREAKPOINT => signal(SIGTRAP, SI_KERNEL, 0),
            VECTOR_DEBUG => {
                let code = if cpu.eflags & TF != 0 {
                    TRAP_TRACE
                } else {
                    TRAP_BRKPT
                };
                signal(SIGTRAP, code, rip)
            }
            VECTOR_ALIGNMENT => signal(SIGBUS, BUS_ADRALN, 0),
            // An address through `rsp` or `rbp` that is not canonical.
            VECTOR_STACK => signal(SIGBUS, SI_KERNEL, 0),
            _ => signal(SIGSEGV, SI_KERNEL, 0),
        }
    }

    pub fn read(&mut self, task: &Task, address: u64, buffer: &mut [u8]) -> Result<(), Errno> {
        let mut space = task.address_space.lock().unwrap();
        space.read(&mut self.memory, address, buffer)
    }

    pub fn write(&mut self, task: &Task, address: u64, bytes: &[u8]) -> Result<(), Errno> {
        let mut space = task.address_space.lock().unwrap();
        space.write(&mut self.memory, address, bytes)
    }

    pub fn read_u64(&mut self, task: &Task, address: u64) -> Result<u64, Errno> {
        let mut bytes = [0; 8];
        self.read(task, address, &mut bytes)?;
        Ok(u64::from_le_bytes(bytes))
    }

    pub fn read_u32(&mut self, task: &Task, address: u64) -> Result<u32, Errno> {
        let mut bytes = [0; 4];
        self.read(task, address, &mut bytes)?;
        Ok(u32::from_le_bytes(bytes))
    }

    /// The zero-terminated string at `address`, without its zero; ENAMETOOLONG past `limit` bytes.
    pub fn read_string(
        &mut self,
        task: &Task,
        address: u64,
        limit: usize,
    ) -> Result<Vec<u8>, Errno> {
        const CHUNK: usize = 64;
        let mut text = Vec::new();
        while text.len() <= limit {
            let at = address
                .checked_add(text.len() as u64)
                .ok_or(Errno::EFAULT)?;
            // Up to the next multiple of the chunk, so nothing past the string's page is touched.
            let mut chunk = [0; CHUNK];
            let length = CHUNK - (at as usize % CHUNK);
            self.read(task, at, &mut chunk[..length])?;
            match chunk[..length].iter().position(|&byte| byte == 0) {
                Some(end) => {
                    text.extend_from_slice(&chunk[..end]);
                    return if text.len() <= limit {
                        Ok(text)
                    } else {
                        Err(Errno::ENAMETOOLONG)
                    };
                }
                None => text.extend_from_slice(&chunk[..length]),
            }
        }
        Err(Errno::ENAMETOOLONG)
    }
}

fn has_ready_file(wait: &Wait, is_looked_at: impl Fn(&OpenFile) -> bool) -> bool {
    wait.files.iter().any(|(file, events)| {
        let always = PollEvents::ERR | PollEvents::HUP;
        is_looked_at(file) && file.object.poll().intersects(*events | always)
    })
}

pub(crate) fn file_name(path: &[u8]) -> &[u8] {
    path.rsplit(|&byte| byte == b'/').next().unwrap_or(path)
}
