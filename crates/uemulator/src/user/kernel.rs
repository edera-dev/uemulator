//! The hosted kernel: tasks, and the loop that runs them in turn on one vCPU.

use alloc::collections::{BTreeMap, VecDeque};
use core::time::Duration;

use super::address_space::{Access, AccessFault};
use super::context::Context;
use super::errno::Errno;
use super::event_files::TimerFiles;
use super::file::{FileTable, O_RDWR, OpenFile};
use super::host::{ClockKind, PollEvents, UserHost};
use super::lock::LockTable;
use super::memory::Memory;
use super::pipe::PipeRegistry;
use super::signal::{
    FaultSignal, SIGBUS, SIGFPE, SIGILL, SIGKILL, SIGSEGV, SIGTRAP, SignalHandlers, SignalSet,
};
use super::syscall::{self, SyscallEnd};
use super::task::{Filesystem, Process, Resumed, Shared, Task, TaskId, Wait, shared};
use super::terminal::{TerminalControl, Terminals};
use super::vfs::Caller;
use super::wait_queue::Notified;
use super::{UserConfig, UserExit};
use crate::cpu::{Cpu, Exception};
#[cfg(freestanding)]
use crate::prelude::*;
use crate::ram::{GuestRam, flat_bytes};
use crate::{Error, JitMode};

/// Instructions a task runs before the next one gets its turn.
const QUANTUM_INSTRUCTIONS: u64 = 200_000;
const FIRST_PROCESS: TaskId = 1;
/// Longest sleep on the host with nothing to wake for, so a lost wake-up is a delay and not a hang.
const LONGEST_SLEEP_NS: u64 = Duration::from_secs(1).as_nanos() as u64;

const RAX: usize = 0;
const RCX: usize = 1;
const RDX: usize = 2;
const RSI: usize = 6;
const RDI: usize = 7;
const R8: usize = 8;
const R9: usize = 9;
const R10: usize = 10;
const R11: usize = 11;

const VECTOR_DIVIDE: u8 = 0;
const VECTOR_DEBUG: u8 = 1;
const VECTOR_BREAKPOINT: u8 = 3;
const VECTOR_INVALID_OPCODE: u8 = 6;
const VECTOR_PAGE_FAULT: u8 = 14;
const VECTOR_X87: u8 = 16;
const VECTOR_ALIGNMENT: u8 = 17;
const VECTOR_SIMD: u8 = 19;
const PAGE_FAULT_WRITE: u32 = 1 << 1;
const PAGE_FAULT_FETCH: u32 = 1 << 4;

const SYSCALL_INSTRUCTION: [u8; 2] = [0x0f, 0x05];

const SEGV_MAPERR: i32 = 1;
const SEGV_ACCERR: i32 = 2;
const BUS_ADRERR: i32 = 2;
/// `si_code` of a signal the kernel sent without saying more.
const SI_KERNEL: i32 = 0x80;

/// How a task's turn ended.
enum Turn {
    /// Its time is up; it goes to the back of the queue.
    Preempted,
    Blocked(Wait),
    Exited,
}

pub(crate) struct Kernel {
    pub memory: Memory,
    pub host: Box<dyn UserHost>,
    /// Every task but the running one, which its handler holds.
    pub tasks: BTreeMap<TaskId, Task>,
    pub processes: BTreeMap<TaskId, Process>,
    /// Tasks a watched object has changed for since the last look.
    pub notified: Notified,
    pub pipes: PipeRegistry,
    pub timer_files: TimerFiles,
    pub terminals: Terminals,
    /// Tasks that can run, next first.
    ready: VecDeque<TaskId>,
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
        let mut kernel = Kernel {
            memory: Memory::new(cpu),
            host: config.host,
            tasks: BTreeMap::new(),
            processes: BTreeMap::new(),
            notified: Default::default(),
            pipes: Default::default(),
            timer_files: Default::default(),
            terminals: Default::default(),
            ready: VecDeque::new(),
            exit: None,
            caller: Caller::default(),
            locks: LockTable::default(),
        };
        let image = kernel
            .load_program(&config.path, &config.arguments, &config.environment)
            .map_err(|errno| {
                let path = String::from_utf8_lossy(&config.path).into_owned();
                Error::BadConfig(format!("cannot run {path}: error {}", errno.0))
            })?;
        let mut files = FileTable::default();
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
        kernel.processes.insert(
            FIRST_PROCESS,
            Process {
                parent: 0,
                group: FIRST_PROCESS,
                session: FIRST_PROCESS,
                tasks: vec![FIRST_PROCESS],
                name: file_name(&config.path).to_vec(),
                executable: config.path,
            },
        );
        kernel.tasks.insert(
            FIRST_PROCESS,
            Task {
                id: FIRST_PROCESS,
                process: FIRST_PROCESS,
                context: image.context,
                address_space: shared(image.address_space),
                files: shared(files),
                filesystem: shared(Filesystem {
                    working_directory: config.working_directory,
                    umask: config.umask,
                }),
                signal_handlers: shared(SignalHandlers::default()),
                blocked_signals: SignalSet::default(),
                pending_signals: SignalSet::default(),
                wait: None,
                resumed: None,
                sleep_deadline_ns: None,
                transferred: 0,
                opened_fifo: None,
                clear_child_tid: 0,
            },
        );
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

    fn resume(&mut self, id: TaskId, resumed: Resumed) {
        if let Some(task) = self.tasks.get_mut(&id)
            && task.wait.take().is_some()
        {
            task.resumed = Some(resumed);
            self.make_ready(id);
        }
    }

    pub fn run(&mut self) -> UserExit {
        loop {
            if let Some(exit) = &self.exit {
                return exit.clone();
            }
            let Some(id) = self.ready.pop_front() else {
                self.sleep();
                continue;
            };
            // Killed while it waited for its turn.
            let Some(mut task) = self.tasks.remove(&id) else {
                continue;
            };
            let root = task.address_space.lock().unwrap().root;
            self.memory.cpu.switch_page_tables(root);
            task.context.load(&mut self.memory.cpu);
            let turn = self.take_turn(&mut task);
            task.context = Context::save(&self.memory.cpu);
            match turn {
                Turn::Preempted => {
                    self.tasks.insert(id, task);
                    self.make_ready(id);
                }
                Turn::Blocked(wait) => {
                    self.watch(id, &wait);
                    task.wait = Some(wait);
                    self.tasks.insert(id, task);
                }
                Turn::Exited => {}
            }
            self.wake_lock_waiters();
            if !self.tasks.is_empty() {
                self.resume_sleepers();
            }
        }
    }

    /// Resumes the tasks whose wait is over. Returns whether there were any.
    fn resume_sleepers(&mut self) -> bool {
        self.fire_timer_files();
        let notified = core::mem::take(&mut *self.notified.lock().unwrap());
        let mut over = Vec::new();
        let mut now = None;
        for (&id, task) in &self.tasks {
            let Some(wait) = &task.wait else {
                continue;
            };
            let is_notified = notified.contains(&id);
            let has_file = wait.files.iter().any(|(file, events)| {
                if !is_notified && file.object.notifies() {
                    return false;
                }
                let always = PollEvents::ERR | PollEvents::HUP;
                file.object.poll().intersects(*events | always)
            });
            if has_file {
                over.push((id, Resumed::File));
            } else if let Some(deadline) = wait.deadline_ns
                && *now.get_or_insert_with(|| self.now_ns()) >= deadline
            {
                over.push((id, Resumed::Deadline));
            }
        }
        for &(id, resumed) in &over {
            self.resume(id, resumed);
        }
        !over.is_empty()
    }

    /// Nothing can run: waits on the host for a file or a deadline.
    fn sleep(&mut self) {
        if self.resume_sleepers() {
            return;
        }
        let mut requests = Vec::new();
        let mut deadline = self.next_timer_file_ns();
        for wait in self.tasks.values().filter_map(|task| task.wait.as_ref()) {
            for (file, events) in &wait.files {
                file.object.host_requests(*events, &mut requests);
            }
            deadline = match (deadline, wait.deadline_ns) {
                (Some(one), Some(other)) => Some(u64::min(one, other)),
                (one, other) => one.or(other),
            };
        }
        let timeout = deadline.map_or(LONGEST_SLEEP_NS, |at| {
            at.saturating_sub(self.now_ns()).min(LONGEST_SLEEP_NS)
        });
        self.host.wait(&requests, Some(timeout));
    }

    fn take_turn(&mut self, task: &mut Task) -> Turn {
        self.memory.cpu.begin_quantum(QUANTUM_INSTRUCTIONS);
        loop {
            match self.memory.cpu.run_quantum() {
                Ok(()) => return Turn::Preempted,
                Err(Exception::Fault {
                    vector, error_code, ..
                }) => {
                    if vector == VECTOR_INVALID_OPCODE && self.at_syscall(task) {
                        match self.system_call(task) {
                            Some(turn) => return turn,
                            None => continue,
                        }
                    }
                    if let Err(signal) = self.resolve_fault(task, vector, error_code) {
                        self.kill_by_fault(task, signal);
                        return Turn::Exited;
                    }
                }
                Err(other) => {
                    self.host.log(&format!("the vCPU stopped: {other:?}"));
                    self.kill_by_fault(
                        task,
                        FaultSignal {
                            number: SIGKILL,
                            code: SI_KERNEL,
                            address: 0,
                        },
                    );
                    return Turn::Exited;
                }
            }
        }
    }

    /// Whether the #UD is the `syscall` instruction, which raises one because EFER.SCE is clear
    /// (`Cpu::enter_hosted_user_mode`). `rip` is still on it, so a call that has to sleep is
    /// restarted by leaving `rip` alone.
    fn at_syscall(&mut self, task: &Task) -> bool {
        let mut bytes = [0; SYSCALL_INSTRUCTION.len()];
        let rip = self.memory.cpu.rip;
        self.read(task, rip, &mut bytes).is_ok() && bytes == SYSCALL_INSTRUCTION
    }

    /// `None`: the task goes on.
    fn system_call(&mut self, task: &mut Task) -> Option<Turn> {
        self.fire_timer_files();
        let gpr = &self.memory.cpu.gpr;
        let number = gpr[RAX];
        let arguments = [gpr[RDI], gpr[RSI], gpr[RDX], gpr[R10], gpr[R8], gpr[R9]];
        self.caller.update(task);
        let result = syscall::dispatch(self, task, number, arguments);
        let value = match result {
            Ok(value) => value,
            Err(SyscallEnd::Error(errno)) => (-(errno.0 as i64)) as u64,
            Err(SyscallEnd::Sleep(wait)) => {
                task.resumed = None;
                return Some(Turn::Blocked(wait));
            }
            Err(SyscallEnd::ContextReplaced) => {
                task.resumed = None;
                return None;
            }
            Err(SyscallEnd::Exited) => return Some(Turn::Exited),
        };
        self.send_terminal_signals();
        task.resumed = None;
        task.sleep_deadline_ns = None;
        task.transferred = 0;
        task.opened_fifo = None;
        let flags = self.memory.cpu.eflags_full();
        let cpu = &mut self.memory.cpu;
        cpu.rip += SYSCALL_INSTRUCTION.len() as u64;
        cpu.gpr[RAX] = value;
        cpu.gpr[RCX] = cpu.rip;
        cpu.gpr[R11] = flags;
        None
    }

    fn resolve_fault(
        &mut self,
        task: &Task,
        vector: u8,
        error_code: Option<u32>,
    ) -> Result<(), FaultSignal> {
        let rip = self.memory.cpu.rip;
        let signal = |number, code, address| FaultSignal {
            number,
            code,
            address,
        };
        // The `si_code`s of the first cause; TODO(signals): the rest of FPE_* and TRAP_*.
        Err(match vector {
            VECTOR_PAGE_FAULT => {
                let address = self.memory.cpu.cr2;
                let error_code = error_code.unwrap_or(0);
                let access = if error_code & PAGE_FAULT_FETCH != 0 {
                    Access::Execute
                } else if error_code & PAGE_FAULT_WRITE != 0 {
                    Access::Write
                } else {
                    Access::Read
                };
                let mut space = task.address_space.lock().unwrap();
                match space.touch(&mut self.memory, address, access) {
                    Ok(_) => return Ok(()),
                    Err(AccessFault::Unmapped) => signal(SIGSEGV, SEGV_MAPERR, address),
                    Err(AccessFault::Forbidden) => signal(SIGSEGV, SEGV_ACCERR, address),
                    Err(AccessFault::Bus) => signal(SIGBUS, BUS_ADRERR, address),
                    Err(AccessFault::OutOfMemory) => signal(SIGKILL, SI_KERNEL, 0),
                }
            }
            VECTOR_INVALID_OPCODE => signal(SIGILL, 2, rip),
            VECTOR_DIVIDE => signal(SIGFPE, 1, rip),
            VECTOR_X87 | VECTOR_SIMD => signal(SIGFPE, 7, rip),
            VECTOR_DEBUG | VECTOR_BREAKPOINT => signal(SIGTRAP, SI_KERNEL, rip),
            VECTOR_ALIGNMENT => signal(SIGBUS, 1, 0),
            _ => signal(SIGSEGV, SI_KERNEL, 0),
        })
    }

    /// TODO(signals): run the handler, if there is one.
    fn kill_by_fault(&mut self, task: &mut Task, signal: FaultSignal) {
        self.host.log(&format!(
            "signal {} (code {}) at {:#x}, address {:#x}",
            signal.number, signal.code, self.memory.cpu.rip, signal.address
        ));
        self.exit_process(task, UserExit::Signaled(signal.number));
    }

    /// Ends the running task's whole process. The caller returns `SyscallEnd::Exited`.
    /// TODO(process): the parent's `wait4`, the other tasks' futexes.
    pub fn exit_process(&mut self, task: &mut Task, exit: UserExit) {
        if let Some(process) = self.processes.remove(&task.process) {
            for id in process.tasks {
                self.tasks.remove(&id);
            }
        }
        if task.process == FIRST_PROCESS {
            self.exit = Some(exit);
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

    pub fn files(&self, task: &Task) -> Shared<FileTable> {
        task.files.clone()
    }
}

pub(crate) fn file_name(path: &[u8]) -> &[u8] {
    path.rsplit(|&byte| byte == b'/').next().unwrap_or(path)
}
