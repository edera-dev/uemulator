//! Tasks and processes: `clone`, `execve`, `wait4` and their relatives.

use super::file::{AT_FDCWD, AT_SYMLINK_NOFOLLOW, MAX_PATH};
use super::{SyscallEnd, SyscallResult};
use crate::cpu::{SEG_FS, SEG_GS};
#[cfg(freestanding)]
use crate::prelude::*;
use crate::sync::Arc;
use crate::user::UserExit;
use crate::user::address_space::USER_END;
use crate::user::errno::Errno;
use crate::user::exec::{MAX_ARGUMENT_BYTES, ProgramRequest};
use crate::user::file::MAX_DESCRIPTORS;
use crate::user::host::FileKind;
use crate::user::kernel::Kernel;
use crate::user::memory::PAGE_BYTES;
use crate::user::process::*;
use crate::user::signal::{
    CLD_CONTINUED, CLD_EXITED, CLD_KILLED, CLD_STOPPED, SIGCHLD, SIGCONT, SIGNAL_COUNT, TaskSignals,
};
use crate::user::task::{ChildChange, Process, Task, TaskId, Usage, Wait, shared, task_name};
use crate::user::vfs::Lookup;

const ARCH_SET_GS: u64 = 0x1001;
const ARCH_SET_FS: u64 = 0x1002;
const ARCH_GET_FS: u64 = 0x1003;
const ARCH_GET_GS: u64 = 0x1004;

/// The exit signal in `clone`'s flags.
const CSIGNAL: u64 = 0xff;
/// Every flag `clone` acts on here or may ignore as Linux does.
const KNOWN_CLONE_FLAGS: u64 = CLONE_VM
    | CLONE_FS
    | CLONE_FILES
    | CLONE_SIGHAND
    | CLONE_PIDFD
    | CLONE_PTRACE
    | CLONE_VFORK
    | CLONE_PARENT
    | CLONE_THREAD
    | CLONE_SYSVSEM
    | CLONE_SETTLS
    | CLONE_PARENT_SETTID
    | CLONE_CHILD_CLEARTID
    | CLONE_DETACHED
    | CLONE_UNTRACED
    | CLONE_CHILD_SETTID
    | CLONE_IO
    | CLONE_CLEAR_SIGHAND;
/// `struct clone_args` in its first version, up to `tls`.
const CLONE_ARGUMENTS_MIN: u64 = 64;
/// With `set_tid`, `set_tid_size` and `cgroup`.
const CLONE_ARGUMENTS_BYTES: usize = 88;

const AT_EMPTY_PATH: u64 = 0x1000;
/// Linux's MAX_ARG_STRLEN, with the terminating zero.
const MAX_ARGUMENT_STRING: usize = 32 * PAGE_BYTES as usize;

const WNOHANG: u32 = 1;
/// Also WSTOPPED.
const WUNTRACED: u32 = 2;
const WEXITED: u32 = 4;
const WCONTINUED: u32 = 8;
const WNOWAIT: u32 = 0x0100_0000;
const WNOTHREAD: u32 = 0x2000_0000;
const WALL: u32 = 0x4000_0000;
const WCLONE: u32 = 0x8000_0000;
const WAIT_CHILD_KINDS: u32 = WNOTHREAD | WALL | WCLONE;

const P_ALL: u64 = 0;
const P_PID: u64 = 1;
const P_PGID: u64 = 2;
const P_PIDFD: u64 = 3;

const RUSAGE_BYTES: usize = 144;
const NS_PER_SECOND: u64 = 1_000_000_000;
const NS_PER_MICROSECOND: u64 = 1000;

/// Which children a `wait` is for.
#[derive(Debug, Clone, Copy)]
enum Selection {
    Any,
    Process(TaskId),
    Group(TaskId),
}

/// What a `wait` found.
struct Report {
    child: TaskId,
    change: ChildChange,
    user: u32,
    usage: Usage,
}

/// The status word of `wait4`.
fn status_word(change: &ChildChange) -> u32 {
    const STOPPED: u32 = 0x7f;
    const CONTINUED: u32 = 0xffff;
    match change {
        ChildChange::Ended(UserExit::Exited(status)) => (*status as u32) << 8,
        ChildChange::Ended(UserExit::Signaled(signal)) => *signal as u32,
        ChildChange::Stopped(signal) => ((*signal as u32) << 8) | STOPPED,
        ChildChange::Continued => CONTINUED,
    }
}

/// `struct rusage`. System time is not told apart from the program's own.
/// TODO(memory): ru_maxrss.
pub(super) fn usage_bytes(usage: &Usage) -> [u8; RUSAGE_BYTES] {
    let mut bytes = [0; RUSAGE_BYTES];
    let mut put = |at: usize, value: u64| bytes[at..at + 8].copy_from_slice(&value.to_le_bytes());
    put(0, usage.cpu_ns / NS_PER_SECOND);
    put(8, usage.cpu_ns % NS_PER_SECOND / NS_PER_MICROSECOND);
    put(64, usage.page_faults);
    put(128, usage.voluntary_switches);
    put(136, usage.involuntary_switches);
    bytes
}

fn check_clone(request: &CloneRequest) -> Result<(), Errno> {
    let has = |flag| request.flags & flag != 0;
    let is_unsupported = request.flags & !KNOWN_CLONE_FLAGS != 0;
    if is_unsupported
        || (has(CLONE_THREAD) && !has(CLONE_SIGHAND))
        || (has(CLONE_SIGHAND) && !has(CLONE_VM))
        || (has(CLONE_SIGHAND) && has(CLONE_CLEAR_SIGHAND))
        || (has(CLONE_PIDFD) && (has(CLONE_THREAD) || has(CLONE_DETACHED)))
    {
        return Err(Errno::EINVAL);
    }
    if has(CLONE_SETTLS) && request.thread_pointer >= USER_END {
        return Err(Errno::EPERM);
    }
    Ok(())
}

impl Kernel {
    pub(super) fn sys_exit(&mut self, task: &mut Task, status: u64) -> SyscallResult {
        self.exit_task(task, UserExit::Exited(status as u8));
        Err(SyscallEnd::Exited)
    }

    pub(super) fn sys_exit_group(&mut self, task: &mut Task, status: u64) -> SyscallResult {
        self.exit_process(task, UserExit::Exited(status as u8));
        Err(SyscallEnd::Exited)
    }

    pub(super) fn sys_getppid(&mut self, task: &Task) -> SyscallResult {
        Ok(self
            .processes
            .get(&task.process)
            .map_or(0, |process| process.parent as u64))
    }

    pub(super) fn sys_arch_prctl(&mut self, task: &Task, code: u64, value: u64) -> SyscallResult {
        let segment = match code {
            ARCH_SET_FS | ARCH_GET_FS => SEG_FS,
            ARCH_SET_GS | ARCH_GET_GS => SEG_GS,
            _ => return Err(Errno::EINVAL.into()),
        };
        if matches!(code, ARCH_GET_FS | ARCH_GET_GS) {
            let base = self.memory.cpu.seg[segment].base;
            self.write(task, value, &base.to_le_bytes())?;
        } else {
            self.memory.cpu.seg[segment].base = value;
        }
        Ok(0)
    }

    pub(super) fn sys_set_tid_address(&mut self, task: &mut Task, at: u64) -> SyscallResult {
        task.clear_child_tid = at;
        Ok(task.id as u64)
    }

    pub(super) fn sys_fork(&mut self, task: &mut Task, flags: u64) -> SyscallResult {
        let request = CloneRequest {
            flags,
            exit_signal: SIGCHLD,
            ..Default::default()
        };
        self.clone_task(task, &request)
    }

    pub(super) fn sys_clone(&mut self, task: &mut Task, arguments: [u64; 6]) -> SyscallResult {
        let [flags, stack, parent_tid, child_tid, thread_pointer, _] = arguments;
        let request = CloneRequest {
            // The upper half does not exist in this call.
            flags: flags as u32 as u64 & !CSIGNAL,
            exit_signal: (flags & CSIGNAL) as u8,
            stack,
            parent_tid,
            process_descriptor: parent_tid,
            child_tid,
            thread_pointer,
        };
        if flags & CLONE_PIDFD != 0 && flags & CLONE_PARENT_SETTID != 0 {
            // They would use the same place.
            return Err(Errno::EINVAL.into());
        }
        self.clone_task(task, &request)
    }

    pub(super) fn sys_clone3(&mut self, task: &mut Task, at: u64, size: u64) -> SyscallResult {
        if size < CLONE_ARGUMENTS_MIN {
            return Err(Errno::EINVAL.into());
        }
        if size > PAGE_BYTES {
            return Err(Errno::E2BIG.into());
        }
        let mut bytes = vec![0; (size as usize).max(CLONE_ARGUMENTS_BYTES)];
        self.read(task, at, &mut bytes[..size as usize])?;
        let (known, unknown) = bytes.split_at(CLONE_ARGUMENTS_BYTES);
        if unknown.iter().any(|&byte| byte != 0) {
            return Err(Errno::E2BIG.into());
        }
        let mut words = [0; CLONE_ARGUMENTS_BYTES / 8];
        for (word, bytes) in words.iter_mut().zip(known.as_chunks::<8>().0) {
            *word = u64::from_le_bytes(*bytes);
        }
        let [
            flags,
            process_descriptor,
            child_tid,
            parent_tid,
            exit_signal,
            stack,
            stack_size,
            thread_pointer,
            _set_tid,
            set_tid_size,
            _cgroup,
        ] = words;
        if exit_signal > SIGNAL_COUNT as u64
            || flags & (CSIGNAL | CLONE_DETACHED) != 0
            || (flags & (CLONE_THREAD | CLONE_PARENT) != 0 && exit_signal != 0)
            || (stack == 0) != (stack_size == 0)
            || set_tid_size != 0
        {
            return Err(Errno::EINVAL.into());
        }
        let request = CloneRequest {
            flags,
            exit_signal: exit_signal as u8,
            stack: stack.checked_add(stack_size).ok_or(Errno::EINVAL)?,
            parent_tid,
            process_descriptor,
            child_tid,
            thread_pointer,
        };
        self.clone_task(task, &request)
    }

    fn clone_task(&mut self, task: &mut Task, request: &CloneRequest) -> SyscallResult {
        let child = match task.vfork_child {
            // The call runs again after its sleep, and the child exists.
            Some(child) => child,
            None => {
                check_clone(request)?;
                if request.flags & CLONE_PIDFD != 0 {
                    let open = task.files.lock().unwrap().numbers().count();
                    if open >= MAX_DESCRIPTORS as usize {
                        return Err(Errno::EMFILE.into());
                    }
                }
                let child = self.create_task(task, request)?;
                if request.flags & CLONE_PIDFD != 0 {
                    let descriptor = self.open_process(task, child, 0)?;
                    let bytes = descriptor.to_le_bytes();
                    let _ = self.write(task, request.process_descriptor, &bytes);
                }
                child
            }
        };
        let is_held = |child: &Task| child.vfork_parent == Some(task.id);
        if self.tasks.get(&child).is_some_and(|child| is_held(child)) {
            task.vfork_child = Some(child);
            return Err(SyscallEnd::Sleep(Wait::default()));
        }
        task.vfork_child = None;
        Ok(child as u64)
    }

    pub(super) fn sys_execve(
        &mut self,
        task: &mut Task,
        path: u64,
        arguments: u64,
        environment: u64,
    ) -> SyscallResult {
        self.sys_execveat(task, AT_FDCWD, path, arguments, environment, 0)
    }

    pub(super) fn sys_execveat(
        &mut self,
        task: &mut Task,
        directory: u64,
        path: u64,
        arguments: u64,
        environment: u64,
        flags: u64,
    ) -> SyscallResult {
        if flags & !(AT_EMPTY_PATH | AT_SYMLINK_NOFOLLOW) != 0 {
            return Err(Errno::EINVAL.into());
        }
        let mut given_path = self.read_string(task, path, MAX_PATH)?;
        let is_descriptor = given_path.is_empty() && flags & AT_EMPTY_PATH != 0;
        let path = if is_descriptor {
            // Fails if there is no such descriptor. Its file may have lost its name.
            self.file(task, directory)?;
            format!("/proc/self/fd/{}", directory as i32).into_bytes()
        } else {
            self.absolute_path(task, directory, &given_path)?
        };
        // Linux names what is relative to a descriptor this way, for scripts and AT_EXECFN.
        if is_descriptor {
            given_path = format!("/dev/fd/{}", directory as i32).into_bytes();
        } else if directory as i32 != AT_FDCWD as i32 && !given_path.starts_with(b"/") {
            given_path = [
                format!("/dev/fd/{}/", directory as i32).as_bytes(),
                &given_path,
            ]
            .concat();
        }
        if flags & AT_SYMLINK_NOFOLLOW != 0
            && self
                .resolve_existing(b"/", &path, Lookup::NO_FOLLOW)?
                .1
                .metadata
                .kind
                == FileKind::Symlink
        {
            return Err(Errno::ELOOP.into());
        }
        let mut room = MAX_ARGUMENT_BYTES;
        let arguments = self.read_strings(task, arguments, &mut room)?;
        let environment = self.read_strings(task, environment, &mut room)?;
        let working_directory = task.filesystem.lock().unwrap().working_directory.clone();
        let mut credentials = task.credentials.clone();
        credentials.follow_exec();
        let mut image = self.load_program(&ProgramRequest {
            path: &path,
            given_path: &given_path,
            arguments: &arguments,
            environment: &environment,
            working_directory: &working_directory,
            credentials: &credentials,
        })?;

        // Nothing can fail from here on.
        self.kill_other_tasks(task);
        self.release_address_users(task);
        image.address_space.limits = task.address_space.lock().unwrap().limits;
        self.release_memory(task);
        task.address_space = shared(image.address_space);
        let leader = task.process;
        task.id = leader;
        task.credentials = credentials;
        task.name = task_name(&given_path);
        task.signals = TaskSignals::default();
        // The table may be shared with another process.
        if Arc::strong_count(&task.files) > 1 {
            let files = task.files.lock().unwrap().clone();
            task.files = shared(files);
        }
        // Otherwise the same table: it is what `fcntl` locks belong to, and they stay.
        task.files.lock().unwrap().close_on_exec();
        task.signal_handlers = shared(reset_handlers(&task.signal_handlers, false));
        if let Some(process) = self.processes.get_mut(&leader) {
            process.tasks = vec![leader];
            process.leader_exit = None;
            process.name = task.name.clone();
            process.executable = image.executable;
            process.command_line = image.command_line;
            process.signal_handlers = task.signal_handlers.clone();
            process.exit_signal = SIGCHLD;
            process.has_executed = true;
            // What is pending stays, and so do the interval timers.
            process.signals.timers.posix.clear();
        }
        let root = task.address_space.lock().unwrap().root;
        self.memory.cpu.switch_page_tables(root);
        image.context.load(&mut self.memory.cpu);
        Err(SyscallEnd::ContextReplaced)
    }

    /// A zero-terminated array of string pointers; a null pointer is an empty one. `room` is what
    /// is left for the strings and pointers of all arrays.
    fn read_strings(
        &mut self,
        task: &Task,
        at: u64,
        room: &mut usize,
    ) -> Result<Vec<Vec<u8>>, Errno> {
        const POINTER_BYTES: usize = 8;
        let mut strings = Vec::new();
        if at == 0 {
            return Ok(strings);
        }
        loop {
            let offset = (strings.len() * POINTER_BYTES) as u64;
            let pointer = self.read_u64(task, at.checked_add(offset).ok_or(Errno::EFAULT)?)?;
            if pointer == 0 {
                return Ok(strings);
            }
            let text = match self.read_string(task, pointer, MAX_ARGUMENT_STRING - 1) {
                Err(Errno::ENAMETOOLONG) => return Err(Errno::E2BIG),
                other => other?,
            };
            *room = room
                .checked_sub(text.len() + 1 + POINTER_BYTES)
                .ok_or(Errno::E2BIG)?;
            strings.push(text);
        }
    }

    /// Finds a child that `options` asks about and takes its report, or sleeps until there is one.
    /// `None`: there are children but nothing to report, with WNOHANG.
    fn wait_for_child(
        &mut self,
        task: &mut Task,
        selection: Selection,
        options: u32,
    ) -> Result<Option<Report>, SyscallEnd> {
        let is_wanted = |id: TaskId, process: &Process| {
            let is_clone = process.exit_signal != SIGCHLD;
            process.parent == task.process
                && match selection {
                    Selection::Any => true,
                    Selection::Process(wanted) => id == wanted,
                    Selection::Group(group) => process.group == group,
                }
                && (options & WALL != 0 || is_clone == (options & WCLONE != 0))
                && (options & WNOTHREAD == 0 || process.creator == task.id)
        };
        let mut has_children = false;
        let mut found = None;
        for (&id, process) in &self.processes {
            if !is_wanted(id, process) {
                continue;
            }
            has_children = true;
            let change = match (&process.exit, &process.unreported) {
                (Some(exit), _) if options & WEXITED != 0 => ChildChange::Ended(exit.clone()),
                (None, Some(change @ ChildChange::Stopped(_))) if options & WUNTRACED != 0 => {
                    change.clone()
                }
                (None, Some(ChildChange::Continued)) if options & WCONTINUED != 0 => {
                    ChildChange::Continued
                }
                _ => continue,
            };
            let mut usage = process.usage;
            usage += process.children_usage;
            found = Some(Report {
                child: id,
                change,
                user: process.user,
                usage,
            });
            break;
        }
        if let Some(report) = found {
            task.awaits_child = false;
            if options & WNOWAIT == 0 {
                if matches!(report.change, ChildChange::Ended(_)) {
                    self.reap(report.child);
                } else if let Some(process) = self.processes.get_mut(&report.child) {
                    process.unreported = None;
                }
            }
            return Ok(Some(report));
        }
        if !has_children {
            task.awaits_child = false;
            return Err(Errno::ECHILD.into());
        }
        if options & WNOHANG != 0 {
            return Ok(None);
        }
        task.awaits_child = true;
        Err(SyscallEnd::Sleep(Wait::default()))
    }

    pub(super) fn sys_wait4(
        &mut self,
        task: &mut Task,
        child: u64,
        status: u64,
        options: u64,
        usage: u64,
    ) -> SyscallResult {
        let options = options as u32;
        if options & !(WNOHANG | WUNTRACED | WCONTINUED | WAIT_CHILD_KINDS) != 0 {
            return Err(Errno::EINVAL.into());
        }
        let selection = match child as i32 {
            i32::MIN => return Err(Errno::ESRCH.into()),
            -1 => Selection::Any,
            0 => Selection::Group(self.group_of(task)),
            group @ ..0 => Selection::Group(-group as TaskId),
            process => Selection::Process(process as TaskId),
        };
        let Some(report) = self.wait_for_child(task, selection, options | WEXITED)? else {
            return Ok(0);
        };
        if status != 0 {
            let word = status_word(&report.change);
            self.write(task, status, &word.to_le_bytes())?;
        }
        if usage != 0 {
            self.write(task, usage, &usage_bytes(&report.usage))?;
        }
        Ok(report.child as u64)
    }

    pub(super) fn sys_waitid(&mut self, task: &mut Task, arguments: [u64; 6]) -> SyscallResult {
        let [kind, id, information, options, usage, _] = arguments;
        let options = options as u32;
        const CHANGES: u32 = WEXITED | WUNTRACED | WCONTINUED;
        if options & !(CHANGES | WNOHANG | WNOWAIT | WAIT_CHILD_KINDS) != 0
            || options & CHANGES == 0
        {
            return Err(Errno::EINVAL.into());
        }
        let id = id as i32;
        let mut is_nonblocking = false;
        let selection = match kind {
            P_ALL => Selection::Any,
            P_PID if id > 0 => Selection::Process(id as TaskId),
            P_PIDFD if id >= 0 => {
                let (process, file) = self.process_behind(task, id as u64)?;
                is_nonblocking = file.is_nonblocking();
                Selection::Process(process)
            }
            P_PGID if id > 0 => Selection::Group(id as TaskId),
            P_PGID if id == 0 => Selection::Group(self.group_of(task)),
            _ => return Err(Errno::EINVAL.into()),
        };
        let wait_options = if is_nonblocking {
            options | WNOHANG
        } else {
            options
        };
        let report = self.wait_for_child(task, selection, wait_options)?;
        if report.is_none() && options & WNOHANG == 0 {
            return Err(Errno::EAGAIN.into());
        }
        if information != 0 {
            self.write(task, information, &child_information(report.as_ref()))?;
        }
        if let Some(report) = report
            && usage != 0
        {
            self.write(task, usage, &usage_bytes(&report.usage))?;
        }
        Ok(0)
    }

    pub(super) fn group_of(&self, task: &Task) -> TaskId {
        self.processes
            .get(&task.process)
            .map_or(task.process, |process| process.group)
    }
}

/// `siginfo_t` as far as `waitid` writes it: all zero when there is nothing to report.
fn child_information(report: Option<&Report>) -> [u8; 28] {
    let mut bytes = [0; 28];
    let Some(report) = report else {
        return bytes;
    };
    let (code, status) = match report.change {
        ChildChange::Ended(UserExit::Exited(status)) => (CLD_EXITED, status),
        ChildChange::Ended(UserExit::Signaled(signal)) => (CLD_KILLED, signal),
        ChildChange::Stopped(signal) => (CLD_STOPPED, signal),
        ChildChange::Continued => (CLD_CONTINUED, SIGCONT),
    };
    let mut put = |at: usize, value: u32| bytes[at..at + 4].copy_from_slice(&value.to_le_bytes());
    put(0, SIGCHLD as u32);
    put(8, code as u32);
    put(16, report.child);
    put(20, report.user);
    put(24, status as u32);
    bytes
}
