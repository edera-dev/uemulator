//! The signal calls (`user/signal.rs` is what they work on).

use super::{SyscallEnd, SyscallResult};
use crate::cpu::GPR_RSP;
#[cfg(freestanding)]
use crate::prelude::*;
use crate::sync::Mutex;
use crate::user::errno::Errno;
use crate::user::file::{O_CLOEXEC, O_NONBLOCK, O_RDWR, OpenFile};
use crate::user::kernel::Kernel;
use crate::user::signal::{
    SA_EXPOSE_TAGBITS, SA_NOCLDSTOP, SA_NOCLDWAIT, SA_NODEFER, SA_ONSTACK, SA_RESETHAND,
    SA_RESTART, SA_RESTORER, SA_SIGINFO, SI_TKILL, SI_USER, SIGCONT, SS_DISABLE, SS_ONSTACK,
    SignalAction, SignalInfo, SignalSet, signal_number,
};
use crate::user::signal_frame::{STACK_BYTES, get_stack, put_stack};
use crate::user::signalfd::SignalFile;
use crate::user::task::{Resumed, Task, TaskId, Wait};

const SIGNAL_SET_BYTES: u64 = 8;
/// `struct sigaction` as the kernel has it: handler, flags, restorer, mask.
const ACTION_BYTES: usize = 32;
const KNOWN_ACTION_FLAGS: u64 = SA_NOCLDSTOP
    | SA_NOCLDWAIT
    | SA_SIGINFO
    | SA_EXPOSE_TAGBITS
    | SA_RESTORER
    | SA_ONSTACK
    | SA_RESTART
    | SA_NODEFER
    | SA_RESETHAND;

const SIG_BLOCK: u64 = 0;
const SIG_UNBLOCK: u64 = 1;
const SIG_SETMASK: u64 = 2;

fn check_set_size(size: u64) -> Result<(), Errno> {
    if size == SIGNAL_SET_BYTES {
        Ok(())
    } else {
        Err(Errno::EINVAL)
    }
}

/// 0 asks whether the target exists.
pub(super) fn signal_or_probe(value: u64) -> Result<Option<u8>, Errno> {
    if value as u32 == 0 {
        Ok(None)
    } else {
        signal_number(value).map(Some)
    }
}

impl Kernel {
    pub(super) fn read_signal_set(&mut self, task: &Task, at: u64) -> Result<SignalSet, Errno> {
        Ok(SignalSet(self.read_u64(task, at)?))
    }

    pub(super) fn sys_rt_sigaction(
        &mut self,
        task: &Task,
        signal: u64,
        new: u64,
        old: u64,
        set_size: u64,
    ) -> SyscallResult {
        check_set_size(set_size)?;
        let mut replacement = None;
        if new != 0 {
            let mut bytes = [0; ACTION_BYTES];
            self.read(task, new, &mut bytes)?;
            let word = |index: usize| {
                u64::from_le_bytes(bytes[index * 8..index * 8 + 8].try_into().unwrap())
            };
            replacement = Some(SignalAction {
                handler: word(0),
                // Clearing the others is how a program finds out what there is.
                flags: word(1) & KNOWN_ACTION_FLAGS,
                restorer: word(2),
                mask: SignalSet(word(3)).without(SignalSet::UNBLOCKABLE),
            });
        }
        let number = signal_number(signal)?;
        if replacement.is_some() && SignalSet::UNBLOCKABLE.contains(number) {
            return Err(Errno::EINVAL.into());
        }
        let previous = {
            let mut handlers = task.signal_handlers.lock().unwrap();
            let previous = handlers.action(number);
            if let Some(action) = replacement {
                *handlers.action_mut(number) = action;
            }
            previous
        };
        if replacement.is_some_and(|action| action.ignores(number))
            && let Some(process) = self.processes.get(&task.process)
        {
            // POSIX: ignoring a signal discards the pending ones, blocked or not.
            let mut pending = process.signals.pending.lock().unwrap();
            pending.discard(SignalSet::single(number));
        }
        if old != 0 {
            let mut bytes = [0; ACTION_BYTES];
            let words = [
                previous.handler,
                previous.flags,
                previous.restorer,
                previous.mask.0,
            ];
            for (index, word) in words.iter().enumerate() {
                bytes[index * 8..index * 8 + 8].copy_from_slice(&word.to_le_bytes());
            }
            self.write(task, old, &bytes)?;
        }
        Ok(0)
    }

    pub(super) fn sys_rt_sigprocmask(
        &mut self,
        task: &mut Task,
        how: u64,
        new: u64,
        old: u64,
        set_size: u64,
    ) -> SyscallResult {
        check_set_size(set_size)?;
        let previous = task.blocked_signals;
        if new != 0 {
            let set = self
                .read_signal_set(task, new)?
                .without(SignalSet::UNBLOCKABLE);
            task.blocked_signals = match how as u32 as u64 {
                SIG_BLOCK => previous.union(set),
                SIG_UNBLOCK => previous.without(set),
                SIG_SETMASK => set,
                _ => return Err(Errno::EINVAL.into()),
            };
        }
        if old != 0 {
            self.write(task, old, &previous.0.to_le_bytes())?;
        }
        Ok(0)
    }

    pub(super) fn sys_rt_sigreturn(&mut self, task: &mut Task) -> SyscallResult {
        if self.pop_signal_frame(task).is_err() {
            self.host.log(&format!(
                "a signal handler returned to a bad frame at {:#x}",
                self.memory.cpu.gpr[GPR_RSP]
            ));
            self.force_segmentation_fault(task);
        }
        Err(SyscallEnd::ContextReplaced)
    }

    pub(super) fn sys_rt_sigpending(
        &mut self,
        task: &Task,
        at: u64,
        set_size: u64,
    ) -> SyscallResult {
        // Unlike the others it takes a shorter one.
        if set_size > SIGNAL_SET_BYTES {
            return Err(Errno::EINVAL.into());
        }
        let process = self.processes.get(&task.process).ok_or(Errno::ESRCH)?;
        let pending = process.signals.pending.lock().unwrap().set(Some(task.id));
        let blocked = SignalSet(pending.0 & task.blocked_signals.0);
        self.write(task, at, &blocked.0.to_le_bytes()[..set_size as usize])?;
        Ok(0)
    }

    pub(super) fn sys_rt_sigsuspend(
        &mut self,
        task: &mut Task,
        at: u64,
        set_size: u64,
    ) -> SyscallResult {
        check_set_size(set_size)?;
        let mask = self.read_signal_set(task, at)?;
        self.set_temporary_mask(task, mask);
        Err(SyscallEnd::Sleep(Wait::default()))
    }

    pub(super) fn sys_rt_sigtimedwait(
        &mut self,
        task: &mut Task,
        set: u64,
        info_at: u64,
        timeout: u64,
        set_size: u64,
    ) -> SyscallResult {
        check_set_size(set_size)?;
        let awaited = self
            .read_signal_set(task, set)?
            .without(SignalSet::UNBLOCKABLE);
        let timeout_ns = match timeout {
            0 => None,
            at => Some(self.read_timespec(task, at)?),
        };
        task.signals.awaited = SignalSet::default();
        let process = self.processes.get(&task.process).ok_or(Errno::ESRCH)?;
        let taken = process
            .signals
            .pending
            .lock()
            .unwrap()
            .take(Some(task.id), awaited);
        if let Some(mut info) = taken {
            self.note_timer_delivery(task.process, &mut info);
            if info_at != 0 {
                self.write(task, info_at, &info.bytes)?;
            }
            return Ok(info.number() as u64);
        }
        if timeout_ns == Some(0) || task.resumed == Some(Resumed::Deadline) {
            return Err(Errno::EAGAIN.into());
        }
        if let Some(timeout_ns) = timeout_ns
            && task.sleep_deadline_ns.is_none()
        {
            task.sleep_deadline_ns = Some(self.now_ns().saturating_add(timeout_ns));
        }
        task.signals.awaited = awaited;
        Err(SyscallEnd::Sleep(Wait {
            deadline_ns: task.sleep_deadline_ns,
            ..Default::default()
        }))
    }

    pub(super) fn sys_sigaltstack(&mut self, task: &mut Task, new: u64, old: u64) -> SyscallResult {
        let pointer = self.memory.cpu.gpr[GPR_RSP];
        let mut previous = task.signals.alternate_stack;
        if new != 0 {
            let mut bytes = [0; STACK_BYTES];
            self.read(task, new, &mut bytes)?;
            let stack = get_stack(&bytes, 0);
            task.signals.set_alternate_stack(stack, pointer)?;
        }
        if old != 0 {
            previous.flags &= !(SS_ONSTACK | SS_DISABLE);
            if previous.size == 0 {
                previous.flags |= SS_DISABLE;
            } else if previous.is_on(pointer) {
                previous.flags |= SS_ONSTACK;
            }
            // Four bytes of padding behind the flags stay as they are on Linux; here they are 0.
            let mut bytes = [0; STACK_BYTES];
            put_stack(&mut bytes, 0, &previous);
            self.write(task, old, &bytes)?;
        }
        Ok(0)
    }

    pub(super) fn sys_kill(&mut self, task: &Task, target: u64, signal: u64) -> SyscallResult {
        let signal = signal_or_probe(signal)?;
        let info = signal.map(|number| SignalInfo::user(number, SI_USER, task));
        let target = target as i32;
        let own_group = self
            .processes
            .get(&task.process)
            .map_or(0, |process| process.group);
        let is_target = |id: TaskId, group: TaskId| match target {
            0 => group == own_group,
            -1 => id != task.process,
            1.. => id == target as TaskId,
            _ => group == target.unsigned_abs(),
        };
        let targets: Vec<TaskId> = self
            .processes
            .iter()
            .filter(|(id, process)| is_target(**id, process.group))
            .map(|(&id, _)| id)
            .collect();
        if targets.is_empty() {
            return Err(Errno::ESRCH.into());
        }
        // One that could be signalled is enough.
        let mut result = Err(Errno::EPERM);
        for process in targets {
            let sent = self.check_permission(task, process, signal);
            let sent = sent.and_then(|()| match info {
                Some(info) => self.send_to_process(process, info),
                None => Ok(()),
            });
            result = result.or(sent);
        }
        result?;
        Ok(0)
    }

    /// EPERM unless the running task may send `signal` (`None`: 0) to a process, as in Linux's
    /// `check_kill_permission`.
    pub(super) fn check_permission(
        &self,
        task: &Task,
        process: TaskId,
        signal: Option<u8>,
    ) -> Result<(), Errno> {
        const CAP_KILL: u64 = 5;
        if process == task.process || task.credentials.is_capable(CAP_KILL) {
            return Ok(());
        }
        let own = self.processes.get(&task.process);
        let Some(target) = self.processes.get(&process) else {
            return Err(Errno::ESRCH);
        };
        let is_job =
            signal == Some(SIGCONT) && own.is_some_and(|own| own.session == target.session);
        // A zombie has only the user it had.
        let ids = target
            .tasks
            .iter()
            .find_map(|id| self.tasks.get(id))
            .map_or((target.user, target.user), |target| {
                (target.credentials.user.real, target.credentials.user.saved)
            });
        let user = &task.credentials.user;
        let is_same = [user.real, user.effective]
            .iter()
            .any(|&id| id == ids.0 || id == ids.1);
        if is_same || is_job {
            Ok(())
        } else {
            Err(Errno::EPERM)
        }
    }

    /// The process of a living task.
    fn target_task(&self, task: &Task, id: u64) -> Result<(TaskId, TaskId), Errno> {
        let id = id as i32;
        if id <= 0 {
            return Err(Errno::EINVAL);
        }
        let id = id as TaskId;
        if id == task.id {
            return Ok((task.process, id));
        }
        let found = self.tasks.get(&id).ok_or(Errno::ESRCH)?;
        Ok((found.process, id))
    }

    pub(super) fn sys_tkill(&mut self, task: &Task, target: u64, signal: u64) -> SyscallResult {
        let (process, target) = self.target_task(task, target)?;
        let signal = signal_or_probe(signal)?;
        self.check_permission(task, process, signal)?;
        if let Some(number) = signal {
            let info = SignalInfo::user(number, SI_TKILL, task);
            self.send_to_task(process, target, info)?;
        }
        Ok(0)
    }

    pub(super) fn sys_tgkill(
        &mut self,
        task: &Task,
        process: u64,
        target: u64,
        signal: u64,
    ) -> SyscallResult {
        self.check_thread_group(task, process, target)?;
        self.sys_tkill(task, target, signal)
    }

    fn check_thread_group(&self, task: &Task, process: u64, target: u64) -> Result<(), Errno> {
        if process as i32 <= 0 {
            return Err(Errno::EINVAL);
        }
        let (actual, _) = self.target_task(task, target)?;
        if actual != process as u32 {
            return Err(Errno::ESRCH);
        }
        Ok(())
    }

    /// The `siginfo_t` a program wants to send. Only to itself may it claim to be the kernel or
    /// `kill`.
    fn read_signal_info(
        &mut self,
        task: &Task,
        at: u64,
        signal: Option<u8>,
        to_self: bool,
    ) -> Result<SignalInfo, Errno> {
        let mut info = SignalInfo::kernel(0);
        self.read(task, at, &mut info.bytes)?;
        info.bytes[..4].copy_from_slice(&(signal.unwrap_or(0) as u32).to_le_bytes());
        if !to_self && (info.code() >= 0 || info.code() == SI_TKILL) {
            return Err(Errno::EPERM);
        }
        Ok(info)
    }

    pub(super) fn sys_rt_sigqueueinfo(
        &mut self,
        task: &Task,
        process: u64,
        signal: u64,
        at: u64,
    ) -> SyscallResult {
        let signal = signal_or_probe(signal);
        let process = process as TaskId;
        let known = signal.unwrap_or(None);
        let info = self.read_signal_info(task, at, known, process == task.process)?;
        if !self.processes.contains_key(&process) {
            return Err(Errno::ESRCH.into());
        }
        let signal = signal?;
        self.check_permission(task, process, signal)?;
        if signal.is_some() {
            self.send_to_process(process, info)?;
        }
        Ok(0)
    }

    pub(super) fn sys_rt_tgsigqueueinfo(
        &mut self,
        task: &Task,
        process: u64,
        target: u64,
        signal: u64,
        at: u64,
    ) -> SyscallResult {
        let signal = signal_or_probe(signal);
        if process as i32 <= 0 || target as i32 <= 0 {
            return Err(Errno::EINVAL.into());
        }
        let known = signal.unwrap_or(None);
        let info = self.read_signal_info(task, at, known, process as u32 == task.process)?;
        self.check_thread_group(task, process, target)?;
        let signal = signal?;
        self.check_permission(task, process as u32, signal)?;
        if signal.is_some() {
            self.send_to_task(process as u32, target as u32, info)?;
        }
        Ok(0)
    }

    pub(super) fn sys_signalfd4(
        &mut self,
        task: &Task,
        descriptor: u64,
        mask: u64,
        set_size: u64,
        flags: u64,
    ) -> SyscallResult {
        check_set_size(set_size)?;
        let mask = self.read_signal_set(task, mask)?;
        if flags & !((O_NONBLOCK | O_CLOEXEC) as u64) != 0 {
            return Err(Errno::EINVAL.into());
        }
        if descriptor as i32 != -1 {
            let file = task.files.lock().unwrap().get(descriptor as u32)?;
            let signals = file.object.signal_file().ok_or(Errno::EINVAL)?;
            signals.set_mask(mask);
            return Ok(descriptor as u32 as u64);
        }
        let process = self.processes.get(&task.process).ok_or(Errno::ESRCH)?;
        let object = SignalFile {
            pending: process.signals.pending.clone(),
            mask: Mutex::new(mask.without(SignalSet::UNBLOCKABLE)),
        };
        let status = O_RDWR | flags as u32 & O_NONBLOCK;
        let file = OpenFile::new(Box::new(object), b"", status);
        let close_on_exec = flags & O_CLOEXEC as u64 != 0;
        let mut files = task.files.lock().unwrap();
        Ok(files.insert(file, close_on_exec, 0)? as u64)
    }
}
