//! The life of tasks and processes: `clone`, the end of either, and what a parent learns of it.

use core::sync::atomic::Ordering;

use super::UserExit;
use super::context::Context;
use super::errno::Errno;
use super::futex::MATCH_ANY;
use super::kernel::Kernel;
use super::signal::{
    CLD_CONTINUED, CLD_EXITED, CLD_KILLED, CLD_STOPPED, SA_NOCLDSTOP, SA_NOCLDWAIT, SIG_IGN,
    SIGCHLD, SIGCONT, SIGHUP, SignalAction, SignalHandlers, SignalInfo,
};
use super::task::{ChildChange, Process, Shared, Task, TaskId, Usage, shared};
#[cfg(freestanding)]
use crate::prelude::*;

/// The parent of the first process, which nobody sees running. It takes in orphans and never
/// waits, so they leave no zombies.
pub(crate) const INIT: TaskId = 1;
/// Not 1: programs that find themselves to be init behave differently.
pub(crate) const FIRST_PROCESS: TaskId = 2;
/// Linux's `pid_max` on 64-bit machines, and the most it lets robust futexes hold.
const TASK_ID_LIMIT: TaskId = 1 << 22;
/// Ids start over from here, as on Linux.
const FIRST_REUSED_ID: TaskId = 300;

pub(crate) const CLONE_VM: u64 = 0x100;
pub(crate) const CLONE_FS: u64 = 0x200;
pub(crate) const CLONE_FILES: u64 = 0x400;
pub(crate) const CLONE_SIGHAND: u64 = 0x800;
pub(crate) const CLONE_PIDFD: u64 = 0x1000;
pub(crate) const CLONE_PTRACE: u64 = 0x2000;
pub(crate) const CLONE_VFORK: u64 = 0x4000;
pub(crate) const CLONE_PARENT: u64 = 0x8000;
pub(crate) const CLONE_THREAD: u64 = 0x1_0000;
pub(crate) const CLONE_NEWNS: u64 = 0x2_0000;
pub(crate) const CLONE_SYSVSEM: u64 = 0x4_0000;
pub(crate) const CLONE_SETTLS: u64 = 0x8_0000;
pub(crate) const CLONE_PARENT_SETTID: u64 = 0x10_0000;
pub(crate) const CLONE_CHILD_CLEARTID: u64 = 0x20_0000;
pub(crate) const CLONE_DETACHED: u64 = 0x40_0000;
pub(crate) const CLONE_UNTRACED: u64 = 0x80_0000;
pub(crate) const CLONE_CHILD_SETTID: u64 = 0x100_0000;
pub(crate) const CLONE_IO: u64 = 0x8000_0000;
pub(crate) const CLONE_CLEAR_SIGHAND: u64 = 0x1_0000_0000;

/// `clone`'s arguments, already checked.
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct CloneRequest {
    pub flags: u64,
    pub exit_signal: u8,
    /// The child's `rsp`; 0 keeps the caller's.
    pub stack: u64,
    pub parent_tid: u64,
    /// Where CLONE_PIDFD puts the descriptor.
    pub process_descriptor: u64,
    pub child_tid: u64,
    pub thread_pointer: u64,
}

fn ignores_children(handlers: &SignalHandlers) -> bool {
    handlers
        .actions
        .get(SIGCHLD as usize - 1)
        .is_some_and(|action| action.handler == SIG_IGN || action.flags & SA_NOCLDWAIT != 0)
}

/// Handlers go, their code being gone; signals that were ignored stay so unless `all`.
pub(crate) fn reset_handlers(handlers: &Shared<SignalHandlers>, all: bool) -> SignalHandlers {
    let mut handlers = handlers.lock().unwrap().clone();
    for action in &mut handlers.actions {
        let ignored = action.handler == SIG_IGN && !all;
        *action = SignalAction::default();
        if ignored {
            action.handler = SIG_IGN;
        }
    }
    handlers
}

impl Kernel {
    fn is_id_used(&self, id: TaskId) -> bool {
        self.processes.iter().any(|(&process, state)| {
            process == id || state.group == id || state.session == id || state.tasks.contains(&id)
        })
    }

    fn allocate_id(&mut self) -> Result<TaskId, Errno> {
        for _ in 0..TASK_ID_LIMIT {
            let id = self.next_id;
            self.next_id += 1;
            if self.next_id >= TASK_ID_LIMIT {
                self.next_id = FIRST_REUSED_ID;
                self.ids_wrapped = true;
            }
            if !self.ids_wrapped || !self.is_id_used(id) {
                return Ok(id);
            }
        }
        Err(Errno::EAGAIN)
    }

    /// Makes a copy of the running task, which sleeps afterwards if this is a `vfork`.
    pub fn create_task(
        &mut self,
        task: &mut Task,
        request: &CloneRequest,
    ) -> Result<TaskId, Errno> {
        let has = |flag| request.flags & flag != 0;
        // Before the address space, whose pages somebody has to give back.
        let id = self.allocate_id()?;
        let address_space = if has(CLONE_VM) {
            task.address_space.clone()
        } else {
            let space = task.address_space.lock().unwrap();
            let copy = space.duplicate(&mut self.memory).ok_or(Errno::ENOMEM)?;
            shared(copy)
        };
        let mut child = Box::new(task.clone());
        child.id = id;
        child.context = self.context_after_call(0);
        child.address_space = address_space;
        if request.stack != 0 {
            child.context.gpr[crate::cpu::GPR_RSP] = request.stack;
        }
        if has(CLONE_SETTLS) {
            child.context.fs_base = request.thread_pointer;
        }
        if !has(CLONE_FILES) {
            child.files = shared(task.files.lock().unwrap().clone());
        }
        if !has(CLONE_FS) {
            child.filesystem = shared(task.filesystem.lock().unwrap().clone());
        }
        if has(CLONE_CLEAR_SIGHAND) {
            child.signal_handlers = shared(reset_handlers(&task.signal_handlers, true));
        } else if !has(CLONE_SIGHAND) {
            child.signal_handlers = shared(task.signal_handlers.lock().unwrap().clone());
        }
        child.signals = task.signals.for_clone(!has(CLONE_VM) || has(CLONE_VFORK));
        child.wait = None;
        child.resumed = None;
        child.sleep_deadline_ns = None;
        child.transferred = 0;
        child.opened_fifo = None;
        child.clear_child_tid = if has(CLONE_CHILD_CLEARTID) {
            request.child_tid
        } else {
            0
        };
        child.usage = Usage::default();
        child.awaits_child = false;
        child.vfork_child = None;
        child.futex = None;
        child.robust_list = 0;
        child.parent_death_signal = 0;
        child.vfork_parent = has(CLONE_VFORK).then_some(task.id);
        if has(CLONE_THREAD) {
            if let Some(process) = self.processes.get_mut(&task.process) {
                process.tasks.push(id);
            }
        } else {
            child.process = id;
            self.create_process(task, &child, request);
        }
        // Linux does not report a failure to store either.
        if has(CLONE_PARENT_SETTID) {
            let _ = self.write(task, request.parent_tid, &id.to_le_bytes());
        }
        if has(CLONE_CHILD_SETTID) {
            let _ = self.write(&child, request.child_tid, &id.to_le_bytes());
        }
        self.tasks.insert(id, child);
        self.make_ready(id);
        Ok(id)
    }

    fn create_process(&mut self, task: &Task, child: &Task, request: &CloneRequest) {
        let mut process = Process::new(child.id, task.process, child.signal_handlers.clone());
        process.creator = task.id;
        process.exit_signal = request.exit_signal;
        process.name = child.name.clone();
        process.user = child.credentials.user.real;
        if let Some(maker) = self.processes.get(&task.process) {
            process.group = maker.group;
            process.session = maker.session;
            process.executable = maker.executable.clone();
            process.command_line = maker.command_line.clone();
            process.limits = maker.limits;
            process.is_dumpable = maker.is_dumpable;
            if request.flags & CLONE_PARENT != 0 {
                process.parent = maker.parent;
                process.creator = maker.creator;
                process.exit_signal = maker.exit_signal;
            }
        }
        self.processes.insert(child.id, process);
    }

    /// The running task's registers as its system call leaves them when it returns `value`.
    fn context_after_call(&mut self, value: u64) -> Context {
        let mut context = Context::save(&self.memory.cpu);
        context.finish_call(value);
        context
    }

    /// Ends the running task only. The caller returns `SyscallEnd::Exited`.
    pub fn exit_task(&mut self, task: &mut Task, exit: UserExit) {
        let Some(process) = self.processes.get_mut(&task.process) else {
            return;
        };
        if process.tasks.iter().all(|&id| id == task.id) {
            let exit = process.leader_exit.take().unwrap_or(exit);
            return self.exit_process(task, exit);
        }
        process.tasks.retain(|&id| id != task.id);
        let mut pending = process.signals.pending.lock().unwrap();
        pending.discard_task(task.id);
        drop(pending);
        if task.id == task.process {
            process.leader_exit = Some(exit);
        }
        self.leave(task);
    }

    /// Ends the running task's whole process. The caller returns `SyscallEnd::Exited`.
    pub fn exit_process(&mut self, task: &mut Task, exit: UserExit) {
        self.kill_other_tasks(task);
        self.leave(task);
        self.finish_process(task.process, exit);
    }

    /// Ends a process that the running task is not in.
    pub fn kill_process(&mut self, id: TaskId, exit: UserExit) {
        self.kill_tasks(id, None);
        self.finish_process(id, exit);
    }

    /// Ends the other tasks of the running task's process.
    pub fn kill_other_tasks(&mut self, task: &Task) {
        self.kill_tasks(task.process, Some(task.id));
    }

    fn kill_tasks(&mut self, process: TaskId, survivor: Option<TaskId>) {
        let Some(process) = self.processes.get_mut(&process) else {
            return;
        };
        let mut victims = core::mem::take(&mut process.tasks);
        process.tasks = survivor.into_iter().collect();
        process.held.clear();
        victims.retain(|&id| Some(id) != survivor);
        for id in victims {
            if let Some(mut victim) = self.remove_task(id) {
                self.leave(&mut victim);
                self.release_memory(&victim);
            }
        }
    }

    /// What a task owes others when it goes. Its descriptors close when it is dropped, its memory
    /// goes with `release_memory`.
    fn leave(&mut self, task: &mut Task) {
        self.release_address_users(task);
        if let Some(process) = self.processes.get_mut(&task.process) {
            process.usage += task.usage;
        }
    }

    /// Tells those who share the task's memory that it does so no longer: `vfork`'s parent and
    /// whoever joins the thread.
    pub fn release_address_users(&mut self, task: &mut Task) {
        self.release_robust_list(task);
        let clear_child_tid = core::mem::take(&mut task.clear_child_tid);
        // Linux leaves the memory alone when nobody else could look at it.
        if clear_child_tid != 0 && crate::sync::Arc::strong_count(&task.address_space) > 1 {
            let _ = self.write(task, clear_child_tid, &0u32.to_le_bytes());
            if let Ok(key) = self.futex_key(task, clear_child_tid, false) {
                self.wake_futex(key, 1, MATCH_ANY);
            }
        }
        if let Some(parent) = task.vfork_parent.take() {
            self.wake(parent);
        }
    }

    /// Frees the task's address space unless another task uses it. The task must not run again
    /// on it.
    pub fn release_memory(&mut self, task: &Task) {
        if crate::sync::Arc::strong_count(&task.address_space) == 1 {
            let mut space = task.address_space.lock().unwrap();
            space.destroy(&mut self.memory);
        }
    }

    /// Turns a process without tasks into a zombie, or removes it if nobody will wait for it.
    fn finish_process(&mut self, id: TaskId, exit: UserExit) {
        if let Some(process) = self.processes.get_mut(&id) {
            process.tasks.clear();
            process.held.clear();
            process.stopped = None;
            process.unreported = None;
            process.exit = Some(exit.clone());
            process.has_ended.store(true, Ordering::Relaxed);
        }
        self.reparent_children(id);
        if id == FIRST_PROCESS {
            self.exit = Some(exit.clone());
        }
        self.child_changed(id, ChildChange::Ended(exit));
        self.remove_unwanted_zombie(id);
    }

    fn remove_unwanted_zombie(&mut self, id: TaskId) {
        let Some(process) = self.processes.get(&id) else {
            return;
        };
        let wanted = self.processes.get(&process.parent).is_some_and(|parent| {
            process.exit_signal != SIGCHLD
                || !ignores_children(&parent.signal_handlers.lock().unwrap())
        });
        if process.exit.is_some() && !wanted {
            self.processes.remove(&id);
        }
    }

    fn reparent_children(&mut self, id: TaskId) {
        let children: Vec<TaskId> = self
            .processes
            .iter()
            .filter(|(_, process)| process.parent == id)
            .map(|(&child, _)| child)
            .collect();
        let mut reaper = self
            .processes
            .get(&id)
            .map_or(INIT, |process| process.parent);
        while let Some(process) = self.processes.get(&reaper) {
            if process.child_subreaper && process.exit.is_none() {
                break;
            }
            reaper = process.parent;
        }
        for child in children {
            self.tell_of_parent_death(id, child);
            let Some(process) = self.processes.get_mut(&child) else {
                continue;
            };
            process.parent = reaper;
            process.creator = reaper;
            process.exit_signal = SIGCHLD;
            if let Some(exit) = process.exit.clone() {
                self.child_changed(child, ChildChange::Ended(exit));
                self.remove_unwanted_zombie(child);
            }
            self.resume_orphaned_group(child);
        }
        self.resume_orphaned_group(id);
    }

    /// Whether nobody is left who could continue a stopped job: no living member of the group has
    /// a parent elsewhere in the session.
    pub fn is_group_orphaned(&self, group: TaskId) -> bool {
        !self.processes.values().any(|process| {
            process.group == group
                && process.exit.is_none()
                && self.processes.get(&process.parent).is_some_and(|parent| {
                    parent.group != group
                        && parent.session == process.session
                        && parent.exit.is_none()
                })
        })
    }

    /// POSIX, `_exit`: a process whose end orphans a group with stopped members wakes them with
    /// SIGHUP and SIGCONT.
    fn resume_orphaned_group(&mut self, member: TaskId) {
        let Some(group) = self.processes.get(&member).map(|process| process.group) else {
            return;
        };
        let has_stopped = |process: &Process| process.group == group && process.stopped.is_some();
        if self.processes.values().any(has_stopped) && self.is_group_orphaned(group) {
            let _ = self.send_to_group(group, SignalInfo::kernel(SIGHUP));
            let _ = self.send_to_group(group, SignalInfo::kernel(SIGCONT));
        }
    }

    /// PR_SET_PDEATHSIG of the tasks of `child`.
    fn tell_of_parent_death(&mut self, parent: TaskId, child: TaskId) {
        let Some(process) = self.processes.get(&child) else {
            return;
        };
        let signals: Vec<u8> = process
            .tasks
            .iter()
            .filter_map(|id| self.tasks.get(id))
            .map(|task| task.parent_death_signal)
            .filter(|&number| number != 0)
            .collect();
        for number in signals {
            let _ = self.send_to_process(child, SignalInfo::parent_died(number, parent));
        }
    }

    /// Called whenever a process ends, stops or goes on, after its state says so.
    fn child_changed(&mut self, child: TaskId, change: ChildChange) {
        let Some(process) = self.processes.get(&child) else {
            return;
        };
        let parent = process.parent;
        let (number, code, status) = match change {
            ChildChange::Ended(UserExit::Exited(status)) => {
                (process.exit_signal, CLD_EXITED, status)
            }
            ChildChange::Ended(UserExit::Signaled(signal)) => {
                (process.exit_signal, CLD_KILLED, signal)
            }
            ChildChange::Stopped(signal) => (SIGCHLD, CLD_STOPPED, signal),
            ChildChange::Continued => (SIGCHLD, CLD_CONTINUED, SIGCONT),
        };
        let ends = matches!(code, CLD_EXITED | CLD_KILLED);
        let is_wanted = number != 0
            && self.processes.get(&parent).is_some_and(|parent| {
                let action = parent.signal_handlers.lock().unwrap().action(SIGCHLD);
                ends || action.flags & SA_NOCLDSTOP == 0
            });
        if is_wanted {
            let info = SignalInfo::child(number, code, child, process, status);
            let _ = self.send_to_process(parent, info);
        }
        self.wake_waiting_parent(parent);
    }

    fn wake_waiting_parent(&mut self, parent: TaskId) {
        let tasks = self
            .processes
            .get(&parent)
            .map(|parent| parent.tasks.clone());
        for id in tasks.unwrap_or_default() {
            if self.tasks.get(&id).is_some_and(|task| task.awaits_child) {
                self.wake(id);
            }
        }
    }

    /// Keeps a process's tasks from running until `continue_process`. If the running task is one
    /// of them its turn has to end too: return `Turn::Preempted`.
    pub fn stop_process(&mut self, id: TaskId, signal: u8) {
        let Some(process) = self.processes.get_mut(&id) else {
            return;
        };
        if process.exit.is_some() || process.stopped.is_some() {
            return;
        }
        process.stopped = Some(signal);
        process.unreported = Some(ChildChange::Stopped(signal));
        self.child_changed(id, ChildChange::Stopped(signal));
    }

    pub fn continue_process(&mut self, id: TaskId) {
        let Some(process) = self.processes.get_mut(&id) else {
            return;
        };
        if process.stopped.take().is_none() {
            return;
        }
        process.unreported = Some(ChildChange::Continued);
        for task in core::mem::take(&mut process.held) {
            self.make_ready(task);
        }
        self.child_changed(id, ChildChange::Continued);
    }

    /// Removes a zombie and gives what it used to its parent.
    pub fn reap(&mut self, child: TaskId) {
        let Some(process) = self.processes.remove(&child) else {
            return;
        };
        if let Some(parent) = self.processes.get_mut(&process.parent) {
            parent.children_usage += process.usage;
            parent.children_usage += process.children_usage;
        }
    }
}
