//! PID file descriptors.

use super::SyscallResult;
use super::signal::signal_or_probe;
#[cfg(freestanding)]
use crate::prelude::*;
use crate::sync::Arc;
use crate::user::errno::Errno;
use crate::user::file::{O_NONBLOCK, O_RDWR, OpenFile};
use crate::user::kernel::Kernel;
use crate::user::pidfd::ProcessFile;
use crate::user::signal::{SI_USER, SignalInfo};
use crate::user::task::{Task, TaskId};

impl Kernel {
    /// Always close-on-exec, as Linux makes them.
    pub(super) fn open_process(
        &mut self,
        task: &Task,
        process: TaskId,
        flags: u32,
    ) -> Result<u32, Errno> {
        let has_ended = match self.processes.get(&process) {
            Some(process) => process.has_ended.clone(),
            None => return Err(Errno::ESRCH),
        };
        let object = ProcessFile { process, has_ended };
        let file = OpenFile::new(Box::new(object), b"", O_RDWR | flags);
        task.files.lock().unwrap().insert(file, true, 0)
    }

    /// The process a descriptor stands for; EBADF if it is another kind of descriptor.
    pub(super) fn process_behind(
        &self,
        task: &Task,
        descriptor: u64,
    ) -> Result<(TaskId, Arc<OpenFile>), Errno> {
        let file = self.file(task, descriptor)?;
        let process = file.object.process().ok_or(Errno::EBADF)?;
        Ok((process, file))
    }

    pub(super) fn sys_pidfd_open(&mut self, task: &Task, id: u64, flags: u64) -> SyscallResult {
        let id = id as i32;
        let flags = flags as u32;
        if id <= 0 || flags & !O_NONBLOCK != 0 {
            return Err(Errno::EINVAL.into());
        }
        let id = id as TaskId;
        if !self.processes.contains_key(&id) && (self.tasks.contains_key(&id) || task.id == id) {
            // A thread that is not its process's first.
            return Err(Errno::EINVAL.into());
        }
        Ok(self.open_process(task, id, flags)? as u64)
    }

    pub(super) fn sys_pidfd_send_signal(
        &mut self,
        task: &Task,
        descriptor: u64,
        signal: u64,
        information: u64,
        flags: u64,
    ) -> SyscallResult {
        if flags as u32 != 0 {
            return Err(Errno::EINVAL.into());
        }
        let (process, file) = self.process_behind(task, descriptor)?;
        // Once it is waited for, its id says nothing any more.
        if file.object.poll() != Default::default() && self.is_reaped(process) {
            return Err(Errno::ESRCH.into());
        }
        if information != 0 {
            return self.sys_rt_sigqueueinfo(task, process as u64, signal, information);
        }
        let signal = signal_or_probe(signal)?;
        self.check_permission(task, process, signal)?;
        if let Some(number) = signal {
            self.send_to_process(process, SignalInfo::user(number, SI_USER, task))?;
        }
        Ok(0)
    }

    /// Whether the process that had this id and has ended is gone altogether.
    fn is_reaped(&self, id: TaskId) -> bool {
        self.processes
            .get(&id)
            .is_none_or(|process| process.exit.is_none())
    }

    pub(super) fn sys_pidfd_getfd(
        &mut self,
        task: &Task,
        descriptor: u64,
        wanted: u64,
        flags: u64,
    ) -> SyscallResult {
        if flags as u32 != 0 {
            return Err(Errno::EINVAL.into());
        }
        let (process, _) = self.process_behind(task, descriptor)?;
        let files = if process == task.process {
            task.files.clone()
        } else {
            let process = self.processes.get(&process).ok_or(Errno::ESRCH)?;
            let other = process.tasks.iter().find_map(|id| self.tasks.get(id));
            let other = other.ok_or(Errno::ESRCH)?;
            if other.credentials.user.real != task.credentials.user.effective
                && task.credentials.user.effective != crate::user::credentials::ROOT
            {
                return Err(Errno::EPERM.into());
            }
            other.files.clone()
        };
        let file = files.lock().unwrap().get(wanted as u32)?;
        Ok(task.files.lock().unwrap().insert(file, true, 0)? as u64)
    }
}
