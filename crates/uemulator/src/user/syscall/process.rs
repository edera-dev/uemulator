//! Tasks and processes.

use super::{SyscallEnd, SyscallResult};
use crate::cpu::{SEG_FS, SEG_GS};
use crate::user::UserExit;
use crate::user::errno::Errno;
use crate::user::kernel::Kernel;
use crate::user::task::Task;

const ARCH_SET_GS: u64 = 0x1001;
const ARCH_SET_FS: u64 = 0x1002;
const ARCH_GET_FS: u64 = 0x1003;
const ARCH_GET_GS: u64 = 0x1004;

impl Kernel {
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
}
