//! What a program asks about the system.

use super::SyscallResult;
#[cfg(freestanding)]
use crate::prelude::*;
use crate::user::kernel::Kernel;
use crate::user::task::Task;

const UTSNAME_FIELD: usize = 65;
/// glibc refuses to start on a kernel older than it was built for.
pub(crate) const RELEASE: &[u8] = b"6.12.0-uemulator";
pub(crate) const VERSION: &[u8] = b"#1 SMP";
pub(crate) const NODE_NAME: &[u8] = b"uemulator";
const MAX_RANDOM: u64 = 1 << 20;

impl Kernel {
    pub(super) fn sys_uname(&mut self, task: &Task, at: u64) -> SyscallResult {
        let fields: [&[u8]; 6] = [b"Linux", NODE_NAME, RELEASE, VERSION, b"x86_64", b"(none)"];
        let mut bytes = vec![0; UTSNAME_FIELD * fields.len()];
        for (index, field) in fields.iter().enumerate() {
            bytes[index * UTSNAME_FIELD..][..field.len()].copy_from_slice(field);
        }
        self.write(task, at, &bytes)?;
        Ok(0)
    }

    pub(super) fn sys_getrandom(
        &mut self,
        task: &Task,
        at: u64,
        size: u64,
        _flags: u64,
    ) -> SyscallResult {
        let mut bytes = vec![0; size.min(MAX_RANDOM) as usize];
        self.host.random(&mut bytes);
        self.write(task, at, &bytes)?;
        Ok(bytes.len() as u64)
    }

    pub(super) fn log_unimplemented(&mut self, number: u64, arguments: [u64; 6]) {
        let rip = self.memory.cpu.rip;
        self.host.log(&format!(
            "system call {number} is not implemented (arguments {arguments:x?}, at {rip:#x})"
        ));
    }
}
