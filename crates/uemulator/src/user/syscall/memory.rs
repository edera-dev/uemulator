//! `mmap` and its relatives.

use super::SyscallResult;
use crate::user::address_space::{Backing, MapRequest, Protection, page_up};
use crate::user::errno::Errno;
use crate::user::kernel::Kernel;
use crate::user::memory::PAGE_MASK;
use crate::user::task::Task;

const PROT_READ: u64 = 1;
const PROT_WRITE: u64 = 2;
const PROT_EXEC: u64 = 4;
const MAP_SHARED: u64 = 1;
const MAP_PRIVATE: u64 = 2;
const MAP_SHARED_VALIDATE: u64 = 3;
const MAP_TYPE: u64 = 0xf;
const MAP_FIXED: u64 = 0x10;
const MAP_ANONYMOUS: u64 = 0x20;
const MAP_FIXED_NOREPLACE: u64 = 0x10_0000;

fn protection(bits: u64) -> Protection {
    Protection {
        read: bits & PROT_READ != 0,
        write: bits & PROT_WRITE != 0,
        execute: bits & PROT_EXEC != 0,
    }
}

impl Kernel {
    pub(super) fn sys_mmap(&mut self, task: &Task, arguments: [u64; 6]) -> SyscallResult {
        let [address, length, bits, flags, fd, offset] = arguments;
        let shared = match flags & MAP_TYPE {
            MAP_SHARED | MAP_SHARED_VALIDATE => true,
            MAP_PRIVATE => false,
            _ => return Err(Errno::EINVAL.into()),
        };
        let backing = if flags & MAP_ANONYMOUS != 0 {
            Backing::Anonymous
        } else {
            if offset & PAGE_MASK != 0 {
                return Err(Errno::EINVAL.into());
            }
            let file = self.file(task, fd)?;
            Backing::File { file, offset }
        };
        let mut space = task.address_space.lock().unwrap();
        if flags & MAP_FIXED_NOREPLACE != 0 {
            let end = page_up(length)
                .and_then(|length| address.checked_add(length))
                .ok_or(Errno::ENOMEM)?;
            if !space.is_free(address, end) {
                return Err(Errno::EEXIST.into());
            }
        }
        let request = MapRequest {
            address,
            fixed: flags & (MAP_FIXED | MAP_FIXED_NOREPLACE) != 0,
            length,
            protection: protection(bits),
            shared,
            backing,
        };
        Ok(space.map(&mut self.memory, request)?)
    }

    pub(super) fn sys_munmap(&mut self, task: &Task, start: u64, length: u64) -> SyscallResult {
        let mut space = task.address_space.lock().unwrap();
        space.unmap(&mut self.memory, start, length)?;
        Ok(0)
    }

    pub(super) fn sys_mprotect(
        &mut self,
        task: &Task,
        start: u64,
        length: u64,
        bits: u64,
    ) -> SyscallResult {
        let mut space = task.address_space.lock().unwrap();
        space.protect(&mut self.memory, start, length, protection(bits))?;
        Ok(0)
    }

    /// Returns the break as it is afterwards: unlike the C library's `brk`, it reports failure by
    /// not moving.
    pub(super) fn sys_brk(&mut self, task: &Task, wanted: u64) -> SyscallResult {
        let mut space = task.address_space.lock().unwrap();
        let (Some(old_end), Some(new_end)) = (page_up(space.break_end), page_up(wanted)) else {
            return Ok(space.break_end);
        };
        if wanted < space.break_start {
            return Ok(space.break_end);
        }
        if new_end > old_end {
            if !space.is_free(old_end, new_end) {
                return Ok(space.break_end);
            }
            let request = MapRequest {
                address: old_end,
                fixed: true,
                length: new_end - old_end,
                protection: Protection::READ_WRITE,
                shared: false,
                backing: Backing::Anonymous,
            };
            if space.map(&mut self.memory, request).is_err() {
                return Ok(space.break_end);
            }
        } else if new_end < old_end {
            space.unmap(&mut self.memory, new_end, old_end - new_end)?;
        }
        space.break_end = wanted;
        Ok(wanted)
    }
}
