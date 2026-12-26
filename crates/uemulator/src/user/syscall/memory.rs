//! `mmap` and its relatives.

use super::SyscallResult;
#[cfg(freestanding)]
use crate::prelude::*;
use crate::sync::{Arc, Mutex};
use crate::user::address_space::{
    AccessFault, AddressSpace, Backing, Destination, MapRequest, OnFork, Protection, USER_END,
    page_up,
};
use crate::user::errno::Errno;
use crate::user::file::{O_ACCMODE, O_RDWR, O_WRONLY, OpenFile};
use crate::user::host::FileKind;
use crate::user::kernel::Kernel;
use crate::user::memory::{PAGE_BYTES, PAGE_MASK};
use crate::user::memory_file::{MemoryFile, SEAL_WRITE};
use crate::user::task::{Shared, Task};

const PROT_READ: u64 = 1;
const PROT_WRITE: u64 = 2;
const PROT_EXEC: u64 = 4;
/// Meant for semaphores, and without effect since they work everywhere.
const PROT_SEM: u64 = 8;
const PROT_GROWSDOWN: u64 = 0x0100_0000;
const PROT_ALL: u64 = PROT_READ | PROT_WRITE | PROT_EXEC | PROT_SEM;
const MAP_SHARED: u64 = 1;
const MAP_PRIVATE: u64 = 2;
const MAP_SHARED_VALIDATE: u64 = 3;
const MAP_TYPE: u64 = 0xf;
const MAP_FIXED: u64 = 0x10;
const MAP_ANONYMOUS: u64 = 0x20;
const MAP_32BIT: u64 = 0x40;
const MAP_GROWSDOWN: u64 = 0x100;
const MAP_LOCKED: u64 = 0x2000;
const MAP_NORESERVE: u64 = 0x4000;
const MAP_POPULATE: u64 = 0x8000;
const MAP_NONBLOCK: u64 = 0x1_0000;
const MAP_HUGETLB: u64 = 0x4_0000;
const MAP_SYNC: u64 = 0x8_0000;
const MAP_FIXED_NOREPLACE: u64 = 0x10_0000;

const MREMAP_MAYMOVE: u64 = 1;
const MREMAP_FIXED: u64 = 2;
const MREMAP_DONTUNMAP: u64 = 4;

const MS_ASYNC: u64 = 1;
const MS_INVALIDATE: u64 = 2;
const MS_SYNC: u64 = 4;

const MLOCK_ONFAULT: u64 = 1;
const MCL_CURRENT: u64 = 1;
const MCL_FUTURE: u64 = 2;
const MCL_ONFAULT: u64 = 4;

const MFD_CLOEXEC: u64 = 1;
const MFD_ALLOW_SEALING: u64 = 2;
const MFD_NOEXEC_SEAL: u64 = 8;
const MFD_EXEC: u64 = 0x10;
/// NAME_MAX less the "memfd:" that Linux puts in front.
const MAX_MEMORY_FILE_NAME: usize = 249;

/// /dev/zero in Linux's encoding of device numbers: 1, 5.
const ZERO_DEVICE: u64 = 0x105;

mod advice {
    pub const NORMAL: u64 = 0;
    pub const RANDOM: u64 = 1;
    pub const SEQUENTIAL: u64 = 2;
    pub const WILL_NEED: u64 = 3;
    pub const DONT_NEED: u64 = 4;
    pub const FREE: u64 = 8;
    pub const DONT_FORK: u64 = 10;
    pub const DO_FORK: u64 = 11;
    pub const HUGE_PAGE: u64 = 14;
    pub const NO_HUGE_PAGE: u64 = 15;
    pub const DONT_DUMP: u64 = 16;
    pub const DO_DUMP: u64 = 17;
    pub const WIPE_ON_FORK: u64 = 18;
    pub const KEEP_ON_FORK: u64 = 19;
    pub const COLD: u64 = 20;
    pub const PAGE_OUT: u64 = 21;
    pub const POPULATE_READ: u64 = 22;
    pub const POPULATE_WRITE: u64 = 23;
}

fn protection(bits: u64) -> Protection {
    Protection {
        read: bits & PROT_READ != 0,
        write: bits & PROT_WRITE != 0,
        execute: bits & PROT_EXEC != 0,
    }
}

/// The end of `length` bytes, rounded up to pages, at `start`.
fn range_end(start: u64, length: u64, overflow: Errno) -> Result<u64, Errno> {
    if start & PAGE_MASK != 0 {
        return Err(Errno::EINVAL);
    }
    page_up(length)
        .and_then(|length| start.checked_add(length))
        .ok_or(overflow)
}

impl Kernel {
    pub(super) fn sys_mmap(&mut self, task: &Task, arguments: [u64; 6]) -> SyscallResult {
        let [address, length, bits, flags, fd, offset] = arguments;
        if offset & PAGE_MASK != 0 {
            return Err(Errno::EINVAL.into());
        }
        let file = if flags & MAP_ANONYMOUS != 0 {
            None
        } else {
            Some(self.file(task, fd)?)
        };
        if length == 0 {
            return Err(Errno::EINVAL.into());
        }
        let length = page_up(length)
            .filter(|&length| length <= USER_END)
            .ok_or(Errno::ENOMEM)?;
        offset.checked_add(length).ok_or(Errno::EOVERFLOW)?;
        let shared = match flags & MAP_TYPE {
            MAP_SHARED_VALIDATE if flags & MAP_SYNC != 0 => return Err(Errno::EOPNOTSUPP.into()),
            MAP_SHARED | MAP_SHARED_VALIDATE => true,
            MAP_PRIVATE => false,
            _ => return Err(Errno::EINVAL.into()),
        };
        if flags & MAP_HUGETLB != 0 {
            // As on a system that has none set aside.
            return Err(Errno::ENOMEM.into());
        }
        let protection = protection(bits);
        let file = match file {
            Some(file) => mappable(file, shared, protection)?,
            None => None,
        };
        let grows_down = flags & MAP_GROWSDOWN != 0;
        if grows_down && (shared || file.is_some()) {
            return Err(Errno::EINVAL.into());
        }
        // Linux's heuristic overcommit: a mapping that can never be filled is refused, and
        // nothing else is.
        let is_charged = shared || protection.write;
        if file.is_none()
            && is_charged
            && flags & MAP_NORESERVE == 0
            && length > self.memory.total_bytes()
        {
            return Err(Errno::ENOMEM.into());
        }
        let backing = match file {
            Some(file) => Backing::File { file, offset },
            None if shared => Backing::File {
                file: self.memory_file(b"/dev/zero (deleted)", length, false),
                offset: 0,
            },
            None => Backing::Anonymous,
        };
        let mut space = task.address_space.lock().unwrap();
        let mut address = address;
        let mut fixed = flags & MAP_FIXED != 0;
        if flags & MAP_FIXED_NOREPLACE != 0 {
            let end = range_end(address, length, Errno::ENOMEM)?;
            if !space.is_free(address, end) {
                return Err(Errno::EEXIST.into());
            }
            fixed = true;
        }
        if flags & MAP_32BIT != 0 && !fixed {
            address = space.find_free_low(length).ok_or(Errno::ENOMEM)?;
        }
        let request = MapRequest {
            address,
            fixed,
            length,
            protection,
            shared,
            backing,
        };
        let start = space.map(&mut self.memory, request)?;
        if grows_down {
            space.set_grows_down(start);
        }
        let populate = flags & (MAP_POPULATE | MAP_NONBLOCK) == MAP_POPULATE;
        if (populate || flags & MAP_LOCKED != 0) && protection.accessible() {
            // The mapping stands even if there is not enough memory for all of it.
            let _ = space.populate(&mut self.memory, start, start + length, true);
        }
        Ok(start)
    }

    /// A new file of `size` zeros that exists only here.
    fn memory_file(&mut self, name: &[u8], size: u64, can_be_sealed: bool) -> Arc<OpenFile> {
        let identity = self.memory.cache.new_unique();
        let crate::user::page_cache::FileIdentity::Unique(number) = identity else {
            unreachable!("new_unique makes unique ones");
        };
        let capacity = (self.memory.total_bytes() / PAGE_BYTES) as usize;
        let object = MemoryFile::new(number, size, capacity, can_be_sealed);
        let file = OpenFile::new(Box::new(object), name, O_RDWR);
        file.set_identity(identity);
        file
    }

    pub(super) fn sys_memfd_create(&mut self, task: &Task, name: u64, flags: u64) -> SyscallResult {
        const KNOWN: u64 = MFD_CLOEXEC | MFD_ALLOW_SEALING | MFD_NOEXEC_SEAL | MFD_EXEC;
        if flags & !KNOWN != 0 || flags & (MFD_NOEXEC_SEAL | MFD_EXEC) == MFD_NOEXEC_SEAL | MFD_EXEC
        {
            return Err(Errno::EINVAL.into());
        }
        let name =
            self.read_string(task, name, MAX_MEMORY_FILE_NAME)
                .map_err(|errno| match errno {
                    Errno::ENAMETOOLONG => Errno::EINVAL,
                    other => other,
                })?;
        let path = [b"/memfd:", name.as_slice(), b" (deleted)"].concat();
        let can_be_sealed = flags & (MFD_ALLOW_SEALING | MFD_NOEXEC_SEAL) != 0;
        let file = self.memory_file(&path, 0, can_be_sealed);
        let mut files = task.files.lock().unwrap();
        Ok(files.insert(file, flags & MFD_CLOEXEC != 0, 0)? as u64)
    }

    /// `fcntl(F_ADD_SEALS)`.
    pub(super) fn add_seals(&mut self, file: &OpenFile, seals: u32) -> SyscallResult {
        if file.flags() & O_ACCMODE != O_RDWR {
            return Err(Errno::EPERM.into());
        }
        if seals & SEAL_WRITE != 0 && self.memory.cache.has_writable_mapping(file) {
            return Err(Errno::EBUSY.into());
        }
        file.object.add_seals(seals)?;
        Ok(0)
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
        if bits & !(PROT_ALL | PROT_GROWSDOWN) != 0 {
            return Err(Errno::EINVAL.into());
        }
        let whole_stack = bits & PROT_GROWSDOWN != 0;
        let mut space = task.address_space.lock().unwrap();
        let memory = &mut self.memory;
        space.protect(memory, start, length, protection(bits), whole_stack)?;
        Ok(0)
    }

    /// `pkey_mprotect`: the CPU offers no protection keys, so -1, no key, is the only one.
    pub(super) fn sys_pkey_mprotect(
        &mut self,
        task: &Task,
        start: u64,
        length: u64,
        bits: u64,
        key: u64,
    ) -> SyscallResult {
        if key as i32 != -1 {
            return Err(Errno::EINVAL.into());
        }
        self.sys_mprotect(task, start, length, bits)
    }

    pub(super) fn sys_mremap(&mut self, task: &Task, arguments: [u64; 6]) -> SyscallResult {
        let [old, old_length, new_length, flags, new, _] = arguments;
        let may_move = flags & MREMAP_MAYMOVE != 0;
        let fixed = flags & MREMAP_FIXED != 0;
        let keep = flags & MREMAP_DONTUNMAP != 0;
        if flags & !(MREMAP_MAYMOVE | MREMAP_FIXED | MREMAP_DONTUNMAP) != 0
            || ((fixed || keep) && !may_move)
        {
            return Err(Errno::EINVAL.into());
        }
        let destination = if fixed {
            Destination::At(new)
        } else if may_move {
            Destination::Anywhere
        } else {
            Destination::InPlace
        };
        let mut space = task.address_space.lock().unwrap();
        Ok(space.remap(
            &mut self.memory,
            old,
            old_length,
            new_length,
            destination,
            keep,
        )?)
    }

    pub(super) fn sys_madvise(
        &mut self,
        task: &Task,
        start: u64,
        length: u64,
        kind: u64,
    ) -> SyscallResult {
        use advice::*;
        let kind = kind as u32 as u64;
        if !matches!(
            kind,
            NORMAL..=DONT_NEED | FREE | DONT_FORK..=DO_FORK | HUGE_PAGE..=POPULATE_WRITE
        ) {
            // MADV_REMOVE and same-page merging among them.
            return Err(Errno::EINVAL.into());
        }
        let end = range_end(start, length, Errno::EINVAL)?;
        if start == end {
            return Ok(0);
        }
        let mut space = task.address_space.lock().unwrap();
        let memory = &mut self.memory;
        match kind {
            DONT_NEED | FREE => space.discard(memory, start, end, kind == FREE)?,
            DONT_FORK => space.set_on_fork(start, end, OnFork::Nothing)?,
            DO_FORK | KEEP_ON_FORK => space.set_on_fork(start, end, OnFork::Copy)?,
            WIPE_ON_FORK => space.set_on_fork(start, end, OnFork::Zeros)?,
            POPULATE_READ | POPULATE_WRITE => {
                if !space.is_filled(start, end) {
                    return Err(Errno::ENOMEM.into());
                }
                space
                    .populate(memory, start, end, kind == POPULATE_WRITE)
                    .map_err(|fault| match fault {
                        AccessFault::Unmapped | AccessFault::OutOfMemory => Errno::ENOMEM,
                        AccessFault::Forbidden => Errno::EINVAL,
                        AccessFault::Bus => Errno::EFAULT,
                    })?;
            }
            // Advice that changes nothing here.
            RANDOM | SEQUENTIAL | WILL_NEED | HUGE_PAGE | NO_HUGE_PAGE | DONT_DUMP | DO_DUMP
            | COLD | PAGE_OUT | NORMAL => {
                if !space.is_filled(start, end) {
                    return Err(Errno::ENOMEM.into());
                }
            }
            _ => return Err(Errno::EINVAL.into()),
        }
        Ok(0)
    }

    pub(super) fn sys_msync(
        &mut self,
        task: &Task,
        start: u64,
        length: u64,
        flags: u64,
    ) -> SyscallResult {
        if flags & !(MS_ASYNC | MS_INVALIDATE | MS_SYNC) != 0
            || flags & (MS_ASYNC | MS_SYNC) == MS_ASYNC | MS_SYNC
        {
            return Err(Errno::EINVAL.into());
        }
        let end = range_end(start, length, Errno::ENOMEM)?;
        if start == end {
            return Ok(0);
        }
        let mut space = task.address_space.lock().unwrap();
        space.sync(&mut self.memory, start, end, flags & MS_SYNC != 0)?;
        Ok(0)
    }

    pub(super) fn sys_mincore(
        &mut self,
        task: &Task,
        start: u64,
        length: u64,
        at: u64,
    ) -> SyscallResult {
        const CHUNK: usize = 4096;
        let end = range_end(start, length, Errno::ENOMEM)?;
        if end > USER_END {
            return Err(Errno::ENOMEM.into());
        }
        let mut space = task.address_space.lock().unwrap();
        let mut resident = Vec::new();
        let mut at = at;
        for page in (start..end).step_by(PAGE_BYTES as usize) {
            let is_resident = space
                .is_resident(&mut self.memory, page)
                .ok_or(Errno::ENOMEM)?;
            resident.push(is_resident as u8);
            if resident.len() == CHUNK || page + PAGE_BYTES == end {
                space.write(&mut self.memory, at, &resident)?;
                at = at.wrapping_add(resident.len() as u64);
                resident.clear();
            }
        }
        Ok(0)
    }

    /// Nothing is ever paged out, so locking is touching.
    pub(super) fn sys_mlock(
        &mut self,
        task: &Task,
        start: u64,
        length: u64,
        flags: u64,
    ) -> SyscallResult {
        if flags & !MLOCK_ONFAULT != 0 {
            return Err(Errno::EINVAL.into());
        }
        self.locked_range(task, start, length, flags & MLOCK_ONFAULT == 0)
    }

    pub(super) fn sys_munlock(&mut self, task: &Task, start: u64, length: u64) -> SyscallResult {
        self.locked_range(task, start, length, false)
    }

    fn locked_range(
        &mut self,
        task: &Task,
        start: u64,
        length: u64,
        populate: bool,
    ) -> SyscallResult {
        let length = length.checked_add(start & PAGE_MASK).ok_or(Errno::EINVAL)?;
        let start = start & !PAGE_MASK;
        let end = range_end(start, length, Errno::EINVAL)?;
        let mut space = task.address_space.lock().unwrap();
        if start == end {
            return Ok(0);
        }
        if !space.is_filled(start, end)
            || (populate && space.populate(&mut self.memory, start, end, true).is_err())
        {
            return Err(Errno::ENOMEM.into());
        }
        Ok(0)
    }

    pub(super) fn sys_mlockall(&mut self, flags: u64) -> SyscallResult {
        if flags == MCL_ONFAULT
            || flags == 0
            || flags & !(MCL_CURRENT | MCL_FUTURE | MCL_ONFAULT) != 0
        {
            return Err(Errno::EINVAL.into());
        }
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
            let length = new_end - old_end;
            if !space.is_free(old_end, new_end) || length > self.memory.total_bytes() {
                return Ok(space.break_end);
            }
            let request = MapRequest {
                address: old_end,
                fixed: true,
                length,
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

    /// The file's size is now `size`. Whatever truncates one calls this: pages behind the end
    /// leave every address space.
    pub fn file_resized(&mut self, task: &Task, file: &OpenFile, size: u64) {
        if !self.memory.truncate_cached(file, size) {
            return;
        }
        let identity = self.memory.cache.identity(file);
        let first = size.div_ceil(PAGE_BYTES);
        let others = self.tasks.values().map(|task| &task.address_space);
        for space in others.chain([&task.address_space]) {
            let mut space = space.lock().unwrap();
            space.forget_file_pages(&mut self.memory, identity, first);
        }
    }

    /// A task has stopped using `space`: the last one gives its memory back.
    pub fn leave_address_space(&mut self, space: Shared<AddressSpace>) {
        if let Some(space) = Arc::into_inner(space) {
            Mutex::into_inner(space).unwrap().destroy(&mut self.memory);
        }
    }
}

/// Checks that `file` can be mapped like this. `None` for /dev/zero, which is anonymous memory.
fn mappable(
    file: Arc<OpenFile>,
    shared: bool,
    protection: Protection,
) -> Result<Option<Arc<OpenFile>>, Errno> {
    let access = file.flags() & O_ACCMODE;
    if access == O_WRONLY || (shared && protection.write && access != O_RDWR) {
        return Err(Errno::EACCES);
    }
    let metadata = file.object.metadata()?;
    match metadata.kind {
        FileKind::Regular | FileKind::BlockDevice => {
            let seals = file.object.seals().unwrap_or(0);
            if shared && protection.write && seals & SEAL_WRITE != 0 {
                return Err(Errno::EPERM);
            }
            Ok(Some(file))
        }
        FileKind::CharacterDevice if metadata.special_device == ZERO_DEVICE => Ok(None),
        _ => Err(Errno::ENODEV),
    }
}
