//! Calls about descriptors themselves, and moving bytes between files.

use super::SyscallResult;
use super::file::{MAX_TRANSFER, MAX_VECTORS, or_wait};
#[cfg(freestanding)]
use crate::prelude::*;
use crate::sync::Arc;
use crate::user::errno::Errno;
use crate::user::file::{
    FileTable, MAX_DESCRIPTORS, O_ACCMODE, O_CLOEXEC, O_PATH, O_RDWR, O_WRONLY, OpenFile,
};
use crate::user::host::{FileAllocation, FileKind, PollEvents};
use crate::user::kernel::Kernel;
use crate::user::lock::{END_OF_FILE, Lock, LockFamily, LockOwner, lock_identity};
use crate::user::syscall::SyscallEnd;
use crate::user::task::{Task, Wait, shared};
use crate::user::vfs::Lookup;

const CLOSE_RANGE_UNSHARE: u64 = 1 << 1;
const CLOSE_RANGE_CLOEXEC: u64 = 1 << 2;

const LOCK_SH: u64 = 1;
const LOCK_EX: u64 = 2;
const LOCK_NB: u64 = 4;
const LOCK_UN: u64 = 8;

pub(super) const F_GETLK: u64 = 5;
pub(super) const F_SETLK: u64 = 6;
pub(super) const F_SETLKW: u64 = 7;
pub(super) const F_OFD_GETLK: u64 = 36;
pub(super) const F_OFD_SETLK: u64 = 37;
pub(super) const F_OFD_SETLKW: u64 = 38;
const F_RDLCK: u16 = 0;
const F_WRLCK: u16 = 1;
const F_UNLCK: u16 = 2;
const FLOCK_BYTES: usize = 32;

const FALLOC_FL_KEEP_SIZE: u64 = 0x01;
const FALLOC_FL_PUNCH_HOLE: u64 = 0x02;
const FALLOC_FL_ZERO_RANGE: u64 = 0x10;

const POSIX_FADV_NOREUSE: u64 = 5;

/// `struct linux_dirent64` before the name, and `struct linux_dirent`'s.
const DIRENT64_HEADER: usize = 19;
const DIRENT_HEADER: usize = 18;

const RESOLVE_NO_XDEV: u64 = 0x01;
const RESOLVE_NO_MAGICLINKS: u64 = 0x02;
const RESOLVE_NO_SYMLINKS: u64 = 0x04;
const RESOLVE_BENEATH: u64 = 0x08;
const RESOLVE_IN_ROOT: u64 = 0x10;
const RESOLVE_CACHED: u64 = 0x20;
const OPEN_HOW_BYTES: u64 = 24;

const RWF_HIPRI: u64 = 0x01;
const RWF_DSYNC: u64 = 0x02;
const RWF_SYNC: u64 = 0x04;
const RWF_NOWAIT: u64 = 0x08;

/// `d_type` (dirent.h).
fn entry_type(kind: FileKind) -> u8 {
    match kind {
        FileKind::Fifo => 1,
        FileKind::CharacterDevice => 2,
        FileKind::Directory => 4,
        FileKind::BlockDevice => 6,
        FileKind::Regular => 8,
        FileKind::Symlink => 10,
        FileKind::Socket => 12,
        FileKind::Anonymous => 0,
    }
}

/// Where one side of a transfer is: the file's own position, or one in the program's memory.
struct Place {
    file: Arc<OpenFile>,
    pointer: u64,
    offset: u64,
}

impl Kernel {
    pub(super) fn sys_dup(&mut self, task: &Task, fd: u64) -> SyscallResult {
        let mut files = task.files.lock().unwrap();
        let file = files.get(fd as u32)?;
        Ok(files.insert(file, false, 0)? as u64)
    }

    pub(super) fn sys_dup2(&mut self, task: &Task, from: u64, to: u64) -> SyscallResult {
        if from as u32 == to as u32 {
            self.file(task, from)?;
            return Ok(to as u32 as u64);
        }
        self.sys_dup3(task, from, to, 0)
    }

    pub(super) fn sys_dup3(
        &mut self,
        task: &Task,
        from: u64,
        to: u64,
        flags: u64,
    ) -> SyscallResult {
        let to = to as u32;
        if flags & !(O_CLOEXEC as u64) != 0 || from as u32 == to {
            return Err(Errno::EINVAL.into());
        }
        if to >= MAX_DESCRIPTORS {
            return Err(Errno::EBADF.into());
        }
        let replaced = {
            let mut files = task.files.lock().unwrap();
            let file = files.get(from as u32)?;
            let replaced = files.get(to).ok();
            files.replace(to, file, flags != 0);
            replaced
        };
        if let Some(replaced) = replaced {
            self.release_process_locks(&task.files, &replaced);
        }
        Ok(to as u64)
    }

    pub(super) fn sys_close(&mut self, task: &Task, fd: u64) -> SyscallResult {
        let file = {
            let mut files = task.files.lock().unwrap();
            let file = files.get(fd as u32)?;
            files.close(fd as u32)?;
            file
        };
        self.release_process_locks(&task.files, &file);
        Ok(0)
    }

    pub(super) fn sys_close_range(
        &mut self,
        task: &mut Task,
        first: u64,
        last: u64,
        flags: u64,
    ) -> SyscallResult {
        let (first, last) = (first as u32, last as u32);
        if first > last || flags & !(CLOSE_RANGE_UNSHARE | CLOSE_RANGE_CLOEXEC) != 0 {
            return Err(Errno::EINVAL.into());
        }
        if flags & CLOSE_RANGE_UNSHARE != 0 {
            let copy: FileTable = task.files.lock().unwrap().clone();
            task.files = shared(copy);
        }
        let numbers: Vec<u32> = {
            let files = task.files.lock().unwrap();
            let in_range = |number: &u32| (first..=last).contains(number);
            files.numbers().filter(in_range).collect()
        };
        for number in numbers {
            if flags & CLOSE_RANGE_CLOEXEC != 0 {
                let mut files = task.files.lock().unwrap();
                files.descriptor_mut(number)?.close_on_exec = true;
            } else if let Err(SyscallEnd::Error(errno)) = self.sys_close(task, number as u64) {
                return Err(errno.into());
            }
        }
        Ok(0)
    }

    /// `getdents64`, and with `old` the call before it, whose entries end with the type.
    pub(super) fn sys_getdents(
        &mut self,
        task: &Task,
        fd: u64,
        at: u64,
        size: u64,
        old: bool,
    ) -> SyscallResult {
        let file = self.file(task, fd)?;
        if file.flags() & O_PATH != 0 {
            return Err(Errno::EBADF.into());
        }
        if file.object.metadata()?.kind != FileKind::Directory {
            return Err(Errno::ENOTDIR.into());
        }
        let position = file.position();
        self.refresh_generated(&file, position)?;
        let limit = (size as u32 as u64).min(MAX_TRANSFER) as usize;
        let mut bytes = Vec::new();
        let mut next = position;
        let mut is_full = false;
        {
            let generated = file.object.generated().ok_or(Errno::ENOTDIR)?;
            let contents = generated.contents.lock().unwrap();
            let entries = contents.as_ref().map_or(&[][..], |all| &all.entries);
            let start = usize::try_from(position).unwrap_or(usize::MAX);
            for entry in entries.get(start..).unwrap_or_default() {
                // Both end the name with a zero; the old one puts the type behind the padding.
                let length = if old {
                    DIRENT_HEADER + entry.name.len() + 2
                } else {
                    DIRENT64_HEADER + entry.name.len() + 1
                }
                .next_multiple_of(8);
                if bytes.len() + length > limit {
                    is_full = true;
                    break;
                }
                next += 1;
                let begin = bytes.len();
                bytes.extend_from_slice(&entry.inode.to_le_bytes());
                bytes.extend_from_slice(&next.to_le_bytes());
                bytes.extend_from_slice(&(length as u16).to_le_bytes());
                if !old {
                    bytes.push(entry_type(entry.kind));
                }
                bytes.extend_from_slice(&entry.name);
                bytes.resize(begin + length, 0);
                if old {
                    bytes[begin + length - 1] = entry_type(entry.kind);
                }
            }
        }
        if bytes.is_empty() && is_full {
            return Err(Errno::EINVAL.into());
        }
        self.write(task, at, &bytes)?;
        file.set_position(next);
        Ok(bytes.len() as u64)
    }

    pub(super) fn sys_openat2(
        &mut self,
        task: &mut Task,
        directory: u64,
        path: u64,
        how: u64,
        size: u64,
    ) -> SyscallResult {
        const KNOWN: u64 = RESOLVE_NO_XDEV
            | RESOLVE_NO_MAGICLINKS
            | RESOLVE_NO_SYMLINKS
            | RESOLVE_BENEATH
            | RESOLVE_IN_ROOT
            | RESOLVE_CACHED;
        const LARGEST: u64 = 4096;
        if size < OPEN_HOW_BYTES {
            return Err(Errno::EINVAL.into());
        }
        if size > LARGEST {
            return Err(Errno::E2BIG.into());
        }
        let mut bytes = vec![0; size as usize];
        self.read(task, how, &mut bytes)?;
        if bytes[OPEN_HOW_BYTES as usize..]
            .iter()
            .any(|&byte| byte != 0)
        {
            return Err(Errno::E2BIG.into());
        }
        let word = |index: usize| {
            let mut word = [0; 8];
            word.copy_from_slice(&bytes[index * 8..][..8]);
            u64::from_le_bytes(word)
        };
        let (flags, mode, resolve) = (word(0), word(1), word(2));
        let both = RESOLVE_BENEATH | RESOLVE_IN_ROOT;
        if flags > u32::MAX as u64 || resolve & !KNOWN != 0 || resolve & both == both {
            return Err(Errno::EINVAL.into());
        }
        if resolve & RESOLVE_CACHED != 0 {
            // "Not without looking at the disk", which this cannot tell.
            return Err(Errno::EAGAIN.into());
        }
        let lookup = Lookup {
            follow: true,
            is_name: false,
            no_links: resolve & RESOLVE_NO_SYMLINKS != 0,
            no_magic_links: resolve & (RESOLVE_NO_MAGICLINKS | RESOLVE_NO_SYMLINKS) != 0,
            beneath: resolve & RESOLVE_BENEATH != 0,
            in_root: resolve & RESOLVE_IN_ROOT != 0,
        };
        let path = self.read_string(task, path, super::file::MAX_PATH)?;
        // Confined to a directory, even an absolute path starts there.
        let from_directory: &[u8] = if resolve & both != 0 { b"." } else { &path };
        let base = self.base_directory(task, directory, from_directory)?;
        let start = if resolve & RESOLVE_NO_XDEV != 0 {
            Some(self.find(&base)?.ok_or(Errno::ENOENT)?.metadata.device)
        } else {
            None
        };
        if let Some(device) = start {
            let resolved = self.resolve(&base, &path, lookup)?;
            if resolved
                .found
                .is_some_and(|found| found.metadata.device != device)
            {
                return Err(Errno::EXDEV.into());
            }
        }
        self.open_at(task, &base, &path, flags as u32, mode, lookup)
    }

    fn write_access(&self, task: &Task, fd: u64) -> Result<Arc<OpenFile>, Errno> {
        let file = self.file(task, fd)?;
        if file.flags() & O_ACCMODE == 0 || file.flags() & O_PATH != 0 {
            return Err(Errno::EBADF);
        }
        Ok(file)
    }

    pub(super) fn sys_fallocate(
        &mut self,
        task: &Task,
        fd: u64,
        mode: u64,
        offset: u64,
        length: u64,
    ) -> SyscallResult {
        if (offset as i64) < 0 || length as i64 <= 0 {
            return Err(Errno::EINVAL.into());
        }
        const PUNCH_HOLE: u64 = FALLOC_FL_PUNCH_HOLE | FALLOC_FL_KEEP_SIZE;
        const ZERO_KEEPING_SIZE: u64 = FALLOC_FL_ZERO_RANGE | FALLOC_FL_KEEP_SIZE;
        let how = match mode {
            0 => FileAllocation::Reserve,
            FALLOC_FL_KEEP_SIZE => FileAllocation::ReserveKeepingSize,
            PUNCH_HOLE => FileAllocation::PunchHole,
            FALLOC_FL_ZERO_RANGE => FileAllocation::Zero,
            ZERO_KEEPING_SIZE => FileAllocation::ZeroKeepingSize,
            _ => return Err(Errno::EOPNOTSUPP.into()),
        };
        let file = self.write_access(task, fd)?;
        match file.object.metadata()?.kind {
            FileKind::Regular => {}
            FileKind::Fifo => return Err(Errno::ESPIPE.into()),
            _ => return Err(Errno::ENODEV.into()),
        }
        let host = file.object.host_file().ok_or(Errno::EOPNOTSUPP)?;
        self.memory.before_file_sync(&file)?;
        host.allocate(how, offset, length)?;
        // Cached pages may have become holes.
        self.memory.attach_file(&file);
        Ok(0)
    }

    pub(super) fn sys_fsync(&mut self, task: &Task, fd: u64) -> SyscallResult {
        let file = self.file(task, fd)?;
        if file.flags() & O_PATH != 0 {
            return Err(Errno::EBADF.into());
        }
        self.memory.before_file_sync(&file)?;
        file.object.sync()?;
        Ok(0)
    }

    pub(super) fn sys_syncfs(&mut self, task: &Task, fd: u64) -> SyscallResult {
        self.file(task, fd)?;
        self.memory.write_back_everything();
        self.host.sync();
        Ok(0)
    }

    /// `fadvise64` and `readahead`: advice, which nothing here can use.
    pub(super) fn sys_advise(&mut self, task: &Task, fd: u64, advice: u64) -> SyscallResult {
        let file = self.file(task, fd)?;
        if file.flags() & O_PATH != 0 {
            return Err(Errno::EBADF.into());
        }
        if file.object.metadata()?.kind == FileKind::Fifo {
            return Err(Errno::ESPIPE.into());
        }
        if advice > POSIX_FADV_NOREUSE {
            return Err(Errno::EINVAL.into());
        }
        Ok(0)
    }

    /// `preadv` and `pwritev`, and with flags their second versions, where the offset -1 is the
    /// file's position.
    pub(super) fn sys_vectors_at(
        &mut self,
        task: &mut Task,
        [fd, at, count, offset]: [u64; 4],
        flags: Option<u64>,
        writes: bool,
    ) -> SyscallResult {
        // Everything written is with the host at once, and O_SYNC asks no more of a file here.
        const KNOWN: u64 = RWF_HIPRI | RWF_DSYNC | RWF_SYNC | RWF_NOWAIT;
        let flags_given = flags.unwrap_or(0);
        if flags_given & !KNOWN != 0 {
            return Err(Errno::EOPNOTSUPP.into());
        }
        if flags.is_some() && offset == u64::MAX {
            return if writes {
                self.sys_writev(task, fd, at, count)
            } else {
                self.sys_readv(task, fd, at, count)
            };
        }
        if count > MAX_VECTORS {
            return Err(Errno::EINVAL.into());
        }
        let vectors = self.vectors(task, at, count)?;
        let mut offset = offset;
        let result = self.for_vectors(vectors, |kernel, at, size| {
            let moved = if writes {
                kernel.sys_pwrite64(task, fd, at, size, offset)
            } else {
                kernel.sys_pread64(task, fd, at, size, offset)
            }?;
            offset += moved;
            Ok(moved)
        })?;
        if writes && flags_given & (RWF_DSYNC | RWF_SYNC) != 0 {
            self.file(task, fd)?.object.sync()?;
        }
        Ok(result)
    }

    fn place(&mut self, task: &Task, file: Arc<OpenFile>, pointer: u64) -> Result<Place, Errno> {
        let offset = if pointer == 0 {
            file.position()
        } else {
            self.read_u64(task, pointer)?
        };
        if (offset as i64) < 0 {
            return Err(Errno::EINVAL);
        }
        Ok(Place {
            file,
            pointer,
            offset,
        })
    }

    fn advance(&mut self, task: &Task, place: &Place, count: u64) -> Result<(), Errno> {
        let offset = place.offset.saturating_add(count);
        if place.pointer == 0 {
            place.file.set_position(offset);
            Ok(())
        } else {
            self.write(task, place.pointer, &offset.to_le_bytes())
        }
    }

    pub(super) fn sys_sendfile(
        &mut self,
        task: &Task,
        to: u64,
        from: u64,
        pointer: u64,
        size: u64,
    ) -> SyscallResult {
        let from = self.file(task, from)?;
        let to = self.write_access(task, to)?;
        if from.flags() & O_ACCMODE == O_WRONLY || from.flags() & O_PATH != 0 {
            return Err(Errno::EBADF.into());
        }
        if !from.object.is_seekable() {
            let errno = if pointer != 0 {
                Errno::ESPIPE
            } else {
                Errno::EINVAL
            };
            return Err(errno.into());
        }
        if from.object.metadata()?.kind == FileKind::Directory {
            return Err(Errno::EINVAL.into());
        }
        let place = self.place(task, from, pointer)?;
        self.refresh_generated(&place.file, place.offset)?;
        let mut buffer = vec![0; size.min(MAX_TRANSFER) as usize];
        let count = self
            .memory
            .read_file_at(&place.file, &mut buffer, place.offset)?;
        if count == 0 {
            return Ok(0);
        }
        // Nothing has moved yet if this has to wait.
        let count = or_wait(
            self.memory.write_file(&to, &buffer[..count]),
            &to,
            PollEvents::OUT,
        )? as u64;
        self.advance(task, &place, count)?;
        Ok(count)
    }

    pub(super) fn sys_copy_file_range(
        &mut self,
        task: &Task,
        arguments: [u64; 6],
    ) -> SyscallResult {
        let [from, from_pointer, to, to_pointer, size, flags] = arguments;
        if flags != 0 {
            return Err(Errno::EINVAL.into());
        }
        let from = self.file(task, from)?;
        let to = self.write_access(task, to)?;
        if from.flags() & O_ACCMODE == O_WRONLY
            || from.flags() & O_PATH != 0
            || to.flags() & crate::user::file::O_APPEND != 0
        {
            return Err(Errno::EBADF.into());
        }
        for file in [&from, &to] {
            match file.object.metadata()?.kind {
                FileKind::Regular => {}
                FileKind::Directory => return Err(Errno::EISDIR.into()),
                _ => return Err(Errno::EINVAL.into()),
            }
        }
        // Linux too leaves the kernel's own files to `read`: their size says nothing.
        if from.object.generated().is_some() {
            return Err(Errno::EXDEV.into());
        }
        let from = self.place(task, from, from_pointer)?;
        let to = self.place(task, to, to_pointer)?;
        if lock_identity(&from.file)? == lock_identity(&to.file)?
            && from.offset < to.offset.saturating_add(size)
            && to.offset < from.offset.saturating_add(size)
        {
            return Err(Errno::EINVAL.into());
        }
        let mut buffer = vec![0; size.min(MAX_TRANSFER) as usize];
        let count = self
            .memory
            .read_file_at(&from.file, &mut buffer, from.offset)?;
        let count = self
            .memory
            .write_file_at(&to.file, &buffer[..count], to.offset)? as u64;
        self.advance(task, &from, count)?;
        self.advance(task, &to, count)?;
        Ok(count)
    }

    fn take_lock(&mut self, task: &Task, wanted: Lock, waits: bool) -> SyscallResult {
        if self.locks.conflict(&wanted).is_none() {
            self.locks.take(wanted);
            return Ok(0);
        }
        if !waits {
            return Err(Errno::EAGAIN.into());
        }
        // TODO: EDEADLK when the owner waits for this process.
        self.wait_for_lock(task.id);
        Err(SyscallEnd::Sleep(Wait::default()))
    }

    pub(super) fn sys_flock(&mut self, task: &Task, fd: u64, operation: u64) -> SyscallResult {
        let file = self.file(task, fd)?;
        if file.flags() & O_PATH != 0 {
            return Err(Errno::EBADF.into());
        }
        let lock = Lock {
            file: lock_identity(&file)?,
            family: LockFamily::Whole,
            owner: LockOwner::Description(Arc::downgrade(&file)),
            process: task.process,
            exclusive: operation & LOCK_EX != 0,
            range: 0..END_OF_FILE,
        };
        match operation & !LOCK_NB {
            LOCK_UN => {
                self.locks.release(&lock);
                Ok(0)
            }
            LOCK_SH | LOCK_EX => {
                // As on Linux, a lock that is changed is given up first, even if that fails.
                self.locks.release(&lock);
                self.take_lock(task, lock, operation & LOCK_NB == 0)
            }
            _ => Err(Errno::EINVAL.into()),
        }
    }

    /// The `fcntl` commands with a `struct flock`.
    pub(super) fn sys_range_lock(
        &mut self,
        task: &Task,
        fd: u64,
        command: u64,
        at: u64,
    ) -> SyscallResult {
        const SEEK_SET: u16 = 0;
        const SEEK_CUR: u16 = 1;
        const SEEK_END: u16 = 2;
        let file = self.file(task, fd)?;
        if file.flags() & O_PATH != 0 {
            return Err(Errno::EBADF.into());
        }
        let mut bytes = [0; FLOCK_BYTES];
        self.read(task, at, &mut bytes)?;
        let kind = u16::from_le_bytes([bytes[0], bytes[1]]);
        let whence = u16::from_le_bytes([bytes[2], bytes[3]]);
        let start = self.read_u64(task, at.wrapping_add(8))? as i64;
        let length = self.read_u64(task, at.wrapping_add(16))? as i64;
        let base = match whence {
            SEEK_SET => 0,
            SEEK_CUR => file.position() as i64,
            SEEK_END => file.object.metadata()?.size as i64,
            _ => return Err(Errno::EINVAL.into()),
        };
        let start = base.checked_add(start).ok_or(Errno::EOVERFLOW)?;
        // A negative length is the bytes before the start; 0 is everything behind it.
        let other = start.checked_add(length).ok_or(Errno::EOVERFLOW)?;
        let (low, high) = (start.min(other), start.max(other) as u64);
        if low < 0 {
            return Err(Errno::EINVAL.into());
        }
        let by_description = matches!(command, F_OFD_GETLK | F_OFD_SETLK | F_OFD_SETLKW);
        if by_description && bytes[24..28] != [0; 4] {
            return Err(Errno::EINVAL.into());
        }
        let lock = Lock {
            file: lock_identity(&file)?,
            family: LockFamily::Range,
            owner: if by_description {
                LockOwner::Description(Arc::downgrade(&file))
            } else {
                LockOwner::Process(Arc::downgrade(&task.files))
            },
            process: task.process,
            exclusive: kind == F_WRLCK,
            range: low as u64..if length == 0 { END_OF_FILE } else { high },
        };
        if matches!(command, F_GETLK | F_OFD_GETLK) {
            if kind != F_RDLCK && kind != F_WRLCK {
                return Err(Errno::EINVAL.into());
            }
            let Some(other) = self.locks.conflict(&lock).cloned() else {
                self.write(task, at, &F_UNLCK.to_le_bytes())?;
                return Ok(0);
            };
            let kind = if other.exclusive { F_WRLCK } else { F_RDLCK };
            let length = if other.range.end == END_OF_FILE {
                0
            } else {
                other.range.end - other.range.start
            };
            let process = match other.owner {
                LockOwner::Process(_) => other.process as i32,
                LockOwner::Description(_) => -1,
            };
            bytes[0..2].copy_from_slice(&kind.to_le_bytes());
            bytes[2..4].copy_from_slice(&SEEK_SET.to_le_bytes());
            bytes[8..16].copy_from_slice(&other.range.start.to_le_bytes());
            bytes[16..24].copy_from_slice(&length.to_le_bytes());
            bytes[24..28].copy_from_slice(&process.to_le_bytes());
            self.write(task, at, &bytes)?;
            return Ok(0);
        }
        let access = file.flags() & O_ACCMODE;
        match kind {
            F_UNLCK => {
                self.locks.release(&lock);
                Ok(0)
            }
            F_RDLCK if access == O_WRONLY => Err(Errno::EBADF.into()),
            F_WRLCK if access != O_WRONLY && access != O_RDWR => Err(Errno::EBADF.into()),
            F_RDLCK | F_WRLCK => {
                self.take_lock(task, lock, matches!(command, F_SETLKW | F_OFD_SETLKW))
            }
            _ => Err(Errno::EINVAL.into()),
        }
    }
}
