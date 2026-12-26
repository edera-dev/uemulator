//! Descriptors, reading and writing, and paths.

use super::descriptor::{F_GETLK, F_OFD_GETLK, F_OFD_SETLK, F_OFD_SETLKW, F_SETLK, F_SETLKW};
use super::pipe::pipe_end;
use super::{SyscallEnd, SyscallResult};
#[cfg(freestanding)]
use crate::prelude::*;
use crate::sync::Arc;
use crate::user::errno::Errno;
use crate::user::file::{
    Generated, GeneratedSource, MAX_DESCRIPTORS, O_APPEND, O_CLOEXEC, O_NONBLOCK, O_PATH, O_TRUNC,
    OpenFile,
};
use crate::user::host::{FileKind, Metadata, PollEvents, SeekOrigin};
use crate::user::kernel::Kernel;
use crate::user::task::{Task, Wait};
use crate::user::vfs::device::Device;
use crate::user::vfs::{Lookup, Node};

/// -100, as a 32-bit argument in a 64-bit register.
pub(super) const AT_FDCWD: u64 = -100i64 as u64;
pub(super) const AT_SYMLINK_NOFOLLOW: u64 = 0x100;
pub(super) const AT_EMPTY_PATH: u64 = 0x1000;
pub(super) const MAX_PATH: usize = 4095;
/// The most one read or write moves; Linux stops at 2 GiB, and callers handle short counts.
pub(super) const MAX_TRANSFER: u64 = 1 << 20;
pub(super) const MAX_VECTORS: u64 = 1024;
const VECTOR_BYTES: u64 = 16;
const STAT_BYTES: usize = 144;
const BLOCK_BYTES: u64 = 4096;
const NS_PER_SECOND: i64 = 1_000_000_000;

const SEEK_SET: u64 = 0;
const SEEK_CUR: u64 = 1;
const SEEK_END: u64 = 2;
const SEEK_DATA: u64 = 3;
const SEEK_HOLE: u64 = 4;

const F_DUPFD: u64 = 0;
const F_GETFD: u64 = 1;
const F_SETFD: u64 = 2;
const F_GETFL: u64 = 3;
const F_SETFL: u64 = 4;
const F_DUPFD_CLOEXEC: u64 = 1030;
const F_SETPIPE_SZ: u64 = 1031;
const F_GETPIPE_SZ: u64 = 1032;
const F_ADD_SEALS: u64 = 1033;
const F_GET_SEALS: u64 = 1034;
const FD_CLOEXEC: u64 = 1;

impl Kernel {
    pub(super) fn file(&self, task: &Task, descriptor: u64) -> Result<Arc<OpenFile>, Errno> {
        task.files.lock().unwrap().get(descriptor as u32)
    }

    pub(super) fn sys_read(
        &mut self,
        task: &mut Task,
        fd: u64,
        at: u64,
        size: u64,
    ) -> SyscallResult {
        let file = self.file(task, fd)?;
        self.read_file(task, &file, at, size)
    }

    fn read_file(
        &mut self,
        task: &mut Task,
        file: &Arc<OpenFile>,
        at: u64,
        size: u64,
    ) -> SyscallResult {
        self.check_foreground(task, file, false)?;
        self.refresh_generated(file, file.position())?;
        let mut buffer = vec![0; size.min(MAX_TRANSFER) as usize];
        let result = match self.memory.read_file(file, &mut buffer) {
            Err(Errno::EAGAIN) => self.read_raw_terminal(task, file, &mut buffer)?,
            other => other,
        };
        let count = or_wait(result, file, PollEvents::IN)?;
        self.write(task, at, &buffer[..count])?;
        Ok(count as u64)
    }

    pub(super) fn sys_write(
        &mut self,
        task: &mut Task,
        fd: u64,
        at: u64,
        size: u64,
    ) -> SyscallResult {
        self.write_vectors(task, fd, &[(at, size)])
    }

    pub(super) fn sys_pread64(
        &mut self,
        task: &Task,
        fd: u64,
        at: u64,
        size: u64,
        offset: u64,
    ) -> SyscallResult {
        let file = self.file(task, fd)?;
        if (offset as i64) < 0 {
            return Err(Errno::EINVAL.into());
        }
        self.refresh_generated(&file, offset)?;
        let mut buffer = vec![0; size.min(MAX_TRANSFER) as usize];
        let count = self.memory.read_file_at(&file, &mut buffer, offset)?;
        self.write(task, at, &buffer[..count])?;
        Ok(count as u64)
    }

    pub(super) fn sys_pwrite64(
        &mut self,
        task: &Task,
        fd: u64,
        at: u64,
        size: u64,
        offset: u64,
    ) -> SyscallResult {
        let file = self.file(task, fd)?;
        if (offset as i64) < 0 {
            return Err(Errno::EINVAL.into());
        }
        let mut buffer = vec![0; size.min(MAX_TRANSFER) as usize];
        self.read(task, at, &mut buffer)?;
        Ok(self.memory.write_file_at(&file, &buffer, offset)? as u64)
    }

    pub(super) fn vectors(
        &mut self,
        task: &Task,
        at: u64,
        count: u64,
    ) -> Result<Vec<(u64, u64)>, Errno> {
        if count > MAX_VECTORS {
            return Err(Errno::EINVAL);
        }
        (0..count)
            .map(|index| {
                let entry = at.wrapping_add(index * VECTOR_BYTES);
                Ok((
                    self.read_u64(task, entry)?,
                    self.read_u64(task, entry.wrapping_add(8))?,
                ))
            })
            .collect()
    }

    /// Runs `transfer` over the vectors until one comes back short. An error, or a wait, after the
    /// first bytes have moved is not reported: the count is.
    pub(super) fn for_vectors(
        &mut self,
        vectors: Vec<(u64, u64)>,
        mut transfer: impl FnMut(&mut Self, u64, u64) -> SyscallResult,
    ) -> SyscallResult {
        let mut total = 0;
        for (at, size) in vectors {
            if size == 0 {
                continue;
            }
            match transfer(self, at, size) {
                Ok(count) => {
                    total += count;
                    if count < size {
                        break;
                    }
                }
                Err(_) if total > 0 => break,
                Err(end) => return Err(end),
            }
        }
        Ok(total)
    }

    pub(super) fn sys_readv(
        &mut self,
        task: &mut Task,
        fd: u64,
        at: u64,
        count: u64,
    ) -> SyscallResult {
        let vectors = self.vectors(task, at, count)?;
        self.for_vectors(vectors, |kernel, at, size| {
            kernel.sys_read(task, fd, at, size)
        })
    }

    pub(super) fn sys_writev(
        &mut self,
        task: &mut Task,
        fd: u64,
        at: u64,
        count: u64,
    ) -> SyscallResult {
        let vectors = self.vectors(task, at, count)?;
        self.write_vectors(task, fd, &vectors)
    }

    /// The absolute path that `path` names from the directory `directory`, not yet resolved.
    pub(super) fn absolute_path(
        &self,
        task: &Task,
        directory: u64,
        path: &[u8],
    ) -> Result<Vec<u8>, Errno> {
        if path.is_empty() {
            return Err(Errno::ENOENT);
        }
        if path[0] == b'/' {
            return Ok(path.to_vec());
        }
        let mut absolute = if directory as i32 == AT_FDCWD as i32 {
            task.filesystem.lock().unwrap().working_directory.clone()
        } else {
            self.file(task, directory)?.path()
        };
        absolute.push(b'/');
        absolute.extend_from_slice(path);
        Ok(absolute)
    }

    pub(super) fn sys_openat(
        &mut self,
        task: &mut Task,
        directory: u64,
        path: u64,
        flags: u64,
        permissions: u64,
    ) -> SyscallResult {
        let path = self.read_string(task, path, MAX_PATH)?;
        let base = self.base_directory(task, directory, &path)?;
        self.open_at(
            task,
            &base,
            &path,
            flags as u32,
            permissions,
            Lookup::FOLLOW,
        )
    }

    pub(super) fn open_at(
        &mut self,
        task: &mut Task,
        base: &[u8],
        path: &[u8],
        flags: u32,
        permissions: u64,
        lookup: Lookup,
    ) -> SyscallResult {
        let umask = task.filesystem.lock().unwrap().umask;
        let permissions = permissions as u16 & 0o7777 & !umask;
        let resolved = self.resolve_for_open(base, path, flags, lookup)?;
        if flags & O_PATH == 0
            && let Some(found) = &resolved.found
        {
            let special = match found.node {
                Node::PseudoTerminal | Node::Device(Device::Terminal) => {
                    self.open_terminal(task, &resolved.path, flags)
                }
                Node::Host if found.metadata.kind == FileKind::Fifo => {
                    self.open_fifo(task, &resolved.path, flags)
                }
                _ => None,
            };
            if let Some(result) = special {
                return result;
            }
        }
        let file = self.open_resolved(resolved, flags, permissions)?;
        if flags & O_TRUNC != 0 && flags & O_PATH == 0 {
            self.file_resized(task, &file, 0);
        }
        let mut files = task.files.lock().unwrap();
        Ok(files.insert(file, flags & O_CLOEXEC != 0, 0)? as u64)
    }

    pub(super) fn sys_fstat(&mut self, task: &mut Task, fd: u64, at: u64) -> SyscallResult {
        let metadata = self.descriptor_metadata(task, fd)?;
        self.write(task, at, &stat_bytes(&metadata))?;
        Ok(0)
    }

    pub(super) fn sys_newfstatat(
        &mut self,
        task: &Task,
        directory: u64,
        path: u64,
        at: u64,
        flags: u64,
    ) -> SyscallResult {
        let metadata = self.metadata_at(task, directory, path, flags)?;
        self.write(task, at, &stat_bytes(&metadata))?;
        Ok(0)
    }

    pub(super) fn sys_lseek(
        &mut self,
        task: &Task,
        fd: u64,
        offset: u64,
        whence: u64,
    ) -> SyscallResult {
        let file = self.file(task, fd)?;
        if file.flags() & O_PATH != 0 {
            return Err(Errno::EBADF.into());
        }
        if !file.object.is_seekable() {
            let origin = match whence {
                SEEK_SET => SeekOrigin::Start,
                SEEK_CUR => SeekOrigin::Current,
                SEEK_END => SeekOrigin::End,
                _ => return Err(Errno::EINVAL.into()),
            };
            return Ok(file.object.seek(offset as i64, origin)?);
        }
        if matches!(whence, SEEK_DATA | SEEK_HOLE) {
            let wants_hole = whence == SEEK_HOLE;
            let position = match file.object.host_file() {
                Some(host) => host.find_extent(offset, wants_hole)?,
                None => return Err(Errno::EINVAL.into()),
            };
            file.set_position(position);
            return Ok(position);
        }
        let base = match whence {
            SEEK_SET => 0,
            SEEK_CUR => file.position(),
            // A size of 0 is all Linux has for these, and it refuses instead of saying so.
            SEEK_END if is_process_file(&file) => return Err(Errno::EINVAL.into()),
            SEEK_END => file.object.metadata()?.size,
            _ => return Err(Errno::EINVAL.into()),
        };
        let position = (base as i64)
            .checked_add(offset as i64)
            .filter(|&position| position >= 0)
            .ok_or(Errno::EINVAL)? as u64;
        file.set_position(position);
        Ok(position)
    }

    pub(super) fn sys_fcntl(
        &mut self,
        task: &Task,
        fd: u64,
        command: u64,
        argument: u64,
    ) -> SyscallResult {
        const CHANGEABLE: u32 = O_APPEND | O_NONBLOCK;
        if matches!(
            command,
            F_GETLK | F_SETLK | F_SETLKW | F_OFD_GETLK | F_OFD_SETLK | F_OFD_SETLKW
        ) {
            return self.sys_range_lock(task, fd, command, argument);
        }
        let mut files = task.files.lock().unwrap();
        let descriptor = files.descriptor_mut(fd as u32)?;
        let file = descriptor.file.clone();
        Ok(match command {
            F_GETFD => descriptor.close_on_exec as u64 * FD_CLOEXEC,
            F_SETFD => {
                descriptor.close_on_exec = argument & FD_CLOEXEC != 0;
                0
            }
            F_GETFL => file.flags() as u64,
            F_SETFL => {
                file.set_flags((file.flags() & !CHANGEABLE) | (argument as u32 & CHANGEABLE));
                0
            }
            F_DUPFD | F_DUPFD_CLOEXEC if argument >= MAX_DESCRIPTORS as u64 => {
                return Err(Errno::EINVAL.into());
            }
            F_DUPFD | F_DUPFD_CLOEXEC => {
                files.insert(file, command == F_DUPFD_CLOEXEC, argument as u32)? as u64
            }
            F_SETPIPE_SZ => pipe_end(&file)?.set_capacity(argument)? as u64,
            F_GETPIPE_SZ => pipe_end(&file)?.capacity() as u64,
            F_ADD_SEALS => self.add_seals(&file, argument as u32)?,
            F_GET_SEALS => file.object.seals()? as u64,
            _ => return Err(Errno::EINVAL.into()),
        })
    }

    pub(super) fn sys_getcwd(&mut self, task: &Task, at: u64, size: u64) -> SyscallResult {
        let mut path = task.filesystem.lock().unwrap().working_directory.clone();
        if path.is_empty() {
            return Err(Errno::ENOENT.into());
        }
        path.push(0);
        if path.len() as u64 > size {
            return Err(Errno::ERANGE.into());
        }
        self.write(task, at, &path)?;
        Ok(path.len() as u64)
    }
}

/// Turns EAGAIN on a blocking descriptor into a wait for `events`.
pub(super) fn or_wait<T>(
    result: Result<T, Errno>,
    file: &Arc<OpenFile>,
    events: PollEvents,
) -> Result<T, SyscallEnd> {
    file.transfers.notify(events);
    match result {
        Err(Errno::EAGAIN) if !file.is_nonblocking() => Err(SyscallEnd::Sleep(Wait {
            files: vec![(file.clone(), events)],
            deadline_ns: None,
        })),
        other => Ok(other?),
    }
}

/// `st_mode`: the file type and the permissions.
pub(super) fn mode_of(metadata: &Metadata) -> u32 {
    let kind = match metadata.kind {
        FileKind::Fifo => 0o010000,
        FileKind::CharacterDevice => 0o020000,
        FileKind::Directory => 0o040000,
        FileKind::BlockDevice => 0o060000,
        FileKind::Regular => 0o100000,
        FileKind::Symlink => 0o120000,
        FileKind::Socket => 0o140000,
        FileKind::Anonymous => 0,
    };
    kind | metadata.permissions as u32
}

/// `struct stat` of x86-64 (asm/stat.h).
fn stat_bytes(metadata: &Metadata) -> [u8; STAT_BYTES] {
    let mut bytes = [0; STAT_BYTES];
    let mut put = |at: usize, value: &[u8]| bytes[at..at + value.len()].copy_from_slice(value);
    put(0, &metadata.device.to_le_bytes());
    put(8, &metadata.inode.to_le_bytes());
    put(16, &metadata.links.to_le_bytes());
    put(24, &mode_of(metadata).to_le_bytes());
    put(28, &metadata.user.to_le_bytes());
    put(32, &metadata.group.to_le_bytes());
    put(40, &metadata.special_device.to_le_bytes());
    put(48, &metadata.size.to_le_bytes());
    put(56, &BLOCK_BYTES.to_le_bytes());
    put(64, &metadata.blocks.to_le_bytes());
    for (at, time) in [
        (72, metadata.accessed_ns),
        (88, metadata.modified_ns),
        (104, metadata.changed_ns),
    ] {
        put(at, &time.div_euclid(NS_PER_SECOND).to_le_bytes());
        put(at + 8, &time.rem_euclid(NS_PER_SECOND).to_le_bytes());
    }
    bytes
}

fn is_process_file(file: &OpenFile) -> bool {
    matches!(
        file.object.generated(),
        Some(Generated {
            source: GeneratedSource::Process(_),
            ..
        })
    )
}
