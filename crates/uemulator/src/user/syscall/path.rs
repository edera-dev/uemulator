//! Calls that change what is in directories and what is known about files, and that ask for it.

use core::ops::Range;

use super::SyscallResult;
use super::file::{AT_EMPTY_PATH, AT_FDCWD, AT_SYMLINK_NOFOLLOW, MAX_PATH, mode_of};
#[cfg(freestanding)]
use crate::prelude::*;
use crate::sync::Arc;
use crate::user::errno::Errno;
use crate::user::file::{O_ACCMODE, O_PATH, OpenFile};
use crate::user::host::{
    ClockKind, FileAccess, FileKind, FilesystemStatistics, HostFile, Metadata, OpenOptions,
    RenameMode, UserHost,
};
use crate::user::kernel::Kernel;
use crate::user::task::Task;
use crate::user::vfs::{
    DEVICE_DIRECTORY, Found, Lookup, Node, PROCESS_DIRECTORY, Resolved, check_directory,
};

pub(super) const AT_REMOVEDIR: u64 = 0x200;
/// `faccessat2`'s, the same bit.
const AT_EACCESS: u64 = 0x200;
const AT_SYMLINK_FOLLOW: u64 = 0x400;
const AT_NO_AUTOMOUNT: u64 = 0x800;
const AT_STATX_SYNC_TYPE: u64 = 0x6000;

const RENAME_NOREPLACE: u64 = 1;
const RENAME_EXCHANGE: u64 = 2;

const X_OK: u64 = 1;
const W_OK: u64 = 2;
const R_OK: u64 = 4;

const PERMISSION_BITS: u64 = 0o7777;
/// `mkdir` takes no setuid and setgid.
const DIRECTORY_PERMISSION_BITS: u64 = 0o1777;
const FILE_TYPE_BITS: u64 = 0o170000;

const NS_PER_SECOND: i64 = 1_000_000_000;
const NS_PER_MICROSECOND: i64 = 1000;
const UTIME_NOW: i64 = (1 << 30) - 1;
const UTIME_OMIT: i64 = (1 << 30) - 2;

const STATX_BASIC_STATS: u32 = 0x7ff;
const STATX_BTIME: u32 = 0x800;
const STATX_RESERVED: u64 = 0x8000_0000;
const STATX_BYTES: usize = 256;
const STATFS_BYTES: usize = 120;
/// What `path_changed` calls one of two files while they trade names. No program can name it.
const EXCHANGE_NAME: &[u8] = b"/\0";

/// What a call that takes a path, a descriptor or both is about.
enum Target {
    Path(Vec<u8>, Found),
    File(Arc<OpenFile>),
}

/// The last component of a path as the program wrote it.
fn last_component(path: &[u8]) -> &[u8] {
    let end = path
        .iter()
        .rposition(|&byte| byte != b'/')
        .map_or(0, |last| last + 1);
    path[..end]
        .rsplit(|&byte| byte == b'/')
        .next()
        .unwrap_or(path)
}

fn is_mount(path: &[u8]) -> bool {
    path == b"/" || path == DEVICE_DIRECTORY || path == PROCESS_DIRECTORY
}

impl Kernel {
    /// The directory that `path` starts in, resolved.
    pub(super) fn base_directory(
        &self,
        task: &Task,
        directory: u64,
        path: &[u8],
    ) -> Result<Vec<u8>, Errno> {
        if path.first() == Some(&b'/') {
            return Ok(b"/".to_vec());
        }
        if directory as i32 == AT_FDCWD as i32 {
            return Ok(task.filesystem.lock().unwrap().working_directory.clone());
        }
        let file = self.file(task, directory)?;
        if file.object.metadata()?.kind != FileKind::Directory {
            return Err(Errno::ENOTDIR);
        }
        Ok(file.path())
    }

    pub(super) fn resolve_at(
        &mut self,
        task: &Task,
        directory: u64,
        path: &[u8],
        lookup: Lookup,
    ) -> Result<Resolved, Errno> {
        let base = self.base_directory(task, directory, path)?;
        self.resolve(&base, path, lookup)
    }

    /// What `path` is, or with AT_EMPTY_PATH and an empty one the descriptor itself.
    fn target(
        &mut self,
        task: &Task,
        directory: u64,
        path: u64,
        flags: u64,
    ) -> Result<Target, Errno> {
        let path = self.read_string(task, path, MAX_PATH)?;
        if path.is_empty() && flags & AT_EMPTY_PATH != 0 {
            if directory as i32 == AT_FDCWD as i32 {
                let resolved = self.resolve_at(task, directory, b".", Lookup::FOLLOW)?;
                return self.target_of(resolved);
            }
            return self.descriptor_target(task, directory);
        }
        let resolved = self.resolve_at(
            task,
            directory,
            &path,
            Lookup::new(flags & AT_SYMLINK_NOFOLLOW == 0),
        )?;
        self.target_of(resolved)
    }

    fn target_of(&mut self, resolved: Resolved) -> Result<Target, Errno> {
        let found = resolved.found.ok_or(Errno::ENOENT)?;
        Ok(match found.node {
            Node::Open(file) => Target::File(file),
            _ => Target::Path(resolved.path, found),
        })
    }

    fn descriptor_target(&mut self, task: &Task, fd: u64) -> Result<Target, Errno> {
        let file = self.file(task, fd)?;
        // Opened with O_PATH it is not open on the host.
        let path = file.path();
        if file.flags() & O_PATH != 0
            && !path.is_empty()
            && let Some(found) = self.find(&path)?
        {
            return Ok(Target::Path(path, found));
        }
        Ok(Target::File(file))
    }

    /// For the calls that need a file that is really open.
    fn open_target(&mut self, task: &Task, fd: u64) -> Result<Target, Errno> {
        let file = self.file(task, fd)?;
        if file.flags() & O_PATH != 0 {
            return Err(Errno::EBADF);
        }
        Ok(Target::File(file))
    }

    fn change(
        &mut self,
        target: Target,
        by_path: impl FnOnce(&mut dyn UserHost, &[u8]) -> Result<(), Errno>,
        by_file: impl FnOnce(&dyn HostFile) -> Result<(), Errno>,
    ) -> SyscallResult {
        match target {
            Target::Path(path, found) => {
                let resolved = Resolved {
                    path,
                    found: Some(found),
                    trailing_slash: false,
                };
                by_path(&mut *self.host, resolved.changeable()?)?;
            }
            Target::File(file) => {
                let host = file.object.host_file().ok_or(Errno::EPERM)?;
                match by_file(host) {
                    // A host that can do it only by name.
                    Err(Errno::EOPNOTSUPP) if !file.path().is_empty() => {
                        by_path(&mut *self.host, &file.path())?;
                    }
                    result => result?,
                }
            }
        }
        Ok(0)
    }

    pub(super) fn sys_mkdirat(
        &mut self,
        task: &Task,
        directory: u64,
        path: u64,
        mode: u64,
    ) -> SyscallResult {
        let path = self.read_string(task, path, MAX_PATH)?;
        let resolved = self.resolve_at(task, directory, &path, Lookup::NAME)?;
        if resolved.found.is_some() {
            return Err(Errno::EEXIST.into());
        }
        let umask = task.filesystem.lock().unwrap().umask;
        let permissions = (mode & DIRECTORY_PERMISSION_BITS) as u16 & !umask;
        self.host
            .create_directory(resolved.changeable()?, permissions)?;
        Ok(0)
    }

    /// The place for a new name, as `mknod`, `link` and `symlink` want it.
    fn new_name(&mut self, task: &Task, directory: u64, path: &[u8]) -> Result<Resolved, Errno> {
        let resolved = self.resolve_at(task, directory, path, Lookup::NAME)?;
        if resolved.found.is_some() {
            return Err(Errno::EEXIST);
        }
        if resolved.trailing_slash {
            return Err(Errno::ENOENT);
        }
        Ok(resolved)
    }

    pub(super) fn sys_mknodat(
        &mut self,
        task: &Task,
        directory: u64,
        path: u64,
        mode: u64,
        device: u64,
    ) -> SyscallResult {
        let kind = match mode & FILE_TYPE_BITS {
            0 | 0o100000 => FileKind::Regular,
            0o010000 => FileKind::Fifo,
            0o020000 => FileKind::CharacterDevice,
            0o060000 => FileKind::BlockDevice,
            0o140000 => FileKind::Socket,
            0o040000 => return Err(Errno::EPERM.into()),
            _ => return Err(Errno::EINVAL.into()),
        };
        let path = self.read_string(task, path, MAX_PATH)?;
        let resolved = self.new_name(task, directory, &path)?;
        let umask = task.filesystem.lock().unwrap().umask;
        let permissions = (mode & PERMISSION_BITS) as u16 & !umask;
        let path = resolved.changeable()?;
        if kind == FileKind::Regular {
            let options = OpenOptions {
                write: true,
                create: true,
                exclusive: true,
                permissions,
                ..Default::default()
            };
            self.host.open(path, &options)?;
        } else {
            self.host.create_special(path, kind, permissions, device)?;
        }
        Ok(0)
    }

    pub(super) fn sys_unlinkat(
        &mut self,
        task: &Task,
        directory: u64,
        path: u64,
        flags: u64,
    ) -> SyscallResult {
        if flags & !AT_REMOVEDIR != 0 {
            return Err(Errno::EINVAL.into());
        }
        let is_rmdir = flags & AT_REMOVEDIR != 0;
        let text = self.read_string(task, path, MAX_PATH)?;
        match last_component(&text) {
            b"." if is_rmdir => return Err(Errno::EINVAL.into()),
            b".." if is_rmdir => return Err(Errno::ENOTEMPTY.into()),
            _ => {}
        }
        let resolved = self.resolve_at(task, directory, &text, Lookup::NAME)?;
        let kind = resolved.existing()?.metadata.kind;
        if resolved.trailing_slash {
            check_directory(resolved.found.as_ref())?;
        }
        if is_rmdir {
            check_directory(resolved.found.as_ref())?;
            if is_mount(&resolved.path) {
                return Err(Errno::EBUSY.into());
            }
            self.host.remove_directory(resolved.changeable()?)?;
        } else {
            if kind == FileKind::Directory {
                return Err(Errno::EISDIR.into());
            }
            self.host.remove_file(resolved.changeable()?)?;
        }
        self.path_changed(&resolved.path, None);
        Ok(0)
    }

    pub(super) fn sys_renameat2(
        &mut self,
        task: &Task,
        arguments: [u64; 4],
        flags: u64,
    ) -> SyscallResult {
        let [from_directory, from, to_directory, to] = arguments;
        let mode = match flags {
            0 => RenameMode::Replace,
            RENAME_NOREPLACE => RenameMode::KeepExisting,
            RENAME_EXCHANGE => RenameMode::Exchange,
            _ => return Err(Errno::EINVAL.into()),
        };
        let from = self.read_string(task, from, MAX_PATH)?;
        let to = self.read_string(task, to, MAX_PATH)?;
        for path in [&from, &to] {
            if matches!(last_component(path), b"." | b"..") {
                return Err(Errno::EBUSY.into());
            }
        }
        let from = self.resolve_at(task, from_directory, &from, Lookup::NAME)?;
        let to = self.resolve_at(task, to_directory, &to, Lookup::NAME)?;
        let source = from.existing()?.metadata;
        if is_mount(&from.path) || is_mount(&to.path) {
            return Err(Errno::EBUSY.into());
        }
        let slash = from.trailing_slash || to.trailing_slash;
        if source.kind != FileKind::Directory && slash {
            return Err(Errno::ENOTDIR.into());
        }
        let replaced = to.found.as_ref().map(|found| found.metadata);
        match (mode, &replaced) {
            (RenameMode::KeepExisting, Some(_)) => return Err(Errno::EEXIST.into()),
            (RenameMode::Exchange, None) => return Err(Errno::ENOENT.into()),
            _ => {}
        }
        self.host
            .rename(from.changeable()?, to.changeable()?, mode)?;
        // Two names of one file: Linux does nothing, and both stay.
        let is_same = from.path == to.path
            || replaced.is_some_and(|replaced| {
                (replaced.device, replaced.inode) == (source.device, source.inode)
                    && source.kind != FileKind::Directory
                    && source.inode != 0
            });
        if is_same {
            return Ok(0);
        }
        if mode == RenameMode::Exchange {
            self.path_changed(&to.path, Some(EXCHANGE_NAME));
            self.path_changed(&from.path, Some(&to.path));
            self.path_changed(EXCHANGE_NAME, Some(&from.path));
        } else {
            if replaced.is_some() {
                self.path_changed(&to.path, None);
            }
            self.path_changed(&from.path, Some(&to.path));
        }
        Ok(0)
    }

    pub(super) fn sys_linkat(
        &mut self,
        task: &Task,
        arguments: [u64; 4],
        flags: u64,
    ) -> SyscallResult {
        let [from_directory, from, to_directory, to] = arguments;
        if flags & !(AT_SYMLINK_FOLLOW | AT_EMPTY_PATH) != 0 {
            return Err(Errno::EINVAL.into());
        }
        let mut target_flags = flags & AT_EMPTY_PATH;
        if flags & AT_SYMLINK_FOLLOW == 0 {
            target_flags |= AT_SYMLINK_NOFOLLOW;
        }
        let target = self.target(task, from_directory, from, target_flags)?;
        let to = self.read_string(task, to, MAX_PATH)?;
        let to = self.new_name(task, to_directory, &to)?;
        let to = to.changeable()?;
        match target {
            Target::Path(_, found) if found.metadata.kind == FileKind::Directory => {
                return Err(Errno::EPERM.into());
            }
            Target::Path(from, found) if matches!(found.node, Node::Host) => {
                self.host.link(&from, to)?;
            }
            Target::Path(..) => return Err(Errno::EXDEV.into()),
            Target::File(file) => {
                let from = file.path();
                if from.is_empty() {
                    let host = file.object.host_file().ok_or(Errno::EXDEV)?;
                    host.link_to(to)?;
                } else {
                    self.host.link(&from, to)?;
                }
            }
        }
        Ok(0)
    }

    pub(super) fn sys_symlinkat(
        &mut self,
        task: &Task,
        target: u64,
        directory: u64,
        path: u64,
    ) -> SyscallResult {
        let target = self.read_string(task, target, MAX_PATH)?;
        if target.is_empty() {
            return Err(Errno::ENOENT.into());
        }
        let path = self.read_string(task, path, MAX_PATH)?;
        let resolved = self.new_name(task, directory, &path)?;
        self.host.create_symlink(&target, resolved.changeable()?)?;
        Ok(0)
    }

    pub(super) fn sys_readlinkat(
        &mut self,
        task: &Task,
        directory: u64,
        path: u64,
        at: u64,
        size: u64,
    ) -> SyscallResult {
        if size as i32 <= 0 {
            return Err(Errno::EINVAL.into());
        }
        let flags = AT_EMPTY_PATH | AT_SYMLINK_NOFOLLOW;
        let target = match self.target(task, directory, path, flags)? {
            Target::Path(path, found) => self.read_link(&path, &found)?,
            // An empty path is only for a link opened with O_PATH.
            Target::File(_) => return Err(Errno::ENOENT.into()),
        };
        let count = target.len().min(size as usize);
        self.write(task, at, &target[..count])?;
        Ok(count as u64)
    }

    pub(super) fn sys_fchmodat(
        &mut self,
        task: &Task,
        directory: u64,
        path: u64,
        mode: u64,
        flags: u64,
    ) -> SyscallResult {
        if flags & !(AT_SYMLINK_NOFOLLOW | AT_EMPTY_PATH) != 0 {
            return Err(Errno::EINVAL.into());
        }
        let target = self.target(task, directory, path, flags)?;
        if let Target::Path(_, found) = &target
            && found.metadata.kind == FileKind::Symlink
        {
            return Err(Errno::EOPNOTSUPP.into());
        }
        self.change_permissions(target, mode)
    }

    pub(super) fn sys_fchmod(&mut self, task: &Task, fd: u64, mode: u64) -> SyscallResult {
        let target = self.open_target(task, fd)?;
        self.change_permissions(target, mode)
    }

    fn change_permissions(&mut self, target: Target, mode: u64) -> SyscallResult {
        let permissions = (mode & PERMISSION_BITS) as u16;
        self.change(
            target,
            |host, path| host.set_permissions(path, permissions),
            |file| file.set_permissions(permissions),
        )
    }

    pub(super) fn sys_fchownat(
        &mut self,
        task: &Task,
        directory: u64,
        path: u64,
        owner: [u64; 2],
        flags: u64,
    ) -> SyscallResult {
        if flags & !(AT_SYMLINK_NOFOLLOW | AT_EMPTY_PATH) != 0 {
            return Err(Errno::EINVAL.into());
        }
        let target = self.target(task, directory, path, flags)?;
        self.change_owner(target, owner)
    }

    pub(super) fn sys_fchown(&mut self, task: &Task, fd: u64, owner: [u64; 2]) -> SyscallResult {
        let target = self.open_target(task, fd)?;
        self.change_owner(target, owner)
    }

    fn change_owner(&mut self, target: Target, owner: [u64; 2]) -> SyscallResult {
        let [user, group] = owner.map(|id| (id as u32 != u32::MAX).then_some(id as u32));
        self.change(
            target,
            |host, path| host.set_owner(path, user, group),
            |file| file.set_owner(user, group),
        )
    }

    /// `utimensat`, whose `path` may be null.
    pub(super) fn sys_utimensat(
        &mut self,
        task: &Task,
        directory: u64,
        path: u64,
        times: u64,
        flags: u64,
    ) -> SyscallResult {
        if flags & !(AT_SYMLINK_NOFOLLOW | AT_EMPTY_PATH) != 0 {
            return Err(Errno::EINVAL.into());
        }
        let now = self.host.now_ns(ClockKind::Realtime) as i64;
        let mut wanted = [Some(now); 2];
        if times != 0 {
            for (index, wanted) in wanted.iter_mut().enumerate() {
                let at = times.wrapping_add(index as u64 * 16);
                let seconds = self.read_u64(task, at)? as i64;
                let ns = self.read_u64(task, at.wrapping_add(8))? as i64;
                *wanted = match ns {
                    UTIME_NOW => continue,
                    UTIME_OMIT => None,
                    0..NS_PER_SECOND => Some(file_time(seconds, ns)),
                    _ => return Err(Errno::EINVAL.into()),
                };
            }
        }
        if wanted == [None; 2] {
            return Ok(0);
        }
        self.change_times(task, directory, path, flags, wanted)
    }

    fn change_times(
        &mut self,
        task: &Task,
        directory: u64,
        path: u64,
        flags: u64,
        [accessed, modified]: [Option<i64>; 2],
    ) -> SyscallResult {
        let target = if path == 0 && directory as i32 != AT_FDCWD as i32 {
            self.open_target(task, directory)?
        } else {
            self.target(task, directory, path, flags)?
        };
        self.change(
            target,
            |host, path| host.set_times(path, accessed, modified),
            |file| file.set_times(accessed, modified),
        )
    }

    /// `utimes` and `futimesat`: a pair of `struct timeval`.
    pub(super) fn sys_futimesat(
        &mut self,
        task: &Task,
        directory: u64,
        path: u64,
        times: u64,
    ) -> SyscallResult {
        let now = self.host.now_ns(ClockKind::Realtime) as i64;
        let mut wanted = [Some(now); 2];
        if times != 0 {
            for (index, wanted) in wanted.iter_mut().enumerate() {
                let at = times.wrapping_add(index as u64 * 16);
                let seconds = self.read_u64(task, at)? as i64;
                let microseconds = self.read_u64(task, at.wrapping_add(8))? as i64;
                if !(0..NS_PER_SECOND / NS_PER_MICROSECOND).contains(&microseconds) {
                    return Err(Errno::EINVAL.into());
                }
                *wanted = Some(file_time(seconds, microseconds * NS_PER_MICROSECOND));
            }
        }
        self.change_times(task, directory, path, 0, wanted)
    }

    /// `utime`: a pair of seconds.
    pub(super) fn sys_utime(&mut self, task: &Task, path: u64, times: u64) -> SyscallResult {
        let now = self.host.now_ns(ClockKind::Realtime) as i64;
        let mut wanted = [Some(now); 2];
        if times != 0 {
            for (index, wanted) in wanted.iter_mut().enumerate() {
                let seconds = self.read_u64(task, times.wrapping_add(index as u64 * 8))?;
                *wanted = Some(file_time(seconds as i64, 0));
            }
        }
        self.change_times(task, AT_FDCWD, path, 0, wanted)
    }

    pub(super) fn sys_faccessat2(
        &mut self,
        task: &Task,
        directory: u64,
        path: u64,
        mode: u64,
        flags: u64,
    ) -> SyscallResult {
        if mode & !(R_OK | W_OK | X_OK) != 0
            || flags & !(AT_EACCESS | AT_SYMLINK_NOFOLLOW | AT_EMPTY_PATH) != 0
        {
            return Err(Errno::EINVAL.into());
        }
        let target = self.target(task, directory, path, flags)?;
        let (path, metadata) = match &target {
            Target::Path(path, found) => {
                let on_host = matches!(found.node, Node::Host);
                (on_host.then(|| path.clone()), found.metadata)
            }
            Target::File(file) => {
                let path = file.path();
                let on_host = file.object.host_file().is_some() && !path.is_empty();
                (on_host.then_some(path), file.object.metadata()?)
            }
        };
        if mode == 0 || metadata.kind == FileKind::Symlink {
            return Ok(0);
        }
        let access = FileAccess {
            read: mode & R_OK != 0,
            write: mode & W_OK != 0,
            execute: mode & X_OK != 0,
        };
        match path {
            Some(path) => self.host.check_access(&path, access)?,
            None => {
                const ANY_EXECUTE: u16 = 0o111;
                if access.execute && metadata.permissions & ANY_EXECUTE == 0 {
                    return Err(Errno::EACCES.into());
                }
            }
        }
        Ok(0)
    }

    /// Looks again at a file opened with O_PATH, which may have changed.
    pub(super) fn descriptor_metadata(&mut self, task: &Task, fd: u64) -> Result<Metadata, Errno> {
        match self.descriptor_target(task, fd)? {
            Target::Path(_, found) => Ok(found.metadata),
            Target::File(file) => file.object.metadata(),
        }
    }

    pub(super) fn metadata_at(
        &mut self,
        task: &Task,
        directory: u64,
        path: u64,
        flags: u64,
    ) -> Result<Metadata, Errno> {
        const KNOWN: u64 =
            AT_SYMLINK_NOFOLLOW | AT_NO_AUTOMOUNT | AT_EMPTY_PATH | AT_STATX_SYNC_TYPE;
        if flags & !KNOWN != 0 {
            return Err(Errno::EINVAL);
        }
        // Since Linux 6.11 a null path with AT_EMPTY_PATH is an empty one.
        if path == 0 && flags & AT_EMPTY_PATH != 0 && directory as i32 != AT_FDCWD as i32 {
            return self.descriptor_metadata(task, directory);
        }
        match self.target(task, directory, path, flags)? {
            Target::Path(_, found) => Ok(found.metadata),
            Target::File(file) => file.object.metadata(),
        }
    }

    pub(super) fn sys_statx(
        &mut self,
        task: &Task,
        directory: u64,
        path: u64,
        flags: u64,
        mask: u64,
        at: u64,
    ) -> SyscallResult {
        if mask & STATX_RESERVED != 0 || flags & AT_STATX_SYNC_TYPE == AT_STATX_SYNC_TYPE {
            return Err(Errno::EINVAL.into());
        }
        let metadata = self.metadata_at(task, directory, path, flags)?;
        self.write(task, at, &statx_bytes(&metadata))?;
        Ok(0)
    }

    pub(super) fn sys_statfs(&mut self, task: &Task, path: u64, at: u64) -> SyscallResult {
        let target = self.target(task, AT_FDCWD, path, 0)?;
        self.write_statistics(task, target, at)
    }

    pub(super) fn sys_fstatfs(&mut self, task: &Task, fd: u64, at: u64) -> SyscallResult {
        let target = match self.descriptor_target(task, fd)? {
            // A synthetic file knows only by its path which file system it is on.
            Target::File(file) if file.object.host_file().is_none() => {
                let path = file.path();
                match self.find(&path) {
                    Ok(Some(found)) if !path.is_empty() => Target::Path(path, found),
                    _ => Target::File(file),
                }
            }
            target => target,
        };
        self.write_statistics(task, target, at)
    }

    fn write_statistics(&mut self, task: &Task, target: Target, at: u64) -> SyscallResult {
        let statistics = match target {
            Target::Path(path, found) => self.statistics(&path, &found)?,
            // TODO(pipes): pipefs and sockfs.
            Target::File(file) => file.object.host_file().ok_or(Errno::ENOSYS)?.statistics()?,
        };
        self.write(task, at, &statfs_bytes(&statistics))?;
        Ok(0)
    }

    /// This kernel keeps no extended attributes, which on Linux depends on the file system too.
    pub(super) fn sys_path_attributes(
        &mut self,
        task: &Task,
        path: u64,
        follow: bool,
    ) -> SyscallResult {
        let flags = if follow { 0 } else { AT_SYMLINK_NOFOLLOW };
        self.target(task, AT_FDCWD, path, flags)?;
        Err(Errno::EOPNOTSUPP.into())
    }

    pub(super) fn sys_descriptor_attributes(&mut self, task: &Task, fd: u64) -> SyscallResult {
        self.open_target(task, fd)?;
        Err(Errno::EOPNOTSUPP.into())
    }

    pub(super) fn sys_chdir(&mut self, task: &Task, path: u64) -> SyscallResult {
        let target = self.target(task, AT_FDCWD, path, 0)?;
        self.change_directory(task, target)
    }

    pub(super) fn sys_fchdir(&mut self, task: &Task, fd: u64) -> SyscallResult {
        let target = self.descriptor_target(task, fd)?;
        self.change_directory(task, target)
    }

    fn change_directory(&mut self, task: &Task, target: Target) -> SyscallResult {
        let (path, kind, on_host) = match target {
            Target::Path(path, found) => {
                (path, found.metadata.kind, matches!(found.node, Node::Host))
            }
            Target::File(file) => (
                file.path(),
                file.object.metadata()?.kind,
                file.object.host_file().is_some(),
            ),
        };
        if kind != FileKind::Directory {
            return Err(Errno::ENOTDIR.into());
        }
        if path.is_empty() {
            return Err(Errno::ENOENT.into());
        }
        if on_host {
            let search = FileAccess {
                execute: true,
                ..Default::default()
            };
            self.host.check_access(&path, search)?;
        }
        task.filesystem.lock().unwrap().working_directory = path;
        Ok(0)
    }

    pub(super) fn sys_umask(&mut self, task: &Task, mask: u64) -> SyscallResult {
        const UMASK_BITS: u64 = 0o777;
        let mut filesystem = task.filesystem.lock().unwrap();
        let old = core::mem::replace(&mut filesystem.umask, (mask & UMASK_BITS) as u16);
        Ok(old as u64)
    }

    pub(super) fn sys_truncate(&mut self, task: &Task, path: u64, size: u64) -> SyscallResult {
        if (size as i64) < 0 {
            return Err(Errno::EINVAL.into());
        }
        match self.target(task, AT_FDCWD, path, 0)? {
            Target::Path(path, found) => match found.metadata.kind {
                FileKind::Directory => Err(Errno::EISDIR.into()),
                FileKind::Regular if matches!(found.node, Node::Host) => {
                    let options = OpenOptions {
                        write: true,
                        ..Default::default()
                    };
                    let file = Box::new(self.host.open(&path, &options)?);
                    let file = OpenFile::new(file, &path, 0);
                    file.object.set_size(size)?;
                    self.file_resized(task, &file, size);
                    Ok(0)
                }
                _ => Err(Errno::EINVAL.into()),
            },
            Target::File(file) => {
                file.object.set_size(size)?;
                self.file_resized(task, &file, size);
                Ok(0)
            }
        }
    }

    pub(super) fn sys_ftruncate(&mut self, task: &Task, fd: u64, size: u64) -> SyscallResult {
        let file = self.file(task, fd)?;
        if file.flags() & O_PATH != 0 {
            return Err(Errno::EBADF.into());
        }
        if (size as i64) < 0 || file.flags() & O_ACCMODE == 0 {
            return Err(Errno::EINVAL.into());
        }
        file.object.set_size(size)?;
        self.file_resized(task, &file, size);
        Ok(0)
    }
}

fn file_time(seconds: i64, ns: i64) -> i64 {
    seconds.saturating_mul(NS_PER_SECOND).saturating_add(ns)
}

/// `struct statx` (linux/stat.h).
fn statx_bytes(metadata: &Metadata) -> [u8; STATX_BYTES] {
    const BLOCK_BYTES: u32 = 4096;
    const TIMES: Range<usize> = 0x40..0x80;
    let mut bytes = [0; STATX_BYTES];
    let mut put = |at: usize, value: &[u8]| bytes[at..at + value.len()].copy_from_slice(value);
    let mut mask = STATX_BASIC_STATS;
    if metadata.created_ns.is_some() {
        mask |= STATX_BTIME;
    }
    put(0x00, &mask.to_le_bytes());
    put(0x04, &BLOCK_BYTES.to_le_bytes());
    put(0x10, &(metadata.links as u32).to_le_bytes());
    put(0x14, &metadata.user.to_le_bytes());
    put(0x18, &metadata.group.to_le_bytes());
    put(0x1c, &(mode_of(metadata) as u16).to_le_bytes());
    put(0x20, &metadata.inode.to_le_bytes());
    put(0x28, &metadata.size.to_le_bytes());
    put(0x30, &metadata.blocks.to_le_bytes());
    let times = [
        metadata.accessed_ns,
        metadata.created_ns.unwrap_or(0),
        metadata.changed_ns,
        metadata.modified_ns,
    ];
    for (at, time) in TIMES.step_by(16).zip(times) {
        put(at, &time.div_euclid(NS_PER_SECOND).to_le_bytes());
        put(
            at + 8,
            &(time.rem_euclid(NS_PER_SECOND) as u32).to_le_bytes(),
        );
    }
    for (at, device) in [(0x80, metadata.special_device), (0x88, metadata.device)] {
        let major = (device >> 8 & 0xfff) as u32;
        let minor = (device & 0xff | device >> 12 & 0xfff00) as u32;
        put(at, &major.to_le_bytes());
        put(at + 4, &minor.to_le_bytes());
    }
    bytes
}

/// `struct statfs` of x86-64 (asm-generic/statfs.h).
fn statfs_bytes(statistics: &FilesystemStatistics) -> [u8; STATFS_BYTES] {
    let words = [
        statistics.kind,
        statistics.block_bytes,
        statistics.blocks,
        statistics.free_blocks,
        statistics.available_blocks,
        statistics.inodes,
        statistics.free_inodes,
        statistics.id,
        statistics.longest_name,
        // The fragment size.
        statistics.block_bytes,
        statistics.flags,
    ];
    let mut bytes = [0; STATFS_BYTES];
    for (place, word) in bytes.as_chunks_mut::<8>().0.iter_mut().zip(words) {
        *place = word.to_le_bytes();
    }
    bytes
}
