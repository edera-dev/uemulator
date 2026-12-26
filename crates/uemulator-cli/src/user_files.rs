//! What `user_host.rs` does with files on a Unix host that `std` has no call for. Paths are the
//! host's, and a symbolic link at their end is never followed.

use std::ffi::CString;
#[cfg(target_vendor = "apple")]
use std::ffi::{CStr, OsStr};
use std::fs::{DirBuilder, File, OpenOptions as StdOpenOptions, Permissions};
use std::io;
use std::os::fd::{AsRawFd, RawFd};
use std::os::unix::ffi::{OsStrExt, OsStringExt};
use std::os::unix::fs::{DirBuilderExt, DirEntryExt, FileTypeExt, OpenOptionsExt, PermissionsExt};
use std::path::{Path, PathBuf};

use uemulator::{
    DirectoryEntry, FileAccess, FileAllocation, FileKind, FilesystemStatistics, OpenOptions,
    RenameMode, SeekOrigin,
};

const NS_PER_SECOND: i64 = 1_000_000_000;
/// Linux's `f_type` of ext4, for hosts whose own numbers mean nothing to a program.
#[cfg(not(target_os = "linux"))]
const EXT4_SUPER_MAGIC: u64 = 0xef53;
/// The kernel sets it in `f_flags` to say that they are there.
const ST_VALID: u64 = 0x20;

fn c_path(path: &Path) -> io::Result<CString> {
    CString::new(path.as_os_str().as_bytes()).map_err(|_| io::ErrorKind::NotFound.into())
}

fn check(result: libc::c_int) -> io::Result<()> {
    if result == 0 {
        Ok(())
    } else {
        Err(io::Error::last_os_error())
    }
}

pub fn open(path: &Path, options: &OpenOptions) -> io::Result<File> {
    // A FIFO or a terminal must not stop the emulator, now or when it is read.
    let mut flags = libc::O_NONBLOCK | libc::O_NOCTTY;
    for (wanted, flag) in [
        (options.create, libc::O_CREAT),
        (options.create && options.exclusive, libc::O_EXCL),
        (options.truncate, libc::O_TRUNC),
        (options.directory && !options.unnamed, libc::O_DIRECTORY),
        (options.no_follow, libc::O_NOFOLLOW),
    ] {
        if wanted {
            flags |= flag;
        }
    }
    if options.unnamed {
        #[cfg(target_os = "linux")]
        {
            flags |= libc::O_TMPFILE;
            if options.exclusive {
                flags |= libc::O_EXCL;
            }
        }
        // What Linux says where the file system cannot do it.
        #[cfg(not(target_os = "linux"))]
        return Err(io::Error::from_raw_os_error(libc::EOPNOTSUPP));
    }
    StdOpenOptions::new()
        .read(options.read || !options.write)
        .write(options.write)
        .mode(options.permissions as u32)
        .custom_flags(flags)
        .open(path)
}

pub fn read_directory(path: &Path) -> io::Result<Vec<DirectoryEntry>> {
    std::fs::read_dir(path)?
        .map(|entry| {
            let entry = entry?;
            let kind = entry.file_type()?;
            Ok(DirectoryEntry {
                inode: entry.ino(),
                name: entry.file_name().into_vec(),
                kind: file_kind(kind),
            })
        })
        .collect()
}

pub fn file_kind(kind: std::fs::FileType) -> FileKind {
    if kind.is_dir() {
        FileKind::Directory
    } else if kind.is_symlink() {
        FileKind::Symlink
    } else if kind.is_char_device() {
        FileKind::CharacterDevice
    } else if kind.is_block_device() {
        FileKind::BlockDevice
    } else if kind.is_fifo() {
        FileKind::Fifo
    } else if kind.is_socket() {
        FileKind::Socket
    } else {
        FileKind::Regular
    }
}

pub fn create_directory(path: &Path, permissions: u16) -> io::Result<()> {
    DirBuilder::new().mode(permissions as u32).create(path)
}

pub fn create_special(
    path: &Path,
    kind: FileKind,
    permissions: u16,
    device: u64,
) -> io::Result<()> {
    let kind = match kind {
        FileKind::Fifo => libc::S_IFIFO,
        FileKind::Socket => libc::S_IFSOCK,
        FileKind::CharacterDevice => libc::S_IFCHR,
        FileKind::BlockDevice => libc::S_IFBLK,
        _ => return Err(io::ErrorKind::InvalidInput.into()),
    };
    let path = c_path(path)?;
    let mode = kind | permissions as libc::mode_t;
    // SAFETY: a zero-terminated string.
    check(unsafe { libc::mknod(path.as_ptr(), mode, device as libc::dev_t) })
}

pub fn rename(from: &Path, to: &Path, mode: RenameMode) -> io::Result<()> {
    if mode == RenameMode::Replace {
        return std::fs::rename(from, to);
    }
    let (from, to) = (c_path(from)?, c_path(to)?);
    #[cfg(target_os = "linux")]
    {
        let flags = match mode {
            RenameMode::Exchange => libc::RENAME_EXCHANGE,
            _ => libc::RENAME_NOREPLACE,
        };
        // SAFETY: zero-terminated strings.
        let result = unsafe {
            libc::syscall(
                libc::SYS_renameat2,
                libc::AT_FDCWD,
                from.as_ptr(),
                libc::AT_FDCWD,
                to.as_ptr(),
                flags,
            )
        };
        check(result as libc::c_int)
    }
    #[cfg(target_vendor = "apple")]
    {
        let flags = match mode {
            RenameMode::Exchange => libc::RENAME_SWAP,
            _ => libc::RENAME_EXCL,
        };
        // SAFETY: zero-terminated strings.
        check(unsafe { libc::renamex_np(from.as_ptr(), to.as_ptr(), flags) })
    }
    #[cfg(not(any(target_os = "linux", target_vendor = "apple")))]
    {
        let _ = (from, to);
        Err(io::ErrorKind::InvalidInput.into())
    }
}

pub fn set_permissions(path: &Path, permissions: u16) -> io::Result<()> {
    std::fs::set_permissions(path, Permissions::from_mode(permissions as u32))
}

fn times(accessed: Option<i64>, modified: Option<i64>) -> [libc::timespec; 2] {
    [accessed, modified].map(|time| match time {
        Some(ns) => libc::timespec {
            tv_sec: ns.div_euclid(NS_PER_SECOND) as libc::time_t,
            tv_nsec: ns.rem_euclid(NS_PER_SECOND) as _,
        },
        None => libc::timespec {
            tv_sec: 0,
            tv_nsec: libc::UTIME_OMIT as _,
        },
    })
}

pub fn set_times(path: &Path, accessed: Option<i64>, modified: Option<i64>) -> io::Result<()> {
    let path = c_path(path)?;
    let times = times(accessed, modified);
    // SAFETY: a zero-terminated string and two `timespec`s.
    check(unsafe {
        libc::utimensat(
            libc::AT_FDCWD,
            path.as_ptr(),
            times.as_ptr(),
            libc::AT_SYMLINK_NOFOLLOW,
        )
    })
}

pub fn set_file_times(file: &File, accessed: Option<i64>, modified: Option<i64>) -> io::Result<()> {
    let times = times(accessed, modified);
    // SAFETY: two `timespec`s.
    check(unsafe { libc::futimens(file.as_raw_fd(), times.as_ptr()) })
}

pub fn check_access(path: &Path, access: FileAccess) -> io::Result<()> {
    let path = c_path(path)?;
    let mut mode = 0;
    for (wanted, bit) in [
        (access.read, libc::R_OK),
        (access.write, libc::W_OK),
        (access.execute, libc::X_OK),
    ] {
        if wanted {
            mode |= bit;
        }
    }
    // SAFETY: a zero-terminated string.
    check(unsafe { libc::access(path.as_ptr(), mode) })
}

pub fn statistics(path: &Path) -> io::Result<FilesystemStatistics> {
    let path = c_path(path)?;
    // SAFETY: all zeros is a valid value of these plain structures, which the calls then fill in.
    let mut common: libc::statvfs = unsafe { std::mem::zeroed() };
    // SAFETY: a zero-terminated string and a live structure.
    check(unsafe { libc::statvfs(path.as_ptr(), &mut common) })?;
    #[cfg(target_os = "linux")]
    let kind = {
        // SAFETY: as above.
        let mut own: libc::statfs = unsafe { std::mem::zeroed() };
        // SAFETY: as above.
        check(unsafe { libc::statfs(path.as_ptr(), &mut own) })?;
        own.f_type as u64
    };
    #[cfg(not(target_os = "linux"))]
    let kind = EXT4_SUPER_MAGIC;
    Ok(statistics_of(&common, kind))
}

pub fn file_statistics(file: &File) -> io::Result<FilesystemStatistics> {
    // SAFETY: as in `statistics`.
    let mut common: libc::statvfs = unsafe { std::mem::zeroed() };
    // SAFETY: a live structure.
    check(unsafe { libc::fstatvfs(file.as_raw_fd(), &mut common) })?;
    #[cfg(target_os = "linux")]
    let kind = {
        // SAFETY: as in `statistics`.
        let mut own: libc::statfs = unsafe { std::mem::zeroed() };
        // SAFETY: a live structure.
        check(unsafe { libc::fstatfs(file.as_raw_fd(), &mut own) })?;
        own.f_type as u64
    };
    #[cfg(not(target_os = "linux"))]
    let kind = EXT4_SUPER_MAGIC;
    Ok(statistics_of(&common, kind))
}

// The fields' types differ between hosts.
#[allow(clippy::unnecessary_cast)]
fn statistics_of(common: &libc::statvfs, kind: u64) -> FilesystemStatistics {
    FilesystemStatistics {
        kind,
        // Linux counts blocks in fragments, and says so with both the same.
        block_bytes: common.f_frsize as u64,
        blocks: common.f_blocks as u64,
        free_blocks: common.f_bfree as u64,
        available_blocks: common.f_bavail as u64,
        inodes: common.f_files as u64,
        free_inodes: common.f_ffree as u64,
        id: common.f_fsid as u64,
        longest_name: common.f_namemax as u64,
        flags: common.f_flag as u64 | ST_VALID,
    }
}

pub fn seek(descriptor: RawFd, offset: i64, from: SeekOrigin) -> io::Result<u64> {
    let whence = match from {
        SeekOrigin::Start => libc::SEEK_SET,
        SeekOrigin::Current => libc::SEEK_CUR,
        SeekOrigin::End => libc::SEEK_END,
    };
    // SAFETY: no memory is involved.
    let position = unsafe { libc::lseek(descriptor, offset as libc::off_t, whence) };
    u64::try_from(position).map_err(|_| io::Error::last_os_error())
}

pub fn find_extent(file: &File, offset: u64, hole: bool) -> io::Result<u64> {
    let whence = if hole {
        libc::SEEK_HOLE
    } else {
        libc::SEEK_DATA
    };
    // The position this moves is nobody's: files are read and written at offsets.
    // SAFETY: no memory is involved.
    let position = unsafe { libc::lseek(file.as_raw_fd(), offset as libc::off_t, whence) };
    u64::try_from(position).map_err(|_| io::Error::last_os_error())
}

/// `None`: this host can do only what the default does.
pub fn allocate(
    file: &File,
    how: FileAllocation,
    offset: u64,
    length: u64,
) -> Option<io::Result<()>> {
    #[cfg(target_os = "linux")]
    {
        let mode = match how {
            FileAllocation::Reserve => 0,
            FileAllocation::ReserveKeepingSize => libc::FALLOC_FL_KEEP_SIZE,
            FileAllocation::PunchHole => libc::FALLOC_FL_PUNCH_HOLE | libc::FALLOC_FL_KEEP_SIZE,
            FileAllocation::Zero => libc::FALLOC_FL_ZERO_RANGE,
            FileAllocation::ZeroKeepingSize => {
                libc::FALLOC_FL_ZERO_RANGE | libc::FALLOC_FL_KEEP_SIZE
            }
        };
        let (offset, length) = (offset as libc::off_t, length as libc::off_t);
        // SAFETY: no memory is involved.
        Some(check(unsafe {
            libc::fallocate(file.as_raw_fd(), mode, offset, length)
        }))
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = (file, how, offset, length);
        None
    }
}

/// Linux has a link to every open file, whether it has a name or not.
#[cfg(target_os = "linux")]
fn descriptor_link(file: &File) -> std::path::PathBuf {
    format!("/proc/self/fd/{}", file.as_raw_fd()).into()
}

pub fn reopen(file: &File, options: &OpenOptions) -> io::Result<File> {
    #[cfg(target_os = "linux")]
    {
        let options = OpenOptions {
            create: false,
            no_follow: false,
            unnamed: false,
            ..*options
        };
        open(&descriptor_link(file), &options)
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = (file, options);
        Err(io::ErrorKind::NotFound.into())
    }
}

pub fn link_to(file: &File, path: &Path) -> io::Result<()> {
    #[cfg(target_os = "linux")]
    {
        let (from, to) = (c_path(&descriptor_link(file))?, c_path(path)?);
        // SAFETY: zero-terminated strings.
        check(unsafe {
            libc::linkat(
                libc::AT_FDCWD,
                from.as_ptr(),
                libc::AT_FDCWD,
                to.as_ptr(),
                libc::AT_SYMLINK_FOLLOW,
            )
        })
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = (file, path);
        Err(io::Error::from_raw_os_error(libc::EOPNOTSUPP))
    }
}
/// Where a file is, if the system can say.
#[cfg(target_os = "linux")]
pub fn path_of(file: &File) -> Option<PathBuf> {
    let link = format!("/proc/self/fd/{}", file.as_raw_fd());
    std::fs::read_link(link)
        .ok()
        .filter(|path| path.is_absolute())
}
#[cfg(target_vendor = "apple")]
pub fn path_of(file: &File) -> Option<PathBuf> {
    let mut buffer = [0u8; libc::PATH_MAX as usize];
    // SAFETY: F_GETPATH writes a string of at most PATH_MAX bytes.
    let result = unsafe { libc::fcntl(file.as_raw_fd(), libc::F_GETPATH, buffer.as_mut_ptr()) };
    let path = CStr::from_bytes_until_nul(&buffer).ok()?;
    (result == 0).then(|| PathBuf::from(OsStr::from_bytes(path.to_bytes())))
}
#[cfg(not(any(target_os = "linux", target_vendor = "apple")))]
pub fn path_of(_file: &File) -> Option<PathBuf> {
    None
}
