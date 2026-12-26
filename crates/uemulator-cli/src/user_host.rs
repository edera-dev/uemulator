//! The host behind `uemulator run`: this process's files, clocks and terminal.
//! TODO(host): Windows; everything that `std` does not offer there reports ENOSYS for now.

use std::ffi::OsStr;
use std::fs::File;
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use uemulator::{
    ClockKind, Errno, FileKind, HostFile, HostToken, Metadata, OpenOptions, PollEvents,
    PollRequest, UserHost,
};
#[cfg(unix)]
use uemulator::{
    DirectoryEntry, FileAccess, FileAllocation, FilesystemStatistics, RenameMode, SeekOrigin,
};

#[cfg(unix)]
use crate::user_files;

pub struct StdHost {
    root: Arc<PathBuf>,
    /// Paths go to the host as they are.
    is_host_root: bool,
    debug: bool,
    started: Instant,
}

impl StdHost {
    pub fn new(root: Option<PathBuf>, debug: bool) -> io::Result<Self> {
        Ok(StdHost {
            is_host_root: root.is_none(),
            root: Arc::new(
                root.map_or_else(|| Ok(PathBuf::from("/")), |root| root.canonicalize())?,
            ),
            debug,
            started: Instant::now(),
        })
    }

    /// Where the program starts: here, unless it cannot see here.
    pub fn working_directory(&self) -> Vec<u8> {
        match std::env::current_dir() {
            Ok(directory) if self.is_host_root && cfg!(unix) => {
                directory.as_os_str().as_encoded_bytes().to_vec()
            }
            _ => b"/".to_vec(),
        }
    }

    fn host_path(&self, path: &[u8]) -> Result<PathBuf, Errno> {
        host_path(&self.root, path)
    }
}

fn host_path(root: &Path, path: &[u8]) -> Result<PathBuf, Errno> {
    let relative = path
        .iter()
        .position(|&byte| byte != b'/')
        .map_or(&[][..], |start| &path[start..]);
    #[cfg(unix)]
    let relative: &OsStr = std::os::unix::ffi::OsStrExt::from_bytes(relative);
    #[cfg(not(unix))]
    let relative: &OsStr = std::str::from_utf8(relative)
        .map(OsStr::new)
        .map_err(|_| Errno::ENOENT)?;
    Ok(root.join(relative))
}

impl UserHost for StdHost {
    fn now_ns(&self, clock: ClockKind) -> u64 {
        let elapsed = match clock {
            ClockKind::Realtime => SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap_or_default(),
            ClockKind::Monotonic => self.started.elapsed(),
        };
        elapsed.as_nanos() as u64
    }

    fn random(&mut self, buffer: &mut [u8]) {
        getrandom::fill(buffer).expect("the host has random numbers");
    }

    fn standard_stream(&mut self, number: u32) -> Option<Box<dyn HostFile>> {
        Some(Box::new(StandardStream {
            number,
            is_host_root: self.is_host_root,
        }))
    }

    fn open(&mut self, path: &[u8], options: &OpenOptions) -> Result<Box<dyn HostFile>, Errno> {
        let path = self.host_path(path)?;
        #[cfg(unix)]
        let file = user_files::open(&path, options).map_err(errno)?;
        #[cfg(not(unix))]
        let file = std::fs::OpenOptions::new()
            .read(options.read || !options.write)
            .write(options.write)
            .truncate(options.truncate && options.write)
            .create(options.create && options.write)
            .create_new(options.create && options.write && options.exclusive)
            .open(path)
            .map_err(errno)?;
        let seekable = file.metadata().map_err(errno)?.is_file();
        Ok(Box::new(DiskFile {
            file,
            seekable,
            root: self.root.clone(),
        }))
    }

    fn metadata(&mut self, path: &[u8], follow: bool) -> Result<Metadata, Errno> {
        let path = self.host_path(path)?;
        let metadata = if follow {
            std::fs::metadata(path)
        } else {
            std::fs::symlink_metadata(path)
        };
        Ok(convert_metadata(&metadata.map_err(errno)?))
    }

    fn read_link(&mut self, path: &[u8]) -> Result<Vec<u8>, Errno> {
        let target = std::fs::read_link(self.host_path(path)?).map_err(errno)?;
        Ok(target.as_os_str().as_encoded_bytes().to_vec())
    }

    #[cfg(unix)]
    fn read_directory(&mut self, path: &[u8]) -> Result<Vec<DirectoryEntry>, Errno> {
        user_files::read_directory(&self.host_path(path)?).map_err(errno)
    }
    #[cfg(unix)]
    fn create_directory(&mut self, path: &[u8], permissions: u16) -> Result<(), Errno> {
        user_files::create_directory(&self.host_path(path)?, permissions).map_err(errno)
    }
    #[cfg(unix)]
    fn create_special(
        &mut self,
        path: &[u8],
        kind: FileKind,
        permissions: u16,
        device: u64,
    ) -> Result<(), Errno> {
        user_files::create_special(&self.host_path(path)?, kind, permissions, device).map_err(errno)
    }
    #[cfg(unix)]
    fn remove_directory(&mut self, path: &[u8]) -> Result<(), Errno> {
        std::fs::remove_dir(self.host_path(path)?).map_err(errno)
    }
    #[cfg(unix)]
    fn remove_file(&mut self, path: &[u8]) -> Result<(), Errno> {
        std::fs::remove_file(self.host_path(path)?).map_err(errno)
    }
    #[cfg(unix)]
    fn rename(&mut self, from: &[u8], to: &[u8], mode: RenameMode) -> Result<(), Errno> {
        user_files::rename(&self.host_path(from)?, &self.host_path(to)?, mode).map_err(errno)
    }
    #[cfg(unix)]
    fn link(&mut self, from: &[u8], to: &[u8]) -> Result<(), Errno> {
        std::fs::hard_link(self.host_path(from)?, self.host_path(to)?).map_err(errno)
    }
    #[cfg(unix)]
    fn create_symlink(&mut self, target: &[u8], path: &[u8]) -> Result<(), Errno> {
        let target: &OsStr = std::os::unix::ffi::OsStrExt::from_bytes(target);
        std::os::unix::fs::symlink(target, self.host_path(path)?).map_err(errno)
    }
    #[cfg(unix)]
    fn set_permissions(&mut self, path: &[u8], permissions: u16) -> Result<(), Errno> {
        user_files::set_permissions(&self.host_path(path)?, permissions).map_err(errno)
    }
    #[cfg(unix)]
    fn set_owner(
        &mut self,
        path: &[u8],
        user: Option<u32>,
        group: Option<u32>,
    ) -> Result<(), Errno> {
        std::os::unix::fs::lchown(self.host_path(path)?, user, group).map_err(errno)
    }
    #[cfg(unix)]
    fn set_times(
        &mut self,
        path: &[u8],
        accessed: Option<i64>,
        modified: Option<i64>,
    ) -> Result<(), Errno> {
        user_files::set_times(&self.host_path(path)?, accessed, modified).map_err(errno)
    }
    #[cfg(unix)]
    fn check_access(&mut self, path: &[u8], access: FileAccess) -> Result<(), Errno> {
        user_files::check_access(&self.host_path(path)?, access).map_err(errno)
    }
    #[cfg(unix)]
    fn statistics(&mut self, path: &[u8]) -> Result<FilesystemStatistics, Errno> {
        user_files::statistics(&self.host_path(path)?).map_err(errno)
    }
    #[cfg(unix)]
    fn sync(&mut self) {
        // SAFETY: no arguments.
        unsafe { libc::sync() };
    }

    fn wait(&mut self, requests: &[PollRequest], timeout_ns: Option<u64>) {
        // One more than `poll` counts in, so a deadline has passed when it returns.
        let timeout = timeout_ns.map(|ns| Duration::from_nanos(ns) + Duration::from_millis(1));
        #[cfg(unix)]
        {
            let mut entries: Vec<libc::pollfd> = requests
                .iter()
                .map(|request| libc::pollfd {
                    fd: request.token.0 as libc::c_int,
                    events: request.events.0 as libc::c_short,
                    revents: 0,
                })
                .collect();
            let timeout = timeout.map_or(-1, |timeout| timeout.as_millis() as libc::c_int);
            // SAFETY: `entries` is a live array of that many `pollfd`s for the whole call.
            unsafe {
                libc::poll(entries.as_mut_ptr(), entries.len() as libc::nfds_t, timeout);
            }
        }
        #[cfg(not(unix))]
        if requests.is_empty()
            && let Some(timeout) = timeout
        {
            std::thread::sleep(timeout);
        }
    }

    fn log(&mut self, message: &str) {
        if self.debug {
            eprintln!("uemulator: {message}");
        }
    }
}

struct DiskFile {
    file: File,
    seekable: bool,
    root: Arc<PathBuf>,
}

impl HostFile for DiskFile {
    fn read(&self, buffer: &mut [u8]) -> Result<usize, Errno> {
        (&self.file).read(buffer).map_err(errno)
    }
    fn write(&self, bytes: &[u8]) -> Result<usize, Errno> {
        (&self.file).write(bytes).map_err(errno)
    }
    fn read_at(&self, buffer: &mut [u8], offset: u64) -> Result<usize, Errno> {
        #[cfg(unix)]
        let result = std::os::unix::fs::FileExt::read_at(&self.file, buffer, offset);
        #[cfg(windows)]
        let result = std::os::windows::fs::FileExt::seek_read(&self.file, buffer, offset);
        result.map_err(errno)
    }
    fn write_at(&self, bytes: &[u8], offset: u64) -> Result<usize, Errno> {
        #[cfg(unix)]
        let result = std::os::unix::fs::FileExt::write_at(&self.file, bytes, offset);
        #[cfg(windows)]
        let result = std::os::windows::fs::FileExt::seek_write(&self.file, bytes, offset);
        result.map_err(errno)
    }
    fn is_seekable(&self) -> bool {
        self.seekable
    }
    fn metadata(&self) -> Result<Metadata, Errno> {
        Ok(convert_metadata(&self.file.metadata().map_err(errno)?))
    }
    fn set_size(&self, size: u64) -> Result<(), Errno> {
        self.file.set_len(size).map_err(errno)
    }
    fn sync(&self) -> Result<(), Errno> {
        self.file.sync_all().map_err(errno)
    }
    #[cfg(unix)]
    fn poll(&self) -> PollEvents {
        if self.seekable {
            return PollEvents::IN | PollEvents::OUT;
        }
        ready(std::os::fd::AsRawFd::as_raw_fd(&self.file))
    }
    #[cfg(unix)]
    fn token(&self) -> Option<HostToken> {
        let descriptor = std::os::fd::AsRawFd::as_raw_fd(&self.file);
        (!self.seekable).then_some(HostToken(descriptor as u64))
    }
    #[cfg(unix)]
    fn seek(&self, offset: i64, from: SeekOrigin) -> Result<u64, Errno> {
        user_files::seek(std::os::fd::AsRawFd::as_raw_fd(&self.file), offset, from).map_err(errno)
    }
    #[cfg(unix)]
    fn find_extent(&self, offset: u64, hole: bool) -> Result<u64, Errno> {
        user_files::find_extent(&self.file, offset, hole).map_err(errno)
    }
    #[cfg(unix)]
    fn allocate(&self, how: FileAllocation, offset: u64, length: u64) -> Result<(), Errno> {
        if let Some(result) = user_files::allocate(&self.file, how, offset, length) {
            return result.map_err(errno);
        }
        match how {
            FileAllocation::Reserve if offset + length > self.metadata()?.size => {
                self.set_size(offset + length)
            }
            FileAllocation::Reserve | FileAllocation::ReserveKeepingSize => Ok(()),
            _ => Err(Errno::EOPNOTSUPP),
        }
    }
    #[cfg(unix)]
    fn set_permissions(&self, permissions: u16) -> Result<(), Errno> {
        let permissions = std::os::unix::fs::PermissionsExt::from_mode(permissions as u32);
        self.file.set_permissions(permissions).map_err(errno)
    }
    #[cfg(unix)]
    fn set_owner(&self, user: Option<u32>, group: Option<u32>) -> Result<(), Errno> {
        std::os::unix::fs::fchown(&self.file, user, group).map_err(errno)
    }
    #[cfg(unix)]
    fn set_times(&self, accessed: Option<i64>, modified: Option<i64>) -> Result<(), Errno> {
        user_files::set_file_times(&self.file, accessed, modified).map_err(errno)
    }
    #[cfg(unix)]
    fn statistics(&self) -> Result<FilesystemStatistics, Errno> {
        user_files::file_statistics(&self.file).map_err(errno)
    }
    #[cfg(unix)]
    fn reopen(&self, options: &OpenOptions) -> Result<Box<dyn HostFile>, Errno> {
        Ok(Box::new(DiskFile {
            file: user_files::reopen(&self.file, options).map_err(errno)?,
            seekable: self.seekable,
            root: self.root.clone(),
        }))
    }
    #[cfg(unix)]
    fn link_to(&self, path: &[u8]) -> Result<(), Errno> {
        user_files::link_to(&self.file, &host_path(&self.root, path)?).map_err(errno)
    }
}

/// Readiness of this moment. The descriptor itself may be blocking: other programs share the
/// standard ones.
#[cfg(unix)]
fn ready(descriptor: std::os::fd::RawFd) -> PollEvents {
    let mut entry = libc::pollfd {
        fd: descriptor,
        events: libc::POLLIN | libc::POLLOUT,
        revents: 0,
    };
    // SAFETY: one live `pollfd`.
    unsafe { libc::poll(&mut entry, 1, 0) };
    PollEvents(entry.revents as u16)
}

struct StandardStream {
    number: u32,
    is_host_root: bool,
}

impl StandardStream {
    #[cfg(unix)]
    fn ready(&self) -> PollEvents {
        ready(self.number as libc::c_int)
    }
    /// The same description, as a file of our own to call things on.
    #[cfg(unix)]
    fn duplicate(&self) -> Result<File, Errno> {
        use std::os::fd::BorrowedFd;
        // SAFETY: descriptors 0 to 2 stay open for the whole run.
        let descriptor = unsafe { BorrowedFd::borrow_raw(self.number as libc::c_int) };
        Ok(File::from(descriptor.try_clone_to_owned().map_err(errno)?))
    }
    #[cfg(not(unix))]
    fn ready(&self) -> PollEvents {
        PollEvents::IN | PollEvents::OUT
    }
}

impl HostFile for StandardStream {
    fn read(&self, buffer: &mut [u8]) -> Result<usize, Errno> {
        if !self
            .ready()
            .intersects(PollEvents::IN | PollEvents::HUP | PollEvents::ERR)
        {
            return Err(Errno::EAGAIN);
        }
        #[cfg(unix)]
        {
            // `std`'s stdin buffers, which would make `ready` lie.
            // SAFETY: `buffer` is writable for its length.
            let count = unsafe {
                libc::read(
                    self.number as libc::c_int,
                    buffer.as_mut_ptr().cast(),
                    buffer.len(),
                )
            };
            usize::try_from(count).map_err(|_| errno(io::Error::last_os_error()))
        }
        #[cfg(not(unix))]
        io::stdin().read(buffer).map_err(errno)
    }
    fn write(&self, bytes: &[u8]) -> Result<usize, Errno> {
        let result = match self.number {
            2 => io::stderr().write(bytes),
            _ => {
                let mut stdout = io::stdout();
                stdout
                    .write(bytes)
                    .and_then(|count| stdout.flush().map(|()| count))
            }
        };
        result.map_err(errno)
    }
    fn metadata(&self) -> Result<Metadata, Errno> {
        #[cfg(unix)]
        {
            let file = self.duplicate()?;
            Ok(convert_metadata(&file.metadata().map_err(errno)?))
        }
        #[cfg(not(unix))]
        Ok(Metadata {
            kind: FileKind::CharacterDevice,
            permissions: 0o620,
            ..Default::default()
        })
    }
    fn poll(&self) -> PollEvents {
        self.ready()
    }
    fn token(&self) -> Option<HostToken> {
        Some(HostToken(self.number as u64))
    }
    #[cfg(unix)]
    fn read_at(&self, buffer: &mut [u8], offset: u64) -> Result<usize, Errno> {
        std::os::unix::fs::FileExt::read_at(&self.duplicate()?, buffer, offset).map_err(errno)
    }
    #[cfg(unix)]
    fn write_at(&self, bytes: &[u8], offset: u64) -> Result<usize, Errno> {
        std::os::unix::fs::FileExt::write_at(&self.duplicate()?, bytes, offset).map_err(errno)
    }
    #[cfg(unix)]
    fn set_size(&self, size: u64) -> Result<(), Errno> {
        self.duplicate()?.set_len(size).map_err(errno)
    }
    #[cfg(unix)]
    fn sync(&self) -> Result<(), Errno> {
        self.duplicate()?.sync_all().map_err(errno)
    }
    /// The position is shared with whoever started the emulator, as `(a; b) > file` needs.
    #[cfg(unix)]
    fn seek(&self, offset: i64, from: SeekOrigin) -> Result<u64, Errno> {
        user_files::seek(self.number as libc::c_int, offset, from).map_err(errno)
    }
    /// TODO(host): macOS has it as F_GETPATH.
    #[cfg(target_os = "linux")]
    fn path(&self) -> Option<Vec<u8>> {
        if !self.is_host_root {
            return None;
        }
        let path = std::fs::read_link(format!("/proc/self/fd/{}", self.number)).ok()?;
        (path.is_absolute() && path.exists()).then(|| path.as_os_str().as_encoded_bytes().to_vec())
    }
    #[cfg(unix)]
    fn set_permissions(&self, permissions: u16) -> Result<(), Errno> {
        let permissions = std::os::unix::fs::PermissionsExt::from_mode(permissions as u32);
        self.duplicate()?
            .set_permissions(permissions)
            .map_err(errno)
    }
    #[cfg(unix)]
    fn set_owner(&self, user: Option<u32>, group: Option<u32>) -> Result<(), Errno> {
        std::os::unix::fs::fchown(self.duplicate()?, user, group).map_err(errno)
    }
    #[cfg(unix)]
    fn set_times(&self, accessed: Option<i64>, modified: Option<i64>) -> Result<(), Errno> {
        user_files::set_file_times(&self.duplicate()?, accessed, modified).map_err(errno)
    }
    #[cfg(unix)]
    fn statistics(&self) -> Result<FilesystemStatistics, Errno> {
        user_files::file_statistics(&self.duplicate()?).map_err(errno)
    }
}

#[cfg(unix)]
fn convert_metadata(metadata: &std::fs::Metadata) -> Metadata {
    use std::os::unix::fs::MetadataExt;
    const NS_PER_SECOND: i64 = 1_000_000_000;
    Metadata {
        kind: user_files::file_kind(metadata.file_type()),
        permissions: metadata.mode() as u16 & 0o7777,
        device: metadata.dev(),
        inode: metadata.ino(),
        links: metadata.nlink(),
        user: metadata.uid(),
        group: metadata.gid(),
        special_device: metadata.rdev(),
        size: metadata.size(),
        blocks: metadata.blocks(),
        accessed_ns: metadata.atime() * NS_PER_SECOND + metadata.atime_nsec(),
        modified_ns: metadata.mtime() * NS_PER_SECOND + metadata.mtime_nsec(),
        changed_ns: metadata.ctime() * NS_PER_SECOND + metadata.ctime_nsec(),
        created_ns: metadata
            .created()
            .ok()
            .and_then(|time| time.duration_since(UNIX_EPOCH).ok())
            .map(|time| time.as_nanos() as i64),
    }
}

#[cfg(not(unix))]
fn convert_metadata(metadata: &std::fs::Metadata) -> Metadata {
    let ns = |time: io::Result<SystemTime>| {
        time.ok()
            .and_then(|time| time.duration_since(UNIX_EPOCH).ok())
            .map_or(0, |time| time.as_nanos() as i64)
    };
    const SECTOR: u64 = 512;
    Metadata {
        kind: if metadata.is_dir() {
            FileKind::Directory
        } else if metadata.is_symlink() {
            FileKind::Symlink
        } else {
            FileKind::Regular
        },
        // Windows has no execute permission to report.
        permissions: 0o755,
        links: 1,
        size: metadata.len(),
        blocks: metadata.len().div_ceil(SECTOR),
        accessed_ns: ns(metadata.accessed()),
        modified_ns: ns(metadata.modified()),
        changed_ns: ns(metadata.modified()),
        ..Default::default()
    }
}

fn errno(error: io::Error) -> Errno {
    #[cfg(target_os = "linux")]
    if let Some(number) = error.raw_os_error() {
        return Errno(number);
    }
    // The numbers that differ on a BSD and that a program looks at.
    #[cfg(unix)]
    if let Some(number) = error.raw_os_error() {
        for (host, errno) in [
            (libc::ELOOP, Errno::ELOOP),
            (libc::ENOTEMPTY, Errno::ENOTEMPTY),
            (libc::ENAMETOOLONG, Errno::ENAMETOOLONG),
            (libc::EOPNOTSUPP, Errno::EOPNOTSUPP),
            (libc::ENOTSUP, Errno::EOPNOTSUPP),
            (libc::EOVERFLOW, Errno::EOVERFLOW),
        ] {
            if number == host {
                return errno;
            }
        }
    }
    // The same numbers on every Unix up to ERANGE, except EAGAIN and EDEADLK.
    #[cfg(unix)]
    if let Some(number) = error.raw_os_error()
        && number <= libc::ERANGE
        && number != libc::EDEADLK
        && number != libc::EAGAIN
    {
        return Errno(number);
    }
    match error.kind() {
        io::ErrorKind::NotFound => Errno::ENOENT,
        io::ErrorKind::PermissionDenied => Errno::EACCES,
        io::ErrorKind::AlreadyExists => Errno::EEXIST,
        io::ErrorKind::WouldBlock => Errno::EAGAIN,
        io::ErrorKind::Interrupted => Errno::EINTR,
        io::ErrorKind::BrokenPipe => Errno::EPIPE,
        io::ErrorKind::NotADirectory => Errno::ENOTDIR,
        io::ErrorKind::IsADirectory => Errno::EISDIR,
        io::ErrorKind::DirectoryNotEmpty => Errno::ENOTEMPTY,
        io::ErrorKind::InvalidInput => Errno::EINVAL,
        io::ErrorKind::StorageFull => Errno::ENOSPC,
        io::ErrorKind::ReadOnlyFilesystem => Errno::EROFS,
        io::ErrorKind::InvalidFilename => Errno::ENAMETOOLONG,
        io::ErrorKind::CrossesDevices => Errno::EXDEV,
        _ => Errno::EIO,
    }
}
