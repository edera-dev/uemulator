//! Linux and macOS.

use std::ffi::OsStr;
use std::fs::{File, OpenOptions as StdOpenOptions};
use std::io::{self, Read, Write};
use std::os::fd::BorrowedFd;
use std::os::unix::fs::{FileExt, FileTypeExt, MetadataExt, OpenOptionsExt};
use std::path::PathBuf;
use std::time::{Duration, Instant};

use uemulator::{
    ClockKind, Errno, FileKind, HostFile, HostToken, Identity, Metadata, OpenOptions, PollEvents,
    PollRequest, UserHost,
};
#[cfg(unix)]
use uemulator::{HostSocket, NetworkInterface, SocketFamily, SocketKind};

#[cfg(unix)]
use crate::user_sockets;

use super::signals::HostSignals;
use super::{clock_ns, fill_random};

pub struct StdHost {
    root: PathBuf,
    /// Paths go to the host as they are.
    is_host_root: bool,
    debug: bool,
    has_network: bool,
    started: Instant,
    signals: HostSignals,
}

impl StdHost {
    pub fn new(root: Option<PathBuf>, debug: bool) -> io::Result<Self> {
        Ok(StdHost {
            is_host_root: root.is_none(),
            root: root.map_or_else(|| Ok(PathBuf::from("/")), |root| root.canonicalize())?,
            debug,
            has_network: true,
            started: Instant::now(),
            signals: HostSignals::install()?,
        })
    }

    /// No sockets of this host's, neither internet ones nor connections to its programs.
    pub fn without_network(mut self) -> Self {
        self.has_network = false;
        self
    }

    /// Where the program starts: here, unless it cannot see here.
    pub fn working_directory(&self) -> Vec<u8> {
        match std::env::current_dir() {
            Ok(directory) if self.is_host_root => directory.as_os_str().as_encoded_bytes().to_vec(),
            _ => b"/".to_vec(),
        }
    }

    fn host_path(&self, path: &[u8]) -> Result<PathBuf, Errno> {
        let relative = path
            .iter()
            .position(|&byte| byte != b'/')
            .map_or(&[][..], |start| &path[start..]);
        let relative: &OsStr = std::os::unix::ffi::OsStrExt::from_bytes(relative);
        Ok(self.root.join(relative))
    }
}

impl UserHost for StdHost {
    fn now_ns(&self, clock: ClockKind) -> u64 {
        clock_ns(clock, self.started)
    }

    fn random(&mut self, buffer: &mut [u8]) {
        fill_random(buffer);
    }

    #[cfg(unix)]
    fn identity(&self) -> Identity {
        // SAFETY: these take no pointers but `groups`, which has room for as many as it says.
        unsafe {
            let count = libc::getgroups(0, std::ptr::null_mut()).max(0);
            let mut groups = vec![0; count as usize];
            let count = libc::getgroups(count, groups.as_mut_ptr()).max(0);
            groups.truncate(count as usize);
            Identity {
                user: libc::geteuid(),
                group: libc::getegid(),
                groups,
            }
        }
    }

    fn standard_stream(&mut self, number: u32) -> Option<Box<dyn HostFile>> {
        Some(Box::new(StandardStream { number }))
    }

    fn open(&mut self, path: &[u8], options: &OpenOptions) -> Result<Box<dyn HostFile>, Errno> {
        let path = self.host_path(path)?;
        let mut open = StdOpenOptions::new();
        open.read(options.read || !options.write)
            .write(options.write)
            .truncate(options.truncate && options.write)
            .create(options.create && options.write)
            .create_new(options.create && options.write && options.exclusive);
        let mut flags = 0;
        if options.directory {
            flags |= libc::O_DIRECTORY;
        }
        if options.no_follow {
            flags |= libc::O_NOFOLLOW;
        }
        open.mode(options.permissions as u32).custom_flags(flags);
        let file = open.open(path).map_err(errno)?;
        let seekable = file.metadata().map_err(errno)?.is_file();
        Ok(Box::new(DiskFile { file, seekable }))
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
    fn socket(
        &mut self,
        family: SocketFamily,
        kind: SocketKind,
    ) -> Result<Box<dyn HostSocket>, Errno> {
        if !self.has_network {
            return Err(Errno::EAFNOSUPPORT);
        }
        user_sockets::open(family, kind)
    }

    #[cfg(unix)]
    fn connect_unix(
        &mut self,
        path: &[u8],
        kind: SocketKind,
    ) -> Result<Box<dyn HostSocket>, Errno> {
        if !self.has_network {
            return Err(Errno::ECONNREFUSED);
        }
        user_sockets::connect_unix(&self.host_path(path)?, kind)
    }

    #[cfg(unix)]
    fn create_socket_file(&mut self, path: &[u8], permissions: u16) -> Result<(), Errno> {
        user_sockets::create_socket_file(&self.host_path(path)?, permissions)
    }

    #[cfg(unix)]
    fn network_interfaces(&mut self) -> Vec<NetworkInterface> {
        if !self.has_network {
            return vec![NetworkInterface::loopback()];
        }
        user_sockets::network_interfaces()
    }

    fn wait(&mut self, requests: &[PollRequest], timeout_ns: Option<u64>) {
        // One more than `poll` counts in, so a deadline has passed when it returns.
        let timeout = timeout_ns.map(|ns| Duration::from_nanos(ns) + Duration::from_millis(1));
        let mut entries: Vec<libc::pollfd> = requests
            .iter()
            .map(|request| libc::pollfd {
                fd: request.token.0 as libc::c_int,
                events: request.events.0 as libc::c_short,
                revents: 0,
            })
            .collect();
        entries.push(libc::pollfd {
            fd: self.signals.wake_descriptor(),
            events: libc::POLLIN,
            revents: 0,
        });
        let timeout = timeout.map_or(-1, |timeout| timeout.as_millis() as libc::c_int);
        // SAFETY: `entries` is a live array of that many `pollfd`s for the whole call.
        unsafe {
            libc::poll(entries.as_mut_ptr(), entries.len() as libc::nfds_t, timeout);
        }
    }

    fn take_signal(&mut self) -> Option<u8> {
        self.signals.take()
    }

    fn ignored_signals(&self) -> u64 {
        self.signals.ignored
    }

    fn stop(&mut self, signal: u8) -> bool {
        self.signals.stop(signal);
        true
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
}

impl HostFile for DiskFile {
    fn read(&self, buffer: &mut [u8]) -> Result<usize, Errno> {
        (&self.file).read(buffer).map_err(errno)
    }
    fn write(&self, bytes: &[u8]) -> Result<usize, Errno> {
        (&self.file).write(bytes).map_err(errno)
    }
    fn read_at(&self, buffer: &mut [u8], offset: u64) -> Result<usize, Errno> {
        self.file.read_at(buffer, offset).map_err(errno)
    }
    fn write_at(&self, bytes: &[u8], offset: u64) -> Result<usize, Errno> {
        self.file.write_at(bytes, offset).map_err(errno)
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
}

struct StandardStream {
    number: u32,
}

impl StandardStream {
    /// Readiness of this moment. The descriptor itself stays blocking: other programs share it.
    fn ready(&self) -> PollEvents {
        let mut entry = libc::pollfd {
            fd: self.number as libc::c_int,
            events: libc::POLLIN | libc::POLLOUT,
            revents: 0,
        };
        // SAFETY: one live `pollfd`.
        unsafe { libc::poll(&mut entry, 1, 0) };
        PollEvents(entry.revents as u16)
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
        // SAFETY: descriptors 0 to 2 stay open for the whole run.
        let descriptor = unsafe { BorrowedFd::borrow_raw(self.number as libc::c_int) };
        let file = File::from(descriptor.try_clone_to_owned().map_err(errno)?);
        Ok(convert_metadata(&file.metadata().map_err(errno)?))
    }
    fn poll(&self) -> PollEvents {
        self.ready()
    }
    fn token(&self) -> Option<HostToken> {
        Some(HostToken(self.number as u64))
    }
}

fn convert_metadata(metadata: &std::fs::Metadata) -> Metadata {
    const NS_PER_SECOND: i64 = 1_000_000_000;
    let kind = metadata.file_type();
    Metadata {
        kind: if kind.is_dir() {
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
        },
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
    }
}

fn errno(error: io::Error) -> Errno {
    // The same numbers on every Unix up to ERANGE, except EAGAIN and EDEADLK.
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
