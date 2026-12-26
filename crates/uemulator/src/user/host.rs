//! What a user-mode program gets from the host, behind traits the embedder implements. Paths are
//! bytes, `/`-separated and absolute; whether `/` is the host's root or a directory of it is the
//! embedder's choice. Errors are Linux's, so an implementation translates its host's.

use super::errno::Errno;
use super::network::{HostSocket, NetworkInterface, SocketFamily, SocketKind};
pub use super::termios::{Terminal, TerminalChange, Termios, WindowSize};
#[cfg(freestanding)]
use crate::prelude::*;

/// Names something the host can wait for; only `UserHost::wait` gives it a meaning.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct HostToken(pub u64);

/// Readiness, with the bits of Linux's `poll`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct PollEvents(pub u16);

impl PollEvents {
    pub const IN: PollEvents = PollEvents(0x1);
    pub const PRI: PollEvents = PollEvents(0x2);
    pub const OUT: PollEvents = PollEvents(0x4);
    pub const ERR: PollEvents = PollEvents(0x8);
    pub const HUP: PollEvents = PollEvents(0x10);
    pub const NVAL: PollEvents = PollEvents(0x20);
    /// The other side will send no more, but may still read.
    pub const RDHUP: PollEvents = PollEvents(0x2000);
    /// Not Linux's, and never shown to a program: a FIFO has had both its ends open.
    pub(crate) const PEER: PollEvents = PollEvents(0x8000);
    /// Set together with IN and OUT for everything that has no out-of-band data.
    const RDNORM: PollEvents = PollEvents(0x40);
    const WRNORM: PollEvents = PollEvents(0x100);

    pub fn intersects(self, other: PollEvents) -> bool {
        self.0 & other.0 != 0
    }

    /// Adds the second names of IN and OUT, which a program may ask for instead.
    pub(crate) fn with_aliases(self) -> PollEvents {
        let mut events = self;
        if self.intersects(PollEvents::IN) {
            events = events | PollEvents::RDNORM;
        }
        if self.intersects(PollEvents::OUT) {
            events = events | PollEvents::WRNORM;
        }
        events
    }

    /// The opposite: what a program asks for in terms of what `poll` returns.
    pub(crate) fn without_aliases(self) -> PollEvents {
        let mut events = self;
        if self.intersects(PollEvents::RDNORM) {
            events = events | PollEvents::IN;
        }
        if self.intersects(PollEvents::WRNORM) {
            events = events | PollEvents::OUT;
        }
        let known = PollEvents::IN
            | PollEvents::PRI
            | PollEvents::OUT
            | PollEvents::ERR
            | PollEvents::HUP
            | PollEvents::RDHUP;
        events & known
    }
}

impl core::ops::BitAnd for PollEvents {
    type Output = PollEvents;
    fn bitand(self, other: PollEvents) -> PollEvents {
        PollEvents(self.0 & other.0)
    }
}

impl core::ops::BitOr for PollEvents {
    type Output = PollEvents;
    fn bitor(self, other: PollEvents) -> PollEvents {
        PollEvents(self.0 | other.0)
    }
}

#[derive(Debug, Clone, Copy)]
pub struct PollRequest {
    pub token: HostToken,
    pub events: PollEvents,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ClockKind {
    /// Nanoseconds since the Unix epoch.
    Realtime,
    /// Nanoseconds that never go back, from any origin.
    Monotonic,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum FileKind {
    #[default]
    Regular,
    Directory,
    Symlink,
    CharacterDevice,
    BlockDevice,
    Fifo,
    Socket,
    /// Has no type bits: an epoll instance, an event counter.
    Anonymous,
}

#[derive(Debug, Clone, Copy, Default)]
pub struct Metadata {
    pub kind: FileKind,
    /// The nine permission bits and setuid, setgid and sticky.
    pub permissions: u16,
    pub device: u64,
    pub inode: u64,
    pub links: u64,
    pub user: u32,
    pub group: u32,
    /// Linux's encoding of a device file's own number.
    pub special_device: u64,
    pub size: u64,
    /// 512-byte units.
    pub blocks: u64,
    pub accessed_ns: i64,
    pub modified_ns: i64,
    pub changed_ns: i64,
    /// When the file was made, where the host knows.
    pub created_ns: Option<i64>,
}

#[derive(Debug, Clone, Copy, Default)]
pub struct OpenOptions {
    pub read: bool,
    pub write: bool,
    pub create: bool,
    /// With `create`: fail if it exists.
    pub exclusive: bool,
    pub truncate: bool,
    pub directory: bool,
    /// Fail with ELOOP on a symbolic link.
    pub no_follow: bool,
    /// Make a file without a name in the directory that `path` is (`O_TMPFILE`), which `link_to` may
    /// name later. `exclusive` then says that it never will.
    pub unnamed: bool,
    /// Permissions of a file this creates, the umask already applied.
    pub permissions: u16,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DirectoryEntry {
    pub name: Vec<u8>,
    pub kind: FileKind,
    pub inode: u64,
}

/// What `rename` does when the new name exists.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RenameMode {
    Replace,
    /// Fail with EEXIST.
    KeepExisting,
    /// Each gets the other's name.
    Exchange,
}

/// What `HostFile::allocate` does to a range of a file.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FileAllocation {
    /// Reserve space, and grow the file if the range ends behind its end.
    Reserve,
    /// Reserve space and leave the size alone.
    ReserveKeepingSize,
    /// Read as zeros from now on, without space behind it. The size stays.
    PunchHole,
    /// Read as zeros from now on.
    Zero,
    ZeroKeepingSize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SeekOrigin {
    Start,
    Current,
    End,
}

/// A file system, for `statfs`.
#[derive(Debug, Clone, Copy, Default)]
pub struct FilesystemStatistics {
    /// Linux's magic number of its kind.
    pub kind: u64,
    pub block_bytes: u64,
    pub blocks: u64,
    pub free_blocks: u64,
    /// Free to those without privileges.
    pub available_blocks: u64,
    pub inodes: u64,
    pub free_inodes: u64,
    pub id: u64,
    pub longest_name: u64,
    /// `ST_RDONLY` and the like.
    pub flags: u64,
}

/// `access`: what is to be allowed. None of them asks whether the file exists.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct FileAccess {
    pub read: bool,
    pub write: bool,
    pub execute: bool,
}

/// An open file of the host's. Methods take `&self`: descriptors are shared between processes.
/// None may block: what would has to return EAGAIN and have a `token`.
pub trait HostFile: Send + Sync {
    /// Reads where the host is, for files without positions (terminals, pipes).
    fn read(&self, buffer: &mut [u8]) -> Result<usize, Errno>;
    fn write(&self, bytes: &[u8]) -> Result<usize, Errno>;
    fn read_at(&self, _buffer: &mut [u8], _offset: u64) -> Result<usize, Errno> {
        Err(Errno::ESPIPE)
    }
    fn write_at(&self, _bytes: &[u8], _offset: u64) -> Result<usize, Errno> {
        Err(Errno::ESPIPE)
    }
    /// Whether `read_at` and `write_at` work, so the kernel keeps the position.
    fn is_seekable(&self) -> bool {
        false
    }
    fn metadata(&self) -> Result<Metadata, Errno>;
    fn set_size(&self, _size: u64) -> Result<(), Errno> {
        Err(Errno::EINVAL)
    }
    fn sync(&self) -> Result<(), Errno> {
        Ok(())
    }
    /// What it is ready for now. Always ready unless overridden.
    fn poll(&self) -> PollEvents {
        PollEvents::IN | PollEvents::OUT
    }
    fn token(&self) -> Option<HostToken> {
        None
    }
    /// Where the program finds a file it was started with, if it can.
    fn path(&self) -> Option<Vec<u8>> {
        None
    }
    /// Moves the position of a file whose position is the host's, and returns the new one.
    fn seek(&self, _offset: i64, _from: SeekOrigin) -> Result<u64, Errno> {
        Err(Errno::ESPIPE)
    }
    /// The first byte from `offset` on that is data, or that is a hole (the end counts as one).
    /// ENXIO when there is none. A host without holes says that all of it is data.
    fn find_extent(&self, offset: u64, hole: bool) -> Result<u64, Errno> {
        let size = self.metadata()?.size;
        if offset >= size {
            return Err(Errno::ENXIO);
        }
        Ok(if hole { size } else { offset })
    }
    fn allocate(&self, how: FileAllocation, offset: u64, length: u64) -> Result<(), Errno> {
        let end = offset.checked_add(length).ok_or(Errno::EFBIG)?;
        match how {
            FileAllocation::Reserve if end > self.metadata()?.size => self.set_size(end),
            FileAllocation::Reserve | FileAllocation::ReserveKeepingSize => Ok(()),
            _ => Err(Errno::EOPNOTSUPP),
        }
    }
    fn set_permissions(&self, _permissions: u16) -> Result<(), Errno> {
        Err(Errno::EOPNOTSUPP)
    }
    /// `None` leaves one as it is.
    fn set_owner(&self, _user: Option<u32>, _group: Option<u32>) -> Result<(), Errno> {
        Err(Errno::EOPNOTSUPP)
    }
    /// Nanoseconds since the Unix epoch; `None` leaves one as it is.
    fn set_times(&self, _accessed: Option<i64>, _modified: Option<i64>) -> Result<(), Errno> {
        Err(Errno::EOPNOTSUPP)
    }
    fn statistics(&self) -> Result<FilesystemStatistics, Errno> {
        Err(Errno::ENOSYS)
    }
    /// Opens the same file once more, with a position of its own, even when it has no name left.
    fn reopen(&self, _options: &OpenOptions) -> Result<Box<dyn HostFile>, Errno> {
        Err(Errno::ENOENT)
    }
    /// Gives a file opened with `OpenOptions::unnamed` a name.
    fn link_to(&self, _path: &[u8]) -> Result<(), Errno> {
        Err(Errno::EOPNOTSUPP)
    }
    /// Bytes a `read` could return now, where the host can say (FIONREAD).
    fn available(&self) -> Result<usize, Errno> {
        Err(Errno::ENOTTY)
    }
    /// Its settings, if it is a terminal.
    fn terminal(&self) -> Option<&dyn Terminal> {
        None
    }
}

/// Whom the program runs as.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Identity {
    pub user: u32,
    pub group: u32,
    /// Supplementary groups.
    pub groups: Vec<u32>,
}

/// The operating system under the program. The kernel resolves paths itself (`vfs`): what it passes
/// has no `.` or `..` and no symbolic link but the last component, which no method follows.
pub trait UserHost: Send {
    fn now_ns(&self, clock: ClockKind) -> u64;
    /// Good random bytes: programs make keys from them.
    fn random(&mut self, buffer: &mut [u8]);
    /// The first process's user and groups. Root by default, for hosts without numeric users.
    fn identity(&self) -> Identity {
        Identity::default()
    }
    /// The program's descriptors 0 to 2.
    fn standard_stream(&mut self, number: u32) -> Option<Box<dyn HostFile>>;
    fn open(&mut self, path: &[u8], options: &OpenOptions) -> Result<Box<dyn HostFile>, Errno>;
    /// TODO(host): drop `follow`; the kernel never asks for it.
    fn metadata(&mut self, path: &[u8], follow: bool) -> Result<Metadata, Errno>;
    fn read_link(&mut self, path: &[u8]) -> Result<Vec<u8>, Errno>;
    /// Without `.` and `..`.
    fn read_directory(&mut self, _path: &[u8]) -> Result<Vec<DirectoryEntry>, Errno> {
        Err(Errno::ENOSYS)
    }
    fn create_directory(&mut self, _path: &[u8], _permissions: u16) -> Result<(), Errno> {
        Err(Errno::ENOSYS)
    }
    /// A device, a FIFO or a socket's name. EPERM where the host has no such files.
    fn create_special(
        &mut self,
        _path: &[u8],
        _kind: FileKind,
        _permissions: u16,
        _device: u64,
    ) -> Result<(), Errno> {
        Err(Errno::EPERM)
    }
    fn remove_directory(&mut self, _path: &[u8]) -> Result<(), Errno> {
        Err(Errno::ENOSYS)
    }
    fn remove_file(&mut self, _path: &[u8]) -> Result<(), Errno> {
        Err(Errno::ENOSYS)
    }
    fn rename(&mut self, _from: &[u8], _to: &[u8], _mode: RenameMode) -> Result<(), Errno> {
        Err(Errno::ENOSYS)
    }
    fn link(&mut self, _from: &[u8], _to: &[u8]) -> Result<(), Errno> {
        Err(Errno::EPERM)
    }
    fn create_symlink(&mut self, _target: &[u8], _path: &[u8]) -> Result<(), Errno> {
        Err(Errno::EPERM)
    }
    fn set_permissions(&mut self, _path: &[u8], _permissions: u16) -> Result<(), Errno> {
        Err(Errno::ENOSYS)
    }
    /// `None` leaves one as it is. A symbolic link's own owner changes, as with `set_times`.
    fn set_owner(
        &mut self,
        _path: &[u8],
        _user: Option<u32>,
        _group: Option<u32>,
    ) -> Result<(), Errno> {
        Err(Errno::ENOSYS)
    }
    fn set_times(
        &mut self,
        _path: &[u8],
        _accessed: Option<i64>,
        _modified: Option<i64>,
    ) -> Result<(), Errno> {
        Err(Errno::ENOSYS)
    }
    /// EACCES unless all of `access` is allowed.
    fn check_access(&mut self, _path: &[u8], _access: FileAccess) -> Result<(), Errno> {
        Ok(())
    }
    fn statistics(&mut self, _path: &[u8]) -> Result<FilesystemStatistics, Errno> {
        Err(Errno::ENOSYS)
    }
    /// Everything written so far to stable storage.
    fn sync(&mut self) {}
    /// EAFNOSUPPORT, the default: a host without a network, or one the program may not use.
    fn socket(
        &mut self,
        _family: SocketFamily,
        _kind: SocketKind,
    ) -> Result<Box<dyn HostSocket>, Errno> {
        Err(Errno::EAFNOSUPPORT)
    }
    /// Connects to the Unix socket of one of the host's own programs, at a path it listens on.
    fn connect_unix(
        &mut self,
        _path: &[u8],
        _kind: SocketKind,
    ) -> Result<Box<dyn HostSocket>, Errno> {
        Err(Errno::ECONNREFUSED)
    }
    /// Makes the file a Unix socket is bound to. It only marks the place: connections go from one
    /// of our processes to another, not through the host. EEXIST if there is something.
    fn create_socket_file(&mut self, _path: &[u8], _permissions: u16) -> Result<(), Errno> {
        Err(Errno::EPERM)
    }
    fn network_interfaces(&mut self) -> Vec<NetworkInterface> {
        vec![NetworkInterface::loopback()]
    }
    /// Sleeps until one of `requests` is ready or `timeout_ns` has passed (`None`: no limit). May
    /// return early.
    fn wait(&mut self, requests: &[PollRequest], timeout_ns: Option<u64>);
    /// The next signal the host got for the program since the last call (Ctrl-C, a request to
    /// end, a new window size), by its Linux number. Its arrival ends a `wait`.
    fn take_signal(&mut self) -> Option<u8> {
        None
    }
    /// Signals the program starts with ignored, as `nohup` arranges: bit `n - 1` is signal `n`.
    fn ignored_signals(&self) -> u64 {
        0
    }
    /// Every process of the program is stopped, by `signal`: stops the emulator too, for the
    /// shell that started it, and returns true once it runs again. False: it cannot.
    fn stop(&mut self, _signal: u8) -> bool {
        false
    }
    /// A line for whoever debugs the emulator, not the program's output.
    fn log(&mut self, _message: &str) {}
}
