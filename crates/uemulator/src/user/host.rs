//! What a user-mode program gets from the host, behind traits the embedder implements. Paths are
//! bytes, `/`-separated and absolute; whether `/` is the host's root or a directory of it is the
//! embedder's choice. Errors are Linux's, so an implementation translates its host's.

use super::errno::Errno;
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
    pub const OUT: PollEvents = PollEvents(0x4);
    pub const ERR: PollEvents = PollEvents(0x8);
    pub const HUP: PollEvents = PollEvents(0x10);

    pub fn intersects(self, other: PollEvents) -> bool {
        self.0 & other.0 != 0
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
    /// Permissions of a file this creates, the umask already applied.
    pub permissions: u16,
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
}

/// Whom the program runs as.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Identity {
    pub user: u32,
    pub group: u32,
    /// Supplementary groups.
    pub groups: Vec<u32>,
}

/// The operating system under the program.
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
    fn metadata(&mut self, path: &[u8], follow: bool) -> Result<Metadata, Errno>;
    fn read_link(&mut self, path: &[u8]) -> Result<Vec<u8>, Errno>;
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
