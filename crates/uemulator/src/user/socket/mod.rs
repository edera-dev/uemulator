//! Sockets: what a socket descriptor leads to. Internet sockets are the host's (`HostSocket`),
//! Unix and netlink sockets live here.

pub(crate) mod netlink;
pub(crate) mod unix;

use alloc::collections::BTreeMap;
use core::any::Any;

use self::netlink::Netlink;
use self::unix::{Endpoint, UnixKey};
use super::errno::Errno;
use super::file::{FileObject, OpenFile};
use super::host::{FileKind, HostToken, Metadata, PollEvents};
use super::network::{HostSocket, ReceiveFlags, SendFlags, SocketAddress, SocketKind};
use super::wait_queue::{Changes, Watcher};
#[cfg(freestanding)]
use crate::prelude::*;
use crate::sync::{Arc, Mutex, Weak};

/// Linux's address families, which are also what `SO_DOMAIN` says.
pub(crate) const AF_UNSPEC: u16 = 0;
pub(crate) const AF_UNIX: u16 = 1;
pub(crate) const AF_INET: u16 = 2;
pub(crate) const AF_INET6: u16 = 10;
pub(crate) const AF_NETLINK: u16 = 16;

/// Who is at the other end (`SO_PEERCRED`, `SCM_CREDENTIALS`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(crate) struct Credentials {
    pub process: u32,
    pub user: u32,
    pub group: u32,
}

/// How far a host stream socket's `connect` is.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Progress {
    Unconnected,
    Connecting,
    /// It failed and `SO_ERROR` has reported it, so the next `connect` cannot say why.
    Failed,
    Connected,
    Listening,
}

/// An open host socket and what the host does not remember for us.
pub(crate) struct HostConnection {
    pub socket: Box<dyn HostSocket>,
    kind: SocketKind,
    progress: Mutex<Progress>,
    /// The path a Unix socket of the host's was reached by, as the program said it.
    pub peer_path: Option<Vec<u8>>,
}

impl HostConnection {
    pub fn new(socket: Box<dyn HostSocket>, kind: SocketKind) -> Arc<Self> {
        Arc::new(HostConnection {
            socket,
            kind,
            progress: Mutex::new(Progress::Unconnected),
            peer_path: None,
        })
    }

    pub fn connected(
        socket: Box<dyn HostSocket>,
        kind: SocketKind,
        peer_path: Option<Vec<u8>>,
    ) -> Arc<Self> {
        Arc::new(HostConnection {
            socket,
            kind,
            progress: Mutex::new(Progress::Connected),
            peer_path,
        })
    }

    pub fn is_listening(&self) -> bool {
        *self.progress.lock().unwrap() == Progress::Listening
    }

    pub fn listen(&self, backlog: u32) -> Result<(), Errno> {
        self.socket.listen(backlog)?;
        *self.progress.lock().unwrap() = Progress::Listening;
        Ok(())
    }

    /// EINPROGRESS or EALREADY: try again when `poll` says OUT. Like Linux, the first call after a
    /// connection came about returns success, and the ones behind it EISCONN.
    pub fn connect(&self, address: &SocketAddress) -> Result<(), Errno> {
        if self.kind == SocketKind::Datagram {
            return self.socket.connect(address);
        }
        let mut progress = self.progress.lock().unwrap();
        match *progress {
            Progress::Connected => return Err(Errno::EISCONN),
            Progress::Listening => return Err(Errno::EINVAL),
            Progress::Failed => {
                *progress = Progress::Unconnected;
                return Err(Errno::ECONNABORTED);
            }
            Progress::Connecting => {}
            Progress::Unconnected => {
                let result = self.socket.connect(address);
                match result {
                    Ok(()) => *progress = Progress::Connected,
                    Err(Errno::EINPROGRESS) => *progress = Progress::Connecting,
                    Err(_) => {}
                }
                return result;
            }
        }
        let over = PollEvents::OUT | PollEvents::ERR | PollEvents::HUP;
        if !self.socket.poll().intersects(over) {
            return Err(Errno::EALREADY);
        }
        match self.socket.take_error() {
            None => {
                *progress = Progress::Connected;
                Ok(())
            }
            Some(errno) => {
                *progress = Progress::Unconnected;
                Err(errno)
            }
        }
    }

    pub fn take_error(&self) -> Option<Errno> {
        let error = self.socket.take_error()?;
        let mut progress = self.progress.lock().unwrap();
        if *progress == Progress::Connecting {
            *progress = Progress::Failed;
        }
        Some(error)
    }
}

/// Clones are the same socket.
#[derive(Clone)]
pub(crate) enum Backend {
    Host(Arc<HostConnection>),
    Unix(Arc<Endpoint>),
    Netlink(Arc<Netlink>),
}

#[derive(Default)]
pub(crate) struct Options {
    pub receive_timeout_ns: Option<u64>,
    pub send_timeout_ns: Option<u64>,
    /// By level and number: what was set of the options that change nothing here.
    pub remembered: BTreeMap<(u32, u32), i32>,
}

pub(crate) struct Socket {
    pub family: u16,
    pub kind: SocketKind,
    /// As `SO_PROTOCOL` reports it.
    pub protocol: u32,
    inode: u64,
    /// User and group.
    owner: (u32, u32),
    pub options: Mutex<Options>,
    /// A Unix socket becomes the host's when it connects to one of the host's programs.
    backend: Mutex<Backend>,
}

impl Socket {
    pub fn new(
        family: u16,
        kind: SocketKind,
        protocol: u32,
        inode: u64,
        backend: Backend,
        owner: (u32, u32),
    ) -> Socket {
        Socket {
            family,
            kind,
            protocol,
            inode,
            owner,
            options: Mutex::default(),
            backend: Mutex::new(backend),
        }
    }

    pub fn backend(&self) -> Backend {
        self.backend.lock().unwrap().clone()
    }

    pub fn set_backend(&self, backend: Backend) {
        // Dropped outside the lock: closing an endpoint reaches into others.
        let old = core::mem::replace(&mut *self.backend.lock().unwrap(), backend);
        if let Backend::Unix(endpoint) = old {
            // Whoever sleeps on the old one has to look at the new one.
            endpoint.queue.notify(PollEvents::IN | PollEvents::OUT);
        }
    }

    /// Moves the files in flight to this socket to `files`, for whoever closes it.
    fn take_passed_files(&self, files: &mut Vec<Arc<OpenFile>>) {
        if let Backend::Unix(endpoint) = self.backend() {
            endpoint.take_passed_files(files);
        }
    }
}

impl FileObject for Socket {
    /// For whoever moves data between any two descriptors; `read` and the calls of `syscall/net.rs`
    /// have time limits and ancillary data besides.
    fn read(&self, buffer: &mut [u8]) -> Result<usize, Errno> {
        match self.backend() {
            Backend::Host(host) => {
                let received = host.socket.receive(buffer, ReceiveFlags::default())?;
                Ok(received.count)
            }
            Backend::Unix(endpoint) => Ok(endpoint.receive(buffer, false)?.count),
            Backend::Netlink(netlink) => Ok(netlink.receive(buffer, false)?.0),
        }
    }

    fn write(&self, bytes: &[u8]) -> Result<usize, Errno> {
        match self.backend() {
            Backend::Host(host) => host.socket.send(bytes, None, SendFlags::default()),
            Backend::Unix(endpoint) => endpoint.send(bytes, None, None, Vec::new()),
            // It takes requests only with the interfaces at hand.
            Backend::Netlink(_) => Err(Errno::EOPNOTSUPP),
        }
    }

    fn metadata(&self) -> Result<Metadata, Errno> {
        Ok(Metadata {
            kind: FileKind::Socket,
            permissions: 0o777,
            inode: self.inode,
            links: 1,
            user: self.owner.0,
            group: self.owner.1,
            ..Default::default()
        })
    }

    fn poll(&self) -> PollEvents {
        match self.backend() {
            Backend::Host(host) => host.socket.poll(),
            Backend::Unix(endpoint) => endpoint.poll(),
            Backend::Netlink(netlink) => netlink.poll(),
        }
    }

    fn host_token(&self) -> Option<HostToken> {
        match self.backend() {
            Backend::Host(host) => host.socket.token(),
            _ => None,
        }
    }

    fn notifies(&self) -> bool {
        match self.backend() {
            Backend::Host(_) => false,
            Backend::Unix(endpoint) => endpoint.notifies(),
            Backend::Netlink(_) => false,
        }
    }

    fn watch(&self, watcher: &Watcher) {
        if let Backend::Unix(endpoint) = self.backend() {
            endpoint.queue.watch(watcher);
        }
    }

    fn changes(&self) -> Option<Changes> {
        match self.backend() {
            Backend::Unix(endpoint) if endpoint.notifies() => Some(endpoint.queue.changes()),
            _ => None,
        }
    }

    fn available(&self) -> Result<usize, Errno> {
        match self.backend() {
            Backend::Host(host) => host.socket.available(),
            Backend::Unix(endpoint) => Ok(endpoint.available()),
            Backend::Netlink(netlink) => Ok(netlink.available()),
        }
    }

    fn as_any(&self) -> Option<&dyn Any> {
        Some(self)
    }
}

/// Closes files that were in flight. One by one: each may be a socket with more files in flight to
/// it, and a program can nest them deeper than the host's stack.
fn close_files(mut files: Vec<Arc<OpenFile>>) {
    while let Some(file) = files.pop() {
        if let Some(file) = Arc::into_inner(file)
            && let Some(socket) = file.object_as::<Socket>()
        {
            socket.take_passed_files(&mut files);
        }
    }
}

/// What all sockets of a kernel have in common.
#[derive(Default)]
pub(crate) struct SocketRegistry {
    names: BTreeMap<UnixKey, Weak<Endpoint>>,
    /// Closed sockets are cleared out of `names` when it gets this long.
    prune_at: usize,
    last_inode: u64,
    last_automatic_name: u32,
}

/// So that the first ones do not look like a special file's.
const FIRST_SOCKET_INODE: u64 = 1 << 16;
/// Automatic names are five hexadecimal digits.
const AUTOMATIC_NAMES: u32 = 1 << 20;
const PRUNE_FROM: usize = 64;

impl SocketRegistry {
    pub fn inode(&mut self) -> u64 {
        self.last_inode += 1;
        FIRST_SOCKET_INODE + self.last_inode
    }

    pub fn find(&self, key: &UnixKey) -> Option<Arc<Endpoint>> {
        self.names.get(key)?.upgrade()
    }

    pub fn insert(&mut self, key: UnixKey, endpoint: &Arc<Endpoint>) {
        if self.names.len() >= self.prune_at.max(PRUNE_FROM) {
            self.names.retain(|_, endpoint| endpoint.strong_count() > 0);
            self.prune_at = self.names.len() * 2;
        }
        self.names.insert(key, Arc::downgrade(endpoint));
    }

    /// An unused abstract name for a socket bound without one; `None` when all are taken.
    pub fn automatic_name(&mut self, kind: SocketKind) -> Option<Vec<u8>> {
        for _ in 0..AUTOMATIC_NAMES {
            self.last_automatic_name = (self.last_automatic_name + 1) % AUTOMATIC_NAMES;
            let name = format!("{:05x}", self.last_automatic_name).into_bytes();
            if self.find(&UnixKey::Abstract(kind, name.clone())).is_none() {
                return Some(name);
            }
        }
        None
    }
}
