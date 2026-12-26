//! Socket calls. What a socket is, and what moves the bytes, is in `user/socket`.

use super::file::AT_FDCWD;
use super::{SyscallEnd, SyscallResult, number};
#[cfg(freestanding)]
use crate::prelude::*;
use crate::sync::Arc;
use crate::user::credentials::CAP_SYS_ADMIN;
use crate::user::errno::Errno;
use crate::user::file::{O_CLOEXEC, O_NONBLOCK, O_RDWR, OpenFile};
use crate::user::host::{FileKind, PollEvents};
use crate::user::kernel::Kernel;
use crate::user::network::{ReceiveFlags, SendFlags, SocketAddress, SocketFamily, SocketKind};
use crate::user::socket::netlink::Netlink;
use crate::user::socket::unix::{Endpoint, MAX_MESSAGE, Room, UnixKey, UnixName, room_to_connect};
use crate::user::socket::{
    AF_INET, AF_INET6, AF_NETLINK, AF_UNIX, AF_UNSPEC, Backend, Credentials, HostConnection, Socket,
};
use crate::user::task::{Resumed, Task, Wait};
use crate::user::vfs::Lookup;

const SOCK_TYPE_MASK: u64 = 0xf;
const SOCK_STREAM: u64 = 1;
const SOCK_DGRAM: u64 = 2;
const SOCK_RAW: u64 = 3;
const SOCK_SEQPACKET: u64 = 5;
const SOCK_NONBLOCK: u64 = O_NONBLOCK as u64;
const SOCK_CLOEXEC: u64 = O_CLOEXEC as u64;

const IPPROTO_TCP: u32 = 6;
const IPPROTO_UDP: u32 = 17;
const PF_UNIX_PROTOCOL: u32 = 1;
const NETLINK_ROUTE: u32 = 0;

const MSG_OOB: u32 = 0x1;
const MSG_PEEK: u32 = 0x2;
const MSG_CTRUNC: u32 = 0x8;
const MSG_TRUNC: u32 = 0x20;
const MSG_DONTWAIT: u32 = 0x40;
const MSG_WAITALL: u32 = 0x100;
const MSG_ERRQUEUE: u32 = 0x2000;
const MSG_MORE: u32 = 0x8000;
const MSG_WAITFORONE: u32 = 0x10000;
const MSG_CMSG_CLOEXEC: u32 = 0x4000_0000;

const SOL_SOCKET: u32 = 1;
const SCM_RIGHTS: u32 = 1;
const SCM_CREDENTIALS: u32 = 2;
const MAX_PASSED_FILES: usize = 253;
const CONTROL_HEADER_BYTES: usize = 16;
const CONTROL_ALIGNMENT: usize = 8;
const CREDENTIAL_BYTES: usize = 12;
/// `net.core.optmem_max`.
const MAX_CONTROL: u64 = 128 << 10;

/// `struct msghdr` and the offsets of its fields; `struct mmsghdr` has a length behind it.
const MESSAGE_BYTES: usize = 56;
const MESSAGE_NAME_LENGTH: u64 = 8;
const MESSAGE_CONTROL_LENGTH: u64 = 40;
const MESSAGE_FLAGS: u64 = 48;
const MULTIPLE_MESSAGE_BYTES: u64 = 64;
const MULTIPLE_MESSAGE_LENGTH: u64 = 56;
const MAX_MESSAGES: u64 = 1024;

/// `struct sockaddr_storage`.
const MAX_ADDRESS: usize = 128;
const INET_ADDRESS_BYTES: usize = 16;
/// Without the scope, which came later.
const SHORT_INET6_ADDRESS_BYTES: usize = 24;
const INET6_ADDRESS_BYTES: usize = 28;
const UNIX_ADDRESS_BYTES: usize = 110;
const NETLINK_ADDRESS_BYTES: usize = 12;

/// Linux's limit on what one call moves.
const MAX_TRANSFER: u64 = 0x7fff_f000;
/// The buffer a call moves data through, and so the longest datagram; UDP's end at 64 KiB.
const BUFFER_BYTES: usize = 256 << 10;
/// How long to wait before trying again to connect to a host program that is busy: nothing tells.
const HOST_CONNECT_RETRY_NS: u64 = 10_000_000;

const SHUT_RD: u64 = 0;
const SHUT_WR: u64 = 1;
const SHUT_RDWR: u64 = 2;

/// A `sockaddr` the program gave.
#[derive(Debug, Clone, PartialEq, Eq)]
enum Address {
    Unspecified,
    Internet(SocketAddress),
    Unix(UnixName),
    /// An AF_UNIX address with nothing in it.
    Unnamed,
    Netlink {
        port: u32,
    },
}

/// Whom a Unix name leads to.
enum UnixTarget {
    Endpoint(Arc<Endpoint>),
    /// A program of the host's, by its path there.
    Host(Vec<u8>),
}

/// `struct msghdr`.
struct MessageHeader {
    name: u64,
    name_length: u32,
    vectors: Vec<(u64, u64)>,
    control: u64,
    control_length: u64,
}

#[derive(Default)]
struct Outgoing {
    vectors: Vec<(u64, u64)>,
    to: Option<Address>,
    files: Vec<Arc<OpenFile>>,
    credentials: Option<Credentials>,
}

/// Why a send did not happen, and for EAGAIN what to wait for if it is not the socket.
struct Unsent {
    errno: Errno,
    room: Option<Room>,
}

impl From<Errno> for Unsent {
    fn from(errno: Errno) -> Self {
        Unsent { errno, room: None }
    }
}

#[derive(Default)]
struct Incoming {
    count: usize,
    /// A datagram's whole length.
    length: usize,
    /// The sender as a `sockaddr`.
    address: Option<Vec<u8>>,
    credentials: Option<Credentials>,
    files: Vec<Arc<OpenFile>>,
}

/// The socket of a file that `Kernel::socket_file` or `is_socket` has checked.
pub(super) fn socket_of(file: &OpenFile) -> Result<&Socket, Errno> {
    file.object_as::<Socket>().ok_or(Errno::ENOTSOCK)
}

/// The bytes a vector asks for; EINVAL past what a signed 64-bit number holds.
fn vector_total(vectors: &[(u64, u64)]) -> Result<u64, Errno> {
    vectors
        .iter()
        .try_fold(0u64, |total, &(_, size)| total.checked_add(size))
        .filter(|&total| total <= i64::MAX as u64)
        .ok_or(Errno::EINVAL)
}

fn put(bytes: &mut [u8], at: usize, value: &[u8]) {
    bytes[at..at + value.len()].copy_from_slice(value);
}

/// The `sockaddr` of an internet address, or of a host program's Unix socket.
fn internet_address_bytes(address: &SocketAddress) -> Vec<u8> {
    match address {
        SocketAddress::Inet { address, port } => {
            let mut bytes = vec![0; INET_ADDRESS_BYTES];
            put(&mut bytes, 0, &AF_INET.to_le_bytes());
            put(&mut bytes, 2, &port.to_be_bytes());
            put(&mut bytes, 4, address);
            bytes
        }
        SocketAddress::Inet6 {
            address,
            port,
            flow,
            scope,
        } => {
            let mut bytes = vec![0; INET6_ADDRESS_BYTES];
            put(&mut bytes, 0, &AF_INET6.to_le_bytes());
            put(&mut bytes, 2, &port.to_be_bytes());
            put(&mut bytes, 4, &flow.to_be_bytes());
            put(&mut bytes, 8, address);
            put(&mut bytes, 24, &scope.to_le_bytes());
            bytes
        }
        SocketAddress::Unix(_) => unix_address_bytes(None),
    }
}

fn unix_address_bytes(name: Option<&UnixName>) -> Vec<u8> {
    let mut bytes = AF_UNIX.to_le_bytes().to_vec();
    match name {
        Some(UnixName::Path(path)) => {
            bytes.extend_from_slice(path);
            bytes.push(0);
        }
        Some(UnixName::Abstract(name)) => {
            bytes.push(0);
            bytes.extend_from_slice(name);
        }
        None => {}
    }
    bytes
}

fn netlink_address_bytes(port: u32) -> Vec<u8> {
    let mut bytes = vec![0; NETLINK_ADDRESS_BYTES];
    put(&mut bytes, 0, &AF_NETLINK.to_le_bytes());
    put(&mut bytes, 4, &port.to_le_bytes());
    bytes
}

/// Reads a `sockaddr` as a socket of `family` does.
fn parse_address(family: u16, bytes: &[u8]) -> Result<Address, Errno> {
    let field = |at: usize| -> Option<[u8; 4]> { bytes.get(at..at + 4)?.try_into().ok() };
    let given = u16::from_le_bytes(
        bytes
            .get(..2)
            .and_then(|bytes| bytes.try_into().ok())
            .ok_or(Errno::EINVAL)?,
    );
    if given == AF_UNSPEC {
        return Ok(Address::Unspecified);
    }
    if given != family {
        return Err(match family {
            AF_UNIX | AF_NETLINK => Errno::EINVAL,
            _ => Errno::EAFNOSUPPORT,
        });
    }
    let port = || u16::from_be_bytes([bytes[2], bytes[3]]);
    match family {
        AF_UNIX => {
            if bytes.len() > UNIX_ADDRESS_BYTES {
                return Err(Errno::EINVAL);
            }
            Ok(match bytes[2..].split_first() {
                None => Address::Unnamed,
                Some((0, name)) => Address::Unix(UnixName::Abstract(name.to_vec())),
                Some(_) => {
                    let path = bytes[2..].split(|&byte| byte == 0).next();
                    Address::Unix(UnixName::Path(path.unwrap_or_default().to_vec()))
                }
            })
        }
        AF_INET => {
            if bytes.len() < INET_ADDRESS_BYTES {
                return Err(Errno::EINVAL);
            }
            Ok(Address::Internet(SocketAddress::Inet {
                address: field(4).ok_or(Errno::EINVAL)?,
                port: port(),
            }))
        }
        AF_INET6 => {
            if bytes.len() < SHORT_INET6_ADDRESS_BYTES {
                return Err(Errno::EINVAL);
            }
            Ok(Address::Internet(SocketAddress::Inet6 {
                address: bytes[8..24].try_into().map_err(|_| Errno::EINVAL)?,
                port: port(),
                flow: u32::from_be_bytes(field(4).ok_or(Errno::EINVAL)?),
                scope: field(24).map_or(0, u32::from_le_bytes),
            }))
        }
        AF_NETLINK => Ok(Address::Netlink {
            port: u32::from_le_bytes(field(4).ok_or(Errno::EINVAL)?),
        }),
        _ => Err(Errno::EAFNOSUPPORT),
    }
}

impl Kernel {
    pub(super) fn is_socket(&self, task: &Task, fd: u64) -> bool {
        self.file(task, fd)
            .is_ok_and(|file| file.object_as::<Socket>().is_some())
    }

    /// The file behind a descriptor that must be a socket.
    pub(super) fn socket_file(&self, task: &Task, fd: u64) -> Result<Arc<OpenFile>, Errno> {
        let file = self.file(task, fd)?;
        socket_of(&file)?;
        Ok(file)
    }

    fn credentials(&self, task: &Task) -> Credentials {
        Credentials {
            process: task.process,
            user: task.credentials.user.effective,
            group: task.credentials.group.effective,
        }
    }

    fn install_socket(
        &mut self,
        task: &Task,
        family: u16,
        kind: SocketKind,
        protocol: u32,
        backend: Backend,
        flags: u64,
    ) -> Result<u32, Errno> {
        let inode = self.sockets.inode();
        let socket = Socket::new(
            family,
            kind,
            protocol,
            inode,
            backend,
            (
                task.credentials.user.filesystem,
                task.credentials.group.filesystem,
            ),
        );
        let path = format!("socket:[{inode}]");
        let file = OpenFile::new(
            Box::new(socket),
            path.as_bytes(),
            O_RDWR | (flags & SOCK_NONBLOCK) as u32,
        );
        let mut files = task.files.lock().unwrap();
        files.insert(file, flags & SOCK_CLOEXEC != 0, 0)
    }

    pub(super) fn sys_socket(
        &mut self,
        task: &Task,
        family: u64,
        kind: u64,
        protocol: u64,
    ) -> SyscallResult {
        if (kind & !SOCK_TYPE_MASK) & 0xffff_ffff & !(SOCK_NONBLOCK | SOCK_CLOEXEC) != 0 {
            return Err(Errno::EINVAL.into());
        }
        let (family, flags, protocol) = (family as u32 as u16, kind, protocol as u32);
        let (kind, protocol, backend) = match family {
            AF_UNIX => {
                if !matches!(protocol, 0 | PF_UNIX_PROTOCOL) {
                    return Err(Errno::EPROTONOSUPPORT.into());
                }
                let kind = unix_kind(kind)?;
                let endpoint = Endpoint::new(kind, self.credentials(task));
                (kind, 0, Backend::Unix(endpoint))
            }
            AF_INET | AF_INET6 => {
                let (kind, standard) = match kind & SOCK_TYPE_MASK {
                    SOCK_STREAM => (SocketKind::Stream, IPPROTO_TCP),
                    SOCK_DGRAM => (SocketKind::Datagram, IPPROTO_UDP),
                    // As without CAP_NET_RAW.
                    SOCK_RAW => return Err(Errno::EPERM.into()),
                    _ => return Err(Errno::ESOCKTNOSUPPORT.into()),
                };
                if protocol != 0 && protocol != standard {
                    return Err(Errno::EPROTONOSUPPORT.into());
                }
                let host_family = if family == AF_INET {
                    SocketFamily::Inet
                } else {
                    SocketFamily::Inet6
                };
                let socket = self.host.socket(host_family, kind)?;
                let connection = HostConnection::new(socket, kind);
                (kind, standard, Backend::Host(connection))
            }
            AF_NETLINK => {
                if !matches!(kind & SOCK_TYPE_MASK, SOCK_RAW | SOCK_DGRAM) {
                    return Err(Errno::ESOCKTNOSUPPORT.into());
                }
                if protocol != NETLINK_ROUTE {
                    return Err(Errno::EPROTONOSUPPORT.into());
                }
                let backend = Backend::Netlink(Arc::new(Netlink::new()));
                (SocketKind::Datagram, protocol, backend)
            }
            _ => return Err(Errno::EAFNOSUPPORT.into()),
        };
        Ok(self.install_socket(task, family, kind, protocol, backend, flags)? as u64)
    }

    pub(super) fn sys_socketpair(
        &mut self,
        task: &Task,
        family: u64,
        kind: u64,
        protocol: u64,
        at: u64,
    ) -> SyscallResult {
        if (kind & !SOCK_TYPE_MASK) & 0xffff_ffff & !(SOCK_NONBLOCK | SOCK_CLOEXEC) != 0 {
            return Err(Errno::EINVAL.into());
        }
        match family as u32 as u16 {
            AF_UNIX => {}
            AF_INET | AF_INET6 | AF_NETLINK => return Err(Errno::EOPNOTSUPP.into()),
            _ => return Err(Errno::EAFNOSUPPORT.into()),
        }
        if !matches!(protocol as u32, 0 | PF_UNIX_PROTOCOL) {
            return Err(Errno::EPROTONOSUPPORT.into());
        }
        let flags = kind;
        let kind = unix_kind(kind)?;
        let (one, other) = Endpoint::pair(kind, self.credentials(task));
        let first = self.install_socket(task, AF_UNIX, kind, 0, Backend::Unix(one), flags)?;
        let second = self.install_socket(task, AF_UNIX, kind, 0, Backend::Unix(other), flags);
        let result = second.and_then(|second| {
            let numbers = (first as u64 | (second as u64) << 32).to_le_bytes();
            self.write(task, at, &numbers).inspect_err(|_| {
                let _ = task.files.lock().unwrap().close(second);
            })
        });
        if let Err(errno) = result {
            let _ = task.files.lock().unwrap().close(first);
            return Err(errno.into());
        }
        Ok(0)
    }

    fn read_address(
        &mut self,
        task: &Task,
        family: u16,
        at: u64,
        size: u64,
    ) -> Result<Address, Errno> {
        let size = size as u32 as usize;
        if size > MAX_ADDRESS {
            return Err(Errno::EINVAL);
        }
        let mut bytes = [0; MAX_ADDRESS];
        self.read(task, at, &mut bytes[..size])?;
        parse_address(family, &bytes[..size])
    }

    /// Writes as much of a `sockaddr` as the size at `size_at` allows, and its real size there.
    fn write_address(
        &mut self,
        task: &Task,
        address: &[u8],
        at: u64,
        size_at: u64,
    ) -> Result<(), Errno> {
        let size = self.read_u32(task, size_at)?;
        if size > i32::MAX as u32 {
            return Err(Errno::EINVAL);
        }
        let count = address.len().min(size as usize);
        self.write(task, at, &address[..count])?;
        self.write(task, size_at, &(address.len() as u32).to_le_bytes())
    }

    fn unix_target(
        &mut self,
        task: &Task,
        kind: SocketKind,
        name: &UnixName,
    ) -> Result<UnixTarget, Errno> {
        let path = match name {
            UnixName::Abstract(name) => {
                let key = UnixKey::Abstract(kind, name.clone());
                let endpoint = self.sockets.find(&key).ok_or(Errno::ECONNREFUSED)?;
                return Ok(UnixTarget::Endpoint(endpoint));
            }
            UnixName::Path(path) => path,
        };
        let resolved = self.resolve_at(task, AT_FDCWD, path, Lookup::FOLLOW)?;
        let metadata = resolved.existing()?.metadata;
        let path = resolved.path;
        if metadata.kind != FileKind::Socket {
            return Err(Errno::ECONNREFUSED);
        }
        Ok(
            match self
                .sockets
                .find(&file_key(metadata.device, metadata.inode, &path))
            {
                Some(endpoint) => UnixTarget::Endpoint(endpoint),
                None => UnixTarget::Host(path),
            },
        )
    }

    pub(super) fn sys_bind(&mut self, task: &Task, fd: u64, at: u64, size: u64) -> SyscallResult {
        let file = self.socket_file(task, fd)?;
        let socket = socket_of(&file)?;
        let address = self.read_address(task, socket.family, at, size)?;
        match (socket.backend(), address) {
            (Backend::Host(host), Address::Internet(address)) => host.socket.bind(&address)?,
            // Old programs leave the family out when they mean any address.
            (Backend::Host(host), Address::Unspecified) if socket.family == AF_INET => {
                let mut bytes = [0; INET_ADDRESS_BYTES];
                if (size as u32 as usize) < bytes.len() {
                    return Err(Errno::EINVAL.into());
                }
                self.read(task, at, &mut bytes)?;
                put(&mut bytes, 0, &AF_INET.to_le_bytes());
                match parse_address(AF_INET, &bytes)? {
                    Address::Internet(
                        address @ SocketAddress::Inet {
                            address: [0, 0, 0, 0],
                            ..
                        },
                    ) => host.socket.bind(&address)?,
                    _ => return Err(Errno::EAFNOSUPPORT.into()),
                }
            }
            (Backend::Unix(endpoint), address) => self.bind_unix(task, &endpoint, address)?,
            (Backend::Netlink(netlink), Address::Netlink { port }) => {
                netlink.bind(if port == 0 { task.process } else { port });
            }
            (Backend::Host(_), Address::Unspecified) => return Err(Errno::EAFNOSUPPORT.into()),
            _ => return Err(Errno::EINVAL.into()),
        }
        Ok(0)
    }

    fn bind_unix(
        &mut self,
        task: &Task,
        endpoint: &Arc<Endpoint>,
        address: Address,
    ) -> Result<(), Errno> {
        if endpoint.name().is_some() {
            return match address {
                Address::Unnamed => Ok(()),
                // Linux makes the file before it looks at the socket.
                Address::Unix(UnixName::Path(name)) => {
                    let resolved = self.resolve_at(task, AT_FDCWD, &name, Lookup::NAME)?;
                    Err(match resolved.found {
                        Some(_) => Errno::EADDRINUSE,
                        None => Errno::EINVAL,
                    })
                }
                _ => Err(Errno::EINVAL),
            };
        }
        let (name, key) = match address {
            Address::Unnamed => {
                let name = self
                    .sockets
                    .automatic_name(endpoint.kind())
                    .ok_or(Errno::ENOSPC)?;
                (
                    UnixName::Abstract(name.clone()),
                    UnixKey::Abstract(endpoint.kind(), name),
                )
            }
            Address::Unix(UnixName::Abstract(name)) => {
                let key = UnixKey::Abstract(endpoint.kind(), name.clone());
                if self.sockets.find(&key).is_some() {
                    return Err(Errno::EADDRINUSE);
                }
                (UnixName::Abstract(name), key)
            }
            Address::Unix(UnixName::Path(name)) => {
                let resolved = self.resolve_at(task, AT_FDCWD, &name, Lookup::NAME)?;
                if resolved.found.is_some() {
                    return Err(Errno::EADDRINUSE);
                }
                let path = resolved.changeable()?;
                let permissions = 0o777 & !task.filesystem.lock().unwrap().umask;
                self.host
                    .create_socket_file(path, permissions)
                    .map_err(|errno| match errno {
                        Errno::EEXIST => Errno::EADDRINUSE,
                        other => other,
                    })?;
                let metadata = self.host.metadata(path, false)?;
                let key = file_key(metadata.device, metadata.inode, path);
                (UnixName::Path(name), key)
            }
            _ => return Err(Errno::EINVAL),
        };
        endpoint.set_name(name);
        self.sockets.insert(key, endpoint);
        Ok(())
    }

    pub(super) fn sys_listen(&mut self, task: &Task, fd: u64, backlog: u64) -> SyscallResult {
        /// `net.core.somaxconn`; a negative backlog is a large one.
        const MAX_BACKLOG: u32 = 4096;
        let backlog = (backlog as u32).min(MAX_BACKLOG);
        let file = self.socket_file(task, fd)?;
        match socket_of(&file)?.backend() {
            Backend::Host(host) => host.listen(backlog)?,
            Backend::Unix(endpoint) => endpoint.listen(backlog as usize, self.credentials(task))?,
            Backend::Netlink(_) => return Err(Errno::EOPNOTSUPP.into()),
        }
        Ok(0)
    }

    /// What a call that cannot go on yet returns: EAGAIN, or a sleep until `file` (or what `room`
    /// watches) is ready or the time is up. The first sleep of a call starts its time.
    fn blocked(
        &self,
        task: &mut Task,
        file: &Arc<OpenFile>,
        room: Option<Room>,
        events: PollEvents,
        timeout_ns: Option<u64>,
        flags: u32,
    ) -> SyscallEnd {
        if file.is_nonblocking()
            || flags & MSG_DONTWAIT != 0
            || task.resumed == Some(Resumed::Deadline)
        {
            return Errno::EAGAIN.into();
        }
        if task.sleep_deadline_ns.is_none() {
            task.sleep_deadline_ns =
                timeout_ns.map(|timeout| self.now_ns().saturating_add(timeout));
        }
        let waits_for = match room {
            Some(room) => OpenFile::new(Box::new(room), b"", O_RDWR),
            None => file.clone(),
        };
        SyscallEnd::Sleep(Wait {
            files: vec![(waits_for, events)],
            deadline_ns: task.sleep_deadline_ns,
        })
    }

    pub(super) fn sys_accept4(
        &mut self,
        task: &mut Task,
        fd: u64,
        at: u64,
        size_at: u64,
        flags: u64,
    ) -> SyscallResult {
        if flags & !(SOCK_NONBLOCK | SOCK_CLOEXEC) != 0 {
            return Err(Errno::EINVAL.into());
        }
        let file = self.socket_file(task, fd)?;
        let socket = socket_of(&file)?;
        file.transfers.notify(PollEvents::IN);
        let accepted = match socket.backend() {
            Backend::Host(host) if socket.kind == SocketKind::Stream => {
                host.socket.accept().map(|(accepted, address)| {
                    let connection = HostConnection::connected(accepted, socket.kind, None);
                    (Backend::Host(connection), internet_address_bytes(&address))
                })
            }
            Backend::Unix(endpoint) => endpoint.accept().map(|accepted| {
                let peer = accepted.peer_name().ok().flatten();
                let address = unix_address_bytes(peer.as_ref());
                (Backend::Unix(accepted), address)
            }),
            _ => Err(Errno::EOPNOTSUPP),
        };
        let (backend, address) = match accepted {
            Err(Errno::EAGAIN) => {
                let timeout = socket.options.lock().unwrap().receive_timeout_ns;
                return Err(self.blocked(task, &file, None, PollEvents::IN, timeout, 0));
            }
            other => other?,
        };
        if at != 0 {
            self.write_address(task, &address, at, size_at)?;
        }
        let number = self.install_socket(
            task,
            socket.family,
            socket.kind,
            socket.protocol,
            backend,
            flags,
        )?;
        Ok(number as u64)
    }

    pub(super) fn sys_connect(
        &mut self,
        task: &mut Task,
        fd: u64,
        at: u64,
        size: u64,
    ) -> SyscallResult {
        let file = self.socket_file(task, fd)?;
        let socket = socket_of(&file)?;
        let address = self.read_address(task, socket.family, at, size)?;
        let timeout = socket.options.lock().unwrap().send_timeout_ns;
        file.transfers.notify(PollEvents::IN | PollEvents::OUT);
        match (socket.backend(), address) {
            (Backend::Host(host), Address::Internet(address)) => match host.connect(&address) {
                Err(errno @ (Errno::EINPROGRESS | Errno::EALREADY)) => {
                    let end = self.blocked(task, &file, None, PollEvents::OUT, timeout, 0);
                    return Err(match end {
                        // Out of time in the call that began it.
                        SyscallEnd::Error(_) if task.resumed.is_some() => Errno::EINPROGRESS.into(),
                        SyscallEnd::Error(_) => errno.into(),
                        end => end,
                    });
                }
                other => other?,
            },
            (Backend::Host(host), Address::Unspecified) => host.socket.disconnect()?,
            (Backend::Host(_), _) => return Err(Errno::EISCONN.into()),
            (Backend::Unix(endpoint), Address::Unix(name)) => {
                match self.unix_target(task, socket.kind, &name)? {
                    UnixTarget::Endpoint(target) => {
                        match endpoint.connect(&target, self.credentials(task)) {
                            Err(Errno::EAGAIN) => {
                                let room = Some(room_to_connect(&target));
                                let out = PollEvents::OUT;
                                return Err(self.blocked(task, &file, room, out, timeout, 0));
                            }
                            other => other?,
                        }
                    }
                    UnixTarget::Host(path) => {
                        self.connect_to_host_program(&file, &endpoint, &path, name)?;
                    }
                }
            }
            (Backend::Unix(endpoint), Address::Unspecified) => endpoint.disconnect()?,
            (Backend::Netlink(netlink), Address::Netlink { .. } | Address::Unspecified) => {
                if netlink.port() == 0 {
                    netlink.bind(task.process);
                }
            }
            _ => return Err(Errno::EINVAL.into()),
        }
        Ok(0)
    }

    fn connect_to_host_program(
        &mut self,
        file: &OpenFile,
        endpoint: &Endpoint,
        path: &[u8],
        name: UnixName,
    ) -> Result<(), SyscallEnd> {
        let socket = socket_of(file)?;
        if endpoint.is_listening() {
            return Err(Errno::EINVAL.into());
        }
        if socket.kind != SocketKind::Datagram && endpoint.peer_name().is_ok() {
            return Err(Errno::EISCONN.into());
        }
        match self.host.connect_unix(path, socket.kind) {
            Ok(connected) => {
                let peer_path = match name {
                    UnixName::Path(path) => Some(path),
                    UnixName::Abstract(_) => None,
                };
                let connection = HostConnection::connected(connected, socket.kind, peer_path);
                socket.set_backend(Backend::Host(connection));
                Ok(())
            }
            Err(Errno::EAGAIN) if !file.is_nonblocking() => Err(SyscallEnd::Sleep(Wait {
                files: Vec::new(),
                deadline_ns: Some(self.now_ns().saturating_add(HOST_CONNECT_RETRY_NS)),
            })),
            Err(errno) => Err(errno.into()),
        }
    }

    pub(super) fn sys_getsockname(
        &mut self,
        task: &Task,
        fd: u64,
        at: u64,
        size_at: u64,
    ) -> SyscallResult {
        let file = self.socket_file(task, fd)?;
        let address = match socket_of(&file)?.backend() {
            Backend::Host(host) => internet_address_bytes(&host.socket.local_address()?),
            Backend::Unix(endpoint) => unix_address_bytes(endpoint.name().as_ref()),
            Backend::Netlink(netlink) => netlink_address_bytes(netlink.port()),
        };
        self.write_address(task, &address, at, size_at)?;
        Ok(0)
    }

    pub(super) fn sys_getpeername(
        &mut self,
        task: &Task,
        fd: u64,
        at: u64,
        size_at: u64,
    ) -> SyscallResult {
        let file = self.socket_file(task, fd)?;
        let address = match socket_of(&file)?.backend() {
            Backend::Host(host) => match &host.peer_path {
                Some(path) => unix_address_bytes(Some(&UnixName::Path(path.clone()))),
                None => internet_address_bytes(&host.socket.peer_address()?),
            },
            Backend::Unix(endpoint) => unix_address_bytes(endpoint.peer_name()?.as_ref()),
            // The kernel, which is who every request goes to.
            Backend::Netlink(_) => netlink_address_bytes(0),
        };
        self.write_address(task, &address, at, size_at)?;
        Ok(0)
    }

    pub(super) fn sys_shutdown(&mut self, task: &Task, fd: u64, how: u64) -> SyscallResult {
        let file = self.socket_file(task, fd)?;
        let (receiving, sending) = match how as u32 as u64 {
            SHUT_RD => (true, false),
            SHUT_WR => (false, true),
            SHUT_RDWR => (true, true),
            _ => return Err(Errno::EINVAL.into()),
        };
        match socket_of(&file)?.backend() {
            Backend::Host(host) => host.socket.shutdown(receiving, sending)?,
            Backend::Unix(endpoint) => endpoint.shutdown(receiving, sending),
            Backend::Netlink(_) => return Err(Errno::EOPNOTSUPP.into()),
        }
        Ok(0)
    }

    /// Writes `bytes` to `vectors` from `skip` on.
    fn scatter(
        &mut self,
        task: &Task,
        vectors: &[(u64, u64)],
        mut skip: u64,
        mut bytes: &[u8],
    ) -> Result<(), Errno> {
        for &(at, size) in vectors {
            if bytes.is_empty() {
                break;
            }
            if skip >= size {
                skip -= size;
                continue;
            }
            let count = (size - skip).min(bytes.len() as u64) as usize;
            self.write(task, at.wrapping_add(skip), &bytes[..count])?;
            bytes = &bytes[count..];
            skip = 0;
        }
        Ok(())
    }

    /// `read`, `write`, `readv` and `writev`.
    pub(super) fn sys_socket_transfer(
        &mut self,
        task: &mut Task,
        call: u64,
        fd: u64,
        at: u64,
        count: u64,
    ) -> SyscallResult {
        let file = self.socket_file(task, fd)?;
        let vectors = match call {
            number::READV | number::WRITEV => self.vectors(task, at, count)?,
            _ => vec![(at, count.min(MAX_TRANSFER))],
        };
        if matches!(call, number::WRITE | number::WRITEV) {
            let outgoing = Outgoing {
                vectors,
                ..Default::default()
            };
            return self.send_message(task, &file, outgoing, 0, true);
        }
        // Unlike `recv`, it leaves an empty datagram alone.
        if vector_total(&vectors)? == 0 {
            return Ok(0);
        }
        let incoming = self.receive_message(task, &file, &vectors, 0, true)?;
        Ok(incoming.count as u64)
    }

    /// Sends once what fits; EAGAIN has no effect.
    fn send_once(
        &mut self,
        task: &mut Task,
        socket: &Socket,
        bytes: &[u8],
        outgoing: &Outgoing,
        flags: u32,
    ) -> Result<usize, Unsent> {
        match socket.backend() {
            Backend::Host(host) => {
                if !outgoing.files.is_empty() && socket.family == AF_UNIX {
                    self.host
                        .log("files cannot be passed to a program of the host");
                    return Err(Errno::EOPNOTSUPP.into());
                }
                let to = match &outgoing.to {
                    Some(Address::Internet(address)) if socket.kind == SocketKind::Datagram => {
                        Some(address)
                    }
                    _ => None,
                };
                let flags = SendFlags {
                    out_of_band: flags & MSG_OOB != 0,
                    more: flags & MSG_MORE != 0,
                };
                Ok(host.socket.send(bytes, to, flags)?)
            }
            Backend::Unix(endpoint) => {
                if flags & MSG_OOB != 0 {
                    return Err(Errno::EOPNOTSUPP.into());
                }
                let to = match &outgoing.to {
                    Some(_) if socket.kind == SocketKind::Stream => {
                        return Err(match endpoint.peer_name() {
                            Ok(_) => Errno::EISCONN.into(),
                            Err(_) => Errno::EOPNOTSUPP.into(),
                        });
                    }
                    Some(Address::Unix(name)) if socket.kind == SocketKind::Datagram => {
                        match self.unix_target(task, socket.kind, name)? {
                            UnixTarget::Endpoint(target) => Some(target),
                            UnixTarget::Host(path) => {
                                let target = self.host.connect_unix(&path, socket.kind)?;
                                return Ok(target.send(bytes, None, SendFlags::default())?);
                            }
                        }
                    }
                    Some(_) if socket.kind == SocketKind::Datagram => {
                        return Err(Errno::EINVAL.into());
                    }
                    _ => None,
                };
                let credentials = outgoing.credentials.unwrap_or(Credentials {
                    process: task.process,
                    user: task.credentials.user.real,
                    group: task.credentials.group.real,
                });
                endpoint
                    .send(
                        bytes,
                        to.as_ref(),
                        Some(credentials),
                        outgoing.files.clone(),
                    )
                    .map_err(|errno| Unsent {
                        errno,
                        room: Some(endpoint.room_to_send(to.as_ref())),
                    })
            }
            Backend::Netlink(netlink) => {
                if netlink.port() == 0 {
                    netlink.bind(task.process);
                }
                let interfaces = self.host.network_interfaces();
                Ok(netlink.send(bytes, &interfaces)?)
            }
        }
    }

    /// Sends one message, or on a stream everything: a blocking `send` comes back short only when
    /// something goes wrong. `keeps_count`: `Task::transferred` is free to count the bytes.
    fn send_message(
        &mut self,
        task: &mut Task,
        file: &Arc<OpenFile>,
        mut outgoing: Outgoing,
        flags: u32,
        keeps_count: bool,
    ) -> SyscallResult {
        let socket = socket_of(file)?;
        let total = vector_total(&outgoing.vectors)?.min(MAX_TRANSFER);
        let is_stream = socket.kind == SocketKind::Stream;
        if !is_stream && total > MAX_MESSAGE as u64 {
            return Err(Errno::EMSGSIZE.into());
        }
        let mut sent = if keeps_count { task.transferred } else { 0 };
        if sent > 0 {
            outgoing.files.clear();
        }
        file.transfers.notify(PollEvents::OUT);
        loop {
            let limit = (total - sent).min(BUFFER_BYTES as u64);
            let bytes = match self.gather(task, &outgoing.vectors, sent, limit) {
                Err(_) if sent > 0 => return Ok(sent),
                bytes => bytes?,
            };
            if !is_stream && (bytes.len() as u64) < total {
                return Err(Errno::EFAULT.into());
            }
            match self.send_once(task, socket, &bytes, &outgoing, flags) {
                Ok(count) => {
                    sent += count as u64;
                    outgoing.files.clear();
                    if !is_stream || sent >= total || count == 0 {
                        return Ok(sent);
                    }
                }
                Err(Unsent {
                    errno: Errno::EAGAIN,
                    room,
                }) => {
                    let timeout = socket.options.lock().unwrap().send_timeout_ns;
                    let room = room.filter(|_| !is_stream);
                    let end = self.blocked(task, file, room, PollEvents::OUT, timeout, flags);
                    let is_sleep = matches!(end, SyscallEnd::Sleep(_));
                    if sent > 0 && !(is_sleep && keeps_count) {
                        return Ok(sent);
                    }
                    if keeps_count {
                        task.transferred = sent;
                    }
                    return Err(end);
                }
                Err(_) if sent > 0 => return Ok(sent),
                Err(Unsent { errno, .. }) => {
                    return Err(errno.into());
                }
            }
        }
    }

    pub(super) fn sys_sendto(&mut self, task: &mut Task, arguments: [u64; 6]) -> SyscallResult {
        let [fd, at, size, flags, name, name_size] = arguments;
        let file = self.socket_file(task, fd)?;
        let to = match name {
            0 => None,
            _ => Some(self.read_address(task, socket_of(&file)?.family, name, name_size)?),
        };
        let outgoing = Outgoing {
            vectors: vec![(at, size.min(MAX_TRANSFER))],
            to,
            ..Default::default()
        };
        self.send_message(task, &file, outgoing, flags as u32, true)
    }

    fn read_message_header(&mut self, task: &Task, at: u64) -> Result<MessageHeader, Errno> {
        let mut bytes = [0; MESSAGE_BYTES];
        self.read(task, at, &mut bytes)?;
        let word = |at: usize| u64::from_le_bytes(bytes[at..at + 8].try_into().unwrap());
        let vector_count = word(24);
        if vector_count > MAX_MESSAGES {
            return Err(Errno::EMSGSIZE);
        }
        Ok(MessageHeader {
            name: word(0),
            name_length: word(MESSAGE_NAME_LENGTH as usize) as u32,
            vectors: self.vectors(task, word(16), vector_count)?,
            control: word(32),
            control_length: word(MESSAGE_CONTROL_LENGTH as usize),
        })
    }

    /// The files and credentials in a message's control data.
    fn read_control(
        &mut self,
        task: &Task,
        family: u16,
        header: &MessageHeader,
        outgoing: &mut Outgoing,
    ) -> Result<(), Errno> {
        if header.control_length > MAX_CONTROL {
            return Err(Errno::ENOBUFS);
        }
        let mut control = vec![0; header.control_length as usize];
        self.read(task, header.control, &mut control)?;
        let mut rest = control.as_slice();
        while rest.len() >= CONTROL_HEADER_BYTES {
            let word = |at: usize| u32::from_le_bytes(rest[at..at + 4].try_into().unwrap());
            let length = u64::from_le_bytes(rest[..8].try_into().unwrap());
            if length < CONTROL_HEADER_BYTES as u64 || length > rest.len() as u64 {
                return Err(Errno::EINVAL);
            }
            let length = length as usize;
            let data = &rest[CONTROL_HEADER_BYTES..length];
            let number = |at: usize| u32::from_le_bytes(data[at..at + 4].try_into().unwrap());
            match (word(8), word(12)) {
                // Internet sockets have no use for either and say nothing.
                (SOL_SOCKET, SCM_RIGHTS | SCM_CREDENTIALS) if family != AF_UNIX => {}
                (SOL_SOCKET, SCM_RIGHTS) => {
                    let count = data.len() / 4;
                    if outgoing.files.len() + count > MAX_PASSED_FILES {
                        return Err(Errno::EINVAL);
                    }
                    let files = task.files.lock().unwrap();
                    for index in 0..count {
                        outgoing.files.push(files.get(number(index * 4))?);
                    }
                }
                (SOL_SOCKET, SCM_CREDENTIALS) => {
                    if data.len() != CREDENTIAL_BYTES {
                        return Err(Errno::EINVAL);
                    }
                    let credentials = Credentials {
                        process: number(0),
                        user: number(4),
                        group: number(8),
                    };
                    let (user, group) = (credentials.user, credentials.group);
                    if !task.credentials.may_claim(user, group)
                        || credentials.process != task.process
                            && !task.credentials.is_capable(CAP_SYS_ADMIN)
                    {
                        return Err(Errno::EPERM);
                    }
                    if !self.processes.contains_key(&credentials.process) {
                        return Err(Errno::ESRCH);
                    }
                    outgoing.credentials = Some(credentials);
                }
                (level, kind) => {
                    self.host.log(&format!(
                        "control message {level}/{kind} is not implemented"
                    ));
                    return Err(Errno::EINVAL);
                }
            }
            let next = length.next_multiple_of(CONTROL_ALIGNMENT).min(rest.len());
            rest = &rest[next..];
        }
        Ok(())
    }

    fn send_header(
        &mut self,
        task: &mut Task,
        file: &Arc<OpenFile>,
        at: u64,
        flags: u32,
        keeps_count: bool,
    ) -> SyscallResult {
        let family = socket_of(file)?.family;
        let mut header = self.read_message_header(task, at)?;
        let mut outgoing = Outgoing {
            vectors: core::mem::take(&mut header.vectors),
            ..Default::default()
        };
        if header.name != 0 && header.name_length != 0 {
            let size = (header.name_length as u64).min(MAX_ADDRESS as u64);
            outgoing.to = Some(self.read_address(task, family, header.name, size)?);
        }
        if header.control != 0 && header.control_length != 0 {
            self.read_control(task, family, &header, &mut outgoing)?;
        }
        self.send_message(task, file, outgoing, flags, keeps_count)
    }

    pub(super) fn sys_sendmsg(
        &mut self,
        task: &mut Task,
        fd: u64,
        at: u64,
        flags: u64,
    ) -> SyscallResult {
        let file = self.socket_file(task, fd)?;
        self.send_header(task, &file, at, flags as u32, true)
    }

    /// `task.transferred` counts messages, so a call that slept goes on where it was.
    pub(super) fn sys_sendmmsg(
        &mut self,
        task: &mut Task,
        fd: u64,
        at: u64,
        count: u64,
        flags: u64,
    ) -> SyscallResult {
        let file = self.socket_file(task, fd)?;
        let count = (count as u32 as u64).min(MAX_MESSAGES);
        while task.transferred < count {
            let entry = at.wrapping_add(task.transferred * MULTIPLE_MESSAGE_BYTES);
            let result = self
                .send_header(task, &file, entry, flags as u32, false)
                .and_then(|sent| {
                    let length_at = entry.wrapping_add(MULTIPLE_MESSAGE_LENGTH);
                    Ok(self.write(task, length_at, &(sent as u32).to_le_bytes())?)
                });
            match result {
                Ok(()) => next_message(task),
                Err(SyscallEnd::Error(_)) if task.transferred > 0 => break,
                Err(end) => return Err(end),
            }
        }
        Ok(task.transferred)
    }

    /// Receives once what is there.
    fn receive_once(
        &mut self,
        socket: &Socket,
        buffer: &mut [u8],
        flags: u32,
    ) -> Result<Incoming, Errno> {
        let peek = flags & MSG_PEEK != 0;
        match socket.backend() {
            Backend::Host(host) => {
                let flags = ReceiveFlags {
                    peek,
                    out_of_band: flags & MSG_OOB != 0,
                };
                let received = host.socket.receive(buffer, flags)?;
                let address = received.address.as_ref();
                Ok(Incoming {
                    count: received.count,
                    length: received.length,
                    address: address
                        .filter(|_| socket.family != AF_UNIX)
                        .map(internet_address_bytes),
                    ..Default::default()
                })
            }
            Backend::Unix(endpoint) => {
                if flags & MSG_OOB != 0 {
                    return Err(Errno::EOPNOTSUPP);
                }
                let received = endpoint.receive(buffer, peek)?;
                Ok(Incoming {
                    count: received.count,
                    length: received.length,
                    address: received
                        .sender
                        .as_ref()
                        .map(|name| unix_address_bytes(Some(name))),
                    credentials: received.credentials,
                    files: received.files,
                })
            }
            Backend::Netlink(netlink) => {
                let (count, length) = netlink.receive(buffer, peek)?;
                Ok(Incoming {
                    count,
                    length,
                    address: Some(netlink_address_bytes(0)),
                    ..Default::default()
                })
            }
        }
    }

    /// Receives one message or what a stream has, into `vectors`; with MSG_WAITALL a stream fills
    /// them. `keeps_count` as for `send_message`.
    fn receive_message(
        &mut self,
        task: &mut Task,
        file: &Arc<OpenFile>,
        vectors: &[(u64, u64)],
        flags: u32,
        keeps_count: bool,
    ) -> Result<Incoming, SyscallEnd> {
        // Socket errors are reported where they happen, so this queue is always empty.
        if flags & MSG_ERRQUEUE != 0 {
            return Err(Errno::EAGAIN.into());
        }
        let socket = socket_of(file)?;
        let total = vector_total(vectors)?.min(MAX_TRANSFER);
        let is_stream = socket.kind == SocketKind::Stream;
        if is_stream && total == 0 {
            return Ok(Incoming::default());
        }
        let is_host = matches!(socket.backend(), Backend::Host(_));
        let fills = is_stream && flags & MSG_WAITALL != 0 && flags & (MSG_PEEK | MSG_OOB) == 0;
        // TCP throws the bytes away; other streams do not know the flag.
        let discards = is_stream && is_host && flags & MSG_TRUNC != 0;
        let mut got = if fills && keeps_count {
            task.transferred
        } else {
            0
        };
        file.transfers.notify(PollEvents::IN);
        loop {
            let mut buffer = vec![0; (total - got).min(BUFFER_BYTES as u64) as usize];
            match self.receive_once(socket, &mut buffer, flags) {
                Ok(mut incoming) => {
                    let ended = incoming.count == 0;
                    if !discards {
                        self.scatter(task, vectors, got, &buffer[..incoming.count])?;
                    }
                    got += incoming.count as u64;
                    if fills && !ended && got < total && incoming.files.is_empty() {
                        continue;
                    }
                    if is_stream {
                        incoming.count = got as usize;
                        incoming.length = got as usize;
                    }
                    return Ok(incoming);
                }
                Err(Errno::EAGAIN) => {
                    let timeout = socket.options.lock().unwrap().receive_timeout_ns;
                    let end = self.blocked(task, file, None, PollEvents::IN, timeout, flags);
                    let is_sleep = matches!(end, SyscallEnd::Sleep(_));
                    if got == 0 || (is_sleep && keeps_count) {
                        if fills && keeps_count {
                            task.transferred = got;
                        }
                        return Err(end);
                    }
                }
                Err(errno) if got == 0 => return Err(errno.into()),
                Err(_) => {}
            }
            return Ok(Incoming {
                count: got as usize,
                length: got as usize,
                ..Default::default()
            });
        }
    }

    pub(super) fn sys_recvfrom(&mut self, task: &mut Task, arguments: [u64; 6]) -> SyscallResult {
        let [fd, at, size, flags, name, name_size_at] = arguments;
        let file = self.socket_file(task, fd)?;
        let vectors = [(at, size.min(MAX_TRANSFER))];
        let incoming = self.receive_message(task, &file, &vectors, flags as u32, true)?;
        if name != 0 {
            let address = incoming.address.as_deref().unwrap_or_default();
            self.write_address(task, address, name, name_size_at)?;
        }
        Ok(received_length(&incoming, flags as u32))
    }

    /// Writes received credentials and files as control data, giving the files descriptors.
    /// Returns its length and MSG_CTRUNC if not all fits; files without a place are closed.
    fn write_control(
        &mut self,
        task: &Task,
        incoming: &mut Incoming,
        header: &MessageHeader,
        flags: u32,
    ) -> Result<(u64, u32), Errno> {
        let space = match header.control {
            0 => 0,
            _ => header.control_length.min(MAX_CONTROL) as usize,
        };
        let mut control = Vec::new();
        let mut cut = 0;
        if let Some(credentials) = incoming.credentials {
            let mut data = [0; CREDENTIAL_BYTES];
            put(&mut data, 0, &credentials.process.to_le_bytes());
            put(&mut data, 4, &credentials.user.to_le_bytes());
            put(&mut data, 8, &credentials.group.to_le_bytes());
            let room = space.saturating_sub(CONTROL_HEADER_BYTES).min(data.len());
            if room < data.len() {
                cut = MSG_CTRUNC;
            }
            if space >= CONTROL_HEADER_BYTES {
                push_control(&mut control, SCM_CREDENTIALS, &data[..room]);
            }
        }
        let files = core::mem::take(&mut incoming.files);
        if !files.is_empty() {
            let room = space.saturating_sub(control.len() + CONTROL_HEADER_BYTES) / 4;
            if room < files.len() {
                cut = MSG_CTRUNC;
            }
            let mut data = Vec::new();
            let mut table = task.files.lock().unwrap();
            for file in files.into_iter().take(room) {
                match table.insert(file, flags & MSG_CMSG_CLOEXEC != 0, 0) {
                    Ok(number) => data.extend_from_slice(&number.to_le_bytes()),
                    Err(_) => {
                        cut = MSG_CTRUNC;
                        break;
                    }
                }
            }
            drop(table);
            if !data.is_empty() {
                push_control(&mut control, SCM_RIGHTS, &data);
            }
        }
        control.truncate(space);
        self.write(task, header.control, &control)?;
        Ok((control.len() as u64, cut))
    }

    fn receive_header(
        &mut self,
        task: &mut Task,
        file: &Arc<OpenFile>,
        at: u64,
        flags: u32,
        keeps_count: bool,
    ) -> SyscallResult {
        let header = self.read_message_header(task, at)?;
        let mut incoming = self.receive_message(task, file, &header.vectors, flags, keeps_count)?;
        let mut result_flags = flags & MSG_CMSG_CLOEXEC;
        if incoming.length > incoming.count {
            result_flags |= MSG_TRUNC;
        }
        if header.name != 0 {
            let address = incoming.address.as_deref().unwrap_or_default();
            let count = address.len().min(header.name_length as usize);
            self.write(task, header.name, &address[..count])?;
            let length_at = at.wrapping_add(MESSAGE_NAME_LENGTH);
            self.write(task, length_at, &(address.len() as u32).to_le_bytes())?;
        }
        let length = received_length(&incoming, flags);
        let (control_length, cut) = self.write_control(task, &mut incoming, &header, flags)?;
        let length_at = at.wrapping_add(MESSAGE_CONTROL_LENGTH);
        self.write(task, length_at, &control_length.to_le_bytes())?;
        let flags_at = at.wrapping_add(MESSAGE_FLAGS);
        self.write(task, flags_at, &(result_flags | cut).to_le_bytes())?;
        Ok(length)
    }

    pub(super) fn sys_recvmsg(
        &mut self,
        task: &mut Task,
        fd: u64,
        at: u64,
        flags: u64,
    ) -> SyscallResult {
        let file = self.socket_file(task, fd)?;
        self.receive_header(task, &file, at, flags as u32, true)
    }

    /// Counts in `task.transferred` as `sys_sendmmsg` does. The time limit ends the call when it
    /// passes; Linux looks at it only when a message arrives, which its manual calls a bug.
    pub(super) fn sys_recvmmsg(
        &mut self,
        task: &mut Task,
        fd: u64,
        at: u64,
        count: u64,
        flags: u64,
        timeout: u64,
    ) -> SyscallResult {
        let file = self.socket_file(task, fd)?;
        let count = (count as u32 as u64).min(MAX_MESSAGES);
        if timeout != 0 && task.sleep_deadline_ns.is_none() {
            let limit = self.read_timespec(task, timeout)?;
            task.sleep_deadline_ns = Some(self.now_ns().saturating_add(limit));
        }
        while task.transferred < count {
            let mut flags = flags as u32;
            if flags & MSG_WAITFORONE != 0 && task.transferred > 0 {
                flags |= MSG_DONTWAIT;
            }
            let entry = at.wrapping_add(task.transferred * MULTIPLE_MESSAGE_BYTES);
            let result = self
                .receive_header(task, &file, entry, flags, false)
                .and_then(|length| {
                    let length_at = entry.wrapping_add(MULTIPLE_MESSAGE_LENGTH);
                    Ok(self.write(task, length_at, &(length as u32).to_le_bytes())?)
                });
            match result {
                Ok(()) => {
                    let deadline = task.sleep_deadline_ns;
                    next_message(task);
                    if timeout != 0 {
                        task.sleep_deadline_ns = deadline;
                        if deadline.is_some_and(|deadline| self.now_ns() >= deadline) {
                            break;
                        }
                    }
                }
                Err(SyscallEnd::Error(_)) if task.transferred > 0 => break,
                Err(end) => return Err(end),
            }
        }
        Ok(task.transferred)
    }
}

/// One message of several is done; the next one's wait starts anew.
fn next_message(task: &mut Task) {
    task.transferred += 1;
    task.resumed = None;
    task.sleep_deadline_ns = None;
}

/// MSG_TRUNC asks for the length the datagram had.
fn received_length(incoming: &Incoming, flags: u32) -> u64 {
    if flags & MSG_TRUNC != 0 {
        incoming.length as u64
    } else {
        incoming.count as u64
    }
}

fn push_control(control: &mut Vec<u8>, kind: u32, data: &[u8]) {
    let length = (CONTROL_HEADER_BYTES + data.len()) as u64;
    control.extend_from_slice(&length.to_le_bytes());
    control.extend_from_slice(&SOL_SOCKET.to_le_bytes());
    control.extend_from_slice(&kind.to_le_bytes());
    control.extend_from_slice(data);
    control.resize(control.len().next_multiple_of(CONTROL_ALIGNMENT), 0);
}

fn unix_kind(kind: u64) -> Result<SocketKind, Errno> {
    match kind & SOCK_TYPE_MASK {
        SOCK_STREAM => Ok(SocketKind::Stream),
        // BSD's raw Unix sockets were datagram sockets, and Linux takes the name.
        SOCK_DGRAM | SOCK_RAW => Ok(SocketKind::Datagram),
        SOCK_SEQPACKET => Ok(SocketKind::SequencedPacket),
        _ => Err(Errno::ESOCKTNOSUPPORT),
    }
}

fn file_key(device: u64, inode: u64, path: &[u8]) -> UnixKey {
    match inode {
        0 => UnixKey::Path(path.to_vec()),
        _ => UnixKey::File(device, inode),
    }
}
