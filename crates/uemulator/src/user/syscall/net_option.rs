//! `getsockopt` and `setsockopt`.

use super::SyscallResult;
use super::net::socket_of;
#[cfg(freestanding)]
use crate::prelude::*;
use crate::user::errno::Errno;
use crate::user::kernel::Kernel;
use crate::user::network::{SocketKind, SocketOption};
use crate::user::socket::unix::BUFFER_BYTES;
use crate::user::socket::{AF_INET, AF_INET6, AF_NETLINK, AF_UNIX, Backend, Credentials, Socket};
use crate::user::task::Task;

const SOL_IP: u32 = 0;
const SOL_SOCKET: u32 = 1;
const SOL_TCP: u32 = 6;
const SOL_IPV6: u32 = 41;
const SOL_NETLINK: u32 = 270;

const SO_REUSEADDR: u32 = 2;
const SO_TYPE: u32 = 3;
const SO_ERROR: u32 = 4;
const SO_BROADCAST: u32 = 6;
const SO_SNDBUF: u32 = 7;
const SO_RCVBUF: u32 = 8;
const SO_KEEPALIVE: u32 = 9;
const SO_OOBINLINE: u32 = 10;
const SO_LINGER: u32 = 13;
const SO_REUSEPORT: u32 = 15;
const SO_PASSCRED: u32 = 16;
const SO_PEERCRED: u32 = 17;
const SO_RCVLOWAT: u32 = 18;
const SO_RCVTIMEO: u32 = 20;
const SO_SNDTIMEO: u32 = 21;
const SO_ACCEPTCONN: u32 = 30;
const SO_PROTOCOL: u32 = 38;
const SO_DOMAIN: u32 = 39;
/// The same as the ones above on a 64-bit system.
const SO_RCVTIMEO_NEW: u32 = 66;
const SO_SNDTIMEO_NEW: u32 = 67;

const IP_TOS: u32 = 1;
const IP_TTL: u32 = 2;
const IP_RECVERR: u32 = 11;
const IP_MULTICAST_TTL: u32 = 33;
const IP_MULTICAST_LOOP: u32 = 34;
const IPV6_UNICAST_HOPS: u32 = 16;
const IPV6_MULTICAST_HOPS: u32 = 18;
const IPV6_MULTICAST_LOOP: u32 = 19;
const IPV6_RECVERR: u32 = 25;
const IPV6_V6ONLY: u32 = 26;
const IPV6_TCLASS: u32 = 67;

const TCP_NODELAY: u32 = 1;
const TCP_MAXSEG: u32 = 2;
const TCP_CORK: u32 = 3;
const TCP_KEEPIDLE: u32 = 4;
const TCP_KEEPINTVL: u32 = 5;
const TCP_KEEPCNT: u32 = 6;
const TCP_DEFER_ACCEPT: u32 = 9;
const TCP_QUICKACK: u32 = 12;
const TCP_USER_TIMEOUT: u32 = 18;

const INTEGER_BYTES: u32 = 4;
const LINGER_BYTES: u32 = 8;
const TIMEVAL_BYTES: u32 = 16;
const NS_PER_SECOND: u64 = 1_000_000_000;
const NS_PER_MICROSECOND: u64 = 1000;
const MICROSECONDS_PER_SECOND: u64 = 1_000_000;

const SOCK_STREAM: i32 = 1;
const SOCK_DGRAM: i32 = 2;
const SOCK_RAW: i32 = 3;
const SOCK_SEQPACKET: i32 = 5;

/// What `SO_PEERCRED` says of nobody, and of a program outside our processes.
const NOBODY: Credentials = Credentials {
    process: 0,
    user: u32::MAX,
    group: u32::MAX,
};
const OUTSIDER: Credentials = Credentials {
    process: 0,
    user: 65534,
    group: 65534,
};

/// The host's options by Linux's numbers.
fn host_option(level: u32, name: u32) -> Option<SocketOption> {
    Some(match (level, name) {
        (SOL_SOCKET, SO_REUSEADDR) => SocketOption::ReuseAddress,
        (SOL_SOCKET, SO_REUSEPORT) => SocketOption::ReusePort,
        (SOL_SOCKET, SO_BROADCAST) => SocketOption::Broadcast,
        (SOL_SOCKET, SO_KEEPALIVE) => SocketOption::KeepAlive,
        (SOL_SOCKET, SO_OOBINLINE) => SocketOption::OutOfBandInline,
        (SOL_SOCKET, SO_LINGER) => SocketOption::Linger,
        (SOL_SOCKET, SO_SNDBUF) => SocketOption::SendBuffer,
        (SOL_SOCKET, SO_RCVBUF) => SocketOption::ReceiveBuffer,
        (SOL_SOCKET, SO_RCVLOWAT) => SocketOption::ReceiveLowWater,
        (SOL_TCP, TCP_NODELAY) => SocketOption::NoDelay,
        (SOL_TCP, TCP_CORK) => SocketOption::Cork,
        (SOL_TCP, TCP_QUICKACK) => SocketOption::QuickAck,
        (SOL_TCP, TCP_KEEPIDLE) => SocketOption::KeepAliveIdle,
        (SOL_TCP, TCP_KEEPINTVL) => SocketOption::KeepAliveInterval,
        (SOL_TCP, TCP_KEEPCNT) => SocketOption::KeepAliveCount,
        (SOL_TCP, TCP_USER_TIMEOUT) => SocketOption::UserTimeout,
        (SOL_TCP, TCP_MAXSEG) => SocketOption::MaximumSegment,
        (SOL_TCP, TCP_DEFER_ACCEPT) => SocketOption::DeferAccept,
        (SOL_IP, IP_TOS) => SocketOption::TypeOfService,
        (SOL_IP, IP_TTL) => SocketOption::TimeToLive,
        (SOL_IP, IP_MULTICAST_TTL) => SocketOption::MulticastTimeToLive,
        (SOL_IP, IP_MULTICAST_LOOP) => SocketOption::MulticastLoop,
        (SOL_IPV6, IPV6_V6ONLY) => SocketOption::Ipv6Only,
        (SOL_IPV6, IPV6_TCLASS) => SocketOption::Ipv6TrafficClass,
        (SOL_IPV6, IPV6_UNICAST_HOPS) => SocketOption::Ipv6HopLimit,
        (SOL_IPV6, IPV6_MULTICAST_HOPS) => SocketOption::Ipv6MulticastHopLimit,
        (SOL_IPV6, IPV6_MULTICAST_LOOP) => SocketOption::Ipv6MulticastLoop,
        _ => return None,
    })
}

/// Options that are taken and reported back but change nothing. IP_RECVERR (glibc's resolver
/// insists on it) asks for a queue of details to errors, which stays empty; Unix sockets take every
/// generic option and Linux has no use for most of them there either.
fn is_remembered(socket: &Socket, level: u32, name: u32) -> bool {
    match (level, name) {
        (SOL_IP, IP_RECVERR) => matches!(socket.family, AF_INET | AF_INET6),
        (SOL_IPV6, IPV6_RECVERR) => socket.family == AF_INET6,
        (SOL_SOCKET, _) => {
            matches!(socket.family, AF_UNIX | AF_NETLINK) && host_option(level, name).is_some()
        }
        _ => false,
    }
}

/// Which protocol has the option, before asking whether it exists.
fn check_level(socket: &Socket, level: u32) -> Result<(), Errno> {
    match level {
        SOL_SOCKET => Ok(()),
        SOL_NETLINK if socket.family == AF_NETLINK => Ok(()),
        _ if socket.family == AF_UNIX => Err(Errno::EOPNOTSUPP),
        SOL_TCP if socket.kind != SocketKind::Stream => Err(Errno::ENOPROTOOPT),
        _ => Ok(()),
    }
}

impl Kernel {
    pub(super) fn sys_setsockopt(
        &mut self,
        task: &Task,
        fd: u64,
        level: u64,
        name: u64,
        at: u64,
        size: u64,
    ) -> SyscallResult {
        let file = self.socket_file(task, fd)?;
        let socket = socket_of(&file)?;
        let (level, name, size) = (level as u32, name as u32, size as u32);
        if size > i32::MAX as u32 {
            return Err(Errno::EINVAL.into());
        }
        check_level(socket, level)?;
        if let (SOL_SOCKET, SO_RCVTIMEO | SO_SNDTIMEO | SO_RCVTIMEO_NEW | SO_SNDTIMEO_NEW) =
            (level, name)
        {
            let timeout = self.read_timeout(task, at, size)?;
            let mut options = socket.options.lock().unwrap();
            if matches!(name, SO_RCVTIMEO | SO_RCVTIMEO_NEW) {
                options.receive_timeout_ns = timeout;
            } else {
                options.send_timeout_ns = timeout;
            }
            return Ok(0);
        }
        // The multicast options also take a byte.
        let value = if size >= INTEGER_BYTES {
            self.read_u32(task, at)? as i32
        } else if size > 0 && level == SOL_IP {
            let mut byte = [0];
            self.read(task, at, &mut byte)?;
            byte[0] as i32
        } else {
            return Err(Errno::EINVAL.into());
        };
        let value = match (level, name) {
            (SOL_SOCKET, SO_LINGER) => {
                if size < LINGER_BYTES {
                    return Err(Errno::EINVAL.into());
                }
                let seconds = self.read_u32(task, at.wrapping_add(4))?;
                match value {
                    0 => -1,
                    _ => seconds.min(i32::MAX as u32) as i32,
                }
            }
            _ => value,
        };
        if (level, name) == (SOL_SOCKET, SO_PASSCRED) {
            if let Backend::Unix(endpoint) = socket.backend() {
                endpoint.set_passes_credentials(value != 0);
                return Ok(0);
            }
            return Err(Errno::EOPNOTSUPP.into());
        }
        if is_remembered(socket, level, name) {
            let value = match name {
                SO_SNDBUF | SO_RCVBUF if level == SOL_SOCKET => {
                    value.clamp(0, i32::MAX / 2).saturating_mul(2)
                }
                _ => value,
            };
            let mut options = socket.options.lock().unwrap();
            options.remembered.insert((level, name), value);
            return Ok(0);
        }
        match (socket.backend(), host_option(level, name)) {
            (Backend::Host(host), Some(option)) => host.socket.set_option(option, value)?,
            _ => {
                self.log_option(level, name);
                return Err(Errno::ENOPROTOOPT.into());
            }
        }
        Ok(0)
    }

    pub(super) fn sys_getsockopt(
        &mut self,
        task: &Task,
        fd: u64,
        level: u64,
        name: u64,
        at: u64,
        size_at: u64,
    ) -> SyscallResult {
        let file = self.socket_file(task, fd)?;
        let socket = socket_of(&file)?;
        let (level, name) = (level as u32, name as u32);
        let size = self.read_u32(task, size_at)?;
        if size > i32::MAX as u32 {
            return Err(Errno::EINVAL.into());
        }
        check_level(socket, level)?;
        if !matches!(
            level,
            SOL_IP | SOL_SOCKET | SOL_TCP | SOL_IPV6 | SOL_NETLINK
        ) {
            return Err(Errno::EOPNOTSUPP.into());
        }
        let value = self.option_bytes(socket, level, name)?;
        let count = value.len().min(size as usize);
        self.write(task, at, &value[..count])?;
        self.write(task, size_at, &(count as u32).to_le_bytes())?;
        Ok(0)
    }

    fn option_bytes(&mut self, socket: &Socket, level: u32, name: u32) -> Result<Vec<u8>, Errno> {
        let integer = |value: i32| Ok(value.to_le_bytes().to_vec());
        let backend = socket.backend();
        if level == SOL_SOCKET {
            match name {
                SO_TYPE => {
                    return integer(match socket.kind {
                        SocketKind::Stream => SOCK_STREAM,
                        SocketKind::Datagram if socket.family == AF_NETLINK => SOCK_RAW,
                        SocketKind::Datagram => SOCK_DGRAM,
                        SocketKind::SequencedPacket => SOCK_SEQPACKET,
                    });
                }
                SO_DOMAIN => return integer(socket.family as i32),
                SO_PROTOCOL => return integer(socket.protocol as i32),
                SO_ERROR => {
                    let error = match &backend {
                        Backend::Host(host) => host.take_error(),
                        Backend::Unix(endpoint) => endpoint.take_error(),
                        Backend::Netlink(_) => None,
                    };
                    return integer(error.map_or(0, |errno| errno.0));
                }
                SO_ACCEPTCONN => {
                    return integer(match &backend {
                        Backend::Host(host) => host.is_listening(),
                        Backend::Unix(endpoint) => endpoint.is_listening(),
                        Backend::Netlink(_) => false,
                    } as i32);
                }
                SO_RCVTIMEO | SO_RCVTIMEO_NEW => {
                    return Ok(timeval(socket.options.lock().unwrap().receive_timeout_ns));
                }
                SO_SNDTIMEO | SO_SNDTIMEO_NEW => {
                    return Ok(timeval(socket.options.lock().unwrap().send_timeout_ns));
                }
                SO_PASSCRED => {
                    return integer(match &backend {
                        Backend::Unix(endpoint) => endpoint.passes_credentials() as i32,
                        _ => 0,
                    });
                }
                SO_PEERCRED => {
                    let credentials = match &backend {
                        Backend::Unix(endpoint) => endpoint.peer_credentials().unwrap_or(NOBODY),
                        Backend::Host(_) if socket.family == AF_UNIX => OUTSIDER,
                        _ => NOBODY,
                    };
                    return Ok([credentials.process, credentials.user, credentials.group]
                        .iter()
                        .flat_map(|number| number.to_le_bytes())
                        .collect());
                }
                _ => {}
            }
        }
        let value = if is_remembered(socket, level, name) {
            let options = socket.options.lock().unwrap();
            let default = match (level, name) {
                (SOL_SOCKET, SO_SNDBUF | SO_RCVBUF) => BUFFER_BYTES as i32,
                (SOL_SOCKET, SO_LINGER) => -1,
                (SOL_SOCKET, SO_RCVLOWAT) => 1,
                _ => 0,
            };
            let value = options.remembered.get(&(level, name));
            value.copied().unwrap_or(default)
        } else {
            match (&backend, host_option(level, name)) {
                (Backend::Host(host), Some(option)) => host.socket.option(option)?,
                _ => {
                    self.log_option(level, name);
                    return Err(Errno::ENOPROTOOPT);
                }
            }
        };
        if (level, name) == (SOL_SOCKET, SO_LINGER) {
            let mut bytes = ((value >= 0) as i32).to_le_bytes().to_vec();
            bytes.extend_from_slice(&value.max(0).to_le_bytes());
            return Ok(bytes);
        }
        integer(value)
    }

    /// A `struct timeval`; zero means no limit.
    fn read_timeout(&mut self, task: &Task, at: u64, size: u32) -> Result<Option<u64>, Errno> {
        if size < TIMEVAL_BYTES {
            return Err(Errno::EINVAL);
        }
        let seconds = self.read_u64(task, at)?;
        let microseconds = self.read_u64(task, at.wrapping_add(8))?;
        if microseconds >= MICROSECONDS_PER_SECOND {
            return Err(Errno::EDOM);
        }
        // Linux takes a negative time as one that is over at once.
        if seconds > i64::MAX as u64 {
            return Ok(Some(0));
        }
        let ns = seconds
            .saturating_mul(NS_PER_SECOND)
            .saturating_add(microseconds * NS_PER_MICROSECOND);
        Ok((ns != 0).then_some(ns))
    }

    fn log_option(&mut self, level: u32, name: u32) {
        self.host
            .log(&format!("socket option {level}/{name} is not implemented"));
    }
}

fn timeval(timeout_ns: Option<u64>) -> Vec<u8> {
    let ns = timeout_ns.unwrap_or(0);
    let mut bytes = (ns / NS_PER_SECOND).to_le_bytes().to_vec();
    bytes.extend_from_slice(&(ns % NS_PER_SECOND / NS_PER_MICROSECOND).to_le_bytes());
    bytes
}
