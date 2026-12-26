//! Sockets of a Unix host for `uemulator run`. The library's addresses, options and errors have no
//! host numbers in them; all translation is here.

use std::io;
use std::mem::{MaybeUninit, size_of, zeroed};
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd};
use std::os::unix::ffi::OsStrExt;
use std::path::Path;

use libc::{c_int, c_void, sockaddr, sockaddr_in, sockaddr_in6, sockaddr_storage, sockaddr_un};
use uemulator::{
    Errno, HostSocket, HostToken, InterfaceAddress, NetworkInterface, PollEvents, ReceiveFlags,
    Received, SendFlags, SocketAddress, SocketFamily, SocketKind, SocketOption,
};

/// Without a signal for a closed connection. Darwin has SO_NOSIGPIPE instead.
#[cfg(not(target_vendor = "apple"))]
const SEND_FLAGS: c_int = libc::MSG_NOSIGNAL;
#[cfg(target_vendor = "apple")]
const SEND_FLAGS: c_int = 0;

/// Linux says the size twice over to leave room for its bookkeeping, and programs expect that.
const BUFFER_SCALE: i32 = if cfg!(target_os = "linux") { 1 } else { 2 };

struct UnixSocket {
    descriptor: OwnedFd,
    kind: SocketKind,
}

pub fn open(family: SocketFamily, kind: SocketKind) -> Result<Box<dyn HostSocket>, Errno> {
    let family = match family {
        SocketFamily::Inet => libc::AF_INET,
        SocketFamily::Inet6 => libc::AF_INET6,
    };
    Ok(Box::new(UnixSocket::new(family, kind)?))
}

/// Connects to a program of the host that listens at `path`.
pub fn connect_unix(path: &Path, kind: SocketKind) -> Result<Box<dyn HostSocket>, Errno> {
    let socket = UnixSocket::new(libc::AF_UNIX, kind)?;
    socket.connect(&SocketAddress::Unix(path.as_os_str().as_bytes().to_vec()))?;
    Ok(Box::new(socket))
}

/// Leaves the kind of file that `bind` does.
pub fn create_socket_file(path: &Path, permissions: u16) -> Result<(), Errno> {
    use std::os::unix::fs::PermissionsExt;
    #[cfg(target_os = "linux")]
    {
        let path =
            std::ffi::CString::new(path.as_os_str().as_bytes()).map_err(|_| Errno::EINVAL)?;
        // SAFETY: a zero-terminated path.
        check(unsafe { libc::mknod(path.as_ptr(), libc::S_IFSOCK | 0o700, 0) })?;
    }
    // Only root may use `mknod` elsewhere. The file stays when the socket goes.
    #[cfg(not(target_os = "linux"))]
    UnixSocket::new(libc::AF_UNIX, SocketKind::Stream)?
        .bind(&SocketAddress::Unix(path.as_os_str().as_bytes().to_vec()))
        .map_err(|errno| match errno {
            Errno::EADDRINUSE => Errno::EEXIST,
            other => other,
        })?;
    std::fs::set_permissions(path, std::fs::Permissions::from_mode(permissions as u32))
        .map_err(translate)
}

impl UnixSocket {
    fn new(family: c_int, kind: SocketKind) -> Result<Self, Errno> {
        let number = match kind {
            SocketKind::Stream => libc::SOCK_STREAM,
            SocketKind::Datagram => libc::SOCK_DGRAM,
            SocketKind::SequencedPacket => libc::SOCK_SEQPACKET,
        };
        // SAFETY: plain call.
        let descriptor = check(unsafe { libc::socket(family, number, 0) })?;
        Self::adopt(descriptor, kind)
    }

    /// Takes over a descriptor just made and gives it the settings all of ours have.
    fn adopt(descriptor: c_int, kind: SocketKind) -> Result<Self, Errno> {
        // SAFETY: it is open and nobody else's.
        let socket = UnixSocket {
            descriptor: unsafe { OwnedFd::from_raw_fd(descriptor) },
            kind,
        };
        // SAFETY: plain calls on an open descriptor.
        unsafe {
            check(libc::fcntl(descriptor, libc::F_SETFD, libc::FD_CLOEXEC))?;
            let flags = check(libc::fcntl(descriptor, libc::F_GETFL))?;
            check(libc::fcntl(
                descriptor,
                libc::F_SETFL,
                flags | libc::O_NONBLOCK,
            ))?;
        }
        #[cfg(target_vendor = "apple")]
        socket.set_raw(libc::SOL_SOCKET, libc::SO_NOSIGPIPE, &1i32)?;
        Ok(socket)
    }

    fn number(&self) -> c_int {
        self.descriptor.as_raw_fd()
    }

    fn set_raw<T>(&self, level: c_int, name: c_int, value: &T) -> Result<(), Errno> {
        // SAFETY: `value` is live and its size is right.
        check(unsafe {
            libc::setsockopt(
                self.number(),
                level,
                name,
                (value as *const T).cast(),
                size_of::<T>() as libc::socklen_t,
            )
        })?;
        Ok(())
    }

    /// `T` is a C structure of integers, valid whatever the host writes to it.
    fn get_raw<T>(&self, level: c_int, name: c_int) -> Result<T, Errno> {
        // SAFETY: the callers' types are integers or structures of them.
        let mut value: T = unsafe { zeroed() };
        let mut size = size_of::<T>() as libc::socklen_t;
        // SAFETY: `value` has room for `size` bytes.
        check(unsafe {
            libc::getsockopt(
                self.number(),
                level,
                name,
                (&raw mut value).cast(),
                &mut size,
            )
        })?;
        Ok(value)
    }

    fn address_from(
        &self,
        ask: unsafe extern "C" fn(c_int, *mut sockaddr, *mut libc::socklen_t) -> c_int,
    ) -> Result<SocketAddress, Errno> {
        let mut storage = MaybeUninit::<sockaddr_storage>::zeroed();
        let mut size = size_of::<sockaddr_storage>() as libc::socklen_t;
        // SAFETY: the storage holds any address and `size` says how long it is.
        check(unsafe { ask(self.number(), storage.as_mut_ptr().cast(), &mut size) })?;
        // SAFETY: zeroed, then written by the host.
        Ok(from_host_address(unsafe { storage.assume_init_ref() }))
    }

    fn queue_length(&self, request: libc::c_ulong) -> Result<usize, Errno> {
        let mut count: c_int = 0;
        // SAFETY: both requests write one `int`.
        check(unsafe { libc::ioctl(self.number(), request as _, &mut count) })?;
        Ok(count.max(0) as usize)
    }
}

impl HostSocket for UnixSocket {
    fn bind(&self, address: &SocketAddress) -> Result<(), Errno> {
        let (address, size) = to_host_address(address)?;
        // SAFETY: a live address of that size.
        check(unsafe { libc::bind(self.number(), (&raw const address).cast(), size) })?;
        Ok(())
    }

    fn listen(&self, backlog: u32) -> Result<(), Errno> {
        // SAFETY: plain call.
        check(unsafe { libc::listen(self.number(), backlog.min(i32::MAX as u32) as c_int) })?;
        Ok(())
    }

    fn accept(&self) -> Result<(Box<dyn HostSocket>, SocketAddress), Errno> {
        let mut storage = MaybeUninit::<sockaddr_storage>::zeroed();
        let mut size = size_of::<sockaddr_storage>() as libc::socklen_t;
        // SAFETY: as in `address_from`.
        let descriptor =
            check(unsafe { libc::accept(self.number(), storage.as_mut_ptr().cast(), &mut size) })?;
        let socket = Self::adopt(descriptor, self.kind)?;
        // SAFETY: zeroed, then written by the host.
        let address = from_host_address(unsafe { storage.assume_init_ref() });
        Ok((Box::new(socket), address))
    }

    fn connect(&self, address: &SocketAddress) -> Result<(), Errno> {
        let (address, size) = to_host_address(address)?;
        // SAFETY: a live address of that size.
        let connect =
            || check(unsafe { libc::connect(self.number(), (&raw const address).cast(), size) });
        match connect() {
            // How Linux ends an earlier attempt that failed; the socket can be used from here on.
            Err(Errno::ECONNABORTED) => connect().map(drop),
            other => other.map(drop),
        }
    }

    fn disconnect(&self) -> Result<(), Errno> {
        // SAFETY: a zeroed address is valid, and one of AF_UNSPEC.
        let result = check(unsafe {
            let mut address: sockaddr = zeroed();
            address.sa_family = libc::AF_UNSPEC as _;
            #[cfg(target_vendor = "apple")]
            {
                address.sa_len = size_of::<sockaddr>() as u8;
            }
            libc::connect(
                self.number(),
                &address,
                size_of::<sockaddr>() as libc::socklen_t,
            )
        });
        match result {
            // Darwin disconnects and then complains about the address.
            Err(Errno::EAFNOSUPPORT) if cfg!(target_vendor = "apple") => Ok(()),
            other => other.map(drop),
        }
    }

    fn local_address(&self) -> Result<SocketAddress, Errno> {
        self.address_from(libc::getsockname)
    }

    fn peer_address(&self) -> Result<SocketAddress, Errno> {
        self.address_from(libc::getpeername)
    }

    fn shutdown(&self, receiving: bool, sending: bool) -> Result<(), Errno> {
        let how = match (receiving, sending) {
            (true, true) => libc::SHUT_RDWR,
            (true, false) => libc::SHUT_RD,
            (false, true) => libc::SHUT_WR,
            (false, false) => return Ok(()),
        };
        // SAFETY: plain call.
        check(unsafe { libc::shutdown(self.number(), how) })?;
        Ok(())
    }

    fn send(
        &self,
        bytes: &[u8],
        to: Option<&SocketAddress>,
        flags: SendFlags,
    ) -> Result<usize, Errno> {
        let mut host_flags = SEND_FLAGS;
        if flags.out_of_band {
            host_flags |= libc::MSG_OOB;
        }
        #[cfg(target_os = "linux")]
        if flags.more {
            host_flags |= libc::MSG_MORE;
        }
        let to = to.map(to_host_address).transpose()?;
        let (address, size) = match &to {
            Some((address, size)) => ((address as *const sockaddr_storage).cast(), *size),
            None => (std::ptr::null(), 0),
        };
        // SAFETY: `bytes` and the address are live and as long as said.
        let count = unsafe {
            libc::sendto(
                self.number(),
                bytes.as_ptr().cast(),
                bytes.len(),
                host_flags,
                address,
                size,
            )
        };
        usize::try_from(count).map_err(|_| last_error())
    }

    fn receive(&self, buffer: &mut [u8], flags: ReceiveFlags) -> Result<Received, Errno> {
        let mut host_flags = 0;
        if flags.peek {
            host_flags |= libc::MSG_PEEK;
        }
        if flags.out_of_band {
            host_flags |= libc::MSG_OOB;
        }
        let is_message = self.kind != SocketKind::Stream;
        // Makes Linux return the whole length. On a stream it would throw the bytes away.
        #[cfg(target_os = "linux")]
        if is_message {
            host_flags |= libc::MSG_TRUNC;
        }
        let mut storage = MaybeUninit::<sockaddr_storage>::zeroed();
        let mut vector = libc::iovec {
            iov_base: buffer.as_mut_ptr().cast::<c_void>(),
            iov_len: buffer.len(),
        };
        // SAFETY: zeroes are a valid `msghdr`; every pointer in it is live for the call.
        let (count, message) = unsafe {
            let mut message: libc::msghdr = zeroed();
            message.msg_name = storage.as_mut_ptr().cast();
            message.msg_namelen = size_of::<sockaddr_storage>() as libc::socklen_t;
            message.msg_iov = &mut vector;
            message.msg_iovlen = 1;
            let count = libc::recvmsg(self.number(), &mut message, host_flags);
            (count, message)
        };
        let length = usize::try_from(count).map_err(|_| last_error())?;
        let count = length.min(buffer.len());
        let was_cut = length == count && message.msg_flags & libc::MSG_TRUNC != 0;
        Ok(Received {
            count,
            length: length + (is_message && was_cut) as usize,
            address: (is_message && message.msg_namelen > 0)
                // SAFETY: zeroed, then written by the host.
                .then(|| from_host_address(unsafe { storage.assume_init_ref() })),
        })
    }

    fn available(&self) -> Result<usize, Errno> {
        self.queue_length(libc::FIONREAD as libc::c_ulong)
    }

    #[cfg(target_os = "linux")]
    fn unsent(&self) -> Result<usize, Errno> {
        self.queue_length(libc::TIOCOUTQ as libc::c_ulong)
    }

    #[cfg(target_vendor = "apple")]
    fn unsent(&self) -> Result<usize, Errno> {
        let count: c_int = self.get_raw(libc::SOL_SOCKET, libc::SO_NWRITE)?;
        Ok(count.max(0) as usize)
    }

    fn option(&self, option: SocketOption) -> Result<i32, Errno> {
        let (level, name) = host_option(option).ok_or(Errno::ENOPROTOOPT)?;
        match option {
            SocketOption::Linger => {
                let linger: libc::linger = self.get_raw(level, name)?;
                Ok(if linger.l_onoff == 0 {
                    -1
                } else {
                    linger.l_linger
                })
            }
            // The BSDs write one byte for these two.
            SocketOption::MulticastTimeToLive | SocketOption::MulticastLoop => {
                let bytes: [u8; 4] = self.get_raw(level, name)?;
                Ok(bytes[0] as i32)
            }
            SocketOption::SendBuffer | SocketOption::ReceiveBuffer => {
                let size: i32 = self.get_raw(level, name)?;
                Ok(size.saturating_mul(BUFFER_SCALE))
            }
            // Darwin's are whatever the flag's bit is.
            SocketOption::ReuseAddress
            | SocketOption::ReusePort
            | SocketOption::Broadcast
            | SocketOption::KeepAlive
            | SocketOption::OutOfBandInline
            | SocketOption::NoDelay
            | SocketOption::Cork => {
                let value: i32 = self.get_raw(level, name)?;
                Ok((value != 0) as i32)
            }
            _ => self.get_raw(level, name),
        }
    }

    fn set_option(&self, option: SocketOption, value: i32) -> Result<(), Errno> {
        let (level, name) = host_option(option).ok_or(Errno::ENOPROTOOPT)?;
        match option {
            SocketOption::Linger => self.set_raw(
                level,
                name,
                &libc::linger {
                    l_onoff: (value >= 0) as c_int,
                    l_linger: value.max(0),
                },
            ),
            // -1 is the default, which one byte cannot say; Linux takes an `int` here.
            #[cfg(not(target_os = "linux"))]
            SocketOption::MulticastTimeToLive | SocketOption::MulticastLoop => {
                let byte = u8::try_from(value).map_err(|_| Errno::EINVAL)?;
                self.set_raw(level, name, &byte)
            }
            _ => self.set_raw(level, name, &value),
        }
    }

    fn take_error(&self) -> Option<Errno> {
        match self.get_raw::<c_int>(libc::SOL_SOCKET, libc::SO_ERROR) {
            Ok(0) => None,
            Ok(number) => Some(translate(io::Error::from_raw_os_error(number))),
            Err(errno) => Some(errno),
        }
    }

    fn poll(&self) -> PollEvents {
        #[cfg(target_os = "linux")]
        const EVENTS: i16 = libc::POLLIN | libc::POLLOUT | libc::POLLRDHUP;
        #[cfg(not(target_os = "linux"))]
        const EVENTS: i16 = libc::POLLIN | libc::POLLOUT;
        let mut entry = libc::pollfd {
            fd: self.number(),
            events: EVENTS,
            revents: 0,
        };
        // SAFETY: one live `pollfd`.
        unsafe { libc::poll(&mut entry, 1, 0) };
        PollEvents(entry.revents as u16)
    }

    fn token(&self) -> Option<HostToken> {
        Some(HostToken(self.number() as u64))
    }
}

fn host_option(option: SocketOption) -> Option<(c_int, c_int)> {
    #[cfg(target_vendor = "apple")]
    use apple::tcp_option;
    #[cfg(target_os = "linux")]
    use linux::tcp_option;
    /// Seconds; Darwin's SO_LINGER counts clock ticks.
    #[cfg(target_vendor = "apple")]
    const LINGER: c_int = libc::SO_LINGER_SEC;
    #[cfg(not(target_vendor = "apple"))]
    const LINGER: c_int = libc::SO_LINGER;

    let generic = |name| Some((libc::SOL_SOCKET, name));
    let ip = |name| Some((libc::IPPROTO_IP, name));
    let ipv6 = |name| Some((libc::IPPROTO_IPV6, name));
    match option {
        SocketOption::ReuseAddress => generic(libc::SO_REUSEADDR),
        SocketOption::ReusePort => generic(libc::SO_REUSEPORT),
        SocketOption::Broadcast => generic(libc::SO_BROADCAST),
        SocketOption::KeepAlive => generic(libc::SO_KEEPALIVE),
        SocketOption::OutOfBandInline => generic(libc::SO_OOBINLINE),
        SocketOption::Linger => generic(LINGER),
        SocketOption::SendBuffer => generic(libc::SO_SNDBUF),
        SocketOption::ReceiveBuffer => generic(libc::SO_RCVBUF),
        SocketOption::ReceiveLowWater => generic(libc::SO_RCVLOWAT),
        SocketOption::NoDelay
        | SocketOption::Cork
        | SocketOption::QuickAck
        | SocketOption::KeepAliveIdle
        | SocketOption::KeepAliveInterval
        | SocketOption::KeepAliveCount
        | SocketOption::UserTimeout
        | SocketOption::MaximumSegment
        | SocketOption::DeferAccept => tcp_option(option).map(|name| (libc::IPPROTO_TCP, name)),
        SocketOption::TypeOfService => ip(libc::IP_TOS),
        SocketOption::TimeToLive => ip(libc::IP_TTL),
        SocketOption::MulticastTimeToLive => ip(libc::IP_MULTICAST_TTL),
        SocketOption::MulticastLoop => ip(libc::IP_MULTICAST_LOOP),
        SocketOption::Ipv6Only => ipv6(libc::IPV6_V6ONLY),
        SocketOption::Ipv6TrafficClass => ipv6(libc::IPV6_TCLASS),
        SocketOption::Ipv6HopLimit => ipv6(libc::IPV6_UNICAST_HOPS),
        SocketOption::Ipv6MulticastHopLimit => ipv6(libc::IPV6_MULTICAST_HOPS),
        SocketOption::Ipv6MulticastLoop => ipv6(libc::IPV6_MULTICAST_LOOP),
    }
}

#[cfg(target_os = "linux")]
mod linux {
    use super::{SocketOption, c_int};

    pub fn tcp_option(option: SocketOption) -> Option<c_int> {
        Some(match option {
            SocketOption::NoDelay => libc::TCP_NODELAY,
            SocketOption::Cork => libc::TCP_CORK,
            SocketOption::QuickAck => libc::TCP_QUICKACK,
            SocketOption::KeepAliveIdle => libc::TCP_KEEPIDLE,
            SocketOption::KeepAliveInterval => libc::TCP_KEEPINTVL,
            SocketOption::KeepAliveCount => libc::TCP_KEEPCNT,
            SocketOption::UserTimeout => libc::TCP_USER_TIMEOUT,
            SocketOption::MaximumSegment => libc::TCP_MAXSEG,
            SocketOption::DeferAccept => libc::TCP_DEFER_ACCEPT,
            _ => return None,
        })
    }
}

#[cfg(target_vendor = "apple")]
mod apple {
    use super::{SocketOption, c_int};

    pub fn tcp_option(option: SocketOption) -> Option<c_int> {
        Some(match option {
            SocketOption::NoDelay => libc::TCP_NODELAY,
            SocketOption::Cork => libc::TCP_NOPUSH,
            SocketOption::KeepAliveIdle => libc::TCP_KEEPALIVE,
            SocketOption::KeepAliveInterval => libc::TCP_KEEPINTVL,
            SocketOption::KeepAliveCount => libc::TCP_KEEPCNT,
            SocketOption::MaximumSegment => libc::TCP_MAXSEG,
            _ => return None,
        })
    }
}

fn to_host_address(address: &SocketAddress) -> Result<(sockaddr_storage, libc::socklen_t), Errno> {
    // SAFETY: zeroes are a valid address structure.
    let mut storage: sockaddr_storage = unsafe { zeroed() };
    let size = match address {
        SocketAddress::Inet { address, port } => {
            // SAFETY: the storage is made to be any of the address structures.
            let inet = unsafe { &mut *(&raw mut storage).cast::<sockaddr_in>() };
            inet.sin_family = libc::AF_INET as _;
            inet.sin_port = port.to_be();
            inet.sin_addr.s_addr = u32::from_ne_bytes(*address);
            size_of::<sockaddr_in>()
        }
        SocketAddress::Inet6 {
            address,
            port,
            flow,
            scope,
        } => {
            // SAFETY: as above.
            let inet = unsafe { &mut *(&raw mut storage).cast::<sockaddr_in6>() };
            inet.sin6_family = libc::AF_INET6 as _;
            inet.sin6_port = port.to_be();
            inet.sin6_flowinfo = flow.to_be();
            inet.sin6_addr.s6_addr = *address;
            inet.sin6_scope_id = *scope;
            size_of::<sockaddr_in6>()
        }
        SocketAddress::Unix(path) => {
            // SAFETY: as above.
            let unix = unsafe { &mut *(&raw mut storage).cast::<sockaddr_un>() };
            unix.sun_family = libc::AF_UNIX as _;
            // One byte stays for the zero at the end.
            if path.len() >= unix.sun_path.len() {
                return Err(Errno::ENAMETOOLONG);
            }
            for (to, from) in unix.sun_path.iter_mut().zip(path) {
                *to = *from as _;
            }
            size_of::<sockaddr_un>()
        }
    };
    #[cfg(target_vendor = "apple")]
    {
        storage.ss_len = size as u8;
    }
    Ok((storage, size as libc::socklen_t))
}

fn from_host_address(storage: &sockaddr_storage) -> SocketAddress {
    match storage.ss_family as c_int {
        libc::AF_INET => {
            // SAFETY: the family says which structure it is.
            let inet = unsafe { &*(storage as *const sockaddr_storage).cast::<sockaddr_in>() };
            SocketAddress::Inet {
                address: inet.sin_addr.s_addr.to_ne_bytes(),
                port: u16::from_be(inet.sin_port),
            }
        }
        libc::AF_INET6 => {
            // SAFETY: as above.
            let inet = unsafe { &*(storage as *const sockaddr_storage).cast::<sockaddr_in6>() };
            SocketAddress::Inet6 {
                address: inet.sin6_addr.s6_addr,
                port: u16::from_be(inet.sin6_port),
                flow: u32::from_be(inet.sin6_flowinfo),
                scope: inet.sin6_scope_id,
            }
        }
        _ => SocketAddress::Unix(Vec::new()),
    }
}

pub fn network_interfaces() -> Vec<NetworkInterface> {
    let mut list = std::ptr::null_mut();
    // SAFETY: `list` receives a list that `freeifaddrs` frees below.
    if unsafe { libc::getifaddrs(&mut list) } != 0 {
        return vec![NetworkInterface::loopback()];
    }
    let mut interfaces: Vec<NetworkInterface> = Vec::new();
    let mut next = list;
    // SAFETY: a list of live entries that ends with null.
    while let Some(entry) = unsafe { next.as_ref() } {
        next = entry.ifa_next;
        // SAFETY: every entry has a zero-terminated name.
        let name = unsafe { std::ffi::CStr::from_ptr(entry.ifa_name) };
        let position = interfaces
            .iter()
            .position(|interface| interface.name == name.to_bytes())
            .unwrap_or_else(|| {
                let has = |flag: c_int| entry.ifa_flags as c_int & flag != 0;
                interfaces.push(NetworkInterface {
                    // SAFETY: a zero-terminated name.
                    index: unsafe { libc::if_nametoindex(name.as_ptr()) },
                    name: name.to_bytes().to_vec(),
                    up: has(libc::IFF_UP),
                    running: has(libc::IFF_RUNNING),
                    loopback: has(libc::IFF_LOOPBACK),
                    broadcast: has(libc::IFF_BROADCAST),
                    multicast: has(libc::IFF_MULTICAST),
                    point_to_point: has(libc::IFF_POINTOPOINT),
                    mtu: interface_mtu(name),
                    ..Default::default()
                });
                interfaces.len() - 1
            });
        read_interface_address(entry, &mut interfaces[position]);
    }
    // SAFETY: from `getifaddrs`, and not used any more.
    unsafe { libc::freeifaddrs(list) };
    interfaces
}

/// Adds what one entry of `getifaddrs` says to its interface.
fn read_interface_address(entry: &libc::ifaddrs, interface: &mut NetworkInterface) {
    // SAFETY: null or a live address of the size its family has.
    let Some(address) = (unsafe { entry.ifa_addr.as_ref() }) else {
        return;
    };
    match address.sa_family as c_int {
        libc::AF_INET => {
            // SAFETY: the family says so, for this address and those that go with it.
            let read = |at: *const sockaddr| {
                unsafe { copy_address::<sockaddr_in>(at) }
                    .map(|inet| inet.sin_addr.s_addr.to_ne_bytes())
            };
            let Some(address) = read(entry.ifa_addr) else {
                return;
            };
            #[cfg(target_os = "linux")]
            let broadcast = read(entry.ifa_ifu);
            #[cfg(not(target_os = "linux"))]
            let broadcast = read(entry.ifa_dstaddr);
            interface.addresses.push(InterfaceAddress {
                address: SocketAddress::Inet { address, port: 0 },
                prefix_bits: read(entry.ifa_netmask).map_or(0, |mask| count_ones(&mask)),
                broadcast: broadcast.filter(|_| interface.broadcast),
            });
        }
        libc::AF_INET6 => {
            // SAFETY: as above.
            let read = |at: *const sockaddr| {
                unsafe { copy_address::<sockaddr_in6>(at) }.map(|inet| inet.sin6_addr.s6_addr)
            };
            let Some(address) = read(entry.ifa_addr) else {
                return;
            };
            interface.addresses.push(InterfaceAddress {
                address: SocketAddress::Inet6 {
                    address,
                    port: 0,
                    flow: 0,
                    scope: 0,
                },
                prefix_bits: read(entry.ifa_netmask).map_or(0, |mask| count_ones(&mask)),
                broadcast: None,
            });
        }
        #[cfg(target_os = "linux")]
        libc::AF_PACKET => {
            // SAFETY: as above.
            let link = unsafe { &*entry.ifa_addr.cast::<libc::sockaddr_ll>() };
            if link.sll_halen == 6 {
                interface.hardware_address = link.sll_addr[..6].try_into().ok();
            }
        }
        #[cfg(target_vendor = "apple")]
        libc::AF_LINK => {
            // SAFETY: as above.
            let link = unsafe { &*entry.ifa_addr.cast::<libc::sockaddr_dl>() };
            // The address is behind the name.
            let start = link.sdl_nlen as usize;
            if let (6, Some(bytes)) = (link.sdl_alen, link.sdl_data.get(start..start + 6)) {
                let mut address = [0; 6];
                for (to, from) in address.iter_mut().zip(bytes) {
                    *to = *from as u8;
                }
                interface.hardware_address = Some(address);
            }
            // SAFETY: null, or an `if_data` for an entry of this family.
            if let Some(data) = unsafe { entry.ifa_data.cast::<libc::if_data>().as_ref() } {
                interface.mtu = data.ifi_mtu;
            }
        }
        _ => {}
    }
}

/// Darwin leaves the zeroes at the end of a netmask out, and says so in `sa_len`.
///
/// # Safety
/// `at` is null or an address that is, or on Darwin begins, a `T`: a C structure of integers.
unsafe fn copy_address<T>(at: *const sockaddr) -> Option<T> {
    // SAFETY: the caller's.
    let address = unsafe { at.as_ref() }?;
    #[cfg(target_vendor = "apple")]
    let size = (address.sa_len as usize).min(size_of::<T>());
    #[cfg(not(target_vendor = "apple"))]
    let size = size_of::<T>();
    let mut copy = MaybeUninit::<T>::zeroed();
    // SAFETY: the address is `size` bytes long and the copy has room for them.
    unsafe {
        std::ptr::copy_nonoverlapping(
            (&raw const *address).cast::<u8>(),
            copy.as_mut_ptr().cast(),
            size,
        );
        Some(copy.assume_init())
    }
}

fn count_ones(mask: &[u8]) -> u8 {
    mask.iter().map(|byte| byte.count_ones() as u8).sum()
}

/// Darwin's comes with the link's address instead.
fn interface_mtu(name: &std::ffi::CStr) -> u32 {
    const ETHERNET_MTU: u32 = 1500;
    let path = format!("/sys/class/net/{}/mtu", name.to_string_lossy());
    std::fs::read_to_string(path)
        .ok()
        .and_then(|text| text.trim().parse().ok())
        .unwrap_or(ETHERNET_MTU)
}

fn check(result: c_int) -> Result<c_int, Errno> {
    if result < 0 {
        Err(last_error())
    } else {
        Ok(result)
    }
}

fn last_error() -> Errno {
    translate(io::Error::last_os_error())
}

/// The numbers from EAGAIN on differ between Linux and the BSDs, except a few.
fn translate(error: io::Error) -> Errno {
    let Some(number) = error.raw_os_error() else {
        return Errno::EIO;
    };
    match number {
        // Also EWOULDBLOCK, which is the same everywhere.
        libc::EAGAIN => Errno::EAGAIN,
        libc::EDEADLK => Errno::EDEADLK,
        libc::ENAMETOOLONG => Errno::ENAMETOOLONG,
        libc::ELOOP => Errno::ELOOP,
        libc::ENOTSOCK => Errno::ENOTSOCK,
        libc::EDESTADDRREQ => Errno::EDESTADDRREQ,
        libc::EMSGSIZE => Errno::EMSGSIZE,
        libc::EPROTOTYPE => Errno::EPROTOTYPE,
        libc::ENOPROTOOPT => Errno::ENOPROTOOPT,
        libc::EPROTONOSUPPORT => Errno::EPROTONOSUPPORT,
        libc::ESOCKTNOSUPPORT => Errno::ESOCKTNOSUPPORT,
        libc::EOPNOTSUPP => Errno::EOPNOTSUPP,
        libc::EAFNOSUPPORT => Errno::EAFNOSUPPORT,
        libc::EADDRINUSE => Errno::EADDRINUSE,
        libc::EADDRNOTAVAIL => Errno::EADDRNOTAVAIL,
        libc::ENETDOWN => Errno::ENETDOWN,
        libc::ENETUNREACH => Errno::ENETUNREACH,
        libc::ECONNABORTED => Errno::ECONNABORTED,
        libc::ECONNRESET => Errno::ECONNRESET,
        libc::ENOBUFS => Errno::ENOBUFS,
        libc::EISCONN => Errno::EISCONN,
        libc::ENOTCONN => Errno::ENOTCONN,
        libc::ETIMEDOUT => Errno::ETIMEDOUT,
        libc::ECONNREFUSED => Errno::ECONNREFUSED,
        libc::EHOSTUNREACH => Errno::EHOSTUNREACH,
        libc::EALREADY => Errno::EALREADY,
        libc::EINPROGRESS => Errno::EINPROGRESS,
        number if number <= libc::ERANGE => Errno(number),
        _ => Errno::EIO,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const LOOPBACK: SocketAddress = SocketAddress::Inet {
        address: [127, 0, 0, 1],
        port: 0,
    };

    fn wait_for(socket: &dyn HostSocket, events: PollEvents) {
        for _ in 0..1000 {
            if socket.poll().intersects(events) {
                return;
            }
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        panic!("the socket never got ready");
    }

    #[test]
    fn a_stream_connects_and_carries_bytes_both_ways() {
        let listener = open(SocketFamily::Inet, SocketKind::Stream).unwrap();
        listener.bind(&LOOPBACK).unwrap();
        listener.listen(1).unwrap();
        assert_eq!(listener.accept().err(), Some(Errno::EAGAIN));
        let client = open(SocketFamily::Inet, SocketKind::Stream).unwrap();
        match client.connect(&listener.local_address().unwrap()) {
            Ok(()) | Err(Errno::EINPROGRESS) => {}
            Err(errno) => panic!("{errno:?}"),
        }
        wait_for(&*listener, PollEvents::IN);
        let (server, address) = listener.accept().unwrap();
        wait_for(&*client, PollEvents::OUT);
        assert_eq!(client.take_error(), None);
        assert_eq!(address, client.local_address().unwrap());

        let flags = ReceiveFlags::default();
        let mut buffer = [0; 8];
        assert_eq!(
            server.receive(&mut buffer, flags).err(),
            Some(Errno::EAGAIN)
        );
        assert_eq!(client.send(b"ping", None, SendFlags::default()).unwrap(), 4);
        wait_for(&*server, PollEvents::IN);
        assert_eq!(server.available(), Ok(4));
        let peek = ReceiveFlags {
            peek: true,
            ..flags
        };
        assert_eq!(server.receive(&mut buffer, peek).unwrap().count, 4);
        assert_eq!(server.receive(&mut buffer, flags).unwrap().count, 4);
        assert_eq!(&buffer[..4], b"ping");
        client.shutdown(false, true).unwrap();
        wait_for(&*server, PollEvents::IN);
        assert_eq!(server.receive(&mut buffer, flags).unwrap().count, 0);
    }

    #[test]
    fn a_refused_connection_leaves_its_error() {
        let bound = open(SocketFamily::Inet, SocketKind::Stream).unwrap();
        bound.bind(&LOOPBACK).unwrap();
        let client = open(SocketFamily::Inet, SocketKind::Stream).unwrap();
        // Bound but not listening, so nobody else takes the port in between.
        let error = match client.connect(&bound.local_address().unwrap()) {
            Err(Errno::EINPROGRESS) => {
                wait_for(&*client, PollEvents::OUT | PollEvents::ERR);
                client.take_error()
            }
            other => other.err(),
        };
        assert_eq!(error, Some(Errno::ECONNREFUSED));
    }

    #[test]
    fn a_cut_datagram_is_known_to_be_longer() {
        let receiver = open(SocketFamily::Inet, SocketKind::Datagram).unwrap();
        receiver.bind(&LOOPBACK).unwrap();
        let sender = open(SocketFamily::Inet, SocketKind::Datagram).unwrap();
        sender.bind(&LOOPBACK).unwrap();
        let to = receiver.local_address().unwrap();
        sender
            .send(b"datagram", Some(&to), SendFlags::default())
            .unwrap();
        wait_for(&*receiver, PollEvents::IN);
        let mut buffer = [0; 4];
        let received = receiver
            .receive(&mut buffer, ReceiveFlags::default())
            .unwrap();
        assert_eq!((received.count, &buffer), (4, b"data"));
        assert!(received.length > 4);
        assert_eq!(received.address, Some(sender.local_address().unwrap()));
    }

    #[test]
    fn options_come_back_as_they_were_set() {
        let socket = open(SocketFamily::Inet, SocketKind::Stream).unwrap();
        for (option, value) in [
            (SocketOption::ReuseAddress, 1),
            (SocketOption::KeepAlive, 1),
            (SocketOption::NoDelay, 1),
            (SocketOption::Linger, 5),
            (SocketOption::Linger, -1),
            (SocketOption::KeepAliveIdle, 77),
            (SocketOption::TimeToLive, 33),
        ] {
            socket.set_option(option, value).unwrap();
            assert_eq!(socket.option(option), Ok(value), "{option:?}");
        }
    }

    #[test]
    fn the_loopback_interface_has_its_address() {
        let interfaces = network_interfaces();
        let loopback = interfaces.iter().find(|interface| interface.loopback);
        let loopback = loopback.expect("there is a loopback interface");
        assert!(loopback.index > 0 && loopback.mtu > 0);
        assert!(loopback.addresses.iter().any(|entry| {
            entry.address == LOOPBACK && entry.prefix_bits == 8 && entry.broadcast.is_none()
        }));
    }
}
