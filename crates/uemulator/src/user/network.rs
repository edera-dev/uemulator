//! Host sockets as a user-mode program's kernel sees them: addresses, options and errors in terms
//! that no host's numbers leak into. An implementation translates to its own at the edge.

use super::errno::Errno;
use super::host::{HostToken, PollEvents};
#[cfg(freestanding)]
use crate::prelude::*;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SocketFamily {
    Inet,
    Inet6,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum SocketKind {
    Stream,
    Datagram,
    /// Only the host's Unix sockets have it.
    SequencedPacket,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SocketAddress {
    Inet {
        address: [u8; 4],
        port: u16,
    },
    Inet6 {
        address: [u8; 16],
        port: u16,
        flow: u32,
        /// The interface index of a link-local address.
        scope: u32,
    },
    /// A path on the host, as `UserHost::open` takes it; empty for a socket without a name.
    Unix(Vec<u8>),
}

/// What can be set on a host socket. Values are the ones Linux's programs use: booleans are 0 and
/// 1, times are in the unit of the Linux option.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum SocketOption {
    ReuseAddress,
    ReusePort,
    Broadcast,
    KeepAlive,
    OutOfBandInline,
    /// Seconds `close` lingers, or -1 for not at all.
    Linger,
    /// Set in bytes; read back as Linux reports it, which is twice that.
    SendBuffer,
    ReceiveBuffer,
    ReceiveLowWater,
    NoDelay,
    Cork,
    QuickAck,
    /// Seconds.
    KeepAliveIdle,
    /// Seconds.
    KeepAliveInterval,
    KeepAliveCount,
    /// Milliseconds.
    UserTimeout,
    MaximumSegment,
    /// Seconds.
    DeferAccept,
    TypeOfService,
    TimeToLive,
    MulticastTimeToLive,
    MulticastLoop,
    Ipv6Only,
    Ipv6TrafficClass,
    Ipv6HopLimit,
    Ipv6MulticastHopLimit,
    Ipv6MulticastLoop,
}

#[derive(Debug, Clone, Copy, Default)]
pub struct SendFlags {
    pub out_of_band: bool,
    /// More follows, so a partial segment may wait for it.
    pub more: bool,
}

#[derive(Debug, Clone, Copy, Default)]
pub struct ReceiveFlags {
    /// Leave it in the queue.
    pub peek: bool,
    pub out_of_band: bool,
}

#[derive(Debug, Clone, Default)]
pub struct Received {
    /// Bytes put in the buffer.
    pub count: usize,
    /// The datagram's whole length, at least `count`. A host that cannot tell says `count + 1`
    /// when it was cut.
    pub length: usize,
    /// The sender; `None` for streams.
    pub address: Option<SocketAddress>,
}

/// A socket of the host's. As with `HostFile`, no method blocks: what would returns EAGAIN and
/// `token` has what to wait for. Writing to a closed connection is EPIPE, never a host signal.
pub trait HostSocket: Send + Sync {
    fn bind(&self, address: &SocketAddress) -> Result<(), Errno>;
    fn listen(&self, backlog: u32) -> Result<(), Errno>;
    fn accept(&self) -> Result<(Box<dyn HostSocket>, SocketAddress), Errno>;
    /// EINPROGRESS when it is not over yet: `poll` says OUT, ERR or HUP when it is, and
    /// `take_error` how it went. After a failure it can be called again.
    fn connect(&self, address: &SocketAddress) -> Result<(), Errno>;
    /// Forgets a datagram socket's peer (`connect` to AF_UNSPEC).
    fn disconnect(&self) -> Result<(), Errno>;
    fn local_address(&self) -> Result<SocketAddress, Errno>;
    fn peer_address(&self) -> Result<SocketAddress, Errno>;
    fn shutdown(&self, receiving: bool, sending: bool) -> Result<(), Errno>;
    fn send(
        &self,
        bytes: &[u8],
        to: Option<&SocketAddress>,
        flags: SendFlags,
    ) -> Result<usize, Errno>;
    fn receive(&self, buffer: &mut [u8], flags: ReceiveFlags) -> Result<Received, Errno>;
    /// Bytes that can be read now, or the length of the next datagram.
    fn available(&self) -> Result<usize, Errno>;
    /// Bytes sent that the peer has not acknowledged.
    fn unsent(&self) -> Result<usize, Errno> {
        Err(Errno::EINVAL)
    }
    /// ENOPROTOOPT for what the host does not have.
    fn option(&self, option: SocketOption) -> Result<i32, Errno>;
    fn set_option(&self, option: SocketOption, value: i32) -> Result<(), Errno>;
    /// The pending error, which this clears (SO_ERROR).
    fn take_error(&self) -> Option<Errno>;
    fn poll(&self) -> PollEvents;
    fn token(&self) -> Option<HostToken>;
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct InterfaceAddress {
    /// `Inet` or `Inet6`; the port means nothing.
    pub address: SocketAddress,
    pub prefix_bits: u8,
    pub broadcast: Option<[u8; 4]>,
}

#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct NetworkInterface {
    pub index: u32,
    /// At most 15 bytes.
    pub name: Vec<u8>,
    pub up: bool,
    pub running: bool,
    pub loopback: bool,
    pub broadcast: bool,
    pub multicast: bool,
    pub point_to_point: bool,
    pub mtu: u32,
    pub hardware_address: Option<[u8; 6]>,
    pub addresses: Vec<InterfaceAddress>,
}

const LOOPBACK_MTU: u32 = 65536;
const LOOPBACK_PREFIX_BITS: u8 = 8;

impl NetworkInterface {
    /// `lo` with 127.0.0.1, the only interface where a host reports none.
    pub fn loopback() -> Self {
        NetworkInterface {
            index: 1,
            name: b"lo".to_vec(),
            up: true,
            running: true,
            loopback: true,
            mtu: LOOPBACK_MTU,
            hardware_address: Some([0; 6]),
            addresses: vec![InterfaceAddress {
                address: SocketAddress::Inet {
                    address: [127, 0, 0, 1],
                    port: 0,
                },
                prefix_bits: LOOPBACK_PREFIX_BITS,
                broadcast: None,
            }],
            ..Default::default()
        }
    }
}
