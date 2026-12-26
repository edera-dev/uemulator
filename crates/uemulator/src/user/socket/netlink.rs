//! NETLINK_ROUTE as far as `getifaddrs` and `ip addr` go: the interfaces and their addresses, read
//! only.

use alloc::collections::VecDeque;

use super::{AF_INET, AF_INET6, AF_UNSPEC};
#[cfg(freestanding)]
use crate::prelude::*;
use crate::sync::Mutex;
use crate::user::errno::Errno;
use crate::user::host::PollEvents;
use crate::user::network::{NetworkInterface, SocketAddress};

const HEADER_BYTES: usize = 16;
const LINK_BYTES: usize = 16;
const ADDRESS_BYTES: usize = 8;
const ATTRIBUTE_BYTES: usize = 4;
const ALIGNMENT: usize = 4;
/// Replies are cut into datagrams of about this size; readers have page-sized buffers.
const REPLY_BYTES: usize = 3072;
/// More than this unread and requests are refused, as with a full receive buffer.
const MAX_REPLIES: usize = 512;

const NLMSG_ERROR: u16 = 2;
const NLMSG_DONE: u16 = 3;
/// Message types below this are the protocol's own and need no answer.
const NLMSG_MIN_TYPE: u16 = 16;
const RTM_NEWLINK: u16 = 16;
const RTM_GETLINK: u16 = 18;
const RTM_NEWADDR: u16 = 20;
const RTM_GETADDR: u16 = 22;
/// The low bits of a route message's type: new, delete, get, set.
const RTM_KIND: u16 = 3;
const RTM_KIND_GET: u16 = 2;

const NLM_F_REQUEST: u16 = 1;
const NLM_F_MULTI: u16 = 2;
const NLM_F_ACK: u16 = 4;
const NLM_F_DUMP: u16 = 0x300;

const IFLA_ADDRESS: u16 = 1;
const IFLA_BROADCAST: u16 = 2;
const IFLA_IFNAME: u16 = 3;
const IFLA_MTU: u16 = 4;
const IFLA_OPERSTATE: u16 = 16;
const IFA_ADDRESS: u16 = 1;
const IFA_LOCAL: u16 = 2;
const IFA_LABEL: u16 = 3;
const IFA_BROADCAST: u16 = 4;

const OPERSTATE_UNKNOWN: u8 = 0;
const OPERSTATE_DOWN: u8 = 2;
const OPERSTATE_UP: u8 = 6;
const IFA_F_PERMANENT: u8 = 0x80;
const SCOPE_GLOBAL: u8 = 0;
const SCOPE_LINK: u8 = 253;
const SCOPE_HOST: u8 = 254;

pub(crate) const ARPHRD_ETHER: u16 = 1;
pub(crate) const ARPHRD_LOOPBACK: u16 = 772;
const ARPHRD_NONE: u16 = 0xfffe;

const IFF_UP: u32 = 0x1;
const IFF_BROADCAST: u32 = 0x2;
const IFF_LOOPBACK: u32 = 0x8;
const IFF_POINTOPOINT: u32 = 0x10;
const IFF_RUNNING: u32 = 0x40;
const IFF_MULTICAST: u32 = 0x1000;
const IFF_LOWER_UP: u32 = 0x10000;

/// The IFF_* flags; the ones above 16 bits do not fit an `ifreq`.
pub(crate) fn interface_flags(interface: &NetworkInterface) -> u32 {
    [
        (interface.up, IFF_UP),
        (interface.broadcast, IFF_BROADCAST),
        (interface.loopback, IFF_LOOPBACK),
        (interface.point_to_point, IFF_POINTOPOINT),
        (interface.running, IFF_RUNNING | IFF_LOWER_UP),
        (interface.multicast, IFF_MULTICAST),
    ]
    .iter()
    .filter(|(set, _)| *set)
    .fold(0, |flags, (_, flag)| flags | flag)
}

/// The ARPHRD_* number.
pub(crate) fn hardware_type(interface: &NetworkInterface) -> u16 {
    match interface.hardware_address {
        _ if interface.loopback => ARPHRD_LOOPBACK,
        Some(_) => ARPHRD_ETHER,
        None => ARPHRD_NONE,
    }
}

pub(crate) struct Netlink {
    state: Mutex<State>,
}

#[derive(Default)]
struct State {
    /// The socket's address, 0 until it is bound or used.
    port: u32,
    replies: VecDeque<Vec<u8>>,
}

struct Request<'a> {
    kind: u16,
    flags: u16,
    sequence: u32,
    /// The whole message, for an error to quote.
    message: &'a [u8],
    body: &'a [u8],
}

impl Netlink {
    pub fn new() -> Self {
        Netlink {
            state: Mutex::default(),
        }
    }

    pub fn port(&self) -> u32 {
        self.state.lock().unwrap().port
    }

    pub fn bind(&self, port: u32) {
        self.state.lock().unwrap().port = port;
    }

    pub fn poll(&self) -> PollEvents {
        if self.state.lock().unwrap().replies.is_empty() {
            PollEvents::OUT
        } else {
            PollEvents::IN | PollEvents::OUT
        }
    }

    pub fn available(&self) -> usize {
        self.state
            .lock()
            .unwrap()
            .replies
            .front()
            .map_or(0, Vec::len)
    }

    /// The count and the datagram's whole length.
    pub fn receive(&self, buffer: &mut [u8], peek: bool) -> Result<(usize, usize), Errno> {
        let mut state = self.state.lock().unwrap();
        let reply = state.replies.front().ok_or(Errno::EAGAIN)?;
        let count = reply.len().min(buffer.len());
        buffer[..count].copy_from_slice(&reply[..count]);
        let length = reply.len();
        if !peek {
            state.replies.pop_front();
        }
        Ok((count, length))
    }

    /// Answers the requests in `bytes`.
    pub fn send(&self, bytes: &[u8], interfaces: &[NetworkInterface]) -> Result<usize, Errno> {
        let mut state = self.state.lock().unwrap();
        let mut rest = bytes;
        while rest.len() >= HEADER_BYTES {
            let length = u32_at(rest, 0) as usize;
            if length < HEADER_BYTES || length > rest.len() {
                break;
            }
            if state.replies.len() >= MAX_REPLIES {
                return Err(Errno::ENOBUFS);
            }
            let request = Request {
                kind: u16_at(rest, 4),
                flags: u16_at(rest, 6),
                sequence: u32_at(rest, 8),
                message: &rest[..length],
                body: &rest[HEADER_BYTES..length],
            };
            let port = state.port;
            state.replies.extend(answer(&request, port, interfaces));
            rest = &rest[length.next_multiple_of(ALIGNMENT).min(rest.len())..];
        }
        Ok(bytes.len())
    }
}

fn answer(request: &Request, port: u32, interfaces: &[NetworkInterface]) -> Vec<Vec<u8>> {
    if request.flags & NLM_F_REQUEST == 0 || request.kind < NLMSG_MIN_TYPE {
        return Vec::new();
    }
    let is_dump = request.flags & NLM_F_DUMP == NLM_F_DUMP;
    let messages = match request.kind {
        RTM_GETLINK if is_dump => Ok(interfaces
            .iter()
            .map(|interface| (RTM_NEWLINK, link_message(interface)))
            .collect()),
        RTM_GETLINK => find_link(request.body, interfaces)
            .map(|interface| vec![(RTM_NEWLINK, link_message(interface))]),
        RTM_GETADDR if is_dump => Ok(address_messages(request.body, interfaces)),
        // Changing the host's network is not on offer, nor is seeing its routes and neighbours.
        kind if kind & RTM_KIND != RTM_KIND_GET => Err(Errno::EPERM),
        _ => Err(Errno::EOPNOTSUPP),
    };
    let flags = if is_dump { NLM_F_MULTI } else { 0 };
    let mut replies = Vec::new();
    let mut reply = Vec::new();
    match messages {
        Err(errno) => push_error(&mut reply, request, port, errno.0),
        Ok(messages) => {
            for (kind, body) in messages {
                if reply.len() + HEADER_BYTES + body.len() > REPLY_BYTES {
                    replies.push(core::mem::take(&mut reply));
                }
                push_message(&mut reply, kind, flags, request.sequence, port, &body);
            }
            if is_dump {
                let status = 0i32.to_le_bytes();
                push_message(
                    &mut reply,
                    NLMSG_DONE,
                    flags,
                    request.sequence,
                    port,
                    &status,
                );
            } else if request.flags & NLM_F_ACK != 0 {
                push_error(&mut reply, request, port, 0);
            }
        }
    }
    replies.push(reply);
    replies.retain(|reply| !reply.is_empty());
    replies
}

/// `errno` 0 is an acknowledgement.
fn push_error(reply: &mut Vec<u8>, request: &Request, port: u32, errno: i32) {
    let mut body = (-errno).to_le_bytes().to_vec();
    body.extend_from_slice(&request.message[..HEADER_BYTES]);
    if errno != 0 {
        body.extend_from_slice(request.body);
    }
    push_message(reply, NLMSG_ERROR, 0, request.sequence, port, &body);
}

fn push_message(reply: &mut Vec<u8>, kind: u16, flags: u16, sequence: u32, port: u32, body: &[u8]) {
    reply.extend_from_slice(&((HEADER_BYTES + body.len()) as u32).to_le_bytes());
    reply.extend_from_slice(&kind.to_le_bytes());
    reply.extend_from_slice(&flags.to_le_bytes());
    reply.extend_from_slice(&sequence.to_le_bytes());
    reply.extend_from_slice(&port.to_le_bytes());
    reply.extend_from_slice(body);
    reply.resize(reply.len().next_multiple_of(ALIGNMENT), 0);
}

fn push_attribute(message: &mut Vec<u8>, kind: u16, value: &[u8]) {
    message.extend_from_slice(&((ATTRIBUTE_BYTES + value.len()) as u16).to_le_bytes());
    message.extend_from_slice(&kind.to_le_bytes());
    message.extend_from_slice(value);
    message.resize(message.len().next_multiple_of(ALIGNMENT), 0);
}

fn zero_terminated(name: &[u8]) -> Vec<u8> {
    [name, b"\0"].concat()
}

/// `struct ifinfomsg` and its attributes.
fn link_message(interface: &NetworkInterface) -> Vec<u8> {
    let mut message = vec![0; LINK_BYTES];
    message[2..4].copy_from_slice(&hardware_type(interface).to_le_bytes());
    message[4..8].copy_from_slice(&interface.index.to_le_bytes());
    message[8..12].copy_from_slice(&interface_flags(interface).to_le_bytes());
    push_attribute(&mut message, IFLA_IFNAME, &zero_terminated(&interface.name));
    push_attribute(&mut message, IFLA_MTU, &interface.mtu.to_le_bytes());
    let state = match interface {
        _ if interface.loopback => OPERSTATE_UNKNOWN,
        _ if interface.up && interface.running => OPERSTATE_UP,
        _ => OPERSTATE_DOWN,
    };
    push_attribute(&mut message, IFLA_OPERSTATE, &[state]);
    if let Some(address) = interface.hardware_address {
        let broadcast = if interface.loopback {
            [0; 6]
        } else {
            [0xff; 6]
        };
        push_attribute(&mut message, IFLA_ADDRESS, &address);
        push_attribute(&mut message, IFLA_BROADCAST, &broadcast);
    }
    message
}

/// The one link a request without NLM_F_DUMP names, by index or by name.
fn find_link<'a>(
    body: &[u8],
    interfaces: &'a [NetworkInterface],
) -> Result<&'a NetworkInterface, Errno> {
    if body.len() < LINK_BYTES {
        return Err(Errno::EINVAL);
    }
    let index = u32_at(body, 4);
    let mut name = None;
    let mut attributes = &body[LINK_BYTES..];
    while attributes.len() >= ATTRIBUTE_BYTES {
        let length = u16_at(attributes, 0) as usize;
        if length < ATTRIBUTE_BYTES || length > attributes.len() {
            break;
        }
        if u16_at(attributes, 2) == IFLA_IFNAME {
            let value = &attributes[ATTRIBUTE_BYTES..length];
            name = value.split(|&byte| byte == 0).next();
        }
        attributes = &attributes[length.next_multiple_of(ALIGNMENT).min(attributes.len())..];
    }
    if index == 0 && name.is_none() {
        return Err(Errno::EINVAL);
    }
    interfaces
        .iter()
        .find(|interface| match index {
            0 => name == Some(&interface.name),
            _ => interface.index == index,
        })
        .ok_or(Errno::ENODEV)
}

/// A `struct ifaddrmsg` with attributes for every address of the family asked for.
fn address_messages(body: &[u8], interfaces: &[NetworkInterface]) -> Vec<(u16, Vec<u8>)> {
    let wanted = body.first().map_or(AF_UNSPEC, |&family| family as u16);
    let mut messages = Vec::new();
    for interface in interfaces {
        for entry in &interface.addresses {
            let (family, bytes, scope) = match &entry.address {
                SocketAddress::Inet { address, .. } => {
                    let scope = if address[0] == 127 {
                        SCOPE_HOST
                    } else {
                        SCOPE_GLOBAL
                    };
                    (AF_INET, address.to_vec(), scope)
                }
                SocketAddress::Inet6 { address, .. } => {
                    let scope = match address {
                        [0xfe, second, ..] if second & 0xc0 == 0x80 => SCOPE_LINK,
                        [start @ .., 1] if start.iter().all(|&byte| byte == 0) => SCOPE_HOST,
                        _ => SCOPE_GLOBAL,
                    };
                    (AF_INET6, address.to_vec(), scope)
                }
                SocketAddress::Unix(_) => continue,
            };
            if wanted != AF_UNSPEC && wanted != family {
                continue;
            }
            let mut message = vec![0; ADDRESS_BYTES];
            message[..4].copy_from_slice(&[
                family as u8,
                entry.prefix_bits,
                IFA_F_PERMANENT,
                scope,
            ]);
            message[4..].copy_from_slice(&interface.index.to_le_bytes());
            push_attribute(&mut message, IFA_ADDRESS, &bytes);
            if family == AF_INET {
                push_attribute(&mut message, IFA_LOCAL, &bytes);
                push_attribute(&mut message, IFA_LABEL, &zero_terminated(&interface.name));
                if let Some(broadcast) = entry.broadcast {
                    push_attribute(&mut message, IFA_BROADCAST, &broadcast);
                }
            }
            messages.push((RTM_NEWADDR, message));
        }
    }
    messages
}

fn u16_at(bytes: &[u8], at: usize) -> u16 {
    u16::from_le_bytes([bytes[at], bytes[at + 1]])
}

fn u32_at(bytes: &[u8], at: usize) -> u32 {
    u32::from_le_bytes([bytes[at], bytes[at + 1], bytes[at + 2], bytes[at + 3]])
}
