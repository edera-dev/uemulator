//! A network in memory for tests: one address, 127.0.0.1, that every socket of a `MemoryHost` and
//! its clones is on. Connecting always takes a second look, as on a real host.

use std::collections::{BTreeMap, VecDeque};
use std::sync::{Arc, Mutex, Weak};

use super::errno::Errno;
use super::host::{HostToken, PollEvents};
use super::network::{
    HostSocket, ReceiveFlags, Received, SendFlags, SocketAddress, SocketKind, SocketOption,
};

/// Unread bytes a stream takes, few enough for tests to fill.
pub(crate) const STREAM_CAPACITY: usize = 10_000;
const FIRST_FREE_PORT: u16 = 40_000;

#[derive(Clone, Default)]
pub(crate) struct MemoryNetwork(Arc<Mutex<Ports>>);

#[derive(Default)]
struct Ports {
    bound: BTreeMap<(SocketKind, u16), Weak<Mutex<State>>>,
    given_out: u16,
}

#[derive(Default)]
struct State {
    port: u16,
    peer: Option<Weak<Mutex<State>>>,
    peer_port: u16,
    is_listening: bool,
    waiting: VecDeque<Arc<Mutex<State>>>,
    bytes: VecDeque<u8>,
    datagrams: VecDeque<(u16, Vec<u8>)>,
    has_ended: bool,
    error: Option<Errno>,
    options: BTreeMap<SocketOption, i32>,
}

struct MemorySocket {
    kind: SocketKind,
    network: MemoryNetwork,
    state: Arc<Mutex<State>>,
}

fn loopback(port: u16) -> SocketAddress {
    SocketAddress::Inet {
        address: [127, 0, 0, 1],
        port,
    }
}

fn port_of(address: &SocketAddress) -> u16 {
    match address {
        SocketAddress::Inet { port, .. } | SocketAddress::Inet6 { port, .. } => *port,
        SocketAddress::Unix(_) => 0,
    }
}

impl MemoryNetwork {
    pub fn open(&self, kind: SocketKind) -> Box<dyn HostSocket> {
        Box::new(MemorySocket {
            kind,
            network: self.clone(),
            state: Arc::default(),
        })
    }

    fn find(&self, kind: SocketKind, port: u16) -> Option<Arc<Mutex<State>>> {
        self.0.lock().unwrap().bound.get(&(kind, port))?.upgrade()
    }
}

impl MemorySocket {
    fn give_port(&self, wanted: u16) -> Result<(), Errno> {
        let mut ports = self.network.0.lock().unwrap();
        let port = match wanted {
            0 => {
                ports.given_out += 1;
                FIRST_FREE_PORT + ports.given_out
            }
            port => port,
        };
        let entry = ports.bound.entry((self.kind, port)).or_default();
        if entry.strong_count() > 0 {
            return Err(Errno::EADDRINUSE);
        }
        *entry = Arc::downgrade(&self.state);
        self.state.lock().unwrap().port = port;
        Ok(())
    }

    fn own_port(&self) -> u16 {
        if self.state.lock().unwrap().port == 0 {
            self.give_port(0).unwrap();
        }
        self.state.lock().unwrap().port
    }

    fn peer(&self) -> Option<Arc<Mutex<State>>> {
        self.state.lock().unwrap().peer.as_ref()?.upgrade()
    }
}

impl HostSocket for MemorySocket {
    fn bind(&self, address: &SocketAddress) -> Result<(), Errno> {
        if self.state.lock().unwrap().port != 0 {
            return Err(Errno::EINVAL);
        }
        self.give_port(port_of(address))
    }

    fn listen(&self, _backlog: u32) -> Result<(), Errno> {
        self.own_port();
        self.state.lock().unwrap().is_listening = true;
        Ok(())
    }

    fn accept(&self) -> Result<(Box<dyn HostSocket>, SocketAddress), Errno> {
        let accepted = self.state.lock().unwrap().waiting.pop_front();
        let accepted = accepted.ok_or(Errno::EAGAIN)?;
        let port = accepted.lock().unwrap().peer_port;
        let socket = MemorySocket {
            kind: self.kind,
            network: self.network.clone(),
            state: accepted,
        };
        Ok((Box::new(socket), loopback(port)))
    }

    fn connect(&self, address: &SocketAddress) -> Result<(), Errno> {
        let own_port = self.own_port();
        let port = port_of(address);
        let target = self.network.find(self.kind, port);
        if self.kind == SocketKind::Datagram {
            let mut state = self.state.lock().unwrap();
            state.peer = target.map(|target| Arc::downgrade(&target));
            state.peer_port = port;
            return Ok(());
        }
        let listener = target.filter(|target| target.lock().unwrap().is_listening);
        let mut state = self.state.lock().unwrap();
        match listener {
            None => state.error = Some(Errno::ECONNREFUSED),
            Some(listener) => {
                let accepted = Arc::new(Mutex::new(State {
                    port,
                    peer: Some(Arc::downgrade(&self.state)),
                    peer_port: own_port,
                    ..Default::default()
                }));
                state.peer = Some(Arc::downgrade(&accepted));
                state.peer_port = port;
                listener.lock().unwrap().waiting.push_back(accepted);
            }
        }
        Err(Errno::EINPROGRESS)
    }

    fn disconnect(&self) -> Result<(), Errno> {
        let mut state = self.state.lock().unwrap();
        state.peer = None;
        state.peer_port = 0;
        Ok(())
    }

    fn local_address(&self) -> Result<SocketAddress, Errno> {
        Ok(loopback(self.state.lock().unwrap().port))
    }

    fn peer_address(&self) -> Result<SocketAddress, Errno> {
        match self.state.lock().unwrap().peer_port {
            0 => Err(Errno::ENOTCONN),
            port => Ok(loopback(port)),
        }
    }

    fn shutdown(&self, _receiving: bool, sending: bool) -> Result<(), Errno> {
        let peer = self.peer().ok_or(Errno::ENOTCONN)?;
        peer.lock().unwrap().has_ended |= sending;
        Ok(())
    }

    fn send(
        &self,
        bytes: &[u8],
        to: Option<&SocketAddress>,
        _flags: SendFlags,
    ) -> Result<usize, Errno> {
        if self.kind == SocketKind::Datagram {
            let own_port = self.own_port();
            let target = match to {
                Some(address) => self.network.find(self.kind, port_of(address)),
                None if self.state.lock().unwrap().peer_port == 0 => {
                    return Err(Errno::EDESTADDRREQ);
                }
                None => self.peer(),
            };
            if let Some(target) = target {
                let mut target = target.lock().unwrap();
                target.datagrams.push_back((own_port, bytes.to_vec()));
            }
            return Ok(bytes.len());
        }
        let peer = self.peer().ok_or(Errno::EPIPE)?;
        let mut peer = peer.lock().unwrap();
        let count = bytes.len().min(STREAM_CAPACITY - peer.bytes.len());
        if count == 0 && !bytes.is_empty() {
            return Err(Errno::EAGAIN);
        }
        peer.bytes.extend(&bytes[..count]);
        Ok(count)
    }

    fn receive(&self, buffer: &mut [u8], flags: ReceiveFlags) -> Result<Received, Errno> {
        let has_peer = self.peer().is_some();
        let mut state = self.state.lock().unwrap();
        if self.kind == SocketKind::Datagram {
            let (port, bytes) = state.datagrams.front().ok_or(Errno::EAGAIN)?;
            let count = bytes.len().min(buffer.len());
            buffer[..count].copy_from_slice(&bytes[..count]);
            let received = Received {
                count,
                length: bytes.len(),
                address: Some(loopback(*port)),
            };
            if !flags.peek {
                state.datagrams.pop_front();
            }
            return Ok(received);
        }
        if state.bytes.is_empty() && has_peer && !state.has_ended {
            return Err(Errno::EAGAIN);
        }
        let count = state.bytes.len().min(buffer.len());
        for (to, from) in buffer.iter_mut().zip(&state.bytes) {
            *to = *from;
        }
        if !flags.peek {
            state.bytes.drain(..count);
        }
        Ok(Received {
            count,
            length: count,
            address: None,
        })
    }

    fn available(&self) -> Result<usize, Errno> {
        Ok(self.state.lock().unwrap().bytes.len())
    }

    fn option(&self, option: SocketOption) -> Result<i32, Errno> {
        let state = self.state.lock().unwrap();
        state
            .options
            .get(&option)
            .copied()
            .ok_or(Errno::ENOPROTOOPT)
    }

    fn set_option(&self, option: SocketOption, value: i32) -> Result<(), Errno> {
        self.state.lock().unwrap().options.insert(option, value);
        Ok(())
    }

    fn take_error(&self) -> Option<Errno> {
        self.state.lock().unwrap().error.take()
    }

    fn poll(&self) -> PollEvents {
        let peer = self.peer();
        let has_room =
            |peer: &Arc<Mutex<State>>| peer.lock().unwrap().bytes.len() < STREAM_CAPACITY;
        let can_send = self.kind == SocketKind::Datagram || peer.as_ref().is_some_and(has_room);
        let state = self.state.lock().unwrap();
        let mut events = PollEvents::default();
        if !state.bytes.is_empty()
            || !state.datagrams.is_empty()
            || !state.waiting.is_empty()
            || state.has_ended
        {
            events = events | PollEvents::IN;
        }
        if can_send {
            events = events | PollEvents::OUT;
        }
        if state.error.is_some() {
            events = events | PollEvents::ERR;
        }
        if peer.is_none() && state.peer_port != 0 {
            events = events | PollEvents::HUP;
        }
        events
    }

    fn token(&self) -> Option<HostToken> {
        None
    }
}
