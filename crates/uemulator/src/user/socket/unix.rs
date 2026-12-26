//! Unix sockets between the program's own processes.

use alloc::collections::VecDeque;

use super::{Credentials, close_files};
#[cfg(freestanding)]
use crate::prelude::*;
use crate::sync::{Arc, Mutex, Weak};
use crate::user::errno::Errno;
use crate::user::file::{FileObject, OpenFile};
use crate::user::host::{Metadata, PollEvents};
use crate::user::network::SocketKind;
use crate::user::wait_queue::WaitQueue;

/// Linux's default SO_SNDBUF. A queue this long takes no more, so with a last message of the same
/// size it can reach twice that.
pub(crate) const BUFFER_BYTES: usize = 212_992;
/// What Linux keeps of the send buffer for itself.
const MESSAGE_OVERHEAD: usize = 32;
pub(crate) const MAX_MESSAGE: usize = BUFFER_BYTES - MESSAGE_OVERHEAD;
/// `net.unix.max_dgram_qlen` as distributions set it.
const MAX_QUEUED_MESSAGES: usize = 512;
/// Stream data goes behind the last segment up to this size, so that a segment gets freed.
const MAX_SEGMENT: usize = 64 << 10;

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum UnixName {
    /// As the program gave it, relative or not.
    Path(Vec<u8>),
    Abstract(Vec<u8>),
}

/// What a bound socket is found by.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum UnixKey {
    /// Device and inode of the socket's file, so that links to it and new names of it work.
    File(u64, u64),
    /// The absolute path, where the host has no inode numbers.
    Path(Vec<u8>),
    /// Each kind of socket has its own.
    Abstract(SocketKind, Vec<u8>),
}

/// Data with the sender it came from. A stream's neighbours from one sender are one segment.
struct Segment {
    data: Vec<u8>,
    /// Bytes of `data` already read.
    start: usize,
    sender: Option<UnixName>,
    credentials: Credentials,
    files: Vec<Arc<OpenFile>>,
}

enum Phase {
    Unconnected,
    Listening {
        backlog: usize,
        /// The accepting ends of connections nobody has accepted yet.
        pending: VecDeque<Arc<Endpoint>>,
    },
    Connected,
}

struct State {
    phase: Phase,
    name: Option<UnixName>,
    credentials: Credentials,
    /// Weak because each end has one of the other. For a datagram socket, whom `connect` chose.
    peer: Option<Weak<Endpoint>>,
    peer_name: Option<UnixName>,
    peer_credentials: Option<Credentials>,
    queue: VecDeque<Segment>,
    /// Unread bytes in `queue`.
    queued: usize,
    receiving_shut: bool,
    sending_shut: bool,
    error: Option<Errno>,
    /// `SO_PASSCRED`.
    passes_credentials: bool,
}

pub(crate) struct Endpoint {
    kind: SocketKind,
    state: Mutex<State>,
    pub(super) queue: WaitQueue,
}

#[derive(Default)]
pub(crate) struct UnixReceived {
    pub count: usize,
    /// The message's whole length, or `count` for a stream.
    pub length: usize,
    pub sender: Option<UnixName>,
    /// If the receiver asked for them.
    pub credentials: Option<Credentials>,
    pub files: Vec<Arc<OpenFile>>,
}

impl Endpoint {
    pub fn new(kind: SocketKind, credentials: Credentials) -> Arc<Endpoint> {
        Arc::new(Endpoint {
            kind,
            state: Mutex::new(State {
                phase: Phase::Unconnected,
                name: None,
                credentials,
                peer: None,
                peer_name: None,
                peer_credentials: None,
                queue: VecDeque::new(),
                queued: 0,
                receiving_shut: false,
                sending_shut: false,
                error: None,
                passes_credentials: false,
            }),
            queue: WaitQueue::default(),
        })
    }

    pub fn pair(kind: SocketKind, credentials: Credentials) -> (Arc<Endpoint>, Arc<Endpoint>) {
        let one = Self::new(kind, credentials);
        let other = Self::new(kind, credentials);
        for (from, to) in [(&one, &other), (&other, &one)] {
            let mut state = from.state.lock().unwrap();
            state.phase = Phase::Connected;
            state.peer = Some(Arc::downgrade(to));
            state.peer_credentials = Some(credentials);
        }
        (one, other)
    }

    pub fn kind(&self) -> SocketKind {
        self.kind
    }

    fn is_datagram(&self) -> bool {
        self.kind == SocketKind::Datagram
    }

    /// Not a datagram socket: anyone can fill the queue its messages go to.
    pub(super) fn notifies(&self) -> bool {
        !self.is_datagram()
    }

    fn peer(&self) -> Option<Arc<Endpoint>> {
        self.state.lock().unwrap().peer.as_ref()?.upgrade()
    }

    #[cfg(test)]
    pub fn notify_for_test(&self, events: PollEvents) {
        self.queue.notify(events);
    }

    pub fn name(&self) -> Option<UnixName> {
        self.state.lock().unwrap().name.clone()
    }

    pub fn set_name(&self, name: UnixName) {
        self.state.lock().unwrap().name = Some(name);
    }

    /// ENOTCONN without a peer; `None` if the peer has no name.
    pub fn peer_name(&self) -> Result<Option<UnixName>, Errno> {
        let state = self.state.lock().unwrap();
        match state.peer {
            Some(_) => Ok(state.peer_name.clone()),
            None => Err(Errno::ENOTCONN),
        }
    }

    pub fn peer_credentials(&self) -> Option<Credentials> {
        self.state.lock().unwrap().peer_credentials
    }

    pub fn passes_credentials(&self) -> bool {
        self.state.lock().unwrap().passes_credentials
    }

    pub fn set_passes_credentials(&self, passes: bool) {
        self.state.lock().unwrap().passes_credentials = passes;
    }

    pub fn take_error(&self) -> Option<Errno> {
        self.state.lock().unwrap().error.take()
    }

    pub fn is_listening(&self) -> bool {
        matches!(self.state.lock().unwrap().phase, Phase::Listening { .. })
    }

    /// Unread bytes, or those of the first message.
    pub fn available(&self) -> usize {
        let state = self.state.lock().unwrap();
        if self.kind == SocketKind::Stream {
            state.queued
        } else {
            state.queue.front().map_or(0, |segment| segment.data.len())
        }
    }

    /// Bytes sent that the peer has not read.
    pub fn unsent(&self) -> usize {
        self.peer()
            .map_or(0, |peer| peer.state.lock().unwrap().queued)
    }

    pub fn listen(&self, backlog: usize, credentials: Credentials) -> Result<(), Errno> {
        if self.is_datagram() {
            return Err(Errno::EOPNOTSUPP);
        }
        let mut state = self.state.lock().unwrap();
        if state.name.is_none() {
            return Err(Errno::EINVAL);
        }
        match &mut state.phase {
            Phase::Connected => return Err(Errno::EINVAL),
            Phase::Listening { backlog: old, .. } => *old = backlog,
            phase => {
                *phase = Phase::Listening {
                    backlog,
                    pending: VecDeque::new(),
                }
            }
        }
        state.credentials = credentials;
        Ok(())
    }

    pub fn accept(&self) -> Result<Arc<Endpoint>, Errno> {
        if self.is_datagram() {
            return Err(Errno::EOPNOTSUPP);
        }
        let mut state = self.state.lock().unwrap();
        let shut = state.receiving_shut;
        match &mut state.phase {
            Phase::Listening { pending, .. } => match pending.pop_front() {
                Some(endpoint) => Ok(endpoint),
                None if shut => Err(Errno::EINVAL),
                None => Err(Errno::EAGAIN),
            },
            _ => Err(Errno::EINVAL),
        }
    }

    /// EAGAIN: `target` has too many connections waiting to be accepted; `Room` waits for that.
    pub fn connect(
        self: &Arc<Self>,
        target: &Arc<Endpoint>,
        credentials: Credentials,
    ) -> Result<(), Errno> {
        if self.kind != target.kind {
            return Err(Errno::EPROTOTYPE);
        }
        if self.is_datagram() {
            if !target.takes_messages_of(self) {
                return Err(Errno::EPERM);
            }
            let peer_name = target.name();
            let mut state = self.state.lock().unwrap();
            state.peer = Some(Arc::downgrade(target));
            state.peer_name = peer_name;
            return Ok(());
        }
        let own_name = {
            let state = self.state.lock().unwrap();
            match state.phase {
                Phase::Unconnected => state.name.clone(),
                Phase::Connected => return Err(Errno::EISCONN),
                Phase::Listening { .. } => return Err(Errno::EINVAL),
            }
        };
        let (accepting, name, listener) = {
            let mut state = target.state.lock().unwrap();
            let (name, listener) = (state.name.clone(), state.credentials);
            if state.receiving_shut {
                return Err(Errno::ECONNREFUSED);
            }
            let Phase::Listening { backlog, pending } = &mut state.phase else {
                return Err(Errno::ECONNREFUSED);
            };
            if pending.len() > *backlog {
                return Err(Errno::EAGAIN);
            }
            let accepting = Endpoint::new(self.kind, listener);
            {
                let mut state = accepting.state.lock().unwrap();
                state.phase = Phase::Connected;
                state.name = name.clone();
                state.peer = Some(Arc::downgrade(self));
                state.peer_name = own_name;
                state.peer_credentials = Some(credentials);
            }
            pending.push_back(accepting.clone());
            (accepting, name, listener)
        };
        let mut state = self.state.lock().unwrap();
        state.phase = Phase::Connected;
        state.peer = Some(Arc::downgrade(&accepting));
        state.peer_name = name;
        state.peer_credentials = Some(listener);
        drop(state);
        target.queue.notify(PollEvents::IN);
        self.queue.notify(PollEvents::OUT);
        Ok(())
    }

    /// Only for datagram sockets; EINVAL for the others, which stay connected.
    pub fn disconnect(&self) -> Result<(), Errno> {
        if !self.is_datagram() {
            return Err(Errno::EINVAL);
        }
        let mut state = self.state.lock().unwrap();
        state.peer = None;
        state.peer_name = None;
        Ok(())
    }

    /// A connected datagram socket takes messages only of its peer.
    fn takes_messages_of(self: &Arc<Self>, sender: &Arc<Endpoint>) -> bool {
        match &self.state.lock().unwrap().peer {
            Some(peer) => core::ptr::eq(peer.as_ptr(), Arc::as_ptr(sender)),
            None => true,
        }
    }

    pub fn shutdown(&self, receiving: bool, sending: bool) {
        let change = PollEvents::IN | PollEvents::OUT;
        {
            let mut state = self.state.lock().unwrap();
            state.receiving_shut |= receiving;
            state.sending_shut |= sending;
        }
        self.queue.notify(change);
        if !self.is_datagram()
            && let Some(peer) = self.peer()
        {
            {
                let mut state = peer.state.lock().unwrap();
                state.receiving_shut |= sending;
                state.sending_shut |= receiving;
            }
            peer.queue.notify(change);
        }
    }

    /// Whether the next message, connection or byte has to wait.
    fn is_full(&self) -> bool {
        let state = self.state.lock().unwrap();
        match &state.phase {
            Phase::Listening { backlog, pending } => pending.len() > *backlog,
            _ => {
                state.queued >= BUFFER_BYTES
                    || (self.kind != SocketKind::Stream && state.queue.len() >= MAX_QUEUED_MESSAGES)
            }
        }
    }

    /// Whom a message goes to, `to` or the peer.
    fn receiver(self: &Arc<Self>, to: Option<&Arc<Endpoint>>) -> Result<Arc<Endpoint>, Errno> {
        let mut state = self.state.lock().unwrap();
        if state.sending_shut {
            return Err(Errno::EPIPE);
        }
        if let Some(to) = to {
            return Ok(to.clone());
        }
        let peer = state.peer.as_ref().ok_or(Errno::ENOTCONN)?.upgrade();
        if peer.is_none() && self.is_datagram() {
            state.peer = None;
            return Err(Errno::ECONNREFUSED);
        }
        peer.ok_or(Errno::EPIPE)
    }

    /// Puts bytes in the receiver's queue: all of them, or for a stream what fits. `to` is only for
    /// datagrams. EAGAIN: wait for `room_to_send`.
    pub fn send(
        self: &Arc<Self>,
        bytes: &[u8],
        to: Option<&Arc<Endpoint>>,
        credentials: Option<Credentials>,
        files: Vec<Arc<OpenFile>>,
    ) -> Result<usize, Errno> {
        let receiver = self.receiver(to)?;
        if self.kind != receiver.kind {
            return Err(Errno::EPROTOTYPE);
        }
        if self.is_datagram() && !receiver.takes_messages_of(self) {
            return Err(Errno::EPERM);
        }
        if self.kind != SocketKind::Stream && bytes.len() > MAX_MESSAGE {
            return Err(Errno::EMSGSIZE);
        }
        if self.kind == SocketKind::Stream && bytes.is_empty() {
            return Ok(0);
        }
        if receiver.is_full() {
            return Err(Errno::EAGAIN);
        }
        let (sender, credentials) = {
            let state = self.state.lock().unwrap();
            (state.name.clone(), credentials.unwrap_or(state.credentials))
        };
        let mut state = receiver.state.lock().unwrap();
        if state.receiving_shut {
            return Err(Errno::EPIPE);
        }
        let count = if self.kind == SocketKind::Stream {
            bytes.len().min(BUFFER_BYTES - state.queued)
        } else {
            bytes.len()
        };
        let bytes = &bytes[..count];
        state.queued += count;
        if self.kind == SocketKind::Stream
            && files.is_empty()
            && let Some(last) = state.queue.back_mut()
            && last.files.is_empty()
            && last.credentials == credentials
            && last.data.len() + count <= MAX_SEGMENT
        {
            last.data.extend_from_slice(bytes);
        } else {
            state.queue.push_back(Segment {
                data: bytes.to_vec(),
                start: 0,
                sender,
                credentials,
                files,
            });
        }
        drop(state);
        receiver.queue.notify(PollEvents::IN);
        Ok(count)
    }

    /// What says OUT when a `send` to `to` or the peer is worth trying again.
    pub fn room_to_send(self: &Arc<Self>, to: Option<&Arc<Endpoint>>) -> Room {
        Room(match to {
            Some(to) => Arc::downgrade(to),
            None => self.state.lock().unwrap().peer.clone().unwrap_or_default(),
        })
    }

    pub fn receive(&self, buffer: &mut [u8], peek: bool) -> Result<UnixReceived, Errno> {
        let was_full = self.is_full();
        let received = if self.kind == SocketKind::Stream {
            self.receive_stream(buffer, peek)
        } else {
            self.receive_message(buffer, peek)
        };
        if was_full
            && !self.is_full()
            && let Some(peer) = self.peer()
        {
            peer.queue.notify(PollEvents::OUT);
        }
        received
    }

    fn receive_message(&self, buffer: &mut [u8], peek: bool) -> Result<UnixReceived, Errno> {
        let mut state = self.state.lock().unwrap();
        if !self.is_datagram() && !matches!(state.phase, Phase::Connected) {
            return Err(Errno::ENOTCONN);
        }
        let Some(segment) = state.queue.front_mut() else {
            return state.nothing_queued();
        };
        let count = segment.data.len().min(buffer.len());
        buffer[..count].copy_from_slice(&segment.data[..count]);
        let mut received = UnixReceived {
            count,
            length: segment.data.len(),
            sender: segment.sender.clone(),
            credentials: Some(segment.credentials),
            files: if peek {
                segment.files.clone()
            } else {
                core::mem::take(&mut segment.files)
            },
        };
        if !state.passes_credentials {
            received.credentials = None;
        }
        if !peek {
            state.queue.pop_front();
            state.queued -= received.length;
        }
        Ok(received)
    }

    fn receive_stream(&self, buffer: &mut [u8], peek: bool) -> Result<UnixReceived, Errno> {
        let mut state = self.state.lock().unwrap();
        if !matches!(state.phase, Phase::Connected) {
            return Err(Errno::EINVAL);
        }
        if state.queue.is_empty() {
            return state.nothing_queued();
        }
        let passes_credentials = state.passes_credentials;
        let mut received = UnixReceived::default();
        let mut index = 0;
        while received.count < buffer.len()
            && let Some(segment) = state.queue.get_mut(index)
        {
            // Data of two senders does not go together if the receiver looks at who they are.
            if passes_credentials
                && received
                    .credentials
                    .is_some_and(|credentials| credentials != segment.credentials)
            {
                break;
            }
            if received.count == 0 {
                received.sender = segment.sender.clone();
                received.credentials = passes_credentials.then_some(segment.credentials);
            }
            let rest = &segment.data[segment.start..];
            let count = rest.len().min(buffer.len() - received.count);
            buffer[received.count..][..count].copy_from_slice(&rest[..count]);
            let used_up = count == rest.len();
            received.count += count;
            // Files come with their first byte, and nothing goes behind them, or it would not be
            // clear which bytes they came with.
            let has_files = !segment.files.is_empty();
            if peek {
                received.files = segment.files.clone();
                index += 1;
            } else {
                received.files = core::mem::take(&mut segment.files);
                segment.start += count;
                if used_up {
                    state.queue.pop_front();
                }
                state.queued -= count;
            }
            if has_files {
                break;
            }
        }
        received.length = received.count;
        Ok(received)
    }

    pub fn poll(&self) -> PollEvents {
        let (mut events, peer, is_listening) = {
            let state = self.state.lock().unwrap();
            let mut events = PollEvents::default();
            if state.error.is_some() {
                events = events | PollEvents::ERR;
            }
            if !state.queue.is_empty() || state.receiving_shut {
                events = events | PollEvents::IN;
            }
            if state.receiving_shut {
                events = events | PollEvents::RDHUP;
            }
            if state.receiving_shut && state.sending_shut {
                events = events | PollEvents::HUP;
            }
            let mut is_listening = false;
            match &state.phase {
                Phase::Unconnected if !self.is_datagram() => events = events | PollEvents::HUP,
                Phase::Listening { pending, .. } => {
                    is_listening = true;
                    if !pending.is_empty() {
                        events = events | PollEvents::IN;
                    }
                }
                _ => {}
            }
            (events, state.peer.clone(), is_listening)
        };
        let is_blocked = peer
            .and_then(|peer| peer.upgrade())
            .is_some_and(|peer| peer.is_full());
        if !is_listening && !is_blocked {
            events = events | PollEvents::OUT;
        }
        events
    }

    pub(super) fn take_passed_files(&self, files: &mut Vec<Arc<OpenFile>>) {
        let mut state = self.state.lock().unwrap();
        for segment in &mut state.queue {
            files.append(&mut segment.files);
        }
        // Connections that wait to be accepted never listen themselves.
        if let Phase::Listening { pending, .. } = &state.phase {
            for endpoint in pending {
                endpoint.take_passed_files(files);
            }
        }
    }
}

impl State {
    fn nothing_queued(&mut self) -> Result<UnixReceived, Errno> {
        match self.error.take() {
            Some(errno) => Err(errno),
            None if self.receiving_shut => Ok(UnixReceived::default()),
            None => Err(Errno::EAGAIN),
        }
    }
}

impl Drop for Endpoint {
    fn drop(&mut self) {
        let mut files = Vec::new();
        self.take_passed_files(&mut files);
        let (peer, lost_data) = {
            let mut state = self.state.lock().unwrap();
            // Its connections end like this one, each on its own and with nothing to nest.
            if let Phase::Listening { pending, .. } = &mut state.phase {
                for endpoint in pending.drain(..) {
                    endpoint.fail_peer();
                }
            }
            (state.peer.take(), !state.queue.is_empty())
        };
        if !self.is_datagram()
            && let Some(peer) = peer.and_then(|peer| peer.upgrade())
        {
            let mut state = peer.state.lock().unwrap();
            state.receiving_shut = true;
            state.sending_shut = true;
            if lost_data {
                state.error = Some(Errno::ECONNRESET);
            }
            drop(state);
            peer.queue.notify(PollEvents::IN | PollEvents::OUT);
        }
        close_files(files);
    }
}

impl Endpoint {
    /// The connection was never accepted: that is an error even with nothing sent.
    fn fail_peer(&self) {
        if let Some(peer) = self.peer() {
            peer.state.lock().unwrap().error = Some(Errno::ECONNRESET);
        }
    }
}

/// Waits for an endpoint that belongs to someone else to take more, or to be gone.
pub(crate) struct Room(Weak<Endpoint>);

impl FileObject for Room {
    fn metadata(&self) -> Result<Metadata, Errno> {
        Err(Errno::EBADF)
    }
    fn poll(&self) -> PollEvents {
        match self.0.upgrade() {
            Some(endpoint) if endpoint.is_full() => PollEvents::default(),
            _ => PollEvents::OUT,
        }
    }
}

/// What waits for `target` to take one more connection.
pub(crate) fn room_to_connect(target: &Arc<Endpoint>) -> Room {
    Room(Arc::downgrade(target))
}
