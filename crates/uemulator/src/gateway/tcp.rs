//! TCP is terminated here, not forwarded: each guest connection becomes a stream the driver
//! backs with a host socket or a Wisp stream. The SYN-ACK goes only once the driver has opened the
//! stream, and a stream that fails to open resets the guest's SYN.
//!
//! The virtual link keeps frames in order and loses few, so there is no SACK or timestamps, no
//! urgent data and no TIME_WAIT, and out-of-order guest segments are dropped and answered with a
//! duplicate ACK. It does lose some: Linux drops segments its window allowed when a slow reader's
//! receive buffer fills with them (`TCPRcvQDrop`; the window counts bytes, the buffer whole
//! pages), a driver reset takes the frames it was given with it, and the guest-to-host queue
//! drops its oldest frame when it is full. So remote data stays buffered until the guest
//! acknowledges it, and goes out again after three duplicate ACKs or `RETRANSMIT_TIMEOUT_MS`; the
//! same timer probes a window the guest left closed. A loss also halves what may be in flight
//! (`send_limit`), as congestion control would: Linux drops the rest of the window without a
//! duplicate ACK, so each such loss costs a whole timeout.
//!
//! Windows are scaled (RFC 7323) when the guest's SYN offers it. Without that a connection moves
//! 64 KiB per round trip through the guest's and the host's threads, which is what bounded bulk
//! transfers.
//!
//! Because nothing checks a checksum and TCP is terminated here, the guest may hand over its TSO
//! segments (up to 64 KiB, checksum unfinished) as they are, and remote data goes back in segments
//! as large as an IPv4 packet when its driver takes them (`Gateway::set_large_segments`).
//! That removes the guest kernel's per-1500-byte cost, which bounded bulk TCP before.
//!
//! Sequence variable names follow RFC 793: `snd_*` is our send direction towards the guest,
//! `rcv_*` what we have received from it.

#[cfg(freestanding)]
use crate::prelude::*;
use alloc::collections::{BTreeMap, VecDeque};

use super::wire::{
    ACK, FIN, IPV4_PAYLOAD_LEN_MAX, Ipv4Packet, PSH, RST, SYN, TCP_HEADER_LEN, TcpChecksum,
    TcpHeader, TcpSegment, negotiated_mss, offered_window_shift, seq_before, tcp_frame,
};
use super::{
    FlowKey, GATEWAY_MAC, Gateway, GatewayRequest, GuestFrame, OUT_QUEUE_LIMIT, REPLY_QUEUE_LIMIT,
    StreamId, StreamKind,
};

/// Largest value of the 16-bit window field: the whole window without scaling, and in a SYN
/// always (RFC 7323 section 2.2: the field of a SYN is never scaled).
pub(super) const UNSCALED_WINDOW_MAX: usize = 65535;
/// Guest bytes a connection with window scaling may have waiting for the driver. The advertised
/// window shrinks by what waits, which throttles the guest.
pub(super) const RECEIVE_WINDOW_MAX: usize = 1 << 20;
/// Our shift: large enough for `RECEIVE_WINDOW_MAX` in 16 bits.
pub(super) const RECEIVE_WINDOW_SHIFT: u8 = 5;
/// The receive windows of all connections come out of this. A new one always gets
/// `UNSCALED_WINDOW_MAX`, even when nothing is left, so `MAX_TCP_FLOWS` connections to servers
/// that read nothing can make the host buffer 64 MiB more, not a gibibyte.
pub(super) const RECEIVE_WINDOW_BUDGET: usize = 64 << 20;
/// Most remote data in flight to the guest on one connection, however large a window it
/// advertises (Linux grows its to 6 MiB, and a hostile guest can claim a gibibyte).
pub(super) const SEND_WINDOW_MAX: usize = 1 << 20;
/// Where a connection's in-flight limit starts and what a loss can lower it to: the unscaled
/// window, which Linux guests were never seen to drop from.
const SEND_LIMIT_MIN: usize = UNSCALED_WINDOW_MAX;
/// Each flow holds a host socket or a proxy stream. Past this the least recently used is reset.
pub(super) const MAX_TCP_FLOWS: usize = 1024;
/// How long a segment (or a window the guest closed) waits for the guest's ACK. The round trip is
/// tens of microseconds, and Linux drops the tail of a window silently, so a real loss usually
/// waits this out. When it was only a guest that did not get to run, the price is one segment sent
/// twice and a smaller `send_limit` for a few round trips.
pub(super) const RETRANSMIT_TIMEOUT_MS: u64 = 20;
/// The timeout doubles with every expiry up to this. The flow is never given up: the guest may be
/// stopped in a debugger. `MAX_TCP_FLOWS` bounds what a dead guest leaves behind.
const RETRANSMIT_TIMEOUT_MAX_MS: u64 = 8000;
/// Duplicate ACKs that mean a lost segment (RFC 5681 section 3.2).
const DUPLICATE_ACK_THRESHOLD: u32 = 3;
/// Most TCP payload one large segment to the guest carries: what fits an IPv4 packet behind a
/// 20-byte TCP header.
pub(super) const LARGE_SEGMENT_DATA_MAX: usize = IPV4_PAYLOAD_LEN_MAX - TCP_HEADER_LEN;
/// Step between initial sequence numbers of successive connections. Only needs to keep them
/// distinct; this is not a security boundary.
pub(super) const ISN_STEP: u32 = 0x10000;

/// The window field for a connection that may buffer `limit` guest bytes and has `buffered`.
/// Rounding down by the shift can move the advertised right edge back by less than one unit; RFC
/// 7323 section 2.4 allows that, and data up to the exact edge is still taken (`tcp_in`).
pub(super) fn advertised_window(limit: usize, buffered: usize, shift: u8) -> u16 {
    (limit.saturating_sub(buffered) >> shift).min(UNSCALED_WINDOW_MAX) as u16
}

/// The receive window of a new connection that scales, when the others hold `in_use`. A share of
/// what is left rather than all of it, so the windows get smaller gradually.
fn receive_window(in_use: usize) -> usize {
    const SHARE: usize = 8;
    (RECEIVE_WINDOW_BUDGET.saturating_sub(in_use) / SHARE)
        .clamp(UNSCALED_WINDOW_MAX, RECEIVE_WINDOW_MAX)
}

/// What the guest's SYN settles about a connection.
#[derive(Clone, Copy)]
pub(super) struct SynTerms {
    pub(super) mss: usize,
    /// Next sequence number expected from the guest.
    pub(super) rcv_nxt: u32,
    pub(super) guest_window: u32,
    /// The guest offered window scaling with this shift.
    pub(super) guest_shift: Option<u8>,
}

impl SynTerms {
    fn of(segment: &TcpSegment) -> SynTerms {
        SynTerms {
            mss: negotiated_mss(segment.options),
            rcv_nxt: segment.seq.wrapping_add(1),
            guest_window: segment.window,
            guest_shift: offered_window_shift(segment.options),
        }
    }
}

pub(super) struct TcpFlow {
    pub(super) stream: StreamId,
    pub(super) guest_ip: [u8; 4],
    pub(super) mss: usize,
    /// Next sequence number expected from the guest.
    pub(super) rcv_nxt: u32,
    /// Next sequence number we will send; a SYN or FIN consumes one.
    pub(super) snd_nxt: u32,
    /// Oldest sequence number the guest has not acknowledged yet.
    pub(super) snd_una: u32,
    /// Window the guest last advertised, in bytes.
    pub(super) guest_window: u32,
    /// What the guest's window fields are shifted by: 0 unless both SYNs carried the option.
    guest_shift: u8,
    /// Our own shift; `Some` when the guest offered scaling, and then in the SYN-ACK.
    window_shift: Option<u8>,
    /// Most bytes `to_remote` may hold. Fixed for the connection: lowering it would take back
    /// window the guest was given.
    pub(super) receive_window: usize,
    /// Guest data the driver has not taken yet (`Gateway::to_remote`, `consumed`).
    pub(super) to_remote: VecDeque<u8>,
    /// Remote data the guest has not acknowledged: first `sent` bytes in flight, then what its
    /// window has not let through yet. Unbounded: a Wisp server cannot be held back, and its
    /// bytes may never be dropped.
    from_remote: VecDeque<u8>,
    /// Bytes at the front of `from_remote` that were sent at least once; they start at `snd_una`
    /// (one past it while our SYN is unacknowledged).
    sent: usize,
    /// The driver opened the stream and the SYN-ACK went out.
    pub(super) opened: bool,
    syn_acknowledged: bool,
    pub(super) guest_fin: bool,
    /// `ShutdownWrite` was asked for: the guest's FIN came and the driver took everything before
    /// it.
    pub(super) write_shutdown: bool,
    /// The remote end sends nothing more; our FIN follows the data still in `from_remote`.
    pub(super) remote_closed: bool,
    pub(super) fin_sent: bool,
    /// Guest data arrived and its ACK waits for the next `poll`, so it can advertise the window
    /// left after the driver took the data. Acknowledging at once would advertise a window shrunk
    /// by bytes the driver is about to take, and a segment that fills the window would be answered
    /// with a zero one.
    pub(super) ack_due: bool,
    /// Window in the last segment sent to the guest, in bytes, so `poll` knows when the driver
    /// taking `to_remote` opened it enough to be worth a window update.
    window_sent: usize,
    duplicate_acks: u32,
    /// Most bytes in flight, up to `SEND_WINDOW_MAX`. Grows by what is acknowledged below
    /// `slow_start_until` and by one large segment per round trip above it (RFC 5681 section 3.1).
    send_limit: usize,
    slow_start_until: usize,
    /// The last `poll` left no room for a segment. Without that an ACK says nothing about how much
    /// more the guest could take, and `send_limit` stays.
    limit_reached: bool,
    /// The oldest unacknowledged segment goes out again at the next `poll`.
    retransmit_due: bool,
    /// Loss recovery ends when the guest acknowledges this, what had been sent when the loss was
    /// noticed. An ACK short of it means the segment there is lost too (RFC 6582).
    recover: Option<u32>,
    /// When to stop waiting for an ACK; `None` with nothing to wait for.
    retransmit_at_ms: Option<u64>,
    retransmit_timeout_ms: u64,
    /// The last time either end sent something, for picking the flow to give up at
    /// `MAX_TCP_FLOWS`.
    last_activity_ms: u64,
}

/// `len` bytes of `buffer` from `start`, in the at most two pieces a ring buffer holds them in.
fn pieces(buffer: &VecDeque<u8>, start: usize, len: usize) -> [&[u8]; 2] {
    let (front, back) = buffer.as_slices();
    let end = start + len;
    if end <= front.len() {
        [&front[start..end], &[]]
    } else if start >= front.len() {
        [&back[start - front.len()..end - front.len()], &[]]
    } else {
        [&front[start..], &back[..end - front.len()]]
    }
}

impl TcpFlow {
    pub(super) fn new(
        stream: StreamId,
        guest_ip: [u8; 4],
        terms: SynTerms,
        isn: u32,
        receive_window: usize,
        now_ms: u64,
    ) -> TcpFlow {
        let mut flow = TcpFlow {
            stream,
            guest_ip,
            mss: 0,
            rcv_nxt: 0,
            snd_nxt: isn,
            snd_una: isn,
            guest_window: 0,
            guest_shift: 0,
            window_shift: None,
            receive_window: 0,
            to_remote: VecDeque::new(),
            from_remote: VecDeque::new(),
            sent: 0,
            opened: false,
            syn_acknowledged: false,
            guest_fin: false,
            write_shutdown: false,
            remote_closed: false,
            fin_sent: false,
            ack_due: false,
            window_sent: 0,
            duplicate_acks: 0,
            send_limit: SEND_LIMIT_MIN,
            slow_start_until: SEND_WINDOW_MAX,
            limit_reached: false,
            retransmit_due: false,
            recover: None,
            retransmit_at_ms: None,
            retransmit_timeout_ms: RETRANSMIT_TIMEOUT_MS,
            last_activity_ms: now_ms,
        };
        flow.agree(terms, receive_window);
        flow
    }

    /// Takes the terms of a SYN. Again for each repeated one until the SYN-ACK goes out: the
    /// guest may have given up and started over on the same ports, and Linux drops options it
    /// thinks a middlebox chokes on from later attempts.
    fn agree(&mut self, terms: SynTerms, receive_window: usize) {
        self.mss = terms.mss;
        self.rcv_nxt = terms.rcv_nxt;
        self.guest_window = terms.guest_window;
        self.guest_shift = terms.guest_shift.unwrap_or(0);
        self.window_shift = terms.guest_shift.map(|_| RECEIVE_WINDOW_SHIFT);
        self.receive_window = match terms.guest_shift {
            Some(_) => receive_window,
            None => UNSCALED_WINDOW_MAX,
        };
    }

    pub(super) fn header(&self, key: &FlowKey, flags: u8, seq: u32) -> TcpHeader {
        let syn = flags & SYN != 0;
        let shift = if syn { 0 } else { self.shift() };
        TcpHeader {
            src: key.remote_ip,
            dst: self.guest_ip,
            sport: key.remote_port,
            dport: key.guest_port,
            seq,
            ack: self.rcv_nxt,
            flags,
            window: advertised_window(self.receive_window, self.to_remote.len(), shift),
            advertise_mss: syn,
            window_shift: self.window_shift.filter(|_| syn),
        }
    }

    fn shift(&self) -> u8 {
        self.window_shift.unwrap_or(0)
    }

    /// Records that a segment with this (non-SYN) header went to the guest: it carried the ACK and
    /// the window.
    fn announced(&mut self, header: &TcpHeader) {
        self.window_sent = usize::from(header.window) << self.shift();
        self.ack_due = false;
    }

    /// How far the window must have opened since the last advertised one before `poll` sends an
    /// update on its own: the receiver side of silly window avoidance (RFC 1122 section 4.2.3.3).
    fn window_update_threshold(&self) -> usize {
        self.mss.min(self.receive_window / 2)
    }

    fn in_flight(&self) -> u32 {
        self.snd_nxt.wrapping_sub(self.snd_una)
    }

    /// Sequence space the guest's window has left beyond what is in flight.
    fn window_left(&self) -> usize {
        (self.guest_window as usize)
            .min(self.send_limit)
            .saturating_sub(self.in_flight() as usize)
    }

    fn unsent(&self) -> usize {
        self.from_remote.len() - self.sent
    }

    /// Remote bytes the guest's window has room for beyond what is in flight and buffered.
    pub(super) fn room(&self) -> usize {
        if self.remote_closed {
            return 0;
        }
        self.window_left().saturating_sub(self.unsent())
    }

    /// Takes the ACK and window of a guest segment.
    fn acknowledged(&mut self, segment: &TcpSegment) {
        if seq_before(segment.ack, self.snd_una) || seq_before(self.snd_nxt, segment.ack) {
            // Old, or for something never sent: its window says nothing about now either.
            return;
        }
        let window = segment.window << self.guest_shift;
        let newly = segment.ack.wrapping_sub(self.snd_una);
        if newly == 0 {
            let bare = segment.data.is_empty() && segment.flags & FIN == 0;
            if bare && window == self.guest_window && self.in_flight() > 0 {
                self.duplicate_acks += 1;
                if self.duplicate_acks == DUPLICATE_ACK_THRESHOLD && self.recover.is_none() {
                    self.lost();
                }
            }
        } else {
            self.grow_send_limit(newly as usize);
            let mut data = newly as usize;
            if !self.syn_acknowledged {
                self.syn_acknowledged = true;
                data -= 1;
            }
            // Our FIN takes a sequence number and no byte.
            let data = data.min(self.sent);
            self.from_remote.drain(..data);
            self.sent -= data;
            self.snd_una = segment.ack;
            self.duplicate_acks = 0;
            self.retransmit_at_ms = None;
            self.retransmit_timeout_ms = RETRANSMIT_TIMEOUT_MS;
            self.retransmit_due = match self.recover {
                Some(recover) => seq_before(segment.ack, recover),
                None => false,
            };
            if !self.retransmit_due {
                self.recover = None;
            }
        }
        self.guest_window = window;
    }

    /// Notices a loss: repeats the oldest segment and halves what may be in flight.
    fn lost(&mut self) {
        // Further losses of the same window are one event.
        if self.recover.is_none() {
            self.send_limit = (self.send_limit / 2).max(SEND_LIMIT_MIN);
            self.slow_start_until = self.send_limit;
        }
        self.recover = Some(self.snd_nxt);
        self.retransmit_due = true;
    }

    #[cfg(test)]
    pub(super) fn set_congestion_avoidance(&mut self, limit: usize) {
        self.send_limit = limit;
        self.slow_start_until = limit;
        self.limit_reached = true;
    }

    #[cfg(test)]
    pub(super) fn send_limit(&self) -> usize {
        self.send_limit
    }

    pub(super) fn grow_send_limit(&mut self, acknowledged: usize) {
        if self.recover.is_some() || !self.limit_reached {
            return;
        }
        let growth = if self.send_limit < self.slow_start_until {
            acknowledged
        } else {
            // The product does not fit the 32-bit `usize` of the web build.
            (acknowledged as u64 * LARGE_SEGMENT_DATA_MAX as u64 / self.send_limit as u64) as usize
        };
        self.send_limit = (self.send_limit + growth).min(SEND_WINDOW_MAX);
    }

    /// Expires or arms the retransmission timer. Returns whether a probe of a closed window is
    /// due; a retransmission is left in `retransmit_due`.
    fn check_timer(&mut self, now_ms: u64) -> bool {
        let waiting_for_window =
            self.window_left() == 0 && (self.unsent() > 0 || self.remote_closed && !self.fin_sent);
        if self.in_flight() == 0 && !waiting_for_window {
            self.retransmit_at_ms = None;
            self.retransmit_timeout_ms = RETRANSMIT_TIMEOUT_MS;
            return false;
        }
        match self.retransmit_at_ms {
            Some(at_ms) if now_ms >= at_ms => {
                self.retransmit_timeout_ms =
                    (2 * self.retransmit_timeout_ms).min(RETRANSMIT_TIMEOUT_MAX_MS);
                self.retransmit_at_ms = Some(now_ms + self.retransmit_timeout_ms);
                if self.in_flight() == 0 {
                    return true;
                }
                self.lost();
            }
            Some(_) => {}
            None => self.retransmit_at_ms = Some(now_ms + self.retransmit_timeout_ms),
        }
        false
    }
}

pub(super) struct TcpFlows {
    pub(super) flows: BTreeMap<FlowKey, TcpFlow>,
    by_stream: BTreeMap<StreamId, FlowKey>,
    /// First flow served by the previous `poll`, so the next one starts at its successor and the
    /// per-poll queue budget is shared round-robin instead of always going to the same flows.
    cursor: Option<FlowKey>,
}

impl TcpFlows {
    pub(super) fn new() -> TcpFlows {
        TcpFlows {
            flows: BTreeMap::new(),
            by_stream: BTreeMap::new(),
            cursor: None,
        }
    }

    pub(super) fn has_stream(&self, stream: StreamId) -> bool {
        self.by_stream.contains_key(&stream)
    }

    pub(super) fn insert(&mut self, key: FlowKey, flow: TcpFlow) {
        self.by_stream.insert(flow.stream, key);
        self.flows.insert(key, flow);
    }

    pub(super) fn remove(&mut self, key: &FlowKey) -> Option<TcpFlow> {
        let flow = self.flows.remove(key)?;
        self.by_stream.remove(&flow.stream);
        Some(flow)
    }

    /// The receive window for a connection at `key`: what an earlier SYN there got is free again.
    fn receive_window_for(&self, key: &FlowKey) -> usize {
        let others = self.flows.iter().filter(|(other, _)| *other != key);
        receive_window(others.map(|(_, flow)| flow.receive_window).sum())
    }

    fn least_recent(&self) -> Option<FlowKey> {
        self.flows
            .iter()
            .min_by_key(|(_, flow)| flow.last_activity_ms)
            .map(|(key, _)| *key)
    }

    fn key_of(&self, stream: StreamId) -> Option<FlowKey> {
        self.by_stream.get(&stream).copied()
    }

    fn of_stream(&self, stream: StreamId) -> Option<&TcpFlow> {
        self.flows.get(self.by_stream.get(&stream)?)
    }

    fn of_stream_mut(&mut self, stream: StreamId) -> Option<&mut TcpFlow> {
        self.flows.get_mut(self.by_stream.get(&stream)?)
    }

    /// Flows in the order this poll serves them: sorted for a stable cycle, starting one past
    /// where the previous poll started. Each poll has a fixed budget of frames, so a fixed order
    /// would let the first flows starve the rest under sustained load.
    pub(super) fn service_order(&mut self) -> Vec<FlowKey> {
        let mut keys: Vec<FlowKey> = self.flows.keys().copied().collect();
        let start = self
            .cursor
            .map_or(0, |previous| keys.partition_point(|key| *key <= previous));
        let start = if start < keys.len() { start } else { 0 };
        keys.rotate_left(start);
        self.cursor = keys.first().copied();
        keys
    }
}

/// Queues one TCP segment for the guest. A free function over the fields it needs, so `poll` can
/// call it while it holds a flow.
fn queue_segment(
    out: &mut VecDeque<GuestFrame>,
    ip_id: &mut u16,
    guest_mac: [u8; 6],
    header: &TcpHeader,
    data: &[&[u8]],
    segment_size: Option<u16>,
) {
    *ip_id = ip_id.wrapping_add(1);
    let checksum = match segment_size {
        Some(_) => TcpChecksum::PseudoHeaderOnly,
        None => TcpChecksum::Complete,
    };
    out.push_back(GuestFrame {
        bytes: tcp_frame(guest_mac, GATEWAY_MAC, *ip_id, header, data, checksum),
        segment_size,
    });
}

impl Gateway {
    /// The first contiguous run of guest bytes waiting for the remote end of `stream` (empty when
    /// none, or for an unknown stream). Report what was taken with `consumed`.
    pub fn to_remote(&self, stream: StreamId) -> &[u8] {
        if let Some(queries) = self.dns_tcp_to_remote(stream) {
            return queries;
        }
        self.tcp
            .of_stream(stream)
            .map_or(&[], |flow| flow.to_remote.as_slices().0)
    }

    /// The driver took `bytes` from the front of `to_remote`. The window this opens is announced
    /// at the next `poll`.
    pub fn consumed(&mut self, stream: StreamId, bytes: usize) {
        if self.dns_tcp_consumed(stream, bytes) {
            return;
        }
        if let Some(flow) = self.tcp.of_stream_mut(stream) {
            let bytes = bytes.min(flow.to_remote.len());
            flow.to_remote.drain(..bytes);
        }
    }

    /// How many remote bytes `stream` can take now: the guest's window less what is in flight and
    /// already buffered; 0 for unknown streams and once the remote end closed. `remote_data`
    /// beyond it is still kept, but a driver that can hold data back (a socket) should read no
    /// more than this.
    pub fn room(&self, stream: StreamId) -> usize {
        if let Some(room) = self.dns_tcp_room(stream) {
            return room;
        }
        self.tcp.of_stream(stream).map_or(0, TcpFlow::room)
    }

    /// Queues a segment without data, unless the guest leaves its frames lying (then this is a
    /// lost frame, which the guest's retransmission or ours makes up for).
    fn emit_tcp(&mut self, header: &TcpHeader) {
        if self.out.len() >= REPLY_QUEUE_LIMIT {
            return;
        }
        queue_segment(
            &mut self.out,
            &mut self.ip_id,
            self.guest_mac,
            header,
            &[],
            None,
        );
    }

    /// Reset for a segment that matches no flow (RFC 793 section 3.4, "reset generation"). Never
    /// answers a RST.
    fn send_reset(&mut self, ip: &Ipv4Packet, segment: &TcpSegment) {
        if segment.flags & RST != 0 {
            return;
        }
        let (seq, ack, flags) = if segment.flags & ACK != 0 {
            (segment.ack, 0, RST)
        } else {
            // SYN and FIN each occupy one sequence number.
            let seq_len = segment.data.len() as u32
                + (segment.flags & SYN != 0) as u32
                + (segment.flags & FIN != 0) as u32;
            (0, segment.seq.wrapping_add(seq_len), RST | ACK)
        };
        self.emit_tcp(&TcpHeader {
            src: ip.dst,
            dst: ip.src,
            sport: segment.dport,
            dport: segment.sport,
            seq,
            ack,
            flags,
            window: 0,
            advertise_mss: false,
            window_shift: None,
        });
    }

    /// Makes room for one more flow at `MAX_TCP_FLOWS`.
    fn evict_tcp(&mut self) {
        if self.tcp.flows.len() < MAX_TCP_FLOWS {
            return;
        }
        if let Some(key) = self.tcp.least_recent()
            && let Some(flow) = self.tcp.remove(&key)
        {
            self.requests.push(GatewayRequest::Close {
                stream: flow.stream,
            });
            if flow.opened {
                self.reset_guest(&key, &flow);
            }
        }
    }

    pub(super) fn tcp_in(&mut self, ip: &Ipv4Packet) {
        let Some(segment) = TcpSegment::parse(ip.payload) else {
            return;
        };
        let key = FlowKey {
            guest_port: segment.sport,
            remote_ip: ip.dst,
            remote_port: segment.dport,
        };
        // Only a SYN settles it, and adding up a thousand flows for every segment is not free.
        let receive_window = if segment.flags & SYN != 0 {
            self.tcp.receive_window_for(&key)
        } else {
            0
        };
        let Some(flow) = self.tcp.flows.get_mut(&key) else {
            if segment.flags & SYN == 0 || segment.flags & (ACK | RST) != 0 {
                self.send_reset(ip, &segment);
                return;
            }
            self.evict_tcp();
            self.isn = self.isn.wrapping_add(ISN_STEP);
            let stream = self.allocate_stream();
            let target = self.destination(ip.dst, segment.dport);
            self.requests.push(GatewayRequest::Open {
                stream,
                kind: StreamKind::Tcp,
                target,
            });
            let flow = TcpFlow::new(
                stream,
                ip.src,
                SynTerms::of(&segment),
                self.isn,
                receive_window,
                self.now_ms,
            );
            self.tcp.insert(key, flow);
            return;
        };
        flow.last_activity_ms = self.now_ms;
        if segment.flags & RST != 0 {
            let stream = flow.stream;
            self.tcp.remove(&key);
            self.requests.push(GatewayRequest::Close { stream });
            return;
        }
        if !flow.opened {
            // The SYN-ACK follows once the stream is open, for the latest SYN.
            if segment.flags & (SYN | ACK) == SYN {
                flow.agree(SynTerms::of(&segment), receive_window);
            }
            return;
        }
        let mut ack_now = false;
        if segment.flags & SYN != 0 {
            if !flow.syn_acknowledged && segment.seq.wrapping_add(1) == flow.rcv_nxt {
                // The guest repeats its SYN: the SYN-ACK was lost.
                flow.retransmit_due = true;
                return;
            }
            // A guest that knows this connection ignores the ACK. One that started over on the
            // same ports (after a crash) resets it, which clears the way for its next SYN (RFC
            // 5961 section 4).
            ack_now = true;
        } else {
            if segment.flags & ACK != 0 {
                flow.acknowledged(&segment);
            }
            // Bytes at the start of the segment we already have (guest retransmit). A segment
            // starting beyond `rcv_nxt` leaves a gap and is dropped, so `rcv_nxt` in the ACK
            // asks for the missing data again.
            let already_received = flow.rcv_nxt.wrapping_sub(segment.seq);
            let in_order =
                (already_received as i32) >= 0 && (already_received as usize) <= segment.data.len();
            if !in_order || flow.guest_fin && !segment.data.is_empty() {
                // Also the empty segment below the window that Linux probes an idle connection or
                // a closed window with: unanswered, the guest gives the connection up.
                ack_now = true;
            } else if !segment.data.is_empty() || segment.flags & FIN != 0 {
                let unseen = &segment.data[already_received as usize..];
                // A guest that ignores our window gets only what fits it, so a misbehaving one
                // cannot grow `to_remote` without bound; the ACK asks for the rest.
                let fits = flow.receive_window.saturating_sub(flow.to_remote.len());
                let fresh = &unseen[..unseen.len().min(fits)];
                flow.to_remote.extend(fresh);
                flow.rcv_nxt = flow.rcv_nxt.wrapping_add(fresh.len() as u32);
                if segment.flags & FIN != 0 && fresh.len() == unseen.len() && !flow.guest_fin {
                    flow.guest_fin = true;
                    flow.rcv_nxt = flow.rcv_nxt.wrapping_add(1);
                }
                if fresh.is_empty() {
                    ack_now = true;
                } else {
                    flow.ack_due = true;
                }
            }
        }
        if ack_now {
            let header = flow.header(&key, ACK, flow.snd_nxt);
            flow.announced(&header);
            self.emit_tcp(&header);
        }
        self.settle_tcp(key);
    }

    /// When the next retransmission is due.
    pub(super) fn tcp_timeout_ms(&self) -> Option<u64> {
        self.tcp
            .flows
            .values()
            .filter_map(|flow| flow.retransmit_at_ms)
            .min()
    }

    /// Asks for `ShutdownWrite` once the guest's FIN came and the driver took everything before
    /// it, and ends the flow with `Close` once that is done, the remote end closed and the guest
    /// acknowledged our FIN: nothing is left to wait for, and a flow kept past that would pin a
    /// stream.
    fn settle_tcp(&mut self, key: FlowKey) {
        let Some(flow) = self.tcp.flows.get_mut(&key) else {
            return;
        };
        if flow.guest_fin && flow.to_remote.is_empty() && !flow.write_shutdown {
            flow.write_shutdown = true;
            self.requests.push(GatewayRequest::ShutdownWrite {
                stream: flow.stream,
            });
        }
        if !(flow.write_shutdown && flow.fin_sent && flow.snd_una == flow.snd_nxt) {
            return;
        }
        let stream = flow.stream;
        let owed = flow.ack_due.then(|| flow.header(&key, ACK, flow.snd_nxt));
        if let Some(header) = owed {
            self.emit_tcp(&header);
        }
        self.tcp.remove(&key);
        self.requests.push(GatewayRequest::Close { stream });
    }

    pub(super) fn tcp_opened(&mut self, stream: StreamId) {
        let Some(key) = self.tcp.key_of(stream) else {
            return;
        };
        let Some(flow) = self.tcp.flows.get_mut(&key) else {
            return;
        };
        if flow.opened {
            return;
        }
        flow.opened = true;
        let header = flow.header(&key, SYN | ACK, flow.snd_nxt);
        // The SYN-ACK cannot say more than 64 KiB. The rest of a scaled window goes with the first
        // ACK of data, before the guest's slow start gets that far; not worth an update of its own.
        flow.window_sent = flow.receive_window;
        flow.snd_nxt = flow.snd_nxt.wrapping_add(1);
        self.emit_tcp(&header);
    }

    /// Before the open this resets the guest's SYN, the way a refused connection does; after it,
    /// the stream broke (`tcp_reset`).
    pub(super) fn tcp_failed(&mut self, stream: StreamId) {
        let Some(key) = self.tcp.key_of(stream) else {
            return;
        };
        let Some(flow) = self.tcp.remove(&key) else {
            return;
        };
        if flow.opened {
            self.reset_guest(&key, &flow);
            return;
        }
        let mut header = flow.header(&key, RST | ACK, 0);
        header.window = 0;
        self.emit_tcp(&header);
    }

    pub(super) fn tcp_reset(&mut self, stream: StreamId) {
        let Some(key) = self.tcp.key_of(stream) else {
            return;
        };
        if let Some(flow) = self.tcp.remove(&key) {
            self.reset_guest(&key, &flow);
        }
    }

    fn reset_guest(&mut self, key: &FlowKey, flow: &TcpFlow) {
        self.emit_tcp(&flow.header(key, RST | ACK, flow.snd_nxt));
    }

    pub(super) fn tcp_remote_data(&mut self, stream: StreamId, data: &[u8]) {
        let now_ms = self.now_ms;
        if let Some(flow) = self.tcp.of_stream_mut(stream)
            && !flow.remote_closed
        {
            flow.from_remote.extend(data);
            flow.last_activity_ms = now_ms;
        }
    }

    pub(super) fn tcp_remote_closed(&mut self, stream: StreamId) {
        if let Some(flow) = self.tcp.of_stream_mut(stream) {
            flow.remote_closed = true;
        }
    }

    /// Moves buffered remote data to the guest within its window and the frame budget, sends our
    /// FIN after the last of it, owed ACKs and window updates, repeats what the guest lost, and
    /// settles each flow.
    pub(super) fn poll_tcp(&mut self) {
        let mut budget = OUT_QUEUE_LIMIT.saturating_sub(self.out.len());
        let large_segments = self.large_segments;
        let guest_mac = self.guest_mac;
        for key in self.tcp.service_order() {
            let Some(flow) = self.tcp.flows.get_mut(&key) else {
                continue;
            };
            if !flow.opened {
                continue;
            }
            // The window and ack are fixed for this pass: nothing below touches `to_remote` or
            // `rcv_nxt`.
            let template = flow.header(&key, 0, 0);
            let segment_limit = if large_segments {
                LARGE_SEGMENT_DATA_MAX
            } else {
                flow.mss
            };
            let segment_size = large_segments.then_some(flow.mss as u16);
            let mut queue = |header: &TcpHeader, data: &[&[u8]], segment_size: Option<u16>| {
                queue_segment(
                    &mut self.out,
                    &mut self.ip_id,
                    guest_mac,
                    header,
                    data,
                    segment_size,
                );
            };
            let mut sent = false;
            let probe = flow.check_timer(self.now_ms);
            if flow.retransmit_due && budget > 0 {
                flow.retransmit_due = false;
                budget -= 1;
                if !flow.syn_acknowledged {
                    queue(&flow.header(&key, SYN | ACK, flow.snd_una), &[], None);
                } else if flow.sent > 0 {
                    let len = flow.sent.min(segment_limit);
                    let header = TcpHeader {
                        flags: PSH | ACK,
                        seq: flow.snd_una,
                        ..template
                    };
                    let data = pieces(&flow.from_remote, 0, len);
                    queue(&header, &data, segment_size);
                    sent = true;
                } else if flow.fin_sent {
                    let header = TcpHeader {
                        flags: FIN | ACK,
                        seq: flow.snd_una,
                        ..template
                    };
                    queue(&header, &[], None);
                    sent = true;
                }
            }
            if probe && budget > 0 {
                // One below the window, as Linux probes: the guest answers with its window.
                budget -= 1;
                let header = TcpHeader {
                    flags: ACK,
                    seq: flow.snd_una.wrapping_sub(1),
                    ..template
                };
                queue(&header, &[], None);
                sent = true;
            }
            while !flow.fin_sent && budget > 0 {
                let window_left = flow.window_left();
                if window_left == 0 {
                    break;
                }
                let unsent = flow.unsent();
                if unsent == 0 {
                    if flow.remote_closed {
                        let header = TcpHeader {
                            flags: FIN | ACK,
                            seq: flow.snd_nxt,
                            ..template
                        };
                        flow.snd_nxt = flow.snd_nxt.wrapping_add(1);
                        flow.fin_sent = true;
                        queue(&header, &[], None);
                        budget -= 1;
                        sent = true;
                    }
                    break;
                }
                let len = window_left.min(segment_limit).min(unsent);
                // The sender side of silly window avoidance (RFC 1122 section 4.2.3.4): a scrap
                // at the end of the window waits for the ACK of what is in flight. Each costs the
                // guest a buffer and a trip through its stack.
                if len < unsent.min(flow.mss) && flow.in_flight() > 0 {
                    break;
                }
                let header = TcpHeader {
                    flags: PSH | ACK,
                    seq: flow.snd_nxt,
                    ..template
                };
                let data = pieces(&flow.from_remote, flow.sent, len);
                queue(&header, &data, segment_size);
                flow.sent += len;
                flow.snd_nxt = flow.snd_nxt.wrapping_add(len as u32);
                budget -= 1;
                sent = true;
            }
            flow.limit_reached = flow.window_left() < flow.mss;
            // Arms the timer for what this pass sent or could not send.
            flow.check_timer(self.now_ms);
            // Every segment above carries the current window and ack; without one, an owed ACK
            // goes out (beyond the budget, so stream data cannot hold it back), or a window
            // update when the driver taking `to_remote` opened the window enough.
            let window = usize::from(template.window) << flow.shift();
            let window_opened = window >= flow.window_sent + flow.window_update_threshold();
            if sent {
                flow.announced(&template);
            } else if flow.ack_due || (budget > 0 && window_opened) {
                if !flow.ack_due {
                    budget -= 1;
                }
                if self.out.len() < REPLY_QUEUE_LIMIT {
                    flow.announced(&template);
                    let header = TcpHeader {
                        flags: ACK,
                        seq: flow.snd_nxt,
                        ..template
                    };
                    self.emit_tcp(&header);
                }
            }
            self.settle_tcp(key);
        }
    }
}
