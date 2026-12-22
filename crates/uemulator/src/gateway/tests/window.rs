//! Window scaling, zero windows and recovery from loss, against a guest end that checks every
//! segment lies in the window it advertised.

use super::tcp::*;
use super::*;
use crate::gateway::tcp::{
    LARGE_SEGMENT_DATA_MAX, MAX_TCP_FLOWS, RECEIVE_WINDOW_BUDGET, RECEIVE_WINDOW_MAX,
    RECEIVE_WINDOW_SHIFT, RETRANSMIT_TIMEOUT_MS, SEND_WINDOW_MAX, UNSCALED_WINDOW_MAX,
};

const PORT: u16 = 8080;
const GUEST_PORT: u16 = 5000;
const GUEST_SHIFT: u8 = 7;
/// Steps a transfer may take before a test calls it stuck.
const MAX_STEPS: usize = 200_000;

/// A guest TCP with a scaled window: a cumulative-ACK receiver and a go-back-N sender.
struct Peer {
    shift: Option<u8>,
    stream: StreamId,
    snd_una: u32,
    snd_nxt: u32,
    /// Highest sequence number the gateway's window let us send.
    send_edge: u32,
    gateway_shift: u8,
    rcv_nxt: u32,
    /// Right edge of the window we advertised last; nothing may arrive beyond it.
    receive_edge: u32,
    window: usize,
    outgoing: Vec<u8>,
    acknowledged: usize,
    fin_sent: bool,
    received: Vec<u8>,
    saw_fin: bool,
    last_progress_ms: u64,
}

impl Peer {
    fn frame(&self, flags: u8, seq: u32, window: u16, data: &[u8]) -> Vec<u8> {
        let syn = flags & SYN != 0;
        let header = TcpHeader {
            src: GUEST_IP,
            dst: SERVER,
            sport: GUEST_PORT,
            dport: PORT,
            seq,
            ack: self.rcv_nxt,
            flags,
            window,
            advertise_mss: syn,
            window_shift: self.shift.filter(|_| syn),
        };
        guest_ip_frame(SERVER, IP_PROTO_TCP, &tcp_segment(&header, data))
    }

    /// Connects with `shift` in the SYN and `window` bytes to offer from then on.
    fn connect(gateway: &mut Gateway, shift: Option<u8>, window: usize, isn: u32) -> Peer {
        let mut peer = Peer {
            shift,
            stream: 0,
            snd_una: isn,
            snd_nxt: isn,
            send_edge: isn,
            gateway_shift: 0,
            rcv_nxt: 0,
            receive_edge: 0,
            window,
            outgoing: Vec::new(),
            acknowledged: 0,
            fin_sent: false,
            received: Vec::new(),
            saw_fin: false,
            last_progress_ms: 0,
        };
        let syn = peer.frame(SYN, isn, window.min(UNSCALED_WINDOW_MAX) as u16, &[]);
        gateway.from_guest(&syn, NOW_MS);
        peer.snd_nxt = isn.wrapping_add(1);
        peer.stream = FakeRemote::default().single_open(gateway);
        gateway.opened(peer.stream);
        let synack = drain_tcp(gateway).remove(0);
        assert_eq!((synack.flags, synack.ack), (SYN | ACK, peer.snd_nxt));
        let offered = offered_window_shift(&synack.options);
        assert_eq!(offered.is_some(), shift.is_some(), "only if we offered it");
        peer.gateway_shift = offered.unwrap_or(0);
        peer.snd_una = synack.ack;
        peer.send_edge = synack.ack.wrapping_add(u32::from(synack.window));
        peer.rcv_nxt = synack.seq.wrapping_add(1);
        let ack = peer.ack_frame();
        gateway.from_guest(&ack, NOW_MS);
        peer
    }

    fn window_field(&mut self) -> u16 {
        let field = (self.window >> self.shift.unwrap_or(0)) as u16;
        self.receive_edge = self
            .rcv_nxt
            .wrapping_add(u32::from(field) << self.shift.unwrap_or(0));
        field
    }

    fn ack_frame(&mut self) -> Vec<u8> {
        let window = self.window_field();
        self.frame(ACK, self.snd_nxt, window, &[])
    }

    /// Takes one segment and returns the ACK it causes, if any.
    fn take(&mut self, view: &TcpView, now_ms: u64) -> Option<Vec<u8>> {
        assert_eq!(view.flags & RST, 0, "the connection was reset");
        if view.flags & SYN != 0 {
            return Some(self.ack_frame());
        }
        if !seq_before(view.ack, self.snd_una) {
            let newly = view.ack.wrapping_sub(self.snd_una);
            assert!(!seq_before(self.snd_nxt, view.ack), "ACK of nothing sent");
            if newly > 0 {
                self.last_progress_ms = now_ms;
            }
            self.snd_una = view.ack;
            self.acknowledged = (self.acknowledged + newly as usize).min(self.outgoing.len());
            let edge = view
                .ack
                .wrapping_add(u32::from(view.window) << self.gateway_shift);
            // RFC 7323 section 2.4: rounding may take back less than one unit.
            assert!(
                (self.send_edge.wrapping_sub(edge) as i32) < (1 << self.gateway_shift),
                "the gateway shrank its window"
            );
            self.send_edge = edge;
        }
        let fin = view.flags & FIN != 0;
        if view.data.is_empty() && !fin {
            // A probe sits below what we expect and wants an answer.
            return seq_before(view.seq, self.rcv_nxt).then(|| self.ack_frame());
        }
        let end = view.seq.wrapping_add(view.data.len() as u32);
        assert!(
            !seq_before(self.receive_edge, end),
            "data beyond the window we advertised"
        );
        let skip = self.rcv_nxt.wrapping_sub(view.seq) as i32;
        if skip >= 0 && skip as usize <= view.data.len() && !self.saw_fin {
            self.received.extend(&view.data[skip as usize..]);
            self.rcv_nxt = end.wrapping_add(u32::from(fin));
            self.saw_fin = fin;
        }
        Some(self.ack_frame())
    }

    /// The segments the gateway's window allows now, our FIN last; all of them again when
    /// nothing was acknowledged for a while.
    fn transmit(&mut self, now_ms: u64, close: bool) -> Vec<Vec<u8>> {
        if self.snd_una != self.snd_nxt && now_ms >= self.last_progress_ms + RETRANSMIT_TIMEOUT_MS {
            self.snd_nxt = self.snd_una;
            self.fin_sent = false;
            self.last_progress_ms = now_ms;
        }
        let mut frames = Vec::new();
        let base = self.acknowledged;
        loop {
            let at = base + self.snd_nxt.wrapping_sub(self.snd_una) as usize;
            let allowed = self.send_edge.wrapping_sub(self.snd_nxt) as i32;
            if at >= self.outgoing.len() || allowed <= 0 {
                break;
            }
            let len = (self.outgoing.len() - at).min(allowed as usize).min(MSS);
            let window = self.window_field();
            let data = self.outgoing[at..at + len].to_vec();
            frames.push(self.frame(ACK | PSH, self.snd_nxt, window, &data));
            self.snd_nxt = self.snd_nxt.wrapping_add(len as u32);
        }
        let everything_sent =
            base + self.snd_nxt.wrapping_sub(self.snd_una) as usize == self.outgoing.len();
        if close && everything_sent && !self.fin_sent && !self.closed() {
            let window = self.window_field();
            frames.push(self.frame(FIN | ACK, self.snd_nxt, window, &[]));
            self.snd_nxt = self.snd_nxt.wrapping_add(1);
            self.fin_sent = true;
        }
        frames
    }

    fn closed(&self) -> bool {
        self.fin_sent && self.snd_una == self.snd_nxt
    }
}

/// Moves `down` bytes to the guest and `up` bytes from it at once, dropping one frame in
/// `one_in` each way (0: none), and closes both ends.
fn transfer(rng: &mut XorShift, one_in: usize, shift: Option<u8>, window: usize, large: bool) {
    const LEN: usize = 3_000_000;
    let mut gateway = user_net();
    gateway.set_large_segments(large);
    // Both directions cross 2^31 or 2^32 early in the transfer.
    gateway.isn = [0x7fff_0000u32, 0xfffe_0000, 1][rng.below(3)];
    let isn = [0x7fff_f000u32, 0xffff_f000, 1][rng.below(3)];
    let mut peer = Peer::connect(&mut gateway, shift, window, isn);
    let mut remote = FakeRemote::default();
    let down = rng.bytes(LEN);
    peer.outgoing = rng.bytes(LEN);
    let lost = |rng: &mut XorShift| one_in != 0 && rng.below(one_in) == 0;
    let (mut read, mut up) = (0, Vec::new());
    let (mut now_ms, mut remote_closed, mut done) = (0, false, false);
    for _ in 0..MAX_STEPS {
        now_ms += 1 + rng.below(3) as u64 * 20;
        for frame in peer.transmit(now_ms, true) {
            if !lost(rng) {
                gateway.from_guest(&frame, now_ms);
            }
        }
        // A driver that does not always take everything, so the gateway's window moves.
        let waiting = gateway.to_remote(peer.stream);
        let take = [waiting.len(), waiting.len() / 3, 0][rng.below(3)];
        up.extend_from_slice(&waiting[..take]);
        gateway.consumed(peer.stream, take);
        let room = gateway.room(peer.stream).min(LEN - read);
        assert!(room <= SEND_WINDOW_MAX.min(window));
        gateway.remote_data(peer.stream, &down[read..read + room]);
        read += room;
        if read == LEN && !remote_closed {
            gateway.remote_closed(peer.stream);
            remote_closed = true;
        }
        gateway.poll(now_ms);
        let closes = gateway.take_requests();
        done |= closes.contains(&GatewayRequest::Close {
            stream: peer.stream,
        });
        for view in drain_tcp(&mut gateway) {
            if lost(rng) || done {
                continue;
            }
            if let Some(ack) = peer.take(&view, now_ms)
                && !lost(rng)
            {
                gateway.from_guest(&ack, now_ms);
            }
        }
        if done {
            break;
        }
    }
    assert!(
        done,
        "stuck at {} down, {} up",
        peer.received.len(),
        up.len()
    );
    assert!(peer.received == down, "remote data arrived whole");
    assert!(up == peer.outgoing, "guest data arrived whole");
    let _ = remote.requests(&mut gateway);
}

#[test]
fn transfers_both_ways_arrive_whole_whatever_is_lost() {
    let mut rng = XorShift::new(FUZZ_SEED + 20);
    for one_in in [0, 50, 8] {
        for shift in [None, Some(0), Some(GUEST_SHIFT)] {
            for large in [false, true] {
                let window = match shift {
                    Some(GUEST_SHIFT) => 3 << 20,
                    _ => UNSCALED_WINDOW_MAX,
                };
                transfer(&mut rng, one_in, shift, window, large);
            }
        }
    }
}

#[test]
fn a_guest_that_offers_scaling_gets_a_large_window_both_ways() {
    let mut gateway = user_net();
    let mut peer = Peer::connect(&mut gateway, Some(GUEST_SHIFT), 4 << 20, 1000);
    assert_eq!(peer.gateway_shift, RECEIVE_WINDOW_SHIFT);
    peer.outgoing = vec![1; 1000];
    for frame in peer.transmit(0, false) {
        gateway.from_guest(&frame, NOW_MS);
    }
    gateway.poll(NOW_MS);
    let ack = drain_tcp(&mut gateway).remove(0);
    let window = usize::from(ack.window) << RECEIVE_WINDOW_SHIFT;
    assert!((RECEIVE_WINDOW_MAX - 1100..RECEIVE_WINDOW_MAX).contains(&window));
}

#[test]
fn the_window_field_of_a_syn_is_not_scaled() {
    let mut gateway = user_net();
    let guest = TcpGuest::new(GUEST_PORT, PORT, 1);
    let header = TcpHeader {
        src: GUEST_IP,
        dst: SERVER,
        sport: guest.sport,
        dport: guest.dport,
        seq: 1,
        ack: 0,
        flags: SYN,
        window: 500,
        advertise_mss: true,
        window_shift: Some(GUEST_SHIFT),
    };
    let syn = guest_ip_frame(SERVER, IP_PROTO_TCP, &tcp_segment(&header, &[]));
    gateway.from_guest(&syn, NOW_MS);
    let stream = FakeRemote::default().single_open(&mut gateway);
    gateway.opened(stream);
    let synack = drain_tcp(&mut gateway).remove(0);
    assert_eq!(usize::from(synack.window), UNSCALED_WINDOW_MAX);
    // Our SYN takes one of the 500.
    assert_eq!(gateway.room(stream), 499);
}

#[test]
fn a_guest_that_offers_no_scaling_gets_none() {
    let mut gateway = user_net();
    let peer = Peer::connect(&mut gateway, None, UNSCALED_WINDOW_MAX, 1000);
    assert_eq!(peer.gateway_shift, 0);
    assert_eq!(gateway.room(peer.stream), UNSCALED_WINDOW_MAX);
}

/// Sends as much as fits and has the guest acknowledge it; returns how much that was.
fn round_trip(gateway: &mut Gateway, peer: &mut Peer) -> usize {
    let room = gateway.room(peer.stream);
    gateway.remote_data(peer.stream, &vec![0; room]);
    gateway.poll(NOW_MS);
    assert_eq!(gateway.room(peer.stream), 0);
    for view in drain_tcp(gateway) {
        let ack = peer.take(&view, 0).unwrap();
        gateway.from_guest(&ack, NOW_MS);
    }
    room
}

/// Linux drops what its window allowed when the reader is slow, so a connection earns its way up
/// from the unscaled window, and a loss sends it halfway back.
#[test]
fn the_data_in_flight_grows_with_the_acks_and_halves_with_a_loss() {
    let mut gateway = user_net();
    let mut peer = Peer::connect(&mut gateway, Some(GUEST_SHIFT), 4 << 20, 1000);
    assert_eq!(round_trip(&mut gateway, &mut peer), UNSCALED_WINDOW_MAX);
    // The scrap that did not make a segment is still there.
    assert!(round_trip(&mut gateway, &mut peer) > 2 * (UNSCALED_WINDOW_MAX - MSS));
    while round_trip(&mut gateway, &mut peer) < SEND_WINDOW_MAX - MSS {}
    // Whatever is left over, and ten bytes that are lost.
    gateway.poll(NOW_MS);
    for view in drain_tcp(&mut gateway) {
        gateway.from_guest(&peer.take(&view, 0).unwrap(), NOW_MS);
    }
    gateway.remote_data(peer.stream, &[0; 10]);
    gateway.poll(NOW_MS);
    drain(&mut gateway);
    let now_ms = gateway.next_timeout_ms().expect("data is in flight");
    assert_eq!(now_ms, RETRANSMIT_TIMEOUT_MS);
    gateway.poll(now_ms);
    let repeated = drain_tcp(&mut gateway).remove(0);
    assert_eq!(repeated.data, [0; 10]);
    let ack = peer.take(&repeated, 0).unwrap();
    gateway.from_guest(&ack, now_ms);
    gateway.poll(now_ms);
    assert_eq!(gateway.next_timeout_ms(), None);
    let halved = SEND_WINDOW_MAX / 2 - MSS..=SEND_WINDOW_MAX / 2;
    assert!(halved.contains(&gateway.room(peer.stream)));
}

/// A scrap of window is not worth a segment while an ACK is on its way.
#[test]
fn the_last_bytes_of_a_window_wait_for_an_ack() {
    let mut gateway = user_net();
    let window = 2 * MSS + 100;
    let mut peer = Peer::connect(&mut gateway, None, window, 1000);
    gateway.remote_data(peer.stream, &[0; 10 * MSS]);
    gateway.poll(NOW_MS);
    let views = drain_tcp(&mut gateway);
    let lengths: Vec<usize> = views.iter().map(|view| view.data.len()).collect();
    assert_eq!(lengths, [MSS, MSS]);
    for view in &views {
        gateway.from_guest(&peer.take(view, 0).unwrap(), NOW_MS);
    }
    gateway.poll(NOW_MS);
    assert_eq!(drain_tcp(&mut gateway).len(), 2);
}

/// The guest's claim of a gibibyte is not a reason to buffer one.
#[test]
fn room_is_bounded_whatever_window_the_guest_claims() {
    let mut gateway = user_net();
    let window = UNSCALED_WINDOW_MAX << TCP_WINDOW_SHIFT_MAX;
    let mut peer = Peer::connect(&mut gateway, Some(TCP_WINDOW_SHIFT_MAX), window, 1000);
    for _ in 0..100 {
        assert!(round_trip(&mut gateway, &mut peer) <= SEND_WINDOW_MAX);
    }
}

/// One ACK for a whole window after a loss: the product in `grow_send_limit` needs more than the
/// 32 bits of the web build's `usize`.
#[test]
fn an_ack_of_a_whole_window_grows_the_limit_by_at_most_a_segment() {
    let mut gateway = user_net();
    Peer::connect(&mut gateway, Some(GUEST_SHIFT), SEND_WINDOW_MAX, 1000);
    let flow = gateway.tcp.flows.values_mut().next().unwrap();
    for limit in [UNSCALED_WINDOW_MAX, SEND_WINDOW_MAX / 2] {
        flow.set_congestion_avoidance(limit);
        flow.grow_send_limit(limit);
        assert_eq!(flow.send_limit(), limit + LARGE_SEGMENT_DATA_MAX);
    }
}

/// Connections opened one after the other, all kept: each window is taken from what is left.
#[test]
fn the_receive_windows_of_all_connections_stay_within_their_budget() {
    let mut gateway = user_net();
    let connect = |gateway: &mut Gateway, port: usize| {
        let header = TcpHeader {
            src: GUEST_IP,
            dst: SERVER,
            sport: GUEST_PORT + port as u16,
            dport: PORT,
            seq: 1000,
            ack: 0,
            flags: SYN,
            window: UNSCALED_WINDOW_MAX as u16,
            advertise_mss: true,
            window_shift: Some(GUEST_SHIFT),
        };
        let frame = guest_ip_frame(SERVER, IP_PROTO_TCP, &tcp_segment(&header, &[]));
        gateway.from_guest(&frame, NOW_MS + port as u64);
    };
    let total =
        |gateway: &Gateway| -> usize { gateway.tcp.flows.values().map(|f| f.receive_window).sum() };
    for port in 0..MAX_TCP_FLOWS {
        connect(&mut gateway, port);
    }
    assert_eq!(gateway.tcp.flows.len(), MAX_TCP_FLOWS);
    let least = MAX_TCP_FLOWS * UNSCALED_WINDOW_MAX;
    assert!(total(&gateway) <= RECEIVE_WINDOW_BUDGET + least);
    // What a closed connection held goes to the next ones.
    let keys: Vec<_> = gateway.tcp.flows.keys().copied().collect();
    for key in &keys {
        gateway.tcp.remove(key);
    }
    connect(&mut gateway, 0);
    assert_eq!(total(&gateway), RECEIVE_WINDOW_MAX);
}

#[test]
fn a_lost_window_update_is_asked_for_again() {
    let mut gateway = user_net();
    let mut peer = Peer::connect(&mut gateway, Some(GUEST_SHIFT), 1 << 20, 1000);
    peer.window = 0;
    gateway.from_guest(&peer.ack_frame(), NOW_MS);
    gateway.remote_data(peer.stream, b"waiting");
    gateway.poll(NOW_MS);
    assert!(drain(&mut gateway).is_empty(), "the window is closed");
    // The update that opens it is lost; the probe makes the guest repeat it.
    peer.window = 1 << 20;
    gateway.poll(RETRANSMIT_TIMEOUT_MS);
    let probe = drain_tcp(&mut gateway).remove(0);
    assert!(probe.data.is_empty());
    let answer = peer.take(&probe, 0).expect("a probe is answered");
    gateway.from_guest(&answer, RETRANSMIT_TIMEOUT_MS);
    gateway.poll(RETRANSMIT_TIMEOUT_MS);
    assert_eq!(drain_tcp(&mut gateway)[0].data, b"waiting");
}

#[test]
fn three_duplicate_acks_repeat_the_lost_segment_at_once() {
    let mut gateway = user_net();
    let mut peer = Peer::connect(&mut gateway, Some(GUEST_SHIFT), 1 << 20, 1000);
    let data = splitmix_bytes(5, 10 * MSS);
    gateway.remote_data(peer.stream, &data);
    gateway.poll(NOW_MS);
    for view in drain_tcp(&mut gateway).iter().skip(1) {
        let ack = peer.take(view, 0).unwrap();
        gateway.from_guest(&ack, NOW_MS);
    }
    gateway.poll(NOW_MS);
    let repeated = drain_tcp(&mut gateway);
    assert_eq!(repeated.len(), 1, "one segment, once");
    assert_eq!(repeated[0].data, data[..MSS]);
}

/// The option parser faces the guest's bytes.
#[test]
fn window_scale_options_are_parsed_and_clamped() {
    assert_eq!(offered_window_shift(&[]), None);
    assert_eq!(offered_window_shift(&[TCP_OPT_NOP, 3, 3, 7]), Some(7));
    assert_eq!(offered_window_shift(&[2, 4, 5, 0xb4, 1, 3, 3, 0]), Some(0));
    assert_eq!(
        offered_window_shift(&[3, 3, 255]),
        Some(TCP_WINDOW_SHIFT_MAX)
    );
    for malformed in [&[3][..], &[3, 3], &[3, 2], &[3, 4, 1, 1], &[3, 0, 1]] {
        assert_eq!(offered_window_shift(malformed), None, "{malformed:?}");
    }
}
