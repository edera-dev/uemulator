//! What keeps a connection, and the host, alive when the guest probes, repeats itself, starts
//! over or floods.

use super::tcp::*;
use super::*;
use crate::gateway::tcp::MAX_TCP_FLOWS;
use crate::gateway::udp::UDP_PENDING_LIMIT;

const PORT: u16 = 8080;
const GUEST_PORT: u16 = 5000;
const GUEST_ISN: u32 = 1000;
/// More frames than a guest that reads nothing may make the gateway hold.
const FLOOD: usize = 20_000;
const HELD_FRAMES_MAX: usize = 4 * OUT_QUEUE_LIMIT;

fn connected() -> (Gateway, FakeRemote, TcpGuest) {
    let (mut gateway, mut remote) = user_net_with_remote();
    let mut guest = TcpGuest::new(GUEST_PORT, PORT, GUEST_ISN);
    handshake(&mut gateway, &mut remote, &mut guest);
    (gateway, remote, guest)
}

/// Linux's keepalive and zero-window probes are empty segments one byte before the window
/// (`tcp_xmit_probe_skb`), and it drops the connection when enough go unanswered.
#[test]
fn a_keepalive_probe_is_answered() {
    let (mut gateway, _, mut guest) = connected();
    guest.seq = guest.seq.wrapping_sub(1);
    guest.send(&mut gateway, ACK, &[]);
    let answers = drain_tcp(&mut gateway);
    assert_eq!(answers.len(), 1);
    assert_eq!(
        (answers[0].flags, answers[0].ack),
        (ACK, GUEST_ISN.wrapping_add(1))
    );
}

#[test]
fn a_plain_ack_is_not_answered() {
    let (mut gateway, _, mut guest) = connected();
    guest.send(&mut gateway, ACK, &[]);
    gateway.poll(NOW_MS);
    assert!(drain(&mut gateway).is_empty());
}

#[test]
fn data_after_the_guests_fin_never_reaches_the_remote() {
    let (mut gateway, mut remote, mut guest) = connected();
    guest.send_with_fin(&mut gateway, b"end");
    guest.send(&mut gateway, ACK | PSH, b"more");
    guest.send_with_fin(&mut gateway, b"again");
    assert_eq!(remote.take_written(&mut gateway, guest.stream), b"end");
    let after_fin = GUEST_ISN.wrapping_add(1 + 3 + 1);
    gateway.poll(NOW_MS);
    assert!(
        drain_tcp(&mut gateway)
            .iter()
            .all(|view| view.ack == after_fin)
    );
}

/// A guest that reset without closing (a crash, a reboot) reuses its first ephemeral ports. Its
/// SYN must not be swallowed by the old flow: the challenge ACK (RFC 5961 section 4) makes it
/// reset the old one, and its next SYN connects.
#[test]
fn a_syn_from_a_guest_that_started_over_replaces_the_old_flow() {
    let (mut gateway, mut remote, old) = connected();
    let mut guest = TcpGuest::new(GUEST_PORT, PORT, 0x7777_0000);
    guest.send(&mut gateway, SYN, &[]);
    let challenge = drain_tcp(&mut gateway).remove(0);
    assert_eq!(challenge.flags, ACK);
    // RFC 793: an unacceptable ACK in SYN-SENT is answered with a RST at its ack number.
    let mut reset = TcpGuest::new(GUEST_PORT, PORT, challenge.ack);
    reset.send(&mut gateway, RST, &[]);
    remote.requests(&mut gateway);
    assert!(remote.is_closed(old.stream));
    let mut retry = TcpGuest::new(GUEST_PORT, PORT, 0x7777_0000);
    handshake(&mut gateway, &mut remote, &mut retry);
    assert_ne!(retry.stream, old.stream);
}

/// A guest whose connect was given up while the driver still opened the stream sends a SYN of a
/// new connection on the same ports.
#[test]
fn a_new_syn_while_opening_is_the_one_acknowledged() {
    let (mut gateway, mut remote) = user_net_with_remote();
    TcpGuest::new(GUEST_PORT, PORT, GUEST_ISN).send(&mut gateway, SYN, &[]);
    let stream = remote.single_open(&mut gateway);
    TcpGuest::new(GUEST_PORT, PORT, 9000).send(&mut gateway, SYN, &[]);
    gateway.opened(stream);
    let synack = drain_tcp(&mut gateway).remove(0);
    assert_eq!((synack.flags, synack.ack), (SYN | ACK, 9001));
}

#[test]
fn a_guest_that_reads_nothing_cannot_grow_the_queue_without_bound() {
    let ping = guest_ip_frame(
        GATEWAY_IP,
        IP_PROTO_ICMP,
        &echo_request_payload(1, 1, b"ping"),
    );
    let arp = arp_request_frame(GUEST_MAC, GUEST_IP, GATEWAY_IP);
    let discover = dhcp_discover_frame();
    for frame in [ping, arp, discover] {
        let mut gateway = user_net();
        for _ in 0..FLOOD {
            gateway.from_guest(&frame, NOW_MS);
        }
        assert!(gateway.out.len() <= HELD_FRAMES_MAX);
    }
    // Resets for segments of no flow, then duplicate ACKs, then ACKs owed for new data.
    let (mut gateway, mut remote, mut guest) = connected();
    let mut stray = TcpGuest::new(1, 2, 3);
    for _ in 0..FLOOD {
        stray.send(&mut gateway, ACK, &[]);
        guest.seq = guest.seq.wrapping_sub(1);
        guest.send(&mut gateway, ACK, b"x");
        guest.send(&mut gateway, ACK, b"y");
        remote.take_written(&mut gateway, guest.stream);
        gateway.poll(NOW_MS);
    }
    assert!(gateway.out.len() <= HELD_FRAMES_MAX);
}

/// Every flow is a host socket and a thread connecting it, so a guest scanning ports must not
/// have as many as it likes.
#[test]
fn the_tcp_flow_table_is_bounded_and_the_least_recent_flow_makes_room() {
    let (mut gateway, mut remote) = user_net_with_remote();
    let mut first = TcpGuest::new(1, PORT, GUEST_ISN);
    let mut busy = TcpGuest::new(2, PORT, GUEST_ISN);
    handshake(&mut gateway, &mut remote, &mut first);
    handshake(&mut gateway, &mut remote, &mut busy);
    let mut now_ms = 0;
    for sport in 3..5000 {
        now_ms += 1;
        gateway.poll(now_ms);
        busy.send_at(&mut gateway, now_ms, ACK, &[]);
        TcpGuest::new(sport, PORT, GUEST_ISN).send_at(&mut gateway, now_ms, SYN, &[]);
        remote.requests(&mut gateway);
        drain(&mut gateway);
    }
    assert!(remote.live_streams().len() <= MAX_TCP_FLOWS);
    assert!(remote.is_closed(first.stream));
    assert!(!remote.is_closed(busy.stream), "still in use");
}

#[test]
fn datagrams_waiting_for_a_stream_are_bounded_in_bytes() {
    let (mut gateway, mut remote) = user_net_with_remote();
    let datagram = vec![0u8; 60_000];
    for _ in 0..UDP_PENDING_LIMIT {
        gateway.from_guest(&udp_frame(4000, SERVER, 53, &datagram), NOW_MS);
    }
    let stream = remote.single_open(&mut gateway);
    gateway.opened(stream);
    let held: usize = remote
        .drain_datagrams(&mut gateway, stream)
        .iter()
        .map(Vec::len)
        .sum();
    assert!((60_000..=512 * 1024).contains(&held), "{held}");
}
