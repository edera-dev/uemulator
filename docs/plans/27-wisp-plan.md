# Wisp Internet for Web Guests Implementation Plan

**Status:** done (the task-by-task plan for `27-wisp.md`, where the results are recorded). Its checkboxes were not ticked as the work landed.

**Goal:** Web guests reach TCP and UDP hosts (so `apk update` and `apk add` work) through a Wisp server, using one user-mode gateway in the library that the CLI shares.

**Architecture:** usernet's protocol engine moves into the library as a sans-I/O `Gateway` (frames in and out, stream requests out, stream events in, time passed as milliseconds). The CLI drives it with host sockets; the web worker drives it with a library `WispClient` whose WebSocket lives on the page and reaches the worker through a never-dropping shared ring. The segment's DHCP starts handing out 10.0.2.2 as router and DNS.

**Tech Stack:** Rust (`no_std` + `alloc` library, wasm32 web crate), JavaScript (page and worker, Node 26 for scripts), Python 3 stdlib (`serve.py`).

**Spec:** `docs/plans/27-wisp.md`

## Global Constraints

- The library is `no_std` + `alloc` under `cfg(freestanding)` (`use crate::prelude::*`), has no third-party dependency without `jit`, never touches stdio, never panics on guest or server input, holds no global mutable state, reads no clock (every time-dependent call takes `now_ms: u64`).
- `lib.rs` is the whole public API; new types are exported there and everything else is `pub(crate)`.
- No magic constants: protocol numbers, offsets, sizes and timeouts are named `const`s at the narrowest scope.
- Comments per `CLAUDE.md`: only what is surprising, terse, for the next maintainer.
- Before every commit: `./hack/autofix.sh`, then fix by hand anything left; `cargo clippy --release --all-targets` and `cargo clippy --release --target wasm32-unknown-unknown -p uemulator-web` print zero warnings.
- Fixing a bug: failing test first. Unit tests use no network and nothing under `~/.uemulator`.
- CLI bulk TCP must stay within noise of 652 MB/s down and 748 MB/s up (`ubench net`, `docs/plans/23-guest-io-perf.md` round 2).
- Wisp stream bytes are never dropped or reordered anywhere between the WebSocket and the gateway; Ethernet frames may be.
- Wisp v1 only (`MercuryWorkshop/wisp-protocol` `protocol.md`); packet type 5 is ignored.
- Constants fixed here: default resolver `1.1.1.1:53`; `WISP_DATA_MAX` 16384 bytes per DATA payload; reconnect backoff 1 s doubling to 30 s; Wisp handshake timeout (no initial CONTINUE) 10 s; wisp ring 1 MiB; largest wisp ring record 256 KiB.

## Review Focus

- A Wisp server sends DATA, CONTINUE or CLOSE for a stream the client never opened or already closed (v86 throws on this): ignored, nothing else disturbed. Test in Task 8.
- The WebSocket drops in the middle of a download: every open stream is reset to the guest, opens fail fast until it reconnects, and a new connection after reconnecting works. Tests in Task 8 (client) and Task 12 (end to end).
- The URL points at something that accepts the WebSocket but never sends the initial CONTINUE (a non-Wisp endpoint): queued opens fail after the 10 s handshake timeout instead of hanging the guest's connects forever. Test in Task 8.
- A burst of server data larger than the 1 MiB ring while the worker is busy: the page queues and nothing is lost. Test in Task 12 (an 8 MiB download compared by SHA-256).
- The server closes a stream (0x02) while the gateway still holds data the guest's window has not taken: the guest gets all the data, then the FIN. Test in Task 3.

---

## File Structure

Library (`crates/uemulator/src/`):
- `gateway/mod.rs`: `Gateway`, config and policy, the stream request/event API, frame dispatch.
- `gateway/wire.rs`: checksums, Ethernet/IPv4/UDP/TCP builders and parsers, fragmentation (moved from usernet). Not merged with `segment/packet.rs` in this work.
- `gateway/dhcp.rs`: usernet's single-address DHCP server (moved).
- `gateway/udp.rs`: UDP flows.
- `gateway/tcp.rs`: TCP flows.
- `gateway/dns_tcp.rs`: DNS over TCP when the backend refuses UDP to the resolver.
- `gateway/tests/{mod.rs,wire.rs,link.rs,dhcp.rs,udp.rs,tcp.rs,segment_policy.rs}`: tests and the `FakeRemote` helper.
- `wisp/mod.rs`: `WispClient`. `wisp/packet.rs`: codec. `wisp/tests.rs`.
- `segment/dhcp.rs`: router and DNS options.
- `lib.rs`: exports.

CLI: `crates/uemulator-cli/src/usernet.rs` becomes the socket driver; `usernet/tests.rs` keeps only socket tests.

Web: `crates/uemulator-web/src/lib.rs` (NetLink, `uw_set_wisp`, host imports), `www/protocol.js` (ring layout), `www/wisp.js` (new: page connection and ring writer, worker sender), `www/worker.js`, `www/main.js`, `www/index.html`.

Scripts: `hack/web/serve.py`, `hack/web/test_serve.py` (new), `hack/web.sh`, `hack/wasm/segment.mjs`, `hack/wasm/segment_machine.mjs`, `hack/wasm/wisp.mjs` (new).

Docs: `docs/plans/27-wisp.md`, `13-web.md`, `11-storage-net-console.md`, `10-milestones.md`, `23-guest-io-perf.md`, `CLAUDE.md`.

Deviation from the spec, decided here: `hack/wasm/boot.mjs` has no network at all, so `--wisp` goes on the segment scripts and the new `wisp.mjs`, not on `boot.mjs`. Task 13 corrects the spec's line.

---

### Task 1: Gateway skeleton, wire codecs, ARP, ICMP, DHCP

**Files:**
- Create: `crates/uemulator/src/gateway/{mod.rs,wire.rs,dhcp.rs}`, `gateway/tests/{mod.rs,wire.rs,link.rs,dhcp.rs}`
- Modify: `crates/uemulator/src/lib.rs` (`mod gateway;`, exports)
- Source of moved code: `crates/uemulator-cli/src/usernet.rs:41-665` (constants, checksums, builders, parsers, DHCP); tests from `usernet/tests.rs` modules `checksum_and_codecs`, `parsing`, `link_and_network_layer`, `dhcp`. Usernet itself is untouched until Task 4.

**Interfaces:**
- Produces (exported from `lib.rs`):
  - `pub struct Endpoint { pub address: [u8; 4], pub port: u16 }` (`Copy, Eq, Debug`)
  - `pub enum GatewayPolicy { UserNet { dns: Endpoint }, Segment { resolver: Endpoint } }`. `UserNet`: proxy-ARP for the whole subnet except the guest, serves DHCP for 10.0.2.15, 10.0.2.2 maps to 127.0.0.1, `10.0.2.3:53` maps to `dns`. `Segment`: no ARP, no DHCP, terminates only off-subnet destinations and `10.0.2.2:53`, which maps to `resolver`.
  - `pub struct GatewayConfig { pub policy: GatewayPolicy, pub isn_seed: u32 }`
  - `pub struct GuestFrame { pub bytes: Vec<u8>, pub segment_size: Option<u16> }` (usernet's `OutFrame`)
  - `impl Gateway { pub fn new(config: GatewayConfig) -> Gateway; pub fn from_guest(&mut self, frame: &[u8], now_ms: u64); pub fn pop_for_guest(&mut self) -> Option<GuestFrame>; pub fn requeue_for_guest(&mut self, frame: GuestFrame); pub fn takes_frame(&self, frame: &[u8]) -> bool; pub fn set_large_segments(&mut self, on: bool) }`
  - `takes_frame`: `UserNet` always true; `Segment` true only for an IPv4 frame to the gateway MAC `52:55:0a:00:02:02` whose destination is off 10.0.2.0/24, or TCP/UDP to 10.0.2.2 port 53.
  - Constants stay as in usernet: gateway 10.0.2.2 / `52:55:0a:00:02:02`, DNS 10.0.2.3, guest 10.0.2.15, MSS 1460, lease 86400 s.

- [ ] **Step 1: Move the codec, parsing, link-layer and DHCP tests** into `gateway/tests/{wire,link,dhcp}.rs`, unchanged except: `UserNet::new()` becomes `Gateway::new(GatewayConfig { policy: GatewayPolicy::UserNet { dns: Endpoint { address: [1, 1, 1, 1], port: 53 } }, isn_seed: 1 })` (a `user_net()` helper in `tests/mod.rs`); `Instant` arguments become `now_ms`; `drain` uses `pop_for_guest`. Drop `system_dns`/`first_ipv4_nameserver` tests (they stay in the CLI). Add:

```rust
#[test]
fn segment_policy_takes_only_off_subnet_and_dns_frames() {
    let gateway = segment_gateway(); // policy Segment, resolver 1.1.1.1:53
    assert!(gateway.takes_frame(&tcp_syn_frame(GATEWAY_MAC, [93, 184, 216, 34], 80)));
    assert!(gateway.takes_frame(&udp_frame_to(GATEWAY_MAC, [10, 0, 2, 2], 53)));
    assert!(!gateway.takes_frame(&udp_frame_to(GATEWAY_MAC, [10, 0, 2, 2], 67)));
    assert!(!gateway.takes_frame(&tcp_syn_frame(OTHER_GUEST_MAC, [10, 0, 2, 16], 22)));
    assert!(!gateway.takes_frame(&arp_request_frame(GUEST_MAC, [10, 0, 2, 15], [10, 0, 2, 2])));
}

#[test]
fn segment_policy_answers_no_arp_and_no_dhcp() {
    let mut gateway = segment_gateway();
    gateway.from_guest(&arp_request_frame(GUEST_MAC, [10, 0, 2, 15], [10, 0, 2, 2]), 0);
    gateway.from_guest(&dhcp_discover_frame(), 0);
    assert!(gateway.pop_for_guest().is_none());
}
```

- [ ] **Step 2: Run** `cargo test --release -p uemulator gateway::` — expected: does not compile (no `gateway` module).
- [ ] **Step 3: Implement** the module: move the code from usernet with the names above, `std` collections replaced by `alloc`/`BTreeMap` where `HashMap` was used (no hasher in `no_std`), time as `u64` ms, ISN from `isn_seed`.
- [ ] **Step 4: Run** `cargo test --release -p uemulator gateway::` and `cargo test --release -p uemulator --no-default-features gateway::` — expected: PASS. `cargo build --release --target wasm32-unknown-unknown -p uemulator-web` — expected: builds.
- [ ] **Step 5: Commit** (`./hack/autofix.sh`, zero clippy warnings) — `gateway: move usernet's wire codecs, ARP, ICMP and DHCP into the library`

### Task 2: Gateway UDP flows over streams

**Files:**
- Create: `crates/uemulator/src/gateway/udp.rs`, `gateway/tests/udp.rs`; add `FakeRemote` to `gateway/tests/mod.rs`
- Modify: `gateway/mod.rs`
- Source: `usernet.rs` `udp_in`, `UdpFlow`, the UDP half of `poll_at`; tests from `usernet/tests.rs` `udp_nat`.

**Interfaces:**
- Consumes: Task 1's `Gateway`, `Endpoint`, `GatewayPolicy`.
- Produces (exported):
  - `pub type StreamId = u32;` allocated by the gateway, never 0, increasing, never reused while live.
  - `pub enum StreamKind { Tcp, Udp }`
  - `pub enum GatewayRequest { Open { stream: StreamId, kind: StreamKind, target: Endpoint }, Datagram { stream: StreamId, data: Vec<u8> }, ShutdownWrite { stream: StreamId }, Close { stream: StreamId } }`
  - `impl Gateway { pub fn take_requests(&mut self) -> Vec<GatewayRequest>; pub fn opened(&mut self, stream: StreamId); pub fn failed(&mut self, stream: StreamId); pub fn remote_data(&mut self, stream: StreamId, data: &[u8]); pub fn remote_closed(&mut self, stream: StreamId); pub fn reset(&mut self, stream: StreamId); pub fn poll(&mut self, now_ms: u64) }`
  - UDP: the first datagram of a flow yields `Open { kind: Udp }` then `Datagram`; later ones `Datagram` only (datagrams before `opened` are queued and released on `opened`). `remote_data` on a UDP stream is one datagram to the guest. An idle flow (60 000 ms, no traffic either way) or an evicted one (128 flows) yields `Close`. `failed` on a UDP flow drops it and answers the guest with ICMP port unreachable (type 3 code 3, quoting the original IP header and 8 bytes).
  - `GatewayRequest`, `StreamKind` and `Endpoint` derive `Clone, PartialEq, Eq, Debug`.
  - Test helper `FakeRemote` (in `gateway/tests/mod.rs`, shared by Tasks 2-5 and 8): takes the gateway's requests and keeps them per stream; `single_open(&mut Gateway) -> StreamId` and `single_open_detail(&mut Gateway) -> (StreamId, StreamKind, Endpoint)` assert exactly one new `Open`; `requests(&mut Gateway) -> Vec<GatewayRequest>`; `datagrams(stream)`, `drain_datagrams(&mut Gateway, stream) -> Vec<Vec<u8>>`. Constructors `user_net_with_remote()` and `segment_with_remote()` return `(Gateway, FakeRemote)`.

- [ ] **Step 1: Port the `udp_nat` tests** to `gateway/tests/udp.rs` against `FakeRemote` instead of loopback sockets (same names, same assertions on frames; "reaches the host" becomes "the `Datagram` request carries the bytes and the target"). Add:

```rust
#[test]
fn a_refused_udp_flow_answers_with_port_unreachable() {
    let (mut gateway, mut remote) = user_net_with_remote();
    gateway.from_guest(&udp_frame(4000, [93, 184, 216, 34], 9999, b"hi"), 0);
    let stream = remote.single_open(&mut gateway);
    gateway.failed(stream);
    let icmp = icmp_view(&drain(&mut gateway)[0]);
    assert_eq!((icmp.kind, icmp.code), (3, 3));
    assert_eq!(icmp.quoted_destination_port, 9999);
}

#[test]
fn datagrams_before_open_are_released_on_open_in_order() {
    let (mut gateway, mut remote) = user_net_with_remote();
    gateway.from_guest(&udp_frame(4000, [8, 8, 8, 8], 53, b"one"), 0);
    gateway.from_guest(&udp_frame(4000, [8, 8, 8, 8], 53, b"two"), 0);
    let stream = remote.single_open(&mut gateway);
    assert!(remote.datagrams(stream).is_empty());
    gateway.opened(stream);
    assert_eq!(remote.drain_datagrams(&mut gateway, stream), [b"one".to_vec(), b"two".to_vec()]);
}
```

- [ ] **Step 2: Run** `cargo test --release -p uemulator gateway::tests::udp` — expected: FAIL (no stream API).
- [ ] **Step 3: Implement** UDP flows in `gateway/udp.rs` behind the API above.
- [ ] **Step 4: Run** `cargo test --release -p uemulator gateway::` — expected: PASS.
- [ ] **Step 5: Commit** — `gateway: UDP flows as streams`

### Task 3: Gateway TCP flows over streams

**Files:**
- Create: `crates/uemulator/src/gateway/tcp.rs`, `gateway/tests/tcp.rs`
- Modify: `gateway/mod.rs`
- Source: `usernet.rs` `tcp_in`, `send_reset`, `TcpFlow`, `poll_at`'s TCP half, `tcp_service_order`; tests from `usernet/tests.rs` `tcp`, `large_segments`, `robustness`.

**Interfaces:**
- Consumes: Task 2's request/event API.
- Produces (exported):
  - A guest SYN to a new flow yields `Open { kind: Tcp }`; `opened` sends the SYN-ACK; `failed` sends RST|ACK and drops the flow.
  - `impl Gateway { pub fn to_remote(&self, stream: StreamId) -> &[u8]; pub fn consumed(&mut self, stream: StreamId, bytes: usize); pub fn room(&self, stream: StreamId) -> usize; pub fn interest(&self) -> Vec<(StreamId, StreamInterest)> }`
  - `pub struct StreamInterest { pub read: bool, pub write: bool }` (`read`: `room > 0` and the guest queue is under its limit; `write`: `to_remote` is non-empty).
  - `to_remote` is the first contiguous run of guest bytes waiting (empty when none); the advertised window is 65535 minus all waiting bytes.
  - `room`: how many remote bytes the gateway will accept now for the stream (guest window minus in flight minus buffered, 0 for unknown streams). `remote_data` beyond `room` is still accepted and buffered (a Wisp server cannot be held back).
  - `poll(now_ms)` moves buffered remote data to the guest within its window and the per-poll frame budget (512 queued frames), round-robin, sends window updates, and emits `remote_closed`'s FIN only after the buffered data.
  - Guest FIN yields `ShutdownWrite` once `to_remote` is empty. Both directions done (guest FIN, remote closed, our FIN acknowledged) yields `Close`. Guest RST yields `Close` at once. `reset` sends RST|ACK to the guest and drops the flow without a `Close`.

- [ ] **Step 1: Port the `tcp`, `large_segments` and `robustness` tests** to `gateway/tests/tcp.rs` against `FakeRemote` (host socket reads become `remote_data`, host writes become `to_remote`/`consumed`, a refused host connect becomes `failed`, host close becomes `remote_closed`). Add:

```rust
#[test]
fn a_remote_close_waits_for_buffered_data_before_the_fin() {
    let (mut gateway, mut remote, mut guest) = established(/* guest window */ 1000);
    gateway.remote_data(guest.stream, &[7u8; 5000]);
    gateway.remote_closed(guest.stream);
    let mut received = Vec::new();
    loop {
        gateway.poll(0);
        let segments = guest.receive(&mut gateway);
        if segments.iter().any(|s| s.flags & FIN != 0) { break; }
        received.extend(segments.iter().flat_map(|s| s.data.clone()));
        guest.ack_all(&mut gateway);
    }
    assert_eq!(received, vec![7u8; 5000]);
}

#[test]
fn remote_data_beyond_room_is_kept_not_dropped() {
    let (mut gateway, _, mut guest) = established(1000);
    assert_eq!(gateway.room(guest.stream), 1000);
    gateway.remote_data(guest.stream, &[1u8; 200_000]);
    assert_eq!(guest.read_all(&mut gateway).len(), 200_000);
}

#[test]
fn guest_fin_asks_for_shutdown_write_after_pending_bytes() {
    let (mut gateway, mut remote, mut guest) = established(65535);
    guest.send_with_fin(&mut gateway, b"tail");
    assert!(!remote.requests(&mut gateway).contains(&GatewayRequest::ShutdownWrite { stream: guest.stream }));
    assert_eq!(gateway.to_remote(guest.stream), b"tail");
    gateway.consumed(guest.stream, 4);
    gateway.poll(0);
    assert!(remote.requests(&mut gateway).contains(&GatewayRequest::ShutdownWrite { stream: guest.stream }));
}
```

- [ ] **Step 2: Run** `cargo test --release -p uemulator gateway::tests::tcp` — expected: FAIL.
- [ ] **Step 3: Implement** `gateway/tcp.rs` behind the API above, preserving usernet's sequence handling, window rule, duplicate ACK on a gap, round-robin cursor and large-segment emission.
- [ ] **Step 4: Run** `cargo test --release -p uemulator gateway::` and `--no-default-features` — expected: PASS.
- [ ] **Step 5: Commit** — `gateway: TCP flows as streams`

### Task 4: The CLI drives the library gateway

**Files:**
- Modify: `crates/uemulator-cli/src/usernet.rs` (keeps `spawn`, `deliver`, `system_dns`, `first_ipv4_nameserver`, the connect threads, the wake pair, `poll(2)`; everything Tasks 1-3 moved is deleted), `crates/uemulator-cli/src/netgw.rs` (imports `GATEWAY_IP`, `GATEWAY_MAC`, `internet_checksum` from usernet: give it its own constants or export them from the library), `usernet/tests.rs` (keeps `original_scenarios`, and the socket-level tests `the_gateway_address_reaches_host_loopback_and_replies_come_from_it`, `dns_queries_are_forwarded_to_the_host_nameserver_and_answered_from_the_dns_address`, `tcp_to_the_gateway_address_reaches_host_loopback`, `connection_refused_by_the_host_resets_the_guest`, `full_duplex_echo_survives_a_close_from_both_ends`, the nameserver tests).
- Modify: `docs/plans/23-guest-io-perf.md` (results)

**Interfaces:**
- Consumes: the whole `Gateway` API from Tasks 1-3 with `GatewayPolicy::UserNet { dns: <system_dns()> }` and `isn_seed` from `SystemTime` subsecond nanos.
- Driver loop per wake: guest frames into `from_guest(now_ms)`; `set_large_segments(net.guest_takes_tcp_segments())`; handle `take_requests` (`Open` starts a connect thread or binds a connected UDP socket; `Datagram` sends; `ShutdownWrite` shuts down write; `Close` drops the socket); finished connects call `opened`/`failed`; for each `interest()` entry read at most `room(stream)` bytes into `remote_data` (EOF to `remote_closed`, error to `reset`) and write `to_remote` then `consumed`; `poll(now_ms)`; `deliver` with `pop_for_guest`/`requeue_for_guest`; the `poll(2)` set comes from `interest()`.

- [ ] **Step 1: Run the kept tests before the change** — `cargo test --release -p uemulator-cli usernet` — expected: PASS (baseline).
- [ ] **Step 2: Measure the baseline**: build `target/release/uemulator` at HEAD and copy it to `target/usernet-before`; boot an installed Alpine machine and run `python3 hack/perf/guest/ab.py hack/perf/guest/all.txt 3 before=target/usernet-before -- <machine>` with `netsrv.py` on the host; note `net rx / tx`.
- [ ] **Step 3: Rewrite usernet as the driver** described above and delete the moved code and tests.
- [ ] **Step 4: Run** `cargo test --release -p uemulator-cli` — expected: PASS.
- [ ] **Step 5: Measure after**: `ab.py hack/perf/guest/all.txt 3 before=target/usernet-before after=target/release/uemulator -- <machine>` — expected: `net rx` and `net tx` medians within noise of before (and of 652 / 748 MB/s on the same host). If lower, profile and fix before committing. Record the table in `23-guest-io-perf.md` as a new round.
- [ ] **Step 6: Boot check**: `cargo run --release -p uemulator-cli -- quick boot test` on a machine with a NAT NIC, `apk update` in the guest — expected: succeeds.
- [ ] **Step 7: Commit** — `usernet: drive the library's gateway`

### Task 5: Segment policy: resolver mapping and DNS over TCP

**Files:**
- Create: `crates/uemulator/src/gateway/dns_tcp.rs`, `gateway/tests/segment_policy.rs`
- Modify: `gateway/mod.rs`, `gateway/udp.rs`

**Interfaces:**
- Consumes: Tasks 1-3.
- Produces: under `Segment`, UDP and TCP to `10.0.2.2:53` open streams to `resolver`; replies come from 10.0.2.2:53. When a UDP stream to the resolver is `failed`, the gateway remembers it for its lifetime and carries that query and every later one over a TCP stream to the resolver with RFC 7766's two-byte big-endian length prefix, delivering each answer to the guest as a UDP datagram from 10.0.2.2:53 to the query's source port (matched by DNS ID and source port). The TCP stream is reopened on demand when it closes. When the TCP stream fails too (no uplink at all), every query waiting on it gets ICMP port unreachable, so a guest without an uplink fails at once.

- [ ] **Step 1: Write the failing tests**:

```rust
#[test]
fn dns_to_the_gateway_goes_to_the_resolver() {
    let (mut gateway, mut remote) = segment_with_remote(); // resolver 1.1.1.1:53
    gateway.from_guest(&udp_frame_to_gateway(5353, 53, &dns_query(0x1234)), 0);
    let (stream, kind, target) = remote.single_open_detail(&mut gateway);
    assert_eq!((kind, target), (StreamKind::Udp, Endpoint { address: [1, 1, 1, 1], port: 53 }));
    gateway.opened(stream);
    gateway.remote_data(stream, &dns_answer(0x1234));
    let reply = udp_view(&drain(&mut gateway));
    assert_eq!((reply.src, reply.sport, reply.dport), ([10, 0, 2, 2], 53, 5353));
}

#[test]
fn refused_udp_dns_falls_back_to_tcp_with_length_prefix() {
    let (mut gateway, mut remote) = segment_with_remote();
    gateway.from_guest(&udp_frame_to_gateway(5353, 53, &dns_query(0x1234)), 0);
    let udp = remote.single_open(&mut gateway);
    gateway.failed(udp);
    let (tcp, kind, _) = remote.single_open_detail(&mut gateway);
    assert_eq!(kind, StreamKind::Tcp);
    gateway.opened(tcp);
    let query = dns_query(0x1234);
    let mut framed = (query.len() as u16).to_be_bytes().to_vec();
    framed.extend(&query);
    assert_eq!(gateway.to_remote(tcp), &framed[..]);
    let answer = dns_answer(0x1234);
    let mut framed_answer = (answer.len() as u16).to_be_bytes().to_vec();
    framed_answer.extend(&answer);
    gateway.remote_data(tcp, &framed_answer[..3]);
    gateway.remote_data(tcp, &framed_answer[3..]);
    gateway.poll(0);
    assert_eq!(udp_view(&drain(&mut gateway)).data, answer);
    assert!(drain(&mut gateway).iter().all(|f| !is_icmp_unreachable(f)));
}

#[test]
fn dns_with_no_uplink_at_all_fails_at_once() {
    let (mut gateway, mut remote) = segment_with_remote();
    gateway.from_guest(&udp_frame_to_gateway(5353, 53, &dns_query(0x1234)), 0);
    gateway.failed(remote.single_open(&mut gateway));
    gateway.failed(remote.single_open(&mut gateway));
    assert!(is_icmp_unreachable(&drain(&mut gateway)[0]));
}
```

- [ ] **Step 2: Run** `cargo test --release -p uemulator gateway::tests::segment_policy` — expected: FAIL.
- [ ] **Step 3: Implement** the resolver mapping and `gateway/dns_tcp.rs`. A refused DNS flow under `Segment` sends no ICMP (the fallback answers instead).
- [ ] **Step 4: Run** `cargo test --release -p uemulator gateway::` — expected: PASS.
- [ ] **Step 5: Commit** — `gateway: segment policy with a resolver and DNS over TCP`

### Task 6: Segment DHCP offers router and DNS

**Files:**
- Modify: `crates/uemulator/src/segment/dhcp.rs` (the reply builder near line 350), `segment/mod.rs` (module comment: no longer "no way off the segment"), `segment/tests.rs`

**Interfaces:**
- Produces: every OFFER and ACK carries option 3 (router) = 10.0.2.2 and option 6 (DNS) = 10.0.2.2, after the existing options.

- [ ] **Step 1: Write the failing test** in `segment/tests.rs`: `offers_and_acks_name_the_server_as_router_and_dns` — the options of an OFFER and of the ACK both contain `(3, [10, 0, 2, 2])` and `(6, [10, 0, 2, 2])`.
- [ ] **Step 2: Run** `cargo test --release -p uemulator segment::` — expected: the new test FAILs; existing tests that pin the exact option bytes FAIL too and are updated to the new set in step 3.
- [ ] **Step 3: Implement**: named constants `DHCP_OPTION_ROUTER = 3`, `DHCP_OPTION_DNS_SERVER = 6`; add both to the reply.
- [ ] **Step 4: Run** `cargo test --release -p uemulator segment::` — expected: PASS.
- [ ] **Step 5: Commit** — `segment: DHCP names 10.0.2.2 as router and DNS server`

### Task 7: Wisp packet codec

**Files:**
- Create: `crates/uemulator/src/wisp/{mod.rs,packet.rs,tests.rs}`
- Modify: `crates/uemulator/src/lib.rs` (`mod wisp;`)

**Interfaces:**
- Produces (`pub(crate)`):
  - `enum WispPacket { Connect { stream: u32, kind: StreamKind, port: u16, host: String }, Data { stream: u32, payload: Vec<u8> }, Continue { stream: u32, remaining: u32 }, Close { stream: u32, reason: u8 } }`
  - `fn encode(packet: &WispPacket) -> Vec<u8>`; `fn decode(message: &[u8]) -> Option<WispPacket>` (`None` for unknown types, type 5 and truncated packets). All integers little-endian; stream type `0x01` TCP, `0x02` UDP.
  - Named constants for packet types `0x01`-`0x04`, stream types, and close reasons `0x01 UNSPECIFIED, 0x02 VOLUNTARY, 0x03 NETWORK_ERROR, 0x41 INVALID, 0x42 UNREACHABLE, 0x43 TIMEOUT, 0x44 REFUSED, 0x47 TRANSFER_TIMEOUT, 0x48 BLOCKED, 0x49 THROTTLED, 0x81 CLIENT_ERROR`.

- [ ] **Step 1: Write the failing tests** in `wisp/tests.rs`:

```rust
#[test]
fn connect_has_the_spec_layout() {
    let bytes = encode(&WispPacket::Connect { stream: 0x0403_0201, kind: StreamKind::Tcp, port: 443, host: "1.2.3.4".into() });
    assert_eq!(bytes, [&[0x01, 0x01, 0x02, 0x03, 0x04, 0x01, 0xbb, 0x01][..], b"1.2.3.4"].concat());
}
#[test]
fn every_packet_round_trips() { /* Connect Udp, Data with empty and 16 KiB payloads, Continue, Close */ }
#[test]
fn unknown_info_and_truncated_packets_decode_to_none() {
    assert_eq!(decode(&[0x05, 0, 0, 0, 0, 2, 0]), None);
    assert_eq!(decode(&[0x09, 0, 0, 0, 0]), None);
    assert_eq!(decode(&[0x03, 0, 0, 0, 0, 1]), None);
    assert_eq!(decode(&[]), None);
}
```

- [ ] **Step 2: Run** `cargo test --release -p uemulator wisp::` — expected: FAIL.
- [ ] **Step 3: Implement** `wisp/packet.rs`.
- [ ] **Step 4: Run** `cargo test --release -p uemulator wisp::` — expected: PASS.
- [ ] **Step 5: Commit** — `wisp: v1 packet codec`

### Task 8: Wisp client driving the gateway

**Files:**
- Modify: `crates/uemulator/src/wisp/{mod.rs,tests.rs}`, `crates/uemulator/src/lib.rs` (exports)

**Interfaces:**
- Consumes: `Gateway` request/event API (Tasks 2-3), codec (Task 7).
- Produces (exported):
  - `pub enum WispState { Disconnected, Connecting, Ready }`
  - `pub struct WispStatus { pub state: WispState, pub last_close_reason: Option<u8> }`
  - `impl WispClient { pub fn new() -> WispClient; pub fn connecting(&mut self, now_ms: u64); pub fn connection_lost(&mut self, gateway: &mut Gateway); pub fn from_server(&mut self, message: &[u8], gateway: &mut Gateway); pub fn pump(&mut self, gateway: &mut Gateway, now_ms: u64); pub fn take_messages(&mut self) -> Vec<Vec<u8>>; pub fn status(&self) -> WispStatus }`
  - Behaviour: `connecting` (WebSocket created) enters `Connecting`; the CONTINUE on stream 0 enters `Ready` and sets every new stream's credit. In `Disconnected`, each `Open` request is answered with `gateway.failed`. In `Connecting`, opens wait; after 10 000 ms without the initial CONTINUE, waiting opens fail and the state is `Disconnected` (the page reconnects). In `Ready`: `Open` sends CONNECT (host as dotted decimal) and calls `gateway.opened` at once; TCP `to_remote` goes out as DATA of at most 16384 bytes while credit lasts, each followed by `consumed`; `Datagram` is one UDP DATA without credit; `ShutdownWrite` sends nothing; `Close` sends CLOSE 0x02 unless the server closed the stream already. From the server: DATA to `remote_data`, CONTINUE to credit, CLOSE 0x02 to `remote_closed`, any other CLOSE to `reset` (reason kept in `last_close_reason`); anything for an unknown stream id is ignored. `connection_lost` resets every live stream and enters `Disconnected`.

- [ ] **Step 1: Write the failing tests** (a scripted server: decode what the client sends, answer with encoded packets):
  - `nothing_is_sent_before_the_initial_continue` — an Open while `Connecting` produces no message until CONTINUE(0, 32) arrives, then exactly one CONNECT.
  - `opens_fail_at_once_when_disconnected` — a guest SYN with the client never `connecting` gets a RST.
  - `the_handshake_times_out_after_ten_seconds` — `connecting(0)`, guest SYN, `pump(9_999)` sends nothing and no RST; `pump(10_000)` RSTs the guest and `status().state == Disconnected`.
  - `the_syn_ack_goes_out_when_connect_is_sent` — after CONNECT the guest has a SYN-ACK without any server packet.
  - `data_waits_for_credit` — credit 2, 3 × 16384 bytes from the guest: two DATA packets, then none until CONTINUE(stream, 2).
  - `data_payloads_never_exceed_the_cap` — every DATA ≤ 16384 bytes.
  - `voluntary_close_is_a_fin_and_others_are_resets` — CLOSE 0x02 gives the guest a FIN; CLOSE 0x44 on another stream a RST and `last_close_reason == Some(0x44)`.
  - `packets_for_unknown_or_closed_streams_are_ignored` — DATA, CONTINUE and CLOSE for stream 999 and for a stream already closed: no panic, no guest frame, other streams unaffected.
  - `a_guest_close_after_a_server_close_sends_no_second_close`.
  - `losing_the_connection_resets_every_stream` — two established streams, `connection_lost`: two RSTs to the guest, state `Disconnected`, and after `connecting` + CONTINUE a new SYN gets a CONNECT with a fresh stream id.
  - `udp_datagrams_need_no_credit` — credit 0, a UDP datagram still goes out.
  - `info_packets_are_ignored` — a type 5 packet before CONTINUE changes nothing.
- [ ] **Step 2: Run** `cargo test --release -p uemulator wisp::` — expected: FAIL.
- [ ] **Step 3: Implement** `WispClient` in `wisp/mod.rs`.
- [ ] **Step 4: Run** `cargo test --release -p uemulator wisp::` and `--no-default-features` — expected: PASS.
- [ ] **Step 5: Commit** — `wisp: a v1 client that carries the gateway's streams`

### Task 9: The web worker runs the gateway and the Wisp client

**Files:**
- Modify: `crates/uemulator-web/src/lib.rs` (`NetLink`, imports, `uw_set_wisp`), `www/protocol.js`, `www/worker.js`
- Create: `www/wisp.js`

**Interfaces:**
- Consumes: `Gateway` (`GatewayPolicy::Segment`), `WispClient`.
- Produces:
  - `protocol.js`: `CTRL.WISP_HEAD = 12`, `CTRL.WISP_TAIL = 13`, `WISP_OFFSET = NET_OFFSET + NET_RING_BYTES`, `WISP_RING_BYTES = 1 << 20`, `WISP_RECORD_MAX = 1 << 18`, `CONTROL_BYTES` grown to cover it; `WISP_EVENT = { CONNECTING: 1, MESSAGE: 2, LOST: 3 }`. A record: `u32` length, `u8` event, payload.
  - `uw_set_wisp(resolver: u32, port: u32) -> i32` (call before `uw_create`, after `uw_set_network`; resolver big-endian IPv4, default `1.1.1.1:53` when never called). Without a network it returns 1.
  - Host imports: `host_wisp_recv(ptr: *mut u8, capacity: usize, event: *mut u32) -> i32` (-1 when empty, else payload length; never splits a record), `host_wisp_send(ptr: *const u8, len: usize)`, `host_wisp_flush()`, `host_wisp_status(state: i32, close_reason: i32)` (state 0 disconnected, 1 connecting, 2 ready; reason -1 for none), which the worker posts as `{ type: "wisp-status", state, closeReason }`.
  - `NetLink::pump`: drain wisp records first (`CONNECTING` to `wisp.connecting`, `MESSAGE` to `from_server`, `LOST` to `connection_lost`); guest frames go to `gateway.from_guest` when `gateway.takes_frame`, else to the agent; `wisp.pump`, `gateway.poll`; gateway frames to the guest with `requeue_for_guest` on a full queue (stop for this pump); `take_messages` to `host_wisp_send` + `host_wisp_flush`; report status changes.
  - `wisp.js`: `connectWisp({ control, ring, url, onStatus })` returning `{ send(messages), close() }` for the page side (WebSocket with `binaryType = "arraybuffer"`, writes `CONNECTING` on creation, `MESSAGE` per message, `LOST` on close or error; never drops: when a record does not fit it queues and retries every 5 ms; a message over `WISP_RECORD_MAX` closes the socket; reconnect backoff 1 s doubling to 30 s, reset on a successful open); `wispRingHasRecords(control)` and `takeWispRecord(control, ring, out)` for the worker; `createWispSender(post)` with `queue(bytes)` and `flush()` posting `{ type: "wisp", messages }`. No DOM, so Node runs it.
  - `worker.js`: `host_idle` also checks `wispRingHasRecords`; the boot message gains `wisp: { resolver, port }` or `null`.

- [ ] **Step 1: Build check before**: `WEB_DEMO=1 ./hack/web.sh` — expected: builds (baseline).
- [ ] **Step 2: Implement** the Rust and worker side; the page does not use it yet.
- [ ] **Step 3: Run** `cargo clippy --release --target wasm32-unknown-unknown -p uemulator-web` — expected: zero warnings; `node hack/wasm/segment.mjs` — expected: passes unchanged (DHCP now names a router; ping and TCP between guests still work).
- [ ] **Step 4: Commit** — `web: the worker runs the gateway and the Wisp client`

### Task 10: The page's Wisp setting and status

**Files:**
- Modify: `www/main.js`, `www/index.html`, `hack/web.sh`

**Interfaces:**
- Consumes: Task 9's `connectWisp`, boot message field, worker messages `{ type: "wisp", messages }` and `{ type: "wisp-status", state, closeReason }`.
- Produces:
  - A text field `id="wisp"` ("Wisp server", placeholder `wss://example.org/wisp/`) under the Network switch, hidden when Network is off, saved in settings like `cmdline`, overridden by `?wisp=URL`. When empty and no `?wisp`, the page fetches `wisp.json` (`{ "url": "/wisp/" }`, relative to the page, `http` becoming `ws` and `https` `wss`) and prefills from it; a missing file leaves it empty.
  - Booting with Network on and a URL: `connectWisp` on the page, `wisp` in the boot message; `data.type === "wisp"` forwards to `send`; `leave` closes it.
  - The network pill's tooltip gains a line: `Internet: <url> (connected | connecting | reconnecting, last close 0xNN)` or `Internet: none (no Wisp server set)`.
  - Network switch copy: replaces "no internet" with "the internet through a Wisp server, if one is set".
  - `hack/web.sh serve` writes `"$out/wisp.json"` with `{"url": "/wisp/"}` before starting `serve.py`; the Pages build writes none.

- [ ] **Step 1: Implement** the above.
- [ ] **Step 2: Check in the browser pane** (after Task 11 lands the endpoint): `WEB_DEMO=1 ./hack/web.sh serve`, boot the Alpine demo, `apk update` — expected: the field is prefilled with `/wisp/`, the tooltip says connected, `apk update` succeeds. Before Task 11: the tooltip shows `connecting` then `reconnecting`, and a guest `wget http://example.com` fails at once (RST), not after a timeout.
- [ ] **Step 3: Commit** — `web: a Wisp server field and status on the page`

### Task 11: A local Wisp endpoint in serve.py

**Files:**
- Modify: `hack/web/serve.py`
- Create: `hack/web/test_serve.py`

**Interfaces:**
- Produces: `GET /wisp/` with `Upgrade: websocket` performs the RFC 6455 handshake and speaks Wisp v1 on that connection: initial CONTINUE(0, 128); CONNECT TCP (`socket.create_connection`, 10 s) or UDP (connected datagram socket); a thread per stream reading 64 KiB at a time into DATA; CONTINUE(stream, 128) after every 64 DATA received for a TCP stream; CLOSE 0x02 on EOF, 0x44 refused, 0x42 unresolvable, 0x43 timeout, 0x03 other errors; a client CLOSE closes the socket. Masked client frames, fragmented messages and ping/pong handled; one lock per connection around sends. Origin rule: no `Origin` header is accepted; otherwise `Origin` must be `http://127.0.0.1:PORT` or `http://localhost:PORT` for serve.py's own port, else 403. Every destination is allowed.

- [ ] **Step 1: Write the failing tests** (`python3 -m unittest hack/web/test_serve.py`, stdlib only, a server on an ephemeral port, a minimal WebSocket client in the test):
  - `test_foreign_origin_is_refused` — `Origin: https://evil.example` gets 403.
  - `test_own_origin_and_no_origin_are_accepted` — 101 for `http://127.0.0.1:PORT` and for none.
  - `test_initial_continue_then_tcp_echo` — CONTINUE on stream 0 first; CONNECT to a local echo server; DATA comes back; CLOSE 0x02 after the echo server closes.
  - `test_refused_connect_closes_with_0x44`.
  - `test_udp_round_trip` — a local UDP echo.
- [ ] **Step 2: Run** `python3 -m unittest hack/web/test_serve.py` — expected: FAIL.
- [ ] **Step 3: Implement** in `serve.py` (stdlib only, named constants for opcodes and reasons).
- [ ] **Step 4: Run** the tests — expected: PASS.
- [ ] **Step 5: Commit** — `web: a local Wisp endpoint in serve.py`

### Task 12: End to end under Node, and third-party servers

**Files:**
- Modify: `hack/wasm/segment.mjs` (`--wisp URL`, passed to every machine), `hack/wasm/segment_machine.mjs` (forwards `wisp` messages to the parent; `uw_set_wisp`)
- Create: `hack/wasm/wisp.mjs`

**Interfaces:**
- Consumes: Tasks 9-11.
- Produces: `node hack/wasm/wisp.mjs [--wisp URL] [--verbose]` (after `WEB_DEMO=1 hack/web.sh`): starts `serve.py` on an ephemeral port unless `--wisp` is given, boots one Alpine demo machine on the segment with that URL, then in the guest: `apk update`; `apk add --no-cache jq` and `jq --version`; `wget -O /tmp/big` of demo.py's `KERNEL` URL (`vmlinuz-virt`, over 8 MiB, with `https` changed to `http` so busybox `wget` needs no TLS) and `sha256sum`, compared with the SHA-256 of the cached `target/web-demo-cache/vmlinuz-virt` computed by the script; then makes the page side drop the WebSocket in the middle of a second `wget`, checks the guest's `wget` fails, and after the reconnect `apk update` works again. Exits 0 with a one-line summary, non-zero with the console tail.

- [ ] **Step 1: Run** `node hack/wasm/wisp.mjs` — expected: PASS; note the time and the download's throughput.
- [ ] **Step 2: Third-party servers, by hand**: `npx @mercuryworkshop/wisp-js` server and `pip install wisp-python` (`python3 -m wisp.server`), each on localhost; `node hack/wasm/wisp.mjs --wisp ws://127.0.0.1:PORT/` against each — expected: PASS. Record which versions passed (and any server whose UDP is off, which exercises the DNS fallback).
- [ ] **Step 3: Commit** — `hack: check Wisp end to end under Node`

### Task 13: Docs

**Files:**
- Modify: `docs/plans/27-wisp.md` (status "implemented", the third-party results, the measured throughput, `boot.mjs` line corrected to the segment scripts and `wisp.mjs`), `docs/plans/13-web.md` (the segment now routes through the tab's gateway; the Wisp field; `wisp.mjs`), `docs/plans/11-storage-net-console.md` (usernet's engine now lives in `crates/uemulator/src/gateway/`), `docs/plans/10-milestones.md`, `docs/README.md` and `docs/plans/README.md` (27 no longer "design"), `CLAUDE.md` (Web line: `?wisp=URL`, `serve.py`'s `/wisp/`, `node hack/wasm/wisp.mjs`).

- [ ] **Step 1: Update the docs** as listed.
- [ ] **Step 2: Run** `cargo test --release --workspace` and `cargo test --release -p uemulator --no-default-features` — expected: PASS; both clippy commands — expected: zero warnings.
- [ ] **Step 3: Commit** — `docs: Wisp internet for web guests`
