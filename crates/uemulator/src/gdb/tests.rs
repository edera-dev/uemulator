//! The framing and every packet, against a real `Cpu` (a `Harness`) as the stopped machine.

use super::engine::{Engine, Outcome, target_description};
use super::packet::{Decoder, Incoming, frame, from_hex, to_hex};
use super::*;
use crate::cpu::gdb::{OneVcpu, REGISTER_COUNT, REGISTERS, SharedVcpus};
use crate::testkit::{CODE_BASE, Harness, RAX, RBX, RCX, SCRATCH};
use std::sync::Mutex;

fn framed(payload: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    frame(payload, &mut out);
    out
}

fn decode(bytes: &[u8]) -> Vec<Incoming> {
    let mut out = Vec::new();
    Decoder::default().feed(bytes, &mut out);
    out
}

#[test]
fn a_frame_carries_the_sum_of_its_bytes() {
    assert_eq!(framed(b"OK"), b"$OK#9a");
    assert_eq!(framed(b""), b"$#00");
}

#[test]
fn framing_escapes_what_would_read_as_framing_or_run_length() {
    let out = framed(b"a$b#c}d*e");
    assert!(out.starts_with(b"$a}\x04b}\x03c}]d}\x0ae#"), "{out:?}");
    // And the decoder takes it back to what was framed.
    assert_eq!(decode(&out), vec![Incoming::Packet(b"a$b#c}d*e".to_vec())]);
}

#[test]
fn the_decoder_reassembles_packets_split_anywhere() {
    let stream = [
        b"+".as_slice(),
        &framed(b"qSupported:swbreak+"),
        b"-",
        &[0x03],
        &framed(b"g"),
    ]
    .concat();
    let whole = decode(&stream);
    let mut decoder = Decoder::default();
    let mut pieces = Vec::new();
    for byte in &stream {
        decoder.feed(core::slice::from_ref(byte), &mut pieces);
    }
    assert_eq!(whole, pieces);
    assert_eq!(
        whole,
        vec![
            Incoming::Ack,
            Incoming::Packet(b"qSupported:swbreak+".to_vec()),
            Incoming::Nack,
            Incoming::Interrupt,
            Incoming::Packet(b"g".to_vec()),
        ]
    );
}

#[test]
fn a_wrong_checksum_or_a_runaway_packet_is_corrupt() {
    assert_eq!(decode(b"$OK#00"), vec![Incoming::Corrupt]);
    assert_eq!(decode(b"$OK#zz"), vec![Incoming::Corrupt]);
    let mut huge = vec![b'$'];
    huge.extend(vec![b'a'; packet::MAX_PACKET_BYTES + 1]);
    let sum = (b'a' as usize * (packet::MAX_PACKET_BYTES + 1)) as u8;
    huge.push(b'#');
    huge.extend(packet::hex_byte(sum));
    assert_eq!(decode(&huge), vec![Incoming::Corrupt]);
    // The decoder recovers at the next packet.
    assert_eq!(
        decode(&[b"$OK#00".as_slice(), &framed(b"?")].concat()),
        vec![Incoming::Corrupt, Incoming::Packet(b"?".to_vec())]
    );
}

#[test]
fn hex_helpers_round_trip_and_reject_garbage() {
    assert_eq!(to_hex(&[0x00, 0xab, 0x7f]), b"00ab7f");
    assert_eq!(from_hex(b"00AB7f"), Some(vec![0x00, 0xab, 0x7f]));
    assert_eq!(from_hex(b"abc"), None);
    assert_eq!(from_hex(b"zz"), None);
    assert_eq!(
        packet::parse_number(b"ffffffff81000000"),
        Some(0xffff_ffff_8100_0000)
    );
    assert_eq!(packet::parse_number(b""), None);
    assert_eq!(packet::parse_number(b"10000000000000000"), None);
}

/// A connection to a stopped one-vCPU machine.
struct Session {
    engine: Engine,
    harness: Harness,
    config: DebugConfig,
    stop: StopEvent,
}

impl Session {
    fn new(code: &[u8]) -> Self {
        let mut session = Session {
            engine: Engine::new(),
            harness: Harness::new(code),
            config: DebugConfig::default(),
            stop: StopEvent {
                vcpu: 0,
                kind: StopKind::Quiet,
                resumes: 0,
            },
        };
        // Acknowledgments are covered on their own; everywhere else they would be noise.
        let (reply, _) = session.exchange(b"QStartNoAckMode");
        assert_eq!(reply, b"OK");
        session
    }

    /// Sends one packet and returns the payload of the reply (empty for none) and what it asks
    /// of the machine.
    fn exchange(&mut self, payload: &[u8]) -> (Vec<u8>, Option<Outcome>) {
        let mut out = Vec::new();
        let outcome = self.engine.process(
            &framed(payload),
            &mut OneVcpu(&mut self.harness.cpu),
            &mut self.config,
            Some(self.stop),
            &mut out,
        );
        let reply = decode(&out)
            .into_iter()
            .find_map(|item| match item {
                Incoming::Packet(data) => Some(data),
                _ => None,
            })
            .unwrap_or_default();
        (reply, outcome)
    }

    fn ask(&mut self, payload: &str) -> String {
        let (reply, outcome) = self.exchange(payload.as_bytes());
        assert_eq!(outcome, None, "{payload}");
        String::from_utf8(reply).unwrap()
    }

    fn register(&mut self, number: usize) -> u64 {
        let bytes = from_hex(self.ask(&format!("p{number:x}")).as_bytes()).unwrap();
        let mut wide = [0u8; 8];
        wide[..bytes.len().min(8)].copy_from_slice(&bytes[..bytes.len().min(8)]);
        u64::from_le_bytes(wide)
    }
}

#[test]
fn every_packet_is_acknowledged_until_no_ack_mode_and_a_nack_resends() {
    let mut harness = Harness::new(&[0xf4]);
    let mut engine = Engine::new();
    let mut config = DebugConfig::default();
    let mut run = |engine: &mut Engine, bytes: &[u8]| {
        let mut out = Vec::new();
        engine.process(
            bytes,
            &mut OneVcpu(&mut harness.cpu),
            &mut config,
            None,
            &mut out,
        );
        out
    };
    assert_eq!(run(&mut engine, &framed(b"qAttached")), b"+$1#31");
    assert_eq!(run(&mut engine, b"-"), b"$1#31");
    assert_eq!(run(&mut engine, b"$qAttached#00"), b"-");
    assert_eq!(run(&mut engine, &framed(b"QStartNoAckMode")), b"+$OK#9a");
    assert_eq!(run(&mut engine, &framed(b"qAttached")), b"$1#31");
    assert_eq!(run(&mut engine, b"$qAttached#00"), b"");
    assert_eq!(run(&mut engine, b"+"), b"");
}

#[test]
fn q_supported_offers_the_target_description_and_learns_the_stop_reasons() {
    let mut session = Session::new(&[0xf4]);
    let reply = session.ask("qSupported:multiprocess+;swbreak+;hwbreak+;xmlRegisters=i386");
    for feature in [
        "PacketSize=4000",
        "qXfer:features:read+",
        "QStartNoAckMode+",
        "vContSupported+",
    ] {
        assert!(reply.contains(feature), "{reply}");
    }
    session.config.breakpoints.insert(
        0x1000,
        BreakpointKinds {
            software: true,
            hardware: false,
        },
    );
    session.stop = StopEvent {
        vcpu: 0,
        kind: StopKind::Breakpoint(0x1000),
        resumes: 0,
    };
    assert_eq!(session.ask("?"), "T05thread:1;swbreak:;");
}

#[test]
fn stop_replies_name_the_thread_and_the_reason() {
    let mut session = Session::new(&[0xf4]);
    let engine = Engine::new();
    let config = DebugConfig::default();
    let reply = |kind| {
        String::from_utf8(engine.stop_reply(
            &StopEvent {
                vcpu: 2,
                kind,
                resumes: 0,
            },
            &config,
        ))
        .unwrap()
    };
    assert_eq!(reply(StopKind::Quiet), "T05thread:3;");
    assert_eq!(reply(StopKind::Interrupted), "T02thread:3;");
    assert_eq!(reply(StopKind::Step), "T05thread:3;");
    assert_eq!(
        reply(StopKind::Watch(WatchKind::Write, 0x40)),
        "T05thread:3;watch:40;"
    );
    assert_eq!(
        reply(StopKind::Watch(WatchKind::Read, 0x40)),
        "T05thread:3;rwatch:40;"
    );
    assert_eq!(
        reply(StopKind::Watch(WatchKind::Access, 0x40)),
        "T05thread:3;awatch:40;"
    );
    // Without `swbreak+` from the client a breakpoint is a plain SIGTRAP.
    assert_eq!(reply(StopKind::Breakpoint(0x40)), "T05thread:3;");
    assert_eq!(session.ask("?"), "T05thread:1;");
}

#[test]
fn the_target_description_is_served_in_windows_and_names_every_register() {
    let mut session = Session::new(&[0xf4]);
    let mut document = String::new();
    loop {
        let reply = session.ask(&format!(
            "qXfer:features:read:target.xml:{:x},200",
            document.len()
        ));
        let (marker, data) = reply.split_at(1);
        document += data;
        if marker == "l" {
            break;
        }
        assert_eq!(marker, "m");
    }
    assert_eq!(document, target_description());
    for name in [
        "rax",
        "rip",
        "eflags",
        "fs_base",
        "gs_base",
        "k_gs_base",
        "cr3",
        "efer",
        "xmm15",
        "mxcsr",
        "st7",
        "fop",
    ] {
        assert!(
            document.contains(&format!("<reg name=\"{name}\"")),
            "{name}"
        );
    }
    assert!(document.contains("<architecture>i386:x86-64</architecture>"));
    assert!(document.contains("org.gnu.gdb.i386.core"));
    assert_eq!(session.ask("qXfer:features:read:other.xml:0,100"), "E00");
}

/// `count` vCPUs of one machine, the first owning RAM and devices as after a time-shared run.
fn vcpus(count: usize) -> Vec<crate::cpu::Cpu> {
    let devices = crate::dev::DevConfig {
        cpus: count,
        ..Default::default()
    };
    let bootstrap = Harness::with_devices(&[0xf4], devices).cpu;
    crate::cpu::smp::secondary_cpus(bootstrap)
}

fn two_vcpus() -> Vec<crate::cpu::Cpu> {
    vcpus(2)
}

#[test]
fn thread_queries_list_every_vcpu_from_one() {
    let mut cpus = two_vcpus();
    cpus[1].halted = true;
    cpus[1].gpr[RAX] = 0x2222;
    let mut engine = Engine::new();
    let mut config = DebugConfig::default();
    let stop = StopEvent {
        vcpu: 1,
        kind: StopKind::Quiet,
        resumes: 0,
    };
    let mut ask = |payload: &str| {
        let mut out = Vec::new();
        let outcome = engine.process(
            &framed(payload.as_bytes()),
            &mut SharedVcpus {
                cpus: &mut cpus,
                active: 0,
            },
            &mut config,
            Some(stop),
            &mut out,
        );
        let reply = decode(&out)
            .into_iter()
            .find_map(|item| match item {
                Incoming::Packet(data) => Some(String::from_utf8(data).unwrap()),
                _ => None,
            })
            .unwrap_or_default();
        (reply, outcome)
    };
    ask("QStartNoAckMode");
    assert_eq!(ask("qfThreadInfo").0, "m1,2");
    assert_eq!(ask("qsThreadInfo").0, "l");
    assert_eq!(ask("qC").0, "QC2");
    assert_eq!(ask("T2").0, "OK");
    assert_eq!(ask("T3").0, "E02");
    let info = ask("qThreadExtraInfo,2").0;
    assert_eq!(
        from_hex(info.as_bytes()).unwrap(),
        b"CPU#1 [waiting for start-up]"
    );
    // `g` defaults to the vCPU that stopped; `Hg` picks another.
    assert!(ask("g").0.starts_with("2222000000000000"));
    assert_eq!(ask("Hg1").0, "OK");
    assert!(ask("g").0.starts_with("0000000000000000"));
    assert_eq!(ask("Hg5").0, "E02");
    // A legacy `s` steps the `Hc` thread and holds the rest.
    assert_eq!(ask("Hc1").0, "OK");
    assert_eq!(
        ask("s").1,
        Some(Outcome::Resume(vec![
            ResumeAction::Step,
            ResumeAction::Hold
        ]))
    );
    // A resume forgets the selection: the next stop picks the stopped vCPU again.
    assert_eq!(
        ask("s").1,
        Some(Outcome::Resume(vec![
            ResumeAction::Hold,
            ResumeAction::Step
        ]))
    );
}

#[test]
fn registers_read_in_gdbs_order() {
    let mut session = Session::new(&[0xf4]);
    let cpu = &mut session.harness.cpu;
    cpu.gpr[RAX] = 0x1111;
    cpu.gpr[RBX] = 0x2222;
    cpu.gpr[RCX] = 0x3333;
    cpu.xmm[3] = 0x0123_4567_89ab_cdef_fedc_ba98_7654_3210;
    cpu.mxcsr = 0x1f80;
    cpu.kgsbase = 0xffff_8880_0000_0000;
    cpu.seg[crate::cpu::SEG_FS].base = 0x7000;
    let (rip, cr3, efer) = (cpu.rip, cpu.cr3, cpu.efer);
    assert_eq!(session.register(0), 0x1111);
    assert_eq!(session.register(1), 0x2222);
    assert_eq!(session.register(2), 0x3333);
    assert_eq!(session.register(16), rip);
    assert_eq!(session.register(57), 0x7000);
    assert_eq!(session.register(59), 0xffff_8880_0000_0000);
    assert_eq!(session.register(62), cr3);
    assert_eq!(session.register(65), efer);
    assert_eq!(session.register(56), 0x1f80);
    assert_eq!(session.ask("p2b"), "1032547698badcfeefcdab8967452301");
    // The `g` packet is every register in this order: 16 gprs, rip, eflags, 6 selectors, ...
    let all = from_hex(session.ask("g").as_bytes()).unwrap();
    // ... then the system registers, ymm0h-15h, xmm16-31, ymm16h-31h, k0-7 and zmm0h-31h.
    assert_eq!(
        all.len(),
        16 * 8
            + 8
            + 4
            + 6 * 4
            + 8 * 10
            + 8 * 4
            + 16 * 16
            + 4
            + 15 * 8
            + 3 * 16 * 16
            + 8 * 8
            + 32 * 32
    );
    assert_eq!(&all[16 * 8..16 * 8 + 8], &rip.to_le_bytes());
    assert_eq!(session.ask(&format!("p{REGISTER_COUNT:x}")), "E01");
}

#[test]
fn register_writes_change_state_and_refuse_what_needs_the_cpu_to_react() {
    let mut session = Session::new(&[0xf4]);
    assert_eq!(session.ask("P0=efbeadde00000000"), "OK");
    assert_eq!(session.harness.cpu.gpr[RAX], 0xdead_beef);
    assert_eq!(session.ask(&format!("P10={}", hex64(0x1234_5678))), "OK");
    assert_eq!(session.harness.cpu.rip, 0x1234_5678);
    // Changing CR3 is refused; writing back the value it holds is not.
    let cr3 = session.harness.cpu.cr3;
    assert_eq!(session.ask(&format!("P3e={}", hex64(cr3 + 0x1000))), "E03");
    assert_eq!(session.ask(&format!("P3e={}", hex64(cr3))), "OK");
    // The flags, through the lazy-flag state.
    assert_eq!(session.ask("P11=c3000000"), "OK");
    assert_eq!(session.harness.cpu.eflags_full() & 0xfff, 0xc3);
    assert_eq!(session.ask("P11=02000200"), "E03", "setting VM");
    assert_eq!(session.ask("P0=1234"), "E03", "a wrong width");
    assert_eq!(session.ask("Pzz=00"), "E01");
    // `G` writes everything at once, refusing as a whole.
    let all = session.ask("g");
    let mut bytes = from_hex(all.as_bytes()).unwrap();
    bytes[8..16].copy_from_slice(&0x77u64.to_le_bytes());
    assert_eq!(
        session.ask(&format!("G{}", String::from_utf8(to_hex(&bytes)).unwrap())),
        "OK"
    );
    assert_eq!(session.harness.cpu.gpr[RBX], 0x77);
    let cr0_offset = 16 * 8 + 8 + 4 + 6 * 4 + 8 * 10 + 8 * 4 + 16 * 16 + 4 + 3 * 8;
    bytes[0..8].copy_from_slice(&0x99u64.to_le_bytes());
    bytes[cr0_offset] ^= 0x20;
    assert_eq!(
        session.ask(&format!("G{}", String::from_utf8(to_hex(&bytes)).unwrap())),
        "E03"
    );
    assert_eq!(
        session.harness.cpu.gpr[RAX], 0xdead_beef,
        "nothing was written"
    );
}

#[test]
fn a_g_packet_refuses_the_eflags_and_mxcsr_values_p_refuses() {
    let eflags_offset = 16 * 8 + 8;
    let mxcsr_offset = 16 * 8 + 8 + 4 + 6 * 4 + 8 * 10 + 8 * 4 + 16 * 16;
    for (name, offset, refused, single) in [
        ("eflags", eflags_offset, 0x8000_0202u32, "P11=02020080"),
        ("mxcsr", mxcsr_offset, 0xffff_ffff, "P38=ffffffff"),
    ] {
        let mut session = Session::new(&[0xf4]);
        assert_eq!(session.ask(single), "E03", "{name}");
        let before = session.ask("g");
        let mut bytes = from_hex(before.as_bytes()).unwrap();
        bytes[0..8].copy_from_slice(&0x99u64.to_le_bytes());
        bytes[offset..offset + 4].copy_from_slice(&refused.to_le_bytes());
        assert_eq!(
            session.ask(&format!("G{}", String::from_utf8(to_hex(&bytes)).unwrap())),
            "E03",
            "{name}"
        );
        assert_eq!(session.ask("g"), before, "{name}: nothing was written");
    }
}

#[test]
fn a_g_packet_changes_eflags_to_any_value_p_allows() {
    let eflags_offset = 16 * 8 + 8;
    let mut session = Session::new(&[0xf4]);
    let mut bytes = from_hex(session.ask("g").as_bytes()).unwrap();
    bytes[eflags_offset..eflags_offset + 4].copy_from_slice(&0x0000_0ac3u32.to_le_bytes());
    assert_eq!(
        session.ask(&format!("G{}", String::from_utf8(to_hex(&bytes)).unwrap())),
        "OK"
    );
    assert_eq!(session.harness.cpu.eflags_full() & 0xfff, 0xac3);
}

fn hex64(value: u64) -> String {
    String::from_utf8(to_hex(&value.to_le_bytes())).unwrap()
}

#[test]
fn x87_registers_are_relative_to_top_with_the_full_tag_word() {
    let mut session = Session::new(&[0xf4]);
    let cpu = &mut session.harness.cpu;
    // TOP = 6: ST(0) is physical 6, ST(2) physical 0.
    cpu.fsw = 6 << 11;
    cpu.st[6] = [0, 0, 0, 0, 0, 0, 0, 0x80, 0xff, 0x3f]; // 1.0, valid
    cpu.st[7] = [0; 10]; // +0, zero
    cpu.st[0] = [0, 0, 0, 0, 0, 0, 0, 0xc0, 0xff, 0x7f]; // a NaN, special
    cpu.ftw = (1 << 6) | (1 << 7) | 1;
    assert_eq!(session.ask("p18"), "0000000000000080ff3f");
    assert_eq!(session.ask("p1a"), "00000000000000c0ff7f");
    // Physical 0 special, 1-5 empty, 6 valid, 7 zero.
    assert_eq!(session.register(34), 0b0100_1111_1111_1110);
    // Writing the tag word back keeps the abridged form.
    assert_eq!(session.ask("P22=ff3f0000"), "OK");
    assert_eq!(session.harness.cpu.ftw, 0x80);
}

#[test]
fn memory_reads_and_writes_go_through_the_page_tables_without_touching_them() {
    let mut session = Session::new(&[0xf4]);
    // The fake kernel identity-maps low memory.
    session.harness.write(SCRATCH, b"hello");
    assert_eq!(session.ask(&format!("m{SCRATCH:x},5")), "68656c6c6f");
    // A higher-half mapping of our own: PML4 -> PDPT -> PD -> PT at SCRATCH + 0x10000 on.
    const VIRTUAL: u64 = 0xffff_8000_0020_3000;
    const TARGET: u64 = SCRATCH + 0x8000;
    const PRESENT_WRITABLE: u64 = 3;
    let tables = SCRATCH + 0x10000;
    let cr3 = session.harness.cpu.cr3 & !0xfff;
    let index = |level: u32| (VIRTUAL >> (12 + 9 * level)) & 0x1ff;
    session
        .harness
        .write_u64(cr3 + 8 * index(3), tables | PRESENT_WRITABLE);
    session
        .harness
        .write_u64(tables + 8 * index(2), (tables + 0x1000) | PRESENT_WRITABLE);
    session.harness.write_u64(
        tables + 0x1000 + 8 * index(1),
        (tables + 0x2000) | PRESENT_WRITABLE,
    );
    session
        .harness
        .write_u64(tables + 0x2000 + 8 * index(0), TARGET | PRESENT_WRITABLE);
    session.harness.write(TARGET + 0xff0, b"0123456789abcdefXY");
    let cr2 = session.harness.cpu.cr2;
    assert_eq!(
        session.ask(&format!("m{:x},4", VIRTUAL + 0xff0)),
        "30313233"
    );
    // Accessed was not set at any level, and no fault left its address.
    assert_eq!(
        session.harness.read_u64(tables + 0x2000 + 8 * index(0)) & 0x20,
        0
    );
    assert_eq!(session.harness.read_u64(tables + 8 * index(2)) & 0x20, 0);
    assert_eq!(session.harness.cpu.cr2, cr2);
    // A read that runs into an unmapped page stops there; one that starts there fails.
    assert_eq!(session.ask(&format!("m{:x},20", VIRTUAL + 0xffe)), "6566");
    assert_eq!(session.ask(&format!("m{:x},4", VIRTUAL + 0x1000)), "E14");
    assert_eq!(session.ask("m0,0"), "");
    // A 2 MiB leaf.
    session.harness.write_u64(
        tables + 0x1000 + 8 * (index(1) + 1),
        SCRATCH | 0x80 | PRESENT_WRITABLE,
    );
    session.harness.write(SCRATCH + 0x1234, b"\x5a");
    assert_eq!(
        session.ask(&format!("m{:x},1", VIRTUAL - 0x3000 + 0x20_0000 + 0x1234)),
        "5a"
    );
    // Writes, hex and binary, land in the page the mapping names.
    assert_eq!(session.ask(&format!("M{:x},2:abcd", VIRTUAL)), "OK");
    assert_eq!(session.harness.read(TARGET, 2), [0xab, 0xcd]);
    let mut binary = format!("X{:x},3:", VIRTUAL + 2).into_bytes();
    binary.extend_from_slice(b"#}*");
    let (reply, _) = session.exchange(&binary);
    assert_eq!(reply, b"OK");
    assert_eq!(session.harness.read(TARGET + 2, 3), b"#}*");
    // A write that would run off the mapping writes nothing.
    assert_eq!(
        session.ask(&format!("M{:x},4:01020304", VIRTUAL + 0xffe)),
        "E14"
    );
    assert_eq!(session.harness.read(TARGET + 0xffe, 2), b"ef");
    assert_eq!(session.ask("M0,2:01"), "E01", "length and data disagree");
}

#[test]
fn a_memory_write_to_translated_code_drops_it() {
    let mut session = Session::new(&[0x48, 0xc7, 0xc0, 0x01, 0, 0, 0, 0xf4]);
    if !session.harness.enable_jit() {
        return;
    }
    session.harness.run_to_halt();
    assert_eq!(session.harness.cpu.gpr[RAX], 1);
    let page = (CODE_BASE >> 12) as usize;
    assert_ne!(session.harness.cpu.page_has_code.get(page), 0);
    // mov rax, 1 becomes mov rax, 2.
    assert_eq!(session.ask(&format!("M{:x},1:02", CODE_BASE + 3)), "OK");
    assert_eq!(session.harness.cpu.page_has_code.get(page), 0);
    session.harness.cpu.rip = CODE_BASE;
    session.harness.cpu.halted = false;
    session.harness.run_to_halt();
    assert_eq!(session.harness.cpu.gpr[RAX], 2);
}

/// A debugger's write is a write to guest RAM like any other: a checkpoint taken after it must
/// carry the page, so it has to reach the dirty log behind delta snapshots.
#[test]
fn a_memory_write_marks_the_dirty_log() {
    let mut session = Session::new(&[0xf4]);
    let page = (CODE_BASE >> 12) as usize;
    let log = session.harness.cpu.page_has_code.dirty_log();
    log.arm([7; 16]);
    assert!(!log.is_dirty(page));
    assert_eq!(session.ask(&format!("M{:x},1:90", CODE_BASE + 1)), "OK");
    assert!(session.harness.cpu.page_has_code.dirty_log().is_dirty(page));
}

#[test]
fn breakpoint_and_watchpoint_packets_edit_the_configuration() {
    let mut session = Session::new(&[0xf4]);
    assert_eq!(session.ask("Z0,1000,1"), "OK");
    assert_eq!(session.ask("Z1,1000,1"), "OK");
    assert_eq!(
        session.config.breakpoints[&0x1000],
        BreakpointKinds {
            software: true,
            hardware: true
        }
    );
    assert_eq!(session.ask("z0,1000,1"), "OK");
    assert!(session.config.breakpoints.contains_key(&0x1000));
    assert_eq!(session.ask("z1,1000,1"), "OK");
    assert!(session.config.breakpoints.is_empty());
    assert_eq!(
        session.ask("Z0,2000,1;X1,ff"),
        "OK",
        "conditions are ignored"
    );
    assert_eq!(session.ask("Z2,3000,8"), "OK");
    assert_eq!(session.ask("Z3,3000,4"), "OK");
    assert_eq!(session.ask("Z4,3000,2"), "OK");
    assert_eq!(session.ask("Z2,3000,8"), "OK", "twice is once");
    assert_eq!(session.config.watchpoints.len(), 3);
    assert_eq!(session.ask("z3,3000,4"), "OK");
    assert_eq!(
        session.config.watchpoints,
        vec![
            Watchpoint {
                address: 0x3000,
                length: 8,
                kind: WatchKind::Write
            },
            Watchpoint {
                address: 0x3000,
                length: 2,
                kind: WatchKind::Access
            },
        ]
    );
    assert_eq!(session.ask("Z2,3000,0"), "E03");
    assert_eq!(session.ask("Z2,3000,100000"), "E03");
    assert_eq!(session.ask("Z9,3000,1"), "");
    assert_eq!(session.ask("Z0,zz,1"), "E01");
}

#[test]
fn watchpoints_match_overlapping_accesses_of_their_kind() {
    let watch = |kind| Watchpoint {
        address: 0x1000,
        length: 4,
        kind,
    };
    assert!(watch(WatchKind::Write).matches(0x1003, 1, true));
    assert!(watch(WatchKind::Write).matches(0x0ffc, 8, true));
    assert!(!watch(WatchKind::Write).matches(0x0ffc, 4, true));
    assert!(!watch(WatchKind::Write).matches(0x1004, 8, true));
    assert!(!watch(WatchKind::Write).matches(0x1000, 1, false));
    assert!(watch(WatchKind::Read).matches(0x1000, 1, false));
    assert!(!watch(WatchKind::Read).matches(0x1000, 1, true));
    assert!(watch(WatchKind::Access).matches(0x1002, 2, true));
    let top = Watchpoint {
        address: u64::MAX - 1,
        length: 2,
        kind: WatchKind::Access,
    };
    assert!(top.matches(u64::MAX, 1, false));
}

#[test]
fn resume_packets_say_what_each_vcpu_does() {
    let mut session = Session::new(&[0xf4]);
    let resume = |actions: &[ResumeAction]| Some(Outcome::Resume(actions.to_vec()));
    assert_eq!(
        session.exchange(b"c"),
        (Vec::new(), resume(&[ResumeAction::Continue]))
    );
    assert_eq!(
        session.exchange(b"s"),
        (Vec::new(), resume(&[ResumeAction::Step]))
    );
    assert_eq!(
        session.exchange(b"C05"),
        (Vec::new(), resume(&[ResumeAction::Continue]))
    );
    assert_eq!(session.ask("vCont?"), "vCont;c;C;s;S;t");
    assert_eq!(
        session.exchange(b"vCont;s:1;c"),
        (Vec::new(), resume(&[ResumeAction::Step]))
    );
    assert_eq!(
        session.exchange(b"vCont;c:1"),
        (Vec::new(), resume(&[ResumeAction::Continue]))
    );
    assert_eq!(
        session.exchange(b"vCont;t"),
        (Vec::new(), resume(&[ResumeAction::Hold]))
    );
    assert_eq!(session.ask("vCont;x"), "E01");
    assert_eq!(session.ask("vCont;c:9"), "E01");
    // `c addr` resumes at addr.
    assert_eq!(
        session.exchange(b"c1000").1,
        resume(&[ResumeAction::Continue])
    );
    assert_eq!(session.harness.cpu.rip, 0x1000);
    assert_eq!(
        session.exchange(b"S05;2000").1,
        resume(&[ResumeAction::Step])
    );
    assert_eq!(session.harness.cpu.rip, 0x2000);
    assert_eq!(
        session.exchange(b"D"),
        (b"OK".to_vec(), Some(Outcome::Detach))
    );
    assert_eq!(
        session.exchange(b"D;1"),
        (b"OK".to_vec(), Some(Outcome::Detach))
    );
    assert_eq!(session.exchange(b"k"), (Vec::new(), Some(Outcome::Kill)));
    assert_eq!(
        session.exchange(b"vKill;1"),
        (b"OK".to_vec(), Some(Outcome::Kill))
    );
}

#[test]
fn vcont_takes_the_leftmost_action_for_each_vcpu_and_holds_the_rest() {
    let mut cpus = vcpus(3);
    let mut engine = Engine::new();
    let mut config = DebugConfig::default();
    let mut resume = |payload: &str| {
        let mut out = Vec::new();
        engine.process(
            &framed(payload.as_bytes()),
            &mut SharedVcpus {
                cpus: &mut cpus,
                active: 0,
            },
            &mut config,
            None,
            &mut out,
        )
    };
    use ResumeAction::{Continue, Hold, Step};
    assert_eq!(
        resume("vCont;s:2;c"),
        Some(Outcome::Resume(vec![Continue, Step, Continue]))
    );
    assert_eq!(
        resume("vCont;s:2"),
        Some(Outcome::Resume(vec![Hold, Step, Hold]))
    );
    assert_eq!(
        resume("vCont;c:3;s:-1"),
        Some(Outcome::Resume(vec![Step, Step, Continue]))
    );
}

#[test]
fn packets_after_a_resume_wait_for_the_next_stop() {
    let mut session = Session::new(&[0xf4]);
    let mut out = Vec::new();
    let bytes = [framed(b"c"), framed(b"qAttached")].concat();
    let outcome = session.engine.process(
        &bytes,
        &mut OneVcpu(&mut session.harness.cpu),
        &mut session.config,
        Some(session.stop),
        &mut out,
    );
    assert_eq!(outcome, Some(Outcome::Resume(vec![ResumeAction::Continue])));
    assert!(out.is_empty());
    assert!(session.engine.take_resume_pending());
    assert_eq!(session.ask("qAttached").as_str(), "1");
}

#[test]
fn unknown_packets_get_the_empty_reply() {
    let mut session = Session::new(&[0xf4]);
    for packet in ["vMustReplyEmpty", "qTStatus", "Xfoo", "!", "qOffsets"] {
        let reply = session.ask(packet);
        assert!(
            reply.is_empty() || reply.starts_with('E'),
            "{packet}: {reply}"
        );
    }
    assert_eq!(session.ask("qSymbol::"), "OK");
    assert_eq!(session.ask("qAttached"), "1");
}

/// A machine of one vCPU (a harness) with a stub, for `DebugLink::serve` itself.
struct Served {
    link: Arc<DebugLink>,
    harness: Harness,
    output: Arc<Mutex<Vec<u8>>>,
}

impl Served {
    fn new() -> Self {
        let link = DebugLink::new(
            1,
            Arc::new(AtomicBool::new(false)),
            Arc::new(AtomicBool::new(false)),
            false,
        );
        let mut harness = Harness::new(&[0xf4]);
        harness.cpu.attach_debugger(Some(link.clone()));
        let output = Arc::new(Mutex::new(Vec::new()));
        let sink = output.clone();
        GdbStub::new(link.clone())
            .on_output(move |bytes| sink.lock().unwrap().extend_from_slice(bytes));
        Served {
            link,
            harness,
            output,
        }
    }

    /// Serves a stop for `kind` with `client` already sent; it must resume the machine.
    fn serve(&mut self, kind: StopKind, client: &[u8]) -> Option<crate::machine::ExitReason> {
        self.link
            .session
            .lock()
            .unwrap()
            .inbox
            .extend_from_slice(client);
        let event = StopEvent {
            vcpu: 0,
            kind,
            resumes: self.link.resumes(),
        };
        self.link.serve(&mut OneVcpu(&mut self.harness.cpu), event)
    }
}

#[test]
fn a_breakpoint_stop_answers_a_pause_asked_for_meanwhile() {
    let mut served = Served::new();
    served
        .link
        .session
        .lock()
        .unwrap()
        .config
        .breakpoints
        .insert(0x1000, BreakpointKinds::default());
    served.link.request_pause(PAUSE_INTERRUPT);
    assert_eq!(
        served.serve(StopKind::Breakpoint(0x1000), &framed(b"c")),
        None
    );
    assert!(
        !served.link.pause_pending(),
        "a pause left over would stop the machine again"
    );
}

#[test]
fn a_ctrl_c_right_behind_a_resume_pauses_the_running_machine() {
    let mut served = Served::new();
    let client = [framed(b"c"), vec![packet::INTERRUPT]].concat();
    assert_eq!(served.serve(StopKind::Quiet, &client), None);
    assert!(served.link.pause_pending());
    assert_eq!(served.link.pause.load(Ordering::SeqCst), PAUSE_INTERRUPT);
}

#[test]
fn a_stale_step_is_not_reported() {
    let mut served = Served::new();
    let event = StopEvent {
        vcpu: 0,
        kind: StopKind::Step,
        resumes: served.link.resumes(),
    };
    // Another stop is served and resumed in between.
    assert_eq!(served.serve(StopKind::Quiet, &framed(b"c")), None);
    // No client bytes: a stop that were reported would wait for them forever.
    assert_eq!(
        served
            .link
            .serve(&mut OneVcpu(&mut served.harness.cpu), event),
        None
    );
    assert!(!served.link.is_stopped());
}

#[test]
fn a_reply_owed_for_a_resume_comes_with_the_next_stop_and_can_be_asked_again() {
    let mut served = Served::new();
    served.serve(
        StopKind::Quiet,
        &[framed(b"QStartNoAckMode"), framed(b"c")].concat(),
    );
    served.output.lock().unwrap().clear();
    served.serve(StopKind::Step, &[b"-".as_slice(), &framed(b"c")].concat());
    let output = core::mem::take(&mut *served.output.lock().unwrap());
    let packets: Vec<Incoming> = decode(&output);
    assert_eq!(
        packets,
        vec![
            Incoming::Packet(b"T05thread:1;".to_vec()),
            Incoming::Packet(b"T05thread:1;".to_vec())
        ],
        "the stop reply, then again for the client's -"
    );
}

#[test]
fn kill_ends_the_run_and_raises_the_stop_flag() {
    let mut served = Served::new();
    assert_eq!(
        served.serve(StopKind::Quiet, &framed(b"k")),
        Some(crate::machine::ExitReason::Stopped)
    );
    assert!(served.link.machine_stop.load(Ordering::SeqCst));
    assert!(
        served.link.machine_ended.load(Ordering::SeqCst),
        "a stop without `ended` is a checkpoint's pause, which the run lowers and runs on"
    );
}

#[test]
fn a_new_client_does_not_inherit_breakpoints_from_one_that_left() {
    let served = Served::new();
    let stub = GdbStub::new(served.link.clone());
    stub.connected();
    served
        .link
        .session
        .lock()
        .unwrap()
        .config
        .breakpoints
        .insert(0x1000, BreakpointKinds::default());
    // The machine runs; the detach has not reached it when the next client connects.
    stub.disconnected();
    stub.connected();
    assert!(served.link.config().breakpoints.is_empty());
}

/// The `p`/`P` number of the register gdb knows as `name`.
fn register_number(name: &str) -> usize {
    REGISTERS
        .iter()
        .position(|register| register.name == name)
        .unwrap_or_else(|| panic!("no register {name}"))
}

/// The offset of register `number` in the `g` packet.
fn register_offset(number: usize) -> usize {
    REGISTERS[..number]
        .iter()
        .map(|register| (register.bits / 8) as usize)
        .sum()
}

fn hex(bytes: &[u8]) -> String {
    String::from_utf8(to_hex(bytes)).unwrap()
}

/// `length` distinct bytes starting at `seed`.
fn pattern(seed: u8, length: usize) -> Vec<u8> {
    (0..length as u8)
        .map(|byte| seed.wrapping_add(byte))
        .collect()
}

impl Session {
    /// Every packet that answers `payload`, in order.
    fn ask_all(&mut self, payload: &str) -> Vec<String> {
        let mut out = Vec::new();
        let outcome = self.engine.process(
            &framed(payload.as_bytes()),
            &mut OneVcpu(&mut self.harness.cpu),
            &mut self.config,
            Some(self.stop),
            &mut out,
        );
        assert_eq!(outcome, None, "{payload}");
        decode(&out)
            .into_iter()
            .filter_map(|item| match item {
                Incoming::Packet(data) => Some(String::from_utf8(data).unwrap()),
                _ => None,
            })
            .collect()
    }

    /// What `monitor command` prints: the `O` packets' text, which must end in `OK`.
    fn monitor(&mut self, command: &str) -> String {
        let mut replies = self.ask_all(&format!("qRcmd,{}", hex(command.as_bytes())));
        assert_eq!(replies.pop().as_deref(), Some("OK"), "{command}");
        replies
            .iter()
            .map(|reply| {
                let output = reply.strip_prefix('O').expect("console output");
                String::from_utf8(from_hex(output.as_bytes()).unwrap()).unwrap()
            })
            .collect()
    }
}

#[test]
fn the_description_has_gdbs_avx_and_avx512_features_with_their_types() {
    let document = target_description();
    let feature = |name: &str| {
        let start = document
            .find(&format!("<feature name=\"{name}\">"))
            .unwrap_or_else(|| panic!("no feature {name}"));
        let end = start + document[start..].find("</feature>").unwrap();
        document[start..end].to_string()
    };
    let avx = feature("org.gnu.gdb.i386.avx");
    for number in 0..16 {
        assert!(
            avx.contains(&format!(
                "<reg name=\"ymm{number}h\" bitsize=\"128\" type=\"uint128\""
            )),
            "ymm{number}h"
        );
    }
    let avx512 = feature("org.gnu.gdb.i386.avx512");
    // gdb resolves a register's type within its own feature: the avx512 one defines its own.
    assert!(avx512.contains("<union id=\"vec128\">"));
    assert!(avx512.contains("<vector id=\"v2ui128\" type=\"uint128\" count=\"2\"/>"));
    for number in 16..32 {
        assert!(avx512.contains(&format!(
            "<reg name=\"xmm{number}\" bitsize=\"128\" type=\"vec128\""
        )));
        assert!(avx512.contains(&format!(
            "<reg name=\"ymm{number}h\" bitsize=\"128\" type=\"uint128\""
        )));
    }
    for number in 0..8 {
        assert!(avx512.contains(&format!(
            "<reg name=\"k{number}\" bitsize=\"64\" type=\"uint64\""
        )));
    }
    for number in 0..32 {
        assert!(avx512.contains(&format!(
            "<reg name=\"zmm{number}h\" bitsize=\"256\" type=\"v2ui128\""
        )));
    }
    // gdb's order within the feature: xmm16-31, ymm16h-31h, k0-7, zmm0h-31h.
    let at = |name: &str| avx512.find(&format!("\"{name}\"")).unwrap();
    assert!(at("xmm31") < at("ymm16h") && at("ymm31h") < at("k0") && at("k7") < at("zmm0h"));
    let system = feature("org.uemulator.x86_64.system");
    for name in ["dr0", "dr1", "dr2", "dr3", "dr6", "dr7"] {
        assert!(system.contains(&format!("<reg name=\"{name}\" bitsize=\"64\"")));
    }
    // The registers that were there before keep their numbers.
    assert_eq!(register_number("efer"), 65);
    assert_eq!(register_number("dr0"), 66);
    assert_eq!(register_number("zmm31h"), REGISTER_COUNT - 1);
}

#[test]
fn avx_and_avx512_registers_read_from_the_vector_state() {
    let mut session = Session::new(&[0xf4]);
    let cpu = &mut session.harness.cpu;
    cpu.ymm_hi[3] = 0x0303;
    cpu.zmm_hi[1] = [0x1111, 0x2222];
    cpu.zmm_extra[4] = [0x20, 0x21, 0x22, 0x23];
    cpu.opmask[6] = 0xfedc_ba98_7654_3210;
    let mut expect = |name: &str, bytes: Vec<u8>| {
        assert_eq!(
            session.ask(&format!("p{:x}", register_number(name))),
            hex(&bytes),
            "{name}"
        );
    };
    expect("ymm3h", 0x0303u128.to_le_bytes().to_vec());
    expect(
        "zmm1h",
        [0x1111u128.to_le_bytes(), 0x2222u128.to_le_bytes()].concat(),
    );
    expect("xmm20", 0x20u128.to_le_bytes().to_vec());
    expect("ymm20h", 0x21u128.to_le_bytes().to_vec());
    expect(
        "zmm20h",
        [0x22u128.to_le_bytes(), 0x23u128.to_le_bytes()].concat(),
    );
    expect("k6", 0xfedc_ba98_7654_3210u64.to_le_bytes().to_vec());
    // And the same bytes sit in the `g` packet at the description's offsets.
    let all = from_hex(session.ask("g").as_bytes()).unwrap();
    let zmm20h = register_offset(register_number("zmm20h"));
    assert_eq!(&all[zmm20h..zmm20h + 16], &0x22u128.to_le_bytes());
    assert_eq!(&all[zmm20h + 16..zmm20h + 32], &0x23u128.to_le_bytes());
    assert_eq!(zmm20h + 32 + 11 * 32, all.len());
}

#[test]
fn avx_and_avx512_registers_round_trip_through_p_and_g() {
    let mut session = Session::new(&[0xf4]);
    let writes = [
        ("ymm15h", pattern(0x10, 16)),
        ("xmm31", pattern(0x20, 16)),
        ("ymm16h", pattern(0x30, 16)),
        ("k0", pattern(0x40, 8)),
        ("zmm7h", pattern(0x50, 32)),
        ("zmm31h", pattern(0x80, 32)),
    ];
    for (name, bytes) in &writes {
        let number = register_number(name);
        assert_eq!(
            session.ask(&format!("P{number:x}={}", hex(bytes))),
            "OK",
            "{name}"
        );
        assert_eq!(session.ask(&format!("p{number:x}")), hex(bytes), "{name}");
    }
    let word = |bytes: &[u8]| u128::from_le_bytes(bytes.try_into().unwrap());
    let cpu = &session.harness.cpu;
    assert_eq!(cpu.ymm_hi[15], word(&writes[0].1));
    assert_eq!(cpu.zmm_extra[15][0], word(&writes[1].1));
    assert_eq!(cpu.zmm_extra[0][1], word(&writes[2].1));
    assert_eq!(
        cpu.opmask[0],
        u64::from_le_bytes(writes[3].1[..].try_into().unwrap())
    );
    assert_eq!(
        cpu.zmm_hi[7],
        [word(&writes[4].1[..16]), word(&writes[4].1[16..])]
    );
    assert_eq!(
        cpu.zmm_extra[15][2..],
        [word(&writes[5].1[..16]), word(&writes[5].1[16..])]
    );
    assert_eq!(
        session.ask(&format!("P{:x}=0011", register_number("zmm0h"))),
        "E03",
        "a wrong width"
    );

    // `G` with every new kind changed at once.
    let mut bytes = from_hex(session.ask("g").as_bytes()).unwrap();
    let changes = [
        ("ymm0h", pattern(0xa0, 16)),
        ("xmm16", pattern(0xb0, 16)),
        ("ymm31h", pattern(0xc0, 16)),
        ("k7", pattern(0xd0, 8)),
        ("zmm15h", pattern(0xe0, 32)),
        ("zmm16h", pattern(0x60, 32)),
    ];
    for (name, value) in &changes {
        let offset = register_offset(register_number(name));
        bytes[offset..offset + value.len()].copy_from_slice(value);
    }
    assert_eq!(session.ask(&format!("G{}", hex(&bytes))), "OK");
    assert_eq!(session.ask("g"), hex(&bytes));
    let cpu = &session.harness.cpu;
    assert_eq!(cpu.ymm_hi[0], word(&changes[0].1));
    assert_eq!(cpu.zmm_extra[0][0], word(&changes[1].1));
    assert_eq!(cpu.zmm_extra[15][1], word(&changes[2].1));
    assert_eq!(
        cpu.opmask[7],
        u64::from_le_bytes(changes[3].1[..].try_into().unwrap())
    );
    assert_eq!(
        cpu.zmm_hi[15],
        [word(&changes[4].1[..16]), word(&changes[4].1[16..])]
    );
    assert_eq!(
        cpu.zmm_extra[0][2..],
        [word(&changes[5].1[..16]), word(&changes[5].1[16..])]
    );
}

/// DR7 L0 with R/W0 = 00 (execute) and LEN0 = 00.
const DR7_L0_EXECUTE: u64 = 1;
/// The bit of DR7 that always reads as one.
const DR7_FIXED_ONE: u64 = 0x400;

#[test]
fn debug_registers_are_the_guests_and_write_as_mov_dr_does() {
    // nop; nop; hlt
    let mut session = Session::new(&[0x90, 0x90, 0xf4]);
    let (dr0, dr6, dr7) = (
        register_number("dr0"),
        register_number("dr6"),
        register_number("dr7"),
    );
    session.harness.cpu.dr[2] = 0x1234;
    assert_eq!(session.register(register_number("dr2")), 0x1234);
    let reset_dr7 = session.harness.cpu.dr[7];
    assert_eq!(session.register(dr7), reset_dr7);
    // DR6 and DR7 are 32 bits: a write with an upper bit set faults for MOV DR and is refused.
    assert_eq!(session.ask(&format!("P{dr7:x}={}", hex64(1 << 32))), "E03");
    assert_eq!(session.ask(&format!("P{dr6:x}={}", hex64(1 << 40))), "E03");
    assert_eq!(session.harness.cpu.dr[7], reset_dr7);
    // A guest breakpoint the debugger sets fires in the guest, as if the guest had set it.
    assert_eq!(
        session.ask(&format!("P{dr0:x}={}", hex64(CODE_BASE + 1))),
        "OK"
    );
    assert_eq!(
        session.ask(&format!("P{dr7:x}={}", hex64(DR7_L0_EXECUTE))),
        "OK"
    );
    assert_eq!(
        session.harness.cpu.dr[7],
        DR7_L0_EXECUTE | DR7_FIXED_ONE,
        "the fixed bits apply"
    );
    assert!(matches!(
        session.harness.run(10),
        crate::testkit::Stop::Fault { vector: 1, .. }
    ));
    assert_eq!(session.harness.cpu.rip, CODE_BASE + 1);
    // `G` takes the guest's debug registers too, and refuses as a whole.
    let mut bytes = from_hex(session.ask("g").as_bytes()).unwrap();
    let offset = register_offset(dr7);
    bytes[offset + 4] = 1;
    assert_eq!(session.ask(&format!("G{}", hex(&bytes))), "E03");
    bytes[offset..offset + 8].copy_from_slice(&0u64.to_le_bytes());
    assert_eq!(session.ask(&format!("G{}", hex(&bytes))), "OK");
    assert_eq!(session.harness.cpu.dr[7], DR7_FIXED_ONE);
}

#[test]
fn q_supported_offers_the_thread_list_and_q_host_info_describes_the_target_for_lldb() {
    let mut session = Session::new(&[0xf4]);
    assert!(session.ask("qSupported").contains("qXfer:threads:read+"));
    let info = session.ask("qHostInfo");
    let fields: Vec<(&str, &str)> = info
        .trim_end_matches(';')
        .split(';')
        .map(|field| field.split_once(':').unwrap())
        .collect();
    let field = |key| fields.iter().find(|(name, _)| *name == key).unwrap().1;
    assert_eq!(
        from_hex(field("triple").as_bytes()).unwrap(),
        b"x86_64-unknown-unknown"
    );
    assert_eq!(field("ptrsize"), "8");
    assert_eq!(field("endian"), "little");
    assert_eq!(field("watchpoint_exceptions_received"), "after");
}

#[test]
fn the_thread_list_names_every_vcpu_in_windows() {
    let mut cpus = vcpus(3);
    cpus[2].halted = true;
    cpus[2].wait_for_sipi = false;
    let mut engine = Engine::new();
    let mut config = DebugConfig::default();
    let mut ask = |payload: &str| {
        let mut out = Vec::new();
        engine.process(
            &framed(payload.as_bytes()),
            &mut SharedVcpus {
                cpus: &mut cpus,
                active: 0,
            },
            &mut config,
            None,
            &mut out,
        );
        decode(&out)
            .into_iter()
            .find_map(|item| match item {
                Incoming::Packet(data) => Some(String::from_utf8(data).unwrap()),
                _ => None,
            })
            .unwrap_or_default()
    };
    ask("QStartNoAckMode");
    let mut document = String::new();
    loop {
        let reply = ask(&format!("qXfer:threads:read::{:x},40", document.len()));
        let (marker, data) = reply.split_at(1);
        document += data;
        if marker == "l" {
            break;
        }
        assert_eq!(marker, "m", "{reply}");
    }
    assert!(document.starts_with("<?xml version=\"1.0\"?>\n<threads>\n"));
    assert!(document.contains("<thread id=\"1\" core=\"0\" name=\"CPU#0\">CPU#0</thread>"));
    assert!(document.contains(
        "<thread id=\"2\" core=\"1\" name=\"CPU#1\">CPU#1 [waiting for start-up]</thread>"
    ));
    assert!(
        document.contains("<thread id=\"3\" core=\"2\" name=\"CPU#2\">CPU#2 [halted]</thread>")
    );
    assert!(document.ends_with("</threads>\n"));
    assert_eq!(ask("qXfer:threads:read:other:0,100"), "E00");
    assert_eq!(ask("qXfer:threads:read::zz"), "E01");
}

#[test]
fn monitor_help_and_unknown_commands_print_the_command_list() {
    let mut session = Session::new(&[0xf4]);
    let help = session.monitor("help");
    for command in [
        "info registers",
        "info cpus",
        "msr INDEX",
        "translate ADDRESS",
    ] {
        assert!(help.contains(command), "{help}");
    }
    assert_eq!(session.monitor(""), help);
    let unknown = session.monitor("frobnicate now");
    assert!(
        unknown.starts_with("unknown command: frobnicate now\n"),
        "{unknown}"
    );
    assert!(unknown.ends_with(&help));
    assert_eq!(session.ask("qRcmd,zz"), "E01");
}

#[test]
fn monitor_info_registers_shows_what_the_register_packets_do_not() {
    let mut session = Session::new(&[0xf4]);
    let cpu = &mut session.harness.cpu;
    cpu.gpr[RBX] = 0xb0b;
    cpu.seg[crate::cpu::SEG_GS].base = 0xffff_8880_1234_0000;
    cpu.gdtr.base = 0x5000;
    cpu.gdtr.limit = 0x7f;
    cpu.tr.sel = 0x40;
    cpu.dr[3] = 0xd3;
    let (cs, gs, cr3) = (
        cpu.seg[crate::cpu::SEG_CS],
        cpu.seg[crate::cpu::SEG_GS],
        cpu.cr3,
    );
    let text = session.monitor("info registers");
    for line in [
        "rbx=0000000000000b0b".to_string(),
        format!(
            "cs   {:04x} base={:016x} limit={:08x} flags={:08x}",
            cs.sel, cs.base, cs.limit, cs.flags
        ),
        format!("gs   {:04x} base=ffff888012340000", gs.sel),
        "tr   0040 base=".into(),
        "gdtr base=0000000000005000 limit=007f".into(),
        format!("cr3={cr3:016x}"),
        "dr3=00000000000000d3".into(),
    ] {
        assert!(text.contains(&line), "{line} in\n{text}");
    }
}

#[test]
fn monitor_msr_reads_as_rdmsr_does_and_reports_a_general_protection_fault() {
    let mut session = Session::new(&[0xf4]);
    session.harness.cpu.lstar = 0xffff_ffff_8100_0040;
    assert_eq!(
        session.monitor("msr 0xc0000082"),
        "msr 0xc0000082 = 0xffffffff81000040\n"
    );
    assert_eq!(
        session.monitor("msr c0000082"),
        "msr 0xc0000082 = 0xffffffff81000040\n",
        "the 0x is optional"
    );
    let pat = session.harness.cpu.pat;
    assert_eq!(
        session.monitor("msr 277"),
        format!("msr 0x277 = {pat:#018x}\n")
    );
    assert_eq!(
        session.monitor("msr 0xdeadbeef"),
        "msr 0xdeadbeef: #GP (no such MSR)\n"
    );
    assert_eq!(
        session.monitor("msr 100000000"),
        "not an MSR index: 100000000\n"
    );
    assert_eq!(session.monitor("msr nope"), "not an MSR index: nope\n");
}

#[test]
fn monitor_translate_walks_the_selected_vcpus_page_tables() {
    let mut session = Session::new(&[0xf4]);
    assert_eq!(
        session.monitor(&format!("translate {SCRATCH:x}")),
        format!("{SCRATCH:#018x} -> {SCRATCH:#x}\n")
    );
    assert_eq!(
        session.monitor("translate ffff800000203000"),
        "0xffff800000203000 is not mapped\n"
    );
    assert_eq!(session.monitor("translate zz"), "not an address: zz\n");
}

#[test]
fn monitor_commands_look_at_the_vcpu_hg_selects() {
    let mut cpus = two_vcpus();
    cpus[0].rip = 0x1000;
    cpus[1].rip = 0x2000;
    cpus[1].lstar = 0x2222;
    let mut engine = Engine::new();
    let mut config = DebugConfig::default();
    let mut monitor = |payload: &str| {
        let mut out = Vec::new();
        engine.process(
            &framed(payload.as_bytes()),
            &mut SharedVcpus {
                cpus: &mut cpus,
                active: 0,
            },
            &mut config,
            None,
            &mut out,
        );
        decode(&out)
            .into_iter()
            .filter_map(|item| match item {
                Incoming::Packet(data) => Some(String::from_utf8(data).unwrap()),
                _ => None,
            })
            .filter_map(|reply| {
                let output = reply.strip_prefix('O')?;
                Some(String::from_utf8(from_hex(output.as_bytes())?).unwrap())
            })
            .collect::<String>()
    };
    monitor("QStartNoAckMode");
    let command = |text: &str| format!("qRcmd,{}", hex(text.as_bytes()));
    assert_eq!(
        monitor(&command("info cpus")),
        "* CPU#0 rip=0000000000001000\n  CPU#1 [waiting for start-up] rip=0000000000002000\n"
    );
    monitor("Hg2");
    assert!(monitor(&command("info cpus")).contains("* CPU#1"));
    assert!(monitor(&command("info registers")).starts_with("rip=0000000000002000"));
    assert_eq!(
        monitor(&command("msr c0000082")),
        "msr 0xc0000082 = 0x0000000000002222\n"
    );
}
