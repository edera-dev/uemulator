//! Which encodings raise #UD, over the whole opcode space: every legacy map under each mandatory
//! prefix and REX.W in 64-bit and 32-bit code, and every VEX and EVEX map under every pp, W,
//! length, vvvv, mask and broadcast. The hardware's answers are run-length coded in
//! `data/opcodes_<space>.bin` (`hack/hwcorpus/opcode_map.py`); the loops here must visit the
//! encodings in the order `hack/hwcorpus/opcode_space.py` does.

use std::fmt::Write as _;

use super::environment::enter_user_process;
use super::{
    CODE_BASE, CR4_OSFXSR, CR4_OSXMMEXCPT, CR4_OSXSAVE, Harness, SCRATCH, Stop, XCR0_SUPPORTED, hex,
};
use crate::cpu::Seg;
use crate::cpu::exception::VECTOR_INVALID_OPCODE;
use crate::testkit::{RBP, RBX, RCX, RDI, RSI, RSP, STACK_TOP};

const R15: usize = 15;

/// The run-length coded outcomes (`opcode_map.py`).
const UNDEFINED: u64 = 0;
const DEFINED: u64 = 1;
/// An encoding Intel and AMD disagree about, or whose existence is a CPU feature the recording
/// host lacks: anything goes.
const NOT_COMPARED: u64 = 2;
const OUTCOME_BITS: u32 = 2;

/// Follows every encoding, as on the host: hlt, and the value of any immediate.
const FILL: [u8; 12] = [0xf4; 12];
/// How many mismatches a failure lists.
const LISTED: usize = 60;

/// The mandatory prefixes, and lock, that the legacy maps are walked under.
const LEGACY_PREFIXES: [&[u8]; 7] = [
    &[],
    &[0x66],
    &[0xf3],
    &[0xf2],
    &[0x66, 0xf3],
    &[0x66, 0xf2],
    &[0xf0],
];
const LEGACY_MAPS: [&[u8]; 4] = [&[], &[0x0f], &[0x0f, 0x38], &[0x0f, 0x3a]];
/// The opcodes whose memory operand is a vector of addresses, in map 0f38.
const VSIB_OPCODES: [u8; 10] = [0x90, 0x91, 0x92, 0x93, 0xa0, 0xa1, 0xa2, 0xa3, 0xc6, 0xc7];
const MAP_0F38: u8 = 2;

/// ModRM and displacement of the probed operand: register 2 (or `rm`), or [r15 + 0x40]
/// ([edi + 0x40] in 32-bit code), with xmm4 as the index of a vector-addressed form.
fn operand(memory: bool, vsib: bool, reg: u8, rm: u8) -> Vec<u8> {
    const BASE: u8 = 7;
    const DISPLACEMENT: u8 = 0x40;
    const VSIB_INDEX_4: u8 = 4 << 3 | BASE;
    let reg = (reg & 7) << 3;
    match (memory, vsib) {
        (false, _) => vec![0xc0 | reg | rm],
        (true, false) => vec![0x40 | reg | BASE, DISPLACEMENT],
        (true, true) => vec![0x44 | reg, VSIB_INDEX_4, DISPLACEMENT],
    }
}

/// Prefixes and escapes of the one-byte map; REX, VEX, EVEX and d5 (REX2) come on top.
fn skipped_opcode(map: usize, op: u8, compat32: bool) -> bool {
    match (map, op) {
        (0, 0x26 | 0x2e | 0x36 | 0x3e | 0x64..=0x67 | 0xf0 | 0xf2 | 0xf3 | 0x0f) => true,
        (0, 0x62 | 0xc4 | 0xc5) => true,
        (0, 0x40..=0x4f | 0xd5) => !compat32,
        // the three-byte maps; syscall and sysenter, which the recorder cannot run
        (1, 0x38 | 0x3a | 0x05 | 0x34) => true,
        _ => false,
    }
}

/// Whether every ModRM.rm value of the register form is walked.
fn modrm_selected(map: usize, op: u8) -> bool {
    matches!(
        (map, op),
        (0, 0xd8..=0xdf | 0xc6 | 0xc7) | (1, 0x01 | 0xae | 0x1e | 0xc7)
    )
}

/// 0f 01 encodings that would call the recorder's hypervisor.
fn hypercall(reg: u8, rm: u8) -> bool {
    matches!(0xc0 | reg << 3 | rm, 0xc0..=0xc7 | 0xcc..=0xcf | 0xd4 | 0xd9)
}

fn legacy_space(compat32: bool, visit: &mut dyn FnMut(Vec<u8>)) {
    const REX: u8 = 0x40;
    const REX_W: u8 = 8;
    let widths: &[u8] = if compat32 { &[0] } else { &[0, REX_W] };
    for prefix in LEGACY_PREFIXES {
        for &w in widths {
            for (map, escape) in LEGACY_MAPS.iter().enumerate() {
                for op in 0..=255u8 {
                    if skipped_opcode(map, op, compat32) {
                        continue;
                    }
                    let mut encode = |memory: bool, reg: u8, rm: u8| {
                        let rex = REX | w | (memory && !compat32) as u8;
                        let mut code = prefix.to_vec();
                        if rex != REX {
                            code.push(rex);
                        }
                        code.extend_from_slice(escape);
                        code.push(op);
                        code.extend(operand(memory, false, reg, rm));
                        visit(code);
                    };
                    for reg in 0..8 {
                        encode(true, reg, 0);
                        if modrm_selected(map, op) {
                            for rm in 0..8 {
                                if (map, op) != (1, 0x01) || !hypercall(reg, rm) {
                                    encode(false, reg, rm);
                                }
                            }
                        } else {
                            encode(false, reg, 2);
                        }
                    }
                }
            }
        }
    }
}

fn vex_space(compat32: bool, visit: &mut dyn FnMut(Vec<u8>)) {
    const NO_R_X: u8 = 0xc0;
    for map in 1..=3u8 {
        for op in 0..=255u8 {
            for pp in 0..4u8 {
                for w in 0..2u8 {
                    for length in 0..2u8 {
                        for memory in [false, true] {
                            for vvvv in [0u8, 5] {
                                for reg in 0..8 {
                                    let vsib = map == MAP_0F38 && VSIB_OPCODES.contains(&op);
                                    let not_b = ((compat32 || !memory) as u8) << 5;
                                    let mut code = vec![
                                        0xc4,
                                        NO_R_X | not_b | map,
                                        w << 7 | (!vvvv & 15) << 3 | length << 2 | pp,
                                        op,
                                    ];
                                    code.extend(operand(memory, vsib, reg, 2));
                                    visit(code);
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

fn evex_space(compat32: bool, visit: &mut dyn FnMut(Vec<u8>)) {
    const NO_R_X_R4: u8 = 0xd0;
    const ALWAYS_ONE: u8 = 4;
    const NO_V4: u8 = 8;
    for map in [1u8, 2, 3, 5, 6] {
        for op in 0..=255u8 {
            let group = matches!((map, op), (1, 0x71..=0x73) | (2, 0xc6 | 0xc7));
            let vsib = map == MAP_0F38 && VSIB_OPCODES.contains(&op);
            let regs = if group { 0..8 } else { 1..2 };
            for bits in 0..4 * 2 * 4 * 2 * 2 * 2u32 {
                let vvvv = [0u8, 5][bits as usize & 1];
                let broadcast = (bits >> 1 & 1) as u8;
                let memory = bits >> 2 & 1 != 0;
                let length = (bits >> 3 & 3) as u8;
                let w = (bits >> 5 & 1) as u8;
                let pp = (bits >> 6) as u8;
                for reg in regs.clone() {
                    for mask in 0..2u8 {
                        for zero in 0..2u8 {
                            let not_b = ((compat32 || !memory) as u8) << 5;
                            let mut code = vec![
                                0x62,
                                NO_R_X_R4 | not_b | map,
                                w << 7 | (!vvvv & 15) << 3 | ALWAYS_ONE | pp,
                                zero << 7 | length << 5 | broadcast << 4 | NO_V4 | mask,
                                op,
                            ];
                            code.extend(operand(memory, vsib, reg, 2));
                            visit(code);
                        }
                    }
                }
            }
        }
    }
}

/// The outcomes of `data/opcodes_<space>.bin`, one per encoding.
fn outcomes(data: &[u8]) -> impl Iterator<Item = u64> + '_ {
    let mut bytes = data.iter();
    std::iter::from_fn(move || {
        let mut number = 0u64;
        for shift in (0..).step_by(7) {
            let &byte = bytes.next()?;
            number |= (byte as u64 & 0x7f) << shift;
            if byte & 0x80 == 0 {
                break;
            }
        }
        let outcome = number & ((1 << OUTCOME_BITS) - 1);
        Some(std::iter::repeat_n(
            outcome,
            (number >> OUTCOME_BITS) as usize,
        ))
    })
    .flatten()
}

/// A ring-3 process that runs one encoding after another.
struct Prober {
    harness: Harness,
    segments: [Seg; 6],
    flags: u64,
}

impl Prober {
    fn new(compat32: bool) -> Prober {
        let mut harness = Harness::new(&[]);
        harness.cpu.cr4 |= CR4_OSFXSR | CR4_OSXMMEXCPT | CR4_OSXSAVE;
        harness.cpu.xcr0 = XCR0_SUPPORTED;
        enter_user_process(&mut harness, compat32);
        Prober {
            segments: harness.cpu.seg,
            flags: harness.cpu.eflags,
            harness,
        }
    }

    fn is_undefined(&mut self, code: &[u8]) -> bool {
        let h = &mut self.harness;
        // What an earlier encoding can leave behind that changes whether or how a later one
        // faults: segments, a pending x87 exception, the direction and trap flags.
        h.cpu.seg = self.segments;
        h.cpu.eflags = self.flags;
        h.cpu.fsw = 0;
        h.cpu.ftw = 0;
        h.write(CODE_BASE, code);
        h.write(CODE_BASE + code.len() as u64, &FILL);
        h.cpu.flush_decode();
        let mut gpr = [0x1234_5678_9abc_def0; 16];
        gpr[RSP] = STACK_TOP;
        gpr[RBP] = 0x7f_0000;
        gpr[RCX] = 1;
        gpr[RBX] = SCRATCH + 0x2000;
        gpr[RSI] = SCRATCH + 0x4000;
        gpr[RDI] = SCRATCH + 0x8000;
        gpr[R15] = SCRATCH + 0x8000;
        h.cpu.gpr = gpr;
        h.cpu.rip = CODE_BASE;
        h.cpu.halted = false;
        matches!(h.run(1), Stop::Fault { vector, .. } if vector == VECTOR_INVALID_OPCODE)
    }
}

/// Calls its argument with each encoding of a space, in the recorder's order.
type Space<'a> = &'a dyn Fn(&mut dyn FnMut(Vec<u8>));

fn check(compat32: bool, data: &[u8], space: Space) {
    let mut outcomes = outcomes(data);
    let mut prober = Prober::new(compat32);
    let mut report = String::new();
    let mut mismatches = 0;
    space(&mut |code| {
        let expected = outcomes.next().expect("fewer outcomes than encodings");
        if expected == NOT_COMPARED {
            return;
        }
        assert!(expected == UNDEFINED || expected == DEFINED);
        let undefined = prober.is_undefined(&code);
        if undefined != (expected == UNDEFINED) {
            mismatches += 1;
            if mismatches <= listed() {
                let hardware = if undefined { "defined" } else { "#UD" };
                let _ = writeln!(report, "  {}: hardware {hardware}", hex(&code));
            }
        }
    });
    assert!(outcomes.next().is_none(), "more outcomes than encodings");
    assert_eq!(
        mismatches, 0,
        "encodings the emulator disagrees about:\n{report}"
    );
}

fn listed() -> usize {
    std::env::var("UEMULATOR_HWCORPUS_SHOWN").map_or(LISTED, |n| n.parse().unwrap())
}

#[test]
fn legacy_opcodes_in_64_bit_code() {
    check(
        false,
        include_bytes!("data/opcodes_legacy64.bin"),
        &|visit| legacy_space(false, visit),
    );
}

#[test]
fn legacy_opcodes_in_32_bit_code() {
    check(
        true,
        include_bytes!("data/opcodes_legacy32.bin"),
        &|visit| legacy_space(true, visit),
    );
}

#[test]
fn vex_opcodes_in_64_bit_code() {
    check(false, include_bytes!("data/opcodes_vex64.bin"), &|visit| {
        vex_space(false, visit)
    });
}

#[test]
fn vex_opcodes_in_32_bit_code() {
    check(true, include_bytes!("data/opcodes_vex32.bin"), &|visit| {
        vex_space(true, visit)
    });
}

#[test]
fn evex_opcodes_in_64_bit_code() {
    check(false, include_bytes!("data/opcodes_evex64.bin"), &|visit| {
        evex_space(false, visit)
    });
}

#[test]
fn evex_opcodes_in_32_bit_code() {
    check(true, include_bytes!("data/opcodes_evex32.bin"), &|visit| {
        evex_space(true, visit)
    });
}
