//! Integer instructions whose operands are guest registers the aarch64 backend holds in host
//! registers, which it operates on without copies (`emit::Gen::define_gpr`): every pairing of
//! destination and source over pinned and unpinned registers, the same register twice, a
//! destination that is the address's base or index, a flag record still naming the destination's
//! old value, and loads that fault, which must leave the destination and the flags alone.

use super::diff_tests::*;
use crate::testkit::*;

const RBX_REGISTER: u8 = 3;
const RSP_REGISTER: u8 = 4;
const RDI_REGISTER: u8 = 7;
const R15_REGISTER: u8 = 15;
/// Two of rax..rdi, a register of r8..r11 and one of r12..r14.
const REGISTERS: [u8; 4] = [0, 1, 9, 13];
const GENERAL_PROTECTION: u8 = 13;
const NON_CANONICAL: u64 = 0x8000_0000_0000_0000;
const HLT: u8 = 0xf4;
/// pushfq; pop r8
const FLAGS_TO_R8: [u8; 3] = [0x9c, 0x41, 0x58];

#[derive(Clone, Copy)]
enum Operand {
    Register(u8),
    Memory {
        base: Option<u8>,
        /// Register and log2 of the scale.
        index: Option<(u8, u8)>,
        displacement: i32,
    },
}

fn at(base: u8, displacement: i32) -> Operand {
    Operand::Memory {
        base: Some(base),
        index: None,
        displacement,
    }
}

/// A legacy-encoded instruction with a ModRM byte.
#[derive(Clone, Copy, Debug)]
struct Form {
    prefix: &'static [u8],
    wide: bool,
    opcode: &'static [u8],
    /// Emits a REX prefix even when it says nothing, which makes byte registers 4..7 the low
    /// bytes of rsp..rdi.
    force_rex: bool,
    /// The destination is ModRM.rm.
    to_rm: bool,
}

const fn form(prefix: &'static [u8], wide: bool, opcode: &'static [u8]) -> Form {
    Form {
        prefix,
        wide,
        opcode,
        force_rex: true,
        to_rm: false,
    }
}

const fn no_rex(opcode: &'static [u8]) -> Form {
    Form {
        prefix: &[],
        wide: false,
        opcode,
        force_rex: false,
        to_rm: false,
    }
}

impl Form {
    fn encode(&self, reg: u8, rm: Operand) -> Vec<u8> {
        let r = reg >> 3;
        let mut x = 0;
        let b;
        let mut tail = Vec::new();
        match rm {
            Operand::Register(rm) => {
                b = rm >> 3;
                tail.push(0xc0 | (reg & 7) << 3 | rm & 7);
            }
            Operand::Memory {
                base,
                index,
                displacement,
            } => {
                // Always a SIB byte; no base is mod 0 with base 5, which has a disp32 too.
                let mode = if base.is_some() { 0x80 } else { 0 };
                tail.push(mode | (reg & 7) << 3 | 4);
                let (index, scale) = index.unwrap_or((RSP_REGISTER, 0));
                let base = base.unwrap_or(5);
                x = index >> 3;
                b = base >> 3;
                tail.push(scale << 6 | (index & 7) << 3 | base & 7);
                tail.extend_from_slice(&displacement.to_le_bytes());
            }
        }
        let rex = 0x40 | (self.wide as u8) << 3 | r << 2 | x << 1 | b;
        let mut code = self.prefix.to_vec();
        if rex != 0x40 || self.force_rex {
            code.push(rex);
        }
        code.extend_from_slice(self.opcode);
        code.extend_from_slice(&tail);
        code
    }

    /// `op dst, src`.
    fn between(&self, dst: u8, src: u8) -> Vec<u8> {
        if self.to_rm {
            self.encode(src, Operand::Register(dst))
        } else {
            self.encode(dst, Operand::Register(src))
        }
    }
}

const MOV_STORE_64: Form = form(&[], true, &[0x89]);
const ADD_64: Form = form(&[], true, &[0x03]);
const CMP_64: Form = form(&[], true, &[0x3b]);
const LEA_64: Form = form(&[], true, &[0x8d]);
const LEA_32: Form = form(&[], false, &[0x8d]);

/// `op reg, r/m` that write a general register and leave the flags alone.
const MOVES: [Form; 21] = [
    form(&[], true, &[0x8b]),
    form(&[], false, &[0x8b]),
    form(&[0x66], false, &[0x8b]),
    form(&[], false, &[0x8a]),
    no_rex(&[0x8a]),
    form(&[], true, &[0x63]),
    form(&[], false, &[0x0f, 0xb6]),
    form(&[], true, &[0x0f, 0xb6]),
    form(&[0x66], false, &[0x0f, 0xb6]),
    no_rex(&[0x0f, 0xb6]),
    form(&[], false, &[0x0f, 0xb7]),
    form(&[], true, &[0x0f, 0xb7]),
    form(&[], false, &[0x0f, 0xbe]),
    form(&[], true, &[0x0f, 0xbe]),
    form(&[0x66], false, &[0x0f, 0xbe]),
    no_rex(&[0x0f, 0xbe]),
    form(&[], false, &[0x0f, 0xbf]),
    form(&[], true, &[0x0f, 0xbf]),
    // cmovb at each size
    form(&[], true, &[0x0f, 0x42]),
    form(&[], false, &[0x0f, 0x42]),
    form(&[0x66], false, &[0x0f, 0x42]),
];

/// The same as `check_with`, and once more with the ordered accesses of a multi-threaded guest.
#[track_caller]
fn check_orderings(code: &[u8], setup: impl Fn(&mut Harness), expected: Stop) {
    check_stop_with(code, &setup, expected);
    let _guard = super::serialize_jit_tests();
    let mut interpreter = Harness::new(code);
    setup(&mut interpreter);
    #[cfg_attr(not(feature = "jit"), allow(unused_variables))]
    let interpreter_stop = interpreter.run(1_000_000);
    let mut jitted = Harness::new(code);
    setup(&mut jitted);
    jitted.cpu.ordered_memory = true;
    #[cfg(feature = "jit")]
    if jitted.enable_jit() {
        jitted.cpu.jit.as_mut().unwrap().set_ordered_memory(true);
        assert_eq!(jitted.run(1_000_000), interpreter_stop);
        assert_eq!(jitted.snapshot(), interpreter.snapshot());
    }
}

/// Every `lea` shape into a register that may be its base or its index, all in a row so that each
/// result feeds the next, and each stored for the comparison.
#[test]
fn lea_into_its_own_operands() {
    const DISPLACEMENTS: [i32; 10] = [
        0,
        8,
        -8,
        0xfff,
        0x1000,
        -0x5000,
        0x12345,
        -0x12_3456,
        0x7fff_ffff,
        i32::MIN,
    ];
    let bases = [None, Some(0), Some(9), Some(13)];
    let indexes = [None, Some(0), Some(1), Some(9)];
    for lea in [LEA_64, LEA_32] {
        for base in bases {
            for index in indexes {
                let mut code = Vec::new();
                let mut slot = 0;
                for dst in [0, 1, 9] {
                    for scale in 0..4 {
                        for displacement in DISPLACEMENTS {
                            code.extend(lea.encode(
                                dst,
                                Operand::Memory {
                                    base,
                                    index: index.map(|index| (index, scale)),
                                    displacement,
                                },
                            ));
                            code.extend(MOV_STORE_64.encode(dst, at(RDI_REGISTER, slot)));
                            slot += 8;
                        }
                    }
                }
                code.push(HLT);
                check_with(&code, seed_dirty_upper_halves);
                check_with(&code, seed_registers_and_memory);
            }
        }
    }
}

#[test]
fn moves_between_every_pair_of_registers() {
    for op in MOVES {
        for dst in REGISTERS {
            for src in REGISTERS.into_iter().chain([RSP_REGISTER]) {
                // The record of the add names `dst`, which the move overwrites.
                let mut code = ADD_64.between(dst, RBX_REGISTER);
                code.extend(op.between(dst, src));
                code.extend(MOV_STORE_64.encode(dst, at(RDI_REGISTER, 0)));
                // Without REX the byte registers include ah..bh.
                code.extend(op.between(RSP_REGISTER + 1, src));
                code.extend(FLAGS_TO_R8);
                code.push(HLT);
                check_with(&code, seed_dirty_upper_halves);
                check_with(&code, seed_registers_and_memory);
            }
        }
    }
}

/// The first load of a page takes the slow path and the second is inline.
#[test]
fn loads_land_in_the_destination() {
    for op in MOVES {
        for dst in REGISTERS {
            for base in [RDI_REGISTER, dst] {
                let mut code = CMP_64.between(dst, RBX_REGISTER);
                code.extend(op.encode(dst, at(base, 8)));
                code.extend(MOV_STORE_64.encode(dst, at(RDI_REGISTER, 0x100)));
                code.extend(op.encode(dst, at(RDI_REGISTER, 0x20)));
                code.extend(MOV_STORE_64.encode(dst, at(RDI_REGISTER, 0x108)));
                code.extend(op.encode(dst, at(RDI_REGISTER, 0x31)));
                code.extend(FLAGS_TO_R8);
                code.push(HLT);
                let setup = |harness: &mut Harness| {
                    seed_registers_and_memory(harness);
                    harness.cpu.gpr[base as usize] = harness.cpu.gpr[RDI_REGISTER as usize];
                };
                check_orderings(&code, setup, Stop::Halted);
            }
        }
    }
}

#[test]
fn a_faulting_load_leaves_the_destination_and_the_flags() {
    for op in MOVES {
        for dst in REGISTERS {
            for base in [R15_REGISTER, dst] {
                let mut code = ADD_64.between(RBX_REGISTER, dst);
                code.extend(CMP_64.between(dst, RBX_REGISTER));
                code.extend(op.encode(dst, at(base, 8)));
                code.push(HLT);
                let setup = |harness: &mut Harness| {
                    seed_registers_and_memory(harness);
                    harness.cpu.gpr[base as usize] = NON_CANONICAL;
                };
                check_orderings(&code, setup, fault(GENERAL_PROTECTION, Some(0)));
            }
        }
    }
}

/// Stores of the register itself and of zero, through the slow path and inline.
#[test]
fn stores_take_the_register_itself() {
    let stores = [
        form(&[], true, &[0x89]),
        form(&[], false, &[0x89]),
        form(&[0x66], false, &[0x89]),
        form(&[], false, &[0x88]),
        no_rex(&[0x88]),
    ];
    for op in stores {
        for src in REGISTERS.into_iter().chain([RSP_REGISTER, RDI_REGISTER]) {
            let mut code = ADD_64.between(src, RBX_REGISTER);
            code.extend(MOV_STORE_64.between(RBX_REGISTER, RDI_REGISTER));
            for slot in [0, 8, 0x13] {
                code.extend(op.encode(src, at(RBX_REGISTER, slot)));
            }
            code.extend(FLAGS_TO_R8);
            code.push(HLT);
            // The add moved rsp or rdi off its page: put a value there that stays on one.
            let setup = |harness: &mut Harness| {
                seed_registers_and_memory(harness);
                harness.cpu.gpr[RBX_REGISTER as usize] = 0x40;
            };
            check_orderings(&code, setup, Stop::Halted);
        }
    }
    // mov qword [rdi], 0; mov dword [rdi + 12], 0; mov word [rdi + 17], 0; mov byte [rdi + 21], 0;
    // mov dword [rdi + 24], 5; hlt
    check_orderings(
        &[
            0x48, 0xc7, 0x07, 0x00, 0x00, 0x00, 0x00, 0xc7, 0x47, 0x0c, 0x00, 0x00, 0x00, 0x00,
            0x66, 0xc7, 0x47, 0x11, 0x00, 0x00, 0xc6, 0x47, 0x15, 0x00, 0xc7, 0x47, 0x18, 0x05,
            0x00, 0x00, 0x00, 0xf4,
        ],
        seed_registers_and_memory,
        Stop::Halted,
    );
}

/// A device gets the value of a narrow store alone, not the rest of the register it came from: the
/// I/O APIC takes the whole dword of a write to its window.
#[test]
fn a_narrow_store_to_a_device_has_no_upper_bits() {
    /// mov ebx, 0xfec00000; mov dword [rbx], 0x10 (the low half of pin 0's redirection entry)
    const SELECT_REDIRECTION: [u8; 11] = [
        0xbb, 0x00, 0x00, 0xc0, 0xfe, 0xc7, 0x03, 0x10, 0x00, 0x00, 0x00,
    ];
    /// mov r8d, [rbx + 0x10]; hlt
    const READ_BACK: [u8; 5] = [0x44, 0x8b, 0x43, 0x10, 0xf4];
    const WINDOW: i32 = 0x10;
    for op in [form(&[0x66], false, &[0x89]), form(&[], false, &[0x88])] {
        for src in REGISTERS.into_iter().chain([RSP_REGISTER, RDI_REGISTER]) {
            let mut code = SELECT_REDIRECTION.to_vec();
            code.extend(op.encode(src, at(RBX_REGISTER, WINDOW)));
            code.extend(READ_BACK);
            let setup = |harness: &mut Harness| {
                harness.cpu.gpr.fill(0xffff_ffff_ffff_0041);
            };
            check_orderings(&code, setup, Stop::Halted);
        }
    }
}

/// Constants of every shape the aarch64 backend has one instruction for, and neighbors that need
/// two, at each operand size over a register a flag record names.
#[test]
fn moves_of_an_immediate() {
    const VALUES: [u32; 14] = [
        0,
        1,
        0xff,
        0x8000,
        0xffff,
        0x1_0000,
        0x00ff_00ff,
        0x7fff_ffff,
        0x8000_0000,
        0xffff_0000,
        0xffff_1234,
        0x1234_ffff,
        0xffff_fff0,
        u32::MAX,
    ];
    for value in VALUES {
        for dst in REGISTERS {
            let bytes = value.to_le_bytes();
            let moves: [(Form, &[u8]); 4] = [
                (form(&[], true, &[0xc7]), &bytes),
                (form(&[], false, &[0xc7]), &bytes),
                (form(&[0x66], false, &[0xc7]), &bytes[..2]),
                (form(&[], false, &[0xc6]), &bytes[..1]),
            ];
            for (op, immediate) in moves {
                let mut code = ADD_64.between(dst, RBX_REGISTER);
                code.extend(op.encode(0, Operand::Register(dst)));
                code.extend(immediate);
                code.extend(FLAGS_TO_R8);
                code.push(HLT);
                check_with(&code, seed_registers_and_memory);
            }
        }
    }
}

/// A VEX-encoded BMI instruction on general registers.
#[derive(Clone, Copy, Debug)]
struct VexForm {
    map: u8,
    /// 0 none, 1 = 66, 2 = F3, 3 = F2.
    prefix: u8,
    opcode: u8,
    immediate: Option<u8>,
}

impl VexForm {
    fn encode(&self, wide: bool, reg: u8, vvvv: u8, rm: Operand) -> Vec<u8> {
        // The same ModRM, SIB and displacement as a legacy form, whose REX bits move to the prefix.
        let legacy = form(&[], wide, &[0]).encode(reg, rm);
        let rex = legacy[0];
        let extensions = (rex & 4) << 5 | (rex & 2) << 5 | (rex & 1) << 5;
        let mut code = vec![
            0xc4,
            (!extensions & 0xe0) | self.map,
            (wide as u8) << 7 | (!vvvv & 15) << 3 | self.prefix,
            self.opcode,
        ];
        code.extend_from_slice(&legacy[2..]);
        code.extend(self.immediate);
        code
    }
}

const fn vex(map: u8, prefix: u8, opcode: u8) -> VexForm {
    VexForm {
        map,
        prefix,
        opcode,
        immediate: None,
    }
}

const ANDN: VexForm = vex(2, 0, 0xf2);
/// shlx, sarx, shrx, bextr, bzhi, andn and mulx.
const VEX_THREE_OPERANDS: [VexForm; 7] = [
    vex(2, 1, 0xf7),
    vex(2, 2, 0xf7),
    vex(2, 3, 0xf7),
    vex(2, 0, 0xf7),
    vex(2, 0, 0xf5),
    ANDN,
    vex(2, 3, 0xf6),
];

/// Register values whose products fit and whose shift counts and bit fields are in range, where
/// `seed_registers_and_memory` has large ones.
fn seed_small_values(harness: &mut Harness) {
    seed_registers_and_memory(harness);
    for (register, value) in [
        (0, 0x1234),
        (1, 5),
        (2, 7),
        (3, 0x803),
        (9, 33),
        (13, u64::MAX),
    ] {
        harness.cpu.gpr[register] = value;
    }
}

/// Every operand has bits above 31 that a 32-bit instruction must ignore, whichever register it is
/// in: a register read is raw, both from a host register and from `Cpu`. The low bits are bextr
/// and bzhi controls whose fields reach past bit 31, and bit 31 is set.
fn seed_dirty_upper_halves(harness: &mut Harness) {
    seed_registers_and_memory(harness);
    for (register, low) in [
        (0, 0x8000_2004u64),
        (1, 0x9000_3005),
        (2, 0xa000_4001),
        (3, 0xb000_1f08),
        (9, 0xc000_1810),
        (13, 0xd000_ff1f),
    ] {
        harness.cpu.gpr[register] = 0xdead_beef_0000_0000 | low;
    }
}

/// Runs `op` after an add whose flag record names `named`, then stores every register it may have
/// written and the flags.
#[track_caller]
fn check_after_a_record_of(named: u8, op: &[u8]) {
    let mut code = ADD_64.between(named, RBX_REGISTER);
    code.extend_from_slice(op);
    code.extend(FLAGS_TO_R8);
    code.push(HLT);
    check_with(&code, seed_registers_and_memory);
    check_with(&code, seed_small_values);
    check_with(&code, seed_dirty_upper_halves);
}

#[test]
fn bmi_over_every_aliasing_of_its_operands() {
    for op in VEX_THREE_OPERANDS {
        for wide in [false, true] {
            for dst in REGISTERS {
                for vvvv in REGISTERS {
                    for source in REGISTERS.into_iter().chain([2]) {
                        let code = op.encode(wide, dst, vvvv, Operand::Register(source));
                        check_after_a_record_of(dst, &code);
                    }
                    let code = op.encode(wide, dst, vvvv, at(RDI_REGISTER, 0x18));
                    check_after_a_record_of(vvvv, &code);
                }
            }
        }
    }
}

#[test]
fn rorx_and_the_lowest_set_bit_group_in_the_destination() {
    for wide in [false, true] {
        for dst in REGISTERS {
            for source in REGISTERS {
                for immediate in [0, 1, 31, 32, 41, 63, 0xff] {
                    let rorx = VexForm {
                        immediate: Some(immediate),
                        ..vex(3, 3, 0xf0)
                    };
                    check_after_a_record_of(
                        dst,
                        &rorx.encode(wide, dst, 0, Operand::Register(source)),
                    );
                }
                // blsr, blsmsk and blsi
                for row in 1..=3 {
                    let code = vex(2, 0, 0xf3).encode(wide, row, dst, Operand::Register(source));
                    check_after_a_record_of(dst, &code);
                }
            }
        }
    }
}

#[test]
fn multiplies_over_every_aliasing_of_their_operands() {
    for wide in [false, true] {
        for source in REGISTERS.into_iter().chain([2]) {
            // mul and imul of rax, with the flags read and then overwritten.
            for row in [4, 5] {
                let code = form(&[], wide, &[0xf7]).encode(row, Operand::Register(source));
                check_after_a_record_of(2, &code);
                let mut dead = code;
                dead.extend(ADD_64.between(6, RBX_REGISTER));
                check_after_a_record_of(0, &dead);
            }
            for dst in REGISTERS {
                let mut forms = vec![
                    form(&[], wide, &[0x0f, 0xaf]).encode(dst, Operand::Register(source)),
                    form(&[], wide, &[0x0f, 0xaf]).encode(dst, at(RDI_REGISTER, 0x18)),
                ];
                for immediate in [0, 3, -3, 0x7fff_ffff] {
                    let mut code = form(&[], wide, &[0x69]).encode(dst, Operand::Register(source));
                    code.extend(i32::to_le_bytes(immediate));
                    forms.push(code);
                }
                for code in forms {
                    check_after_a_record_of(dst, &code);
                    let mut dead = code;
                    dead.extend(ADD_64.between(6, RBX_REGISTER));
                    check_after_a_record_of(dst, &dead);
                }
            }
        }
    }
}

#[test]
fn not_xchg_bswap_and_crc32_in_place() {
    let sizes = [
        form(&[], true, &[0xf7]),
        form(&[], false, &[0xf7]),
        form(&[0x66], false, &[0xf7]),
        form(&[], false, &[0xf6]),
        no_rex(&[0xf6]),
    ];
    for op in sizes {
        // 5 without REX is ch
        for register in REGISTERS.into_iter().chain([5]) {
            check_after_a_record_of(register, &op.encode(2, Operand::Register(register)));
        }
    }
    let exchanges = [
        form(&[], true, &[0x87]),
        form(&[], false, &[0x87]),
        form(&[0x66], false, &[0x87]),
        form(&[], false, &[0x86]),
        no_rex(&[0x86]),
        // crc32 r, r/m8 and r/m32 or r/m64
        form(&[0xf2], false, &[0x0f, 0x38, 0xf0]),
        form(&[0xf2], false, &[0x0f, 0x38, 0xf1]),
        form(&[0xf2], true, &[0x0f, 0x38, 0xf1]),
    ];
    for op in exchanges {
        for first in REGISTERS.into_iter().chain([5]) {
            for second in REGISTERS.into_iter().chain([4, 5]) {
                if op.wide && [first, second].contains(&RSP_REGISTER) {
                    continue;
                }
                if op.opcode == [0x87] && second == RSP_REGISTER {
                    continue;
                }
                check_after_a_record_of(first, &op.encode(first, Operand::Register(second)));
            }
        }
    }
    for register in REGISTERS {
        for wide in [false, true] {
            let rex = 0x40 | (wide as u8) << 3 | register >> 3;
            check_after_a_record_of(register, &[rex, 0x0f, 0xc8 | register & 7]);
        }
    }
}

/// The immediates `adds`, `subs` and the logic instructions encode, negated and shifted, and ones
/// they do not, with every flag compared.
#[test]
fn arithmetic_with_an_immediate() {
    const VALUES: [i32; 18] = [
        0,
        1,
        -1,
        2,
        -2,
        0xff,
        0xfff,
        -0xfff,
        0x1000,
        -0x1000,
        0x1001,
        0xff_f000,
        -0xff_f000,
        0x100_0000,
        0xff00,
        0x1234_5678,
        i32::MAX,
        i32::MIN,
    ];
    for wide in [false, true] {
        for register in REGISTERS {
            for value in VALUES {
                // add, or, and, sub, xor and cmp, then test
                for (opcode, row) in [
                    (&[0x81u8], 0),
                    (&[0x81], 1),
                    (&[0x81], 4),
                    (&[0x81], 5),
                    (&[0x81], 6),
                    (&[0x81], 7),
                    (&[0xf7], 0),
                ] {
                    let mut code = form(&[], wide, opcode).encode(row, Operand::Register(register));
                    code.extend(value.to_le_bytes());
                    code.extend(FLAGS_TO_R8);
                    code.push(HLT);
                    check_with(&code, seed_registers_and_memory);
                    // The boundaries of the carry and the overflow.
                    for start in [0, value as i64 as u64, (value as i64 as u64).wrapping_neg()] {
                        check_with(&code, |harness| {
                            seed_registers_and_memory(harness);
                            harness.cpu.gpr[register as usize] = start;
                        });
                    }
                }
            }
        }
    }
}

/// `op r, m`, `op m, r` and `op m, imm`, inline and through the slow path, and faulting with an
/// earlier record pending.
#[test]
fn arithmetic_with_a_memory_operand() {
    // add, or, and, sub, xor, cmp in the r, r/m form; the r/m, r form is two below
    for opcode in [0x03u8, 0x0b, 0x23, 0x2b, 0x33, 0x3b] {
        let load: &'static [u8] = Box::leak(Box::new([opcode]));
        let store: &'static [u8] = Box::leak(Box::new([opcode - 2]));
        for wide in [false, true] {
            for register in REGISTERS {
                let mut code = ADD_64.between(register, RBX_REGISTER);
                for slot in [0x10, 0x18] {
                    code.extend(form(&[], wide, load).encode(register, at(RDI_REGISTER, slot)));
                    code.extend(form(&[], wide, store).encode(register, at(RDI_REGISTER, slot)));
                    let row = opcode >> 3;
                    code.extend(form(&[], wide, &[0x83]).encode(row, at(RDI_REGISTER, slot)));
                    code.push(0);
                }
                code.extend(FLAGS_TO_R8);
                code.push(HLT);
                check_orderings(&code, seed_registers_and_memory, Stop::Halted);
                for operation in [load, store] {
                    let mut code = ADD_64.between(register, RBX_REGISTER);
                    code.extend(form(&[], wide, operation).encode(register, at(R15_REGISTER, 0)));
                    code.push(HLT);
                    let setup = |harness: &mut Harness| {
                        seed_registers_and_memory(harness);
                        harness.cpu.gpr[R15_REGISTER as usize] = NON_CANONICAL;
                    };
                    check_orderings(&code, setup, fault(GENERAL_PROTECTION, Some(0)));
                }
            }
        }
    }
}

/// A multiply or BMI source that faults leaves both destinations and the record alone.
#[test]
fn a_faulting_source_changes_nothing() {
    for dst in REGISTERS {
        let source = at(R15_REGISTER, 0);
        let mut forms: Vec<Vec<u8>> = VEX_THREE_OPERANDS
            .iter()
            .map(|op| op.encode(true, dst, 1, source))
            .collect();
        forms.push(form(&[], true, &[0x0f, 0xaf]).encode(dst, source));
        forms.push(form(&[], true, &[0xf7]).encode(4, source));
        for op in forms {
            let mut code = ADD_64.between(dst, RBX_REGISTER);
            code.extend(op);
            code.push(HLT);
            let setup = |harness: &mut Harness| {
                seed_registers_and_memory(harness);
                harness.cpu.gpr[R15_REGISTER as usize] = NON_CANONICAL;
            };
            check_orderings(&code, setup, fault(GENERAL_PROTECTION, Some(0)));
        }
    }
}

/// Every group 2 shift and rotate with the flags read, and with them overwritten first, by counts
/// that are zero, in range and masked, over a register an earlier record names, `cl`'s own
/// register included.
#[test]
fn shifts_and_rotates_in_place() {
    for wide in [false, true] {
        for register in REGISTERS {
            // rol, ror, shl, shr, sal and sar
            for row in [0, 1, 4, 5, 6, 7] {
                let operand = Operand::Register(register);
                let mut forms = vec![form(&[], wide, &[0xd1]).encode(row, operand)];
                for count in [0, 1, 2, 7, 31, 32, 33, 63, 64, 0xff] {
                    let mut code = form(&[], wide, &[0xc1]).encode(row, operand);
                    code.push(count);
                    forms.push(code);
                    // mov cl, count; op r, cl
                    let mut code = vec![0xb1, count];
                    code.extend(form(&[], wide, &[0xd3]).encode(row, operand));
                    forms.push(code);
                }
                for code in forms {
                    check_after_a_record_of(register, &code);
                    let mut dead = code;
                    dead.extend(ADD_64.between(6, RBX_REGISTER));
                    check_after_a_record_of(register, &dead);
                }
            }
        }
    }
}

/// Loads through one base (`probe_groups`) around instructions that write their result straight
/// into that base, or into a register that is not it: the later ones must see the new address.
#[test]
fn a_shared_probe_does_not_outlive_a_direct_write_of_its_base() {
    const LOAD_64: Form = form(&[], true, &[0x8b]);
    const RCX: u8 = 1;
    const RDX: u8 = 2;
    let rorx = VexForm {
        immediate: Some(0),
        ..vex(3, 3, 0xf0)
    };
    for base in REGISTERS {
        for written in [base, RDX] {
            // Each leaves `written` pointing into the same data.
            let writes: [Vec<u8>; 6] = [
                rorx.encode(true, written, 0, Operand::Register(RDI_REGISTER)),
                form(&[], true, &[0x0f, 0x42]).encode(written, Operand::Register(RDI_REGISTER)),
                form(&[], true, &[0x0f, 0x43]).encode(written, Operand::Register(RDI_REGISTER)),
                LEA_64.encode(written, at(RDI_REGISTER, 0x40)),
                form(&[], true, &[0x89]).encode(RDI_REGISTER, Operand::Register(written)),
                {
                    let mut code =
                        form(&[], true, &[0x6b]).encode(written, Operand::Register(RDI_REGISTER));
                    code.push(1);
                    code
                },
            ];
            for write in writes {
                let other = if base == RCX { 0 } else { RCX };
                let mut code = Vec::new();
                for slot in [0, 8] {
                    code.extend(LOAD_64.encode(other, at(base, slot)));
                }
                // imul, andn and add through the shared probe
                code.extend(form(&[], true, &[0x0f, 0xaf]).encode(other, at(base, 0x10)));
                code.extend(ANDN.encode(true, other, RBX_REGISTER, at(base, 0x18)));
                code.extend(ADD_64.encode(other, at(base, 0x20)));
                code.extend(MOV_STORE_64.encode(other, at(RDI_REGISTER, 0x100)));
                code.extend(&write);
                for slot in [0, 8] {
                    code.extend(ADD_64.encode(other, at(base, slot)));
                }
                code.extend(FLAGS_TO_R8);
                code.push(HLT);
                let setup = |harness: &mut Harness| {
                    seed_registers_and_memory(harness);
                    harness.cpu.gpr[base as usize] = harness.cpu.gpr[RDI_REGISTER as usize] + 0x80;
                };
                check_orderings(&code, setup, Stop::Halted);
            }
        }
    }
}

/// bextr works in 64 bits, so its 32-bit form must clear the upper half of a register source: one
/// in a host register, one in `Cpu` (which arrives in a scratch register, as a loaded one does)
/// and memory, where there is nothing to clear.
#[test]
fn a_32_bit_bextr_ignores_the_upper_half_of_its_source() {
    const BEXTR: VexForm = vex(2, 0, 0xf7);
    const CONTROL: u8 = 1;
    let sources = (0..16)
        .filter(|&register| register != RSP_REGISTER && register != CONTROL)
        .map(Operand::Register)
        .chain([at(RDI_REGISTER, 0x18)]);
    for source in sources {
        for dst in REGISTERS {
            for (start, length) in [
                (0, 32),
                (0, 33),
                (0, 64),
                (1, 31),
                (1, 32),
                (16, 24),
                (31, 2),
                (31, 0xff),
                (32, 8),
            ] {
                let mut code = BEXTR.encode(false, dst, CONTROL, source);
                code.extend(MOV_STORE_64.encode(dst, at(RDI_REGISTER, 0x100)));
                code.extend(FLAGS_TO_R8);
                code.push(HLT);
                check_with(&code, |harness| {
                    seed_registers_and_memory(harness);
                    if let Operand::Register(register) = source
                        && register != RDI_REGISTER
                    {
                        harness.cpu.gpr[register as usize] = 0xffff_ffff_0000_0000;
                    }
                    harness.cpu.gpr[CONTROL as usize] = length << 8 | start;
                });
            }
        }
    }
}

/// The two-operand arithmetic, whose flag record keeps the raw operand, and cmov: the other
/// 32-bit forms that read registers with something above bit 31.
#[test]
fn arithmetic_and_cmov_ignore_the_upper_half_of_a_32_bit_operand() {
    // add, or, and, sub, xor, cmp, test
    const ARITHMETIC: [u8; 7] = [0x01, 0x09, 0x21, 0x29, 0x31, 0x39, 0x85];
    const CONDITIONS: u8 = 16;
    for first in REGISTERS {
        for second in REGISTERS {
            let source = Operand::Register(second);
            for opcode in ARITHMETIC {
                let opcode: &'static [u8] = Box::leak(Box::new([opcode]));
                check_after_a_record_of(first, &form(&[], false, opcode).encode(first, source));
            }
            for condition in 0..CONDITIONS {
                let opcode: &'static [u8] = Box::leak(Box::new([0x0f, 0x40 | condition]));
                check_after_a_record_of(first, &form(&[], false, opcode).encode(first, source));
            }
        }
    }
}

/// Operands around the narrow sign and carry boundaries, equal and unequal in the bits above.
const COMPARED: [(u64, u64); 14] = [
    (0, 0),
    (0, 1),
    (1, 0),
    (0x7f, 0x80),
    (0x80, 0x7f),
    (0x80, 1),
    (0xff, 0xff),
    (0xff, 0),
    (0x7fff, 0x8000),
    (0x8000, 0x7fff),
    (0x8000, 1),
    (0xffff, 0xffff),
    (0x8080, 0x7f7f),
    (0x1234, 0x34),
];

/// Reads every condition after `op`, those the host flags can answer first, and the flags.
fn conditions_after(op: &[u8]) -> Vec<u8> {
    const CONDITIONS: [u8; 16] = [2, 3, 4, 5, 6, 7, 12, 13, 14, 15, 8, 9, 0, 1, 10, 11];
    let mut code = op.to_vec();
    for condition in CONDITIONS {
        let opcode: &'static [u8] = Box::leak(Box::new([0x0f, 0x90 | condition]));
        let result = at(RDI_REGISTER, 0x100 + condition as i32);
        code.extend(form(&[], false, opcode).encode(0, result));
    }
    code.extend(FLAGS_TO_R8);
    code.push(HLT);
    code
}

/// The narrow cmp and test: every condition, the record, and the registers left alone.
#[test]
fn narrow_compares_answer_every_condition() {
    const BYTE_IMMEDIATES: [u8; 8] = [0, 1, 0x0f, 0x55, 0x7f, 0x80, 0xa5, 0xff];
    const WORD_IMMEDIATES: [u16; 8] = [0, 1, 0x7f, 0xff80, 0x1234, 0x7fff, 0x8000, 0xffff];
    let slot = at(RDI_REGISTER, 0x18);
    let mut programs = Vec::new();
    // Without REX, 4 and 5 are ah and ch.
    let high_or_low = [0u8, 1, 4, 5];
    for opcode in [&[0x38u8] as &'static [u8], &[0x3a], &[0x84]] {
        for reg in REGISTERS {
            for rm in REGISTERS.map(Operand::Register).into_iter().chain([slot]) {
                programs.push(form(&[], false, opcode).encode(reg, rm));
            }
        }
        for reg in high_or_low {
            for rm in high_or_low.map(Operand::Register).into_iter().chain([slot]) {
                programs.push(no_rex(opcode).encode(reg, rm));
            }
        }
    }
    for opcode in [&[0x39u8] as &'static [u8], &[0x3b], &[0x85]] {
        for reg in REGISTERS {
            for rm in REGISTERS.map(Operand::Register).into_iter().chain([slot]) {
                programs.push(form(&[0x66], false, opcode).encode(reg, rm));
            }
        }
    }
    for immediate in BYTE_IMMEDIATES {
        for (opcode, row) in [(&[0x80u8] as &'static [u8], 7), (&[0xf6], 0)] {
            for rm in [Operand::Register(0), Operand::Register(9), slot] {
                let mut code = form(&[], false, opcode).encode(row, rm);
                code.push(immediate);
                programs.push(code);
            }
            let mut code = no_rex(opcode).encode(row, Operand::Register(5));
            code.push(immediate);
            programs.push(code);
        }
    }
    for immediate in WORD_IMMEDIATES {
        for (opcode, row) in [(&[0x81u8] as &'static [u8], 7), (&[0xf7], 0)] {
            for rm in [Operand::Register(0), Operand::Register(9), slot] {
                let mut code = form(&[0x66], false, opcode).encode(row, rm);
                code.extend(immediate.to_le_bytes());
                programs.push(code);
            }
        }
    }
    for program in programs {
        let code = conditions_after(&program);
        for (first, second) in COMPARED {
            for (first, second) in [(first, second), (second, first)] {
                check_with(&code, |harness| {
                    seed_dirty_upper_halves(harness);
                    let dirty = 0xdead_beef_5a5a_0000;
                    for register in REGISTERS {
                        let low = if register % 2 == 0 { first } else { second };
                        // 0 and 9 pair up as well as 0 and 1; 13 gets the first operand.
                        let low = if register == 13 { first } else { low };
                        harness.cpu.gpr[register as usize] = dirty | low;
                    }
                    harness.write(
                        harness.cpu.gpr[RDI_REGISTER as usize] + 0x18,
                        &(dirty | second).to_le_bytes(),
                    );
                });
            }
        }
    }
}

/// A narrow compare whose operand faults leaves an earlier record as it was, and one whose flags
/// are overwritten needs none.
#[test]
fn narrow_compares_with_a_faulting_operand_or_dead_flags() {
    for (opcode, row, immediate) in [
        (&[0x80u8] as &'static [u8], 7, Some(5u8)),
        (&[0x80], 7, Some(0)),
        (&[0xf6], 0, Some(0x80)),
        (&[0x38], 1, None),
        (&[0x3a], 1, None),
        (&[0x84], 1, None),
    ] {
        let encode = |rm| {
            let mut op = form(&[], false, opcode).encode(row, rm);
            op.extend(immediate);
            op
        };
        let mut code = ADD_64.between(0, RBX_REGISTER);
        code.extend(encode(at(R15_REGISTER, 0)));
        code.push(HLT);
        let setup = |harness: &mut Harness| {
            seed_registers_and_memory(harness);
            harness.cpu.gpr[R15_REGISTER as usize] = NON_CANONICAL;
        };
        check_orderings(&code, setup, fault(GENERAL_PROTECTION, Some(0)));
        let mut dead = encode(at(RDI_REGISTER, 0x18));
        dead.extend(ADD_64.between(6, RBX_REGISTER));
        check_after_a_record_of(0, &dead);
    }
}
