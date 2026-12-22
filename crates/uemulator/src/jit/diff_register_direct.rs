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
