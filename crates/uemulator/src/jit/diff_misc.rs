//! Code that straddles page boundaries, instructions of unusual length, and instructions the JIT
//! always runs through the interpreter (SSE, x87, system instructions) mixed with inline ones.

use super::diff_tests::*;
use crate::testkit::*;

const CR4_OSFXSR: u64 = 1 << 9;
const CR4_OSXMMEXCPT: u64 = 1 << 10;

/// The default seeds plus the CR4 bits that let SSE instructions execute (otherwise #UD) and
/// distinguishable vector registers.
fn sse_setup(harness: &mut Harness) {
    seed_registers_and_memory(harness);
    harness.cpu.cr4 |= CR4_OSFXSR | CR4_OSXMMEXCPT;
    for (index, xmm) in harness.cpu.xmm.iter_mut().enumerate() {
        *xmm = 0x0123_4567_89ab_cdef_0011_2233_4455_6677
            ^ ((index as u128) * 0x0101_0101_0101_0101_0101_0101_0101_0101);
    }
}

#[test]
fn cross_straddling_mov_imm32() {
    // jmp f; .org 3582; f: mov eax, 0x11223344; mov ebx, 0x55667788; hlt
    check(&parts(&[
        Part::Bytes(&[0xe9, 0xf9, 0x0d]),
        Part::Fill(0x00, 3579),
        Part::Bytes(&[
            0xb8, 0x44, 0x33, 0x22, 0x11, 0xbb, 0x88, 0x77, 0x66, 0x55, 0xf4,
        ]),
    ]));
}

#[test]
fn cross_straddling_movabs_imm64() {
    // jmp f; .org 3578; f: movabs rax, 0x1122334455667788; hlt
    check(&parts(&[
        Part::Bytes(&[0xe9, 0xf5, 0x0d]),
        Part::Fill(0x00, 3575),
        Part::Bytes(&[
            0x48, 0xb8, 0x88, 0x77, 0x66, 0x55, 0x44, 0x33, 0x22, 0x11, 0xf4,
        ]),
    ]));
}

#[test]
fn cross_straddling_modrm_with_disp32() {
    // jmp f; .org 3581; f: mov rax, [rbx + 0x100]; hlt
    check(&parts(&[
        Part::Bytes(&[0xe9, 0xf8, 0x0d]),
        Part::Fill(0x00, 3578),
        Part::Bytes(&[0x48, 0x8b, 0x83, 0x00, 0x01, 0x00, 0x00, 0xf4]),
    ]));
}

#[test]
fn cross_straddling_instruction_with_one_byte_on_the_first_page() {
    // jmp f; .org 3583; f: cpuid; hlt
    check(&parts(&[
        Part::Bytes(&[0xe9, 0xfa, 0x0d]),
        Part::Fill(0x00, 3580),
        Part::Bytes(&[0x0f, 0xa2, 0xf4]),
    ]));
}

#[test]
fn cross_straddling_instruction_in_a_loop() {
    // mov ecx, 50; jmp f; .org 3580; f: add eax, 0x01020304; dec ecx; jnz f; hlt
    check(&parts(&[
        Part::Bytes(&[0xb9, 0x32, 0x00, 0x00, 0x00, 0xe9, 0xf2, 0x0d]),
        Part::Fill(0x00, 3572),
        Part::Bytes(&[0x05, 0x04, 0x03, 0x02, 0x01, 0xff, 0xc9, 0x75, 0xf7, 0xf4]),
    ]));
}

#[test]
fn cross_nops_up_to_exactly_the_page_boundary() {
    // .fill 3584, 1, 0x90; mov eax, 5; hlt
    check(&parts(&[
        Part::Fill(0x90, 3584),
        Part::Bytes(&[0xb8, 0x05, 0x00, 0x00, 0x00, 0xf4]),
    ]));
}

#[test]
fn cross_nops_to_one_byte_before_the_boundary_then_a_two_byte_instruction() {
    // .fill 3583, 1, 0x90; cpuid; hlt
    check(&parts(&[
        Part::Fill(0x90, 3583),
        Part::Bytes(&[0x0f, 0xa2, 0xf4]),
    ]));
}

#[test]
fn cross_taken_jump_lands_on_the_last_byte_of_a_page() {
    // jmp t; .org 3583; t: nop; mov eax, 7; hlt
    check(&parts(&[
        Part::Bytes(&[0xe9, 0xfa, 0x0d]),
        Part::Fill(0x00, 3580),
        Part::Bytes(&[0x90, 0xb8, 0x07, 0x00, 0x00, 0x00, 0xf4]),
    ]));
}

#[test]
fn cross_ret_on_the_last_byte_of_a_page() {
    // call f; mov eax, 3; hlt; .org 3583; f: ret
    check(&parts(&[
        Part::Bytes(&[
            0xe8, 0xfa, 0x0d, 0x00, 0x00, 0xb8, 0x03, 0x00, 0x00, 0x00, 0xf4,
        ]),
        Part::Fill(0x00, 3572),
        Part::Bytes(&[0xc3]),
    ]));
}

#[test]
fn cross_jcc_straddling_the_boundary() {
    // cmp rax, rax; jmp f; .org 3583; f: je 1f; mov ecx, 1; 1: hlt
    check(&parts(&[
        Part::Bytes(&[0x48, 0x39, 0xc0, 0xe9, 0xf7, 0x0d]),
        Part::Fill(0x00, 3577),
        Part::Bytes(&[0x74, 0x05, 0xb9, 0x01, 0x00, 0x00, 0x00, 0xf4]),
    ]));
}

#[test]
fn cross_call_rel32_straddling_the_boundary() {
    // jmp f; .org 3581; f: call g; hlt; g: ret
    check(&parts(&[
        Part::Bytes(&[0xe9, 0xf8, 0x0d]),
        Part::Fill(0x00, 3578),
        Part::Bytes(&[0xe8, 0x01, 0x00, 0x00, 0x00, 0xf4, 0xc3]),
    ]));
}

#[test]
fn cross_loop_body_spanning_two_pages() {
    // mov ecx, 30; jmp f; .org 3560; f: add rax, rcx; xor rdx, rax; .fill 20, 1, 0x90
    // dec ecx; jnz f; hlt
    check(&parts(&[
        Part::Bytes(&[0xb9, 0x1e, 0x00, 0x00, 0x00, 0xe9, 0xde, 0x0d]),
        Part::Fill(0x00, 3552),
        Part::Bytes(&[
            0x48, 0x01, 0xc8, 0x48, 0x31, 0xc2, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90,
            0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0xff, 0xc9,
            0x75, 0xe2, 0xf4,
        ]),
    ]));
}

#[test]
fn cross_cmp_and_jcc_split_by_the_boundary() {
    // jmp f; .org 3582; f: cmp rax, rcx; jb 1f; mov rdx, 1; 1: hlt
    check(&parts(&[
        Part::Bytes(&[0xe9, 0xf9, 0x0d]),
        Part::Fill(0x00, 3579),
        Part::Bytes(&[
            0x48, 0x39, 0xc8, 0x72, 0x07, 0x48, 0xc7, 0xc2, 0x01, 0x00, 0x00, 0x00, 0xf4,
        ]),
    ]));
}

#[test]
fn cross_flags_flow_across_the_boundary() {
    // jmp f; .org 3580; f: add rax, rcx; adc rdx, 0; adc rbx, 0; hlt
    check(&parts(&[
        Part::Bytes(&[0xe9, 0xf7, 0x0d]),
        Part::Fill(0x00, 3577),
        Part::Bytes(&[
            0x48, 0x01, 0xc8, 0x48, 0x83, 0xd2, 0x00, 0x48, 0x83, 0xd3, 0x00, 0xf4,
        ]),
    ]));
}

#[test]
fn cross_memory_operand_instruction_straddling_with_a_fault_free_access() {
    // jmp f; .org 3580; f: add [rbx], rax; mov [rbx + 8], rcx; hlt
    check(&parts(&[
        Part::Bytes(&[0xe9, 0xf7, 0x0d]),
        Part::Fill(0x00, 3577),
        Part::Bytes(&[0x48, 0x01, 0x03, 0x48, 0x89, 0x4b, 0x08, 0xf4]),
    ]));
}

#[test]
fn instruction_of_the_maximum_length_with_redundant_prefixes() {
    // .fill 14, 1, 0x66; nop; hlt
    check(&[
        0x66, 0x66, 0x66, 0x66, 0x66, 0x66, 0x66, 0x66, 0x66, 0x66, 0x66, 0x66, 0x66, 0x66, 0x90,
        0xf4,
    ]);
}

// An instruction longer than 15 bytes raises #GP(0) (SDM vol. 2, 2.3.11), not #UD.
#[test]
fn sixteen_byte_instruction_raises_general_protection() {
    // .fill 15, 1, 0x66; nop; hlt
    check_stop(
        &[
            0x66, 0x66, 0x66, 0x66, 0x66, 0x66, 0x66, 0x66, 0x66, 0x66, 0x66, 0x66, 0x66, 0x66,
            0x66, 0x90, 0xf4,
        ],
        fault(13, Some(0)),
    );
}

#[test]
fn movd_and_movq_to_and_from_memory_and_general_registers() {
    // mov rax, [rbx] (warms the TLB); movd xmm3, [rbx+4]; movq xmm4, [rbx+8] (66 REX.W 0f 6e)
    // movd [rbx+0x40], xmm4; movq [rbx+0x48], xmm3 (66 REX.W 0f 7e); movq rax, xmm4
    // movd ecx, xmm3; movq xmm5, rdx; movd xmm6, esi; hlt
    check_with(
        &[
            0x48, 0x8b, 0x03, 0x66, 0x0f, 0x6e, 0x5b, 0x04, 0x66, 0x48, 0x0f, 0x6e, 0x63, 0x08,
            0x66, 0x0f, 0x7e, 0x63, 0x40, 0x66, 0x48, 0x0f, 0x7e, 0x5b, 0x48, 0x66, 0x48, 0x0f,
            0x7e, 0xe0, 0x66, 0x0f, 0x7e, 0xd9, 0x66, 0x48, 0x0f, 0x6e, 0xea, 0x66, 0x0f, 0x6e,
            0xf6, 0xf4,
        ],
        sse_setup,
    );
}

#[test]
fn sse_integer_instructions_between_inline_instructions() {
    // add rax, rcx; movdqa xmm0, [rbx]; paddd xmm0, xmm0; movdqu [rbx + 16], xmm0
    // sub rax, rcx; pxor xmm1, xmm1; movq xmm2, rax; movd ebx, xmm0; hlt
    check_with(
        &[
            0x48, 0x01, 0xc8, 0x66, 0x0f, 0x6f, 0x03, 0x66, 0x0f, 0xfe, 0xc0, 0xf3, 0x0f, 0x7f,
            0x43, 0x10, 0x48, 0x29, 0xc8, 0x66, 0x0f, 0xef, 0xc9, 0x66, 0x48, 0x0f, 0x6e, 0xd0,
            0x66, 0x0f, 0x7e, 0xc3, 0xf4,
        ],
        sse_setup,
    );
}

#[test]
fn sse_registers_survive_inline_blocks() {
    // movq xmm0, rax; movq xmm1, rcx; jmp 1f; nop; 1: paddq xmm0, xmm1; movq rdx, xmm0
    // hlt
    check_with(
        &[
            0x66, 0x48, 0x0f, 0x6e, 0xc0, 0x66, 0x48, 0x0f, 0x6e, 0xc9, 0xeb, 0x01, 0x90, 0x66,
            0x0f, 0xd4, 0xc1, 0x66, 0x48, 0x0f, 0x7e, 0xc2, 0xf4,
        ],
        sse_setup,
    );
}

#[test]
fn sse_scalar_double_arithmetic() {
    // cvtsi2sd xmm0, rax; cvtsi2sd xmm1, rcx; addsd xmm0, xmm1; mulsd xmm0, xmm1
    // cvttsd2si rdx, xmm0; hlt
    check_with(
        &[
            0xf2, 0x48, 0x0f, 0x2a, 0xc0, 0xf2, 0x48, 0x0f, 0x2a, 0xc9, 0xf2, 0x0f, 0x58, 0xc1,
            0xf2, 0x0f, 0x59, 0xc1, 0xf2, 0x48, 0x0f, 0x2c, 0xd0, 0xf4,
        ],
        sse_setup,
    );
}

#[test]
fn sse_shuffle_and_compare() {
    // movdqa xmm0, [rbx]; pshufd xmm1, xmm0, 0x1b; pcmpeqb xmm2, xmm2; pmovmskb eax, xmm1
    // hlt
    check_with(
        &[
            0x66, 0x0f, 0x6f, 0x03, 0x66, 0x0f, 0x70, 0xc8, 0x1b, 0x66, 0x0f, 0x74, 0xd2, 0x66,
            0x0f, 0xd7, 0xc1, 0xf4,
        ],
        sse_setup,
    );
}

#[test]
fn x87_basic_arithmetic_through_the_helper() {
    // fninit; fld1; fldpi; faddp st(1), st; fstp qword ptr [rbx]; fld qword ptr [rbx]
    // fchs; fstp dword ptr [rbx + 8]; hlt
    check(&[
        0xdb, 0xe3, 0xd9, 0xe8, 0xd9, 0xeb, 0xde, 0xc1, 0xdd, 0x1b, 0xdd, 0x03, 0xd9, 0xe0, 0xd9,
        0x5b, 0x08, 0xf4,
    ]);
}

/// `Cpu::x87_common` (the JIT's helper) against `Cpu::x87` (the interpreter): the forms it takes,
/// on the values and in the states it takes and on those it must leave alone.
mod x87_common {
    use super::*;

    const FCW_DEFAULT: u16 = 0x037f;
    const FCW_DOUBLE_PRECISION: u16 = 0x027f;
    const FCW_ROUND_UP: u16 = 0x0b7f;
    const FCW_INVALID_UNMASKED: u16 = 0x037e;
    const FCW_ALL_UNMASKED: u16 = 0x0340;
    const FSW_TOP_SHIFT: u32 = 11;
    const FSW_C1: u16 = 1 << 9;
    const FSW_PENDING: u16 = 1 << 7 | 1;
    const ALL_IN_USE: u16 = 0xff;
    const CR0_TS: u64 = 1 << 3;
    const HLT: u8 = 0xf4;
    const MODRM_REGISTER: u8 = 0xc0;
    /// `[rbx]`, and `[rbx + disp8]`.
    const MODRM_RBX: u8 = 0x03;
    const MODRM_RBX_DISP8: u8 = 0x43;

    /// 1, 3 (of the other sign), 0.1 to 64 bits, all ones, -0, 0, the smallest and largest
    /// normal numbers, a denormal, infinity, a QNaN, an SNaN and an unnormal.
    const VALUES: [(u16, u64); 13] = [
        (0x3fff, 1 << 63),
        (0xc000, 0xc000_0000_0000_0000),
        (0x3ffb, 0xcccc_cccc_cccc_cccd),
        (0x3fbf, u64::MAX),
        (0x8000, 0),
        (0, 0),
        (1, 1 << 63),
        (0x7ffe, u64::MAX),
        (0, 0x1234),
        (0xffff, 1 << 63),
        (0x7fff, 0xc000_0000_0000_0001),
        (0x7fff, 0x8000_0000_0000_0001),
        (0x4000, 0x1234),
    ];

    /// `(fcw, status besides TOP, top, tags in use)`.
    const STATES: [(u16, u16, u16, u16); 9] = [
        (FCW_DEFAULT, FSW_C1, 0, 0),
        (FCW_DEFAULT, 0, 6, 0b1100_0000),
        (FCW_DEFAULT, FSW_C1, 3, ALL_IN_USE),
        (FCW_DEFAULT, 0, 7, 0b0000_0001),
        (FCW_DOUBLE_PRECISION, 0, 6, 0b1100_0000),
        (FCW_ROUND_UP, 0, 6, 0b1100_0000),
        (FCW_INVALID_UNMASKED, 0, 6, 0b1100_0000),
        (FCW_ALL_UNMASKED, 0, 3, ALL_IN_USE),
        (FCW_DEFAULT, FSW_PENDING, 6, 0b1100_0000),
    ];

    fn stack(harness: &mut Harness, state: (u16, u16, u16, u16), first: usize, second: usize) {
        let (fcw, status, top, tags) = state;
        harness.cpu.fcw = fcw;
        harness.cpu.fsw = status | top << FSW_TOP_SHIFT;
        harness.cpu.ftw = tags;
        for register in 0..harness.cpu.st.len() {
            let (sign_exponent, significand) = VALUES[if register == top as usize {
                first
            } else {
                second
            }];
            harness.cpu.st[register][..8].copy_from_slice(&significand.to_le_bytes());
            harness.cpu.st[register][8..].copy_from_slice(&sign_exponent.to_le_bytes());
        }
    }

    #[test]
    fn sums_and_products_match_the_interpreter() {
        for op in [0xd8, 0xdc, 0xde] {
            for group in [0, 1, 4, 5] {
                for sti in [0, 1] {
                    let code = [op, MODRM_REGISTER | group << 3 | sti, HLT];
                    // The three opcodes share everything but where the operands and the result go.
                    let pairs = if (op, sti) == (0xde, 1) {
                        VALUES.len() * VALUES.len()
                    } else {
                        0
                    };
                    for pair in 0..pairs {
                        let (first, second) = (pair / VALUES.len(), pair % VALUES.len());
                        assert_jit_matches_interpreter(&code, |harness| {
                            stack(harness, STATES[1], first, second);
                        });
                    }
                    for state in STATES {
                        assert_jit_matches_interpreter(&code, |harness| {
                            stack(harness, state, 2, 1);
                        });
                    }
                }
            }
        }
    }

    /// What musl makes of a small number: fild dword [rbx]; fild qword [rbx]; fmulp;
    /// fstp qword [rbx]. The tests above pass as well if `x87_common` takes nothing.
    #[cfg(feature = "jit")]
    #[test]
    fn the_common_forms_take_the_short_path() {
        let forms: [&[u8]; 6] = [
            &[0xdb, 0x03],
            &[0xdf, 0x2b],
            &[0xde, 0xc9],
            &[0xdd, 0x1b],
            &[0xdb, 0x2b],
            &[0xdb, 0x3b],
        ];
        for bytes in forms {
            for (state, taken) in [(STATES[1], true), (STATES[4], false), (STATES[8], false)] {
                let mut harness = Harness::new(bytes);
                stack(&mut harness, state, 2, 1);
                harness.cpu.gpr[RBX] = SCRATCH;
                let insn = crate::cpu::decode::decode(bytes).expect("decodes");
                let next = CODE_BASE + bytes.len() as u64;
                let outcome = harness.cpu.x87_common(&insn, next);
                assert_eq!(outcome.is_some(), taken, "{bytes:02x?} {state:x?}");
                assert_eq!(harness.cpu.rip == next, taken, "{bytes:02x?} {state:x?}");
            }
        }
    }

    #[test]
    fn loads_and_stores_match_the_interpreter() {
        const LOADS: [(u8, u8); 6] = [
            (0xd9, 0),
            (0xdd, 0),
            (0xdb, 0),
            (0xdb, 5),
            (0xdf, 0),
            (0xdf, 5),
        ];
        const STORES: [(u8, u8); 5] = [(0xd9, 2), (0xd9, 3), (0xdd, 2), (0xdd, 3), (0xdb, 7)];
        let singles = [
            0.0f32,
            -1.5,
            1e-42,
            f32::MAX,
            f32::INFINITY,
            f32::from_bits(0x7f80_0001),
        ];
        let doubles = [
            0.0f64,
            0.1,
            -4e-320,
            f64::MAX,
            f64::NAN,
            f64::from_bits(0x7ff0 << 48 | 1),
        ];
        for (op, group) in LOADS {
            let code = [op, MODRM_RBX | group << 3, HLT];
            for state in STATES {
                for index in 0..singles.len() {
                    assert_jit_matches_interpreter(&code, |harness| {
                        stack(harness, state, 0, 1);
                        harness.cpu.gpr[RBX] = SCRATCH;
                        let mut operand = [0x91u8; 16];
                        if op == 0xd9 {
                            operand[..4].copy_from_slice(&singles[index].to_le_bytes());
                        } else {
                            operand[..8].copy_from_slice(&doubles[index].to_le_bytes());
                        }
                        harness.write(SCRATCH, &operand);
                    });
                }
            }
        }
        for (op, group) in STORES {
            let code = [op, MODRM_RBX | group << 3, HLT];
            for state in STATES {
                for value in 0..VALUES.len() {
                    assert_jit_matches_interpreter(&code, |harness| {
                        stack(harness, state, value, 1);
                        harness.cpu.gpr[RBX] = SCRATCH;
                    });
                }
            }
        }
    }

    /// Operands across a page, off alignment, through FS, with a 67 prefix and not mapped, and
    /// #NM.
    #[test]
    fn addressing_and_faults_match_the_interpreter() {
        const UNMAPPED: u64 = 0x7000_0000_0000;
        const FS_PREFIX: u8 = 0x64;
        const ADDRESS_SIZE_PREFIX: u8 = 0x67;
        for (op, group) in [(0xdd, 0), (0xdb, 5), (0xdf, 5), (0xdd, 3), (0xdb, 7)] {
            for prefix in [None, Some(FS_PREFIX), Some(ADDRESS_SIZE_PREFIX)] {
                let mut code: Vec<u8> = prefix.into_iter().collect();
                code.extend([op, MODRM_RBX_DISP8 | group << 3, 8, HLT]);
                for (base, cr0) in [
                    (SCRATCH, 0),
                    (SCRATCH + 3, 0),
                    (SCRATCH + 0xff2, 0),
                    (UNMAPPED, 0),
                    (1 << 63, 0),
                    (SCRATCH, CR0_TS),
                ] {
                    assert_jit_matches_interpreter(&code, |harness| {
                        stack(harness, STATES[1], 2, 1);
                        harness.cpu.gpr[RBX] = base;
                        harness.cpu.cr0 |= cr0;
                        harness.cpu.seg[crate::cpu::SEG_FS].base = 0x100;
                    });
                }
            }
        }
    }
}

#[test]
fn x87_control_and_status_words() {
    // fninit; fnstcw word ptr [rbx]; fnstsw ax; fld1; fnstsw word ptr [rbx + 2]; hlt
    check(&[
        0xdb, 0xe3, 0xd9, 0x3b, 0xdf, 0xe0, 0xd9, 0xe8, 0xdd, 0x7b, 0x02, 0xf4,
    ]);
}

#[test]
fn pause_and_fences_are_nops() {
    // pause; lfence; mfence; sfence; nop; hlt
    check(&[
        0xf3, 0x90, 0x0f, 0xae, 0xe8, 0x0f, 0xae, 0xf0, 0x0f, 0xae, 0xf8, 0x90, 0xf4,
    ]);
}

#[test]
fn cli_and_sti_toggle_the_interrupt_flag() {
    // cli; pushfq; pop rax; sti; pushfq; pop rcx; nop; hlt
    check(&[0xfa, 0x9c, 0x58, 0xfb, 0x9c, 0x59, 0x90, 0xf4]);
}

#[test]
fn cli_continues_the_block() {
    // cli; add rax, rcx; pushfq; pop rbx; hlt
    check(&[0xfa, 0x48, 0x01, 0xc8, 0x9c, 0x5b, 0xf4]);
}

#[test]
fn push_immediates_sign_extend_to_64_bits() {
    // push 0x7f; push -2; push 0x7fffffff; push -0x80000000; pop rax; pop rbx; pop rcx; pop rdx;
    // hlt
    check(&[
        0x6a, 0x7f, 0x6a, 0xfe, 0x68, 0xff, 0xff, 0xff, 0x7f, 0x68, 0x00, 0x00, 0x00, 0x80, 0x58,
        0x5b, 0x59, 0x5a, 0xf4,
    ]);
}

#[test]
fn push_word_immediate() {
    // push word 0x1234 (66 68); push word -2 (66 6a); pop ax; pop bx; hlt
    check(&[
        0x66, 0x68, 0x34, 0x12, 0x66, 0x6a, 0xfe, 0x66, 0x58, 0x66, 0x5b, 0xf4,
    ]);
}

#[test]
fn swapgs_changes_what_the_rest_of_the_block_reads_through_gs() {
    // swapgs; mov rax, gs:[8]; swapgs; mov rbx, gs:[8]; hlt
    check_with(
        &[
            0x0f, 0x01, 0xf8, 0x65, 0x48, 0x8b, 0x04, 0x25, 0x08, 0x00, 0x00, 0x00, 0x0f, 0x01,
            0xf8, 0x65, 0x48, 0x8b, 0x1c, 0x25, 0x08, 0x00, 0x00, 0x00, 0xf4,
        ],
        |harness| {
            seed_registers_and_memory(harness);
            harness.cpu.kgsbase = SEED_FS_BASE;
        },
    );
}

/// Seeds like `check` does, then drops to CPL 3 with every boot page-table entry made
/// user-accessible, so the snippet can run there and the ring-0-only instructions fault.
fn ring3_setup(harness: &mut Harness) {
    /// Where `boot::load` puts its tables: PML4, first PDPT, four page directories, second PDPT.
    const BOOT_PAGE_TABLES: std::ops::Range<u64> = 0x9000..0x1_0000;
    const PTE_PRESENT: u64 = 1;
    const PTE_USER: u64 = 4;
    seed_registers_and_memory(harness);
    for entry in BOOT_PAGE_TABLES.step_by(8) {
        let value = harness.read_u64(entry);
        if value & PTE_PRESENT != 0 {
            harness.write_u64(entry, value | PTE_USER);
        }
    }
    harness.cpu.cpl = 3;
}

#[track_caller]
fn check_ring3_fault(code: &[u8], vector: u8, error_code: Option<u32>) {
    check_stop_with(
        code,
        ring3_setup,
        Stop::Fault {
            vector,
            error_code,
            software: false,
        },
    );
}

#[test]
fn swapgs_cli_clac_and_stac_fault_outside_ring_zero() {
    use crate::cpu::exception::{VECTOR_GENERAL_PROTECTION, VECTOR_INVALID_OPCODE};
    // Each after an inline instruction, so the fault comes out of the middle of a block.
    // add rax, rcx; swapgs; hlt
    check_ring3_fault(
        &[0x48, 0x01, 0xc8, 0x0f, 0x01, 0xf8, 0xf4],
        VECTOR_GENERAL_PROTECTION,
        Some(0),
    );
    // add rax, rcx; cli; hlt (IOPL is 0)
    check_ring3_fault(
        &[0x48, 0x01, 0xc8, 0xfa, 0xf4],
        VECTOR_GENERAL_PROTECTION,
        Some(0),
    );
    // add rax, rcx; clac; hlt
    check_ring3_fault(
        &[0x48, 0x01, 0xc8, 0x0f, 0x01, 0xca, 0xf4],
        VECTOR_INVALID_OPCODE,
        None,
    );
    // add rax, rcx; stac; hlt
    check_ring3_fault(
        &[0x48, 0x01, 0xc8, 0x0f, 0x01, 0xcb, 0xf4],
        VECTOR_INVALID_OPCODE,
        None,
    );
}

#[test]
fn stac_and_clac_set_and_clear_ac_within_a_block() {
    // stac; pushfq; pop rax; clac; pushfq; pop rbx; hlt
    check(&[
        0x0f, 0x01, 0xcb, 0x9c, 0x58, 0x0f, 0x01, 0xca, 0x9c, 0x5b, 0xf4,
    ]);
}

/// Kernel code at CPL 0 with SMAP on and every boot page user-accessible, so each load through
/// rsi is a supervisor access to a user page.
fn smap_kernel_setup(harness: &mut Harness) {
    const CR4_SMAP: u64 = 1 << 21;
    ring3_setup(harness);
    harness.cpu.cpl = 0;
    harness.cpu.cr4 |= CR4_SMAP;
}

#[test]
fn a_user_page_cached_under_stac_faults_after_clac_or_popf_in_the_same_block() {
    // stac; mov rax,[rsi]; clac; mov rax,[rsi]; hlt
    check_stop_with(
        &[
            0x0f, 0x01, 0xcb, 0x48, 0x8b, 0x06, 0x0f, 0x01, 0xca, 0x48, 0x8b, 0x06, 0xf4,
        ],
        smap_kernel_setup,
        Stop::Fault {
            vector: 14,
            error_code: Some(1),
            software: false,
        },
    );
    // stac; mov rax,[rsi]; pushfq; and dword [rsp], ~AC; popfq; mov rax,[rsi]; hlt
    check_stop_with(
        &[
            0x0f, 0x01, 0xcb, 0x48, 0x8b, 0x06, 0x9c, 0x81, 0x24, 0x24, 0xff, 0xff, 0xfb, 0xff,
            0x9d, 0x48, 0x8b, 0x06, 0xf4,
        ],
        smap_kernel_setup,
        Stop::Fault {
            vector: 14,
            error_code: Some(1),
            software: false,
        },
    );
    // stac; mov rax,[rsi]; mov [rsi],rax; mov rax,[rsi]; hlt: allowed throughout
    check_stop_with(
        &[
            0x0f, 0x01, 0xcb, 0x48, 0x8b, 0x06, 0x48, 0x89, 0x06, 0x48, 0x8b, 0x06, 0xf4,
        ],
        smap_kernel_setup,
        Stop::Halted,
    );
}

/// Accesses after a clac, inside the range one probe checked before it. The clac goes to the
/// interpreter, which empties the TLB of user pages, and comes back to a block that must forget
/// that probe. The access through rdi fills the TLB, or the shared probe would miss and there
/// would be nothing to forget.
#[test]
fn clac_ends_what_a_shared_probe_established() {
    const WRITE: u32 = 1 << 1;
    for (code, access) in [
        // stac; mov rdi,rsi; mov r8,[rdi]; mov rax,[rsi]; mov rdx,[rsi+8]; mov rcx,[rsi+16];
        // clac; mov rbx,[rsi+8]; hlt
        (
            &[
                0x0f, 0x01, 0xcb, 0x48, 0x89, 0xf7, 0x4c, 0x8b, 0x07, 0x48, 0x8b, 0x06, 0x48, 0x8b,
                0x56, 0x08, 0x48, 0x8b, 0x4e, 0x10, 0x0f, 0x01, 0xca, 0x48, 0x8b, 0x5e, 0x08, 0xf4,
            ][..],
            0,
        ),
        // stac; mov rdi,rsi; mov [rdi],r8; mov [rsi],rax; mov [rsi+8],rdx; mov [rsi+16],rcx;
        // clac; mov [rsi+8],rbx; hlt
        (
            &[
                0x0f, 0x01, 0xcb, 0x48, 0x89, 0xf7, 0x4c, 0x89, 0x07, 0x48, 0x89, 0x06, 0x48, 0x89,
                0x56, 0x08, 0x48, 0x89, 0x4e, 0x10, 0x0f, 0x01, 0xca, 0x48, 0x89, 0x5e, 0x08, 0xf4,
            ],
            WRITE,
        ),
        // stac; lea rdi,[rsp-8]; mov [rdi],r8; mov [rsp-8],rax; mov [rsp-16],rcx; mov [rsp-24],rdx;
        // clac; push rbx; push rcx; hlt
        (
            &[
                0x0f, 0x01, 0xcb, 0x48, 0x8d, 0x7c, 0x24, 0xf8, 0x4c, 0x89, 0x07, 0x48, 0x89, 0x44,
                0x24, 0xf8, 0x48, 0x89, 0x4c, 0x24, 0xf0, 0x48, 0x89, 0x54, 0x24, 0xe8, 0x0f, 0x01,
                0xca, 0x53, 0x51, 0xf4,
            ],
            WRITE,
        ),
    ] {
        check_stop_with(
            code,
            smap_kernel_setup,
            Stop::Fault {
                vector: 14,
                error_code: Some(1 | access),
                software: false,
            },
        );
    }
}

#[test]
fn sti_then_a_block_of_instructions_then_hlt() {
    // sti; add rax, rcx; add rax, rcx; hlt
    check(&[0xfb, 0x48, 0x01, 0xc8, 0x48, 0x01, 0xc8, 0xf4]);
}

#[test]
fn mov_segment_registers_from_a_valid_selector() {
    // mov ax, 0x18; mov ds, ax; mov es, ax; mov ss, ax; mov bx, ds; mov cx, es; hlt
    check(&[
        0x66, 0xb8, 0x18, 0x00, 0x66, 0x8e, 0xd8, 0x66, 0x8e, 0xc0, 0x66, 0x8e, 0xd0, 0x8c, 0xdb,
        0x8c, 0xc1, 0xf4,
    ]);
}

#[test]
fn mov_from_segment_registers_zero_extends() {
    // mov eax, 0x12345678; mov eax, cs; mov rbx, ds; mov ecx, ss; hlt
    check(&[
        0xb8, 0x78, 0x56, 0x34, 0x12, 0x8c, 0xc8, 0x48, 0x8c, 0xdb, 0x8c, 0xd1, 0xf4,
    ]);
}

#[test]
fn push_and_pop_segment_registers() {
    // push fs; pop fs; push gs; pop gs; hlt
    check(&[
        0x66, 0x0f, 0xa0, 0x66, 0x0f, 0xa1, 0x66, 0x0f, 0xa8, 0x66, 0x0f, 0xa9, 0xf4,
    ]);
}

#[test]
fn wrmsr_fs_base_changes_what_following_fs_accesses_see() {
    // mov ecx, 0xc0000100; mov eax, 0x400800; xor edx, edx; wrmsr; mov rax, fs:[0]; hlt
    check(&[
        0xb9, 0x00, 0x01, 0x00, 0xc0, 0xb8, 0x00, 0x08, 0x40, 0x00, 0x31, 0xd2, 0x0f, 0x30, 0x64,
        0x48, 0x8b, 0x04, 0x25, 0x00, 0x00, 0x00, 0x00, 0xf4,
    ]);
}

#[test]
fn rdmsr_efer_and_wrmsr_back() {
    // mov ecx, 0xc0000080; rdmsr; wrmsr; rdmsr; hlt
    check(&[
        0xb9, 0x80, 0x00, 0x00, 0xc0, 0x0f, 0x32, 0x0f, 0x30, 0x0f, 0x32, 0xf4,
    ]);
}

#[test]
fn mov_to_and_from_cr2_and_cr3() {
    // mov rax, cr2; mov rcx, 0x1234; mov cr2, rcx; mov rdx, cr2; mov r8, cr3; mov cr3, r8
    // hlt
    check(&[
        0x0f, 0x20, 0xd0, 0x48, 0xc7, 0xc1, 0x34, 0x12, 0x00, 0x00, 0x0f, 0x22, 0xd1, 0x0f, 0x20,
        0xd2, 0x41, 0x0f, 0x20, 0xd8, 0x41, 0x0f, 0x22, 0xd8, 0xf4,
    ]);
}

#[test]
fn mov_from_cr0_and_cr4_and_cr8() {
    // mov rax, cr0; mov rcx, cr4; mov rdx, cr8; hlt
    check(&[
        0x0f, 0x20, 0xc0, 0x0f, 0x20, 0xe1, 0x44, 0x0f, 0x20, 0xc2, 0xf4,
    ]);
}

#[test]
fn lgdt_and_sgdt_roundtrip() {
    // sgdt [rbx]; lgdt [rbx]; sgdt [rbx + 16]; sidt [rbx + 32]; hlt
    check(&[
        0x0f, 0x01, 0x03, 0x0f, 0x01, 0x13, 0x0f, 0x01, 0x43, 0x10, 0x0f, 0x01, 0x4b, 0x20, 0xf4,
    ]);
}

#[test]
fn nop_sleds_of_every_length() {
    // nop; xchg ax, ax; nop dword ptr [rax]; nop dword ptr [rax + rax]
    // nop word ptr [rax + rax]; nop qword ptr [rax + rax + 0x12345678]; hlt
    check(&[
        0x90, 0x66, 0x90, 0x0f, 0x1f, 0x00, 0x0f, 0x1f, 0x04, 0x00, 0x66, 0x0f, 0x1f, 0x04, 0x00,
        0x48, 0x0f, 0x1f, 0x84, 0x00, 0x78, 0x56, 0x34, 0x12, 0xf4,
    ]);
}

#[test]
fn unaligned_accesses_of_every_size_are_fine() {
    // mov rax, [rbx + 1]; mov eax, [rbx + 3]; mov ax, [rbx + 7]; mov [rbx + 13], rax
    // mov [rbx + 21], eax; mov [rbx + 31], ax; hlt
    check(&[
        0x48, 0x8b, 0x43, 0x01, 0x8b, 0x43, 0x03, 0x66, 0x8b, 0x43, 0x07, 0x48, 0x89, 0x43, 0x0d,
        0x89, 0x43, 0x15, 0x66, 0x89, 0x43, 0x1f, 0xf4,
    ]);
}

#[test]
fn memory_operand_with_all_four_scale_factors() {
    // mov rax, [rbx + rcx*1]; mov rdx, [rbx + rcx*2]; mov rsi, [rbx + rcx*4]
    // mov r8, [rbx + rcx*8]; hlt
    check(&[
        0x48, 0x8b, 0x04, 0x0b, 0x48, 0x8b, 0x14, 0x4b, 0x48, 0x8b, 0x34, 0x8b, 0x4c, 0x8b, 0x04,
        0xcb, 0xf4,
    ]);
}

#[test]
fn flags_register_image_has_the_reserved_bit_set() {
    // pushfq; pop rax; hlt
    check(&[0x9c, 0x58, 0xf4]);
}

const CR0_EM: u64 = 1 << 2;
const CR0_TS: u64 = 1 << 3;
const PAGE: u64 = 0x1000;

#[test]
fn vector_moves_load_and_store_every_memory_form() {
    // movups xmm0, [rbx]; movups [rbx+0x40], xmm1; movupd xmm2, [rbx+0x80]
    // movupd [rbx+0xc0], xmm3; movaps xmm4, [rbx+0x100]; movaps [rbx+0x140], xmm5
    // movapd xmm6, [rbx+0x180]; movapd [rbx+0x1c0], xmm7; movdqa xmm8, [rbx+0x200]
    // movdqa [rbx+0x240], xmm9; movdqu xmm10, [rbx+0x283]; movdqu [rbx+0x2c5], xmm11
    // movdqu xmm12, [rbx+rcx*2+0x300]; hlt
    check_with(
        &[
            0x0f, 0x10, 0x03, 0x0f, 0x11, 0x4b, 0x40, 0x66, 0x0f, 0x10, 0x93, 0x80, 0x00, 0x00,
            0x00, 0x66, 0x0f, 0x11, 0x9b, 0xc0, 0x00, 0x00, 0x00, 0x0f, 0x28, 0xa3, 0x00, 0x01,
            0x00, 0x00, 0x0f, 0x29, 0xab, 0x40, 0x01, 0x00, 0x00, 0x66, 0x0f, 0x28, 0xb3, 0x80,
            0x01, 0x00, 0x00, 0x66, 0x0f, 0x29, 0xbb, 0xc0, 0x01, 0x00, 0x00, 0x66, 0x44, 0x0f,
            0x6f, 0x83, 0x00, 0x02, 0x00, 0x00, 0x66, 0x44, 0x0f, 0x7f, 0x8b, 0x40, 0x02, 0x00,
            0x00, 0xf3, 0x44, 0x0f, 0x6f, 0x93, 0x83, 0x02, 0x00, 0x00, 0xf3, 0x44, 0x0f, 0x7f,
            0x9b, 0xc5, 0x02, 0x00, 0x00, 0xf3, 0x44, 0x0f, 0x6f, 0xa4, 0x4b, 0x00, 0x03, 0x00,
            0x00, 0xf4,
        ],
        sse_setup,
    );
}

#[test]
fn vector_moves_between_registers() {
    // movaps xmm0, xmm1; movups xmm2, xmm3; movdqa xmm4, xmm5; movdqu xmm6, xmm7
    // movapd xmm8, xmm9; movupd xmm10, xmm11; movaps xmm12, xmm0; hlt
    check_with(
        &[
            0x0f, 0x28, 0xc1, 0x0f, 0x10, 0xd3, 0x66, 0x0f, 0x6f, 0xe5, 0xf3, 0x0f, 0x6f, 0xf7,
            0x66, 0x45, 0x0f, 0x28, 0xc1, 0x66, 0x45, 0x0f, 0x10, 0xd3, 0x44, 0x0f, 0x28, 0xe0,
            0xf4,
        ],
        sse_setup,
    );
    // The store-direction opcodes with a register destination: movaps xmm1, xmm0 (29)
    // movups xmm3, xmm2 (11), movdqa xmm5, xmm4 (66 7f), movdqu xmm7, xmm6 (f3 7f); hlt
    check_with(
        &[
            0x0f, 0x29, 0xc1, 0x0f, 0x11, 0xd3, 0x66, 0x0f, 0x7f, 0xe5, 0xf3, 0x0f, 0x7f, 0xf7,
            0xf4,
        ],
        sse_setup,
    );
}

#[test]
fn unaligned_movdqu_works_and_unaligned_movaps_faults() {
    // movdqu xmm0, [rbx+3]; hlt
    check_with(&[0xf3, 0x0f, 0x6f, 0x43, 0x03, 0xf4], sse_setup);
    // movdqu xmm0, [rbx+3]; movaps xmm1, [rbx+3]; hlt
    let faulted = check_stop_with(
        &[0xf3, 0x0f, 0x6f, 0x43, 0x03, 0x0f, 0x28, 0x4b, 0x03, 0xf4],
        sse_setup,
        fault(13, Some(0)),
    );
    assert_ne!(faulted.interpreter.cpu.xmm[0], 0);
    // movaps [rbx+8], xmm0; hlt
    check_stop_with(
        &[0x0f, 0x29, 0x43, 0x08, 0xf4],
        sse_setup,
        fault(13, Some(0)),
    );
}

/// cmpxchg8b in 64-bit code (its edx:eax and ecx:ebx are the low halves; a mismatch
/// zero-extends them), and a popfq.
#[test]
fn cmpxchg8b_and_popfq_in_64_bit_code() {
    // cmpxchg8b [rsi]; jz 1f; inc ebp; 1: lock cmpxchg8b [rsi]; jnz 2f; inc ebp;
    // 2: cmpxchg8b fs:[rsi+8]; lock cmpxchg8b [rsi+4]; push 0x2c0ed5; popfq; pushfq; pop rbx; hlt
    check(&[
        0x0f, 0xc7, 0x0e, 0x74, 0x02, 0xff, 0xc5, 0xf0, 0x0f, 0xc7, 0x0e, 0x75, 0x02, 0xff, 0xc5,
        0x64, 0x0f, 0xc7, 0x4e, 0x08, 0xf0, 0x0f, 0xc7, 0x4e, 0x04, 0x68, 0xd5, 0x0e, 0x2c, 0x00,
        0x9d, 0x9c, 0x5b, 0xf4,
    ]);
}

#[test]
fn movntps_and_movntpd_store_like_movaps() {
    // movntps [rbx+0x40], xmm1; movntpd [rbx+0x80], xmm9; movaps xmm2, [rbx+0x40]; hlt
    check_with(
        &[
            0x0f, 0x2b, 0x4b, 0x40, 0x66, 0x44, 0x0f, 0x2b, 0x8b, 0x80, 0x00, 0x00, 0x00, 0x0f,
            0x28, 0x53, 0x40, 0xf4,
        ],
        sse_setup,
    );
    // movntps [rbx+8], xmm0; hlt
    check_stop_with(
        &[0x0f, 0x2b, 0x43, 0x08, 0xf4],
        sse_setup,
        fault(13, Some(0)),
    );
}

#[test]
fn misaligned_non_temporal_moves_fault_like_the_interpreter() {
    // movntdq [rbx+8], xmm0; hlt
    check_stop_with(
        &[0x66, 0x0f, 0xe7, 0x43, 0x08, 0xf4],
        sse_setup,
        fault(13, Some(0)),
    );
    // movntdqa xmm0, [rbx+8]; hlt
    check_stop_with(
        &[0x66, 0x0f, 0x38, 0x2a, 0x43, 0x08, 0xf4],
        sse_setup,
        fault(13, Some(0)),
    );
}

#[test]
fn xchg_of_byte_registers_reaches_high_and_rex_bytes() {
    // mov rax, 0x1122334455667788; mov rcx, rax; xchg al, ah; xchg cl, dh; xchg sil, dil;
    // xchg r8b, r15b; xchg bh, bl; hlt
    check(&[
        0x48, 0xb8, 0x88, 0x77, 0x66, 0x55, 0x44, 0x33, 0x22, 0x11, 0x48, 0x89, 0xc1, 0x86, 0xc4,
        0x86, 0xce, 0x40, 0x86, 0xf7, 0x45, 0x86, 0xc7, 0x86, 0xfb, 0xf4,
    ]);
}

#[test]
fn vector_moves_across_a_page_boundary() {
    // movdqu xmm0, [rbx]; movdqu [rbx + 0x100], xmm0; hlt, with rbx 8 bytes below a page end
    let setup = |harness: &mut Harness| {
        sse_setup(harness);
        harness.cpu.gpr[RBX] = SCRATCH + 3 * PAGE - 8;
    };
    check_with(
        &[
            0xf3, 0x0f, 0x6f, 0x03, 0xf3, 0x0f, 0x7f, 0x83, 0x00, 0x01, 0x00, 0x00, 0xf4,
        ],
        setup,
    );
    // movdqu [rbx], xmm0; movdqu xmm1, [rbx]; hlt
    check_with(
        &[0xf3, 0x0f, 0x7f, 0x03, 0xf3, 0x0f, 0x6f, 0x0b, 0xf4],
        setup,
    );
}

#[test]
fn vector_move_gate_raises_ud_and_nm_like_the_interpreter() {
    // movdqu xmm0, [rbx]; hlt
    let code = [0xf3, 0x0f, 0x6f, 0x03, 0xf4];
    check_stop_with(
        &code,
        |harness| {
            sse_setup(harness);
            harness.cpu.cr0 |= CR0_TS;
        },
        fault(7, None),
    );
    check_stop_with(
        &code,
        |harness| {
            sse_setup(harness);
            harness.cpu.cr0 |= CR0_EM;
        },
        fault(6, None),
    );
    check_stop_with(
        &code,
        |harness| {
            sse_setup(harness);
            harness.cpu.cr4 &= !CR4_OSFXSR;
        },
        fault(6, None),
    );
}

/// MMX instructions run without CR4.OSFXSR, so one that ran says nothing about whether the SSE
/// instructions after it may.
#[test]
fn an_sse_instruction_after_an_mmx_one_still_raises_ud_without_osfxsr() {
    // paddw mm0, mm1; movdqu xmm0, [rbx]; hlt
    let code = [0x0f, 0xfd, 0xc1, 0xf3, 0x0f, 0x6f, 0x03, 0xf4];
    let without_osfxsr = |harness: &mut Harness| {
        sse_setup(harness);
        harness.cpu.cr4 &= !CR4_OSFXSR;
    };
    check_stop_with(&code, without_osfxsr, fault(6, None));
    // The same with a memory operand: paddw mm0, [rbx]; movdqu xmm0, [rbx]; hlt
    let code = [0x0f, 0xfd, 0x03, 0xf3, 0x0f, 0x6f, 0x03, 0xf4];
    check_stop_with(&code, without_osfxsr, fault(6, None));
}

/// An MMX instruction reports a pending x87 exception like an x87 one, also when an instruction of
/// its own block, after another MMX one, has just unmasked it.
#[test]
fn an_mmx_instruction_raises_a_pending_x87_exception() {
    const FCW_UNMASKED: u16 = 0x0340;
    const FSW_INVALID: u16 = 1;
    const CR0_NE: u64 = 1 << 5;
    const VECTOR_X87_FLOATING_POINT: u8 = 16;
    let forms: [&[u8]; 8] = [
        &[0x0f, 0x6f, 0xc1],       // movq mm0, mm1
        &[0x0f, 0x6f, 0x03],       // movq mm0, [rbx]
        &[0x0f, 0x7f, 0x03],       // movq [rbx], mm0
        &[0x0f, 0x6e, 0xc0],       // movd mm0, eax
        &[0x0f, 0xfd, 0xc1],       // paddw mm0, mm1
        &[0x0f, 0x71, 0xf0, 0x03], // psllw mm0, 3
        &[0x0f, 0xd7, 0xc1],       // pmovmskb eax, mm1
        &[0x0f, 0x77],             // emms
    ];
    for form in forms {
        // paddw mm2, mm3; fldcw [rbx]; form; hlt
        let code = [&[0x0f, 0xfd, 0xd3, 0xd9, 0x2b], form, &[0xf4]].concat();
        let setup = |harness: &mut Harness| {
            sse_setup(harness);
            harness.cpu.cr0 |= CR0_NE;
            harness.cpu.fsw = FSW_INVALID;
            let control = harness.cpu.gpr[3];
            harness.write(control, &FCW_UNMASKED.to_le_bytes());
        };
        check_stop_with(&code, setup, fault(VECTOR_X87_FLOATING_POINT, None));
    }
}

/// cmps reads [rdi] before [rsi], so its page fault is the one of [rdi] when both are absent.
#[test]
fn cmps_reads_the_destination_first() {
    const RSI: usize = 6;
    const RDI: usize = 7;
    const VECTOR_PAGE_FAULT: u8 = 14;
    // Beyond what the harness's page tables map.
    const ABSENT: u64 = 0x4000_0000_0000;
    for size in [&[0xa6][..], &[0xa7], &[0x66, 0xa7], &[0x48, 0xa7]] {
        let code = [size, &[0xf4]].concat();
        let setup = |harness: &mut Harness| {
            sse_setup(harness);
            harness.cpu.gpr[RSI] = ABSENT;
            harness.cpu.gpr[RDI] = ABSENT + 0x1000;
        };
        let result = check_stop_with(&code, setup, fault(VECTOR_PAGE_FAULT, Some(0)));
        assert_eq!(result.interpreter.cpu.cr2, ABSENT + 0x1000);
    }
}

/// A LOCK prefix on anything but a read-modify-write of memory is #UD, also in the middle of a
/// block whose other instructions run inline.
#[test]
fn an_illegal_lock_prefix_raises_ud() {
    let illegal: [&[u8]; 7] = [
        &[0xf0, 0x01, 0xd8],             // lock add eax, ebx
        &[0xf0, 0x39, 0x03],             // lock cmp [rbx], eax
        &[0xf0, 0x03, 0x03],             // lock add eax, [rbx]
        &[0xf0, 0x89, 0x03],             // lock mov [rbx], eax
        &[0xf0, 0x90],                   // lock nop
        &[0xf0, 0xd9, 0x03],             // lock fld dword ptr [rbx]
        &[0xf0, 0xf3, 0x0f, 0x6f, 0x03], // lock movdqu xmm0, [rbx]
    ];
    for instruction in illegal {
        // inc rcx; the instruction; inc rdx; hlt
        let code = [&[0x48, 0xff, 0xc1], instruction, &[0x48, 0xff, 0xc2, 0xf4]].concat();
        check_stop_with(&code, sse_setup, fault(6, None));
    }
}

/// The x86-64 backend takes the exception flags of a division from the host CPU, which reports a
/// subnormal divided by zero as ZE without DE. It keeps the host's result only when MXCSR has
/// every flag it raised already, so ZE has to be there from the start.
#[test]
fn a_subnormal_divided_by_zero_sets_the_flags_the_interpreter_does() {
    const MXCSR_ZERO_DIVIDE_SEEN: u32 = 0x1f84;
    const MIN_SUBNORMAL_DOUBLE: u128 = 1;
    const MIN_SUBNORMAL_SINGLES: u128 = 0x0000_0001_0000_0001_0000_0001_0000_0001;
    let divisions: [(&[u8], u128); 2] = [
        (&[0xf2, 0x0f, 0x5e, 0xc1, 0xf4], MIN_SUBNORMAL_DOUBLE), // divsd xmm0, xmm1; hlt
        (&[0x0f, 0x5e, 0xc1, 0xf4], MIN_SUBNORMAL_SINGLES),      // divps xmm0, xmm1; hlt
    ];
    for (code, dividend) in divisions {
        check_with(code, |harness| {
            sse_setup(harness);
            harness.cpu.mxcsr = MXCSR_ZERO_DIVIDE_SEEN;
            harness.cpu.xmm[0] = dividend;
            harness.cpu.xmm[1] = 0;
        });
    }
}

/// The scalar conversions leave the flags alone, so a condition after one still reads the flags
/// of the instruction before it.
#[test]
fn a_condition_across_a_scalar_conversion_reads_the_flags_before_it() {
    /// Default control, precision flag set: what the inline conversions want.
    const MXCSR_PRECISION_SEEN: u32 = 0x1fa0;
    // test rax, rax; cvttsd2si ecx, xmm1; sete dl
    // test rax, rax; cvtsd2ss xmm0, xmm1; sete dh; hlt
    check_with(
        &[
            0x48, 0x85, 0xc0, 0xf2, 0x0f, 0x2c, 0xc9, 0x0f, 0x94, 0xc2, 0x48, 0x85, 0xc0, 0xf2,
            0x0f, 0x5a, 0xc1, 0x0f, 0x94, 0xc6, 0xf4,
        ],
        |harness| {
            sse_setup(harness);
            harness.cpu.mxcsr = MXCSR_PRECISION_SEEN;
            harness.cpu.gpr[RAX] = 0;
            harness.cpu.xmm[1] = 5.0f64.to_bits() as u128;
        },
    );
}

#[test]
fn vector_copy_loop_like_musl_memcpy() {
    // mov rsi, rbx; mov rdi, rbp; lea rdx, [rsi+0x1000]
    // 1: movdqu xmm0, [rsi]; add rdi, 16; add rsi, 16; movups [rdi-16], xmm0
    // cmp rsi, rdx; jne 1b; hlt
    check_with(
        &[
            0x48, 0x89, 0xde, 0x48, 0x89, 0xef, 0x48, 0x8d, 0x96, 0x00, 0x10, 0x00, 0x00, 0xf3,
            0x0f, 0x6f, 0x06, 0x48, 0x83, 0xc7, 0x10, 0x48, 0x83, 0xc6, 0x10, 0x0f, 0x11, 0x47,
            0xf0, 0x48, 0x39, 0xd6, 0x75, 0xeb, 0xf4,
        ],
        sse_setup,
    );
}

#[test]
fn vector_integer_ops_between_registers() {
    // pand xmm0, xmm1; pandn xmm2, xmm3; por xmm4, xmm5; pxor xmm6, xmm7
    // pcmpeqb xmm8, xmm9; pcmpeqw xmm10, xmm11; pcmpeqd xmm12, xmm13; pminub xmm14, xmm15
    // pmaxub xmm0, xmm9; paddb xmm1, xmm10; paddw xmm2, xmm11; paddd xmm3, xmm12
    // paddq xmm4, xmm13; psubb xmm5, xmm14; psubw xmm6, xmm15; psubd xmm7, xmm8
    // psubq xmm9, xmm0; pxor xmm1, xmm1; pcmpeqb xmm15, xmm15; hlt
    let code = [
        0x66, 0x0f, 0xdb, 0xc1, 0x66, 0x0f, 0xdf, 0xd3, 0x66, 0x0f, 0xeb, 0xe5, 0x66, 0x0f, 0xef,
        0xf7, 0x66, 0x45, 0x0f, 0x74, 0xc1, 0x66, 0x45, 0x0f, 0x75, 0xd3, 0x66, 0x45, 0x0f, 0x76,
        0xe5, 0x66, 0x45, 0x0f, 0xda, 0xf7, 0x66, 0x41, 0x0f, 0xde, 0xc1, 0x66, 0x41, 0x0f, 0xfc,
        0xca, 0x66, 0x41, 0x0f, 0xfd, 0xd3, 0x66, 0x41, 0x0f, 0xfe, 0xdc, 0x66, 0x41, 0x0f, 0xd4,
        0xe5, 0x66, 0x41, 0x0f, 0xf8, 0xee, 0x66, 0x41, 0x0f, 0xf9, 0xf7, 0x66, 0x41, 0x0f, 0xfa,
        0xf8, 0x66, 0x44, 0x0f, 0xfb, 0xc8, 0x66, 0x0f, 0xef, 0xc9, 0x66, 0x45, 0x0f, 0x74, 0xff,
        0xf4,
    ];
    check_with(&code, sse_setup);
    // Lanes that are equal, saturated and wrapping, so the compares and the carries differ per lane
    check_with(&code, |harness| {
        sse_setup(harness);
        let pattern = 0x00ff_8001_7fff_ff00_0102_0304_fffe_0000u128;
        for (index, xmm) in harness.cpu.xmm.iter_mut().enumerate() {
            *xmm = if index % 3 == 0 {
                pattern
            } else {
                pattern.rotate_left(8 * index as u32) ^ (index as u128 & 1) << 7
            };
        }
    });
}

#[test]
fn vector_integer_ops_with_memory_sources() {
    // pand xmm0, [rbx]; pandn xmm1, [rbx+0x10]; por xmm2, [rbx+0x20]; pxor xmm3, [rbx+0x30]
    // pcmpeqb xmm4, [rbx+0x40]; pcmpeqw xmm5, [rbx+0x50]; pcmpeqd xmm6, [rbx+0x60]
    // pminub xmm7, [rbx+0x70]; pmaxub xmm8, [rbx+0x80]; paddb xmm9, [rbx+0x90]
    // paddw xmm10, [rbx+0xa0]; paddd xmm11, [rbx+0xb0]; paddq xmm12, [rbx+0xc0]
    // psubb xmm13, [rbx+0xd0]; psubw xmm14, [rbx+0xe0]; psubd xmm15, [rbx+0xf0]
    // psubq xmm0, [rbx+rcx*8+0x100]; hlt
    check_with(
        &[
            0x66, 0x0f, 0xdb, 0x03, 0x66, 0x0f, 0xdf, 0x4b, 0x10, 0x66, 0x0f, 0xeb, 0x53, 0x20,
            0x66, 0x0f, 0xef, 0x5b, 0x30, 0x66, 0x0f, 0x74, 0x63, 0x40, 0x66, 0x0f, 0x75, 0x6b,
            0x50, 0x66, 0x0f, 0x76, 0x73, 0x60, 0x66, 0x0f, 0xda, 0x7b, 0x70, 0x66, 0x44, 0x0f,
            0xde, 0x83, 0x80, 0x00, 0x00, 0x00, 0x66, 0x44, 0x0f, 0xfc, 0x8b, 0x90, 0x00, 0x00,
            0x00, 0x66, 0x44, 0x0f, 0xfd, 0x93, 0xa0, 0x00, 0x00, 0x00, 0x66, 0x44, 0x0f, 0xfe,
            0x9b, 0xb0, 0x00, 0x00, 0x00, 0x66, 0x44, 0x0f, 0xd4, 0xa3, 0xc0, 0x00, 0x00, 0x00,
            0x66, 0x44, 0x0f, 0xf8, 0xab, 0xd0, 0x00, 0x00, 0x00, 0x66, 0x44, 0x0f, 0xf9, 0xb3,
            0xe0, 0x00, 0x00, 0x00, 0x66, 0x44, 0x0f, 0xfa, 0xbb, 0xf0, 0x00, 0x00, 0x00, 0x66,
            0x0f, 0xfb, 0x84, 0xcb, 0x00, 0x01, 0x00, 0x00, 0xf4,
        ],
        sse_setup,
    );
}

#[test]
fn pmovmskb_gathers_the_sign_bit_of_every_byte() {
    // pmovmskb eax, xmm0; pmovmskb ecx, xmm1; pmovmskb r9d, xmm10; pmovmskb r15d, xmm15
    // pmovmskb edx, xmm2; hlt
    let code = [
        0x66, 0x0f, 0xd7, 0xc0, 0x66, 0x0f, 0xd7, 0xc9, 0x66, 0x45, 0x0f, 0xd7, 0xca, 0x66, 0x45,
        0x0f, 0xd7, 0xff, 0x66, 0x0f, 0xd7, 0xd2, 0xf4,
    ];
    check_with(&code, sse_setup);
    check_with(&code, |harness| {
        sse_setup(harness);
        // Only byte `k` has its sign bit set in some register; the upper register bits are
        // seeded with ones to catch an incomplete zero-extension.
        harness.cpu.xmm[0] = 0;
        harness.cpu.xmm[1] = u128::MAX;
        harness.cpu.xmm[10] = 0x80 | 0x80 << 120 | 0x7f << 64;
        harness.cpu.xmm[15] = 0x8080_0000_0000_0000_0000_0000_0000_0101;
        harness.cpu.xmm[2] = (0..16u32).fold(0, |acc, k| acc | (0x80 * (k as u128 & 1)) << (8 * k));
        harness.cpu.gpr[0] = u64::MAX;
        harness.cpu.gpr[2] = u64::MAX;
    });
}

#[test]
fn misaligned_integer_vector_memory_operand_and_pmovmskb_memory_form_fault() {
    // pxor xmm0, [rbx+8]; hlt
    check_stop_with(
        &[0x66, 0x0f, 0xef, 0x43, 0x08, 0xf4],
        sse_setup,
        fault(13, Some(0)),
    );
    // pmovmskb eax, [rbx]: no memory form
    check_stop_with(&[0x66, 0x0f, 0xd7, 0x03, 0xf4], sse_setup, fault(6, None));
}

#[test]
fn vector_integer_gate_and_page_crossing() {
    // pxor xmm0, [rbx]; hlt
    let code = [0x66, 0x0f, 0xef, 0x03, 0xf4];
    check_stop_with(
        &code,
        |harness| {
            sse_setup(harness);
            harness.cpu.cr0 |= CR0_TS;
        },
        fault(7, None),
    );
    // pmovmskb eax, xmm0; hlt
    check_stop_with(
        &[0x66, 0x0f, 0xd7, 0xc0, 0xf4],
        |harness| {
            sse_setup(harness);
            harness.cpu.cr4 &= !CR4_OSFXSR;
        },
        fault(6, None),
    );
    // A 16-byte aligned operand never crosses a page; one in the last 16 bytes of a page is fine.
    check_with(&code, |harness| {
        sse_setup(harness);
        harness.cpu.gpr[RBX] = SCRATCH + 3 * PAGE - 16;
    });
}

#[test]
fn strlen_style_scan_loop() {
    // pxor xmm0, xmm0
    // 1: movdqa xmm1, [rdi]; pcmpeqb xmm1, xmm0; pmovmskb eax, xmm1; add rdi, 16
    // test eax, eax; jz 1b; hlt
    let code = [
        0x66, 0x0f, 0xef, 0xc0, 0x66, 0x0f, 0x6f, 0x0f, 0x66, 0x0f, 0x74, 0xc8, 0x66, 0x0f, 0xd7,
        0xc1, 0x48, 0x83, 0xc7, 0x10, 0x85, 0xc0, 0x74, 0xec, 0xf4,
    ];
    check_with(&code, |harness| {
        sse_setup(harness);
        // Nonzero bytes for 300 bytes, then a terminator
        harness.write(SCRATCH + 0x1000, &[0x41; 300]);
        harness.write(SCRATCH + 0x1000 + 300, &[0]);
        harness.cpu.gpr[7] = SCRATCH + 0x1000;
    });
}

/// The register forms of the float arithmetic run through `helper_exec`'s shortcut past
/// `Cpu::exec` (`Cpu::exec_sse_float_register`), which has to keep every exception `exec`
/// raises for them: #NM under CR0.TS, #UD without OSFXSR, #XM or #UD for an unmasked flag.
#[test]
fn sse_float_register_forms_match_the_interpreter_with_every_exception() {
    // addps xmm0, xmm1; mulpd xmm2, xmm3; subss xmm4, xmm5; divsd xmm6, xmm7; minps xmm0, xmm2
    // maxsd xmm1, xmm3; sqrtpd xmm5, xmm6; addsd xmm8, xmm9; hlt
    const FLOAT_OPS: [u8; 32] = [
        0x0f, 0x58, 0xc1, 0x66, 0x0f, 0x59, 0xd3, 0xf3, 0x0f, 0x5c, 0xe5, 0xf2, 0x0f, 0x5e, 0xf7,
        0x0f, 0x5d, 0xc2, 0xf2, 0x0f, 0x5f, 0xcb, 0x66, 0x0f, 0x51, 0xee, 0xf2, 0x45, 0x0f, 0x58,
        0xc1, 0xf4,
    ];
    const MXCSR_DEFAULT: u32 = 0x1f80;
    const MXCSR_PRECISION_MASK: u32 = 1 << 12;
    const VECTOR_UD: u8 = 6;
    const VECTOR_NM: u8 = 7;
    const VECTOR_XM: u8 = 19;
    const ONE_POINT_ONE_SINGLE: u32 = 0x3f8c_cccd;
    const POINT_THREE_DOUBLE: u64 = 0x3fd3_3333_3333_3333;
    // A quiet NaN, a denormal, +0, -infinity in single lanes; a signaling NaN and the smallest
    // denormal in double lanes.
    const SPECIAL_SINGLES: u128 = 0xff80_0000_0000_0000_0000_0001_7fc0_0001;
    const SPECIAL_DOUBLES: u128 = 0x7ff0_0000_0000_0001_0000_0000_0000_0001;
    let ordinary = |harness: &mut Harness| {
        sse_setup(harness);
        for (index, xmm) in harness.cpu.xmm.iter_mut().enumerate() {
            *xmm = if index % 2 == 0 {
                (ONE_POINT_ONE_SINGLE as u128) * 0x0000_0001_0000_0001_0000_0001_0000_0001
            } else {
                (POINT_THREE_DOUBLE as u128) * (1 | 1 << 64)
            };
        }
    };
    let fault = |vector| Stop::Fault {
        vector,
        error_code: None,
        software: false,
    };
    check_with(&FLOAT_OPS, ordinary);
    check_with(&FLOAT_OPS, |harness| {
        ordinary(harness);
        for (index, xmm) in harness.cpu.xmm.iter_mut().enumerate() {
            *xmm ^= if index % 3 == 0 {
                SPECIAL_SINGLES
            } else {
                SPECIAL_DOUBLES
            };
        }
    });
    let unmasked = |harness: &mut Harness| {
        ordinary(harness);
        harness.cpu.mxcsr = MXCSR_DEFAULT & !MXCSR_PRECISION_MASK;
    };
    check_stop_with(&FLOAT_OPS, unmasked, fault(VECTOR_XM));
    check_stop_with(
        &FLOAT_OPS,
        |harness| {
            unmasked(harness);
            harness.cpu.cr4 &= !CR4_OSXMMEXCPT;
        },
        fault(VECTOR_UD),
    );
    check_stop_with(
        &FLOAT_OPS,
        |harness| {
            ordinary(harness);
            harness.cpu.cr4 &= !CR4_OSFXSR;
        },
        fault(VECTOR_UD),
    );
    check_stop_with(
        &FLOAT_OPS,
        |harness| {
            ordinary(harness);
            harness.cpu.cr0 |= CR0_TS;
        },
        fault(VECTOR_NM),
    );
}

/// Prefetches compile to the host's (`prfm`) where the page is in the soft TLB and to nothing
/// otherwise: a non-canonical, unmapped or segment-relative address changes nothing and
/// raises nothing, as in the interpreter, and none of them goes through `helper_exec`.
#[test]
fn prefetches_change_nothing_and_stay_inline() {
    // prefetcht0 [rbx]; prefetchnta [rbx+0x40]; prefetcht1 [rip+0x100]; prefetcht2 [rbx+rcx*8]
    // prefetchw [rbx]; prefetch [rbx+8]; movabs rax, 1 << 63; prefetcht0 [rax]
    // prefetchnta fs:[rax+16]; movabs rdx, 0xfffff000; prefetcht0 [rdx]; hlt
    const PREFETCHES: [u8; 57] = [
        0x0f, 0x18, 0x0b, 0x0f, 0x18, 0x43, 0x40, 0x0f, 0x18, 0x15, 0x00, 0x01, 0x00, 0x00, 0x0f,
        0x18, 0x1c, 0xcb, 0x0f, 0x0d, 0x0b, 0x0f, 0x0d, 0x43, 0x08, 0x48, 0xb8, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x80, 0x0f, 0x18, 0x08, 0x64, 0x0f, 0x18, 0x40, 0x10, 0x48, 0xba,
        0x00, 0xf0, 0xff, 0xff, 0x00, 0x00, 0x00, 0x00, 0x0f, 0x18, 0x0a, 0xf4,
    ];
    check(&PREFETCHES);
    let _guard = super::serialize_jit_tests();
    let mut jitted = Harness::new(&PREFETCHES);
    if !jitted.enable_jit() {
        return;
    }
    seed_registers_and_memory(&mut jitted);
    jitted.cpu.helper_histogram = Some(Default::default());
    assert_eq!(jitted.run(1000), Stop::Halted);
    #[cfg(all(feature = "jit", target_arch = "aarch64"))]
    {
        for bytes in [&[0x0f, 0x18, 0x0b][..], &[0x0f, 0x0d, 0x0b]] {
            let key = crate::cpu::decode::decode(bytes).unwrap().histogram_key();
            let interpreted = jitted.cpu.helper_histogram.as_ref().unwrap().get(&key);
            assert_eq!(interpreted, None, "{bytes:x?}");
        }
    }
}

/// Adjacent pushes and pops, which the aarch64 generator pairs into `stp`/`ldp`
/// (`Gen::stack_run`): pinned and unpinned registers, `pop rdx; pop rdx` (the second write
/// wins), runs of three, rsp next to a pair (never paired), at every stack alignment and with
/// the pair straddling a page. The first `push rax; pop rax` fills the TLB so later pairs take
/// the fast path.
#[test]
fn paired_pushes_and_pops_match_the_interpreter() {
    // push rax; pop rax; push rbx; push r12; push rax; push r15; pop r13; pop rcx; pop rdx;
    // pop rdx; push rsi; push rsi; pop r8; pop r9; push rbx; push rsp; pop rax; pop r10;
    // push r14; push rdi; pop rbp; pop r11; hlt
    const PUSHES_AND_POPS: [u8; 31] = [
        0x50, 0x58, 0x53, 0x41, 0x54, 0x50, 0x41, 0x57, 0x41, 0x5d, 0x59, 0x5a, 0x5a, 0x56, 0x56,
        0x41, 0x58, 0x41, 0x59, 0x53, 0x54, 0x58, 0x41, 0x5a, 0x41, 0x56, 0x57, 0x5d, 0x41, 0x5b,
        0xf4,
    ];
    const PAGE_BYTES: u64 = 4096;
    let page = (STACK_TOP - PAGE_BYTES) & !(PAGE_BYTES - 1);
    // Aligned, 8 off, odd, a pair across the page boundary, pops across it.
    for rsp in [
        STACK_TOP - 0x100,
        STACK_TOP - 0x108,
        STACK_TOP - 0x103,
        page + 0x18,
        page + 0x8,
        page - 0x10,
    ] {
        check_with(&PUSHES_AND_POPS, |harness| {
            seed_registers_and_memory(harness);
            harness.cpu.gpr[RSP] = rsp;
        });
    }
}

/// A pair whose second slot faults (the page below the first slot, or above for pops, is not
/// mapped) leaves the first instruction done and reports the fault at the second, rsp included.
#[test]
fn a_pair_that_faults_on_its_second_slot_matches_the_interpreter() {
    use crate::cpu::test_support::{PAGE, PTE_PRESENT_WRITABLE_USER, PageTables};
    // push rbx; push rcx; hlt and pop rbx; pop rcx; hlt
    const PUSH_PAIR: [u8; 3] = [0x53, 0x51, 0xf4];
    const POP_PAIR: [u8; 3] = [0x5b, 0x59, 0xf4];
    const MAPPED: u64 = 0x7000_0000_1000;
    for (code, rsp) in [(PUSH_PAIR, MAPPED + 8), (POP_PAIR, MAPPED + PAGE - 8)] {
        let result = run_checked(&code, |harness| {
            seed_registers_and_memory(harness);
            let mut tables = PageTables::new(&mut harness.cpu);
            let code_page = CODE_BASE & !(PAGE - 1);
            tables.map_4k(
                &mut harness.cpu,
                code_page,
                code_page,
                PTE_PRESENT_WRITABLE_USER,
            );
            tables.map_4k(&mut harness.cpu, MAPPED, SCRATCH, PTE_PRESENT_WRITABLE_USER);
            harness.cpu.gpr[RSP] = rsp;
        });
        assert!(
            matches!(result.interpreter_stop, Stop::Fault { .. }),
            "{:?}",
            result.interpreter_stop
        );
    }
}

/// A push pair that writes the instructions right after it: code pages miss the write tag, so
/// the pushes run one at a time, each followed by its self-modification check, and the new
/// bytes run (`mov al, 7; hlt` over `mov al, 1; hlt`).
#[test]
fn a_push_pair_over_the_following_code_runs_the_new_code() {
    // push rbx; push rcx; mov al, 1; hlt; 12 x nop
    const PAIR_THEN_CODE: [u8; 18] = [
        0x53, 0x51, 0xb0, 0x01, 0xf4, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90,
        0x90, 0x90, 0x90,
    ];
    // mov al, 7; hlt; nops, as the bytes the second push (rcx) stores lowest.
    const NEW_CODE: u64 = 0x9090_9090_90f4_07b0;
    const NOPS: u64 = 0x9090_9090_9090_9090;
    const PAIR_BYTES: u64 = 2;
    let result = check_with(&PAIR_THEN_CODE, |harness| {
        seed_registers_and_memory(harness);
        harness.cpu.gpr[RSP] = CODE_BASE + PAIR_BYTES + 16;
        harness.cpu.gpr[RCX] = NEW_CODE;
        harness.cpu.gpr[RBX] = NOPS;
    });
    assert_eq!(result.interpreter.cpu.gpr[RAX] & 0xff, 7);
}
