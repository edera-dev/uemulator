//! The instructions the JIT computes as whole registers (`helpers::WholeVectorOp`): the SHA
//! extensions, pshufd, palignr and pshufb, in register and memory forms, every immediate, the faults the
//! interpreter fallback raises, and the SHA-1 and SHA-256 block loops firmware hashes with.

use super::diff_evex::CR4_OSXSAVE;
use super::diff_tests::*;
use crate::cpu::xsave::XCR0_SUPPORTED;
use crate::testkit::*;

const CR0_TS: u64 = 1 << 3;
const CR4_OSFXSR: u64 = 1 << 9;
const CR4_OSXMMEXCPT: u64 = 1 << 10;
const HLT: u8 = 0xf4;
const RSI: usize = 6;

/// The default seeds plus SSE enabled and sixteen distinct, irregular xmm registers.
fn sse_setup(harness: &mut Harness) {
    seed_registers_and_memory(harness);
    harness.cpu.cr4 |= CR4_OSFXSR | CR4_OSXMMEXCPT;
    let mut state = 0x9e37_79b9_7f4a_7c15u64;
    for xmm in harness.cpu.xmm.iter_mut() {
        let mut half = || {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1);
            state ^ state >> 29
        };
        *xmm = (half() as u128) << 64 | half() as u128;
    }
}

/// Opcode map escape bytes after `0f`.
const MAP_0F38: u8 = 0x38;
const MAP_0F3A: u8 = 0x3a;

/// A register-form instruction `[66] [REX] 0f [map] opcode modrm [imm]` with xmm `reg` as the
/// destination and xmm `rm` as the source.
fn register_form(
    p66: bool,
    map: Option<u8>,
    opcode: u8,
    reg: u8,
    rm: u8,
    imm: Option<u8>,
) -> Vec<u8> {
    const REX: u8 = 0x40;
    const REX_R: u8 = 0x04;
    const REX_B: u8 = 0x01;
    const MODRM_REGISTER: u8 = 0xc0;
    let mut bytes = Vec::new();
    if p66 {
        bytes.push(0x66);
    }
    let rex = (if reg >= 8 { REX_R } else { 0 }) | (if rm >= 8 { REX_B } else { 0 });
    if rex != 0 {
        bytes.push(REX | rex);
    }
    bytes.push(0x0f);
    bytes.extend(map);
    bytes.push(opcode);
    bytes.push(MODRM_REGISTER | (reg & 7) << 3 | (rm & 7));
    bytes.extend(imm);
    bytes
}

/// Every whole-vector instruction as `(66 prefix, map, opcode, takes an immediate)`.
const FORMS: [(bool, Option<u8>, u8, bool); 10] = [
    (false, Some(MAP_0F3A), 0xcc, true),  // sha1rnds4
    (false, Some(MAP_0F38), 0xc8, false), // sha1nexte
    (false, Some(MAP_0F38), 0xc9, false), // sha1msg1
    (false, Some(MAP_0F38), 0xca, false), // sha1msg2
    (false, Some(MAP_0F38), 0xcb, false), // sha256rnds2
    (false, Some(MAP_0F38), 0xcc, false), // sha256msg1
    (false, Some(MAP_0F38), 0xcd, false), // sha256msg2
    (true, None, 0x70, true),             // pshufd
    (true, Some(MAP_0F3A), 0x0f, true),   // palignr
    (true, Some(MAP_0F38), 0x00, false),  // pshufb
];

fn with_hlt(mut code: Vec<u8>) -> Vec<u8> {
    code.push(HLT);
    code
}

#[test]
fn every_form_between_registers_matches_the_interpreter() {
    // Each form on low, high and mixed registers, including the destination as its own source
    // and xmm0 (sha256rnds2's implicit operand) as the destination.
    for (p66, map, opcode, has_imm) in FORMS {
        let mut code = Vec::new();
        for (index, (reg, rm)) in [(1, 2), (0, 3), (9, 4), (5, 14), (11, 11), (15, 8), (0, 0)]
            .into_iter()
            .enumerate()
        {
            let imm = has_imm.then_some(0x1bu8.wrapping_add(0x35u8.wrapping_mul(index as u8)));
            code.extend(register_form(p66, map, opcode, reg, rm, imm));
        }
        check_with(&with_hlt(code), sse_setup);
    }
}

/// The forms `FORMS` leaves out, which a host without SSSE3 or SSE4.1 (or a guest form the lane
/// engine does not claim) sends to `whole_vector`: pshuflw and pshufhw (F2/F3), pblendw,
/// movhlps and movlhps, and SSE2 integer instructions between registers and from memory.
#[test]
fn prefixed_blend_move_and_integer_forms_match_the_interpreter() {
    let cases: &[&[u8]] = &[
        &[0xf2, 0x0f, 0x70, 0xca, 0x1b],       // pshuflw xmm1, xmm2, 0x1b
        &[0xf3, 0x45, 0x0f, 0x70, 0xc1, 0x93], // pshufhw xmm8, xmm9, 0x93
        &[0xf2, 0x0f, 0x70, 0x0b, 0x39],       // pshuflw xmm1, [rbx], 0x39
        &[0x66, 0x0f, 0x3a, 0x0e, 0xca, 0xa5], // pblendw xmm1, xmm2, 0xa5
        &[0x66, 0x44, 0x0f, 0x3a, 0x0e, 0x5b, 0x10, 0x3c], // pblendw xmm11, [rbx+16], 0x3c
        &[0x0f, 0x12, 0xca],                   // movhlps xmm1, xmm2
        &[0x41, 0x0f, 0x16, 0xdc],             // movlhps xmm3, xmm12
        &[0x66, 0x0f, 0xd4, 0xca],             // paddq xmm1, xmm2
        &[0x66, 0x0f, 0xd8, 0xdc],             // psubusb xmm3, xmm4
        &[0x66, 0x44, 0x0f, 0xf5, 0x6b, 0x20], // pmaddwd xmm13, [rbx+32]
        &[0x66, 0x0f, 0xd1, 0xc1],             // psrlw xmm0, xmm1
        &[0x66, 0x0f, 0x63, 0xe5],             // packsswb xmm4, xmm5
        &[0x66, 0x0f, 0xf6, 0xf7],             // psadbw xmm6, xmm7
    ];
    for &case in cases {
        check_with(&with_hlt(case.to_vec()), sse_setup);
    }
    check_with(&with_hlt(cases.concat()), sse_setup);
}

#[test]
fn every_immediate_of_pshufd_palignr_and_sha1rnds4() {
    // One snippet per immediate: chained, the palignr counts past 31 would zero every register
    // and hide what the earlier ones did.
    for (p66, map, opcode) in [
        (true, None, 0x70),
        (true, Some(MAP_0F3A), 0x0f),
        (false, Some(MAP_0F3A), 0xcc),
    ] {
        for imm in 0..=255u8 {
            let code = [
                register_form(p66, map, opcode, 1, 2, Some(imm)),
                register_form(p66, map, opcode, 13, 9, Some(imm)),
            ]
            .concat();
            check_with(&with_hlt(code), sse_setup);
        }
    }
}

/// The destination of a shuffle can be what it reads: an insert after a rearrangement in place
/// must not take an element the rearrangement overwrote (`Gen::shuffle_bytes`).
#[test]
fn every_immediate_of_a_shuffle_in_place() {
    for (p66, map, opcode) in [
        (true, None, 0x70),           // pshufd
        (false, None, 0xc6),          // shufps
        (true, Some(MAP_0F3A), 0x0f), // palignr
    ] {
        for imm in 0..=255u8 {
            let code = [
                register_form(p66, map, opcode, 3, 3, Some(imm)),
                register_form(p66, map, opcode, 1, 2, Some(imm)),
            ]
            .concat();
            check_with(&with_hlt(code), sse_setup);
        }
    }
}

/// The three-operand form, whose destination can be the second source alone.
#[test]
fn every_immediate_of_vshufps_into_its_second_source() {
    for imm in 0..=255u8 {
        // vshufps xmm2, xmm1, xmm2, imm; hlt
        check_with(&[0xc5, 0xf0, 0xc6, 0xd2, imm, HLT], |harness| {
            sse_setup(harness);
            harness.cpu.cr4 |= CR4_OSXSAVE;
            harness.cpu.xcr0 = XCR0_SUPPORTED;
        });
    }
}

/// sha1rnds4 xmm0, [rbx], 1; sha1nexte xmm1, [rbx+16]; sha1msg1 xmm2, [rbx+32]
/// sha1msg2 xmm3, [rbx+48]; sha256rnds2 xmm4, [rbx+64]; sha256msg1 xmm9, [rbx+80]
/// sha256msg2 xmm10, [rbx+96]; pshufd xmm11, [rbx+112], 0x39; palignr xmm12, [rbx+128], 4
/// palignr xmm13, [rsi], 20; pshufd xmm14, [rsi+16], 0x1b; hlt
const MEMORY_FORMS: [u8; 70] = [
    0x0f, 0x3a, 0xcc, 0x03, 0x01, 0x0f, 0x38, 0xc8, 0x4b, 0x10, 0x0f, 0x38, 0xc9, 0x53, 0x20, 0x0f,
    0x38, 0xca, 0x5b, 0x30, 0x0f, 0x38, 0xcb, 0x63, 0x40, 0x44, 0x0f, 0x38, 0xcc, 0x4b, 0x50, 0x44,
    0x0f, 0x38, 0xcd, 0x53, 0x60, 0x66, 0x44, 0x0f, 0x70, 0x5b, 0x70, 0x39, 0x66, 0x44, 0x0f, 0x3a,
    0x0f, 0xa3, 0x80, 0x00, 0x00, 0x00, 0x04, 0x66, 0x44, 0x0f, 0x3a, 0x0f, 0x2e, 0x14, 0x66, 0x44,
    0x0f, 0x70, 0x76, 0x10, 0x1b, HLT,
];

#[test]
fn memory_operands_match_the_interpreter() {
    check_with(&MEMORY_FORMS, sse_setup);
    // pshufb xmm7, [rbx+144]; pshufb xmm15, [rsi+32]; hlt
    check_with(
        &[
            0x66, 0x0f, 0x38, 0x00, 0xbb, 0x90, 0x00, 0x00, 0x00, 0x66, 0x44, 0x0f, 0x38, 0x00,
            0x7e, 0x20, HLT,
        ],
        sse_setup,
    );
}

#[test]
fn misaligned_operands_and_the_sse_gate_fault_like_the_interpreter() {
    // sha256msg1 xmm3, [rbx+8]; hlt
    let misaligned_sha = [0x0f, 0x38, 0xcc, 0x5b, 0x08, HLT];
    check_stop_with(&misaligned_sha, sse_setup, fault(13, Some(0)));
    // pshufd xmm0, [rbx+4], 0; hlt
    check_stop_with(
        &[0x66, 0x0f, 0x70, 0x43, 0x04, 0x00, HLT],
        sse_setup,
        fault(13, Some(0)),
    );
    // sha256rnds2 xmm2, xmm1; hlt
    let rounds = [0x0f, 0x38, 0xcb, 0xd1, HLT];
    check_stop_with(
        &rounds,
        |harness| {
            sse_setup(harness);
            harness.cpu.cr0 |= CR0_TS;
        },
        fault(7, None),
    );
    // palignr xmm1, xmm2, 3; hlt
    check_stop_with(
        &[0x66, 0x0f, 0x3a, 0x0f, 0xca, 0x03, HLT],
        |harness| {
            sse_setup(harness);
            harness.cpu.cr4 &= !CR4_OSFXSR;
        },
        fault(6, None),
    );
}

#[test]
fn forms_the_lowering_must_not_claim() {
    // 66 sha256rnds2 is #UD; unprefixed 0f 3a 0f is the MMX palignr, which only the interpreter
    // implements.
    check_stop_with(
        &[0x66, 0x0f, 0x38, 0xcb, 0xd1, HLT],
        sse_setup,
        fault(6, None),
    );
    check_with(&[0x0f, 0x3a, 0x0f, 0xca, 0x03, HLT], sse_setup);
    // f2/f3 0f 70 are pshuflw/pshufhw, which only touch one half.
    check_with(
        &[
            0xf2, 0x0f, 0x70, 0xca, 0x1b, 0xf3, 0x0f, 0x70, 0xd3, 0x1b, HLT,
        ],
        sse_setup,
    );
    // A page-crossing operand cannot be aligned, so the last 16 bytes of a page are the edge.
    check_with(&[0x0f, 0x38, 0xcc, 0x1e, HLT], |harness| {
        // sha256msg1 xmm3, [rsi]
        sse_setup(harness);
        harness.cpu.gpr[RSI] = SCRATCH + 0x1000 - 16;
    });
}

/// What the JIT lowered of the snippet `result` ran: (instructions translated, instructions that
/// went through `helper_exec`).
#[cfg(all(
    feature = "jit",
    any(
        target_arch = "aarch64",
        target_arch = "x86_64",
        target_arch = "wasm32"
    )
))]
fn not_inlined(result: &Differential) -> u64 {
    let (jit, _) = result.jit.as_ref().expect("this host has a JIT");
    let stats = jit.cpu.jit.as_ref().unwrap().stats();
    stats.total - stats.inlined
}

#[test]
#[cfg(all(
    feature = "jit",
    any(
        target_arch = "aarch64",
        target_arch = "x86_64",
        target_arch = "wasm32"
    )
))]
fn every_form_is_lowered_without_the_interpreter() {
    let register_forms: Vec<u8> = FORMS
        .into_iter()
        .flat_map(|(p66, map, opcode, has_imm)| {
            register_form(p66, map, opcode, 3, 12, has_imm.then_some(0x93))
        })
        .collect();
    assert_eq!(
        not_inlined(&check_with(&with_hlt(register_forms), sse_setup)),
        1,
        "only hlt"
    );
    assert_eq!(
        not_inlined(&check_with(&MEMORY_FORMS, sse_setup)),
        1,
        "only hlt"
    );
}

/// Random states and message words through sha256rnds2, sha256msg1 and sha256msg2, with the
/// destination, the source and xmm0 the same register in every way, and a source in memory.
#[test]
fn sha256_on_random_words_matches_the_interpreter() {
    const REGISTERS: [(u8, u8); 7] = [(1, 2), (2, 1), (0, 3), (4, 0), (5, 5), (0, 0), (9, 14)];
    const MEMORY: u8 = 3;
    const RBX_MEMORY_MODRM: u8 = 3;
    const ROUNDS: u64 = 40;
    let mut code = Vec::new();
    for opcode in [0xcb, 0xcc, 0xcd] {
        for (reg, rm) in REGISTERS {
            code.extend(register_form(false, Some(MAP_0F38), opcode, reg, rm, None));
        }
        // xmm3, [rbx]
        code.extend([0x0f, MAP_0F38, opcode, MEMORY << 3 | RBX_MEMORY_MODRM]);
    }
    let code = with_hlt(code);
    for seed in 1..=ROUNDS {
        check_with(&code, |harness| {
            sse_setup(harness);
            let mut random = Rng(seed);
            for xmm in harness.cpu.xmm.iter_mut() {
                *xmm = (random.next() as u128) << 64 | random.next() as u128;
            }
        });
    }
}

/// The x86-64 generator keeps the last SHA-256 state in the frame while nothing writes its two
/// registers. Two ways into the same code, each with another state kept.
#[test]
fn sha256_rounds_count_on_no_state_another_path_kept() {
    // mov ecx, 9; 1: sha256rnds2 xmm1, xmm2; sha256rnds2 xmm2, xmm1; sub ecx, 1; jz 2f
    // test cl, 1; jnz 1b; sha256rnds2 xmm3, xmm4; test ecx, ecx; jnz 1b; 2: hlt
    const TWO_WAYS_BACK: &[u8] = &[
        0xb9, 0x09, 0x00, 0x00, 0x00, 0x0f, 0x38, 0xcb, 0xca, 0x0f, 0x38, 0xcb, 0xd1, 0x83, 0xe9,
        0x01, 0x74, 0x0d, 0xf6, 0xc1, 0x01, 0x75, 0xee, 0x0f, 0x38, 0xcb, 0xdc, 0x85, 0xc9, 0x75,
        0xe6, HLT,
    ];
    // mov ecx, 9; 1: test cl, 1; jz 2f; sha256rnds2 xmm3, xmm4; 2: sha256rnds2 xmm4, xmm3
    // sha256rnds2 xmm1, xmm2; sub ecx, 1; jnz 1b; hlt
    const SKIPPED: &[u8] = &[
        0xb9, 0x09, 0x00, 0x00, 0x00, 0xf6, 0xc1, 0x01, 0x74, 0x04, 0x0f, 0x38, 0xcb, 0xdc, 0x0f,
        0x38, 0xcb, 0xe3, 0x0f, 0x38, 0xcb, 0xca, 0x83, 0xe9, 0x01, 0x75, 0xea, HLT,
    ];
    for code in [TWO_WAYS_BACK, SKIPPED] {
        check_with(code, sse_setup);
    }
}

#[test]
fn sha256_block_loop_matches_the_interpreter() {
    // The SHA-256 compression loop of `uemulator-crypto` (Intel's SHA extensions white paper
    // shape): the schedule from sha256msg1 on memory, palignr and sha256msg2, then sixteen
    // groups of two sha256rnds2 around a pshufd.
    //     lea rcx, [rbx + 64]
    //     mov edx, 12
    // 2:  movdqa xmm3, [rcx - 64]
    //     sha256msg1 xmm3, [rcx - 48]
    //     movdqa xmm5, [rcx - 16]
    //     movdqa xmm10, xmm5
    //     palignr xmm10, [rcx - 32], 4
    //     paddd xmm3, xmm10
    //     sha256msg2 xmm3, xmm5
    //     movdqa [rcx], xmm3
    //     add rcx, 16
    //     dec edx
    //     jnz 2b
    //     mov rcx, rbx
    //     mov edx, 16
    // 3:  movdqa xmm0, [rcx]
    //     paddd xmm0, [rdi]
    //     sha256rnds2 xmm2, xmm1, xmm0
    //     pshufd xmm0, xmm0, 0x0e
    //     sha256rnds2 xmm1, xmm2, xmm0
    //     add rcx, 16
    //     add rdi, 16
    //     dec edx
    //     jnz 3b
    //     hlt
    let code = [
        0x48, 0x8d, 0x4b, 0x40, 0xba, 0x0c, 0x00, 0x00, 0x00, 0x66, 0x0f, 0x6f, 0x59, 0xc0, 0x0f,
        0x38, 0xcc, 0x59, 0xd0, 0x66, 0x0f, 0x6f, 0x69, 0xf0, 0x66, 0x44, 0x0f, 0x6f, 0xd5, 0x66,
        0x44, 0x0f, 0x3a, 0x0f, 0x51, 0xe0, 0x04, 0x66, 0x41, 0x0f, 0xfe, 0xda, 0x0f, 0x38, 0xcd,
        0xdd, 0x66, 0x0f, 0x7f, 0x19, 0x48, 0x83, 0xc1, 0x10, 0xff, 0xca, 0x75, 0xcf, 0x48, 0x89,
        0xd9, 0xba, 0x10, 0x00, 0x00, 0x00, 0x66, 0x0f, 0x6f, 0x01, 0x66, 0x0f, 0xfe, 0x07, 0x0f,
        0x38, 0xcb, 0xd1, 0x66, 0x0f, 0x70, 0xc0, 0x0e, 0x0f, 0x38, 0xcb, 0xca, 0x48, 0x83, 0xc1,
        0x10, 0x48, 0x83, 0xc7, 0x10, 0xff, 0xca, 0x75, 0xdf, HLT,
    ];
    let result = check_with(&code, sse_setup);
    assert_eq!(
        result.interpreter.cpu.gpr[2], 0,
        "both loops ran to the end"
    );
}

#[test]
fn sha1_steps_match_the_interpreter() {
    // SHA-1's four-round step as software writes it: sha1nexte folds E into the schedule, then
    // sha1rnds4 runs four rounds; sha1msg1/sha1msg2 extend the schedule in between.
    //     mov edx, 20
    // 2:  movdqa xmm1, xmm0
    //     sha1nexte xmm4, xmm6
    //     sha1rnds4 xmm0, xmm4, 2
    //     sha1msg1 xmm5, xmm6
    //     sha1msg2 xmm6, xmm7
    //     pxor xmm5, xmm7
    //     sha1nexte xmm1, [rbx]
    //     movdqa xmm4, xmm1
    //     sha1rnds4 xmm0, xmm1, 3
    //     add rbx, 16
    //     dec edx
    //     jnz 2b
    //     hlt
    let code = [
        0xba, 0x14, 0x00, 0x00, 0x00, 0x66, 0x0f, 0x6f, 0xc8, 0x0f, 0x38, 0xc8, 0xe6, 0x0f, 0x3a,
        0xcc, 0xc4, 0x02, 0x0f, 0x38, 0xc9, 0xee, 0x0f, 0x38, 0xca, 0xf7, 0x66, 0x0f, 0xef, 0xef,
        0x0f, 0x38, 0xc8, 0x0b, 0x66, 0x0f, 0x6f, 0xe1, 0x0f, 0x3a, 0xcc, 0xc1, 0x03, 0x48, 0x83,
        0xc3, 0x10, 0xff, 0xca, 0x75, 0xd2, HLT,
    ];
    let result = check_with(&code, sse_setup);
    assert_eq!(result.interpreter.cpu.gpr[2], 0, "the loop ran to the end");
}

/// sha256rnds2 xmm2, xmm1; pshufd xmm0, xmm0, 0x0e; sha256rnds2 xmm1, xmm2: four rounds, which
/// the aarch64 generator computes in the first instruction (`emit::Gen::sha256_rounds`).
const FIRST_ROUNDS: &[u8] = &[0x0f, 0x38, 0xcb, 0xd1];
const SCHEDULE_DOWN: &[u8] = &[0x66, 0x0f, 0x70, 0xc0, 0x0e];
const NEXT_ROUNDS: &[u8] = &[0x0f, 0x38, 0xcb, 0xca];

/// Instructions that leave xmm0, xmm1 and xmm2 alone, some through the interpreter (cpuid, the
/// page-crossing accesses) and enough of them to turn the vector cache over.
const BETWEEN_ROUNDS: [&[u8]; 14] = [
    &[0x90],                                           // nop
    &[0x66, 0x0f, 0x6f, 0xfe],                         // movdqa xmm7, xmm6
    &[0x66, 0x0f, 0x3a, 0x0f, 0xfd, 0x04],             // palignr xmm7, xmm5, 4
    &[0x66, 0x0f, 0xfe, 0xe7],                         // paddd xmm4, xmm7
    &[0x0f, 0x38, 0xcc, 0xdc],                         // sha256msg1 xmm3, xmm4
    &[0xf3, 0x0f, 0x6f, 0x2e],                         // movdqu xmm5, [rsi]
    &[0xf3, 0x0f, 0x6f, 0xae, 0xfa, 0x0f, 0x00, 0x00], // movdqu xmm5, [rsi + 4090]
    &[0xf3, 0x0f, 0x7f, 0xa6, 0xfa, 0x0f, 0x00, 0x00], // movdqu [rsi + 4090], xmm4
    &[0x0f, 0xa2],                                     // cpuid
    &[0x0f, 0x10, 0xfa],                               // movups xmm7, xmm2
    &[0x66, 0x45, 0x0f, 0x6f, 0xc1],                   // movdqa xmm8, xmm9
    &[0x66, 0x45, 0x0f, 0xfe, 0xda],                   // paddd xmm11, xmm10
    &[0x66, 0x45, 0x0f, 0xfe, 0xec],                   // paddd xmm13, xmm12
    &[0x66, 0x45, 0x0f, 0xfe, 0xfe],                   // paddd xmm15, xmm14
];

/// Instructions that read or write xmm1 or xmm2, the state, or name them in a field.
const STATE_USERS: [&[u8]; 8] = [
    &[0x66, 0x0f, 0xfe, 0xcd],       // paddd xmm1, xmm5
    &[0x66, 0x0f, 0x6f, 0xfa],       // movdqa xmm7, xmm2
    &[0xf3, 0x0f, 0x7f, 0x0e],       // movdqu [rsi], xmm1
    &[0xc5, 0xe9, 0xfe, 0xd9],       // vpaddd xmm3, xmm2, xmm1
    &[0xc5, 0xfc, 0x77],             // vzeroall
    &[0x66, 0x0f, 0x7e, 0xc8],       // movd eax, xmm1
    &[0x74, 0x03, 0x0f, 0x28, 0xf9], // jz 1f; movaps xmm7, xmm1; 1:
    &[0xeb, 0x00],                   // jmp 1f; 1:
];

/// Instructions after which the four rounds are no longer what the second sha256rnds2 computes,
/// or that the generator does not look past.
const ROUNDS_BREAKERS: [&[u8]; 14] = [
    &[0x66, 0x0f, 0x70, 0xc0, 0x4e], // pshufd xmm0, xmm0, 0x4e
    &[0x66, 0x0f, 0x70, 0xc0, 0x1b], // pshufd xmm0, xmm0, 0x1b
    &[0x66, 0x0f, 0x70, 0xc4, 0x0e], // pshufd xmm0, xmm4, 0x0e
    &[0x66, 0x0f, 0xfe, 0xc4],       // paddd xmm0, xmm4
    &[0x66, 0x0f, 0x6f, 0xc4],       // movdqa xmm0, xmm4
    &[0x66, 0x0f, 0x6f, 0xcd],       // movdqa xmm1, xmm5
    &[0x66, 0x0f, 0x7f, 0xea],       // movdqa xmm2, xmm5 (0f 7f)
    &[0xf3, 0x0f, 0x10, 0x16],       // movss xmm2, [rsi]
    &[0x0f, 0x38, 0xcc, 0xcb],       // sha256msg1 xmm1, xmm3
    &[0x0f, 0x12, 0xd4],             // movhlps xmm2, xmm4
    &[0x66, 0x0f, 0x6e, 0xc8],       // movd xmm1, eax
    &[0x0f, 0x38, 0xcb, 0xcb],       // sha256rnds2 xmm1, xmm3
    &[0x0f, 0x5a, 0xf7],             // cvtps2pd xmm6, xmm7
    &[0xa9, 0x01, 0x00, 0x00, 0x00, 0x74, 0x03, 0x0f, 0x10, 0xfa], // test eax, 1; jz 1f; movups; 1:
];

#[test]
fn four_rounds_in_two_halves_match_the_interpreter() {
    const SEQUENCES: u32 = 400;
    let mut state = 0x2545_f491_4f6c_dd1du64;
    let mut random = |bound: usize| {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        (state >> 32) as usize % bound
    };
    for _ in 0..SEQUENCES {
        let mut code = Vec::new();
        for _ in 0..1 + random(3) {
            code.extend(FIRST_ROUNDS);
            let gap = random(8);
            let schedule_at = random(gap + 1);
            for position in 0..=gap {
                if position == schedule_at {
                    code.extend(SCHEDULE_DOWN);
                }
                code.extend(BETWEEN_ROUNDS[random(BETWEEN_ROUNDS.len())]);
                if random(16) == 0 {
                    code.extend(ROUNDS_BREAKERS[random(ROUNDS_BREAKERS.len())]);
                }
            }
            code.extend(NEXT_ROUNDS);
            // The aarch64 generator keeps the state in the host's order until something else
            // uses it or the next four rounds go on from it.
            for _ in 0..random(4) {
                code.extend(BETWEEN_ROUNDS[random(BETWEEN_ROUNDS.len())]);
            }
            if random(4) == 0 {
                code.extend(STATE_USERS[random(STATE_USERS.len())]);
            }
        }
        check_with(&with_hlt(code), |harness| {
            sse_setup(harness);
            // For the VEX ones of `STATE_USERS`.
            harness.cpu.cr4 |= CR4_OSXSAVE;
            harness.cpu.xcr0 = XCR0_SUPPORTED;
        });
    }
}

#[test]
fn only_the_next_two_rounds_of_the_same_state_are_computed_ahead() {
    // Each breaker before and after the pshufd, both halves then finished; and the scratch lane
    // says whether the generator computed ahead.
    let ahead = |result: &Differential| match &result.jit {
        Some((jit, _)) => jit.cpu.sha256_next_rounds != 0,
        None => false,
    };
    let four_rounds = cfg!(all(
        feature = "jit",
        target_arch = "aarch64",
        target_feature = "sha2"
    ));
    let plain = [FIRST_ROUNDS, SCHEDULE_DOWN, NEXT_ROUNDS].concat();
    assert_eq!(ahead(&check_with(&with_hlt(plain), sse_setup)), four_rounds);
    for between in BETWEEN_ROUNDS {
        let code = [FIRST_ROUNDS, between, SCHEDULE_DOWN, between, NEXT_ROUNDS].concat();
        assert_eq!(
            ahead(&check_with(&with_hlt(code), sse_setup)),
            four_rounds,
            "{between:x?}"
        );
    }
    for breaker in ROUNDS_BREAKERS {
        for code in [
            [FIRST_ROUNDS, breaker, SCHEDULE_DOWN, NEXT_ROUNDS].concat(),
            [FIRST_ROUNDS, SCHEDULE_DOWN, breaker, NEXT_ROUNDS].concat(),
        ] {
            assert!(
                !ahead(&check_with(&with_hlt(code), sse_setup)),
                "{breaker:x?}"
            );
        }
    }
    // Only the low two dwords the pshufd selects matter.
    const ALSO_DOWN: &[u8] = ROUNDS_BREAKERS[0];
    const REVERSED: &[u8] = ROUNDS_BREAKERS[1];
    let code = [FIRST_ROUNDS, ALSO_DOWN, NEXT_ROUNDS].concat();
    assert_eq!(ahead(&check_with(&with_hlt(code), sse_setup)), four_rounds);
    // The wrong pshufd, none, and the state registers the wrong way round.
    for code in [
        [FIRST_ROUNDS, REVERSED, NEXT_ROUNDS].concat(),
        [FIRST_ROUNDS, NEXT_ROUNDS].concat(),
        [FIRST_ROUNDS, SCHEDULE_DOWN, FIRST_ROUNDS].concat(),
    ] {
        assert!(!ahead(&check_with(&with_hlt(code), sse_setup)));
    }
}

/// `sha256rnds2 xmm(cdgh), xmm(abef)`.
fn rounds(cdgh: u8, abef: u8) -> Vec<u8> {
    register_form(false, Some(MAP_0F38), 0xcb, cdgh, abef, None)
}

/// Four rounds on the state in two registers, in the shape whose second half is computed ahead.
fn four_rounds(cdgh: u8, abef: u8) -> Vec<u8> {
    [
        rounds(cdgh, abef),
        SCHEDULE_DOWN.to_vec(),
        rounds(abef, cdgh),
    ]
    .concat()
}

#[test]
fn rounds_on_other_registers_do_not_go_on_from_a_kept_state() {
    // sha256rnds2 xmm3, [rsi]; sha256rnds2 xmm1, [rsi]
    const FROM_MEMORY: &[u8] = &[0x0f, 0x38, 0xcb, 0x1e];
    const STATE_FROM_MEMORY: &[u8] = &[0x0f, 0x38, 0xcb, 0x0e];
    let first = four_rounds(1, 2);
    let mut followers = vec![FROM_MEMORY.to_vec(), STATE_FROM_MEMORY.to_vec()];
    // Every pair, with the state's registers in both orders, one of them, one register twice,
    // and xmm0, alone and as the start of four rounds that are computed ahead themselves.
    for cdgh in 0..6 {
        for abef in 0..6 {
            followers.push(rounds(cdgh, abef));
            followers.push(four_rounds(cdgh, abef));
        }
    }
    followers.push(four_rounds(9, 10));
    for follower in &followers {
        // Alone, and then going on from the first state again.
        check_with(&with_hlt([&first[..], follower].concat()), sse_setup);
        check_with(
            &with_hlt([&first[..], follower, &first, follower].concat()),
            sse_setup,
        );
        // Between the halves, where the state is the one after the second already.
        let halved = [FIRST_ROUNDS, SCHEDULE_DOWN, follower, NEXT_ROUNDS, follower].concat();
        check_with(&with_hlt(halved), sse_setup);
    }
}

#[test]
fn a_fault_between_rounds_on_two_states_has_both_in_cpu() {
    // movdqa xmm7, [rsi + 1] is misaligned.
    const FAULT: &[u8] = &[0x66, 0x0f, 0x6f, 0x7e, 0x01];
    // test eax, 1; jnz 1f; ud2; 1: leaves by the side or goes on, by rax.
    const SIDE_EXIT: &[u8] = &[0xa9, 0x01, 0x00, 0x00, 0x00, 0x75, 0x02, 0x0f, 0x0b];
    let steps: [&[u8]; 8] = [
        &rounds(1, 2),
        SCHEDULE_DOWN,
        &rounds(2, 1),
        &rounds(3, 4),
        SCHEDULE_DOWN,
        &rounds(4, 3),
        &rounds(1, 2),
        &rounds(3, 4),
    ];
    for at in 0..=steps.len() {
        let with = |inserted: &[u8]| {
            let (before, after) = steps.split_at(at);
            with_hlt([&before.concat(), inserted, &after.concat()].concat())
        };
        check_stop_with(&with(FAULT), sse_setup, fault(13, Some(0)));
        for rax in [0, 1] {
            crate::testkit::assert_jit_matches_interpreter(&with(SIDE_EXIT), |harness| {
                sse_setup(harness);
                harness.cpu.gpr[0] = rax;
            });
        }
    }
}

#[test]
fn rounds_on_several_states_match_the_interpreter() {
    const SEQUENCES: u64 = 600;
    const STATES: [(u8, u8); 5] = [(1, 2), (2, 1), (3, 4), (5, 5), (6, 0)];
    // sha256msg1 xmm3, xmm4; sha256msg2 xmm5, xmm6; sha256msg1 xmm1, xmm6;
    // movdqa xmm3, xmm2; movdqa xmm1, xmm4; paddd xmm0, xmm5; movdqu xmm4, [rsi + 4090]
    const BETWEEN_STATES: [&[u8]; 7] = [
        &[0x0f, 0x38, 0xcc, 0xdc],
        &[0x0f, 0x38, 0xcd, 0xee],
        &[0x0f, 0x38, 0xcc, 0xce],
        &[0x66, 0x0f, 0x6f, 0xda],
        &[0x66, 0x0f, 0x6f, 0xcc],
        &[0x66, 0x0f, 0xfe, 0xc5],
        &[0xf3, 0x0f, 0x6f, 0xa6, 0xfa, 0x0f, 0x00, 0x00],
    ];
    for seed in 1..=SEQUENCES {
        let mut rng = super::diff_tests::Rng(seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1);
        let mut code = Vec::new();
        for _ in 0..2 + rng.below(6) {
            let (cdgh, abef) = *rng.pick(&STATES);
            code.extend(rounds(cdgh, abef));
            if rng.below(8) == 0 {
                code.extend(*rng.pick(&BETWEEN_STATES));
            }
            code.extend(SCHEDULE_DOWN);
            if rng.below(8) == 0 {
                code.extend(*rng.pick(&BETWEEN_STATES));
            }
            if rng.below(8) != 0 {
                code.extend(rounds(abef, cdgh));
            }
            if rng.below(3) == 0 {
                code.extend(*rng.pick(&BETWEEN_STATES));
            }
        }
        check_with(&with_hlt(code), sse_setup);
    }
}

/// Instructions that read or write every vector register in `Cpu` and name none of them.
#[test]
fn a_kept_state_is_in_cpu_for_instructions_on_every_register() {
    const FXSAVE: &[u8] = &[0x0f, 0xae, 0x06]; // fxsave [rsi]
    const FXRSTOR: &[u8] = &[0x0f, 0xae, 0x0e]; // fxrstor [rsi]
    // xor edx, edx; mov eax, 7; xsave [rsi] or xrstor [rsi]
    const XSAVE: &[u8] = &[0x31, 0xd2, 0xb8, 7, 0, 0, 0, 0x0f, 0xae, 0x26];
    const XRSTOR: &[u8] = &[0x31, 0xd2, 0xb8, 7, 0, 0, 0, 0x0f, 0xae, 0x2e];
    let (first, second) = (four_rounds(1, 2), four_rounds(3, 4));
    for (save, restore) in [(FXSAVE, FXRSTOR), (XSAVE, XRSTOR)] {
        for between in [&first, &second] {
            let whole = [&first[..], save, between, restore, &first].concat();
            let halved = [
                &first[..],
                save,
                FIRST_ROUNDS,
                SCHEDULE_DOWN,
                restore,
                NEXT_ROUNDS,
                between,
            ];
            for code in [whole, halved.concat()] {
                check_with(&with_hlt(code), |harness| {
                    sse_setup(harness);
                    harness.cpu.cr4 |= CR4_OSXSAVE;
                    harness.cpu.xcr0 = XCR0_SUPPORTED;
                    // xsave leaves the header's reserved bytes, which xrstor wants zero.
                    let header = harness.cpu.gpr[RSI] + 512;
                    harness.write(header, &[0; 64]);
                });
            }
        }
    }
}

/// A pair of sha256rnds2 that leaves the state in the host's order (`Sha256State`), then rounds
/// on other registers: they must not start from the kept state.
#[test]
fn sha256_rounds_on_other_registers_after_a_pair_match_the_interpreter() {
    // sha256rnds2 xmm1, xmm2; pshufd xmm0, xmm0, 0x0e; sha256rnds2 xmm2, xmm1
    const PAIR: &[u8] = &[
        0x0f, 0x38, 0xcb, 0xca, 0x66, 0x0f, 0x70, 0xc0, 0x0e, 0x0f, 0x38, 0xcb, 0xd1,
    ];
    let after: &[(&str, &[u8])] = &[
        ("sha256rnds2 xmm3, xmm4", &[0x0f, 0x38, 0xcb, 0xdc]),
        ("sha256rnds2 xmm3, [rsi]", &[0x0f, 0x38, 0xcb, 0x1e]),
        (
            "a second pair on xmm3 and xmm4",
            &[
                0x0f, 0x38, 0xcb, 0xdc, 0x66, 0x0f, 0x70, 0xc0, 0x0e, 0x0f, 0x38, 0xcb, 0xe3,
            ],
        ),
    ];
    let mut wrong = Vec::new();
    for (name, code) in after {
        // mov esi, SCRATCH; mov eax, [rsi]: with the page in the TLB the memory form is inline
        const LOAD_THE_PAGE: &[u8] = &[0xbe, 0x00, 0x00, 0x40, 0x00, 0x8b, 0x06];
        let program = [LOAD_THE_PAGE, PAIR, code, &[HLT]].concat();
        let result = run_both(&program, sse_setup);
        let Some((jit, stop)) = result.jit else {
            return;
        };
        assert_eq!(stop, result.interpreter_stop);
        if jit.snapshot() != result.interpreter.snapshot() {
            wrong.push(name);
        }
    }
    assert!(wrong.is_empty(), "differs from the interpreter: {wrong:?}");
}

/// A device operand always misses the probe, and the interpreter then reads the clock: the
/// instructions before this one count (as in
/// `hpet_counter_read_after_other_instructions_sees_the_same_tick`).
#[test]
fn a_device_operand_is_read_at_the_right_time() {
    const HPET_TICK_NS: usize = 70;
    const NOP: u8 = 0x90;
    // Each with xmm0, [rbx + 0xf0]. The WebAssembly backend has its own code for pshufd with SIMD
    // and runs the sha instruction in `helper_whole_vector`.
    const PSHUFD: &[u8] = &[0x66, 0x0f, 0x70, 0x83, 0xf0, 0, 0, 0, 0xe4];
    const SHA256MSG1: &[u8] = &[0x0f, 0x38, 0xcc, 0x83, 0xf0, 0, 0, 0];
    for instruction in [PSHUFD, SHA256MSG1] {
        for nops in (0..HPET_TICK_NS * 2).step_by(HPET_TICK_NS / 10) {
            // mov ebx, 0xfed00000; mov dword ptr [rbx + 0x10], 1 (start the counter)
            let mut code = vec![0xbb, 0x00, 0x00, 0xd0, 0xfe, 0xc7, 0x43, 0x10, 1, 0, 0, 0];
            code.extend(core::iter::repeat_n(NOP, nops));
            code.extend(instruction);
            code.push(HLT);
            assert_jit_matches_interpreter(&code, sse_setup);
        }
    }
}
