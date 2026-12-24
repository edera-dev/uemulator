//! AVX and AVX2 (VEX-encoded) instructions the JIT lowers inline (`helpers::evex_form`, which
//! hands VEX to `vex_form`): whole-vector moves, integer logic, arithmetic and compares, and
//! vpmovmskb; plus the EVEX broadcasts from a general register and kmov of every width, which
//! share the machinery; and the legacy psrlq/psllq/psrldq/pslldq by an immediate and movq
//! xmm/m64, xmm, the hottest SSE integer forms left in a Fedora live boot. The register
//! fillings, the TLB warm-up and the comparison are `diff_evex`'s. The assembly is the string in
//! each table entry (`hack/asm.sh`).

use super::diff_evex::{CR4_OSFXSR, CR4_OSXSAVE, run_table, setup, warmed};
use super::diff_tests::*;
use crate::testkit::Harness;

#[test]
fn vex_whole_vector_moves_match_the_interpreter() {
    run_table(MOVES);
}

#[test]
fn vex_integer_logic_arithmetic_and_compares_match_the_interpreter() {
    run_table(ALU);
}

#[test]
fn vpmovmskb_matches_the_interpreter() {
    run_table(MOVE_MASKS);
}

#[test]
fn broadcasts_from_general_registers_match_the_interpreter() {
    run_table(BROADCASTS);
}

#[test]
fn kmov_of_every_width_matches_the_interpreter() {
    run_table(KMOVS);
}

#[test]
fn quadword_and_byte_shifts_and_movq_stores_match_the_interpreter() {
    run_table(SHIFTS_AND_MOVQ);
}

const SHIFTS_AND_MOVQ: &[(&str, &[u8])] = &[
    ("psrlq xmm1, 0", &[0x66, 0x0f, 0x73, 0xd1, 0x00, 0xf4]),
    ("psrlq xmm1, 1", &[0x66, 0x0f, 0x73, 0xd1, 0x01, 0xf4]),
    ("psrlq xmm1, 7", &[0x66, 0x0f, 0x73, 0xd1, 0x07, 0xf4]),
    ("psrlq xmm1, 63", &[0x66, 0x0f, 0x73, 0xd1, 0x3f, 0xf4]),
    ("psrlq xmm1, 64", &[0x66, 0x0f, 0x73, 0xd1, 0x40, 0xf4]),
    ("psrlq xmm1, 200", &[0x66, 0x0f, 0x73, 0xd1, 0xc8, 0xf4]),
    ("psllq xmm9, 1", &[0x66, 0x41, 0x0f, 0x73, 0xf1, 0x01, 0xf4]),
    (
        "psllq xmm9, 33",
        &[0x66, 0x41, 0x0f, 0x73, 0xf1, 0x21, 0xf4],
    ),
    (
        "psllq xmm9, 63",
        &[0x66, 0x41, 0x0f, 0x73, 0xf1, 0x3f, 0xf4],
    ),
    (
        "psllq xmm9, 64",
        &[0x66, 0x41, 0x0f, 0x73, 0xf1, 0x40, 0xf4],
    ),
    ("psrldq xmm2, 0", &[0x66, 0x0f, 0x73, 0xda, 0x00, 0xf4]),
    ("psrldq xmm2, 1", &[0x66, 0x0f, 0x73, 0xda, 0x01, 0xf4]),
    ("psrldq xmm2, 8", &[0x66, 0x0f, 0x73, 0xda, 0x08, 0xf4]),
    ("psrldq xmm2, 15", &[0x66, 0x0f, 0x73, 0xda, 0x0f, 0xf4]),
    ("psrldq xmm2, 16", &[0x66, 0x0f, 0x73, 0xda, 0x10, 0xf4]),
    ("psrldq xmm2, 255", &[0x66, 0x0f, 0x73, 0xda, 0xff, 0xf4]),
    (
        "pslldq xmm15, 1",
        &[0x66, 0x41, 0x0f, 0x73, 0xff, 0x01, 0xf4],
    ),
    (
        "pslldq xmm15, 15",
        &[0x66, 0x41, 0x0f, 0x73, 0xff, 0x0f, 0xf4],
    ),
    (
        "pslldq xmm15, 16",
        &[0x66, 0x41, 0x0f, 0x73, 0xff, 0x10, 0xf4],
    ),
    ("pslldq xmm0, 9", &[0x66, 0x0f, 0x73, 0xf8, 0x09, 0xf4]),
    // the MMX forms (no 66) are other instructions, left to the interpreter
    ("psrlq mm1, 3", &[0x0f, 0x73, 0xd1, 0x03, 0xf4]),
    ("movq [rbx], xmm3", &[0x66, 0x0f, 0xd6, 0x1b, 0xf4]),
    (
        "movq [rbx+7], xmm10",
        &[0x66, 0x44, 0x0f, 0xd6, 0x53, 0x07, 0xf4],
    ),
    (
        "movq [rbx+rcx*8+0x41], xmm0",
        &[0x66, 0x0f, 0xd6, 0x44, 0xcb, 0x41, 0xf4],
    ),
    // the register form: xmm4 gets xmm5's low quadword and a clear high one
    ("movq xmm4, xmm5 (d6)", &[0x66, 0x0f, 0xd6, 0xec, 0xf4]),
    (
        "movq xmm12, xmm12 (d6)",
        &[0x66, 0x45, 0x0f, 0xd6, 0xe4, 0xf4],
    ),
];

const MOVES: &[(&str, &[u8])] = &[
    ("vmovdqu ymm1, [rbx]", &[0xc5, 0xfe, 0x6f, 0x0b, 0xf4]),
    (
        "vmovdqu [rbx+32], ymm2",
        &[0xc5, 0xfe, 0x7f, 0x53, 0x20, 0xf4],
    ),
    (
        "vmovdqu xmm3, [rbx+1]",
        &[0xc5, 0xfa, 0x6f, 0x5b, 0x01, 0xf4],
    ),
    (
        "vmovdqu [rbx+7], xmm4",
        &[0xc5, 0xfa, 0x7f, 0x63, 0x07, 0xf4],
    ),
    ("vmovdqa ymm4, [rbx]", &[0xc5, 0xfd, 0x6f, 0x23, 0xf4]),
    (
        "vmovdqa [rbx+32], ymm5",
        &[0xc5, 0xfd, 0x7f, 0x6b, 0x20, 0xf4],
    ),
    (
        "vmovdqa xmm6, [rbx+16]",
        &[0xc5, 0xf9, 0x6f, 0x73, 0x10, 0xf4],
    ),
    (
        "vmovups ymm7, [rbx+3]",
        &[0xc5, 0xfc, 0x10, 0x7b, 0x03, 0xf4],
    ),
    (
        "vmovaps ymm8, [rbx+64]",
        &[0xc5, 0x7c, 0x28, 0x43, 0x40, 0xf4],
    ),
    (
        "vmovupd [rbx+5], xmm9",
        &[0xc5, 0x79, 0x11, 0x4b, 0x05, 0xf4],
    ),
    (
        "vmovaps [rbx+96], ymm10",
        &[0xc5, 0x7c, 0x29, 0x53, 0x60, 0xf4],
    ),
    (
        "vmovapd xmm10, xmm11",
        &[0xc4, 0x41, 0x79, 0x28, 0xd3, 0xf4],
    ),
    (
        "vmovdqu ymm12, ymm13",
        &[0xc4, 0x41, 0x7e, 0x6f, 0xe5, 0xf4],
    ),
    (
        "vmovdqa ymm14, ymm15",
        &[0xc4, 0x41, 0x7d, 0x6f, 0xf7, 0xf4],
    ),
    // the store forms between registers: the destination is r/m
    ("vmovdqu ymm2, ymm3 (7f)", &[0xc5, 0xfe, 0x7f, 0xda, 0xf4]),
    ("vmovups xmm1, xmm2 (11)", &[0xc5, 0xf8, 0x11, 0xd1, 0xf4]),
    (
        "vmovdqu ymm0, [rbx+rcx*4+0x40]",
        &[0xc5, 0xfe, 0x6f, 0x44, 0x8b, 0x40, 0xf4],
    ),
    (
        "vmovdqu ymm1, [rbx+0x7f]",
        &[0xc5, 0xfe, 0x6f, 0x4b, 0x7f, 0xf4],
    ),
    // vmovss/vmovsd (F3/F2 0f 10) are not whole-vector moves
    ("vmovss xmm1, [rbx]", &[0xc5, 0xfa, 0x10, 0x0b, 0xf4]),
];

const ALU: &[(&str, &[u8])] = &[
    ("vpxor ymm1, ymm2, ymm3", &[0xc5, 0xed, 0xef, 0xcb, 0xf4]),
    ("vpxor ymm0, ymm0, ymm0", &[0xc5, 0xfd, 0xef, 0xc0, 0xf4]),
    (
        "vpxor xmm9, xmm10, xmm11",
        &[0xc4, 0x41, 0x29, 0xef, 0xcb, 0xf4],
    ),
    ("vpand xmm1, xmm2, [rbx]", &[0xc5, 0xe9, 0xdb, 0x0b, 0xf4]),
    (
        "vpandn ymm4, ymm5, [rbx+33]",
        &[0xc5, 0xd5, 0xdf, 0x63, 0x21, 0xf4],
    ),
    ("vpandn ymm4, ymm4, ymm5", &[0xc5, 0xdd, 0xdf, 0xe5, 0xf4]),
    ("vpor ymm6, ymm7, ymm8", &[0xc5, 0xbd, 0xeb, 0xf7, 0xf4]),
    (
        "vpor ymm15, ymm14, [rbx+64]",
        &[0xc5, 0x0d, 0xeb, 0x7b, 0x40, 0xf4],
    ),
    (
        "vpcmpeqb ymm1, ymm2, [rbx]",
        &[0xc5, 0xed, 0x74, 0x0b, 0xf4],
    ),
    ("vpcmpeqb ymm1, ymm1, ymm2", &[0xc5, 0xf5, 0x74, 0xca, 0xf4]),
    ("vpcmpeqb ymm2, ymm1, ymm2", &[0xc5, 0xf5, 0x74, 0xd2, 0xf4]),
    ("vpcmpeqb xmm5, xmm5, xmm5", &[0xc5, 0xd1, 0x74, 0xed, 0xf4]),
    ("vpcmpeqw xmm3, xmm4, xmm5", &[0xc5, 0xd9, 0x75, 0xdd, 0xf4]),
    (
        "vpcmpeqw ymm3, ymm4, [rbx+2]",
        &[0xc5, 0xdd, 0x75, 0x5b, 0x02, 0xf4],
    ),
    (
        "vpcmpeqd ymm9, ymm10, [rbx+7]",
        &[0xc5, 0x2d, 0x76, 0x4b, 0x07, 0xf4],
    ),
    (
        "vpcmpeqd xmm9, xmm10, xmm11",
        &[0xc4, 0x41, 0x29, 0x76, 0xcb, 0xf4],
    ),
    ("vpminub ymm1, ymm2, ymm3", &[0xc5, 0xed, 0xda, 0xcb, 0xf4]),
    (
        "vpminub xmm1, xmm1, [rbx+9]",
        &[0xc5, 0xf1, 0xda, 0x4b, 0x09, 0xf4],
    ),
    ("vpmaxub ymm4, ymm5, [rbx]", &[0xc5, 0xd5, 0xde, 0x23, 0xf4]),
    ("vpaddb ymm1, ymm2, ymm3", &[0xc5, 0xed, 0xfc, 0xcb, 0xf4]),
    ("vpaddw xmm1, xmm2, [rbx]", &[0xc5, 0xe9, 0xfd, 0x0b, 0xf4]),
    ("vpaddd ymm1, ymm2, ymm3", &[0xc5, 0xed, 0xfe, 0xcb, 0xf4]),
    (
        "vpaddq ymm1, ymm2, [rbx+32]",
        &[0xc5, 0xed, 0xd4, 0x4b, 0x20, 0xf4],
    ),
    ("vpsubb ymm4, ymm5, ymm6", &[0xc5, 0xd5, 0xf8, 0xe6, 0xf4]),
    ("vpsubw xmm4, xmm5, xmm6", &[0xc5, 0xd1, 0xf9, 0xe6, 0xf4]),
    ("vpsubd ymm4, ymm5, [rbx]", &[0xc5, 0xd5, 0xfa, 0x23, 0xf4]),
    ("vpsubq ymm4, ymm5, ymm6", &[0xc5, 0xd5, 0xfb, 0xe6, 0xf4]),
];

const MOVE_MASKS: &[(&str, &[u8])] = &[
    ("vpmovmskb eax, ymm1", &[0xc5, 0xfd, 0xd7, 0xc1, 0xf4]),
    ("vpmovmskb r9d, xmm2", &[0xc5, 0x79, 0xd7, 0xca, 0xf4]),
    (
        "vpmovmskb ecx, ymm15",
        &[0xc4, 0xc1, 0x7d, 0xd7, 0xcf, 0xf4],
    ),
    ("vpmovmskb r15d, ymm0", &[0xc5, 0x7d, 0xd7, 0xf8, 0xf4]),
];

const BROADCASTS: &[(&str, &[u8])] = &[
    (
        "vpbroadcastb zmm1, eax",
        &[0x62, 0xf2, 0x7d, 0x48, 0x7a, 0xc8, 0xf4],
    ),
    // EVEX.X set: r/m 16 names eax all the same
    (
        "vpbroadcastb zmm1, eax (EVEX.X)",
        &[0x62, 0xb2, 0x7d, 0x48, 0x7a, 0xc8, 0xf4],
    ),
    (
        "vpbroadcastb ymm17 {k1}, ecx",
        &[0x62, 0xe2, 0x7d, 0x29, 0x7a, 0xc9, 0xf4],
    ),
    (
        "vpbroadcastb xmm2 {k2} {z}, r9d",
        &[0x62, 0xd2, 0x7d, 0x8a, 0x7a, 0xd1, 0xf4],
    ),
    // r/m 4 is esp's low byte, never ah
    (
        "vpbroadcastb zmm6, esp",
        &[0x62, 0xf2, 0x7d, 0x48, 0x7a, 0xf4, 0xf4],
    ),
    (
        "vpbroadcastb zmm30 {k7}, r15d",
        &[0x62, 0x42, 0x7d, 0x4f, 0x7a, 0xf7, 0xf4],
    ),
    (
        "vpbroadcastw zmm3 {k3}, esi",
        &[0x62, 0xf2, 0x7d, 0x4b, 0x7b, 0xde, 0xf4],
    ),
    (
        "vpbroadcastw ymm3, edi",
        &[0x62, 0xf2, 0x7d, 0x28, 0x7b, 0xdf, 0xf4],
    ),
    (
        "vpbroadcastd ymm4, edx",
        &[0x62, 0xf2, 0x7d, 0x28, 0x7c, 0xe2, 0xf4],
    ),
    (
        "vpbroadcastd zmm4 {k4} {z}, eax",
        &[0x62, 0xf2, 0x7d, 0xcc, 0x7c, 0xe0, 0xf4],
    ),
    (
        "vpbroadcastq zmm5 {k1} {z}, r10",
        &[0x62, 0xd2, 0xfd, 0xc9, 0x7c, 0xea, 0xf4],
    ),
    (
        "vpbroadcastq xmm21 {k5}, rbx",
        &[0x62, 0xe2, 0xfd, 0x0d, 0x7c, 0xeb, 0xf4],
    ),
    (
        "vpbroadcastq zmm5, rax",
        &[0x62, 0xf2, 0xfd, 0x48, 0x7c, 0xe8, 0xf4],
    ),
];

const KMOVS: &[(&str, &[u8])] = &[
    ("kmovb eax, k1", &[0xc5, 0xf9, 0x93, 0xc1, 0xf4]),
    ("kmovb k2, ecx", &[0xc5, 0xf9, 0x92, 0xd1, 0xf4]),
    ("kmovw r9d, k3", &[0xc5, 0x78, 0x93, 0xcb, 0xf4]),
    ("kmovw k4, r10d", &[0xc4, 0xc1, 0x78, 0x92, 0xe2, 0xf4]),
    ("kmovb k5, r15d", &[0xc4, 0xc1, 0x79, 0x92, 0xef, 0xf4]),
    ("kmovd k6, esp", &[0xc5, 0xfb, 0x92, 0xf4, 0xf4]),
    // r/m 4 is esp's low byte, never ah
    ("kmovb k1, esp", &[0xc5, 0xf9, 0x92, 0xcc, 0xf4]),
];

/// Encodings the classifier must refuse, which the interpreter raises #UD for: vvvv other than
/// 1111 on a move, vpmovmskb, a broadcast or a kmov, a memory operand where only a register is
/// allowed, the W bit where it selects nothing, VEX.L1 on a kmov, and kmov with F3.
const UNDEFINED: &[(&str, &[u8])] = &[
    (
        "vmovdqu ymm1, [rbx] (vvvv=1)",
        &[0xc5, 0xf6, 0x6f, 0x0b, 0xf4],
    ),
    (
        "vpmovmskb eax, ymm1 (vvvv=1)",
        &[0xc5, 0xf5, 0xd7, 0xc1, 0xf4],
    ),
    (
        "vpbroadcastb zmm1, eax (W1)",
        &[0x62, 0xf2, 0xfd, 0x48, 0x7a, 0xc8, 0xf4],
    ),
    ("kmov k1, eax (F3)", &[0xc5, 0xfa, 0x92, 0xc8, 0xf4]),
    ("kmovw k1, eax (W1)", &[0xc4, 0xe1, 0xf8, 0x92, 0xc8, 0xf4]),
    ("kmovb eax, k1 (W1)", &[0xc4, 0xe1, 0xf9, 0x93, 0xc1, 0xf4]),
    ("kmovd k1, eax (L1)", &[0xc5, 0xff, 0x92, 0xc8, 0xf4]),
    ("kmovd k1, eax (vvvv=1)", &[0xc5, 0xf3, 0x92, 0xc8, 0xf4]),
    (
        "vpbroadcastw zmm1, eax (W1)",
        &[0x62, 0xf2, 0xfd, 0x48, 0x7b, 0xc8, 0xf4],
    ),
    (
        "vpbroadcastb zmm1, eax (vvvv=1)",
        &[0x62, 0xf2, 0x75, 0x48, 0x7a, 0xc8, 0xf4],
    ),
    (
        "vpbroadcastb zmm1, [rbx]",
        &[0x62, 0xf2, 0x7d, 0x48, 0x7a, 0x0b, 0xf4],
    ),
    ("vpmovmskb ecx, [rbx]", &[0xc5, 0xfd, 0xd7, 0x0b, 0xf4]),
    (
        "vmovaps ymm1, [rbx] (vvvv=1)",
        &[0xc5, 0xf4, 0x28, 0x0b, 0xf4],
    ),
];

#[test]
fn undefined_encodings_raise_ud_alike() {
    const UD: u8 = 6;
    for (name, code) in UNDEFINED {
        eprintln!("case `{name}`");
        check_stop_with(&warmed(code), |harness| setup(harness, 1), fault(UD, None));
    }
}

/// vmovdqu ymm1, [rbx+0x3d]
const LOAD_32: &[u8] = &[0xc5, 0xfe, 0x6f, 0x4b, 0x3d, 0xf4];
/// vmovdqu [rbx+0x3d], ymm2
const STORE_32: &[u8] = &[0xc5, 0xfe, 0x7f, 0x53, 0x3d, 0xf4];
/// vpcmpeqb ymm1, ymm2, [rbx+0x3d]
const COMPARE_32: &[u8] = &[0xc5, 0xed, 0x74, 0x4b, 0x3d, 0xf4];
/// vmovdqu xmm1, [rbx+0x3d]
const LOAD_16: &[u8] = &[0xc5, 0xfa, 0x6f, 0x4b, 0x3d, 0xf4];
/// movq [rbx+0x3d], xmm1
const MOVQ_STORE: &[u8] = &[0x66, 0x0f, 0xd6, 0x4b, 0x3d, 0xf4];

/// Memory operands the inline path hands to the interpreter: a page crossing at every offset
/// around the end of a page.
#[test]
fn vex_memory_operands_at_the_end_of_a_page_match() {
    const PAGE: u64 = 4096;
    for code in [LOAD_32, STORE_32, COMPARE_32, LOAD_16, MOVQ_STORE] {
        let code = &warmed(code);
        for back in [0u64, 1, 7, 8, 9, 15, 16, 17, 31, 32, 33, 0x3d + 31] {
            check_with(code, |harness| {
                setup(harness, 2);
                // rbx + 0x3d is the operand: put it `back` bytes before the end of a page
                let end = (harness.cpu.gpr[3] & !(PAGE - 1)) + 2 * PAGE;
                harness.cpu.gpr[3] = end - back - 0x3d;
            });
        }
    }
}

#[test]
fn unmapped_vex_memory_operands_fault_alike() {
    const UNMAPPED: u64 = 0x1_0000_0000;
    for (code, error_code) in [
        (LOAD_32, 0),
        (STORE_32, 2),
        (COMPARE_32, 0),
        (LOAD_16, 0),
        (MOVQ_STORE, 2),
    ] {
        check_stop_with(
            code,
            |harness| {
                setup(harness, 0);
                harness.cpu.gpr[3] = UNMAPPED - 0x3d;
            },
            fault(14, Some(error_code)),
        );
    }
}

/// vmovdqa needs the operand aligned to the vector length: 32 bytes for ymm, so a 16-byte
/// aligned operand is #GP(0) too.
#[test]
fn misaligned_vmovdqa_faults_alike() {
    const GP: u8 = 13;
    // vmovdqa ymm4, [rbx+16] | vmovdqa [rbx+16], ymm4 | vmovdqa xmm6, [rbx+8]
    for code in [
        &[0xc5, 0xfd, 0x6f, 0x63, 0x10, 0xf4][..],
        &[0xc5, 0xfd, 0x7f, 0x63, 0x10, 0xf4],
        &[0xc5, 0xf9, 0x6f, 0x73, 0x08, 0xf4],
    ] {
        check_stop_with(
            &warmed(code),
            |harness| setup(harness, 0),
            fault(GP, Some(0)),
        );
    }
}

/// A machine's RAM starts a page of the host (`GuestRam::zeroed`), where a test of the host address
/// for an operand's alignment would go unnoticed: `Gen::require_alignment` in `emit_wasm.rs`.
const RAM_PAGE_OFFSETS: [usize; 4] = [0, 8, 16, 32];

#[test]
fn misaligned_vmovdqa_faults_wherever_the_ram_is() {
    const GP: u8 = 13;
    // vmovdqa ymm4, [rbx+16] | vmovdqa xmm6, [rbx+8] | vmovdqa64 zmm4, [rbx+32], whose
    // displacement is not a multiple of 64 and so takes four bytes
    for code in [
        &[0xc5, 0xfd, 0x6f, 0x63, 0x10, 0xf4][..],
        &[0xc5, 0xf9, 0x6f, 0x73, 0x08, 0xf4],
        &[
            0x62, 0xf1, 0xfd, 0x48, 0x6f, 0xa3, 0x20, 0x00, 0x00, 0x00, 0xf4,
        ],
    ] {
        for offset in RAM_PAGE_OFFSETS {
            check_stop_with(
                &warmed(code),
                |harness| {
                    setup(harness, 0);
                    harness.place_ram_at_page_offset(offset);
                },
                fault(GP, Some(0)),
            );
        }
    }
}

/// `setup` with numbers that every float form computes in generated code, singles or doubles.
fn setup_ordinary_floats(harness: &mut Harness) {
    /// Precision exceptions masked and their flag already set.
    const MXCSR_PRECISION_STICKY: u32 = 0x1fa0;
    /// 1.5 as a single, about 0.12 as a double.
    const ORDINARY: u32 = 0x3fc0_0000;
    const DWORDS: u64 = 64;
    setup(harness, 0);
    let ordinary = ORDINARY as u128 * 0x0000_0001_0000_0001_0000_0001_0000_0001;
    harness.cpu.xmm = [ordinary; 16];
    harness.cpu.ymm_hi = [ordinary; 16];
    harness.cpu.mxcsr = MXCSR_PRECISION_STICKY;
    let address = harness.cpu.gpr[3];
    for dword in 0..DWORDS {
        harness.write(address + 4 * dword, &ORDINARY.to_le_bytes());
    }
}

/// A legacy operand of 16 bytes must be aligned, a scalar's or a VEX one need not be.
#[test]
fn misaligned_float_and_crypto_operands_match_wherever_the_ram_is() {
    const GP: u8 = 13;
    // addps xmm0, [rbx+8]; divpd xmm1, [rbx+8]; sqrtps xmm1, [rbx+4]; cmpps xmm0, [rbx+8], 1;
    // aesenc xmm0, [rbx+8]; pclmulqdq xmm0, [rbx+8], 1
    for code in [
        &[0x0f, 0x58, 0x43, 0x08, 0xf4][..],
        &[0x66, 0x0f, 0x5e, 0x4b, 0x08, 0xf4],
        &[0x0f, 0x51, 0x4b, 0x04, 0xf4],
        &[0x0f, 0xc2, 0x43, 0x08, 0x01, 0xf4],
        &[0x66, 0x0f, 0x38, 0xdc, 0x43, 0x08, 0xf4],
        &[0x66, 0x0f, 0x3a, 0x44, 0x43, 0x08, 0x01, 0xf4],
    ] {
        for offset in RAM_PAGE_OFFSETS {
            check_stop_with(
                &warmed(code),
                |harness| {
                    setup_ordinary_floats(harness);
                    harness.place_ram_at_page_offset(offset);
                },
                fault(GP, Some(0)),
            );
        }
    }
    // addsd xmm1, [rbx+4]; vfmadd213ps ymm0, ymm1, [rbx+8]; vaesenc ymm0, ymm1, [rbx+8]
    for code in [
        &[0xf2, 0x0f, 0x58, 0x4b, 0x04, 0xf4][..],
        &[0xc4, 0xe2, 0x75, 0xa8, 0x43, 0x08, 0xf4],
        &[0xc4, 0xe2, 0x75, 0xdc, 0x43, 0x08, 0xf4],
    ] {
        for offset in RAM_PAGE_OFFSETS {
            check_with(&warmed(code), |harness| {
                setup_ordinary_floats(harness);
                harness.place_ram_at_page_offset(offset);
            });
        }
    }
}

#[test]
fn unmapped_float_and_crypto_operands_fault_alike() {
    const PF: u8 = 14;
    const UNMAPPED: u64 = 0x1_0000_0000;
    // addps xmm0, [rsi]; addsd xmm1, [rsi]; vfmadd213ps ymm0, ymm1, [rsi]; aesenc xmm0, [rsi];
    // pclmulqdq xmm0, [rsi], 1
    for code in [
        &[0x0f, 0x58, 0x06, 0xf4][..],
        &[0xf2, 0x0f, 0x58, 0x0e, 0xf4],
        &[0xc4, 0xe2, 0x75, 0xa8, 0x06, 0xf4],
        &[0x66, 0x0f, 0x38, 0xdc, 0x06, 0xf4],
        &[0x66, 0x0f, 0x3a, 0x44, 0x06, 0x01, 0xf4],
    ] {
        check_stop_with(
            &warmed(code),
            |harness| {
                setup_ordinary_floats(harness);
                harness.cpu.gpr[6] = UNMAPPED;
            },
            fault(PF, Some(0)),
        );
    }
}

#[cfg(all(
    feature = "jit",
    any(
        target_arch = "aarch64",
        target_arch = "x86_64",
        target_arch = "wasm32"
    )
))]
#[test]
fn aligned_vector_operands_stay_in_generated_code_wherever_the_ram_is() {
    use super::helpers::SLOW_ACCESSES;
    use crate::testkit::RDX;
    const ITERATIONS: u64 = 1000;
    const FIRST_TOUCHES: u64 = 8;
    // vmovdqa ymm4, [rbx+32]; vmovdqa [rbx+32], ymm4; vmovdqa xmm6, [rbx+16];
    // vmovdqa64 zmm5, [rbx+64]; vmovdqa ymm3, [rip+34] (byte 64 of the code); dec edx; jnz to the
    // start; hlt, padded for what the RIP-relative operand reads
    let mut code = vec![
        0xc5, 0xfd, 0x6f, 0x63, 0x20, 0xc5, 0xfd, 0x7f, 0x63, 0x20, 0xc5, 0xf9, 0x6f, 0x73, 0x10,
        0x62, 0xf1, 0xfd, 0x48, 0x6f, 0x6b, 0x01, 0xc5, 0xfd, 0x6f, 0x1d, 0x22, 0x00, 0x00, 0x00,
        0xff, 0xca, 0x75, 0xde, 0xf4,
    ];
    code.resize(96, 0);
    for offset in RAM_PAGE_OFFSETS {
        let mut harness = Harness::new(&code);
        setup(&mut harness, 0);
        harness.place_ram_at_page_offset(offset);
        harness.cpu.gpr[RDX] = ITERATIONS;
        if !harness.enable_jit() {
            return;
        }
        SLOW_ACCESSES.set(0);
        harness.run_to_halt();
        let in_rust = SLOW_ACCESSES.get();
        assert!(
            in_rust <= FIRST_TOUCHES,
            "RAM {offset} bytes into a page: {in_rust} accesses and instructions left \
             generated code in {ITERATIONS} iterations"
        );
    }
}

const UD: u8 = 6;
const NM: u8 = 7;
const CR0_EM_BIT: u64 = 1 << 2;
const CR0_TS_BIT: u64 = 1 << 3;

/// The VEX gate is `Cpu::vex_gate`: #UD without CR4.OSXSAVE or XCR0's AVX state, #NM under CR0.TS,
/// and neither the AVX-512 state nor CR0.EM matters.
#[test]
fn the_avx_state_gate_raises_ud_and_nm() {
    for code in [MOVES[0].1, ALU[8].1, MOVE_MASKS[0].1] {
        check_stop_with(
            code,
            |harness| {
                setup(harness, 0);
                harness.cpu.cr4 &= !CR4_OSXSAVE;
            },
            fault(UD, None),
        );
        check_stop_with(
            code,
            |harness| {
                setup(harness, 0);
                harness.cpu.xcr0 &= !crate::cpu::xsave::XCR0_AVX;
            },
            fault(UD, None),
        );
        check_stop_with(
            code,
            |harness| {
                setup(harness, 0);
                harness.cpu.cr0 |= CR0_TS_BIT;
            },
            fault(NM, None),
        );
        check_with(code, |harness| {
            setup(harness, 0);
            harness.cpu.xcr0 &= !crate::cpu::xsave::XCR0_AVX512;
            harness.cpu.cr0 |= CR0_EM_BIT;
            harness.cpu.cr4 &= !CR4_OSFXSR;
        });
    }
}

/// The legacy forms are behind `Cpu::sse`'s gate: #UD under CR0.EM or without CR4.OSFXSR, #NM
/// under CR0.TS; the AVX state does not matter.
#[test]
fn the_sse_gate_of_the_shifts_and_movq_raises_ud_and_nm() {
    for code in [SHIFTS_AND_MOVQ[12].1, SHIFTS_AND_MOVQ[21].1] {
        check_stop_with(
            code,
            |harness| {
                setup(harness, 0);
                harness.cpu.cr0 |= CR0_EM_BIT;
            },
            fault(UD, None),
        );
        check_stop_with(
            code,
            |harness| {
                setup(harness, 0);
                harness.cpu.cr4 &= !CR4_OSFXSR;
            },
            fault(UD, None),
        );
        check_stop_with(
            code,
            |harness| {
                setup(harness, 0);
                harness.cpu.cr0 |= CR0_TS_BIT;
            },
            fault(NM, None),
        );
        check_with(code, |harness| {
            setup(harness, 0);
            harness.cpu.cr4 &= !CR4_OSXSAVE;
        });
    }
}

/// pxor xmm1, xmm2 (legacy SSE)
const LEGACY: &[u8] = &[0x66, 0x0f, 0xef, 0xca];
/// vpxor ymm1, ymm2, ymm3 (VEX)
const VEX: &[u8] = &[0xc5, 0xed, 0xef, 0xcb];
/// vpxord zmm1, zmm2, zmm3 (EVEX)
const EVEX: &[u8] = &[0x62, 0xf1, 0x6d, 0x48, 0xef, 0xcb];
/// kmovd eax, k1 (VEX, behind the AVX-512 gate)
const KMOV: &[u8] = &[0xc5, 0xfb, 0x93, 0xc1];

/// Each gate is checked once per block, at the first instruction that needs it: one that passed
/// must not stand in for another that checks other bits. Every order of a legacy SSE, a VEX, an
/// EVEX and a VEX opmask instruction in one block, under each state that fails some of them.
#[test]
fn the_sse_avx_and_avx512_gates_of_one_block_stay_apart() {
    let instructions = [LEGACY, VEX, EVEX, KMOV];
    let states: [&dyn Fn(&mut Harness); 4] = [
        &|harness| harness.cpu.cr0 |= CR0_EM_BIT,
        &|harness| harness.cpu.cr4 &= !CR4_OSFXSR,
        &|harness| harness.cpu.xcr0 &= !crate::cpu::xsave::XCR0_AVX512,
        &|harness| harness.cpu.cr4 &= !CR4_OSXSAVE,
    ];
    for first in 0..instructions.len() {
        for second in 0..instructions.len() {
            if first == second {
                continue;
            }
            let code = [instructions[first], instructions[second], &[0xf4]].concat();
            for state in states {
                let result = run_checked(&code, |harness| {
                    setup(harness, 1);
                    state(harness);
                });
                assert!(
                    matches!(
                        result.interpreter_stop,
                        crate::testkit::Stop::Halted | crate::testkit::Stop::Fault { .. }
                    ),
                    "{:?}",
                    result.interpreter_stop
                );
            }
        }
    }
}

/// The diff corpus cannot tell a fast path that is never taken from one that is (the fallback
/// agrees with the interpreter by construction), so count what reaches the interpreter: after
/// `WARM_TLB` none of these may, on any backend, masked forms included.
#[test]
#[cfg(feature = "jit")]
fn the_lowered_forms_run_without_the_interpreter() {
    use crate::testkit::Stop;
    const REPEATS: usize = 3;
    let instructions: &[&[u8]] = &[
        // vmovdqu ymm1, [rbx] | vmovdqu [rbx+32], ymm2 | vpcmpeqb ymm1, ymm2, [rbx]
        &[0xc5, 0xfe, 0x6f, 0x0b],
        &[0xc5, 0xfe, 0x7f, 0x53, 0x20],
        &[0xc5, 0xed, 0x74, 0x0b],
        // vpxor ymm1, ymm2, ymm3 | vpmovmskb eax, ymm1 | vmovdqa xmm6, [rbx+16]
        &[0xc5, 0xed, 0xef, 0xcb],
        &[0xc5, 0xfd, 0xd7, 0xc1],
        &[0xc5, 0xf9, 0x6f, 0x73, 0x10],
        // vpbroadcastb ymm17 {k1}, ecx | vpbroadcastq zmm5 {k1} {z}, r10
        &[0x62, 0xe2, 0x7d, 0x29, 0x7a, 0xc9],
        &[0x62, 0xd2, 0xfd, 0xc9, 0x7c, 0xea],
        // kmovd k6, esp | kmovb eax, k1
        &[0xc5, 0xfb, 0x92, 0xf4],
        &[0xc5, 0xf9, 0x93, 0xc1],
        // psrldq xmm2, 8 | psllq xmm9, 33 | movq [rbx+7], xmm10 | movq xmm4, xmm5
        &[0x66, 0x0f, 0x73, 0xda, 0x08],
        &[0x66, 0x41, 0x0f, 0x73, 0xf1, 0x21],
        &[0x66, 0x44, 0x0f, 0xd6, 0x53, 0x07],
        &[0x66, 0x0f, 0xd6, 0xec],
        // vmovdqu8 zmm1{k1}, [rbx] | vmovdqu16 ymm2{k2}, [rbx] | vpaddb ymm4{k1}{z}, ymm5, [rbx+32]
        &[0x62, 0xf1, 0x7f, 0x49, 0x6f, 0x0b],
        &[0x62, 0xf1, 0xff, 0x2a, 0x6f, 0x13],
        &[0x62, 0xf1, 0x55, 0xa9, 0xfc, 0x63, 0x01],
    ];
    for instruction in instructions {
        let code = warmed(&[instruction.repeat(REPEATS), vec![0xf4]].concat());
        let mut harness = Harness::new(&code);
        if !harness.enable_jit() {
            return;
        }
        setup(&mut harness, 1);
        harness.cpu.helper_histogram = Some(Default::default());
        assert_eq!(harness.run(1000), Stop::Halted);
        let key = crate::cpu::decode::decode(instruction)
            .unwrap()
            .histogram_key();
        let interpreted = harness.cpu.helper_histogram.as_ref().unwrap().get(&key);
        assert_eq!(interpreted, None, "{instruction:x?}");
    }
}
