//! Every flag producer followed by every way of consuming flags, on boundary operands. The
//! JIT keeps flags lazily (and, for a `jcc` right after an inlined ALU op, in host flags), so
//! each consumer reads them by a different route: a direct host condition, `helper_cond`, a
//! materialised eflags (`pushf`, `lahf`, `setcc`, `cmovcc`), or as a carry-in (`adc`, `sbb`,
//! `rcl`, `inc`, `dec`).
//!
//! Producers the JIT lowers inline get the full consumer set, because a following `jcc` tests
//! host flags directly and each of the 16 conditions maps differently. The rest go through
//! `helper_exec` and the interpreter's flag code, so a smaller consumer set suffices.

use super::diff_tests::{
    HOT_RAM, check_hot_with, difference_in, run_serialized, seed_registers_and_memory,
};
use crate::testkit::*;

/// `(rax, rbx, rcx)` start values, most informative first: zero, carry and signed overflow at
/// every width, the shift-count edges (0, 63, 64) and a nibble carry.
const OPERANDS: [(u64, u64, u64); 11] = [
    (0, 0, 0),
    (u64::MAX, 1, 64),
    (i64::MAX as u64, 1, 63),
    (1 << 63, 1, 31),
    (0x8000_0000, 0x8000_0000, 32),
    (0xff, 0x01, 8),
    (0x80, 0x80, 0xff),
    (0x0f, 0x01, 5),
    (1, 1, 1),
    (0x7fff_ffff, 1, 4),
    (0xdead_beef_cafe_f00d, 0x1234_5678_9abc_def0, 13),
];
const FULL_OPERANDS: usize = 6;
const LIGHT_OPERANDS: usize = 6;
/// `jcc` conditions the light set tries: be (0x6) and l (0xc).
const LIGHT_JCC: [usize; 2] = [0x6, 0xc];
/// The first five of `FLAG_MODIFYING_CONSUMERS`: adc, sbb, inc, dec, rcl.
const LIGHT_MODIFIERS: usize = 5;

/// Runs `producer` followed by each consumer for the first `operand_count` operand triples and
/// compares the engines.
fn run_matrix(producer: &[u8], consumers: Vec<&[u8]>, operand_count: usize) {
    let mut snippets: Vec<Vec<u8>> = consumers
        .iter()
        .map(|consumer| [producer, consumer, &[HLT]].concat())
        .collect();
    // The producer alone: its own flags must survive a block exit unchanged.
    snippets.push([producer, &[HLT]].concat());
    for &(rax, rbx, rcx) in &OPERANDS[..operand_count] {
        for (index, code) in snippets.iter().enumerate() {
            let result = run_serialized(code, |harness| {
                seed_registers_and_memory(harness);
                harness.cpu.gpr[RAX] = rax;
                harness.cpu.gpr[RBX] = rbx;
                harness.cpu.gpr[RCX] = rcx;
            });
            let context = format!(
                "producer {producer:02x?} consumer #{index} rax={rax:#x} rbx={rbx:#x} rcx={rcx:#x}"
            );
            assert_eq!(
                result.interpreter_stop,
                Stop::Halted,
                "{context}: {}",
                result.interpreter.cpu.dump_regs()
            );
            if let Some(difference) = difference_in(&result, HOT_RAM) {
                panic!("{context}: {difference}");
            }
        }
    }
}

fn run_full_matrix(producer: &[u8]) {
    let consumers = JCC_CONSUMERS
        .iter()
        .map(|bytes| &bytes[..])
        .chain(std::iter::once(&PROBE_ALL[..]))
        .chain(FLAG_MODIFYING_CONSUMERS.iter().map(|(_, bytes)| *bytes))
        .collect();
    run_matrix(producer, consumers, FULL_OPERANDS);
}

fn run_light_matrix(producer: &[u8]) {
    let consumers = LIGHT_JCC
        .iter()
        .map(|&condition| &JCC_CONSUMERS[condition][..])
        .chain(std::iter::once(&PROBE_ALL[..]))
        .chain(
            FLAG_MODIFYING_CONSUMERS
                .iter()
                .take(LIGHT_MODIFIERS)
                .map(|(_, bytes)| *bytes),
        )
        .collect();
    run_matrix(producer, consumers, LIGHT_OPERANDS);
}

macro_rules! full_matrix_tests {
    ($($name:ident => $bytes:expr,)*) => {
        $(#[test]
        fn $name() {
            run_full_matrix(&$bytes);
        })*
    };
}

macro_rules! light_matrix_tests {
    ($($name:ident => $bytes:expr,)*) => {
        $(#[test]
        fn $name() {
            run_light_matrix(&$bytes);
        })*
    };
}

// j<cc> 1f; mov dword ptr [rdi + 0x100], 0; jmp 2f; 1: mov dword ptr [rdi + 0x100], 1; 2:
// for <cc> in o, no, b, ae, e, ne, be, a, s, ns, p, np, l, ge, le, g (condition codes 0..=15)
const JCC_CONSUMERS: [[u8; 24]; 16] = [
    [
        0x70, 0x0c, 0xc7, 0x87, 0x00, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0xeb, 0x0a, 0xc7,
        0x87, 0x00, 0x01, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00,
    ],
    [
        0x71, 0x0c, 0xc7, 0x87, 0x00, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0xeb, 0x0a, 0xc7,
        0x87, 0x00, 0x01, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00,
    ],
    [
        0x72, 0x0c, 0xc7, 0x87, 0x00, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0xeb, 0x0a, 0xc7,
        0x87, 0x00, 0x01, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00,
    ],
    [
        0x73, 0x0c, 0xc7, 0x87, 0x00, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0xeb, 0x0a, 0xc7,
        0x87, 0x00, 0x01, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00,
    ],
    [
        0x74, 0x0c, 0xc7, 0x87, 0x00, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0xeb, 0x0a, 0xc7,
        0x87, 0x00, 0x01, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00,
    ],
    [
        0x75, 0x0c, 0xc7, 0x87, 0x00, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0xeb, 0x0a, 0xc7,
        0x87, 0x00, 0x01, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00,
    ],
    [
        0x76, 0x0c, 0xc7, 0x87, 0x00, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0xeb, 0x0a, 0xc7,
        0x87, 0x00, 0x01, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00,
    ],
    [
        0x77, 0x0c, 0xc7, 0x87, 0x00, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0xeb, 0x0a, 0xc7,
        0x87, 0x00, 0x01, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00,
    ],
    [
        0x78, 0x0c, 0xc7, 0x87, 0x00, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0xeb, 0x0a, 0xc7,
        0x87, 0x00, 0x01, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00,
    ],
    [
        0x79, 0x0c, 0xc7, 0x87, 0x00, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0xeb, 0x0a, 0xc7,
        0x87, 0x00, 0x01, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00,
    ],
    [
        0x7a, 0x0c, 0xc7, 0x87, 0x00, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0xeb, 0x0a, 0xc7,
        0x87, 0x00, 0x01, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00,
    ],
    [
        0x7b, 0x0c, 0xc7, 0x87, 0x00, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0xeb, 0x0a, 0xc7,
        0x87, 0x00, 0x01, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00,
    ],
    [
        0x7c, 0x0c, 0xc7, 0x87, 0x00, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0xeb, 0x0a, 0xc7,
        0x87, 0x00, 0x01, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00,
    ],
    [
        0x7d, 0x0c, 0xc7, 0x87, 0x00, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0xeb, 0x0a, 0xc7,
        0x87, 0x00, 0x01, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00,
    ],
    [
        0x7e, 0x0c, 0xc7, 0x87, 0x00, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0xeb, 0x0a, 0xc7,
        0x87, 0x00, 0x01, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00,
    ],
    [
        0x7f, 0x0c, 0xc7, 0x87, 0x00, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0xeb, 0x0a, 0xc7,
        0x87, 0x00, 0x01, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00,
    ],
];

// pushfq; pop r8; lahf; then for every condition code <cc>: set<cc> byte ptr [rdi + 0x200 + cc];
// mov r11d, 0; cmov<cc> r11, r10; mov qword ptr [rdi + 0x300 + 8 * cc], r11
// None of these write flags, so every condition is evaluated against the producer's flags.
const PROBE_ALL: [u8; 388] = [
    0x9c, 0x41, 0x58, 0x9f, 0x0f, 0x90, 0x87, 0x00, 0x02, 0x00, 0x00, 0x0f, 0x91, 0x87, 0x01, 0x02,
    0x00, 0x00, 0x0f, 0x92, 0x87, 0x02, 0x02, 0x00, 0x00, 0x0f, 0x93, 0x87, 0x03, 0x02, 0x00, 0x00,
    0x0f, 0x94, 0x87, 0x04, 0x02, 0x00, 0x00, 0x0f, 0x95, 0x87, 0x05, 0x02, 0x00, 0x00, 0x0f, 0x96,
    0x87, 0x06, 0x02, 0x00, 0x00, 0x0f, 0x97, 0x87, 0x07, 0x02, 0x00, 0x00, 0x0f, 0x98, 0x87, 0x08,
    0x02, 0x00, 0x00, 0x0f, 0x99, 0x87, 0x09, 0x02, 0x00, 0x00, 0x0f, 0x9a, 0x87, 0x0a, 0x02, 0x00,
    0x00, 0x0f, 0x9b, 0x87, 0x0b, 0x02, 0x00, 0x00, 0x0f, 0x9c, 0x87, 0x0c, 0x02, 0x00, 0x00, 0x0f,
    0x9d, 0x87, 0x0d, 0x02, 0x00, 0x00, 0x0f, 0x9e, 0x87, 0x0e, 0x02, 0x00, 0x00, 0x0f, 0x9f, 0x87,
    0x0f, 0x02, 0x00, 0x00, 0x41, 0xbb, 0x00, 0x00, 0x00, 0x00, 0x4d, 0x0f, 0x40, 0xda, 0x4c, 0x89,
    0x9f, 0x00, 0x03, 0x00, 0x00, 0x41, 0xbb, 0x00, 0x00, 0x00, 0x00, 0x4d, 0x0f, 0x41, 0xda, 0x4c,
    0x89, 0x9f, 0x08, 0x03, 0x00, 0x00, 0x41, 0xbb, 0x00, 0x00, 0x00, 0x00, 0x4d, 0x0f, 0x42, 0xda,
    0x4c, 0x89, 0x9f, 0x10, 0x03, 0x00, 0x00, 0x41, 0xbb, 0x00, 0x00, 0x00, 0x00, 0x4d, 0x0f, 0x43,
    0xda, 0x4c, 0x89, 0x9f, 0x18, 0x03, 0x00, 0x00, 0x41, 0xbb, 0x00, 0x00, 0x00, 0x00, 0x4d, 0x0f,
    0x44, 0xda, 0x4c, 0x89, 0x9f, 0x20, 0x03, 0x00, 0x00, 0x41, 0xbb, 0x00, 0x00, 0x00, 0x00, 0x4d,
    0x0f, 0x45, 0xda, 0x4c, 0x89, 0x9f, 0x28, 0x03, 0x00, 0x00, 0x41, 0xbb, 0x00, 0x00, 0x00, 0x00,
    0x4d, 0x0f, 0x46, 0xda, 0x4c, 0x89, 0x9f, 0x30, 0x03, 0x00, 0x00, 0x41, 0xbb, 0x00, 0x00, 0x00,
    0x00, 0x4d, 0x0f, 0x47, 0xda, 0x4c, 0x89, 0x9f, 0x38, 0x03, 0x00, 0x00, 0x41, 0xbb, 0x00, 0x00,
    0x00, 0x00, 0x4d, 0x0f, 0x48, 0xda, 0x4c, 0x89, 0x9f, 0x40, 0x03, 0x00, 0x00, 0x41, 0xbb, 0x00,
    0x00, 0x00, 0x00, 0x4d, 0x0f, 0x49, 0xda, 0x4c, 0x89, 0x9f, 0x48, 0x03, 0x00, 0x00, 0x41, 0xbb,
    0x00, 0x00, 0x00, 0x00, 0x4d, 0x0f, 0x4a, 0xda, 0x4c, 0x89, 0x9f, 0x50, 0x03, 0x00, 0x00, 0x41,
    0xbb, 0x00, 0x00, 0x00, 0x00, 0x4d, 0x0f, 0x4b, 0xda, 0x4c, 0x89, 0x9f, 0x58, 0x03, 0x00, 0x00,
    0x41, 0xbb, 0x00, 0x00, 0x00, 0x00, 0x4d, 0x0f, 0x4c, 0xda, 0x4c, 0x89, 0x9f, 0x60, 0x03, 0x00,
    0x00, 0x41, 0xbb, 0x00, 0x00, 0x00, 0x00, 0x4d, 0x0f, 0x4d, 0xda, 0x4c, 0x89, 0x9f, 0x68, 0x03,
    0x00, 0x00, 0x41, 0xbb, 0x00, 0x00, 0x00, 0x00, 0x4d, 0x0f, 0x4e, 0xda, 0x4c, 0x89, 0x9f, 0x70,
    0x03, 0x00, 0x00, 0x41, 0xbb, 0x00, 0x00, 0x00, 0x00, 0x4d, 0x0f, 0x4f, 0xda, 0x4c, 0x89, 0x9f,
    0x78, 0x03, 0x00, 0x00,
];

/// Consumers that read the producer's flags and then change them (carry-in, partial updates).
const FLAG_MODIFYING_CONSUMERS: &[(&str, &[u8])] = &[
    ("adc rcx, rdx", &[0x48, 0x11, 0xd1]),
    ("sbb rcx, rdx", &[0x48, 0x19, 0xd1]),
    ("inc rcx", &[0x48, 0xff, 0xc1]),
    ("dec rcx", &[0x48, 0xff, 0xc9]),
    ("rcl rcx, 1", &[0x48, 0xd1, 0xd1]),
    ("adc cl, 1", &[0x80, 0xd1, 0x01]),
    ("rcr rcx, 1", &[0x48, 0xd1, 0xd9]),
    ("cmc; pushfq; pop r8", &[0xf5, 0x9c, 0x41, 0x58]),
    ("sbb ecx, ecx", &[0x19, 0xc9]),
    (
        "adc rcx, 0; pushfq; pop r8",
        &[0x48, 0x83, 0xd1, 0x00, 0x9c, 0x41, 0x58],
    ),
    (
        "inc rcx; pushfq; pop r8",
        &[0x48, 0xff, 0xc1, 0x9c, 0x41, 0x58],
    ),
    ("dec ecx; pushfq; pop r8", &[0xff, 0xc9, 0x9c, 0x41, 0x58]),
    (
        "neg rcx; pushfq; pop r8",
        &[0x48, 0xf7, 0xd9, 0x9c, 0x41, 0x58],
    ),
    (
        "cmp rcx, rdx; pushfq; pop r8",
        &[0x48, 0x39, 0xd1, 0x9c, 0x41, 0x58],
    ),
];

full_matrix_tests! {
    // The bit tests leave the guest flags in the host NZCV (`Gen::load_live_flags_from_eflags`),
    // so every condition after them is tested in place.
    // bt rax, rbx
    p_bt_rr => [0x48, 0x0f, 0xa3, 0xd8],
    // bts rax, rbx
    p_bts_rr => [0x48, 0x0f, 0xab, 0xd8],
    // btr rax, rbx
    p_btr_rr => [0x48, 0x0f, 0xb3, 0xd8],
    // btc rax, rbx
    p_btc_rr => [0x48, 0x0f, 0xbb, 0xd8],
    // bt eax, 5
    p_bt_imm => [0x0f, 0xba, 0xe0, 0x05],
    // bt qword ptr [rdi], 5
    p_bt_mem_imm => [0x48, 0x0f, 0xba, 0x27, 0x05],
    // bts dword ptr [rdi], 31
    p_bts_mem_imm => [0x0f, 0xba, 0x2f, 0x1f],
    // add rax, rbx
    p_add_rr64 => [0x48, 0x01, 0xd8],
    // sub rax, rbx
    p_sub_rr64 => [0x48, 0x29, 0xd8],
    // and rax, rbx
    p_and_rr64 => [0x48, 0x21, 0xd8],
    // or rax, rbx
    p_or_rr64 => [0x48, 0x09, 0xd8],
    // xor rax, rbx
    p_xor_rr64 => [0x48, 0x31, 0xd8],
    // cmp rax, rbx
    p_cmp_rr64 => [0x48, 0x39, 0xd8],
    // test rax, rbx
    p_test_rr64 => [0x48, 0x85, 0xd8],
    // add eax, ebx
    p_add_rr32 => [0x01, 0xd8],
    // sub eax, ebx
    p_sub_rr32 => [0x29, 0xd8],
    // and eax, ebx
    p_and_rr32 => [0x21, 0xd8],
    // or eax, ebx
    p_or_rr32 => [0x09, 0xd8],
    // xor eax, ebx
    p_xor_rr32 => [0x31, 0xd8],
    // cmp eax, ebx
    p_cmp_rr32 => [0x39, 0xd8],
    // test eax, ebx
    p_test_rr32 => [0x85, 0xd8],
    // add rax, 0x7fffffff
    p_add_imm_0 => [0x48, 0x05, 0xff, 0xff, 0xff, 0x7f],
    // add rax, -1
    p_add_imm_1 => [0x48, 0x83, 0xc0, 0xff],
    // sub rax, 1
    p_sub_imm_2 => [0x48, 0x83, 0xe8, 0x01],
    // sub eax, 0x80000000
    p_sub_imm_3 => [0x2d, 0x00, 0x00, 0x00, 0x80],
    // and rax, 0xff
    p_and_imm_4 => [0x48, 0x25, 0xff, 0x00, 0x00, 0x00],
    // and eax, 0xf0f0f0f0
    p_and_imm_5 => [0x25, 0xf0, 0xf0, 0xf0, 0xf0],
    // or eax, 0x80000000
    p_or_imm_6 => [0x0d, 0x00, 0x00, 0x00, 0x80],
    // or rax, -2
    p_or_imm_7 => [0x48, 0x83, 0xc8, 0xfe],
    // xor rax, 0x7fffffff
    p_xor_imm_8 => [0x48, 0x35, 0xff, 0xff, 0xff, 0x7f],
    // xor eax, 0xffffffff
    p_xor_imm_9 => [0x83, 0xf0, 0xff],
    // cmp rax, -1
    p_cmp_imm_10 => [0x48, 0x83, 0xf8, 0xff],
    // cmp eax, 0x7fffffff
    p_cmp_imm_11 => [0x3d, 0xff, 0xff, 0xff, 0x7f],
    // test rax, 0x7fffffff
    p_test_imm_12 => [0x48, 0xa9, 0xff, 0xff, 0xff, 0x7f],
    // test eax, 0x80000000
    p_test_imm_13 => [0xa9, 0x00, 0x00, 0x00, 0x80],
    // add eax, 1
    p_add_imm_14 => [0x83, 0xc0, 0x01],
    // add rax, 0x12345678
    p_add_imm_18 => [0x48, 0x05, 0x78, 0x56, 0x34, 0x12],
    // sub rax, 0x7f
    p_sub_imm_19 => [0x48, 0x83, 0xe8, 0x7f],
    // and rax, -16
    p_and_imm_20 => [0x48, 0x83, 0xe0, 0xf0],
    // cmp rax, 0
    p_cmp_imm_21 => [0x48, 0x83, 0xf8, 0x00],
    // add rax, [rdi]
    p_mem_0_add => [0x48, 0x03, 0x07],
    // sub eax, [rdi]
    p_mem_1_sub => [0x2b, 0x07],
    // and rax, [rsi + 8]
    p_mem_2_and => [0x48, 0x23, 0x46, 0x08],
    // or rax, [rdi + 0x10]
    p_mem_3_or => [0x48, 0x0b, 0x47, 0x10],
    // xor eax, [rdi + 4]
    p_mem_4_xor => [0x33, 0x47, 0x04],
    // cmp [rdi], rax
    p_mem_5_cmp => [0x48, 0x39, 0x07],
    // cmp [rdi], eax
    p_mem_6_cmp => [0x39, 0x07],
    // test [rdi], rbx
    p_mem_7_test => [0x48, 0x85, 0x1f],
    // test dword ptr [rdi], 0x80000000
    p_mem_8_test => [0xf7, 0x07, 0x00, 0x00, 0x00, 0x80],
    // cmp qword ptr [rdi], -1
    p_mem_13_cmp => [0x48, 0x83, 0x3f, 0xff],
}
light_matrix_tests! {
    // add ax, bx
    p_add_rr16 => [0x66, 0x01, 0xd8],
    // sub ax, bx
    p_sub_rr16 => [0x66, 0x29, 0xd8],
    // and ax, bx
    p_and_rr16 => [0x66, 0x21, 0xd8],
    // or ax, bx
    p_or_rr16 => [0x66, 0x09, 0xd8],
    // xor ax, bx
    p_xor_rr16 => [0x66, 0x31, 0xd8],
    // cmp ax, bx
    p_cmp_rr16 => [0x66, 0x39, 0xd8],
    // test ax, bx
    p_test_rr16 => [0x66, 0x85, 0xd8],
    // add al, bl
    p_add_rr8 => [0x00, 0xd8],
    // sub al, bl
    p_sub_rr8 => [0x28, 0xd8],
    // and al, bl
    p_and_rr8 => [0x20, 0xd8],
    // or al, bl
    p_or_rr8 => [0x08, 0xd8],
    // xor al, bl
    p_xor_rr8 => [0x30, 0xd8],
    // cmp al, bl
    p_cmp_rr8 => [0x38, 0xd8],
    // test al, bl
    p_test_rr8 => [0x84, 0xd8],
    // add al, 0x7f
    p_add_imm_15 => [0x04, 0x7f],
    // cmp al, 0x80
    p_cmp_imm_16 => [0x3c, 0x80],
    // sub ax, 0x8000
    p_sub_imm_17 => [0x66, 0x2d, 0x00, 0x80],
    // add [rdi], rax
    p_mem_9_add => [0x48, 0x01, 0x07],
    // sub [rdi + 8], ebx
    p_mem_10_sub => [0x29, 0x5f, 0x08],
    // or [rdi], al
    p_mem_11_or => [0x08, 0x07],
    // xor [rdi], rbx
    p_mem_12_xor => [0x48, 0x31, 0x1f],
    // cmp byte ptr [rdi], 0x80
    p_mem_14_cmp => [0x80, 0x3f, 0x80],
    // and [rdi], ebx
    p_mem_15_and => [0x21, 0x1f],
    // stc; adc rax, rbx
    p_stc_adc_rr64 => [0xf9, 0x48, 0x11, 0xd8],
    // clc; adc rax, rbx
    p_clc_adc_rr64 => [0xf8, 0x48, 0x11, 0xd8],
    // stc; sbb rax, rbx
    p_stc_sbb_rr64 => [0xf9, 0x48, 0x19, 0xd8],
    // clc; sbb rax, rbx
    p_clc_sbb_rr64 => [0xf8, 0x48, 0x19, 0xd8],
    // stc; adc eax, ebx
    p_stc_adc_rr32 => [0xf9, 0x11, 0xd8],
    // stc; sbb eax, ebx
    p_stc_sbb_rr32 => [0xf9, 0x19, 0xd8],
    // stc; adc al, bl
    p_stc_adc_rr8 => [0xf9, 0x10, 0xd8],
    // stc; sbb ax, bx
    p_stc_sbb_rr16 => [0xf9, 0x66, 0x19, 0xd8],
    // stc; adc rax, 0
    p_stc_adc_imm => [0xf9, 0x48, 0x83, 0xd0, 0x00],
    // stc; sbb rax, 0
    p_stc_sbb_imm => [0xf9, 0x48, 0x83, 0xd8, 0x00],
    // inc rax
    p_inc_r64 => [0x48, 0xff, 0xc0],
    // dec rax
    p_dec_r64 => [0x48, 0xff, 0xc8],
    // inc eax
    p_inc_r32 => [0xff, 0xc0],
    // dec eax
    p_dec_r32 => [0xff, 0xc8],
    // inc al
    p_inc_r8 => [0xfe, 0xc0],
    // dec ax
    p_dec_r16 => [0x66, 0xff, 0xc8],
    // neg rax
    p_neg_r64 => [0x48, 0xf7, 0xd8],
    // neg eax
    p_neg_r32 => [0xf7, 0xd8],
    // neg al
    p_neg_r8 => [0xf6, 0xd8],
    // neg ax
    p_neg_r16 => [0x66, 0xf7, 0xd8],
    // add rax, rbx; not rax
    p_not_after_add => [0x48, 0x01, 0xd8, 0x48, 0xf7, 0xd0],
    // stc; inc rax
    p_stc_inc => [0xf9, 0x48, 0xff, 0xc0],
    // clc; dec rax
    p_clc_dec => [0xf8, 0x48, 0xff, 0xc8],
    // stc; dec eax
    p_stc_dec_r32 => [0xf9, 0xff, 0xc8],
    // inc qword ptr [rdi]
    p_inc_mem => [0x48, 0xff, 0x07],
    // dec dword ptr [rdi]
    p_dec_mem => [0xff, 0x0f],
    // neg qword ptr [rdi]
    p_neg_mem => [0x48, 0xf7, 0x1f],
    // shl rax, 1
    p_shl_1 => [0x48, 0xd1, 0xe0],
    // shl rax, 5
    p_shl_5 => [0x48, 0xc1, 0xe0, 0x05],
    // shl rax, cl
    p_shl_cl => [0x48, 0xd3, 0xe0],
    // shr rax, 1
    p_shr_1 => [0x48, 0xd1, 0xe8],
    // shr rax, cl
    p_shr_cl => [0x48, 0xd3, 0xe8],
    // sar rax, 1
    p_sar_1 => [0x48, 0xd1, 0xf8],
    // sar rax, cl
    p_sar_cl => [0x48, 0xd3, 0xf8],
    // sar rax, 63
    p_sar_63 => [0x48, 0xc1, 0xf8, 0x3f],
    // shl eax, 1
    p_shl32_1 => [0xd1, 0xe0],
    // shl eax, cl
    p_shl32_cl => [0xd3, 0xe0],
    // shr eax, cl
    p_shr32_cl => [0xd3, 0xe8],
    // sar eax, cl
    p_sar32_cl => [0xd3, 0xf8],
    // shl al, 1
    p_shl8_1 => [0xd0, 0xe0],
    // shl ax, cl
    p_shl16_cl => [0x66, 0xd3, 0xe0],
    // shr ax, 1
    p_shr16_1 => [0x66, 0xd1, 0xe8],
    // sar al, cl
    p_sar8_cl => [0xd2, 0xf8],
    // rol rax, 1
    p_rol_1 => [0x48, 0xd1, 0xc0],
    // ror rax, 1
    p_ror_1 => [0x48, 0xd1, 0xc8],
    // rol rax, cl
    p_rol_cl => [0x48, 0xd3, 0xc0],
    // ror eax, cl
    p_ror32_cl => [0xd3, 0xc8],
    // rol al, cl
    p_rol8_cl => [0xd2, 0xc0],
    // ror ax, 1
    p_ror16_1 => [0x66, 0xd1, 0xc8],
    // stc; rcl rax, 1
    p_rcl_1 => [0xf9, 0x48, 0xd1, 0xd0],
    // stc; rcr rax, 1
    p_rcr_1 => [0xf9, 0x48, 0xd1, 0xd8],
    // clc; rcl rax, cl
    p_rcl_cl => [0xf8, 0x48, 0xd3, 0xd0],
    // stc; rcr al, cl
    p_rcr8_cl => [0xf9, 0xd2, 0xd8],
    // shld rax, rbx, 4
    p_shld_4 => [0x48, 0x0f, 0xa4, 0xd8, 0x04],
    // shld rax, rbx, cl
    p_shld_cl => [0x48, 0x0f, 0xa5, 0xd8],
    // shrd rax, rbx, 4
    p_shrd_4 => [0x48, 0x0f, 0xac, 0xd8, 0x04],
    // shrd eax, ebx, cl
    p_shrd32_cl => [0x0f, 0xad, 0xd8],
    // add rax, rbx; shl rax, 0
    p_shl_0 => [0x48, 0x01, 0xd8, 0x48, 0xc1, 0xe0, 0x00],
    // shl qword ptr [rdi], cl
    p_shl_mem => [0x48, 0xd3, 0x27],
    // mul rbx
    p_mul_r64 => [0x48, 0xf7, 0xe3],
    // mul ebx
    p_mul_r32 => [0xf7, 0xe3],
    // mul bl
    p_mul_r8 => [0xf6, 0xe3],
    // mul bx
    p_mul_r16 => [0x66, 0xf7, 0xe3],
    // imul rbx
    p_imul1_r64 => [0x48, 0xf7, 0xeb],
    // imul eax, ebx
    p_imul2_r32 => [0x0f, 0xaf, 0xc3],
    // imul rax, rbx
    p_imul2_r64 => [0x48, 0x0f, 0xaf, 0xc3],
    // imul rax, rbx, 100
    p_imul3_100 => [0x48, 0x6b, 0xc3, 0x64],
    // imul rax, rbx, -1
    p_imul3_m1 => [0x48, 0x6b, 0xc3, 0xff],
    // imul ax, bx
    p_imul2_r16 => [0x66, 0x0f, 0xaf, 0xc3],
    // imul bl
    p_imul1_r8 => [0xf6, 0xeb],
    // imul rax, [rdi]
    p_imul_mem => [0x48, 0x0f, 0xaf, 0x07],
    // or rbx, 1; xor edx, edx; div rbx
    p_div_r64 => [0x48, 0x83, 0xcb, 0x01, 0x31, 0xd2, 0x48, 0xf7, 0xf3],
    // or ebx, 1; cdq; idiv ebx
    p_idiv_r32 => [0x83, 0xcb, 0x01, 0x99, 0xf7, 0xfb],
    // bsf rax, rbx
    p_bsf_rr => [0x48, 0x0f, 0xbc, 0xc3],
    // bsr rax, rbx
    p_bsr_rr => [0x48, 0x0f, 0xbd, 0xc3],
    // bsf eax, ebx
    p_bsf32 => [0x0f, 0xbc, 0xc3],
    // bsr ax, bx
    p_bsr16 => [0x66, 0x0f, 0xbd, 0xc3],
    // cmpxchg [rdi], rbx
    p_cmpxchg_mem => [0x48, 0x0f, 0xb1, 0x1f],
    // cmpxchg rcx, rbx
    p_cmpxchg_rr => [0x48, 0x0f, 0xb1, 0xd9],
    // xadd rax, rbx
    p_xadd_rr => [0x48, 0x0f, 0xc1, 0xd8],
    // xadd [rdi], rax
    p_xadd_mem => [0x48, 0x0f, 0xc1, 0x07],
    // mov ah, 0xd5; sahf
    p_sahf_d5 => [0xb4, 0xd5, 0x9e],
    // mov ah, 0x02; sahf
    p_sahf_02 => [0xb4, 0x02, 0x9e],
    // stc
    p_stc => [0xf9],
    // clc
    p_clc => [0xf8],
    // cmc
    p_cmc => [0xf5],
    // mov ecx, 0x8d5; push rcx; popfq
    p_popfq_all => [0xb9, 0xd5, 0x08, 0x00, 0x00, 0x51, 0x9d],
    // mov ecx, 0x2; push rcx; popfq
    p_popfq_none => [0xb9, 0x02, 0x00, 0x00, 0x00, 0x51, 0x9d],
    // neg rax; stc
    p_neg_then_stc => [0x48, 0xf7, 0xd8, 0xf9],
}

#[test]
fn logic_flags_ignore_the_stored_second_operand() {
    use crate::cpu::flags::{LazyFlagsOp, compute};
    // The JIT records the operand in `lazy_src` for and/or/xor/test where the interpreter records
    // 0; the flags must come out the same either way.
    for size in [1u8, 2, 4, 8] {
        for result in [
            0u64,
            1,
            0x80,
            0xff,
            0x8000,
            0x8000_0000,
            u64::MAX,
            0x8000_0000_0000_0000,
        ] {
            let reference = compute(LazyFlagsOp::Logic, size, result, 0, 0, 0);
            for operand in [1u64, 0xff, 0x8000_0000, u64::MAX] {
                assert_eq!(
                    compute(LazyFlagsOp::Logic, size, result, operand, 0, 0),
                    reference,
                    "size {size} result {result:#x} operand {operand:#x}"
                );
            }
        }
    }
}

/// Flag writes the JIT leaves out because a later instruction overwrites them
/// (`helpers::flag_record_needed`): everything that could have looked at the skipped flags
/// must still see the right ones.
mod dead_flag_records {
    use super::*;
    use crate::jit::diff_tests::{check, check_stop_with, fault};

    const ADD_RAX_RBX: [u8; 3] = [0x48, 0x01, 0xd8];
    const ADD_RDX_RCX: [u8; 3] = [0x48, 0x01, 0xca];
    const SUB_RDX_RCX: [u8; 3] = [0x48, 0x29, 0xca];
    const MOV_R9_RDX: [u8; 3] = [0x49, 0x89, 0xd1];
    const MOV_RAX_FROM_RSI: [u8; 3] = [0x48, 0x8b, 0x06];
    const PUSHFQ_POP_R8: [u8; 3] = [0x9c, 0x41, 0x58];
    const SETC_AL: [u8; 3] = [0x0f, 0x92, 0xc0];
    const JMP_NEXT_BLOCK: [u8; 2] = [0xeb, 0x00];
    const HLT: [u8; 1] = [0xf4];
    /// An address with no page behind it, so a load from it raises #PF.
    const UNMAPPED: u64 = 0x1_0000_0000;

    /// rax = -1 and rbx = 1: `add rax, rbx` sets CF, ZF and PF, which the flags from the
    /// seeded start state do not.
    fn carry_setup(harness: &mut Harness) {
        seed_registers_and_memory(harness);
        harness.cpu.gpr[RAX] = u64::MAX;
        harness.cpu.gpr[RBX] = 1;
        harness.cpu.gpr[RCX] = 0;
        harness.cpu.gpr[RDX] = 5;
        harness.cpu.gpr[RSI] = UNMAPPED;
    }

    #[test]
    fn a_flag_write_before_a_faulting_load_is_in_the_exception_state() {
        // add rax, rbx; mov rax, [rsi] (faults); add rdx, rcx
        let code = [&ADD_RAX_RBX[..], &MOV_RAX_FROM_RSI, &ADD_RDX_RCX, &HLT].concat();
        check_stop_with(&code, carry_setup, fault(14, Some(0)));
    }

    #[test]
    fn the_last_flag_write_of_a_block_reaches_the_next_block() {
        // add rax, rbx; add rdx, rcx; jmp +0; setc al   (CF is the second add's: clear)
        let code = [
            &ADD_RAX_RBX[..],
            &ADD_RDX_RCX,
            &JMP_NEXT_BLOCK,
            &SETC_AL,
            &HLT,
        ]
        .concat();
        check_with_setup(&code);
        // The same with the writers swapped, so the surviving CF is the set one.
        let code = [
            &ADD_RDX_RCX[..],
            &ADD_RAX_RBX,
            &JMP_NEXT_BLOCK,
            &SETC_AL,
            &HLT,
        ]
        .concat();
        check_with_setup(&code);
    }

    #[test]
    fn a_skipped_write_followed_by_pushfq_shows_only_the_later_write() {
        for (first, second) in [(ADD_RAX_RBX, SUB_RDX_RCX), (SUB_RDX_RCX, ADD_RAX_RBX)] {
            // first; mov r9, rdx (touches no flags); second; pushfq; pop r8
            let code = [&first[..], &MOV_R9_RDX, &second, &PUSHFQ_POP_R8, &HLT].concat();
            check_with_setup(&code);
        }
    }

    fn check_with_setup(code: &[u8]) {
        crate::jit::diff_tests::check_with(code, carry_setup);
    }

    #[test]
    fn skipped_flag_records_do_not_change_what_a_plain_run_computes() {
        // The default seeded state, in case `carry_setup` hides a difference.
        check(&[&ADD_RAX_RBX[..], &ADD_RDX_RCX, &PUSHFQ_POP_R8, &HLT].concat());
    }
}

/// A conditional branch that starts a block sees only the previous block's record in `Cpu`: a
/// `jmp +0` ends the block with the flags untouched. Every condition after every kind of
/// flag writer and operand width, over operands around the sign and carry boundaries.
#[test]
fn a_condition_at_the_start_of_a_block_reads_the_previous_blocks_flags() {
    #[rustfmt::skip]
    let writers: &[&[u8]] = &[
        &[0x48, 0x39, 0xc8], // cmp rax, rcx
        &[0x39, 0xc8],       // cmp eax, ecx
        &[0x66, 0x39, 0xc8], // cmp ax, cx
        &[0x38, 0xc8],       // cmp al, cl
        &[0x48, 0x29, 0xc8], // sub rax, rcx
        &[0x48, 0x01, 0xc8], // add rax, rcx
        &[0x48, 0x21, 0xc8], // and rax, rcx
        &[0xff, 0xc0],       // inc eax
        &[0x48, 0xd1, 0xe0], // shl rax, 1
        &[0x48, 0x0f, 0xbc, 0xc1], // bsf rax, rcx
        &[0x48, 0x19, 0xc8], // sbb rax, rcx
    ];
    let operands = [
        0u64,
        1,
        0x80,
        0x7fff_ffff,
        0x8000_0000,
        u64::MAX,
        0x8000_0000_0000_0000,
    ];
    for writer in writers {
        for condition in 0..16u8 {
            // writer; jmp +0; jcc over `mov edx, 1; hlt`; mov edx, 2; hlt
            let mut code = writer.to_vec();
            code.extend_from_slice(&[0xeb, 0x00, 0x70 | condition, 0x06]);
            code.extend_from_slice(&[0xba, 1, 0, 0, 0, 0xf4, 0xba, 2, 0, 0, 0, 0xf4]);
            for &first in &operands {
                for &second in &operands {
                    let outcome = std::panic::catch_unwind(|| {
                        check_hot_with(&code, |harness| {
                            seed_registers_and_memory(harness);
                            harness.cpu.gpr[0] = first;
                            harness.cpu.gpr[1] = second;
                        })
                    });
                    if let Err(panic) = outcome {
                        eprintln!(
                            "writer {writer:02x?} condition {condition:#x} rax={first:#x} rcx={second:#x}"
                        );
                        std::panic::resume_unwind(panic);
                    }
                }
            }
        }
    }
}

/// adc, sbb, inc and dec read the guest CF as their carry-in, which with no host flags comes from
/// the previous block's record: every kind of writer, then a `jmp +0` ending the block, then each
/// consumer, over operands around the carry boundaries.
#[test]
fn a_carry_in_at_the_start_of_a_block_reads_the_previous_blocks_flags() {
    #[rustfmt::skip]
    let writers: &[&[u8]] = &[
        &[0x48, 0x39, 0xc8],       // cmp rax, rcx
        &[0x39, 0xc8],             // cmp eax, ecx
        &[0x66, 0x39, 0xc8],       // cmp ax, cx
        &[0x38, 0xc8],             // cmp al, cl
        &[0x48, 0x29, 0xc8],       // sub rax, rcx
        &[0x48, 0x01, 0xc8],       // add rax, rcx
        &[0x01, 0xc8],             // add eax, ecx
        &[0x66, 0x01, 0xc8],       // add ax, cx
        &[0x48, 0x21, 0xc8],       // and rax, rcx
        &[0xff, 0xc0],             // inc eax
        &[0x48, 0xff, 0xc8],       // dec rax
        &[0x48, 0xd1, 0xe0],       // shl rax, 1
        &[0x48, 0xd1, 0xe8],       // shr rax, 1
        &[0x48, 0x0f, 0xbc, 0xc1], // bsf rax, rcx
        &[0x48, 0x11, 0xc8],       // adc rax, rcx
        &[0x48, 0x19, 0xc8],       // sbb rax, rcx
        &[0xf9],                   // stc
        &[0xf8],                   // clc
        &[0xb4, 0x01, 0x9e],       // mov ah, 1; sahf
    ];
    #[rustfmt::skip]
    let consumers: &[&[u8]] = &[
        &[0x48, 0x11, 0xd2],       // adc rdx, rdx
        &[0x19, 0xd2],             // sbb edx, edx
        &[0x48, 0x83, 0xd2, 0x00], // adc rdx, 0
        &[0x48, 0xff, 0xc2],       // inc rdx
        &[0xff, 0xca],             // dec edx
        &[0xff, 0x03],             // inc dword ptr [rbx]
        &[0x48, 0xff, 0x0b],       // dec qword ptr [rbx]
        &[0x48, 0x13, 0x13],       // adc rdx, qword ptr [rbx]
    ];
    let operands = [0u64, 1, 0x80, 0x8000_0000, u64::MAX, 0x8000_0000_0000_0000];
    for writer in writers {
        for consumer in consumers {
            // writer; jmp +0; consumer; setc cl... the consumer's own flags and registers
            // carry the result, so hlt follows directly
            let mut code = writer.to_vec();
            code.extend_from_slice(&[0xeb, 0x00]);
            code.extend_from_slice(consumer);
            code.push(0xf4);
            for &first in &operands {
                for &second in &operands {
                    let outcome = std::panic::catch_unwind(|| {
                        check_hot_with(&code, |harness| {
                            seed_registers_and_memory(harness);
                            harness.cpu.gpr[0] = first;
                            harness.cpu.gpr[1] = second;
                            harness.cpu.gpr[2] = second.rotate_left(7);
                        })
                    });
                    if let Err(panic) = outcome {
                        eprintln!(
                            "writer {writer:02x?} consumer {consumer:02x?} rax={first:#x} rcx={second:#x}"
                        );
                        std::panic::resume_unwind(panic);
                    }
                }
            }
        }
    }
}

/// An inc or dec record carries the CF of the record before it in `lazy_src`, which the
/// generators read inline when the host flags are gone: chains of blocks where CF only ever
/// rides through inc and dec, read by jb/jae, setb, adc and sbb, from every CF a writer can
/// leave (and imul's, which `SzpCfOf` records).
#[test]
fn a_carry_carried_through_inc_and_dec_records_reaches_every_reader() {
    #[rustfmt::skip]
    let writers: &[&[u8]] = &[
        &[0x48, 0x39, 0xc8],       // cmp rax, rcx
        &[0x48, 0x01, 0xc8],       // add rax, rcx
        &[0x48, 0x31, 0xc8],       // xor rax, rcx
        &[0x48, 0x0f, 0xaf, 0xc1], // imul rax, rcx
        &[0x48, 0xd1, 0xe0],       // shl rax, 1
        &[0xf9],                   // stc
        &[0xf8],                   // clc
    ];
    #[rustfmt::skip]
    let readers: &[&[u8]] = &[
        &[0x72, 0x01, 0xf4],       // jb +1 over hlt
        &[0x73, 0x01, 0xf4],       // jae +1 over hlt
        &[0x0f, 0x92, 0xc3],       // setb bl
        &[0x48, 0x11, 0xd2],       // adc rdx, rdx
        &[0x19, 0xd2],             // sbb edx, edx
    ];
    let operands = [0u64, 1, 0x8000_0000_0000_0000, u64::MAX];
    for writer in writers {
        for reader in readers {
            // writer; jmp +0; dec edx; jmp +0; inc dword [rbx]; jmp +0; reader; hlt
            let mut code = writer.to_vec();
            code.extend_from_slice(&[0xeb, 0x00, 0xff, 0xca, 0xeb, 0x00, 0xff, 0x03, 0xeb, 0x00]);
            code.extend_from_slice(reader);
            code.push(0xf4);
            for &first in &operands {
                for &second in &operands {
                    let outcome = std::panic::catch_unwind(|| {
                        check_hot_with(&code, |harness| {
                            seed_registers_and_memory(harness);
                            harness.cpu.gpr[0] = first;
                            harness.cpu.gpr[1] = second;
                        })
                    });
                    if let Err(panic) = outcome {
                        eprintln!(
                            "writer {writer:02x?} reader {reader:02x?} rax={first:#x} rcx={second:#x}"
                        );
                        std::panic::resume_unwind(panic);
                    }
                }
            }
        }
    }
}

/// A memory destination's store is followed by its self-modifying-code check, which leaves the
/// host flags dead, so a condition in the same block is evaluated from the lazy record: every
/// condition after read-modify-writes of each record kind and size.
#[test]
fn a_condition_right_after_a_memory_destination_reads_its_record() {
    #[rustfmt::skip]
    let writers: &[&[u8]] = &[
        &[0xff, 0x0b],             // dec dword [rbx]
        &[0x48, 0xff, 0x03],       // inc qword [rbx]
        &[0x66, 0xff, 0x0b],       // dec word [rbx]
        &[0xfe, 0x03],             // inc byte [rbx]
        &[0x01, 0x0b],             // add [rbx], ecx
        &[0x48, 0x29, 0x0b],       // sub [rbx], rcx
        &[0x48, 0x21, 0x0b],       // and [rbx], rcx
        &[0x30, 0x0b],             // xor [rbx], cl
        &[0x48, 0x11, 0x0b],       // adc [rbx], rcx
        &[0xd1, 0x23],             // shl dword [rbx], 1
    ];
    let values = [0u64, 1, 0x7f, 0x80, 0xffff_ffff, 0x8000_0000, u64::MAX];
    for writer in writers {
        for condition in 0..16u8 {
            // writer; jcc over `mov edx, 1; hlt`; mov edx, 2; hlt
            let mut code = writer.to_vec();
            code.extend_from_slice(&[0x70 | condition, 0x06]);
            code.extend_from_slice(&[0xba, 1, 0, 0, 0, 0xf4, 0xba, 2, 0, 0, 0, 0xf4]);
            for &value in &values {
                for &operand in &[1u64, u64::MAX] {
                    let outcome = std::panic::catch_unwind(|| {
                        check_hot_with(&code, |harness| {
                            seed_registers_and_memory(harness);
                            harness.cpu.gpr[1] = operand;
                            let address = harness.cpu.gpr[3];
                            harness.write(address, &value.to_le_bytes());
                        })
                    });
                    if let Err(panic) = outcome {
                        eprintln!(
                            "writer {writer:02x?} condition {condition:#x} [rbx]={value:#x} rcx={operand:#x}"
                        );
                        std::panic::resume_unwind(panic);
                    }
                }
            }
        }
    }
}

/// A rotate replaces CF and OF and keeps the other flags, which the generators merge into the
/// record before it: inline for logic, `SzpCfOf` and `Eflags` records, through
/// `helper_set_rotate_flags` for the rest. Every kind of record, then rotates of each size and
/// count form, then `pushf` reading all of them (and `jmp +0` between, so the record also
/// crosses a block boundary).
#[test]
fn a_rotate_keeps_the_flags_of_every_kind_of_record_before_it() {
    #[rustfmt::skip]
    let writers: &[&[u8]] = &[
        &[0x48, 0x31, 0xc8],       // xor rax, rcx
        &[0x21, 0xc8],             // and eax, ecx
        &[0x84, 0xc8],             // test al, cl
        &[0x48, 0xd1, 0xe0],       // shl rax, 1
        &[0x48, 0x0f, 0xaf, 0xc1], // imul rax, rcx
        &[0xf9],                   // stc
        &[0xb4, 0xd5, 0x9e],       // mov ah, 0xd5; sahf
        &[0x48, 0x01, 0xc8],       // add rax, rcx
        &[0xff, 0xc8],             // dec eax
    ];
    #[rustfmt::skip]
    let rotates: &[&[u8]] = &[
        &[0xd1, 0xc2],             // rol edx, 1
        &[0x48, 0xc1, 0xca, 0x0d], // ror rdx, 13
        &[0xd2, 0xc2],             // rol dl, cl
        &[0x66, 0xc1, 0xc2, 0x08], // rol dx, 8
        &[0xd1, 0x0b],             // ror dword [rbx], 1
    ];
    let operands = [0u64, 1, 0x8000_0000, u64::MAX, 0x8000_0000_0000_0000];
    for writer in writers {
        for rotate in rotates {
            for jump in [&[][..], &[0xeb, 0x00][..]] {
                // writer; [jmp +0]; rotate; pushfq; pop rsi; hlt
                let code = [writer, jump, rotate, &[0x9c, 0x5e, 0xf4][..]].concat();
                for &first in &operands {
                    for &second in &operands {
                        let outcome = std::panic::catch_unwind(|| {
                            check_hot_with(&code, |harness| {
                                seed_registers_and_memory(harness);
                                harness.cpu.gpr[0] = first;
                                harness.cpu.gpr[1] = second;
                                harness.cpu.gpr[2] = second.rotate_left(29) ^ first;
                            })
                        });
                        if let Err(panic) = outcome {
                            eprintln!(
                                "writer {writer:02x?} rotate {rotate:02x?} rax={first:#x} rcx={second:#x}"
                            );
                            std::panic::resume_unwind(panic);
                        }
                    }
                }
            }
        }
    }
}

/// The aarch64 generator leaves the CF an inc or dec keeps where it was until the record is
/// stored: in the record before, in the host flags, or in the inc or dec before it. Every kind of
/// record before, in the same block or the one before, every place the operand can be, and between
/// them and the reader instructions that keep the record pending, end the host flags, or fault.
#[test]
fn an_inc_or_dec_keeps_the_carry_it_found_wherever_that_was() {
    #[rustfmt::skip]
    let writers: &[&[u8]] = &[
        &[0x48, 0x39, 0xc8],       // cmp rax, rcx
        &[0x01, 0xc8],             // add eax, ecx
        &[0x66, 0x29, 0xc8],       // sub ax, cx
        &[0x38, 0xc8],             // cmp al, cl
        &[0x48, 0x11, 0xc8],       // adc rax, rcx
        &[0x19, 0xc8],             // sbb eax, ecx
        &[0x85, 0xc8],             // test eax, ecx
        &[0x48, 0x0f, 0xaf, 0xc1], // imul rax, rcx
        &[0xd1, 0xe0],             // shl eax, 1
        &[0xf9],                   // stc
        &[0x66, 0x0f, 0x2e, 0xc1], // ucomisd xmm0, xmm1
    ];
    #[rustfmt::skip]
    let counters: &[&[u8]] = &[
        &[0xff, 0xca],                         // dec edx
        &[0x48, 0xff, 0xc6],                   // inc rsi
        &[0x48, 0xff, 0xc6, 0xff, 0xca],       // inc rsi; dec edx
        &[0x41, 0xff, 0xc4],                   // inc r12d
        &[0x49, 0xff, 0xc8],                   // dec r8
        &[0xfe, 0xca],                         // dec dl
        &[0xfe, 0xc6],                         // inc dh
        &[0x66, 0xff, 0xca],                   // dec dx
        &[0xff, 0x0b],                         // dec dword [rbx]
        &[0xf0, 0x48, 0xff, 0x03],             // lock inc qword [rbx]
        &[0xff, 0xca, 0x48, 0x39, 0xd2],       // dec edx; cmp rdx, rdx
    ];
    #[rustfmt::skip]
    let gaps: &[&[u8]] = &[
        &[],
        &[0x31, 0xd2, 0xff, 0xca],             // xor edx, edx; dec edx
        &[0xba, 0x05, 0x00, 0x00, 0x00],       // mov edx, 5
        &[0x48, 0x8b, 0x33],                   // mov rsi, [rbx]
        &[0x0f, 0x10, 0x03],                   // movups xmm0, [rbx]
        &[0x75, 0x00],                         // jne +0
        &[0xeb, 0x00],                         // jmp +0
        &[0x48, 0x8b, 0x37],                   // mov rsi, [rdi] (faults)
    ];
    #[rustfmt::skip]
    let readers: &[&[u8]] = &[
        &[0x9c, 0x5e],                         // pushfq; pop rsi
        &[0x0f, 0x92, 0xc3],                   // setb bl
        &[0x48, 0x11, 0xd2],                   // adc rdx, rdx
        &[0xff, 0xca, 0x19, 0xc9],             // dec edx; sbb ecx, ecx
        &[0x77, 0x01, 0xf4],                   // ja +1 over hlt
    ];
    /// An address with no page behind it.
    const UNMAPPED: u64 = 0x1_0000_0000;
    for writer in writers {
        for counter in counters {
            for gap in gaps {
                for reader in readers {
                    for between in [&[][..], &[0xeb, 0x00][..]] {
                        let code = [writer, between, counter, gap, reader, &[0xf4][..]].concat();
                        for (rax, rcx) in [(0, 1), (u64::MAX, 1)] {
                            let result = run_serialized(&code, |harness| {
                                seed_registers_and_memory(harness);
                                harness.cpu.gpr[RAX] = rax;
                                harness.cpu.gpr[RCX] = rcx;
                                harness.cpu.gpr[RDI] = UNMAPPED;
                            });
                            if let Some(difference) = difference_in(&result, HOT_RAM) {
                                panic!("{code:02x?} rax={rax:#x} rcx={rcx:#x}: {difference}");
                            }
                        }
                    }
                }
            }
        }
    }
}
