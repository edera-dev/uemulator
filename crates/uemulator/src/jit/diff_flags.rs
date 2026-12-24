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
    HOT_RAM, check_hot_with, check_with, difference_in, run_serialized, seed_registers_and_memory,
};
use crate::cpu::flags::{ARITH, LazyFlagsOp};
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

/// A block that starts with a float compare's record from an aarch64 host in `Cpu`, which any
/// backend may find in a snapshot and only the aarch64 one makes. Its `lazy_dst` is no result, so
/// an inline path must not take ZF or SF from it.
#[test]
fn every_consumer_reads_a_host_compare_record() {
    const NZCV_SHIFT: u32 = 28;
    // Arm ARM, FPCompare
    const RELATIONS: [(&str, u64); 4] = [
        ("less", 0b1000),
        ("equal", 0b0110),
        ("greater", 0b0010),
        ("unordered", 0b0011),
    ];
    let mut consumers: Vec<Vec<u8>> = JCC_CONSUMERS.iter().map(|jcc| jcc.to_vec()).collect();
    for condition in 0..16 {
        // set<cc> byte ptr [rdi + 0x200]
        consumers.push(vec![0x0f, 0x90 + condition, 0x87, 0x00, 0x02, 0x00, 0x00]);
        // cmov<cc> r11, r10
        consumers.push(vec![0x4d, 0x0f, 0x40 + condition, 0xda]);
    }
    consumers.push(PROBE_ALL.to_vec());
    // lahf
    consumers.push(vec![0x9f]);
    // rol rcx, 1
    consumers.push(vec![0x48, 0xd1, 0xc1]);
    // adcx rcx, rdx; adox rcx, rdx
    consumers.push(vec![0x66, 0x48, 0x0f, 0x38, 0xf6, 0xca]);
    consumers.push(vec![0xf3, 0x48, 0x0f, 0x38, 0xf6, 0xca]);
    // jrcxz to the next instruction: a block exit that leaves the record alone
    consumers.push(vec![0xe3, 0x00]);
    for (_, modifier) in FLAG_MODIFYING_CONSUMERS {
        consumers.push(modifier.to_vec());
        // and what reads the flags next: jc, then je
        consumers.push([modifier, &JCC_CONSUMERS[2][..]].concat());
        consumers.push([modifier, &JCC_CONSUMERS[4][..]].concat());
    }
    for (relation, nzcv) in RELATIONS {
        for consumer in &consumers {
            let code = [&consumer[..], &[HLT]].concat();
            let result = run_serialized(&code, |harness| {
                seed_registers_and_memory(harness);
                harness
                    .cpu
                    .set_lazy_flags(LazyFlagsOp::HostCompare, 8, nzcv << NZCV_SHIFT, 0, 0);
            });
            assert_eq!(result.interpreter_stop, Stop::Halted, "{consumer:02x?}");
            if let Some(difference) = difference_in(&result, HOT_RAM) {
                panic!("{relation}, consumer {consumer:02x?}: {difference}");
            }
        }
    }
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

/// Shifts and rotates of pinned registers run on the register itself, with the record worked out
/// from a saved operand only when something reads it, and with the host flags set for the
/// condition that comes next: every kind and count form, over what can come between the shift and
/// a reader (moves, another shift, a new cl, the end of the block, a fault), and every condition.
#[test]
fn shift_flags_reach_every_reader_from_a_pending_record() {
    #[rustfmt::skip]
    let shifts: &[&[u8]] = &[
        &[0xd1, 0xe2],             // shl edx, 1
        &[0x48, 0xd1, 0xe2],       // shl rdx, 1
        &[0xc1, 0xe2, 0x07],       // shl edx, 7
        &[0x48, 0xc1, 0xe2, 0x3f], // shl rdx, 63
        &[0xc1, 0xea, 0x1f],       // shr edx, 31
        &[0x48, 0xd1, 0xea],       // shr rdx, 1
        &[0x48, 0xc1, 0xfa, 0x09], // sar rdx, 9
        &[0xd1, 0xfa],             // sar edx, 1
        &[0xd3, 0xe2],             // shl edx, cl
        &[0x48, 0xd3, 0xe2],       // shl rdx, cl
        &[0x48, 0xd3, 0xea],       // shr rdx, cl
        &[0xd3, 0xfa],             // sar edx, cl
        &[0xd3, 0xe1],             // shl ecx, cl
        &[0x49, 0xc1, 0xec, 0x04], // shr r12, 4
        &[0x49, 0xd3, 0xe0],       // shl r8, cl
        &[0xc0, 0xea, 0x03],       // shr dl, 3
        &[0xc1, 0x23, 0x05],       // shl dword [rbx], 5
        &[0xd3, 0x3b],             // sar dword [rbx], cl
        &[0xc1, 0xc2, 0x05],       // rol edx, 5
        &[0x48, 0xc1, 0xca, 0x0d], // ror rdx, 13
        &[0xd3, 0xc2],             // rol edx, cl
        &[0x48, 0xd3, 0xca],       // ror rdx, cl
        &[0xc0, 0xc2, 0x03],       // rol dl, 3
    ];
    #[rustfmt::skip]
    let gaps: &[&[u8]] = &[
        &[],
        &[0x48, 0x89, 0xd6],       // mov rsi, rdx
        &[0x48, 0x8b, 0x33],       // mov rsi, [rbx]
        &[0xb9, 3, 0, 0, 0],       // mov ecx, 3
        &[0xba, 3, 0, 0, 0],       // mov edx, 3
        &[0xc1, 0xe2, 0x02],       // shl edx, 2
        &[0xd3, 0xea],             // shr edx, cl
        &[0xff, 0xca],             // dec edx
        &[0x31, 0xc2],             // xor edx, eax
        &[0xeb, 0x00],             // jmp +0
        &[0x48, 0x8b, 0x37],       // mov rsi, [rdi] (faults)
    ];
    let mut readers: Vec<Vec<u8>> = vec![
        vec![0x9c, 0x5e],       // pushfq; pop rsi
        vec![0x48, 0x11, 0xd8], // adc rax, rbx
    ];
    for condition in 0..16 {
        readers.push(vec![0x70 | condition, 0x01, 0xf4]); // jcc +1 over hlt
    }
    // setnc dl; cmovb eax, edx
    readers.push(vec![0x0f, 0x93, 0xc2, 0x0f, 0x42, 0xc2]);
    const UNMAPPED: u64 = 0x1_0000_0000;
    for shift in shifts {
        for gap in gaps {
            for reader in &readers {
                // cmp rax, rbx; shift; gap; reader; pushfq; pop rbp; hlt
                let code = [
                    &[0x48, 0x39, 0xd8][..],
                    shift,
                    gap,
                    reader,
                    &[0x9c, 0x5d, 0xf4][..],
                ]
                .concat();
                for (value, count) in [
                    (0x8000_0001_c000_0003u64, 0u64),
                    (0x7fff_fffe_7fff_ffff, 1),
                    (0x0123_4567_89ab_cdef, 0x2c),
                ] {
                    let result = run_serialized(&code, |harness| {
                        seed_registers_and_memory(harness);
                        harness.cpu.gpr[RDX] = value;
                        harness.cpu.gpr[RCX] = count;
                        harness.cpu.gpr[RDI] = UNMAPPED;
                    });
                    if let Some(difference) = difference_in(&result, HOT_RAM) {
                        panic!("{code:02x?} rdx={value:#x} rcx={count:#x}: {difference}");
                    }
                }
            }
        }
    }
}

/// Runs producer, gap, reader, `pushfq; pop rbp; hlt` for every combination on every
/// `(rax, rcx, rdx)`, with rbx at the scratch data, r13 at an operand that crosses a page (so its
/// accesses take the interpreter fallback and come back) and rdi at an address with no page.
/// Every reader follows a producer directly; after the other gaps, and with many producers, a
/// share of them that shifts from one producer to the next.
fn check_flag_paths(
    producers: &[&[u8]],
    gaps: &[&[u8]],
    readers: &[Vec<u8>],
    operands: &[(u64, u64, u64)],
) {
    const UNMAPPED: u64 = 0x1_0000_0000;
    const PAGE: u64 = 0x1000;
    /// A program costs far more on the WebAssembly backend and under Rosetta than natively.
    const MANY_PRODUCERS: usize = 64;
    for (producer_index, producer) in producers.iter().enumerate() {
        for (gap_index, gap) in gaps.iter().enumerate() {
            let stride = match (gap_index, producers.len()) {
                (_, MANY_PRODUCERS..) => 8.min(readers.len()),
                (0, _) => 1,
                _ => 4,
            };
            let first = (producer_index + gap_index) % stride;
            for reader in readers.iter().skip(first).step_by(stride) {
                let code = [*producer, *gap, &reader[..], &[0x9c, 0x5d, 0xf4]].concat();
                for &(rax, rcx, rdx) in operands {
                    let result = run_serialized(&code, |harness| {
                        seed_registers_and_memory(harness);
                        harness.cpu.gpr[RAX] = rax;
                        harness.cpu.gpr[RCX] = rcx;
                        harness.cpu.gpr[RDX] = rdx;
                        harness.cpu.gpr[RDI] = UNMAPPED;
                        let data = harness.cpu.gpr[RBX];
                        harness.write(data, &rcx.to_le_bytes());
                        harness.cpu.gpr[13] = (data | (PAGE - 1)) - 2;
                    });
                    if let Some(difference) = difference_in(&result, HOT_RAM) {
                        panic!("{code:02x?} rax={rax:#x} rcx={rcx:#x} rdx={rdx:#x}: {difference}");
                    }
                }
            }
        }
    }
}

/// Every jcc over a hlt, setcc and cmovcc, a second jcc after the first, and the readers of CF.
fn every_condition() -> Vec<Vec<u8>> {
    let mut readers: Vec<Vec<u8>> = (0..16u8)
        .map(|condition| vec![0x70 | condition, 0x01, 0xf4])
        .collect();
    readers.push(vec![0x72, 0x03, 0x7c, 0x01, 0xf4]); // jb +3; jl +1; hlt
    readers.push(vec![0x0f, 0x97, 0xc1, 0x0f, 0x4c, 0xf0]); // seta cl; cmovl esi, eax
    readers.push(vec![0x0f, 0x92, 0x03, 0x48, 0x0f, 0x44, 0x33]); // setb [rbx]; cmove rsi, [rbx]
    readers.push(vec![0x48, 0x11, 0xf6]); // adc rsi, rsi
    readers.push(vec![0xff, 0xce]); // dec esi
    readers
}

/// What can come between a flag writer and a reader without touching the flags: nothing, moves
/// that overwrite the operands, a store over the memory operand, vector instructions whose
/// interpreter fallback is and is not taken, the end of the block, a fault.
#[rustfmt::skip]
const FLAG_KEEPING_GAPS: &[&[u8]] = &[
    &[],
    &[0xb8, 7, 0, 0, 0, 0xb9, 9, 0, 0, 0],       // mov eax, 7; mov ecx, 9
    &[0x48, 0x89, 0x13, 0x48, 0x8b, 0x33],       // mov [rbx], rdx; mov rsi, [rbx]
    &[0x0f, 0x10, 0x03, 0x0f, 0x11, 0x43, 0x20], // movups xmm0, [rbx]; movups [rbx + 32], xmm0
    &[0x41, 0x0f, 0x10, 0x45, 0x00],             // movups xmm0, [r13]
    &[0x66, 0x0f, 0xfe, 0xc1, 0x48, 0x98],       // paddd xmm0, xmm1; cdqe
    &[0xeb, 0x00],                               // jmp +0
    &[0x48, 0x8b, 0x37],                         // mov rsi, [rdi]
    &[0x0f, 0x10, 0x07],                         // movups xmm0, [rdi]
];

const COMPARED: &[(u64, u64, u64)] = &[
    (0, 0, 0),
    (0xffff_ffff_ffff_ff80, 0x7f, 1),
    (0x1234_8000_7fff_8000, 0xffff_ffff_8000_7fff, 0x80),
    (0x8000_0000_0000_0001, 0x7fff_ffff_ffff_ffff, 5),
];

#[test]
fn compares_reach_every_reader_wherever_their_operands_are() {
    #[rustfmt::skip]
    let compares: &[&[u8]] = &[
        &[0x38, 0xc8],                         // cmp al, cl
        &[0x66, 0x39, 0xc8],                   // cmp ax, cx
        &[0x39, 0xc8],                         // cmp eax, ecx
        &[0x48, 0x39, 0xc8],                   // cmp rax, rcx
        &[0x38, 0xe1],                         // cmp cl, ah
        &[0x41, 0x38, 0xc4],                   // cmp r12b, al
        &[0x41, 0x38, 0xc0],                   // cmp r8b, al
        &[0x80, 0x3b, 0x00],                   // cmp byte [rbx], 0
        &[0x80, 0x3b, 0x7f],                   // cmp byte [rbx], 0x7f
        &[0x80, 0x3b, 0x80],                   // cmp byte [rbx], 0x80
        &[0x66, 0x81, 0x3b, 0xff, 0x7f],       // cmp word [rbx], 0x7fff
        &[0x83, 0x3b, 0xff],                   // cmp dword [rbx], -1
        &[0x48, 0x83, 0x3b, 0x80],             // cmp qword [rbx], -128
        &[0x38, 0x03],                         // cmp [rbx], al
        &[0x3a, 0x03],                         // cmp al, [rbx]
        &[0x66, 0x3b, 0x03],                   // cmp ax, [rbx]
        &[0x3b, 0x03],                         // cmp eax, [rbx]
        &[0x48, 0x39, 0x03],                   // cmp [rbx], rax
        &[0x3c, 0x00],                         // cmp al, 0
        &[0x3c, 0x80],                         // cmp al, 0x80
        &[0x3d, 0x80, 0xff, 0xff, 0xff],       // cmp eax, -128
        &[0x3d, 0x00, 0x00, 0x00, 0x80],       // cmp eax, 0x80000000
        &[0x48, 0x3d, 0xff, 0xff, 0xff, 0x7f], // cmp rax, 0x7fffffff
        &[0x84, 0xc0],                         // test al, al
        &[0x84, 0xc8],                         // test al, cl
        &[0x84, 0xe4],                         // test ah, ah
        &[0x66, 0x85, 0xc0],                   // test ax, ax
        &[0x85, 0xc0],                         // test eax, eax
        &[0xa8, 0x01],                         // test al, 1
        &[0xa8, 0x81],                         // test al, 0x81
        &[0xa9, 0x05, 0x00, 0x00, 0x00],       // test eax, 5
        &[0x48, 0xa9, 0, 0, 0, 0x80],          // test rax, -0x80000000
        &[0xa9, 0, 0, 0, 0],                   // test eax, 0
        &[0xf6, 0x03, 0x80],                   // test byte [rbx], 0x80
        &[0xf6, 0x03, 0x04],                   // test byte [rbx], 4
        &[0x84, 0x03],                         // test [rbx], al
        &[0x48, 0x85, 0x03],                   // test [rbx], rax
        &[0x3b, 0x07],                         // cmp eax, [rdi] (faults)
    ];
    check_flag_paths(compares, FLAG_KEEPING_GAPS, &every_condition(), COMPARED);
}

#[test]
fn alu_flags_reach_every_reader_from_memory_and_constant_operands() {
    #[rustfmt::skip]
    let writers: &[&[u8]] = &[
        &[0x03, 0x03],                         // add eax, [rbx]
        &[0x48, 0x2b, 0x03],                   // sub rax, [rbx]
        &[0x23, 0x03],                         // and eax, [rbx]
        &[0x48, 0x0b, 0x03],                   // or rax, [rbx]
        &[0x33, 0x03],                         // xor eax, [rbx]
        &[0x02, 0x03],                         // add al, [rbx]
        &[0x66, 0x2b, 0x03],                   // sub ax, [rbx]
        &[0x4c, 0x03, 0x03],                   // add r8, [rbx]
        &[0x48, 0x33, 0x1b],                   // xor rbx, [rbx]
        &[0x03, 0x03, 0x2b, 0x43, 0x08],       // add eax, [rbx]; sub eax, [rbx + 8]
        &[0x83, 0xc0, 0xff],                   // add eax, -1
        &[0x48, 0x83, 0xc0, 0x80],             // add rax, -128
        &[0x48, 0x83, 0xe8, 0x80],             // sub rax, -128
        &[0x83, 0xe8, 0xff],                   // sub eax, -1
        &[0x05, 0x00, 0x00, 0x00, 0x80],       // add eax, 0x80000000
        &[0x83, 0xe0, 0xf0],                   // and eax, -16
        &[0x48, 0x83, 0xe0, 0xf8],             // and rax, -8
        &[0x48, 0x25, 0x05, 0x10, 0x00, 0x00], // and rax, 0x1005
        &[0x83, 0xe0, 0x00],                   // and eax, 0
        &[0x83, 0xc8, 0xff],                   // or eax, -1
        &[0x0d, 0x00, 0x00, 0x00, 0x80],       // or eax, 0x80000000
        &[0x83, 0xf0, 0x01],                   // xor eax, 1
        &[0x48, 0x83, 0xf0, 0xff],             // xor rax, -1
        &[0x09, 0xc8],                         // or eax, ecx
        &[0x48, 0x31, 0xc8],                   // xor rax, rcx
        &[0x03, 0x07],                         // add eax, [rdi] (faults)
    ];
    check_flag_paths(writers, FLAG_KEEPING_GAPS, &every_condition(), COMPARED);
}

/// A chain of adcx and adox keeps both carries in host registers: between them mulx, moves and
/// loads, one that takes the interpreter fallback and one that faults, and after them every
/// reader. Both carries start set and clear.
#[test]
fn adcx_and_adox_chains_leave_their_carries_to_every_reader() {
    #[rustfmt::skip]
    let starts: &[&[u8]] = &[
        &[0x31, 0xf6],             // xor esi, esi
        &[0x48, 0x01, 0xc8],       // add rax, rcx
        &[0x48, 0x39, 0xc8],       // cmp rax, rcx
        &[0xff, 0xc6],             // inc esi
        &[0xd1, 0xe0],             // shl eax, 1
    ];
    #[rustfmt::skip]
    let links: &[&[u8]] = &[
        &[],
        &[0xc4, 0x62, 0xf3, 0xf6, 0x03],       // mulx r8, rcx, [rbx]
        &[0xc4, 0x42, 0xfb, 0xf6, 0x45, 0x00], // mulx r8, rax, [r13]
        &[0x48, 0x89, 0xc6],                   // mov rsi, rax
        &[0x48, 0x8b, 0x37],                   // mov rsi, [rdi]
        &[0x01, 0x03],                         // add [rbx], eax
        &[0xeb, 0x00],                         // jmp +0
    ];
    #[rustfmt::skip]
    let chains: &[(&[u8], &[u8])] = &[
        // adcx rax, rcx; adox rdx, rcx
        (&[0x66, 0x48, 0x0f, 0x38, 0xf6, 0xc1], &[0xf3, 0x48, 0x0f, 0x38, 0xf6, 0xd1]),
        // adox r8, rax; adox r8, [rbx]
        (&[0xf3, 0x4c, 0x0f, 0x38, 0xf6, 0xc0], &[0xf3, 0x4c, 0x0f, 0x38, 0xf6, 0x03]),
        // adcx eax, ecx; adcx eax, eax
        (&[0x66, 0x0f, 0x38, 0xf6, 0xc1], &[0x66, 0x0f, 0x38, 0xf6, 0xc0]),
    ];
    let mut producers: Vec<Vec<u8>> = Vec::new();
    for start in starts {
        for link in links {
            for (first, second) in chains {
                producers.push([*start, first, link, second, first, second].concat());
            }
        }
    }
    let producers: Vec<&[u8]> = producers.iter().map(|code| &code[..]).collect();
    let operands = [
        (u64::MAX, 1, u64::MAX),
        (1, u64::MAX, 0),
        (0x8000_0000, 0x8000_0000, 0xffff_ffff),
    ];
    check_flag_paths(
        &producers,
        &[&[], &[0x0f, 0x10, 0x03]],
        &every_condition(),
        &operands,
    );
}

/// Two flag writers in a row, where the second takes something from the first (a carry-in, the
/// flags a count of zero keeps) or writes a register the first one's record names, on registers
/// that are pinned to host registers and on some that are not on any backend.
#[test]
fn a_flag_writer_after_another_takes_its_carry_and_replaces_its_record() {
    #[rustfmt::skip]
    let writers: &[&[u8]] = &[
        &[0x48, 0x01, 0xc0],             // add rax, rax
        &[0x4d, 0x01, 0xc9],             // add r9, r9
        &[0x41, 0x29, 0xc1],             // sub r9d, eax
        &[0x4c, 0x11, 0xc8],             // adc rax, r9
        &[0x41, 0x19, 0xc9],             // sbb r9d, ecx
        &[0x66, 0x11, 0xc0],             // adc ax, ax
        &[0x10, 0xe1],                   // adc cl, ah
        &[0x18, 0xc4],                   // sbb ah, al
        &[0x48, 0x83, 0xd1, 0x00],       // adc rcx, 0
        &[0x48, 0x13, 0x03],             // adc rax, [rbx]
        &[0x11, 0x03],                   // adc [rbx], eax
        &[0x48, 0x83, 0x1b, 0x01],       // sbb qword [rbx], 1
        &[0x48, 0xff, 0xc0],             // inc rax
        &[0x41, 0xff, 0xc9],             // dec r9d
        &[0xfe, 0xcc],                   // dec ah
        &[0xfe, 0x03],                   // inc byte [rbx]
        &[0xd1, 0xe0],                   // shl eax, 1
        &[0x48, 0xc1, 0xe0, 0x05],       // shl rax, 5
        &[0x41, 0xc1, 0xe9, 0x03],       // shr r9d, 3
        &[0xc0, 0xe8, 0x07],             // shr al, 7
        &[0x66, 0xc1, 0xe0, 0x0f],       // shl ax, 15
        &[0x49, 0xc1, 0xf9, 0x21],       // sar r9, 33
        &[0xd3, 0xe8],                   // shr eax, cl
        &[0xc1, 0xc0, 0x03],             // rol eax, 3
        &[0x49, 0x0f, 0xaf, 0xc1],       // imul rax, r9
        &[0x44, 0x6b, 0xc8, 0x11],       // imul r9d, eax, 17
        &[0x49, 0xf7, 0xd9],             // neg r9
        &[0xf7, 0xd8],                   // neg eax
        &[0xf6, 0xdc],                   // neg ah
        &[0x4c, 0x39, 0xc8],             // cmp rax, r9
        &[0x41, 0x80, 0xf9, 0x80],       // cmp r9b, 0x80
        &[0x4d, 0x85, 0xc9],             // test r9, r9
        &[0x41, 0x85, 0xc1],             // test r9d, eax
        &[0x3a, 0x23],                   // cmp ah, [rbx]
        &[0x0f, 0x9f, 0xc0],             // setg al
        &[0x41, 0x0f, 0x92, 0xc1],       // setb r9b
        &[0x0f, 0x9d, 0xc4],             // setge ah
        &[0x4c, 0x0f, 0x4f, 0xc8],       // cmovg r9, rax
        &[0x41, 0x0f, 0x46, 0xc1],       // cmovbe eax, r9d
        &[0x48, 0x0f, 0x42, 0x03],       // cmovb rax, [rbx]
        &[0x66, 0x41, 0x0f, 0x48, 0xc1], // cmovs ax, r9w
        &[0x0f, 0xc8],                   // bswap eax
        &[0x48, 0x8d, 0x44, 0x88, 0x03], // lea rax, [rax + rcx * 4 + 3]
    ];
    let mut producers = Vec::new();
    for first in writers {
        for second in writers {
            // mov r9, rdx
            producers.push([&[0x49, 0x89, 0xd1][..], first, second].concat());
        }
    }
    let producers: Vec<&[u8]> = producers.iter().map(|code| &code[..]).collect();
    let mut readers = every_condition();
    readers.push(vec![0x90]);
    let operands = [
        (0x8000_0000_8000_8080, 1, u64::MAX),
        (0x7fff_ffff_ffff_ffff, 0x20, 0x7fff_ffff),
    ];
    check_flag_paths(
        &producers,
        &[&[], &[0x48, 0x8b, 0x37]], // mov rsi, [rdi] (faults)
        &readers,
        &operands,
    );
}

#[test]
fn multiplies_and_negations_reach_every_reader_from_a_pending_record() {
    #[rustfmt::skip]
    let writers: &[&[u8]] = &[
        &[0x0f, 0xaf, 0xc1],                         // imul eax, ecx
        &[0x48, 0x0f, 0xaf, 0xc1],                   // imul rax, rcx
        &[0x48, 0x0f, 0xaf, 0xc0],                   // imul rax, rax
        &[0x0f, 0xaf, 0x03],                         // imul eax, [rbx]
        &[0x48, 0x0f, 0xaf, 0x03],                   // imul rax, [rbx]
        &[0x4c, 0x0f, 0xaf, 0xc0],                   // imul r8, rax
        &[0x4c, 0x0f, 0xaf, 0xe0],                   // imul r12, rax
        &[0x6b, 0xc8, 0x7f],                         // imul ecx, eax, 127
        &[0x48, 0x6b, 0xc0, 0xff],                   // imul rax, rax, -1
        &[0x48, 0x69, 0x0b, 0x00, 0x00, 0x00, 0x80], // imul rcx, [rbx], -0x80000000
        &[0x66, 0x0f, 0xaf, 0xc1],                   // imul ax, cx
        &[0x0f, 0xaf, 0xc1, 0x0f, 0xaf, 0xc2],       // imul eax, ecx; imul eax, edx
        &[0x01, 0xc8, 0x0f, 0xaf, 0x07],             // add eax, ecx; imul eax, [rdi] (faults)
        &[0xf7, 0xd8],                               // neg eax
        &[0x48, 0xf7, 0xd8],                         // neg rax
        &[0x49, 0xf7, 0xdc],                         // neg r12
        &[0xf6, 0xdc],                               // neg ah
        &[0xf7, 0x1b],                               // neg dword [rbx]
    ];
    let mut operands = COMPARED.to_vec();
    operands.extend([
        (0x7fff_ffff, 1, 0),
        (0xffff_ffff_8000_0000, 1, 0),
        (0x10_0000, 0x1000, 0xffff_ffff),
        (1 << 62, 2, 0),
        (i64::MIN as u64, u64::MAX, 0),
    ]);
    check_flag_paths(writers, FLAG_KEEPING_GAPS, &every_condition(), &operands);
}

/// The carry goes to adc and sbb from the host flags in either sense, from an inc's record, and
/// from a record in `Cpu`; theirs goes on to the next one, across instructions that keep the
/// carry-in where the pending record names it, and to every reader.
#[test]
fn adc_and_sbb_chains_match_the_interpreter() {
    #[rustfmt::skip]
    let carries: &[&[u8]] = &[
        &[0x48, 0x01, 0xc8],             // add rax, rcx
        &[0x48, 0x39, 0xc8],             // cmp rax, rcx
        &[0x38, 0xc8],                   // cmp al, cl
        &[0x48, 0x85, 0xc0],             // test rax, rax
        &[0x48, 0x01, 0xc8, 0xff, 0xc6], // add rax, rcx; inc esi
        &[0x48, 0xd1, 0xe0],             // shl rax, 1
        &[0x48, 0x0f, 0xaf, 0xc1],       // imul rax, rcx
        &[0x39, 0xc8, 0xeb, 0x00],       // cmp eax, ecx; jmp +0
        &[0xf9],                         // stc
    ];
    #[rustfmt::skip]
    let users: &[&[u8]] = &[
        &[0x48, 0x11, 0xca],             // adc rdx, rcx
        &[0x11, 0xca],                   // adc edx, ecx
        &[0x48, 0x19, 0xca],             // sbb rdx, rcx
        &[0x19, 0xca],                   // sbb edx, ecx
        &[0x48, 0x11, 0xd2],             // adc rdx, rdx
        &[0x48, 0x19, 0xd2],             // sbb rdx, rdx
        &[0x19, 0xd2],                   // sbb edx, edx
        &[0x48, 0x83, 0xd2, 0x00],       // adc rdx, 0
        &[0x48, 0x83, 0xda, 0xff],       // sbb rdx, -1
        &[0x81, 0xda, 0, 0, 0, 0x80],    // sbb edx, 0x80000000
        &[0x48, 0x13, 0x13],             // adc rdx, [rbx]
        &[0x1b, 0x13],                   // sbb edx, [rbx]
        &[0x49, 0x13, 0x55, 0x00],       // adc rdx, [r13] (crosses a page)
        &[0x48, 0x13, 0x17],             // adc rdx, [rdi] (faults)
        &[0x49, 0x11, 0xc8],             // adc r8, rcx
        &[0x4c, 0x11, 0xc2],             // adc rdx, r8
        &[0x49, 0x19, 0xcc],             // sbb r12, rcx
        &[0x10, 0xca],                   // adc dl, cl
        &[0x66, 0x19, 0xca],             // sbb dx, cx
        &[0x48, 0x11, 0x13],             // adc [rbx], rdx
        &[0x83, 0x1b, 0x01],             // sbb dword [rbx], 1
    ];
    #[rustfmt::skip]
    let nexts: &[&[u8]] = &[
        &[],
        &[0x48, 0x11, 0xce],             // adc rsi, rcx
        &[0x48, 0x1b, 0x73, 0x08],       // sbb rsi, [rbx + 8]
        &[0x89, 0xc2, 0x48, 0x8b, 0x37], // mov edx, eax; mov rsi, [rdi] (faults)
        &[0x48, 0x01, 0x03],             // add [rbx], rax
        &[0xd3, 0xe6],                   // shl esi, cl
        &[0x66, 0x48, 0x0f, 0x38, 0xf6, 0xf0], // adcx rsi, rax
    ];
    let chain = |parts: [&[u8]; 3]| parts.concat();
    let producers: Vec<Vec<u8>> = carries
        .iter()
        .flat_map(|&carry| {
            users
                .iter()
                .flat_map(move |&user| nexts.iter().map(move |&next| chain([carry, user, next])))
        })
        .collect();
    let producers: Vec<&[u8]> = producers.iter().map(|code| &code[..]).collect();
    // One reader of each flag, and none.
    #[rustfmt::skip]
    let readers: Vec<Vec<u8>> = vec![
        vec![],
        vec![0x72, 0x01, 0xf4],                               // jb +1; hlt
        vec![0x7e, 0x01, 0xf4],                               // jle +1; hlt
        vec![0x0f, 0x97, 0xc1, 0x0f, 0x40, 0xf0],             // seta cl; cmovo esi, eax
    ];
    check_flag_paths(&producers, &[&[], &[0xeb, 0x00]], &readers, COMPARED);
}

#[test]
fn counts_and_narrow_shifts_reach_every_reader_from_a_pending_record() {
    #[rustfmt::skip]
    let writers: &[&[u8]] = &[
        &[0xf3, 0x0f, 0xb8, 0xc1],             // popcnt eax, ecx
        &[0xf3, 0x48, 0x0f, 0xb8, 0xc0],       // popcnt rax, rax
        &[0xf3, 0x48, 0x0f, 0xb8, 0x03],       // popcnt rax, [rbx]
        &[0xf3, 0x4c, 0x0f, 0xb8, 0xc0],       // popcnt r8, rax
        &[0x66, 0xf3, 0x0f, 0xb8, 0xc1],       // popcnt ax, cx
        &[0xf3, 0x0f, 0xbc, 0xc1],             // tzcnt eax, ecx
        &[0xf3, 0x48, 0x0f, 0xbc, 0xc0],       // tzcnt rax, rax
        &[0xf3, 0x48, 0x0f, 0xbd, 0xc1],       // lzcnt rax, rcx
        &[0xf3, 0x0f, 0xbd, 0x03],             // lzcnt eax, [rbx]
        &[0x0f, 0xbc, 0xc1],                   // bsf eax, ecx
        &[0x48, 0x0f, 0xbc, 0xc0],             // bsf rax, rax
        &[0x48, 0x0f, 0xbc, 0x03],             // bsf rax, [rbx]
        &[0x0f, 0xbd, 0xc1],                   // bsr eax, ecx
        &[0x48, 0x0f, 0xbd, 0xd0],             // bsr rdx, rax
        &[0x4c, 0x0f, 0xbd, 0xc1],             // bsr r8, rcx
        &[0x49, 0x0f, 0xbd, 0xc0],             // bsr rax, r8
        &[0xc4, 0xe2, 0x70, 0xf2, 0xc2],       // andn eax, ecx, edx
        &[0xc4, 0xe2, 0xf8, 0xf2, 0x03],       // andn rax, rax, [rbx]
        &[0xd0, 0xe8],                         // shr al, 1
        &[0xc0, 0xe9, 0x04],                   // shr cl, 4
        &[0xc0, 0xe0, 0x07],                   // shl al, 7
        &[0xd0, 0xf8],                         // sar al, 1
        &[0x41, 0xc0, 0xfc, 0x03],             // sar r12b, 3
        &[0xd0, 0xec],                         // shr ah, 1
        &[0x66, 0xc1, 0xe8, 0x05],             // shr ax, 5
        &[0x66, 0xd1, 0xe0],                   // shl ax, 1
        &[0x66, 0xc1, 0xf9, 0x0f],             // sar cx, 15
        &[0xc0, 0x2b, 0x02],                   // shr byte [rbx], 2
        &[0x01, 0xc8, 0xf3, 0x0f, 0xb8, 0x07], // add eax, ecx; popcnt eax, [rdi] (faults)
        &[0x01, 0xc8, 0x0f, 0xbc, 0x07],       // add eax, ecx; bsf eax, [rdi] (faults)
    ];
    check_flag_paths(writers, FLAG_KEEPING_GAPS, &every_condition(), COMPARED);
}

/// bt and its writing forms replace CF alone: what is before them decides every other flag.
#[test]
fn bit_tests_keep_the_other_flags_from_every_record() {
    #[rustfmt::skip]
    let before: &[&[u8]] = &[
        &[],
        &[0x01, 0xc8],                         // add eax, ecx
        &[0x48, 0x39, 0xc8],                   // cmp rax, rcx
        &[0xff, 0xc8],                         // dec eax
        &[0x48, 0x19, 0xc8],                   // sbb rax, rcx
        &[0x0f, 0xaf, 0xc1],                   // imul eax, ecx
        &[0xd1, 0xe0],                         // shl eax, 1
        &[0x66, 0x48, 0x0f, 0x38, 0xf6, 0xf0], // adcx rsi, rax
    ];
    #[rustfmt::skip]
    let tests: &[&[u8]] = &[
        &[0x0f, 0xba, 0xe0, 0x1f],             // bt eax, 31
        &[0x48, 0x0f, 0xba, 0xe0, 0x3f],       // bt rax, 63
        &[0x66, 0x0f, 0xba, 0xe0, 0x0f],       // bt ax, 15
        &[0x0f, 0xa3, 0xc8],                   // bt eax, ecx
        &[0x48, 0x0f, 0xa3, 0xc8],             // bt rax, rcx
        &[0x66, 0x0f, 0xa3, 0xc8],             // bt ax, cx
        &[0x4c, 0x0f, 0xa3, 0xc0],             // bt rax, r8
        &[0x0f, 0xba, 0x23, 0x07],             // bt dword [rbx], 7
        &[0x66, 0x0f, 0xba, 0x23, 0x0f],       // bt word [rbx], 15
        &[0x0f, 0xa3, 0x0b],                   // bt [rbx], ecx
        &[0x0f, 0xba, 0x27, 0x07],             // bt dword [rdi], 7 (faults)
        &[0x0f, 0xba, 0xe8, 0x05],             // bts eax, 5
        &[0x48, 0x0f, 0xba, 0xe8, 0x3f],       // bts rax, 63
        &[0x48, 0x0f, 0xb3, 0xc8],             // btr rax, rcx
        &[0x0f, 0xba, 0xf0, 0x1f],             // btr eax, 31
        &[0x0f, 0xbb, 0xc8],                   // btc eax, ecx
        &[0x48, 0x0f, 0xbb, 0xc0],             // btc rax, rax
        &[0x66, 0x0f, 0xab, 0xc8],             // bts ax, cx
        &[0x49, 0x0f, 0xba, 0xe8, 0x01],       // bts r8, 1
    ];
    #[rustfmt::skip]
    let nexts: &[&[u8]] = &[
        &[],
        &[0x01, 0xc8],                         // add eax, ecx
        &[0xff, 0xc6],                         // inc esi
        &[0x48, 0x11, 0xce],                   // adc rsi, rcx
        &[0xd3, 0xe6],                         // shl esi, cl
        &[0x48, 0x8b, 0x37],                   // mov rsi, [rdi] (faults)
    ];
    let mut producers = Vec::new();
    for before in before {
        for test in tests {
            for next in nexts {
                producers.push([*before, *test, *next].concat());
            }
        }
    }
    let producers: Vec<&[u8]> = producers.iter().map(|code| &code[..]).collect();
    check_flag_paths(
        &producers,
        &[&[], &[0xeb, 0x00]],
        &every_condition(),
        COMPARED,
    );
}

/// A run of pushes and pops behind one probe (`stack_run`) uses registers that a pending record
/// may sit in. A push and pop first put the stack's page in the TLB: without it every run would
/// take its fallback, as the one on a misaligned stack does.
#[test]
fn stack_runs_keep_the_flags_of_every_record_before_them() {
    #[rustfmt::skip]
    let producers: &[&[u8]] = &[
        &[0x48, 0x39, 0xc8],                   // cmp rax, rcx
        &[0x48, 0x03, 0x03],                   // add rax, [rbx]
        &[0xff, 0xc8],                         // dec eax
        &[0x48, 0xd3, 0xe0],                   // shl rax, cl
        &[0x48, 0x0f, 0xaf, 0xc1],             // imul rax, rcx
        &[0x48, 0x39, 0xc8, 0x48, 0x11, 0xca], // cmp rax, rcx; adc rdx, rcx
        &[0x48, 0x39, 0xc8, 0x48, 0x19, 0xd2], // cmp rax, rcx; sbb rdx, rdx
        &[0x48, 0x0f, 0xa3, 0xc8],             // bt rax, rcx
        &[0x0f, 0xbb, 0xca],                   // btc edx, ecx
        &[0x66, 0x48, 0x0f, 0x38, 0xf6, 0xf0], // adcx rsi, rax
    ];
    #[rustfmt::skip]
    let runs: &[&[u8]] = &[
        &[0x50, 0x41, 0x58],                                     // push rax; pop r8
        &[0x50, 0x51, 0x89, 0xd0, 0x59, 0x5e],                   // push rax; push rcx; mov eax, edx; pop rcx; pop rsi
        &[0x48, 0x8d, 0x64, 0x24, 0xfd, 0x50, 0x51, 0x59, 0x5e], // lea rsp, [rsp - 3]; push rax; push rcx; pop rcx; pop rsi
    ];
    let producers: Vec<Vec<u8>> = producers
        .iter()
        .map(|producer| [&[0x53, 0x5b], *producer].concat()) // push rbx; pop rbx
        .collect();
    let producers: Vec<&[u8]> = producers.iter().map(|code| &code[..]).collect();
    check_flag_paths(&producers, runs, &every_condition(), COMPARED);
}

/// An immediate count of 0, once masked to 5 bits (6 for a 64-bit operand only), keeps the flags
/// before it, so their record is not dead. A byte shift stays one with REX.W, which `Insn::opsize`
/// does not say.
#[test]
fn shifts_by_a_constant_that_masks_to_zero_keep_the_record_before_them() {
    const REX_W: u8 = 0x48;
    let prefixes: [&[u8]; 4] = [&[], &[0x66], &[REX_W], &[0x66, REX_W]];
    for prefix in prefixes {
        for opcode in [0xc0u8, 0xc1] {
            for row in 0..8u8 {
                for count in [0u8, 0x20, 0x40, 0x60, 0xa0, 0xe0] {
                    // add ecx, edx; shift dl, count; pushfq; pop rbp; hlt
                    let shift = [prefix, &[opcode, 0xc2 | row << 3, count]].concat();
                    let code = [&[0x01, 0xd1][..], &shift, &[0x9c, 0x5d, 0xf4]].concat();
                    check_with(&code, |harness| {
                        harness.cpu.gpr[RCX] = 0x7fff_ffff;
                        harness.cpu.gpr[RDX] = 0x8000_0001;
                    });
                }
            }
        }
    }
}

/// Two loops of blocks that all start by replacing the flags the block before them left, so a
/// generator may leave the record out on the way from one to the next (`blocks::flag_dead_exits`),
/// stopped after every few instructions. Wherever a run stops, as for an interrupt, the flags
/// must be whole.
#[test]
fn flags_a_successor_replaces_are_whole_wherever_the_run_stops() {
    #[rustfmt::skip]
    const CODE: &[u8] = &[
        0xb9, 0x18, 0, 0, 0,          // mov ecx, 24
        0xeb, 0x17,                   // jmp first
        0x48, 0x89, 0xc6,             // second: mov rsi, rax
        0x48, 0x8d, 0x7e, 0x01,       // lea rdi, [rsi + 1]
        0x48, 0x39, 0xce,             // cmp rsi, rcx
        0x76, 0x04,                   // jbe third
        0x48, 0x83, 0xc0, 0x33,       // add rax, 0x33
        0x48, 0xd1, 0xea,             // third: shr rdx, 1
        0xff, 0xc9,                   // dec ecx
        0x74, 0x17,                   // jz done
        0x48, 0x01, 0xc2,             // first: add rdx, rax
        0x48, 0x0f, 0xaf, 0xc1,       // imul rax, rcx
        0x70, 0xe0,                   // jo second
        0x48, 0x0f, 0xba, 0xe0, 0x03, // bt rax, 3
        0x48, 0x83, 0xdb, 0x00,       // sbb rbx, 0
        0x48, 0x29, 0xd0,             // sub rax, rdx
        0xeb, 0xd2,                   // jmp second
        0xb9, 0x1e, 0, 0, 0,          // done: mov ecx, 30
        0x48, 0x85, 0xc8,             // itself: test rax, rcx
        0x48, 0x8d, 0x04, 0x48,       // lea rax, [rax + rcx * 2]
        0x48, 0xd3, 0xe2,             // shl rdx, cl
        0x83, 0xe9, 0x01,             // sub ecx, 1
        0x75, 0xf1,                   // jnz itself
        HLT,
    ];
    check_flags_wherever_the_run_stops(CODE);
}

/// The same for more exits than a block has link cells (`emit_wasm::link_cells_for`): the last ones
/// find their target another way.
#[test]
fn flags_a_successor_replaces_are_whole_without_a_link() {
    const EXITS: u8 = 11;
    const TARGET_LENGTH: usize = 9;
    const COMPARE_LENGTH: usize = 9;
    // mov ecx, EXITS; jmp main
    let mut code = vec![0xb9, EXITS, 0, 0, 0, 0xe9];
    let targets = code.len() + 4;
    let main = targets + EXITS as usize * TARGET_LENGTH;
    let next = main + 2 + EXITS as usize * COMPARE_LENGTH;
    let rel32 = |after: usize, to: usize| (to as i32 - after as i32).to_le_bytes();
    code.extend(rel32(targets, main));
    for exit in 0..EXITS {
        // add rdx, exit; jmp next
        code.extend([0x48, 0x83, 0xc2, exit, 0xe9]);
        code.extend(rel32(code.len() + 4, next));
    }
    code.extend([0x89, 0xc8]); // main: mov eax, ecx
    for exit in 0..EXITS {
        // cmp eax, exit; je its target
        code.extend([0x83, 0xf8, exit, 0x0f, 0x84]);
        code.extend(rel32(
            code.len() + 4,
            targets + exit as usize * TARGET_LENGTH,
        ));
    }
    // next: sub ecx, 1; jns main; hlt
    code.extend([0x83, 0xe9, 0x01, 0x0f, 0x89]);
    code.extend(rel32(code.len() + 4, main));
    code.push(HLT);
    check_flags_wherever_the_run_stops(&code);
}

fn check_flags_wherever_the_run_stops(code: &[u8]) {
    let _guard = super::serialize_jit_tests();
    for slice in 1..=23 {
        let mut oracle = Harness::new(code);
        let mut jit = Harness::new(code);
        if !jit.enable_jit() {
            return;
        }
        for harness in [&mut oracle, &mut jit] {
            harness.cpu.gpr[RAX] = 0x1234_5678_9abc_def1;
            harness.cpu.gpr[RDX] = 0x8000_0000_0000_0013;
        }
        loop {
            let stop = jit.run(slice);
            let behind = jit.cpu.icount - oracle.cpu.icount;
            assert_eq!(oracle.run(behind), stop);
            let (ours, expected) = (jit.snapshot(), oracle.snapshot());
            assert!(
                ours == expected,
                "slices of {slice}, after {} instructions:\n{}\ninterpreter:\n{}",
                jit.cpu.icount,
                jit.cpu.dump_regs(),
                oracle.cpu.dump_regs()
            );
            if stop == Stop::Halted {
                break;
            }
            assert_eq!(stop, Stop::Limit);
        }
    }
}

/// Every instruction with a memory destination, after flags that only the block has so far. One
/// that writes the block's own page leaves the block from the middle of its lowering and must
/// have stored its own flags by then; one that faults must have left the flags from before it.
#[test]
fn memory_destinations_leave_whole_flags_on_every_way_out() {
    use super::diff_memory::{RW_AFTER_READ_ONLY, layout_setup};
    #[rustfmt::skip]
    let writers: &[&[u8]] = &[
        &[0x48, 0x11, 0x0b],                  // adc qword [rbx], rcx
        &[0x19, 0x0b],                        // sbb dword [rbx], ecx
        &[0x00, 0x0b],                        // add byte [rbx], cl
        &[0x48, 0x29, 0x0b],                  // sub qword [rbx], rcx
        &[0x66, 0x21, 0x0b],                  // and word [rbx], cx
        &[0x31, 0x0b],                        // xor dword [rbx], ecx
        &[0x48, 0xff, 0x03],                  // inc qword [rbx]
        &[0xff, 0x0b],                        // dec dword [rbx]
        &[0xfe, 0x03],                        // inc byte [rbx]
        &[0xf7, 0x1b],                        // neg dword [rbx]
        &[0x48, 0xf7, 0x13],                  // not qword [rbx]
        &[0xc1, 0x23, 0x03],                  // shl dword [rbx], 0x3
        &[0x48, 0xd1, 0x2b],                  // shr qword [rbx]
        &[0x66, 0xc1, 0x3b, 0x02],            // sar word [rbx], 0x2
        &[0x48, 0xd3, 0x23],                  // shl qword [rbx], cl
        &[0xd3, 0x2b],                        // shr dword [rbx], cl
        &[0xd2, 0x3b],                        // sar byte [rbx], cl
        &[0x48, 0xc1, 0x03, 0x05],            // rol qword [rbx], 0x5
        &[0xd3, 0x0b],                        // ror dword [rbx], cl
        &[0x66, 0xd3, 0x03],                  // rol word [rbx], cl
        &[0xd0, 0x0b],                        // ror byte [rbx]
        &[0x48, 0x0f, 0xa4, 0x13, 0x07],      // shld qword [rbx], rdx, 0x7
        &[0x0f, 0xad, 0x13],                  // shrd dword [rbx], edx, cl
        &[0x0f, 0xba, 0x2b, 0x09],            // bts dword [rbx], 0x9
        &[0x48, 0x0f, 0xb3, 0x0b],            // btr qword [rbx], rcx
        &[0x66, 0x0f, 0xba, 0x3b, 0x03],      // btc word [rbx], 0x3
        &[0xf0, 0x48, 0x01, 0x0b], // lock add qword [rbx], rcx
        &[0xf0, 0xff, 0x0b], // lock dec dword [rbx]
        &[0xf0, 0x48, 0x0f, 0xc1, 0x0b], // lock xadd qword [rbx], rcx
        &[0xf0, 0x48, 0x0f, 0xb1, 0x0b], // lock cmpxchg qword [rbx], rcx
        &[0xf0, 0x0f, 0xba, 0x2b, 0x04], // lock bts dword [rbx], 0x4
        &[0x48, 0x87, 0x0b],                  // xchg qword [rbx], rcx
        &[0x48, 0x89, 0x0b],                  // mov qword [rbx], rcx
    ];
    #[rustfmt::skip]
    let before: &[&[u8]] = &[
        &[],
        &[0x48, 0x01, 0xf0],                   // add rax, rsi
        &[0x39, 0xf0],                         // cmp eax, esi
        &[0x85, 0xf6],                         // test esi, esi
        &[0x48, 0xff, 0xc6],                   // inc rsi (CF still in `Cpu`)
        &[0x48, 0x0f, 0xaf, 0xc6],             // imul rax, rsi
        &[0x48, 0xd3, 0xe6],                   // shl rsi, cl
        &[0x48, 0x01, 0xf0, 0x48, 0xd3, 0xe6], // add rax, rsi; shl rsi, cl
        &[0x48, 0x0f, 0xba, 0xe6, 0x3f],       // bt rsi, 63
        &[0x48, 0x01, 0xf0, 0xd1, 0xc0],       // add rax, rsi; rol eax, 1
    ];
    const PAGE: u64 = 4096;
    // In the page the code is in, past it.
    let own_page = (CODE_BASE & !(PAGE - 1)) + 0x800;
    let read_only = RW_AFTER_READ_ONLY - PAGE + 0x40;
    const VALUE: u64 = 0x8000_0001_8001_ff81;
    for writer in writers {
        for producer in before {
            let code = [producer, *writer, &[HLT]].concat();
            for target in [own_page, read_only] {
                for (count, stale_flags) in [(0, ARITH), (1, 0), (0x27, ARITH)] {
                    let result = run_serialized(&code, |harness| {
                        layout_setup(harness);
                        harness.cpu.gpr[RAX] = VALUE;
                        harness.cpu.gpr[RBX] = target;
                        harness.cpu.gpr[RCX] = count;
                        harness.cpu.gpr[RDX] = 0x0123_4567_89ab_cdef;
                        harness.cpu.gpr[RSI] = 0x8000_0000_ffff_fff0;
                        harness.cpu.set_lazy_flags(LazyFlagsOp::Eflags, 8, 0, 0, 0);
                        harness.cpu.eflags = harness.cpu.eflags & !ARITH | stale_flags;
                        harness.cpu.ram[target as usize..][..8]
                            .copy_from_slice(&VALUE.to_le_bytes());
                    });
                    let context = format!(
                        "{producer:02x?} then {writer:02x?} to {target:#x}, rcx {count:#x}, flags {stale_flags:#x}"
                    );
                    if target == own_page {
                        assert_eq!(result.interpreter_stop, Stop::Halted, "{context}");
                    } else {
                        // The interpreter's cmpxchg stores nothing when the comparison fails.
                        let compares = writer.contains(&0xb1);
                        assert!(
                            compares || matches!(result.interpreter_stop, Stop::Fault { .. }),
                            "{context}: {:?}",
                            result.interpreter_stop
                        );
                    }
                    if let Some(difference) = difference_in(&result, HOT_RAM) {
                        panic!("{context}: {difference}");
                    }
                }
            }
        }
    }
}

/// Instructions that keep the flags the block has so far, in runs that share one page probe:
/// each way out (a fault in the middle of the run, a store into the block's own page) hands them over, and a condition after the run still
/// reads them.
#[test]
fn runs_of_accesses_keep_the_flags_from_before_them() {
    use super::diff_memory::{RW_AFTER_READ_ONLY, layout_setup};
    #[rustfmt::skip]
    let runs: &[&[u8]] = &[
        &[0x50, 0x53, 0x51, 0x5a],                                     // push rax; push rbx; push rcx; pop rdx
        &[0x58, 0x5a, 0x59],                                           // pop rax; pop rdx; pop rcx
        &[0x48, 0x89, 0x03, 0x48, 0x89, 0x4b, 0x08, 0x48, 0x8b, 0x13], // mov [rbx], rax; mov [rbx+8], rcx; mov rdx, [rbx]
        &[0x48, 0x8b, 0x03, 0x48, 0x89, 0x4b, 0x08],                   // mov rax, [rbx]; mov [rbx+8], rcx
        &[0x0f, 0x10, 0x03, 0x0f, 0x11, 0x43, 0x10],                   // movups xmm0, [rbx]; movups [rbx+16], xmm0
        &[0xe8, 0x00, 0x00, 0x00, 0x00, 0x58],                         // call +0; pop rax
    ];
    #[rustfmt::skip]
    let producers: &[&[u8]] = &[
        &[0x48, 0x01, 0xf0],                   // add rax, rsi
        &[0x48, 0x11, 0xf0],                   // adc rax, rsi
        &[0x39, 0xf0],                         // cmp eax, esi
        &[0x85, 0xf6],                         // test esi, esi
        &[0x48, 0xff, 0xce],                   // dec rsi (CF still in `Cpu`)
        &[0x48, 0xf7, 0xe6],                   // mul rsi
        &[0x48, 0x01, 0xf0, 0x48, 0xd3, 0xe6], // add rax, rsi; shl rsi, cl
        &[0x48, 0x0f, 0xba, 0xe6, 0x3f],       // bt rsi, 63
        &[0x48, 0x01, 0xf0, 0xd1, 0xc0],       // add rax, rsi; rol eax, 1
    ];
    #[rustfmt::skip]
    let readers: &[u8] = &[
        0x40, 0x0f, 0x92, 0xc7, // setb dil
        0x41, 0x0f, 0x9f, 0xc0, // setg r8b
        0x41, 0x0f, 0x94, 0xc1, // sete r9b
        HLT,
    ];
    const PAGE: u64 = 4096;
    let own_page = (CODE_BASE & !(PAGE - 1)) + 0x800;
    let targets = [
        own_page,
        RW_AFTER_READ_ONLY + 0x800,
        // The run starts in a page it may write and goes on in the read-only one, or, going up,
        // starts there.
        RW_AFTER_READ_ONLY + 8,
        RW_AFTER_READ_ONLY - 8,
        // Up from a writable page into an absent one, and down from the absent one.
        RW_AFTER_READ_ONLY - 3 * PAGE - 8,
        RW_AFTER_READ_ONLY - 2 * PAGE - 8,
    ];
    for run in runs {
        for producer in producers {
            let code = [producer, *run, readers].concat();
            for target in targets {
                for (count, stale_flags) in [(0, ARITH), (5, 0)] {
                    let result = run_serialized(&code, |harness| {
                        layout_setup(harness);
                        harness.cpu.gpr[RAX] = 0x8000_0001_8001_ff81;
                        harness.cpu.gpr[RBX] = target;
                        harness.cpu.gpr[RSP] = target;
                        harness.cpu.gpr[RCX] = count;
                        harness.cpu.gpr[RSI] = 0x8000_0000_ffff_fff0;
                        harness.cpu.set_lazy_flags(LazyFlagsOp::Eflags, 8, 0, 0, 0);
                        harness.cpu.eflags = harness.cpu.eflags & !ARITH | stale_flags;
                    });
                    if let Some(difference) = difference_in(&result, HOT_RAM) {
                        panic!(
                            "{producer:02x?} then {run:02x?} at {target:#x}, rcx {count:#x}, flags {stale_flags:#x}: {difference}"
                        );
                    }
                }
            }
        }
    }
}

/// Records that name rsp, which the stack access after them moves: `(code, step of rsp)`.
#[rustfmt::skip]
const STACK_POINTER_RECORDS: &[(&[u8], i64)] = &[
    (&[0x48, 0x83, 0xc4, 0x08], 8),     // add rsp, 8
    (&[0x48, 0x83, 0xec, 0x40], -0x40), // sub rsp, 0x40
    (&[0x48, 0x01, 0xcc], 0x18),        // add rsp, rcx
    (&[0x48, 0x29, 0xcc], -0x18),       // sub rsp, rcx
    (&[0x48, 0x39, 0xcc], 0),           // cmp rsp, rcx
    (&[0x48, 0x85, 0xe4], 0),           // test rsp, rsp
];

/// Runs every record of `STACK_POINTER_RECORDS`, `access` with rsp (and rbp) at `stack`, one jcc
/// of each pair of conditions and an add. The add replaces the record, so it is one worth
/// deferring. The TLB is cold, so the access takes its slow path.
fn check_stack_pointer_records(access: &[u8], stack: u64, faults: bool) {
    use super::diff_memory::layout_setup;
    const COUNT: u64 = 0x18;
    let mut reader = Vec::new();
    for condition in (0..16).step_by(2) {
        // jcc +7; lea r9, [r9 + (1 << condition)]
        reader.extend([0x70 | condition, 0x07, 0x4d, 0x8d, 0x89]);
        reader.extend((1u32 << condition).to_le_bytes());
    }
    reader.extend([0x48, 0x01, 0xd8, HLT]); // add rax, rbx
    for &(producer, step) in STACK_POINTER_RECORDS {
        let code = [producer, access, &reader].concat();
        for stale_flags in [0, ARITH] {
            let result = run_serialized(&code, |harness| {
                layout_setup(harness);
                harness.cpu.gpr[RCX] = COUNT;
                harness.cpu.gpr[RSP] = stack.wrapping_add_signed(-step);
                harness.cpu.gpr[RBP] = stack;
                harness.cpu.set_lazy_flags(LazyFlagsOp::Eflags, 8, 0, 0, 0);
                harness.cpu.eflags = harness.cpu.eflags & !ARITH | stale_flags;
            });
            let context =
                format!("{producer:02x?} then {access:02x?} at {stack:#x}, flags {stale_flags:#x}");
            assert_eq!(
                matches!(result.interpreter_stop, Stop::Fault { .. }),
                faults,
                "{context}: {:?}",
                result.interpreter_stop
            );
            if let Some(difference) = difference_in(&result, HOT_RAM) {
                panic!("{context}: {difference}");
            }
        }
    }
}

#[rustfmt::skip]
const PUSHES: &[&[u8]] = &[
    &[0x57],                         // push rdi
    &[0x54],                         // push rsp
    &[0x41, 0x54, 0x41, 0x55],       // push r12; push r13
    &[0x6a, 0x05],                   // push 5
    &[0xff, 0x33],                   // push qword [rbx]
    &[0x9c],                         // pushfq
    &[0xe8, 0x00, 0x00, 0x00, 0x00], // call +0
    &[0xc8, 0x08, 0x00, 0x00],       // enter 8, 0
    &[0x48, 0x89, 0x3c, 0x24],       // mov [rsp], rdi
    &[0x48, 0x87, 0x24, 0x24],       // xchg [rsp], rsp
    &[0x48, 0x01, 0x24, 0x24],       // add [rsp], rsp
    &[0x48, 0x0f, 0xb1, 0x24, 0x24], // cmpxchg [rsp], rsp
];
#[rustfmt::skip]
const POPS: &[&[u8]] = &[
    &[0x5a],                   // pop rdx
    &[0x5c],                   // pop rsp
    &[0x41, 0x5c, 0x41, 0x5d], // pop r12; pop r13
    &[0xc9],                   // leave
    &[0x48, 0x8b, 0x24, 0x24], // mov rsp, [rsp]
    &[0x48, 0x03, 0x24, 0x24], // add rsp, [rsp]
];

/// The fault's frame holds the flags of the instruction before the push.
#[test]
fn a_faulting_stack_access_reports_the_flags_of_the_rsp_arithmetic_before_it() {
    use super::diff_memory::{READ_ONLY, RW_BEFORE_UNMAPPED};
    const ABSENT: u64 = RW_BEFORE_UNMAPPED + 0x1000;
    for push in PUSHES {
        check_stack_pointer_records(push, READ_ONLY + 0x800, true);
        check_stack_pointer_records(push, ABSENT + 0x800, true);
    }
    for pop in POPS {
        check_stack_pointer_records(pop, ABSENT + 0x800, true);
    }
}

/// A slow path that succeeds, in a page the TLB does not have and in the code's own, comes back
/// with the flags the fast path would have.
#[test]
fn a_stack_access_on_its_slow_path_keeps_the_flags_of_the_rsp_arithmetic_before_it() {
    use super::diff_memory::RW_AFTER_READ_ONLY;
    const PAGE: u64 = 4096;
    let own_page = (CODE_BASE & !(PAGE - 1)) + 0x800;
    for access in PUSHES.iter().chain(POPS) {
        check_stack_pointer_records(access, RW_AFTER_READ_ONLY + 0x800, false);
        check_stack_pointer_records(access, own_page, false);
    }
}
