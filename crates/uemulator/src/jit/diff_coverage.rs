//! Instructions a real boot sent to the interpreter (`helper_exec`) until they were lowered on
//! every backend: each case runs against the interpreter, and `lowered` checks that the inline
//! path is the one taken, because a fallback agrees with the interpreter by construction.

use super::diff_evex::{FILLINGS, setup, warmed};
use super::diff_tests::*;
use crate::testkit::*;

/// Runs each snippet (a TLB warm-up, then the code, then `hlt`) against the interpreter over the
/// AVX-512 register fillings, so vector, opmask and general registers all hold varied values.
fn run_table(table: &[(&str, &[u8])]) {
    for (name, code) in table {
        let code = warmed(&[code, &[0xf4][..]].concat());
        for filling in 0..FILLINGS {
            let result =
                std::panic::catch_unwind(|| check_with(&code, |harness| setup(harness, filling)));
            if let Err(panic) = result {
                eprintln!("case `{name}`, filling {filling}");
                std::panic::resume_unwind(panic);
            }
        }
    }
}

/// Fails if any of `instructions`, each run a few times after the TLB warm-up, reaches the
/// interpreter on this backend.
#[cfg(feature = "jit")]
fn assert_lowered(instructions: &[&[u8]]) {
    const REPEATS: usize = 3;
    let mut missed = Vec::new();
    for instruction in instructions {
        let code = warmed(&[instruction.repeat(REPEATS), vec![0xf4]].concat());
        let mut harness = Harness::new(&code);
        if !harness.enable_jit() {
            return;
        }
        setup(&mut harness, 1);
        harness.cpu.helper_histogram = Some(Default::default());
        assert_eq!(harness.run(1000), Stop::Halted, "{instruction:x?}");
        let key = crate::cpu::decode::decode(instruction)
            .unwrap()
            .histogram_key();
        if harness
            .cpu
            .helper_histogram
            .as_ref()
            .unwrap()
            .get(&key)
            .is_some()
        {
            missed.push(*instruction);
        }
    }
    assert!(missed.is_empty(), "through the interpreter: {missed:x?}");
}

/// movzx/movsx from ah, ch, dh and bh (no REX), which the native generators used to refuse.
const HIGH_BYTE_EXTENDS: &[(&str, &[u8])] = &[
    ("movzx eax, ah", &[0x0f, 0xb6, 0xc4]),
    ("movzx ebp, bh", &[0x0f, 0xb6, 0xef]),
    ("movsx edx, ch", &[0x0f, 0xbe, 0xd5]),
    ("movzx eax, al", &[0x0f, 0xb6, 0xc0]),
    ("movzx esp, dh", &[0x0f, 0xb6, 0xe6]),
];

/// adcx and adox: alone, after flag writers of every lazy kind, interleaved the way bignum code
/// runs them, and followed by readers of the flags they keep and replace.
const CARRY_CHAINS: &[(&str, &[u8])] = &[
    // adcx rax, rbx | adcx eax, ebx
    ("adcx64", &[0x66, 0x48, 0x0f, 0x38, 0xf6, 0xc3]),
    ("adcx32", &[0x66, 0x0f, 0x38, 0xf6, 0xc3]),
    // adox r8, [rbx] | adox eax, [rbx+8]
    ("adox64 mem", &[0xf3, 0x4c, 0x0f, 0x38, 0xf6, 0x03]),
    ("adox32 mem", &[0xf3, 0x0f, 0x38, 0xf6, 0x43, 0x08]),
    // add rax, rbx; adcx rcx, rdx; adox rsi, rdi; adcx r8, r9; adox r10, r11
    (
        "after add",
        &[
            0x48, 0x01, 0xd8, 0x66, 0x48, 0x0f, 0x38, 0xf6, 0xca, 0xf3, 0x48, 0x0f, 0x38, 0xf6,
            0xf7, 0x66, 0x4d, 0x0f, 0x38, 0xf6, 0xc1, 0xf3, 0x4d, 0x0f, 0x38, 0xf6, 0xd3,
        ],
    ),
    // xor eax, eax; adcx rcx, [rbx]; adox rdx, [rbx+8]; adcx rcx, [rbx+16]; adox rdx, [rbx+24]
    (
        "after xor",
        &[
            0x31, 0xc0, 0x66, 0x48, 0x0f, 0x38, 0xf6, 0x0b, 0xf3, 0x48, 0x0f, 0x38, 0xf6, 0x53,
            0x08, 0x66, 0x48, 0x0f, 0x38, 0xf6, 0x4b, 0x10, 0xf3, 0x48, 0x0f, 0x38, 0xf6, 0x53,
            0x18,
        ],
    ),
    // sub rax, rbx; dec rcx; adox rdx, rsi; setc al; seto ah; sets bl; setz bh; setp cl
    (
        "after dec, read back",
        &[
            0x48, 0x29, 0xd8, 0x48, 0xff, 0xc9, 0xf3, 0x48, 0x0f, 0x38, 0xf6, 0xd6, 0x0f, 0x92,
            0xc0, 0x0f, 0x90, 0xc4, 0x0f, 0x98, 0xc3, 0x0f, 0x94, 0xc7, 0x0f, 0x9a, 0xc1,
        ],
    ),
    // stc; adcx rax, r10 (r10 = all ones: carry through every bit); jc +2; inc ebx; adcx eax, eax
    (
        "carry through",
        &[
            0xf9, 0x66, 0x49, 0x0f, 0x38, 0xf6, 0xc2, 0x72, 0x02, 0xff, 0xc3, 0x66, 0x0f, 0x38,
            0xf6, 0xc0,
        ],
    ),
    // shl rax, 1 (SzpCfOf record); adox rbx, rcx; cmovo edx, esi; adcx rbx, rcx; cmovc edi, esp
    (
        "after shift",
        &[
            0x48, 0xd1, 0xe0, 0xf3, 0x48, 0x0f, 0x38, 0xf6, 0xd9, 0x0f, 0x40, 0xd6, 0x66, 0x48,
            0x0f, 0x38, 0xf6, 0xd9, 0x0f, 0x42, 0xfc,
        ],
    ),
];

/// mulx: both widths, a memory source, the destinations aliasing each other and rdx.
const MULX: &[(&str, &[u8])] = &[
    ("mulx rax, rbx, rcx", &[0xc4, 0xe2, 0xe3, 0xf6, 0xc1]),
    ("mulx edx, ebx, [rbx]", &[0xc4, 0xe2, 0x63, 0xf6, 0x13]),
    ("mulx r9, r9, r10", &[0xc4, 0x42, 0xb3, 0xf6, 0xca]),
    ("mulx rcx, rdx, rdx", &[0xc4, 0xe2, 0xeb, 0xf6, 0xca]),
    // cmp rax, rbx; mulx rsi, rdi, r8; jb +2; inc ecx (the flags of the cmp survive)
    (
        "flags survive",
        &[
            0x48, 0x39, 0xd8, 0xc4, 0xc2, 0xc3, 0xf6, 0xf0, 0x72, 0x02, 0xff, 0xc1,
        ],
    ),
];

/// rorx: both widths, counts of 0, 1 and past the width (masked), a memory source, an extended
/// register, and a guest flag that has to survive it.
const RORX: &[(&str, &[u8])] = &[
    ("rorx rax, rcx, 5", &[0xc4, 0xe3, 0xfb, 0xf0, 0xc1, 0x05]),
    ("rorx eax, ecx, 3", &[0xc4, 0xe3, 0x7b, 0xf0, 0xc1, 0x03]),
    ("rorx rdx, rbx, 0", &[0xc4, 0xe3, 0xfb, 0xf0, 0xd3, 0x00]),
    ("rorx edx, ebx, 33", &[0xc4, 0xe3, 0x7b, 0xf0, 0xd3, 0x21]),
    ("rorx rsi, rdi, 65", &[0xc4, 0xe3, 0xfb, 0xf0, 0xf7, 0x41]),
    ("rorx r13, r14, 14", &[0xc4, 0x43, 0xfb, 0xf0, 0xee, 0x0e]),
    ("rorx rax, [rbx], 18", &[0xc4, 0xe3, 0xfb, 0xf0, 0x03, 0x12]),
    (
        "rorx ecx, [rbx+4], 7",
        &[0xc4, 0xe3, 0x7b, 0xf0, 0x4b, 0x04, 0x07],
    ),
    // cmp rax, rbx; rorx rsi, rdi, 41; jb +2; inc ecx (the flags of the cmp survive)
    (
        "flags survive",
        &[
            0x48, 0x39, 0xd8, 0xc4, 0xe3, 0xfb, 0xf0, 0xf7, 0x29, 0x72, 0x02, 0xff, 0xc1,
        ],
    ),
];

/// movd/movq between xmm and general registers or memory.
const MOVD: &[(&str, &[u8])] = &[
    ("movq xmm1, rax", &[0x66, 0x48, 0x0f, 0x6e, 0xc8]),
    ("movd xmm2, ecx", &[0x66, 0x0f, 0x6e, 0xd1]),
    ("movq rax, xmm3", &[0x66, 0x48, 0x0f, 0x7e, 0xd8]),
    ("movd ecx, xmm4", &[0x66, 0x0f, 0x7e, 0xe1]),
    ("movq xmm5, [rbx]", &[0x66, 0x48, 0x0f, 0x6e, 0x2b]),
    ("movd xmm5, [rbx+4]", &[0x66, 0x0f, 0x6e, 0x6b, 0x04]),
    ("movd [rbx+4], xmm6", &[0x66, 0x0f, 0x7e, 0x73, 0x04]),
    ("movq [rbx], xmm7", &[0x66, 0x48, 0x0f, 0x7e, 0x3b]),
    ("movd xmm9, r10d", &[0x66, 0x45, 0x0f, 0x6e, 0xca]),
    ("movq r15, xmm14", &[0x66, 0x4d, 0x0f, 0x7e, 0xf7]),
];

#[test]
fn high_byte_extends_match_the_interpreter() {
    run_table(HIGH_BYTE_EXTENDS);
}

#[test]
fn carry_chains_match_the_interpreter() {
    run_table(CARRY_CHAINS);
}

#[test]
fn mulx_matches_the_interpreter() {
    run_table(MULX);
}

/// Rotates whose CF and OF a later register-only instruction of the block replaces
/// (`flags_dead_after`), so the generators skip the flag merge, beside ones whose flags are read
/// first or reach the end of the block.
const ROTATES_BEFORE_A_FLAG_WRITER: &[(&str, &[u8])] = &[
    ("rol eax, 7; xor ecx, edx", &[0xc1, 0xc0, 0x07, 0x31, 0xd1]),
    (
        "ror rax, cl; add rbx, rsi",
        &[0x48, 0xd3, 0xc8, 0x48, 0x01, 0xf3],
    ),
    (
        "rol word [rbx], 3; sub eax, eax",
        &[0x66, 0xc1, 0x03, 0x03, 0x29, 0xc0],
    ),
    (
        "rol eax, 5; mov ebx, ecx; and eax, edx",
        &[0xc1, 0xc0, 0x05, 0x89, 0xcb, 0x21, 0xd0],
    ),
    ("ror bl, 1; cmp eax, ebx", &[0xd0, 0xcb, 0x39, 0xd8]),
    // adc reads the rotate's CF before the xor writes it
    (
        "rol eax, 3; adc ebx, ecx; xor ecx, edx",
        &[0xc1, 0xc0, 0x03, 0x11, 0xcb, 0x31, 0xd1],
    ),
    // a memory xor can fault, and the fault frame holds the rotate's flags
    (
        "rol eax, 3; xor [rbx], eax; xor ecx, edx",
        &[0xc1, 0xc0, 0x03, 0x31, 0x03, 0x31, 0xd1],
    ),
    (
        "rol rax, 9 at the end of the block",
        &[0x48, 0xc1, 0xc0, 0x09],
    ),
];

#[test]
fn rotates_whose_flags_are_overwritten_match_the_interpreter() {
    run_table(ROTATES_BEFORE_A_FLAG_WRITER);
}

#[test]
fn rorx_matches_the_interpreter() {
    run_table(RORX);
}

/// vvvv other than 1111 is #UD; the inline path must leave that to the interpreter.
#[test]
fn rorx_with_a_vvvv_register_faults_like_the_interpreter() {
    // rorx rax, rcx, 5 with VEX.vvvv = 0001 (stored inverted, 1110)
    let code = warmed(&[0xc4, 0xe3, 0xf3, 0xf0, 0xc1, 0x05, 0xf4]);
    let result = run_checked(&code, |harness| setup(harness, 1));
    assert!(
        matches!(result.interpreter_stop, Stop::Fault { vector: 6, .. }),
        "{:?}",
        result.interpreter_stop
    );
}

#[test]
fn movd_matches_the_interpreter() {
    run_table(MOVD);
}

/// Without the SSE gate open (CR4.OSFXSR clear) movd raises #UD in the interpreter, and the
/// inline path must leave it to it.
#[test]
fn movd_without_osfxsr_faults_like_the_interpreter() {
    for (name, code) in MOVD {
        let code = warmed(&[code, &[0xf4][..]].concat());
        let result = run_checked(&code, |harness| {
            setup(harness, 1);
            harness.cpu.cr4 &= !(1 << 9);
        });
        assert!(
            matches!(result.interpreter_stop, Stop::Fault { .. }),
            "{name}: {:?}",
            result.interpreter_stop
        );
    }
}

/// Every form above reaches its inline path (the diff tests cannot tell).
#[test]
#[cfg(feature = "jit")]
fn the_new_forms_run_without_the_interpreter() {
    let single: Vec<&[u8]> = [
        HIGH_BYTE_EXTENDS,
        &MULX[..4],
        &RORX[..8],
        MOVD,
        &CARRY_CHAINS[..4],
    ]
    .iter()
    .flat_map(|table| table.iter().map(|(_, code)| *code))
    .collect();
    assert_lowered(&single);
}

/// Unaligned vector loads and stores, which glibc's string functions are full of.
#[cfg(all(feature = "jit", any(target_arch = "aarch64", target_arch = "x86_64")))]
const UNALIGNED_VECTORS: &[&[u8]] = &[
    // vmovdqu64 zmm1, [rbx+3] | vmovdqu64 [rbx+69], zmm2
    &[0x62, 0xf1, 0xfe, 0x48, 0x6f, 0x8b, 0x03, 0x00, 0x00, 0x00],
    &[0x62, 0xf1, 0xfe, 0x48, 0x7f, 0x93, 0x45, 0x00, 0x00, 0x00],
    // movdqu xmm1, [rbx+1] | movdqu [rbx+9], xmm2
    &[0xf3, 0x0f, 0x6f, 0x4b, 0x01],
    &[0xf3, 0x0f, 0x7f, 0x53, 0x09],
    // vmovdqu ymm3, [rbx+7] | vmovdqu [rbx+13], ymm4 | vpcmpeqb k1, zmm5, [rbx+11]
    &[0xc5, 0xfe, 0x6f, 0x5b, 0x07],
    &[0xc5, 0xfe, 0x7f, 0x63, 0x0d],
    &[0x62, 0xf1, 0x55, 0x48, 0x74, 0x8b, 0x0b, 0x00, 0x00, 0x00],
    // movlpd xmm1, [rbx+3] | movsd [rbx+5], xmm2
    &[0x66, 0x0f, 0x12, 0x4b, 0x03],
    &[0xf2, 0x0f, 0x11, 0x53, 0x05],
];

/// With threads the native generators order every access (`ordered_memory`) and send misaligned
/// ones of up to 8 bytes to the interpreter (`ldar`/`stlr` need natural alignment). Wider ones
/// are plain vector or pair accesses with a barrier and must stay inline at any alignment, and
/// still agree with the interpreter.
#[test]
#[cfg(all(feature = "jit", any(target_arch = "aarch64", target_arch = "x86_64")))]
fn unaligned_vectors_stay_inline_with_ordered_memory() {
    const REPEATS: usize = 3;
    for instruction in UNALIGNED_VECTORS {
        let code = warmed(&[instruction.repeat(REPEATS), vec![0xf4]].concat());
        let mut interpreter = Harness::new(&code);
        setup(&mut interpreter, 1);
        interpreter.cpu.ordered_memory = true;
        assert_eq!(interpreter.run(1000), Stop::Halted, "{instruction:x?}");
        let mut jitted = Harness::new(&code);
        if !jitted.enable_jit() {
            return;
        }
        setup(&mut jitted, 1);
        jitted.cpu.ordered_memory = true;
        jitted.cpu.jit.as_mut().unwrap().set_ordered_memory(true);
        jitted.cpu.helper_histogram = Some(Default::default());
        assert_eq!(jitted.run(1000), Stop::Halted, "{instruction:x?}");
        assert_eq!(
            jitted.snapshot(),
            interpreter.snapshot(),
            "{instruction:x?}"
        );
        assert_eq!(
            jitted.read(SCRATCH, 0x1000),
            interpreter.read(SCRATCH, 0x1000),
            "{instruction:x?}"
        );
        let key = crate::cpu::decode::decode(instruction)
            .unwrap()
            .histogram_key();
        let interpreted = jitted.cpu.helper_histogram.as_ref().unwrap().get(&key);
        assert_eq!(interpreted, None, "{instruction:x?}");
    }
}

/// Misaligned general-register accesses with threads' ordering: inside one 16-byte granule they
/// may stay inline where the host's `ldapr`/`stlr` take them (FEAT_LSE2, `host_has_lse2`), and
/// across one they must go to the interpreter (the host faults). Both agree with it either way,
/// for every base alignment.
#[test]
#[cfg(all(feature = "jit", any(target_arch = "aarch64", target_arch = "x86_64")))]
fn misaligned_scalar_accesses_match_the_interpreter_with_ordered_memory() {
    // mov rax, [rbx+3]; mov [rbx+5], rcx; mov edx, [rbx+13]; mov [rbx+15], si
    // add [rbx+9], edi; mov r8w, [rbx+17]; mov [rbx+30], rax; mov r9, [rbx+33]; hlt
    const MISALIGNED: [u8; 32] = [
        0x48, 0x8b, 0x43, 0x03, 0x48, 0x89, 0x4b, 0x05, 0x8b, 0x53, 0x0d, 0x66, 0x89, 0x73, 0x0f,
        0x01, 0x7b, 0x09, 0x66, 0x44, 0x8b, 0x43, 0x11, 0x48, 0x89, 0x43, 0x1e, 0x4c, 0x8b, 0x4b,
        0x21, 0xf4,
    ];
    const BASE_SHIFTS: u64 = 16;
    let code = warmed(&MISALIGNED);
    for shift in 0..BASE_SHIFTS {
        let prepare = |harness: &mut Harness| {
            setup(harness, 1);
            harness.cpu.gpr[3] += shift;
            harness.cpu.ordered_memory = true;
        };
        let mut interpreter = Harness::new(&code);
        prepare(&mut interpreter);
        assert_eq!(interpreter.run(1000), Stop::Halted, "shift {shift}");
        let mut jitted = Harness::new(&code);
        if !jitted.enable_jit() {
            return;
        }
        prepare(&mut jitted);
        jitted.cpu.jit.as_mut().unwrap().set_ordered_memory(true);
        assert_eq!(jitted.run(1000), Stop::Halted, "shift {shift}");
        assert_eq!(jitted.snapshot(), interpreter.snapshot(), "shift {shift}");
        assert_eq!(
            jitted.read(SCRATCH, 0x1000),
            interpreter.read(SCRATCH, 0x1000),
            "shift {shift}"
        );
    }
}

/// Like `run_table` for snippets put together from pieces; with `may_fault` a snippet may also
/// end in an exception (a #DE), as long as both engines raise the same one at the same place.
fn run_cases(cases: &[(&str, Vec<u8>)], may_fault: bool) {
    for (name, code) in cases {
        let code = warmed(&[code, &[0xf4][..]].concat());
        for filling in 0..FILLINGS {
            let result = std::panic::catch_unwind(|| {
                let result = run_checked(&code, |harness| setup(harness, filling));
                assert!(
                    matches!(result.interpreter_stop, Stop::Halted)
                        || may_fault && matches!(result.interpreter_stop, Stop::Fault { .. }),
                    "{:?}",
                    result.interpreter_stop
                );
            });
            if let Err(panic) = result {
                eprintln!("case `{name}`, filling {filling}");
                std::panic::resume_unwind(panic);
            }
        }
    }
}

const XOR_EDX: &[u8] = &[0x31, 0xd2];
const CQO: &[u8] = &[0x48, 0x99];
const CDQ: &[u8] = &[0x99];
/// cmp rax, rbx: a lazy flag record for what follows to keep or replace.
const CMP_RAX_RBX: &[u8] = &[0x48, 0x39, 0xd8];
/// setc al; setz ah; sets bl; seto bh; setp cl: every arithmetic flag but AF into registers.
const READ_FLAGS: &[u8] = &[
    0x0f, 0x92, 0xc0, 0x0f, 0x94, 0xc4, 0x0f, 0x98, 0xc3, 0x0f, 0x90, 0xc7, 0x0f, 0x9a, 0xc1,
];

fn cat(pieces: &[&[u8]]) -> Vec<u8> {
    pieces.concat()
}

fn divisions() -> Vec<(&'static str, Vec<u8>)> {
    let div_rcx: &[u8] = &[0x48, 0xf7, 0xf1];
    let div_ecx: &[u8] = &[0xf7, 0xf1];
    let idiv_rcx: &[u8] = &[0x48, 0xf7, 0xf9];
    let idiv_ecx: &[u8] = &[0xf7, 0xf9];
    let mov_rcx_minus_one: &[u8] = &[0x48, 0xc7, 0xc1, 0xff, 0xff, 0xff, 0xff];
    let mov_ecx_minus_one: &[u8] = &[0xb9, 0xff, 0xff, 0xff, 0xff];
    vec![
        ("div rcx", cat(&[XOR_EDX, div_rcx])),
        ("div ecx", cat(&[XOR_EDX, div_ecx])),
        // div qword [rbx] | div dword [rbx+8] (the seeded memory may be zero: #DE)
        ("div mem64", cat(&[XOR_EDX, &[0x48, 0xf7, 0x33]])),
        ("div mem32", cat(&[XOR_EDX, &[0xf7, 0x73, 0x08]])),
        ("idiv rcx", cat(&[CQO, idiv_rcx])),
        ("idiv ecx", cat(&[CDQ, idiv_ecx])),
        // idiv qword [rbx] | idiv dword [rbx+4]
        ("idiv mem64", cat(&[CQO, &[0x48, 0xf7, 0x3b]])),
        ("idiv mem32", cat(&[CDQ, &[0xf7, 0x7b, 0x04]])),
        // rdx as seeded is neither zero nor the sign of rax: 128-bit dividends, and #DE
        ("div rcx, 128-bit dividend", div_rcx.to_vec()),
        ("idiv rcx, 128-bit dividend", idiv_rcx.to_vec()),
        // mov rdx, 1; div r10 (r10 = all ones): a 128-bit dividend whose quotient fits
        (
            "div r10, wide but fits",
            cat(&[
                &[0x48, 0xc7, 0xc2, 0x01, 0x00, 0x00, 0x00],
                &[0x49, 0xf7, 0xf2],
            ]),
        ),
        // mov edx, 3; div ecx (4): fits; mov edx, 1; mov ecx, 1; div ecx: does not
        ("div ecx, edx set", cat(&[&[0xba, 0x03, 0, 0, 0], div_ecx])),
        (
            "div ecx, overflow",
            cat(&[&[0xba, 0x01, 0, 0, 0], &[0xb9, 0x01, 0, 0, 0], div_ecx]),
        ),
        // mov rax, i64::MIN; cqo; mov rcx, -1; idiv rcx
        (
            "idiv rcx, MIN / -1",
            cat(&[
                &[0x48, 0xb8, 0, 0, 0, 0, 0, 0, 0, 0x80],
                CQO,
                mov_rcx_minus_one,
                idiv_rcx,
            ]),
        ),
        // mov eax, 0x80000000; cdq; mov ecx, -1; idiv ecx
        (
            "idiv ecx, MIN / -1",
            cat(&[&[0xb8, 0, 0, 0, 0x80], CDQ, mov_ecx_minus_one, idiv_ecx]),
        ),
        // mov rax, -7; cqo; mov rcx, 2; idiv rcx (rounds toward zero)
        (
            "idiv rcx, negative",
            cat(&[
                &[0x48, 0xc7, 0xc0, 0xf9, 0xff, 0xff, 0xff],
                CQO,
                &[0x48, 0xc7, 0xc1, 0x02, 0, 0, 0],
                idiv_rcx,
            ]),
        ),
        // div rcx by zero: xor edx, edx; xor ecx, ecx; div rcx
        ("div by zero", cat(&[XOR_EDX, &[0x31, 0xc9], div_rcx])),
        // the flags survive: cmp rax, rbx; xor edx, edx is a writer, so read them after a div
        (
            "flags after div",
            cat(&[XOR_EDX, CMP_RAX_RBX, div_rcx, READ_FLAGS]),
        ),
    ]
}

/// The byte and word forms: ax by r/m8 (quotient to al, remainder to ah) and dx:ax by r/m16
/// (to ax and dx), each merged into the registers' other bits.
fn narrow_divisions() -> Vec<(&'static str, Vec<u8>)> {
    let div_cl: &[u8] = &[0xf6, 0xf1];
    let idiv_cl: &[u8] = &[0xf6, 0xf9];
    let div_cx: &[u8] = &[0x66, 0xf7, 0xf1];
    let idiv_cx: &[u8] = &[0x66, 0xf7, 0xf9];
    // movzx eax, al; or cl, 1: a dividend below 256 by a divisor that is not zero, which fits
    let small_byte: &[u8] = &[0x0f, 0xb6, 0xc0, 0x80, 0xc9, 0x01];
    // movzx eax, ax; xor edx, edx; or cx, 1: the same for words
    let small_word: &[u8] = &[0x0f, 0xb7, 0xc0, 0x31, 0xd2, 0x66, 0x83, 0xc9, 0x01];
    // movsx eax, al; or cl, 1 | cwd; or cx, 1: signed, which fits unless the divisor is -1
    let signed_byte: &[u8] = &[0x0f, 0xbe, 0xc0, 0x80, 0xc9, 0x01];
    let signed_word: &[u8] = &[0x66, 0x99, 0x66, 0x83, 0xc9, 0x01];
    let mov_ax = |value: u16| -> Vec<u8> { cat(&[&[0x66, 0xb8], &value.to_le_bytes()]) };
    let mov_cx = |value: u16| -> Vec<u8> { cat(&[&[0x66, 0xb9], &value.to_le_bytes()]) };
    let mov_dx = |value: u16| -> Vec<u8> { cat(&[&[0x66, 0xba], &value.to_le_bytes()]) };
    vec![
        // as seeded: mostly #DE, which must be raised the same way
        ("div cl", div_cl.to_vec()),
        ("idiv cl", idiv_cl.to_vec()),
        ("div cx", div_cx.to_vec()),
        ("idiv cx", idiv_cx.to_vec()),
        ("div cl, fits", cat(&[small_byte, div_cl])),
        ("idiv cl, signed", cat(&[signed_byte, idiv_cl])),
        ("div cx, fits", cat(&[small_word, div_cx])),
        ("idiv cx, signed", cat(&[signed_word, idiv_cx])),
        // div ch | idiv bh | div dh: high-byte divisors (no REX)
        ("div ch", cat(&[small_byte, &[0xf6, 0xf5]])),
        ("idiv bh", cat(&[signed_byte, &[0xf6, 0xff]])),
        ("div dh", cat(&[small_byte, &[0xf6, 0xf6]])),
        // div ah: ax by its own high byte, always #DE (zero, or a quotient of at least 256)
        ("div ah", cat(&[small_byte, &[0xf6, 0xf4]])),
        // div sil | idiv spl | div r10b: with REX these are low bytes, not dh/ah
        ("div sil", cat(&[small_byte, &[0x40, 0xf6, 0xf6]])),
        ("idiv spl", cat(&[signed_byte, &[0x40, 0xf6, 0xfc]])),
        ("div r10b", cat(&[small_byte, &[0x41, 0xf6, 0xf2]])),
        // div r9w | idiv r9w
        ("div r9w", cat(&[small_word, &[0x66, 0x41, 0xf7, 0xf1]])),
        ("idiv r9w", cat(&[signed_word, &[0x66, 0x41, 0xf7, 0xf9]])),
        // div byte [rbx] | idiv byte [rbx+8] | div word [rbx+2] | idiv word [rbx+6]
        ("div mem8", cat(&[small_byte, &[0xf6, 0x33]])),
        ("idiv mem8", cat(&[signed_byte, &[0xf6, 0x7b, 0x08]])),
        ("div mem16", cat(&[small_word, &[0x66, 0xf7, 0x73, 0x02]])),
        ("idiv mem16", cat(&[signed_word, &[0x66, 0xf7, 0x7b, 0x06]])),
        // mov ax, 0xfeff; mov cl, 0xff: the largest quotient that fits, 0xff remainder 0xfe
        (
            "div cl, largest quotient",
            cat(&[&mov_ax(0xfeff), &[0xb1, 0xff], div_cl]),
        ),
        // ax = 0x100 by 1: a quotient of 256, #DE
        (
            "div cl, overflow",
            cat(&[&mov_ax(0x100), &[0xb1, 0x01], div_cl]),
        ),
        // xor ecx, ecx: by zero
        ("div cl by zero", cat(&[&[0x31, 0xc9], div_cl])),
        ("idiv cl by zero", cat(&[&[0x31, 0xc9], idiv_cl])),
        ("div cx by zero", cat(&[&[0x31, 0xc9], div_cx])),
        ("idiv cx by zero", cat(&[&[0x31, 0xc9], idiv_cx])),
        // -128 by -1: 128, #DE; -128 by 1 fits; 0x8000 (-32768) by 2: -16384, #DE
        (
            "idiv cl, -128 / -1",
            cat(&[&mov_ax(0xff80), &[0xb1, 0xff], idiv_cl]),
        ),
        (
            "idiv cl, -128 / 1",
            cat(&[&mov_ax(0xff80), &[0xb1, 0x01], idiv_cl]),
        ),
        (
            "idiv cl, -32768 / 2",
            cat(&[&mov_ax(0x8000), &[0xb1, 0x02], idiv_cl]),
        ),
        // -7 by 2: -3 remainder -1 (rounds toward zero); 7 by -2: -3 remainder 1
        (
            "idiv cl, negative",
            cat(&[&mov_ax(0xfff9), &[0xb1, 0x02], idiv_cl]),
        ),
        (
            "idiv cl, negative divisor",
            cat(&[&mov_ax(7), &[0xb1, 0xfe], idiv_cl]),
        ),
        // dx:ax = 0x0003_xxxx by 4 fits; 0x0001_xxxx by 1 does not
        ("div cx, dx set", cat(&[&mov_dx(3), &mov_cx(4), div_cx])),
        ("div cx, overflow", cat(&[&mov_dx(1), &mov_cx(1), div_cx])),
        // dx:ax = 0xffff_fffe by 0xffff: 0xffff remainder 0xfffe, the largest that fits
        (
            "div cx, largest quotient",
            cat(&[&mov_dx(0xffff), &mov_ax(0xfffe), &mov_cx(0xffff), div_cx]),
        ),
        // -32768 by -1 (cwd): 32768, #DE; dx:ax = -2^31 by -1: 2^31, #DE; -32768 by 1 fits
        (
            "idiv cx, -32768 / -1",
            cat(&[&mov_ax(0x8000), &[0x66, 0x99], &mov_cx(0xffff), idiv_cx]),
        ),
        (
            "idiv cx, -2^31 / -1",
            cat(&[&mov_dx(0x8000), &mov_ax(0), &mov_cx(0xffff), idiv_cx]),
        ),
        (
            "idiv cx, -32768 / 1",
            cat(&[&mov_ax(0x8000), &[0x66, 0x99], &mov_cx(1), idiv_cx]),
        ),
        // dx:ax = -7 by 2
        (
            "idiv cx, negative",
            cat(&[&mov_dx(0xffff), &mov_ax(0xfff9), &mov_cx(2), idiv_cx]),
        ),
        // the flags of the cmp survive both widths
        (
            "flags after div cl",
            cat(&[CMP_RAX_RBX, &mov_ax(100), &[0xb1, 0x03], div_cl, READ_FLAGS]),
        ),
        (
            "flags after idiv cx",
            cat(&[
                CMP_RAX_RBX,
                &mov_dx(0xffff),
                &mov_ax(0xff00),
                &mov_cx(3),
                idiv_cx,
                READ_FLAGS,
            ]),
        ),
    ]
}

/// bt/bts/btr/btc in every form, between a flag writer and readers of all the flags.
const BIT_TESTS: &[(&str, &[u8])] = &[
    ("bt rax, rcx", &[0x48, 0x0f, 0xa3, 0xc8]),
    ("bt eax, 33", &[0x0f, 0xba, 0xe0, 0x21]),
    ("bts rbx, 63", &[0x48, 0x0f, 0xba, 0xeb, 0x3f]),
    ("btr rdx, rsi", &[0x48, 0x0f, 0xb3, 0xf2]),
    ("btc ecx, edi", &[0x0f, 0xbb, 0xf9]),
    ("bt [rbx], rcx", &[0x48, 0x0f, 0xa3, 0x0b]),
    ("bts [rbx+16], esi", &[0x0f, 0xab, 0x73, 0x10]),
    ("btr [rbx+64], 5", &[0x48, 0x0f, 0xba, 0x73, 0x40, 0x05]),
    ("btc [rbx], 31", &[0x0f, 0xba, 0x3b, 0x1f]),
    (
        "bt [rbx+256], eax",
        &[0x0f, 0xa3, 0x83, 0x00, 0x01, 0x00, 0x00],
    ),
];

fn bit_tests() -> Vec<(&'static str, Vec<u8>)> {
    // mov rcx, -100 and mov esi, -3: negative offsets reach below the address
    let negative_offsets: &[u8] = &[
        0x48, 0xc7, 0xc1, 0x9c, 0xff, 0xff, 0xff, 0xbe, 0xfd, 0xff, 0xff, 0xff,
    ];
    BIT_TESTS
        .iter()
        .flat_map(|(name, code)| {
            [
                (*name, cat(&[CMP_RAX_RBX, code, READ_FLAGS])),
                (*name, cat(&[negative_offsets, code, READ_FLAGS])),
                (*name, cat(&[code, code])),
            ]
        })
        .collect()
}

/// leave, bswap and xchg between registers.
const MISC_INTEGER: &[(&str, &[u8])] = &[
    ("leave", &[0xc9]),
    ("bswap eax", &[0x0f, 0xc8]),
    ("bswap r9", &[0x49, 0x0f, 0xc9]),
    ("xchg rax, rcx", &[0x48, 0x91]),
    ("xchg r8d, eax", &[0x41, 0x90]),
    ("xchg rsi, rdi", &[0x48, 0x87, 0xf7]),
    ("xchg ecx, ecx", &[0x87, 0xc9]),
    ("xchg eax, eax", &[0x87, 0xc0]),
    ("xchg rax, r8", &[0x49, 0x90]),
    ("xchg bl, ah", &[0x86, 0xe3]),
    ("xchg sil, r9b", &[0x44, 0x86, 0xce]),
];

/// adc and sbb at 8 and 16 bits, register (high bytes included), memory and immediate forms,
/// reach no interpreter on any backend (`diff_hazards` checks their results).
#[test]
#[cfg(feature = "jit")]
fn narrow_adc_and_sbb_run_without_the_interpreter() {
    assert_lowered(&[
        // adc al, cl | adc ax, cx | sbb bl, ah | sbb word [rbx], dx
        &[0x10, 0xc8],
        &[0x66, 0x11, 0xc8],
        &[0x18, 0xe3],
        &[0x66, 0x19, 0x13],
        // adc byte [rbx+1], 0x7f | sbb cx, 5 | adc dl, byte [rbx+2]
        &[0x80, 0x53, 0x01, 0x7f],
        &[0x66, 0x83, 0xd9, 0x05],
        &[0x12, 0x53, 0x02],
    ]);
}

#[test]
fn divisions_match_the_interpreter() {
    run_cases(&divisions(), true);
}

#[test]
fn narrow_divisions_match_the_interpreter() {
    run_cases(&narrow_divisions(), true);
}

/// Every byte and word division form reaches its inline path when it neither divides by zero
/// nor overflows (a #DE takes the interpreter by design).
#[test]
#[cfg(feature = "jit")]
fn narrow_divisions_run_without_the_interpreter() {
    // mov eax, 500; mov edx, 3; mov ecx, 0x0707; mov r9d, 0x0707; mov dword [rbx], 0x07070707
    let prefix: &[u8] = &[
        0xb8, 0xf4, 0x01, 0x00, 0x00, 0xba, 0x03, 0x00, 0x00, 0x00, 0xb9, 0x07, 0x07, 0x00, 0x00,
        0x41, 0xb9, 0x07, 0x07, 0x00, 0x00, 0xc7, 0x03, 0x07, 0x07, 0x07, 0x07,
    ];
    assert_lowered_after(
        prefix,
        &[
            // div cl | idiv cl | div ch | idiv byte [rbx] | div r9b
            &[0xf6, 0xf1],
            &[0xf6, 0xf9],
            &[0xf6, 0xf5],
            &[0xf6, 0x3b],
            &[0x41, 0xf6, 0xf1],
            // div cx | idiv cx | div word [rbx] | idiv r9w
            &[0x66, 0xf7, 0xf1],
            &[0x66, 0xf7, 0xf9],
            &[0x66, 0xf7, 0x33],
            &[0x66, 0x41, 0xf7, 0xf9],
        ],
    );
}

#[test]
fn bit_tests_match_the_interpreter() {
    run_cases(&bit_tests(), true);
}

#[test]
fn leave_bswap_and_xchg_match_the_interpreter() {
    run_table(MISC_INTEGER);
}

/// A leave whose load faults (rbp unmapped) changes neither rsp nor rbp.
#[test]
fn a_faulting_leave_matches_the_interpreter() {
    let result = run_checked(&warmed(&[0xc9, 0xf4]), |harness| {
        setup(harness, 1);
        harness.cpu.gpr[5] = 0x7fff_ffff_f000;
    });
    assert!(matches!(result.interpreter_stop, Stop::Fault { .. }));
}

#[test]
#[cfg(feature = "jit")]
fn batch_two_forms_run_without_the_interpreter() {
    // leave runs once: a second one would pop from wherever the first left rbp.
    let mut forms: Vec<&[u8]> = MISC_INTEGER[1..].iter().map(|(_, code)| *code).collect();
    const REGISTER_OFFSET_STORE: usize = 6;
    forms.extend(
        BIT_TESTS[..REGISTER_OFFSET_STORE]
            .iter()
            .map(|(_, code)| *code),
    );
    forms.extend(
        BIT_TESTS[REGISTER_OFFSET_STORE + 1..9]
            .iter()
            .map(|(_, code)| *code),
    );
    assert_lowered_after(&[], &[MISC_INTEGER[0].1, BIT_TESTS[9].1]);
    // A read-modify-write whose probe misses is the interpreter's on x86-64, so this one stays in
    // the page that is warm. mov esi, 40
    assert_lowered_after(
        &[0xbe, 0x28, 0x00, 0x00, 0x00],
        &[BIT_TESTS[REGISTER_OFFSET_STORE].1],
    );
    // div rcx with rdx = 0 and idiv rcx with rdx the sign of rax run inline; the repeated form
    // keeps them valid: cqo; idiv rcx and xor edx, edx; div rcx would each be two forms.
    assert_lowered(&forms);
    assert_lowered_after(XOR_EDX, &[&[0x48, 0xf7, 0xf1], &[0xf7, 0xf1]]);
}

/// `assert_lowered` with `prefix` (run once, not counted) ahead of each instruction.
#[cfg(feature = "jit")]
fn assert_lowered_after(prefix: &[u8], instructions: &[&[u8]]) {
    let mut missed = Vec::new();
    for instruction in instructions {
        let code = warmed(&[prefix, instruction, &[0xf4]].concat());
        let mut harness = Harness::new(&code);
        if !harness.enable_jit() {
            return;
        }
        setup(&mut harness, 1);
        harness.cpu.helper_histogram = Some(Default::default());
        assert_eq!(harness.run(1000), Stop::Halted, "{instruction:x?}");
        let key = crate::cpu::decode::decode(instruction)
            .unwrap()
            .histogram_key();
        if harness
            .cpu
            .helper_histogram
            .as_ref()
            .unwrap()
            .get(&key)
            .is_some()
        {
            missed.push(*instruction);
        }
    }
    assert!(missed.is_empty(), "through the interpreter: {missed:x?}");
}

/// Locked read-modify-writes, xchg with memory, and cmpxchg/xadd with memory without LOCK.
const MEMORY_RMW: &[(&str, &[u8])] = &[
    ("lock add [rbx], rcx", &[0xf0, 0x48, 0x01, 0x0b]),
    ("lock or [rbx+4], esi", &[0xf0, 0x09, 0x73, 0x04]),
    (
        "lock and [rbx+8], -16",
        &[0xf0, 0x48, 0x83, 0x63, 0x08, 0xf0],
    ),
    ("lock sub [rbx+12], 7", &[0xf0, 0x83, 0x6b, 0x0c, 0x07]),
    ("lock xor [rbx+16], rdx", &[0xf0, 0x48, 0x31, 0x53, 0x10]),
    ("lock inc [rbx+24]", &[0xf0, 0x48, 0xff, 0x43, 0x18]),
    ("lock dec [rbx+32]", &[0xf0, 0xff, 0x4b, 0x20]),
    (
        "lock xadd [rbx+40], rcx",
        &[0xf0, 0x48, 0x0f, 0xc1, 0x4b, 0x28],
    ),
    ("lock xadd [rbx+48], esi", &[0xf0, 0x0f, 0xc1, 0x73, 0x30]),
    (
        "lock cmpxchg [rbx+56], rcx",
        &[0xf0, 0x48, 0x0f, 0xb1, 0x4b, 0x38],
    ),
    (
        "lock cmpxchg [rbx+64], esi",
        &[0xf0, 0x0f, 0xb1, 0x73, 0x40],
    ),
    ("xchg [rbx+72], rdx", &[0x48, 0x87, 0x53, 0x48]),
    ("xchg [rbx+80], eax", &[0x87, 0x43, 0x50]),
    ("cmpxchg [rbx], rsi", &[0x48, 0x0f, 0xb1, 0x33]),
    ("cmpxchg [rbx+4], edi", &[0x0f, 0xb1, 0x7b, 0x04]),
    ("xadd [rbx+8], rdx", &[0x48, 0x0f, 0xc1, 0x53, 0x08]),
    ("lock bts [rbx], 5", &[0xf0, 0x48, 0x0f, 0xba, 0x2b, 0x05]),
    (
        "lock btr [rbx+4], 31",
        &[0xf0, 0x0f, 0xba, 0x73, 0x04, 0x1f],
    ),
    (
        "lock btc [rbx+8], 63",
        &[0xf0, 0x48, 0x0f, 0xba, 0x7b, 0x08, 0x3f],
    ),
    // misaligned: the interpreter's path
    ("lock add [rbx+3], rcx", &[0xf0, 0x48, 0x01, 0x4b, 0x03]),
    (
        "lock cmpxchg [rbx+5], rcx",
        &[0xf0, 0x48, 0x0f, 0xb1, 0x4b, 0x05],
    ),
    // another page, not in the TLB: the interpreter's path
    (
        "lock inc [rbx+5000]",
        &[0xf0, 0x48, 0xff, 0x83, 0x88, 0x13, 0x00, 0x00],
    ),
];

/// The byte and word forms of `MEMORY_RMW`: narrow flags, merged register results (ah..dh, and
/// sil and r9w with a REX), and the 66 prefix ahead of or behind LOCK.
const NARROW_MEMORY_RMW: &[(&str, &[u8])] = &[
    ("lock add byte [rbx+88], cl", &[0xf0, 0x00, 0x4b, 0x58]),
    ("lock or byte [rbx+89], ah", &[0xf0, 0x08, 0x63, 0x59]),
    (
        "lock and word [rbx+90], si",
        &[0x66, 0xf0, 0x21, 0x73, 0x5a],
    ),
    (
        "lock sub byte [rbx+92], sil",
        &[0xf0, 0x40, 0x28, 0x73, 0x5c],
    ),
    (
        "lock xor word [rbx+94], 0x8001",
        &[0x66, 0xf0, 0x81, 0x73, 0x5e, 0x01, 0x80],
    ),
    (
        "lock add byte [rbx+96], 0x80",
        &[0xf0, 0x80, 0x43, 0x60, 0x80],
    ),
    (
        "lock sub word [rbx+98], -3",
        &[0x66, 0xf0, 0x83, 0x6b, 0x62, 0xfd],
    ),
    ("lock inc byte [rbx+100]", &[0xf0, 0xfe, 0x43, 0x64]),
    ("lock dec word [rbx+102]", &[0x66, 0xf0, 0xff, 0x4b, 0x66]),
    (
        "lock xadd byte [rbx+104], dh",
        &[0xf0, 0x0f, 0xc0, 0x73, 0x68],
    ),
    (
        "lock xadd word [rbx+106], r9w",
        &[0x66, 0xf0, 0x44, 0x0f, 0xc1, 0x4b, 0x6a],
    ),
    (
        "lock cmpxchg byte [rbx+108], cl",
        &[0xf0, 0x0f, 0xb0, 0x4b, 0x6c],
    ),
    (
        "lock cmpxchg word [rbx+110], si",
        &[0x66, 0xf0, 0x0f, 0xb1, 0x73, 0x6e],
    ),
    ("xchg byte [rbx+112], ch", &[0x86, 0x6b, 0x70]),
    ("xchg word [rbx+114], r10w", &[0x66, 0x44, 0x87, 0x53, 0x72]),
    ("cmpxchg byte [rbx+116], dl", &[0x0f, 0xb0, 0x53, 0x74]),
    ("xadd word [rbx+118], cx", &[0x66, 0x0f, 0xc1, 0x4b, 0x76]),
    (
        "lock bts word [rbx+120], 15",
        &[0x66, 0xf0, 0x0f, 0xba, 0x6b, 0x78, 0x0f],
    ),
    (
        "lock btc word [rbx+122], 3",
        &[0x66, 0xf0, 0x0f, 0xba, 0x7b, 0x7a, 0x03],
    ),
    // misaligned: the interpreter's path
    (
        "lock add word [rbx+125], cx",
        &[0x66, 0xf0, 0x01, 0x4b, 0x7d],
    ),
];

fn memory_rmw_cases() -> Vec<(&'static str, Vec<u8>)> {
    // mov rax, [rbx+56]; mov eax, [rbx+4] and mov rax, [rbx]: cmpxchg that succeed
    let mut cases: Vec<(&str, Vec<u8>)> = vec![
        (
            "lock cmpxchg [rbx+56], rcx, equal",
            cat(&[&[0x48, 0x8b, 0x43, 0x38], MEMORY_RMW[9].1, READ_FLAGS]),
        ),
        (
            "cmpxchg [rbx+4], edi, equal",
            cat(&[&[0x8b, 0x43, 0x04], MEMORY_RMW[14].1, READ_FLAGS]),
        ),
        (
            "cmpxchg [rbx], rsi, equal",
            cat(&[&[0x48, 0x8b, 0x03], MEMORY_RMW[13].1, READ_FLAGS]),
        ),
    ];
    // mov al, [rbx+108] and mov ax, [rbx+110]: narrow cmpxchg that succeed
    cases.push((
        "lock cmpxchg byte [rbx+108], cl, equal",
        cat(&[&[0x8a, 0x43, 0x6c], NARROW_MEMORY_RMW[11].1, READ_FLAGS]),
    ));
    cases.push((
        "lock cmpxchg word [rbx+110], si, equal",
        cat(&[
            &[0x66, 0x8b, 0x43, 0x6e],
            NARROW_MEMORY_RMW[12].1,
            READ_FLAGS,
        ]),
    ));
    for (name, code) in MEMORY_RMW.iter().chain(NARROW_MEMORY_RMW) {
        cases.push((name, cat(&[CMP_RAX_RBX, code, READ_FLAGS])));
        cases.push((name, cat(&[code, code])));
    }
    cases
}

#[test]
fn memory_read_modify_writes_match_the_interpreter() {
    run_cases(&memory_rmw_cases(), false);
}

/// The same with threads' ordering (`ordered_memory`), where the locked forms are single LSE
/// atomics on aarch64 where the host has them, and exclusive load/store loops otherwise; both
/// lowerings run (`Jit::set_exclusive_loops`).
#[test]
#[cfg(all(feature = "jit", any(target_arch = "aarch64", target_arch = "x86_64")))]
fn memory_read_modify_writes_match_the_interpreter_with_ordered_memory() {
    for ((name, code), exclusive_loops) in memory_rmw_cases()
        .into_iter()
        .flat_map(|case| [(case.clone(), false), (case, true)])
    {
        let code = warmed(&[&code[..], &[0xf4]].concat());
        let mut interpreter = Harness::new(&code);
        setup(&mut interpreter, 1);
        interpreter.cpu.ordered_memory = true;
        assert_eq!(interpreter.run(1000), Stop::Halted, "{name}");
        let mut jitted = Harness::new(&code);
        if !jitted.enable_jit() {
            return;
        }
        setup(&mut jitted, 1);
        jitted.cpu.ordered_memory = true;
        let jit = jitted.cpu.jit.as_mut().unwrap();
        jit.set_exclusive_loops(exclusive_loops);
        jit.set_ordered_memory(true);
        jitted.cpu.helper_histogram = Some(Default::default());
        assert_eq!(jitted.run(1000), Stop::Halted, "{name}");
        assert_eq!(jitted.snapshot(), interpreter.snapshot(), "{name}");
        assert_eq!(
            jitted.read(SCRATCH, 0x2000),
            interpreter.read(SCRATCH, 0x2000),
            "{name}"
        );
        // Everything in these snippets but the misaligned and far operands, and the final hlt,
        // is inline.
        let hlt = crate::cpu::decode::decode(&[0xf4]).unwrap().histogram_key();
        let mut interpreted = jitted.cpu.helper_histogram.take().unwrap();
        interpreted.remove(&hlt);
        let inline = !["+3]", "+5]", "+5000]", "+125]"]
            .iter()
            .any(|far| name.contains(far));
        assert!(
            !inline || interpreted.is_empty(),
            "{name}: {:?}",
            interpreted
                .keys()
                .map(|key| crate::cpu::decode::histogram_label(*key))
                .collect::<Vec<_>>()
        );
    }
}

#[test]
#[cfg(feature = "jit")]
fn memory_read_modify_writes_run_without_the_interpreter() {
    let aligned: Vec<&[u8]> = MEMORY_RMW[..19]
        .iter()
        .chain(&NARROW_MEMORY_RMW[..NARROW_MEMORY_RMW.len() - 1])
        .map(|(_, code)| *code)
        .collect();
    assert_lowered(&aligned);
}

/// SSE instructions the shared `whole_vector` classifier sends through `helper_whole_vector`
/// (or a native form) on every backend.
const SSE_SHUFFLES: &[(&str, &[u8])] = &[
    ("punpcklqdq xmm1, xmm2", &[0x66, 0x0f, 0x6c, 0xca]),
    ("punpckhqdq xmm3, [rbx]", &[0x66, 0x0f, 0x6d, 0x1b]),
    ("punpckldq xmm4, xmm9", &[0x66, 0x41, 0x0f, 0x62, 0xe1]),
    ("punpcklbw xmm5, [rbx+16]", &[0x66, 0x0f, 0x60, 0x6b, 0x10]),
    ("packuswb xmm6, xmm7", &[0x66, 0x0f, 0x67, 0xf7]),
    ("pcmpgtb xmm1, xmm2", &[0x66, 0x0f, 0x64, 0xca]),
    ("psubusb xmm2, xmm3", &[0x66, 0x0f, 0xd8, 0xd3]),
    ("pmullw xmm3, [rbx]", &[0x66, 0x0f, 0xd5, 0x1b]),
    ("psrlw xmm4, xmm5", &[0x66, 0x0f, 0xd1, 0xe5]),
    ("psraw xmm6, xmm1", &[0x66, 0x0f, 0xe1, 0xf1]),
    ("pavgb xmm7, xmm8", &[0x66, 0x41, 0x0f, 0xe0, 0xf8]),
    ("pmaddwd xmm1, xmm2", &[0x66, 0x0f, 0xf5, 0xca]),
    ("pmulhuw xmm1, xmm2", &[0x66, 0x0f, 0xe4, 0xca]),
    ("psadbw xmm1, xmm2", &[0x66, 0x0f, 0xf6, 0xca]),
    ("pshuflw xmm1, xmm2, 0x1b", &[0xf2, 0x0f, 0x70, 0xca, 0x1b]),
    ("pshufhw xmm3, [rbx], 0xe4", &[0xf3, 0x0f, 0x70, 0x1b, 0xe4]),
    ("pshuflw xmm4, xmm4, 0", &[0xf2, 0x0f, 0x70, 0xe4, 0x00]),
    (
        "pblendw xmm1, xmm2, 0xa5",
        &[0x66, 0x0f, 0x3a, 0x0e, 0xca, 0xa5],
    ),
    (
        "pblendw xmm3, [rbx], 0x0f",
        &[0x66, 0x0f, 0x3a, 0x0e, 0x1b, 0x0f],
    ),
    ("movhlps xmm1, xmm2", &[0x0f, 0x12, 0xca]),
    ("movlhps xmm3, xmm4", &[0x0f, 0x16, 0xdc]),
];

#[test]
fn sse_shuffles_match_the_interpreter() {
    run_table(SSE_SHUFFLES);
}

/// A misaligned 16-byte operand raises #GP in the interpreter, which the inline path leaves to it.
#[test]
fn a_misaligned_sse_operand_faults_like_the_interpreter() {
    // punpckhqdq xmm3, [rbx+8]
    let result = run_checked(&warmed(&[0x66, 0x0f, 0x6d, 0x5b, 0x08, 0xf4]), |harness| {
        setup(harness, 1)
    });
    assert!(matches!(result.interpreter_stop, Stop::Fault { .. }));
}

#[test]
#[cfg(feature = "jit")]
fn sse_shuffles_run_without_the_interpreter() {
    let forms: Vec<&[u8]> = SSE_SHUFFLES.iter().map(|(_, code)| *code).collect();
    assert_lowered(&forms);
}

/// Moves of part of an xmm register (`helpers::partial_move`).
const PARTIAL_MOVES: &[(&str, &[u8])] = &[
    ("movsd xmm1, [rbx]", &[0xf2, 0x0f, 0x10, 0x0b]),
    ("movss xmm2, [rbx+4]", &[0xf3, 0x0f, 0x10, 0x53, 0x04]),
    ("movsd xmm3, xmm4", &[0xf2, 0x0f, 0x10, 0xdc]),
    ("movss xmm5, xmm6", &[0xf3, 0x0f, 0x10, 0xee]),
    ("movsd [rbx+8], xmm7", &[0xf2, 0x0f, 0x11, 0x7b, 0x08]),
    (
        "movss [rbx+12], xmm8",
        &[0xf3, 0x44, 0x0f, 0x11, 0x43, 0x0c],
    ),
    (
        "movsd xmm4 (rm), xmm3 (store form)",
        &[0xf2, 0x0f, 0x11, 0xdc],
    ),
    ("movlpd xmm1, [rbx]", &[0x66, 0x0f, 0x12, 0x0b]),
    ("movlps xmm2, [rbx+3]", &[0x0f, 0x12, 0x53, 0x03]),
    ("movhpd xmm3, [rbx+16]", &[0x66, 0x0f, 0x16, 0x5b, 0x10]),
    ("movhps xmm4, [rbx+24]", &[0x0f, 0x16, 0x63, 0x18]),
    ("movlpd [rbx+32], xmm5", &[0x66, 0x0f, 0x13, 0x6b, 0x20]),
    ("movhps [rbx+40], xmm6", &[0x0f, 0x17, 0x73, 0x28]),
    ("movq xmm7, [rbx]", &[0xf3, 0x0f, 0x7e, 0x3b]),
    ("movq xmm8, xmm9", &[0xf3, 0x45, 0x0f, 0x7e, 0xc1]),
    ("movsd xmm10, xmm10", &[0xf2, 0x45, 0x0f, 0x10, 0xd2]),
];

#[test]
fn partial_moves_match_the_interpreter() {
    run_table(PARTIAL_MOVES);
}

#[test]
#[cfg(feature = "jit")]
fn partial_moves_run_without_the_interpreter() {
    let forms: Vec<&[u8]> = PARTIAL_MOVES.iter().map(|(_, code)| *code).collect();
    assert_lowered(&forms);
}

/// The non-temporal 128-bit moves Windows zeroes and copies pages with (movntps is in
/// `diff_misc`): aligned stores and an aligned load whose hint means nothing here.
const NON_TEMPORAL_MOVES: &[(&str, &[u8])] = &[
    ("movntdq [rbx+0x40], xmm1", &[0x66, 0x0f, 0xe7, 0x4b, 0x40]),
    (
        "movntdq [rbx+0x80], xmm9",
        &[0x66, 0x44, 0x0f, 0xe7, 0x8b, 0x80, 0x00, 0x00, 0x00],
    ),
    (
        "movntdqa xmm2, [rbx+0x40]",
        &[0x66, 0x0f, 0x38, 0x2a, 0x53, 0x40],
    ),
    (
        "movntdqa xmm12, [rbx]",
        &[0x66, 0x44, 0x0f, 0x38, 0x2a, 0x23],
    ),
];

#[test]
fn non_temporal_moves_match_the_interpreter() {
    run_table(NON_TEMPORAL_MOVES);
}

#[test]
#[cfg(feature = "jit")]
fn non_temporal_moves_run_without_the_interpreter() {
    let forms: Vec<&[u8]> = NON_TEMPORAL_MOVES.iter().map(|(_, code)| *code).collect();
    assert_lowered(&forms);
}

/// cmovcc at 16 bits, which the Windows 11 kernel runs tens of millions of times before Setup's
/// first page: the move merges into the low word and leaves the rest of the register alone,
/// taken or not, and a memory source is read either way. Each follows a compare so both
/// outcomes come up over the fillings.
const WORD_CMOVS: &[(&str, &[u8])] = &[
    (
        "cmp eax, ecx; cmova dx, si",
        &[0x39, 0xc8, 0x66, 0x0f, 0x47, 0xd6],
    ),
    (
        "cmp eax, ecx; cmovbe r9w, [rbx+2]",
        &[0x39, 0xc8, 0x66, 0x44, 0x0f, 0x46, 0x4b, 0x02],
    ),
    (
        "test edx, edx; cmovne ax, r10w",
        &[0x85, 0xd2, 0x66, 0x41, 0x0f, 0x45, 0xc2],
    ),
    (
        "cmp eax, [rbx]; cmovl bp, [rbx+6]",
        &[0x3b, 0x03, 0x66, 0x0f, 0x4c, 0x6b, 0x06],
    ),
];

#[test]
fn word_cmovs_match_the_interpreter() {
    run_table(WORD_CMOVS);
}

#[test]
#[cfg(feature = "jit")]
fn word_cmovs_run_without_the_interpreter() {
    assert_lowered(&[
        &[0x66, 0x0f, 0x47, 0xd6],
        &[0x66, 0x44, 0x0f, 0x46, 0x4b, 0x02],
        &[0x66, 0x41, 0x0f, 0x45, 0xc2],
        &[0x66, 0x0f, 0x4c, 0x6b, 0x06],
    ]);
}

const PAUSE: &[u8] = &[0xf3, 0x90];
/// mov rax, cr0
#[cfg(feature = "jit")]
const MOV_FROM_CR0: &[u8] = &[0x0f, 0x20, 0xc0];
/// mov r12, cr4
#[cfg(feature = "jit")]
const MOV_FROM_CR4: &[u8] = &[0x41, 0x0f, 0x20, 0xe4];
const RDTSC: &[u8] = &[0x0f, 0x31];
const PUSHF: &[u8] = &[0x9c];
const STI: &[u8] = &[0xfb];
const CLI: &[u8] = &[0xfa];
/// pop rax
const POP_RAX: &[u8] = &[0x58];

/// The opmask tests at every width, followed by readers of every flag.
const OPMASK_TESTS: &[(&str, &[u8])] = &[
    ("kortestw k1, k2", &[0xc5, 0xf8, 0x98, 0xca]),
    ("kortestb k3, k4", &[0xc5, 0xf9, 0x98, 0xdc]),
    ("kortestd k5, k6", &[0xc4, 0xe1, 0xf9, 0x98, 0xee]),
    ("kortestq k7, k1", &[0xc4, 0xe1, 0xf8, 0x98, 0xf9]),
    ("ktestw k1, k2", &[0xc5, 0xf8, 0x99, 0xca]),
    ("ktestq k3, k4", &[0xc4, 0xe1, 0xf8, 0x99, 0xdc]),
];

fn system_cases() -> Vec<(&'static str, Vec<u8>)> {
    let mut cases = vec![
        ("pause", cat(&[PAUSE, PAUSE])),
        // the TSC counts the instructions before it in the block
        (
            "rdtsc",
            cat(&[CMP_RAX_RBX, CMP_RAX_RBX, RDTSC, PAUSE, RDTSC]),
        ),
        ("pushf after cmp", cat(&[CMP_RAX_RBX, PUSHF, POP_RAX])),
        ("pushf twice", cat(&[PUSHF, PUSHF, POP_RAX])),
        ("cli; sti", cat(&[CLI, STI, PAUSE])),
        ("sti; sti", cat(&[STI, STI])),
    ];
    for (name, code) in OPMASK_TESTS {
        cases.push((name, cat(&[CMP_RAX_RBX, code, READ_FLAGS])));
    }
    cases
}

#[test]
fn system_instructions_match_the_interpreter() {
    run_cases(&system_cases(), false);
}

/// rdtsc above CPL 0 with CR4.TSD raises #GP; with TSD at CPL 0 it runs.
#[test]
fn rdtsc_with_cr4_tsd_matches_the_interpreter() {
    const CR4_TSD: u64 = 1 << 2;
    let result = run_checked(&warmed(&[RDTSC, &[0xf4]].concat()), |harness| {
        setup(harness, 1);
        harness.cpu.cr4 |= CR4_TSD;
    });
    assert_eq!(result.interpreter_stop, Stop::Halted);
}

/// With more than one vCPU taking turns, pause asks for a hand-over; the block stops there and
/// the run goes on as in the interpreter.
#[test]
fn pause_with_several_vcpus_matches_the_interpreter() {
    let code = warmed(&[PAUSE, CMP_RAX_RBX, PAUSE, &[0xf4]].concat());
    let result = run_checked(&code, |harness| {
        setup(harness, 1);
        harness.cpu.multi = true;
    });
    assert_eq!(result.interpreter_stop, Stop::Halted);
}

#[test]
#[cfg(feature = "jit")]
fn system_instructions_run_without_the_interpreter() {
    let mut forms: Vec<&[u8]> = vec![PAUSE, RDTSC, PUSHF, CLI];
    // The wasm backend leaves control registers to the interpreter.
    if cfg!(not(target_arch = "wasm32")) {
        forms.extend([MOV_FROM_CR0, MOV_FROM_CR4]);
    }
    forms.extend(OPMASK_TESTS.iter().map(|(_, code)| *code));
    assert_lowered(&forms);
    assert_lowered_after(CLI, &[STI]);
}

/// mov r/m, sreg and cld/std.
const SEGMENT_AND_DIRECTION: &[(&str, &[u8])] = &[
    ("mov eax, ds", &[0x8c, 0xd8]),
    ("mov rcx, fs", &[0x48, 0x8c, 0xe1]),
    ("mov dx, ss", &[0x66, 0x8c, 0xd2]),
    ("mov [rbx], gs", &[0x8c, 0x2b]),
    ("cld", &[0xfc]),
    ("std", &[0xfd]),
];

#[test]
fn segment_reads_and_direction_match_the_interpreter() {
    run_table(SEGMENT_AND_DIRECTION);
}

#[test]
#[cfg(feature = "jit")]
fn segment_reads_and_direction_run_without_the_interpreter() {
    let forms: Vec<&[u8]> = SEGMENT_AND_DIRECTION
        .iter()
        .map(|(_, code)| *code)
        .collect();
    assert_lowered(&forms);
}

const RDTSCP: &[u8] = &[0x0f, 0x01, 0xf9];
const RDPKRU: &[u8] = &[0x0f, 0x01, 0xee];
/// xor ecx, ecx
const XOR_ECX: &[u8] = &[0x31, 0xc9];
const CR4_PKE: u64 = 1 << 22;

/// rdtscp, rdpkru (with and without CR4.PKE, with ecx zero and not), and register forms with a
/// 67 prefix.
#[test]
fn rdtscp_rdpkru_and_addr32_registers_match_the_interpreter() {
    let cases = [
        ("rdtscp", cat(&[CMP_RAX_RBX, RDTSCP, RDTSCP])),
        ("rdpkru", cat(&[XOR_ECX, RDPKRU])),
        ("rdpkru, ecx not zero", RDPKRU.to_vec()),
        // addr32 inc rax | addr32 add eax, ebx
        ("addr32 inc rax", vec![0x67, 0x48, 0xff, 0xc0]),
        ("addr32 add eax, ebx", vec![0x67, 0x01, 0xd8]),
    ];
    for pke in [0, CR4_PKE] {
        for (name, code) in &cases {
            let result = run_checked(&warmed(&[&code[..], &[0xf4]].concat()), |harness| {
                setup(harness, 1);
                harness.cpu.cr4 |= pke;
                harness.cpu.pkru = 0x5555_0004;
                harness.cpu.tsc_aux = 0xdead_beef_0000_0007;
            });
            assert!(
                matches!(result.interpreter_stop, Stop::Halted | Stop::Fault { .. }),
                "{name}"
            );
        }
    }
}

#[test]
#[cfg(feature = "jit")]
fn rdtscp_rdpkru_and_addr32_registers_run_without_the_interpreter() {
    assert_lowered(&[RDTSCP, &[0x67, 0x48, 0xff, 0xc0], &[0x67, 0x01, 0xd8]]);
    let harness_pke = |instruction: &[u8]| {
        let code = warmed(&[XOR_ECX, instruction, instruction, &[0xf4]].concat());
        let mut harness = Harness::new(&code);
        if !harness.enable_jit() {
            return;
        }
        setup(&mut harness, 1);
        harness.cpu.cr4 |= CR4_PKE;
        harness.cpu.helper_histogram = Some(Default::default());
        assert_eq!(harness.run(1000), Stop::Halted);
        let key = crate::cpu::decode::decode(instruction)
            .unwrap()
            .histogram_key();
        assert_eq!(
            harness.cpu.helper_histogram.as_ref().unwrap().get(&key),
            None
        );
    };
    harness_pke(RDPKRU);
}

const CMPXCHG16B: &[u8] = &[0x48, 0x0f, 0xc7, 0x0b];
const LOCK_CMPXCHG16B: &[u8] = &[0xf0, 0x48, 0x0f, 0xc7, 0x4b, 0x10];
/// mov rax, [rbx]; mov rdx, [rbx+8]: rdx:rax equal to the operand of `CMPXCHG16B`
const LOAD_RDX_RAX: &[u8] = &[0x48, 0x8b, 0x03, 0x48, 0x8b, 0x53, 0x08];

fn cmpxchg16b_cases() -> Vec<(&'static str, Vec<u8>)> {
    vec![
        (
            "cmpxchg16b, differ",
            cat(&[CMP_RAX_RBX, CMPXCHG16B, READ_FLAGS]),
        ),
        (
            "cmpxchg16b, equal",
            cat(&[LOAD_RDX_RAX, CMP_RAX_RBX, CMPXCHG16B, READ_FLAGS]),
        ),
        ("cmpxchg16b twice", cat(&[CMPXCHG16B, CMPXCHG16B])),
        ("lock cmpxchg16b", cat(&[LOCK_CMPXCHG16B, READ_FLAGS])),
        // cmpxchg16b [rbx+8]: misaligned, #GP
        ("cmpxchg16b, misaligned", vec![0x48, 0x0f, 0xc7, 0x4b, 0x08]),
    ]
}

#[test]
fn cmpxchg16b_matches_the_interpreter() {
    run_cases(&cmpxchg16b_cases(), true);
}

#[test]
#[cfg(all(feature = "jit", any(target_arch = "aarch64", target_arch = "x86_64")))]
fn cmpxchg16b_matches_the_interpreter_with_ordered_memory() {
    // `caspal` on an LSE host, and the exclusive pair loop (`Jit::set_exclusive_loops`).
    for ((name, code), exclusive_loops) in cmpxchg16b_cases()
        .into_iter()
        .flat_map(|case| [(case.clone(), false), (case, true)])
    {
        let code = warmed(&[&code[..], &[0xf4]].concat());
        let mut interpreter = Harness::new(&code);
        setup(&mut interpreter, 1);
        interpreter.cpu.ordered_memory = true;
        let stop = interpreter.run(1000);
        let mut jitted = Harness::new(&code);
        if !jitted.enable_jit() {
            return;
        }
        setup(&mut jitted, 1);
        jitted.cpu.ordered_memory = true;
        let jit = jitted.cpu.jit.as_mut().unwrap();
        jit.set_exclusive_loops(exclusive_loops);
        jit.set_ordered_memory(true);
        assert_eq!(jitted.run(1000), stop, "{name}");
        assert_eq!(jitted.snapshot(), interpreter.snapshot(), "{name}");
        assert_eq!(
            jitted.read(SCRATCH, 0x1000),
            interpreter.read(SCRATCH, 0x1000),
            "{name}"
        );
    }
}

/// `rep movs` and `rep stos` within a page (`rep_movs_and_stos_match_over_sizes_counts_and_placements`
/// in `diff_flow.rs` has the differential cases): only the first, TLB-cold, run of each goes to
/// the interpreter.
#[test]
#[cfg(feature = "jit")]
fn rep_movs_and_stos_within_a_page_run_inline() {
    const RUNS: usize = 3;
    for form in [
        &[0xf3, 0xa4][..],
        &[0x66, 0xf3, 0xa5],
        &[0xf3, 0x48, 0xa5],
        &[0xf3, 0xaa],
        &[0xf3, 0xab],
        &[0xf3, 0x48, 0xab],
    ] {
        // lea rdi, [rbx + 0x1000]; lea rsi, [rbx + 0x2000]; mov ecx, 16
        let setup: &[u8] = &[
            0x48, 0x8d, 0xbb, 0x00, 0x10, 0x00, 0x00, 0x48, 0x8d, 0xb3, 0x00, 0x20, 0x00, 0x00,
            0xb9, 0x10, 0x00, 0x00, 0x00,
        ];
        let code = [[setup, form].concat().repeat(RUNS), vec![0xf4]].concat();
        let mut harness = Harness::new(&code);
        if !harness.enable_jit() {
            return;
        }
        seed_registers_and_memory(&mut harness);
        harness.cpu.helper_histogram = Some(Default::default());
        assert_eq!(harness.run(1000), Stop::Halted, "{form:x?}");
        let key = crate::cpu::decode::decode(form).unwrap().histogram_key();
        let interpreted = harness
            .cpu
            .helper_histogram
            .as_ref()
            .unwrap()
            .get(&key)
            .copied();
        // Direct code finds a cold page by its fault in the VM, which maps it.
        let cold = match crate::testkit::test_host_mmu_mode() {
            crate::HostMmuMode::On => None,
            _ => Some(1),
        };
        assert_eq!(interpreted, cold, "{form:x?}");
    }
}

/// crc32 (`crc32_forms_match_over_values` in `diff_alu.rs` has the differential cases): the
/// host's CRC-32C instruction on the native backends, a byte table on WebAssembly.
#[test]
#[cfg(feature = "jit")]
fn crc32_runs_without_the_interpreter() {
    assert_lowered(&[
        &[0xf2, 0x0f, 0x38, 0xf0, 0xc3],
        &[0xf2, 0x0f, 0x38, 0xf0, 0xc4],
        &[0x66, 0xf2, 0x0f, 0x38, 0xf1, 0xc1],
        &[0xf2, 0x44, 0x0f, 0x38, 0xf1, 0xd2],
        &[0xf2, 0x49, 0x0f, 0x38, 0xf1, 0xc1],
        &[0xf2, 0x4c, 0x0f, 0x38, 0xf1, 0x0b],
    ]);
}

/// rol/ror r/m16, 8 (`rotate_word_by_eight_matches_over_values` in `diff_alu.rs` has the
/// differential cases).
#[test]
#[cfg(feature = "jit")]
fn rotate_word_by_eight_runs_without_the_interpreter() {
    assert_lowered(&[
        &[0x66, 0xc1, 0xc0, 0x08],
        &[0x66, 0xc1, 0xc8, 0x08],
        &[0x66, 0x41, 0xc1, 0xc1, 0x08],
        &[0x66, 0xc1, 0x0b, 0x08],
    ]);
}

/// bextr r, r/m, r at 32 and 64 bits (`bextr_extracts_length_bits_from_start` in `diff_bmi.rs`
/// has the differential cases).
#[test]
#[cfg(feature = "jit")]
fn bextr_runs_without_the_interpreter() {
    assert_lowered(&[
        &[0xc4, 0xe2, 0xe0, 0xf7, 0xc1],
        &[0xc4, 0xe2, 0x60, 0xf7, 0xc1],
        &[0xc4, 0xe2, 0xe0, 0xf7, 0x06],
    ]);
}

/// shld/shrd by CL (`double_shift_by_cl_matches_over_edge_operands` in `diff_alu.rs` has the
/// differential cases).
#[test]
#[cfg(feature = "jit")]
fn double_shift_by_cl_runs_without_the_interpreter() {
    assert_lowered(&[
        &[0x48, 0x0f, 0xa5, 0xd0],
        &[0x0f, 0xad, 0xd0],
        &[0x48, 0x0f, 0xa5, 0x13],
        &[0x0f, 0xad, 0x13],
    ]);
}

/// rol/ror of bytes and words by an immediate, by 1 and by CL
/// (`narrow_rotates_match_over_counts_and_values` in `diff_alu.rs` has the differential cases).
#[test]
#[cfg(feature = "jit")]
fn narrow_rotates_run_without_the_interpreter() {
    assert_lowered(&[
        &[0xc0, 0xc0, 0x03],
        &[0xc0, 0xcc, 0x11],
        &[0x66, 0xc1, 0xc0, 0x05],
        &[0x66, 0xc1, 0x03, 0x10],
        &[0xd0, 0x0b],
        &[0x66, 0xd3, 0xc8],
        &[0xd2, 0xc4],
    ]);
}

/// jrcxz and jecxz (`jrcxz_and_jecxz_match_over_counts` in `diff_flow.rs` has the differential
/// cases). A zero displacement makes both outcomes the next instruction.
#[test]
#[cfg(feature = "jit")]
fn jrcxz_runs_without_the_interpreter() {
    assert_lowered(&[&[0xe3, 0x00], &[0x67, 0xe3, 0x00]]);
}

/// popcnt r64, r/m64 and r32, r/m32 (`bit_scan_forms_match_over_edge_sources` in `diff_alu.rs`
/// has the differential cases).
#[test]
#[cfg(feature = "jit")]
fn popcnt_runs_without_the_interpreter() {
    assert_lowered(&[
        &[0xf3, 0x48, 0x0f, 0xb8, 0xc1],
        &[0xf3, 0x0f, 0xb8, 0xc1],
        &[0xf3, 0x4c, 0x0f, 0xb8, 0x0b],
        &[0xf3, 0x44, 0x0f, 0xb8, 0x0b],
        &[0x66, 0xf3, 0x0f, 0xb8, 0xc1],
        &[0x66, 0xf3, 0x44, 0x0f, 0xb8, 0x0b],
    ]);
}

#[test]
#[cfg(feature = "jit")]
fn cmpxchg16b_runs_without_the_interpreter() {
    assert_lowered(&[CMPXCHG16B, LOCK_CMPXCHG16B]);
}

const VZEROUPPER: &[u8] = &[0xc5, 0xf8, 0x77];
const VZEROALL: &[u8] = &[0xc5, 0xfc, 0x77];

#[test]
fn vzeroupper_and_vzeroall_match_the_interpreter() {
    run_table(&[("vzeroupper", VZEROUPPER), ("vzeroall", VZEROALL)]);
}

/// Without XCR0's AVX state they raise #UD in the interpreter.
#[test]
fn vzeroupper_without_avx_state_faults_like_the_interpreter() {
    let result = run_checked(&warmed(&[VZEROUPPER, &[0xf4]].concat()), |harness| {
        setup(harness, 1);
        harness.cpu.xcr0 = 1;
    });
    assert!(matches!(result.interpreter_stop, Stop::Fault { .. }));
}

#[test]
#[cfg(feature = "jit")]
fn vzeroupper_and_vzeroall_run_without_the_interpreter() {
    assert_lowered(&[VZEROUPPER, VZEROALL]);
}

/// swapgs, clac and stac at CPL 0 (the kernel's syscall entry and exit).
const RING0_SYSTEM: &[(&str, &[u8])] = &[
    ("swapgs", &[0x0f, 0x01, 0xf8]),
    ("clac", &[0x0f, 0x01, 0xca]),
    ("stac", &[0x0f, 0x01, 0xcb]),
];

#[test]
fn ring0_system_instructions_match_the_interpreter() {
    run_table(RING0_SYSTEM);
}

#[test]
#[cfg(feature = "jit")]
fn ring0_system_instructions_run_without_the_interpreter() {
    let forms: Vec<&[u8]> = RING0_SYSTEM.iter().map(|(_, code)| *code).collect();
    assert_lowered(&forms);
}

/// bt/bts/btr/btc at 16 bits (66), register and memory, register and immediate offsets.
const BIT_TESTS_16: &[(&str, &[u8])] = &[
    ("bt ax, cx", &[0x66, 0x0f, 0xa3, 0xc8]),
    ("bts ax, cx", &[0x66, 0x0f, 0xab, 0xc8]),
    ("btr dx, si", &[0x66, 0x0f, 0xb3, 0xf2]),
    ("btc r9w, di", &[0x66, 0x41, 0x0f, 0xbb, 0xf9]),
    ("bt ax, 33", &[0x66, 0x0f, 0xba, 0xe0, 0x21]),
    ("bts bx, 15", &[0x66, 0x0f, 0xba, 0xeb, 0x0f]),
    ("btr word [rbx+8], 9", &[0x66, 0x0f, 0xba, 0x73, 0x08, 0x09]),
    ("btc word [rbx], 31", &[0x66, 0x0f, 0xba, 0x3b, 0x1f]),
    ("bt word [rbx], cx", &[0x66, 0x0f, 0xa3, 0x0b]),
    ("bts word [rbx+16], si", &[0x66, 0x0f, 0xab, 0x73, 0x10]),
    ("btr word [rbx+64], cx", &[0x66, 0x0f, 0xb3, 0x4b, 0x40]),
    ("btc word [rbx], si", &[0x66, 0x0f, 0xbb, 0x33]),
];

/// Bit offsets for the 16-bit forms in cx and si: beyond the word, the extremes of a signed
/// word (0x7fff and 0x8000 reach a page above and below, which the TLB has not seen), -1, and
/// offset registers whose bits 63:16 are set, of which only the low word counts.
fn bit_offsets_16() -> Vec<Vec<u8>> {
    let mov_ecx = |value: u32| [&[0xb9][..], &value.to_le_bytes()].concat();
    let mov_esi = |value: u32| [&[0xbe][..], &value.to_le_bytes()].concat();
    let mov_rcx = |value: u64| [&[0x48, 0xb9][..], &value.to_le_bytes()].concat();
    let mov_rsi = |value: u64| [&[0x48, 0xbe][..], &value.to_le_bytes()].concat();
    vec![
        vec![],
        cat(&[&mov_ecx(5), &mov_esi(21)]),
        cat(&[&mov_ecx(1000), &mov_esi(0x7fff)]),
        cat(&[&mov_ecx(0xffff), &mov_esi(0x8000)]),
        cat(&[&mov_rcx(0xabcd_0000_0005), &mov_rsi(0x1234_5678_8003)]),
    ]
}

fn bit_tests_16() -> Vec<(&'static str, Vec<u8>)> {
    let mut cases = Vec::new();
    for offsets in bit_offsets_16() {
        for (name, code) in BIT_TESTS_16 {
            cases.push((*name, cat(&[&offsets, CMP_RAX_RBX, code, READ_FLAGS])));
            cases.push((*name, cat(&[&offsets, code, code])));
        }
    }
    cases
}

#[test]
fn bit_tests_16_match_the_interpreter() {
    run_cases(&bit_tests_16(), false);
}

/// The oracle itself: an offset of -1 (cx = 0xffff) names bit 15 of the word below the address.
#[test]
fn bts_word_with_offset_minus_one_sets_bit_15_of_the_word_below() {
    const CARRY_FLAG: u64 = 1;
    // mov ecx, 0xffff; bts word [rbx], cx; hlt
    let code = warmed(&[0xb9, 0xff, 0xff, 0, 0, 0x66, 0x0f, 0xab, 0x0b, 0xf4]);
    let below = SCRATCH + 0x100 - 2;
    let result = run_checked(&code, |harness| {
        setup(harness, 1);
        harness.write(below, &[0, 0]);
    });
    assert_eq!(result.interpreter_stop, Stop::Halted);
    assert_eq!(result.interpreter.read(below, 2), [0x00, 0x80]);
    assert_eq!(result.interpreter.cpu.eflags_full() & CARRY_FLAG, 0);
}

/// The oracle itself: a 16-bit register bts changes one bit and keeps bits 63:16.
#[test]
fn bts_word_register_keeps_the_upper_bits() {
    // mov rax, 0x1111_2222_3333_0000; mov ecx, 18; bts ax, cx; hlt
    let code = warmed(&[
        0x48, 0xb8, 0x00, 0x00, 0x33, 0x33, 0x22, 0x22, 0x11, 0x11, 0xb9, 18, 0, 0, 0, 0x66, 0x0f,
        0xab, 0xc8, 0xf4,
    ]);
    let result = run_checked(&code, |harness| setup(harness, 1));
    assert_eq!(result.interpreter_stop, Stop::Halted);
    assert_eq!(result.interpreter.cpu.gpr[0], 0x1111_2222_3333_0004);
}

/// movzx and movsx into a 16-bit register (66 0f b6/b7/be/bf): bits 63:16 stay.
const EXTENDS_16: &[(&str, &[u8])] = &[
    ("movzx ax, cl", &[0x66, 0x0f, 0xb6, 0xc1]),
    ("movzx dx, ah", &[0x66, 0x0f, 0xb6, 0xd4]),
    ("movsx si, bh", &[0x66, 0x0f, 0xbe, 0xf7]),
    ("movzx ax, sil", &[0x66, 0x40, 0x0f, 0xb6, 0xc6]),
    (
        "movzx r10w, byte [rbx+5]",
        &[0x66, 0x44, 0x0f, 0xb6, 0x53, 0x05],
    ),
    ("movsx ax, byte [rbx+1]", &[0x66, 0x0f, 0xbe, 0x43, 0x01]),
    ("movzx cx, word [rbx]", &[0x66, 0x0f, 0xb7, 0x0b]),
    ("movsx dx, r9w", &[0x66, 0x41, 0x0f, 0xbf, 0xd1]),
];

#[test]
fn extends_16_match_the_interpreter() {
    run_table(EXTENDS_16);
}

const PUSHFW: &[u8] = &[0x66, 0x9c];
const LEAVEW: &[u8] = &[0x66, 0xc9];
const STD: &[u8] = &[0xfd];
/// pop ax
const POP_AX: &[u8] = &[0x66, 0x58];

/// pushf and pushfw over flags from a lazy record (cmp), from a bit test (only CF changed, in
/// `Cpu::eflags`) and with DF set, and leave with a 16-bit operand. pushfw and leavew run in the
/// interpreter on every backend (see the aarch64 `pushf`); they are here so a lowering of them
/// has its cases.
fn flag_pushes() -> Vec<(&'static str, Vec<u8>)> {
    let bt_rax_rcx: &[u8] = &[0x48, 0x0f, 0xa3, 0xc8];
    let mut cases = Vec::new();
    for (name, push) in [("pushf", PUSHF), ("pushfw", PUSHFW)] {
        cases.push((name, cat(&[CMP_RAX_RBX, push])));
        cases.push((name, cat(&[CMP_RAX_RBX, bt_rax_rcx, push])));
        cases.push((name, cat(&[STD, CMP_RAX_RBX, push, POP_RAX])));
        cases.push((name, cat(&[push, push, POP_AX])));
    }
    cases.push(("leavew", LEAVEW.to_vec()));
    cases.push(("leavew after cmp", cat(&[CMP_RAX_RBX, LEAVEW, READ_FLAGS])));
    cases
}

#[test]
fn flag_pushes_and_leavew_match_the_interpreter() {
    run_cases(&flag_pushes(), false);
}

/// pushf with the system flags it pushes as they are (NT, IOPL, AC, ID) and with RF, which it
/// clears in the image; RF is still set when pushf is the first instruction to run.
#[test]
fn pushf_with_system_flags_matches_the_interpreter() {
    const NESTED_TASK: u64 = 1 << 14;
    const IOPL_3: u64 = 3 << 12;
    const RESUME: u64 = 1 << 16;
    const ALIGNMENT_CHECK: u64 = 1 << 18;
    const ID: u64 = 1 << 21;
    let system = NESTED_TASK | IOPL_3 | ALIGNMENT_CHECK | ID;
    let cases = [
        (
            warmed(&cat(&[CMP_RAX_RBX, PUSHF, POP_RAX, &[0xf4]])),
            system,
        ),
        (cat(&[PUSHF, POP_RAX, &[0xf4]]), system | RESUME),
    ];
    for (code, flags) in cases {
        let result = run_checked(&code, |harness| {
            setup(harness, 1);
            harness.cpu.eflags |= flags;
        });
        assert_eq!(result.interpreter_stop, Stop::Halted);
    }
}

/// A leavew whose load faults (rbp unmapped) changes neither rsp nor rbp.
#[test]
fn a_faulting_leavew_matches_the_interpreter() {
    let result = run_checked(&warmed(&[0x66, 0xc9, 0xf4]), |harness| {
        setup(harness, 1);
        harness.cpu.gpr[5] = 0x7fff_ffff_f000;
    });
    assert!(matches!(result.interpreter_stop, Stop::Fault { .. }));
}

#[test]
#[cfg(feature = "jit")]
fn sixteen_bit_forms_run_without_the_interpreter() {
    let mut forms: Vec<&[u8]> = BIT_TESTS_16.iter().map(|(_, code)| *code).collect();
    forms.extend(EXTENDS_16.iter().map(|(_, code)| *code));
    assert_lowered(&forms);
}

/// The MMX instructions Windows 11 runs most (`MmxForm`), each over registers whose sign and
/// exponent fields are not all ones and an x87 unit that is not in MMX state, so a missed side
/// effect shows: every one writes ones there and sets TOP = 0 and all tags valid. REX.R and REX.B
/// do not reach an mm register number.
const MMX: &[(&str, &[u8])] = &[
    ("movq mm1, mm2", &[0x0f, 0x6f, 0xca]),
    ("movq mm1, mm2 (REX.B, ignored)", &[0x41, 0x0f, 0x6f, 0xca]),
    ("movq mm3, [rbx+8]", &[0x0f, 0x6f, 0x5b, 0x08]),
    ("movq mm7, mm7", &[0x0f, 0x6f, 0xff]),
    ("movq [rbx+0x10], mm4", &[0x0f, 0x7f, 0x63, 0x10]),
    ("movq mm5, mm0", &[0x0f, 0x6f, 0xe8]),
    ("movd mm2, eax", &[0x0f, 0x6e, 0xd0]),
    ("movd mm6, [rbx+4]", &[0x0f, 0x6e, 0x73, 0x04]),
    ("movq mm1, rcx", &[0x48, 0x0f, 0x6e, 0xc9]),
    ("movq mm0, [rbx]", &[0x0f, 0x6f, 0x03]),
    ("movd edx, mm3", &[0x0f, 0x7e, 0xda]),
    ("movd [rbx+0x18], mm5", &[0x0f, 0x7e, 0x6b, 0x18]),
    ("movq r9, mm2", &[0x49, 0x0f, 0x7e, 0xd1]),
    ("movd r10d, mm1", &[0x41, 0x0f, 0x7e, 0xca]),
    ("paddb mm1, mm2", &[0x0f, 0xfc, 0xca]),
    ("paddb mm0, [rbx+8]", &[0x0f, 0xfc, 0x43, 0x08]),
    ("paddb mm1, mm2 (REX.R, ignored)", &[0x44, 0x0f, 0xfc, 0xca]),
    ("psubb mm3, mm4", &[0x0f, 0xf8, 0xdc]),
    ("paddw mm2, mm5", &[0x0f, 0xfd, 0xd5]),
    ("paddd mm6, mm7", &[0x0f, 0xfe, 0xf7]),
    ("paddq mm1, [rbx]", &[0x0f, 0xd4, 0x0b]),
    ("psubq mm2, mm3", &[0x0f, 0xfb, 0xd3]),
    ("pand mm1, mm2", &[0x0f, 0xdb, 0xca]),
    ("pandn mm3, [rbx]", &[0x0f, 0xdf, 0x1b]),
    ("por mm4, mm5", &[0x0f, 0xeb, 0xe5]),
    ("pxor mm6, mm6", &[0x0f, 0xef, 0xf6]),
    ("pcmpeqb mm1, mm2", &[0x0f, 0x74, 0xca]),
    ("pcmpeqd mm0, [rbx]", &[0x0f, 0x76, 0x03]),
    ("pcmpgtb mm3, [rbx+8]", &[0x0f, 0x64, 0x5b, 0x08]),
    ("pcmpgtw mm4, mm5", &[0x0f, 0x65, 0xe5]),
    ("pminub mm1, mm2", &[0x0f, 0xda, 0xca]),
    ("pmaxub mm3, [rbx]", &[0x0f, 0xde, 0x1b]),
    ("pminsw mm4, mm5", &[0x0f, 0xea, 0xe5]),
    ("pmaxsw mm6, mm7", &[0x0f, 0xee, 0xf7]),
    ("paddsb mm1, mm2", &[0x0f, 0xec, 0xca]),
    ("paddusw mm3, mm4", &[0x0f, 0xdd, 0xdc]),
    ("psubsw mm5, mm6", &[0x0f, 0xe9, 0xee]),
    ("psubusb mm7, [rbx]", &[0x0f, 0xd8, 0x3b]),
    ("pavgb mm1, mm2", &[0x0f, 0xe0, 0xca]),
    ("pavgw mm3, mm4", &[0x0f, 0xe3, 0xdc]),
    ("pmullw mm5, mm6", &[0x0f, 0xd5, 0xee]),
    ("pmulhw mm1, [rbx]", &[0x0f, 0xe5, 0x0b]),
    ("pmulhuw mm2, mm3", &[0x0f, 0xe4, 0xd3]),
    ("punpcklbw mm1, mm2", &[0x0f, 0x60, 0xca]),
    ("punpcklbw mm3, [rbx+4]", &[0x0f, 0x60, 0x5b, 0x04]),
    ("punpcklwd mm4, mm5", &[0x0f, 0x61, 0xe5]),
    ("punpckldq mm6, [rbx]", &[0x0f, 0x62, 0x33]),
    ("pshufw mm1, mm2, 0x1b", &[0x0f, 0x70, 0xca, 0x1b]),
    ("pshufw mm3, [rbx+8], 0xe4", &[0x0f, 0x70, 0x5b, 0x08, 0xe4]),
    ("pshufw mm4, mm4, 0x55", &[0x0f, 0x70, 0xe4, 0x55]),
];

/// `diff_evex::setup`, then mm registers from the same random stream with sign and exponent
/// fields that are not all ones, TOP = 5 and an x87 tag word with registers empty.
fn mmx_setup(harness: &mut Harness, filling: u64) {
    const X87_REGISTER_BYTES: usize = 10;
    const FSW_TOP_FIVE: u16 = 5 << 11;
    const SOME_TAGS_EMPTY: u16 = 0x0f;
    setup(harness, filling);
    let mut rng = Rng(0x0bad_cafe_f00d_0001 ^ filling.wrapping_mul(0x9e37_79b9));
    for register in &mut harness.cpu.st {
        for byte in register.iter_mut().take(X87_REGISTER_BYTES) {
            *byte = rng.next() as u8;
        }
        register[X87_REGISTER_BYTES - 1] &= 0x7f;
    }
    harness.cpu.fsw = FSW_TOP_FIVE | 0x0041;
    harness.cpu.ftw = SOME_TAGS_EMPTY;
}

#[test]
fn mmx_instructions_match_the_interpreter() {
    for (name, code) in MMX {
        let code = warmed(&[code, &[0xf4][..]].concat());
        for filling in 0..FILLINGS {
            let result = std::panic::catch_unwind(|| {
                check_with(&code, |harness| mmx_setup(harness, filling))
            });
            if let Err(panic) = result {
                eprintln!("case `{name}`, filling {filling}");
                std::panic::resume_unwind(panic);
            }
        }
    }
}

/// The first MMX instruction leaves no x87 register empty, so fld1 overflows the stack, unmasked,
/// and the second one is #MF: the check cannot be made once for the block.
#[test]
fn an_mmx_instruction_takes_an_exception_pending_from_its_own_block() {
    const CR0_NE: u64 = 1 << 5;
    const VECTOR_X87_FLOATING_POINT: u8 = 16;
    const FCW_INVALID_UNMASKED: u16 = 0x037e;
    let code = [
        0x0f, 0x6f, 0xca, // movq mm1, mm2
        0xd9, 0xe8, // fld1
        0x0f, 0x6f, 0xdc, // movq mm3, mm4
        0xf4,
    ];
    let pending = |harness: &mut Harness| {
        mmx_setup(harness, 0);
        harness.cpu.fcw = FCW_INVALID_UNMASKED;
        harness.cpu.fsw = 0;
        harness.cpu.cr0 |= CR0_NE;
    };
    let expected = Stop::Fault {
        vector: VECTOR_X87_FLOATING_POINT,
        error_code: None,
        software: false,
    };
    check_stop_with(&warmed(&code), pending, expected);
}

#[test]
#[cfg(feature = "jit")]
fn mmx_instructions_run_without_the_interpreter() {
    let forms: Vec<&[u8]> = MMX.iter().map(|(_, code)| *code).collect();
    assert_lowered(&forms);
}

/// lea rsi, [rbx + 0x10]; lea rdi, [rbx + 0x43]: both in the page `WARM_TLB` filled, the
/// destination misaligned for every element size.
const STRING_POINTERS: &[u8] = &[0x48, 0x8d, 0x73, 0x10, 0x48, 0x8d, 0x7b, 0x43];

/// movs, stos, lods, cmps and scas without a rep prefix in 64-bit code, at every element size,
/// forwards and (std ... cld) backwards. musl's `memcpy` copies its head and tail with these.
const BARE_STRINGS: &[(&str, &[u8])] = &[
    ("movsb", &[0xa4]),
    ("movsw", &[0x66, 0xa5]),
    ("movsd", &[0xa5]),
    ("movsq", &[0x48, 0xa5]),
    ("stosb", &[0xaa]),
    ("stosw", &[0x66, 0xab]),
    ("stosd", &[0xab]),
    ("stosq", &[0x48, 0xab]),
    ("lodsb", &[0xac]),
    ("lodsw", &[0x66, 0xad]),
    ("lodsd", &[0xad]),
    ("lodsq", &[0x48, 0xad]),
    ("cmpsb", &[0xa6]),
    ("cmpsw", &[0x66, 0xa7]),
    ("cmpsd", &[0xa7]),
    ("cmpsq", &[0x48, 0xa7]),
    ("scasb", &[0xae]),
    ("scasw", &[0x66, 0xaf]),
    ("scasd", &[0xaf]),
    ("scasq", &[0x48, 0xaf]),
];

#[test]
fn bare_string_instructions_match_the_interpreter() {
    for (name, code) in BARE_STRINGS {
        let forwards = [STRING_POINTERS, code, code, code].concat();
        let backwards = [STRING_POINTERS, STD, code, code, &[0xfc]].concat();
        // A ds override is no override in 64-bit code; an es one on the source is the same.
        let overridden = [STRING_POINTERS, &[0x3e], code, &[0x26], code].concat();
        // A page boundary between the two accesses: rsi just below the next page of rbx's.
        let mut straddle = vec![0x48, 0x8d, 0xb3, 0xfe, 0x0f, 0x00, 0x00]; // lea rsi, [rbx + 0xffe]
        straddle.extend_from_slice(&[0x48, 0x8d, 0x7b, 0x08]); // lea rdi, [rbx + 8]
        straddle.extend_from_slice(code);
        run_table(&[
            (name, &forwards),
            (name, &backwards),
            (name, &overridden),
            (name, &straddle),
        ]);
    }
}

/// A source that faults (rsi unmapped) leaves rsi, rdi and the destination as they were; so
/// does a cmps whose first operand faults.
#[test]
fn a_faulting_bare_movs_matches_the_interpreter() {
    for code in [&[0xa4][..], &[0x48, 0xa5], &[0xac], &[0xa6], &[0x48, 0xa7]] {
        let result = run_checked(&warmed(&[code, &[0xf4][..]].concat()), |harness| {
            setup(harness, 1);
            harness.cpu.gpr[6] = 0x7fff_ffff_f000;
        });
        assert!(matches!(result.interpreter_stop, Stop::Fault { .. }));
    }
}

/// A gs override is left to the interpreter (its base would have to be added), and matches it.
#[test]
fn a_bare_movs_with_a_gs_override_matches_the_interpreter() {
    run_table(&[("gs movsb", &[STRING_POINTERS, &[0x65, 0xa4]].concat())]);
}

#[test]
#[cfg(feature = "jit")]
fn bare_string_instructions_run_without_the_interpreter() {
    let forms: Vec<&[u8]> = BARE_STRINGS.iter().map(|(_, code)| *code).collect();
    assert_lowered_after(STRING_POINTERS, &forms);
}

/// The 8- and 16-bit multiplies: every destination form, ah..bh and the accumulator as the operand,
/// memory, and readers of all the flags, over products that fit and that do not.
const NARROW_MULTIPLIES: &[(&str, &[u8])] = &[
    ("mul bl", &[0xf6, 0xe3]),
    ("mul al", &[0xf6, 0xe0]),
    ("mul ah", &[0xf6, 0xe4]),
    ("mul sil", &[0x40, 0xf6, 0xe6]),
    ("imul ch", &[0xf6, 0xed]),
    ("imul r9b", &[0x41, 0xf6, 0xe9]),
    ("mul byte [rbx]", &[0xf6, 0x23]),
    ("imul byte [rbx+3]", &[0xf6, 0x6b, 0x03]),
    ("mul cx", &[0x66, 0xf7, 0xe1]),
    ("mul dx", &[0x66, 0xf7, 0xe2]),
    ("imul dx", &[0x66, 0xf7, 0xea]),
    ("imul r10w", &[0x66, 0x41, 0xf7, 0xea]),
    ("mul word [rbx+2]", &[0x66, 0xf7, 0x63, 0x02]),
    ("imul word [rbx]", &[0x66, 0xf7, 0x2b]),
    ("imul dx, r9w", &[0x66, 0x41, 0x0f, 0xaf, 0xd1]),
    ("imul ax, [rbx]", &[0x66, 0x0f, 0xaf, 0x03]),
    ("imul cx, dx, 0x1234", &[0x66, 0x69, 0xca, 0x34, 0x12]),
    ("imul r8w, [rbx], -3", &[0x66, 0x44, 0x6b, 0x03, 0xfd]),
];

#[test]
fn narrow_multiplies_match_the_interpreter() {
    // mov eax, imm32; mov ecx, imm32; mov edx, imm32
    const PRODUCTS: [[u32; 3]; 4] = [
        [0x0000_0003, 0x0005_0505, 0x0007_0007],
        [0xffff_ff80, 0x1234_ff7f, 0x0000_8000],
        [0x5555_8080, 0x0000_80ff, 0xffff_ffff],
        [0x0000_1000, 0x0000_0010, 0x0000_0000],
    ];
    // seto r11b; setc r12b; sets r13b; setz r14b; setp r15b; pushfq; pop rsi
    const READ_FLAGS: &[u8] = &[
        0x41, 0x0f, 0x90, 0xc3, 0x41, 0x0f, 0x92, 0xc4, 0x41, 0x0f, 0x98, 0xc5, 0x41, 0x0f, 0x94,
        0xc6, 0x41, 0x0f, 0x9a, 0xc7, 0x9c, 0x5e,
    ];
    for (name, multiply) in NARROW_MULTIPLIES {
        for [eax, ecx, edx] in PRODUCTS {
            let mut code = Vec::new();
            for (opcode, value) in [(0xb8, eax), (0xb9, ecx), (0xba, edx)] {
                code.push(opcode);
                code.extend(value.to_le_bytes());
            }
            // A cmp whose record may still be deferred when the multiply replaces it.
            code.extend([0x48, 0x39, 0xc8]);
            code.extend(*multiply);
            let with_flags = [&code[..], READ_FLAGS].concat();
            // xor ecx, ecx: the multiply's flags are dead.
            let without_flags = [&code[..], &[0x31, 0xc9]].concat();
            run_table(&[(name, &with_flags), (name, &without_flags)]);
        }
    }
}

#[cfg(feature = "jit")]
#[test]
fn narrow_multiplies_are_lowered() {
    let forms: Vec<&[u8]> = NARROW_MULTIPLIES.iter().map(|(_, code)| *code).collect();
    assert_lowered(&forms);
}
