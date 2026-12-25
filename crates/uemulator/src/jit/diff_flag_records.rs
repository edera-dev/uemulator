//! Flag records that generated code does not store because it expects them to be overwritten
//! (a link past the store, a join where the flags are dead, a record that outlives the register it
//! was in). Whoever does look must still see the right flags: a deadline between any two blocks,
//! where an interrupt would push them, and a fault between two writers.

use super::diff_evex::setup;
use super::diff_tests::*;
use crate::cpu::cet::{CET_SH_STK_EN, CR4_CET};
use crate::testkit::*;

const JNZ: u8 = 0x5;
const R12: usize = 12;
const R13: usize = 13;
const R15: usize = 15;

/// Runs `code` on the JIT a few instructions at a time and compares everything with the
/// interpreter at every stop.
#[track_caller]
fn check_every_stop(code: &[u8], setup: impl Fn(&mut Harness), rng: &mut Rng) {
    const STOPS: usize = 3000;
    let mut interpreter = Harness::new(code);
    let mut jit = Harness::new(code);
    setup(&mut interpreter);
    setup(&mut jit);
    if !jit.enable_jit() {
        return;
    }
    for _ in 0..STOPS {
        let limit = 1 + rng.below(60);
        let stop = jit.run(limit);
        // A fault is not retired, but its attempt is counted.
        let behind = jit.cpu.icount - interpreter.cpu.icount;
        // Only links forward skip the deadline check, so a run ends at the latest after going
        // once more through the code, whose instructions have at least a byte each.
        assert!(
            behind <= limit + code.len() as u64,
            "{behind} instructions with a deadline after {limit}: {code:02x?}"
        );
        let expected = interpreter.run(behind);
        assert_eq!(stop, expected, "{code:02x?}");
        assert_eq!(jit.snapshot(), interpreter.snapshot(), "{code:02x?}");
        if stop != Stop::Limit {
            return;
        }
    }
    panic!("the snippet did not end: {code:02x?}");
}

fn seeded(harness: &mut Harness) {
    const CR4_OSFXSR: u64 = 1 << 9;
    seed_registers_and_memory(harness);
    harness.cpu.cr4 |= CR4_OSFXSR;
}

#[test]
fn a_loop_of_two_blocks_shows_its_flags_at_every_deadline() {
    // The shape of gzip's longest_match, whose two blocks each start by overwriting the flags.
    //   mov ecx, 0x7fff; mov r9d, 200
    // top:
    //   mov edx, ecx; add rdx, rbx; cmp byte [rbx + 5], dl; jne next; xor eax, eax
    // next:
    //   (48 nops, so that `next` is not in the first block's region)
    //   and ecx, 0x7ff; movzx ecx, word [rbx + 2*rcx]; cmp ecx, 100; jb done; dec r9d; jne top
    // done:
    //   hlt
    let mut code = vec![0xb9, 0xff, 0x7f, 0, 0, 0x41, 0xb9, 200, 0, 0, 0];
    let top = code.len();
    code.extend_from_slice(&[
        0x89, 0xca, 0x48, 0x01, 0xda, 0x38, 0x53, 0x05, 0x75, 50, 0x31, 0xc0,
    ]);
    code.extend_from_slice(&[0x90; 48]);
    code.extend_from_slice(&[
        0x81, 0xe1, 0xff, 0x07, 0, 0, 0x0f, 0xb7, 0x0c, 0x4b, 0x83, 0xf9, 100, 0x72, 0x05, 0x41,
        0xff, 0xc9, 0x75,
    ]);
    code.push((top as i64 - (code.len() as i64 + 1)) as u8);
    code.push(HLT);
    check_every_stop(&code, seeded, &mut Rng(1));
}

#[test]
fn a_jmp_back_to_a_flag_writer_shows_its_flags_at_every_deadline() {
    // top: add rax, rcx; sub edx, eax; dec dword [rbx]; js done; cmp rax, rdx; jmp top; done: hlt
    let code = [
        0x48, 0x01, 0xc8, 0x29, 0xc2, 0xff, 0x0b, 0x78, 0x05, 0x48, 0x39, 0xd0, 0xeb, 0xf2, HLT,
    ];
    let setup = |harness: &mut Harness| {
        seeded(harness);
        let counter = harness.cpu.gpr[RBX];
        harness.write(counter, &500u32.to_le_bytes());
    };
    check_every_stop(&code, setup, &mut Rng(2));
}

#[test]
fn a_fault_after_the_result_was_overwritten_shows_its_flags() {
    #[rustfmt::skip]
    let writers: &[&[u8]] = &[
        &[0x48, 0x01, 0xc8],       // add rax, rcx
        &[0x29, 0xc8],             // sub eax, ecx
        &[0x21, 0xc8],             // and eax, ecx
        &[0x48, 0x31, 0xc8],       // xor rax, rcx
        &[0x48, 0x39, 0xc8],       // cmp rax, rcx
        &[0x48, 0x39, 0xc1],       // cmp rcx, rax
        &[0x48, 0x85, 0xc0],       // test rax, rax
        &[0x85, 0xc8],             // test eax, ecx
        &[0xa9, 0xf0, 0, 0, 0x80], // test eax, 0x800000f0
        &[0x83, 0xf8, 0x11],       // cmp eax, 0x11
        &[0x48, 0x3b, 0x03],       // cmp rax, [rbx]
        &[0x38, 0x03],             // cmp [rbx], al
        &[0x38, 0xe0],             // cmp al, ah
        &[0xff, 0xc0],             // inc eax
        &[0x48, 0xff, 0xc8],       // dec rax
        &[0x48, 0xf7, 0xd8],       // neg rax
        &[0xc1, 0xe0, 0x03],       // shl eax, 3
        &[0xd3, 0xf8],             // sar eax, cl
        &[0x0f, 0xaf, 0xc1],       // imul eax, ecx
        &[0x48, 0x11, 0xc8],       // adc rax, rcx
        &[0x19, 0xc0],             // sbb eax, eax
    ];
    #[rustfmt::skip]
    let overwriters: &[&[u8]] = &[
        &[0x31u8, 0xc0][..0],                         // nothing
        &[0x89, 0xf0],                                // mov eax, esi
        &[0x89, 0xf1],                                // mov ecx, esi
        &[0x89, 0xf0, 0x89, 0xf1],                    // both
        &[0x89, 0xf1, 0x89, 0xf0],                    // the other way round
        &[0x89, 0xf0, 0x89, 0xf9, 0x89, 0xd0],        // eax, ecx, eax
        &[0x8b, 0x03],                                // mov eax, [rbx]
        &[0x0f, 0xb7, 0x43, 0x08, 0x50, 0x59],        // movzx eax, word [rbx+8]; push rax; pop rcx
        &[0x48, 0x91],                                // xchg rax, rcx
    ];
    let values = [0x7f, 0x8000_0000];
    for before in [&[0xf9u8][..], &[0x48, 0xd1, 0xe2]] {
        for writer in writers {
            for overwriter in overwriters {
                for ending in [
                    // mov rdx, [r13] (faults); add rdx, rdx; hlt
                    &[0x49, 0x8b, 0x55, 0x00, 0x48, 0x01, 0xd2, HLT][..],
                    // cmp rdx, [r13] (faults); hlt
                    &[0x49, 0x3b, 0x55, 0x00, HLT],
                    // adc rdx, [r13] (faults); hlt
                    &[0x49, 0x13, 0x55, 0x00, HLT],
                    // jc +2; js +0; add rdx, rdx; hlt
                    &[0x72, 0x02, 0x78, 0x00, 0x48, 0x01, 0xd2, HLT],
                    // setbe dl; add rcx, rcx; hlt
                    &[0x0f, 0x96, 0xc2, 0x48, 0x01, 0xc9, HLT],
                ] {
                    let code = [before, writer, overwriter, ending].concat();
                    for rax in values {
                        for rcx in [1, u64::MAX] {
                            let result = run_serialized(&code, |harness| {
                                seeded(harness);
                                harness.cpu.gpr[RAX] = rax;
                                harness.cpu.gpr[RCX] = rcx;
                                // Not canonical.
                                harness.cpu.gpr[R13] = 1 << 63;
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

/// An instruction that writes a register of the record and goes to the interpreter for some
/// operands: that way does not pass the store which would have kept the old value. The conversions
/// have such operands where the host's own do not serve: without FEAT_AFP, and here because an
/// exception is unmasked (`Cpu::code_tag`).
#[test]
fn a_fault_after_the_interpreter_overwrote_the_result_shows_its_flags() {
    const MXCSR_DIVIDE_BY_ZERO_UNMASKED: u32 = 0x1d80;
    // cmp eax, ecx | sub eax, ecx
    for writer in [[0x39, 0xc8], [0x29, 0xc8]] {
        // cvttsd2si eax, xmm0 | cvtsd2si eax, xmm0 | cvttsd2si rax, xmm0
        for convert in [
            &[0xf2, 0x0f, 0x2c, 0xc0][..],
            &[0xf2, 0x0f, 0x2d, 0xc0],
            &[0xf2, 0x48, 0x0f, 0x2c, 0xc0],
        ] {
            // The first compare leaves an eax with other flags where the second one's is expected;
            // the load after it might fault, or nothing would keep that eax.
            //   movq xmm0, rsi; mov eax, 0x80000005; cmp eax, ecx; mov eax, 1; mov rdx, [rbx];
            //   <writer>; <convert>; mov rdx, [r13] (faults); add rdx, rdx; hlt
            let code = [
                &[0x66, 0x48, 0x0f, 0x6e, 0xc6][..],
                &[0xb8, 0x05, 0, 0, 0x80, 0x39, 0xc8, 0xb8, 1, 0, 0, 0],
                &[0x48, 0x8b, 0x13],
                &writer[..],
                convert,
                &[0x49, 0x8b, 0x55, 0x00, 0x48, 0x01, 0xd2, HLT],
            ]
            .concat();
            for operand in [3.0, 1.5, 1e12, 1e300, f64::NAN] {
                run_checked(&code, |harness| {
                    seeded(harness);
                    harness.cpu.mxcsr = MXCSR_DIVIDE_BY_ZERO_UNMASKED;
                    harness.cpu.gpr[RCX] = 0x8000_0001;
                    harness.cpu.gpr[RSI] = operand.to_bits();
                    // Not canonical.
                    harness.cpu.gpr[R13] = 1 << 63;
                });
            }
        }
    }
}

/// A record stays pending across the vector instructions and the BMI ones without flags, and is
/// replaced by popcnt, the bit scans and the other BMI ones. Those that
/// write a general register take it from there, and some have a path through the interpreter or
/// through a checked conversion, which differ with MXCSR.
#[test]
fn a_reader_after_an_instruction_the_record_outlives_sees_the_flags() {
    const MXCSR_DEFAULT: u32 = 0x1f80;
    const MXCSR_INEXACT_UNMASKED: u32 = 0x0f80;
    const MXCSR_ROUND_UP_WITH_PRECISION_FLAG: u32 = 0x5fa0;
    #[rustfmt::skip]
    let writers: &[&[u8]] = &[
        &[0x48, 0x01, 0xc8],                   // add rax, rcx
        &[0x48, 0x39, 0xc1],                   // cmp rcx, rax
        &[0x41, 0x39, 0xc0],                   // cmp r8d, eax
        &[0xff, 0xc8],                         // dec eax
        &[0xc1, 0xe0, 0x03],                   // shl eax, 3
        &[0x0f, 0xaf, 0xc1],                   // imul eax, ecx
        &[0x48, 0x11, 0xc8],                   // adc rax, rcx
        &[0x66, 0x0f, 0x38, 0xf6, 0xc1],       // adcx eax, ecx
    ];
    #[rustfmt::skip]
    let instructions: &[&[u8]] = &[
        &[0x66, 0x0f, 0xd7, 0xc1], // pmovmskb eax, xmm1
        &[0x66, 0x0f, 0xd7, 0xca], // pmovmskb ecx, xmm2
        &[0xc5, 0xfd, 0xd7, 0xc1], // vpmovmskb eax, ymm1
        &[0x0f, 0x50, 0xc9], // movmskps ecx, xmm1
        &[0xc5, 0xfd, 0x50, 0xc1], // vmovmskpd eax, ymm1
        &[0x66, 0x0f, 0x7e, 0xc8], // movd eax, xmm1
        &[0x66, 0x48, 0x0f, 0x7e, 0xc9], // movq rcx, xmm1
        &[0x66, 0x0f, 0xc5, 0xc1, 0x03], // pextrw eax, xmm1, 0x3
        &[0x66, 0x48, 0x0f, 0x3a, 0x16, 0xc9, 0x01], // pextrq rcx, xmm1, 0x1
        &[0xf2, 0x0f, 0x2c, 0xc1], // cvttsd2si eax, xmm1
        &[0xf3, 0x48, 0x0f, 0x2d, 0xc9], // cvtss2si rcx, xmm1
        &[0xf3, 0x48, 0x0f, 0x2c, 0x03], // cvttss2si rax, [rbx]
        &[0xc5, 0xfb, 0x93, 0xc1], // kmovd eax, k1
        &[0xc4, 0xe1, 0xfb, 0x93, 0xc9], // kmovq rcx, k1
        &[0xf3, 0x0f, 0xb8, 0xc1], // popcnt eax, ecx
        &[0xf3, 0x48, 0x0f, 0xb8, 0xc9], // popcnt rcx, rcx
        &[0x66, 0xf3, 0x0f, 0xb8, 0xc8], // popcnt cx, ax
        &[0xf3, 0x48, 0x0f, 0xb8, 0x03], // popcnt rax, [rbx]
        &[0xf3, 0x4d, 0x0f, 0xb8, 0xc1], // popcnt r8, r9
        &[0xc4, 0xe2, 0x70, 0xf7, 0xc1], // bextr eax, ecx, ecx
        &[0xc4, 0xe2, 0xfb, 0xf6, 0xc9], // mulx rcx, rax, rcx
        &[0x0f, 0x11, 0x4b, 0x10], // movups [rbx+0x10], xmm1
        &[0x0f, 0x28, 0x1b], // movaps xmm3, [rbx]
        &[0x66, 0x0f, 0x38, 0, 0xca], // pshufb xmm1, xmm2
        &[0x66, 0x0f, 0x3a, 0x0f, 0xca, 0x05], // palignr xmm1, xmm2, 0x5
        &[0x0f, 0x38, 0xcb, 0xca], // sha256rnds2 xmm1, xmm2, xmm0
        &[0x0f, 0x38, 0xcd, 0xca], // sha256msg2 xmm1, xmm2
        &[0x0f, 0x3a, 0xcc, 0xca, 0x01], // sha1rnds4 xmm1, xmm2, 0x1
        &[0x66, 0x0f, 0x38, 0xdc, 0xca], // aesenc xmm1, xmm2
        &[0x0f, 0x58, 0xca], // addps xmm1, xmm2
        &[0xc5, 0xed, 0x58, 0x0b], // vaddpd ymm1, ymm2, [rbx]
        &[0xf2, 0x0f, 0x51, 0xca], // sqrtsd xmm1, xmm2
        &[0x0f, 0x5b, 0xca], // cvtdq2ps xmm1, xmm2
        &[0xf2, 0x48, 0x0f, 0x2a, 0xc9], // cvtsi2sd xmm1, rcx
        &[0xc5, 0xed, 0xfe, 0xcb], // vpaddd ymm1, ymm2, ymm3
        &[0x62, 0xf3, 0x6d, 0x48, 0x25, 0xcb, 0x96], // vpternlogd zmm1, zmm2, zmm3, 0x96
        &[0x62, 0xf1, 0x75, 0x48, 0x74, 0xca], // vpcmpeqb k1, zmm1, zmm2
        &[0x62, 0xf3, 0x75, 0x48, 0x1f, 0xca, 0x01], // vpcmpltd k1, zmm1, zmm2
        &[0x62, 0xf2, 0x7d, 0x48, 0x7a, 0xc8], // vpbroadcastb zmm1, eax
        &[0xc5, 0xfb, 0x92, 0xc9], // kmovd k1, ecx
        &[0x66, 0x0f, 0x3a, 0x22, 0xc9, 0x02], // pinsrd xmm1, ecx, 0x2
        &[0xc5, 0xf8, 0x77], // vzeroupper
        &[0xc4, 0xe2, 0x7d, 0x20, 0xca], // vpmovsxbw ymm1, xmm2
        &[0x62, 0xf1, 0x7f, 0x48, 0x7f, 0x0b], // vmovdqu8 [rbx], zmm1
        &[0x0f, 0xfc, 0xca], // paddb mm1, mm2
        &[0x0f, 0x7e, 0xc8], // movd eax, mm1
        &[0xc4, 0xe2, 0x70, 0xf2, 0xc0], // andn eax, ecx, eax
        &[0xc4, 0xe2, 0xb8, 0xf2, 0x0b], // andn rcx, r8, [rbx]
        &[0xc4, 0xe2, 0x78, 0xf5, 0xc1], // bzhi eax, ecx, eax
        &[0xc4, 0x62, 0xf0, 0xf5, 0xc0], // bzhi r8, rax, rcx
        &[0xc4, 0xe2, 0x78, 0xf3, 0xc9], // blsr eax, ecx
        &[0xc4, 0xe2, 0xf0, 0xf3, 0xd9], // blsi rcx, rcx
        &[0xc4, 0xe2, 0xb8, 0xf3, 0x13], // blsmsk r8, [rbx]
        &[0xc4, 0xe2, 0xf0, 0xf7, 0x03], // bextr rax, [rbx], rcx
        &[0xc4, 0x42, 0xf0, 0xf7, 0xc1], // bextr r8, r9, rcx
        &[0xc4, 0xe3, 0x7b, 0xf0, 0xc1, 0x07], // rorx eax, ecx, 0x7
        &[0xc4, 0x63, 0xfb, 0xf0, 0x03, 0x21], // rorx r8, [rbx], 0x21
        &[0xc4, 0xe2, 0x71, 0xf7, 0xc8], // shlx ecx, eax, ecx
        &[0xc4, 0xc2, 0xf2, 0xf7, 0xc1], // sarx rax, r9, rcx
        &[0xc4, 0x42, 0xab, 0xf7, 0xc1], // shrx r8, r9, r10
        &[0xc4, 0xc2, 0xfb, 0xf6, 0xc1], // mulx rax, rax, r9
        &[0xc4, 0xe2, 0xbb, 0xf6, 0x13], // mulx rdx, r8, [rbx]
        &[0xf3, 0x0f, 0xbc, 0xc1], // tzcnt eax, ecx
        &[0xf3, 0x4c, 0x0f, 0xbc, 0xc0], // tzcnt r8, rax
        &[0xf3, 0x48, 0x0f, 0xbd, 0xc9], // lzcnt rcx, rcx
        &[0xf3, 0x0f, 0xbd, 0x03], // lzcnt eax, [rbx]
        &[0x0f, 0xbc, 0xc1], // bsf eax, ecx
        &[0x48, 0x0f, 0xbc, 0xc1], // bsf rax, rcx
        &[0x48, 0x0f, 0xbc, 0xc9], // bsf rcx, rcx
        &[0x0f, 0xbd, 0xc8], // bsr ecx, eax
        &[0x48, 0x0f, 0xbd, 0x03], // bsr rax, [rbx]
        &[0x4d, 0x0f, 0xbd, 0xc1], // bsr r8, r9
        &[0x48, 0x91], // xchg rcx, rax
        &[0x91], // xchg ecx, eax
        &[0x49, 0x90], // xchg r8, rax
        &[0x44, 0x87, 0xc9], // xchg ecx, r9d
        &[0x45, 0x31, 0xc0], // xor r8d, r8d
        &[0x4d, 0x31, 0xc0], // xor r8, r8
        &[0x49, 0x31, 0xc0], // xor r8, rax
        &[0x4d, 0x01, 0xc8], // add r8, r9
        &[0x49, 0x11, 0xc8], // adc r8, rcx
        &[0x49, 0x81, 0xe8, 0x45, 0x23, 0x01, 0], // sub r8, 0x12345
        &[0x49, 0x83, 0xd8, 0xff], // sbb r8, 0xffffffffffffffff
        &[0x49, 0xff, 0xc0], // inc r8
        &[0x49, 0xff, 0xc9], // dec r9
        &[0x49, 0xc1, 0xe0, 0x05], // shl r8, 0x5
        &[0x49, 0xc1, 0xf9, 0x3f], // sar r9, 0x3f
    ];
    #[rustfmt::skip]
    let endings: &[&[u8]] = &[
        // mov rdx, [r13] (faults); add rdx, rdx; hlt
        &[0x49, 0x8b, 0x55, 0x00, 0x48, 0x01, 0xd2, HLT],
        // adc rdx, [r13] (faults); hlt
        &[0x49, 0x13, 0x55, 0x00, HLT],
        // jc +2; jle +0; add rdx, rdx; hlt
        &[0x72, 0x02, 0x7e, 0x00, 0x48, 0x01, 0xd2, HLT],
        // setbe dl; hlt
        &[0x0f, 0x96, 0xc2, HLT],
        // add rcx, rcx; hlt
        &[0x48, 0x01, 0xc9, HLT],
    ];
    for writer in writers {
        for instruction in instructions {
            for (index, ending) in endings.iter().enumerate() {
                let code = [&[0xf9], *writer, *instruction, *ending].concat();
                let states = [
                    (0, MXCSR_DEFAULT),
                    (3, MXCSR_INEXACT_UNMASKED),
                    (1, MXCSR_ROUND_UP_WITH_PRECISION_FLAG),
                ];
                // The way through the instruction does not depend on what follows it.
                for &(filling, mxcsr) in &states[..if index == 0 { 3 } else { 1 }] {
                    let result = run_serialized(&code, |harness| {
                        setup(harness, filling);
                        harness.cpu.mxcsr = mxcsr;
                        harness.cpu.gpr[RAX] = 0x8000_0000;
                        harness.cpu.gpr[RCX] = if filling == 3 { 0 } else { u64::MAX };
                        // Values the conversions take and round.
                        harness.cpu.xmm[1] = 2.5f64.to_bits() as u128 | 1 << 127;
                        // Not canonical.
                        harness.cpu.gpr[R13] = 1 << 63;
                    });
                    if let Some(difference) = difference_in(&result, HOT_RAM) {
                        panic!("{code:02x?} filling {filling} mxcsr {mxcsr:#x}: {difference}");
                    }
                }
            }
        }
    }
}

/// bt behind a logic instruction, whose record it turns into one with a CF, both while that is
/// pending and once it is stored (`Gen::bit_test_after_logic`).
#[test]
fn a_bit_test_after_a_logic_instruction_replaces_only_its_carry() {
    #[rustfmt::skip]
    let logic: &[&[u8]] = &[
        &[0x21, 0xc8],             // and eax, ecx
        &[0x48, 0x31, 0xc8],       // xor rax, rcx
        &[0x4d, 0x09, 0xc8],       // or r8, r9
        &[0x84, 0xc9],             // test cl, cl
        &[0x66, 0x85, 0xc8],       // test ax, cx
        &[0x31, 0xc0],             // xor eax, eax
        &[0x48, 0x85, 0x03],       // test [rbx], rax
    ];
    #[rustfmt::skip]
    let middles: &[&[u8]] = &[
        &[],
        &[0x4c, 0x89, 0xc8, 0x4d, 0x89, 0xd0, 0x4c, 0x89, 0xc9], // mov rax, r9; mov r8, r10; mov rcx, r9
    ];
    #[rustfmt::skip]
    let tests: &[&[u8]] = &[
        &[0x0f, 0xba, 0xe0, 0x05],       // bt eax, 5
        &[0x48, 0x0f, 0xba, 0xe1, 0x3f], // bt rcx, 63
        &[0x41, 0x0f, 0xa3, 0xc8],       // bt r8d, ecx
        &[0x4c, 0x0f, 0xa3, 0xc2],       // bt rdx, r8
        &[0x66, 0x0f, 0xa3, 0xc8],       // bt ax, cx
        &[0x0f, 0xba, 0x23, 0x07],       // bt dword [rbx], 7
        &[0x0f, 0xba, 0xe8, 0x05],       // bts eax, 5
    ];
    #[rustfmt::skip]
    let endings: &[&[u8]] = &[
        &[HLT],
        &[0x72, 0x03, 0x48, 0xff, 0xc2, HLT],              // jc +3; inc rdx; hlt
        &[0x76, 0x03, 0x48, 0xff, 0xc2, HLT],              // jbe +3; inc rdx; hlt
        &[0x7c, 0x03, 0x48, 0xff, 0xc2, HLT],              // jl +3; inc rdx; hlt
        &[0x48, 0x11, 0xd2, HLT],                          // adc rdx, rdx; hlt
        &[0x0f, 0x42, 0xd1, 0x48, 0x01, 0xc9, HLT],        // cmovc edx, ecx; add rcx, rcx; hlt
        &[0x49, 0x8b, 0x55, 0x00, 0x48, 0x01, 0xd2, HLT],  // mov rdx, [r13] (faults); ...
    ];
    for logic in logic {
        for middle in middles {
            for test in tests {
                for ending in endings {
                    let code = [&[0xf9], *logic, *middle, *test, *ending].concat();
                    for (rax, rcx) in [
                        (0x20, 0xffff_ffff_ffff_ffe5),
                        (0xf0f0, 0x8000_0000_0000_0f04),
                    ] {
                        assert_jit_matches_interpreter(&code, |harness| {
                            seeded(harness);
                            harness.cpu.gpr[RAX] = rax;
                            harness.cpu.gpr[RCX] = rcx;
                        });
                    }
                }
            }
        }
    }
}

/// A block that loops to itself hands its record on from round to round (`Gen::vector_loop`),
/// where a load of the next round faults, or a deadline ends the run.
#[test]
fn a_loop_to_itself_shows_the_flags_of_the_round_before() {
    const R14: usize = 14;
    #[rustfmt::skip]
    let writers: &[&[u8]] = &[
        &[0x48, 0x01, 0xc8],                   // add rax, rcx
        &[0x48, 0x39, 0xc1],                   // cmp rcx, rax
        &[0x41, 0x39, 0xc0],                   // cmp r8d, eax
        &[0x49, 0x83, 0xf8, 0x05],             // cmp r8, 5
        &[0xff, 0xc9],                         // dec ecx
        &[0x49, 0xff, 0xc0],                   // inc r8
        &[0x48, 0x39, 0xc1, 0xff, 0xc9],       // cmp rcx, rax; dec ecx
        &[0xc1, 0xe0, 0x03],                   // shl eax, 3
        &[0x0f, 0xaf, 0xc1],                   // imul eax, ecx
        &[0x48, 0x11, 0xc8],                   // adc rax, rcx
        &[0xf7, 0xd8],                         // neg eax
        &[0x85, 0xc9],                         // test ecx, ecx
        &[0x31, 0xc8, 0x89, 0xf0],             // xor eax, ecx; mov eax, esi
        &[0x48, 0x3b, 0x03],                   // cmp rax, [rbx]
        &[0xf3, 0x0f, 0xb8, 0xc1],             // popcnt eax, ecx
        &[0xf3, 0x0f, 0xbc, 0xc1],             // tzcnt eax, ecx
        &[0x66, 0x0f, 0x38, 0xf6, 0xc1],       // adcx eax, ecx
    ];
    // What the round does before the writer: nothing, or a vector instruction.
    let middles: &[&[u8]] = &[&[], &[0x66, 0x0f, 0xef, 0xc1]];
    for (seed, writer) in writers.iter().enumerate() {
        for middle in middles {
            // The branch ends the block, or a jmp back does.
            for (condition, jumps_back) in [0x2, 0x3, 0x4, 0x5, 0x8, 0x9, 0xa, 0xb, 0xe, 0xf]
                .into_iter()
                .flat_map(|condition| [(condition, false), (condition, true)])
            {
                // top: mov rdx, [r14] (faults in the end); lea r14, [r14 + r14]; <middle>;
                //      <writer>; jcc top; jmp top or hlt
                let mut code = [
                    &[0x49, 0x8b, 0x16, 0x4f, 0x8d, 0x34, 0x36],
                    *middle,
                    *writer,
                ]
                .concat();
                code.push(0x70 | condition);
                code.push((-(code.len() as i64 + 1)) as u8);
                if jumps_back {
                    code.push(0xeb);
                    code.push((-(code.len() as i64 + 1)) as u8);
                } else {
                    code.push(HLT);
                }
                let setup = |harness: &mut Harness| {
                    seeded(harness);
                    harness.cpu.gpr[RAX] = 0x8000_0001;
                    harness.cpu.gpr[RCX] = 7;
                    harness.cpu.gpr[R14] = harness.cpu.gpr[RBX] & !0xfff; // Not canonical in the end.
                };
                check_every_stop(&code, setup, &mut Rng(seed as u64 + 1));
            }
        }
    }
}

/// More vector registers than there are slots, each round moving them on: the slots at the end of
/// a round are not those at its start, and the values change places.
#[test]
fn a_loop_moves_its_vector_registers_between_slots() {
    const COPY: [u8; 2] = [0x0f, 0x6f];
    for used in 2..=14u8 {
        for step in 1..used.min(5) {
            // top: movdqa xmm15, xmm0; movdqa xmm0, xmm(step); ...; paddd xmm0, xmm15; dec ecx;
            //      jne top; hlt
            let mut code = Vec::new();
            let mut copy = |to: u8, from: u8| {
                code.push(0x66);
                let rex = 0x40 | (to >> 3) << 2 | from >> 3;
                code.push(rex);
                code.extend_from_slice(&COPY);
                code.push(0xc0 | (to & 7) << 3 | from & 7);
            };
            copy(15, 0);
            for register in 0..used - step {
                copy(register, register + step);
            }
            copy(used - 1, 15);
            code.extend_from_slice(&[0x66, 0x41, 0x0f, 0xfe, 0xc7, 0xff, 0xc9, 0x75]);
            code.push((-(code.len() as i64 + 1)) as u8);
            code.push(HLT);
            check_every_stop(
                &code,
                |harness| {
                    setup(harness, 0);
                    harness.cpu.gpr[RCX] = 40;
                },
                &mut Rng(u64::from(used * 8 + step)),
            );
        }
    }
}

/// A stack run and its out-of-line fallback meet with one record pending, so neither may leave it
/// somewhere the other does not. The first pass through a block takes the fallback: nothing has
/// put the stack in the TLB.
#[test]
fn a_fault_after_a_stack_run_overwrote_the_result_shows_its_flags() {
    #[rustfmt::skip]
    let writers: &[&[u8]] = &[
        &[0x48, 0x83, 0xc4, 0x08], // add rsp, 8
        &[0x48, 0x39, 0xcc],       // cmp rsp, rcx
        &[0x48, 0x39, 0xe1],       // cmp rcx, rsp
        &[0x48, 0x01, 0xc8],       // add rax, rcx
        &[0x48, 0x39, 0xc8],       // cmp rax, rcx
        &[0x48, 0xc1, 0xe0, 0x03], // shl rax, 3
        &[0x48, 0xff, 0xc8],       // dec rax
        &[0x48, 0x1b, 0x03],       // sbb rax, [rbx]
        &[0x48, 0x03, 0x03],       // add rax, [rbx]
        &[0x48, 0x3b, 0x03],       // cmp rax, [rbx]
        &[0x48, 0x3b, 0x23],       // cmp rsp, [rbx]
    ];
    #[rustfmt::skip]
    let runs: &[&[u8]] = &[
        &[0x58, 0x5a],                               // pop rax; pop rdx
        &[0x5a, 0x58],                               // pop rdx; pop rax
        &[0x58, 0x89, 0xf2, 0x5a],                   // pop rax; mov edx, esi; pop rdx
        &[0x50, 0x52],                               // push rax; push rdx
        &[0x50, 0x58],                               // push rax; pop rax
        &[0x50, 0x51, 0x58, 0x5a],                   // push rax; push rcx; pop rax; pop rdx
        &[0x58, 0x48, 0x01, 0xca, 0x48, 0x89, 0xf2, 0x5f], // pop rax; add rdx, rcx; mov rdx, rsi; pop rdi
    ];
    for writer in writers {
        for run in runs {
            // The first compare leaves an eax with other flags where the frame would hold the
            // writer's register.
            //   mov eax, 0x80000005; cmp eax, ecx; mov eax, 1; mov rdx, [rbx]; <writer>; <run>;
            //   mov rdx, [r13] (faults); add rdx, rdx; call $+6; hlt; hlt
            let code = [
                &[0xb8, 0x05, 0, 0, 0x80, 0x39, 0xc8, 0xb8, 1, 0, 0, 0][..],
                &[0x48, 0x8b, 0x13],
                writer,
                run,
                &[
                    0x49, 0x8b, 0x55, 0x00, 0x48, 0x01, 0xd2, 0xe8, 1, 0, 0, 0, HLT, HLT,
                ],
            ]
            .concat();
            run_checked(&code, |harness| {
                seeded(harness);
                harness.cpu.gpr[RCX] = 0x8000_0001;
                // Not canonical.
                harness.cpu.gpr[R13] = 1 << 63;
                // The call's out-of-line path, with a shadow stack, never comes back. (`call $+5`
                // has none: it does not push on the shadow stack.)
                harness.cpu.cr4 |= CR4_CET;
                harness.cpu.cet.s_cet = CET_SH_STK_EN;
            });
        }
    }
}

/// Loops of random flag writers, readers, moves and loads with branches over some of them, which
/// end after `R15` rounds or at a load through a pointer that leaves memory.
#[test]
fn random_loops_show_their_flags_at_every_deadline() {
    #[rustfmt::skip]
    let steps: &[&[u8]] = &[
        &[0x48, 0x01, 0xc8],             // add rax, rcx
        &[0x29, 0xd0],                   // sub eax, edx
        &[0x81, 0xe1, 0xff, 0x0f, 0, 0], // and ecx, 0xfff
        &[0x31, 0xc2],                   // xor edx, eax
        &[0x48, 0x39, 0xca],             // cmp rdx, rcx
        &[0x85, 0xc0],                   // test eax, eax
        &[0x84, 0xca],                   // test dl, cl
        &[0x3b, 0x03],                   // cmp eax, [rbx]
        &[0x38, 0x4b, 0x04],             // cmp [rbx+4], cl
        &[0x80, 0x7b, 0x05, 0x40],       // cmp byte [rbx+5], 0x40
        &[0xff, 0xc1],                   // inc ecx
        &[0x48, 0xff, 0xca],             // dec rdx
        &[0xc1, 0xe0, 0x05],             // shl eax, 5
        &[0x48, 0xd3, 0xea],             // shr rdx, cl
        &[0x11, 0xc8],                   // adc eax, ecx
        &[0x0f, 0x92, 0xc0],             // setb al
        &[0x0f, 0x4c, 0xca],             // cmovl ecx, edx
        &[0x89, 0xc1],                   // mov ecx, eax
        &[0x48, 0x89, 0xd0],             // mov rax, rdx
        &[0x8b, 0x43, 0x08],             // mov eax, [rbx+8]
        &[0x0f, 0xb7, 0x4b, 0x0c],       // movzx ecx, word [rbx+12]
        &[0x89, 0x53, 0x10],             // mov [rbx+16], edx
        &[0x48, 0x8d, 0x14, 0x08],       // lea rdx, [rax+rcx]
        &[0x50, 0x5a],                   // push rax; pop rdx
        &[0x48, 0x91],                   // xchg rax, rcx
        &[0x90],                         // nop
        &[0xf2, 0x0f, 0x58, 0xc1],       // addsd xmm0, xmm1
        &[0x0f, 0x59, 0xc8],             // mulps xmm1, xmm0
        &[0xf2, 0x0f, 0x2a, 0xc8],       // cvtsi2sd xmm1, eax
        &[0xf2, 0x0f, 0x2c, 0xd0],       // cvttsd2si edx, xmm0
        &[0xf3, 0x0f, 0x6f, 0x03],       // movdqu xmm0, [rbx]
    ];
    // mov rsi, [r13]; lea r13, [r13+r13]
    const ENDING_LOAD: &[u8] = &[0x49, 0x8b, 0x75, 0x00, 0x4f, 0x8d, 0x6c, 0x2d, 0x00];
    const PROGRAMS: usize = 300;
    let mut rng = Rng(0x5eed_f1a6);
    for _ in 0..PROGRAMS {
        let mut code = Vec::new();
        let ends_in_a_fault = rng.below(4) == 0;
        if ends_in_a_fault {
            code.extend_from_slice(ENDING_LOAD);
        }
        let mut heads = vec![0];
        for _ in 0..2 + rng.below(6) {
            let mut skipped = Vec::new();
            // Sometimes more than a block holds, so the branch is an exit.
            let long = rng.below(4) == 0;
            for _ in 0..if long { 45 } else { rng.below(6) } {
                skipped.extend_from_slice(rng.pick(steps));
            }
            for _ in 0..rng.below(5) {
                code.extend_from_slice(rng.pick(steps));
            }
            let length = skipped.len() as u32;
            match rng.below(3) {
                0 => {
                    code.push(0xe9);
                    code.extend_from_slice(&length.to_le_bytes());
                }
                _ => {
                    code.extend_from_slice(&[0x0f, 0x80 | rng.below(16) as u8]);
                    code.extend_from_slice(&length.to_le_bytes());
                }
            }
            code.extend_from_slice(&skipped);
            heads.push(code.len());
            if rng.below(3) == 0 {
                // dec r12d; jcc to an earlier head: an inner loop, over once r12d is spent
                //   test r12d, r12d; jle +n; dec r12d; <steps>; jcc head
                let mut inner = vec![0x41, 0xff, 0xcc];
                for _ in 0..rng.below(3) {
                    inner.extend_from_slice(rng.pick(steps));
                }
                let head = *rng.pick(&heads) as i64;
                code.extend_from_slice(&[0x45, 0x85, 0xe4, 0x7e, (inner.len() + 6) as u8]);
                code.extend_from_slice(&inner);
                let target = head - (code.len() as i64 + 6);
                code.extend_from_slice(&[0x0f, 0x80 | rng.below(16) as u8]);
                code.extend_from_slice(&(target as i32).to_le_bytes());
            }
        }
        // dec r15d; <a move>; jnz top; hlt
        code.extend_from_slice(&[0x41, 0xff, 0xcf]);
        if rng.below(2) == 0 {
            code.extend_from_slice(&[0x89, 0xc1]);
        }
        let target = -(code.len() as i64 + 6);
        code.extend_from_slice(&[0x0f, 0x80 | JNZ]);
        code.extend_from_slice(&(target as i32).to_le_bytes());
        code.push(HLT);
        let seed = rng.next();
        check_every_stop(
            &code,
            |harness| {
                seeded(harness);
                let mut rng = Rng(seed | 1);
                for register in [RAX, RCX, RDX] {
                    harness.cpu.gpr[register] = rng.next() >> rng.below(64);
                }
                harness.cpu.gpr[R12] = 40;
                harness.cpu.gpr[R13] = SCRATCH;
                harness.cpu.gpr[R15] = 30;
            },
            &mut rng,
        );
    }
}
