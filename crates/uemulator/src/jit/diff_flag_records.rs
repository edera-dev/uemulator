//! Flag records that generated code does not store because it expects them to be overwritten
//! (a link past the store, a join where the flags are dead, a record that outlives the register it
//! was in). Whoever does look must still see the right flags: a deadline between any two blocks,
//! where an interrupt would push them, and a fault between two writers.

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
