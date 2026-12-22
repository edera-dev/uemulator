//! Regions (`blocks::RegionPlan`, `docs/plans/46-jit-regions.md`): blocks that follow a forward
//! `jmp`, take a forward `jcc` inside the block as an internal branch, and go on past a block end
//! that an earlier branch jumps over. Each snippet loops so that every path runs, from a warm
//! cache, with the flags, `icount` and the clock compared with the interpreter after each.

use super::diff_tests::*;
use crate::testkit::{Harness, RBX};

/// CR4.OSFXSR, which SSE instructions need.
const CR4_OSFXSR: u64 = 1 << 9;

fn check_sse(code: &[u8]) {
    check_with(code, |harness: &mut Harness| {
        seed_registers_and_memory(harness);
        harness.cpu.cr4 |= CR4_OSFXSR;
    });
}

#[test]
fn an_if_then_else_joins_with_the_flags_of_either_arm() {
    //   mov ecx, 40
    // top:
    //   test cl, 1; jz even
    //   add rax, rcx; jmp join
    // even:
    //   sub rbx, rcx
    // join:
    //   adc rdx, 0; setc r8b; add r9, r8
    //   dec ecx; jnz top; hlt
    check(&[
        0xb9, 0x28, 0x00, 0x00, 0x00, 0xf6, 0xc1, 0x01, 0x74, 0x05, 0x48, 0x01, 0xc8, 0xeb, 0x03,
        0x48, 0x29, 0xcb, 0x48, 0x83, 0xd2, 0x00, 0x41, 0x0f, 0x92, 0xc0, 0x4d, 0x01, 0xc1, 0xff,
        0xc9, 0x75, 0xe4, 0xf4,
    ]);
}

#[test]
fn a_forward_jmp_is_followed_over_bytes_that_never_run() {
    //   mov ecx, 30
    // top:
    //   inc rax; jmp over
    //   ud2; ud2
    // over:
    //   add rbx, rax; dec ecx; jnz top; hlt
    check(&[
        0xb9, 0x1e, 0x00, 0x00, 0x00, 0x48, 0xff, 0xc0, 0xeb, 0x04, 0x0f, 0x0b, 0x0f, 0x0b, 0x48,
        0x01, 0xc3, 0xff, 0xc9, 0x75, 0xf0, 0xf4,
    ]);
}

#[test]
fn code_after_an_early_return_is_reached_by_its_branch() {
    //   mov ecx, 30
    // top:
    //   call f; dec ecx; jnz top; hlt
    // f:
    //   test cl, 3; jnz later; ret
    // later:
    //   add rax, rcx; ret
    check(&[
        0xb9, 0x1e, 0x00, 0x00, 0x00, 0xe8, 0x05, 0x00, 0x00, 0x00, 0xff, 0xc9, 0x75, 0xf7, 0xf4,
        0xf6, 0xc1, 0x03, 0x75, 0x01, 0xc3, 0x48, 0x01, 0xc8, 0xc3,
    ]);
}

#[test]
fn a_target_further_past_an_early_return_is_in_the_region() {
    //   mov ecx, 30
    // top:
    //   call f; dec ecx; jnz top; hlt
    // f:
    //   test cl, 3; jnz later; ret
    //   ud2; nop; ud2
    // later:
    //   add rax, rcx; ret
    check(&[
        0xb9, 0x1e, 0x00, 0x00, 0x00, 0xe8, 0x05, 0x00, 0x00, 0x00, 0xff, 0xc9, 0x75, 0xf7, 0xf4,
        0xf6, 0xc1, 0x03, 0x75, 0x06, 0xc3, 0x0f, 0x0b, 0x90, 0x0f, 0x0b, 0x48, 0x01, 0xc8, 0xc3,
    ]);
}

#[test]
fn a_join_after_a_clock_read_on_one_arm_reads_the_exact_clock() {
    // rdtsc prepays `icount` on the arm that has it, so the two ways into the join arrive with
    // different prepayments; the rdtsc after it must still read the interpreter's time.
    //   mov ecx, 30
    // top:
    //   test cl, 1; jz join
    //   rdtsc; mov r8, rax
    // join:
    //   rdtsc; add r9, rax; add r10, rdx
    //   dec ecx; jnz top; hlt
    check(&[
        0xb9, 0x1e, 0x00, 0x00, 0x00, 0xf6, 0xc1, 0x01, 0x74, 0x05, 0x0f, 0x31, 0x49, 0x89, 0xc0,
        0x0f, 0x31, 0x49, 0x01, 0xc1, 0x49, 0x01, 0xd2, 0xff, 0xc9, 0x75, 0xea, 0xf4,
    ]);
}

#[test]
fn a_fault_after_a_join_counts_the_instructions_of_its_path() {
    //   mov ecx, 30
    // top:
    //   test cl, 1; jz even
    //   add rax, 1; add rax, 2
    // even:
    //   cmp ecx, 3; jne fine
    //   mov rdx, 0x8000000000000000; mov rdx, [rdx]    (#GP: not canonical)
    // fine:
    //   dec ecx; jnz top; hlt
    check_stop(
        &[
            0xb9, 0x1e, 0x00, 0x00, 0x00, 0xf6, 0xc1, 0x01, 0x74, 0x08, 0x48, 0x83, 0xc0, 0x01,
            0x48, 0x83, 0xc0, 0x02, 0x83, 0xf9, 0x03, 0x75, 0x0d, 0x48, 0xba, 0x00, 0x00, 0x00,
            0x00, 0x00, 0x00, 0x00, 0x80, 0x48, 0x8b, 0x12, 0xff, 0xc9, 0x75, 0xdd, 0xf4,
        ],
        fault(13, Some(0)),
    );
}

#[test]
fn nested_diamonds_join_in_turn() {
    //   mov ecx, 64
    // top:
    //   test cl, 1; jz a
    //   test cl, 2; jz b
    //   add rax, rcx
    // b:
    //   inc rbx; jmp c
    // a:
    //   sub rdx, rcx
    // c:
    //   test cl, 4; jnz d
    //   xor r8, rcx
    // d:
    //   adc r9, 0; dec ecx; jnz top; hlt
    check(&[
        0xb9, 0x40, 0x00, 0x00, 0x00, 0xf6, 0xc1, 0x01, 0x74, 0x0d, 0xf6, 0xc1, 0x02, 0x74, 0x03,
        0x48, 0x01, 0xc8, 0x48, 0xff, 0xc3, 0xeb, 0x03, 0x48, 0x29, 0xca, 0xf6, 0xc1, 0x04, 0x75,
        0x03, 0x49, 0x31, 0xc8, 0x49, 0x83, 0xd1, 0x00, 0xff, 0xc9, 0x75, 0xdb, 0xf4,
    ]);
}

#[test]
fn a_branch_at_a_join_reads_flags_set_before_the_other_branch() {
    // `jbe` at the join tests the `cmp` on one way in and the `add` on the other.
    //   mov ecx, 40
    // top:
    //   cmp ecx, 20; jb low
    //   add rax, rcx
    // low:
    //   jbe high
    //   inc rbx
    // high:
    //   dec ecx; jnz top; hlt
    check(&[
        0xb9, 0x28, 0x00, 0x00, 0x00, 0x83, 0xf9, 0x14, 0x72, 0x03, 0x48, 0x01, 0xc8, 0x76, 0x03,
        0x48, 0xff, 0xc3, 0xff, 0xc9, 0x75, 0xef, 0xf4,
    ]);
}

#[test]
fn cmov_and_setcc_at_a_join_read_the_flags_of_their_path() {
    //   mov ecx, 40
    // top:
    //   mov edx, ecx; and edx, 7; cmp edx, 3; ja big
    //   shl edx, 1
    // big:
    //   cmovz eax, edx; setnz bl; add r8, rbx
    //   dec ecx; jnz top; hlt
    check(&[
        0xb9, 0x28, 0x00, 0x00, 0x00, 0x89, 0xca, 0x83, 0xe2, 0x07, 0x83, 0xfa, 0x03, 0x77, 0x02,
        0xd1, 0xe2, 0x0f, 0x44, 0xc2, 0x0f, 0x95, 0xc3, 0x49, 0x01, 0xd8, 0xff, 0xc9, 0x75, 0xe7,
        0xf4,
    ]);
}

#[test]
fn vector_registers_cached_on_both_ways_into_a_join_stay_right() {
    //   mov ecx, 24
    // top:
    //   movdqu xmm2, [rbx]; test cl, 3; jz skip
    //   paddq xmm2, xmm3
    // skip:
    //   paddq xmm2, xmm2; movdqu [rbx + 48], xmm2
    //   dec ecx; jnz top; hlt
    check_sse(&[
        0xb9, 0x18, 0x00, 0x00, 0x00, 0xf3, 0x0f, 0x6f, 0x13, 0xf6, 0xc1, 0x03, 0x74, 0x04, 0x66,
        0x0f, 0xd4, 0xd3, 0x66, 0x0f, 0xd4, 0xd2, 0xf3, 0x0f, 0x7f, 0x53, 0x30, 0xff, 0xc9, 0x75,
        0xe6, 0xf4,
    ]);
}

#[test]
fn a_branch_whose_condition_called_out_brings_no_cached_vector_register() {
    // The memory `add` leaves no live host flags, so `jp` evaluates its condition out of line,
    // which clobbers the registers the vector cache keeps xmm0 in; `odd` is reached only by it.
    //   mov ecx, 20
    // top:
    //   movdqu xmm0, [rbx]; paddd xmm0, xmm1; add [rbx + 64], rcx; jp odd
    //   paddd xmm0, xmm0; movdqu [rbx + 16], xmm0; dec ecx; jnz top; hlt
    // odd:
    //   paddd xmm0, xmm1; movdqu [rbx + 32], xmm0; dec ecx; jnz top; hlt
    check_sse(&[
        0xb9, 0x14, 0x00, 0x00, 0x00, 0xf3, 0x0f, 0x6f, 0x03, 0x66, 0x0f, 0xfe, 0xc1, 0x48, 0x01,
        0x4b, 0x40, 0x7a, 0x0e, 0x66, 0x0f, 0xfe, 0xc0, 0xf3, 0x0f, 0x7f, 0x43, 0x10, 0xff, 0xc9,
        0x75, 0xe5, 0xf4, 0x66, 0x0f, 0xfe, 0xc1, 0xf3, 0x0f, 0x7f, 0x43, 0x20, 0xff, 0xc9, 0x75,
        0xd7, 0xf4,
    ]);
}

#[test]
fn a_deferred_flag_record_both_ways_agree_on_survives_the_join() {
    // The `cmp`'s record is deferred (the x86-64 backend defers one that a later writer, here
    // the `add`, replaces) and still pending at `jb`; the arm leaves it alone, so the join keeps
    // it. The load's TLB probe clobbers the host flags, so `jae` evaluates the record.
    //   mov ecx, 40
    // top:
    //   mov edx, ecx; and edx, 7; cmp edx, 3; jb skip
    //   mov esi, edx
    // skip:
    //   mov r11, [rbx]; jae over
    //   mov r10, rcx
    // over:
    //   add r9, r9; dec ecx; jnz top; hlt
    check(&[
        0xb9, 0x28, 0x00, 0x00, 0x00, 0x89, 0xca, 0x83, 0xe2, 0x07, 0x83, 0xfa, 0x03, 0x72, 0x02,
        0x89, 0xd6, 0x4c, 0x8b, 0x1b, 0x73, 0x03, 0x49, 0x89, 0xca, 0x4d, 0x01, 0xc9, 0xff, 0xc9,
        0x75, 0xe5, 0xf4,
    ]);
}

#[test]
fn deferred_flag_records_the_ways_in_disagree_on_are_stored_on_each() {
    // The arm's `add` (into a register the x86-64 and aarch64 backends pin) replaces the `cmp`'s
    // deferred record with its own, also deferred, so the join must store the `cmp`'s on the
    // branch and the `add`'s on the fall-through before `jae` (after a load that clobbers the
    // host flags) reads the record. Keeping either one for both ways sends `jae` the wrong way.
    //   mov ecx, 40
    // top:
    //   mov edx, ecx; and edx, 7; cmp edx, 3; jb skip
    //   add eax, edx
    // skip:
    //   mov r11, [rbx]; jae over
    //   mov r10, rcx
    // over:
    //   add r9, r9; dec ecx; jnz top; hlt
    check(&[
        0xb9, 0x28, 0x00, 0x00, 0x00, 0x89, 0xca, 0x83, 0xe2, 0x07, 0x83, 0xfa, 0x03, 0x72, 0x02,
        0x01, 0xd0, 0x4c, 0x8b, 0x1b, 0x73, 0x03, 0x49, 0x89, 0xca, 0x4d, 0x01, 0xc9, 0xff, 0xc9,
        0x75, 0xe5, 0xf4,
    ]);
}

/// The count of a CPU that starts at 0 is below zero between a jump over more instructions than
/// have run and the block's exit, here one through an exception.
#[test]
fn a_fault_after_a_skipped_region_at_the_start_counts_only_what_ran() {
    // cmp ecx, ecx; je over; 8 * nop; over: mov eax, [rbx]
    const CODE: [u8; 14] = [
        0x39, 0xc9, 0x74, 0x08, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x8b, 0x03,
    ];
    const VECTOR_GP: u8 = 13;
    const NON_CANONICAL: u64 = 1 << 63;
    let setup = |harness: &mut Harness| harness.cpu.gpr[RBX] = NON_CANONICAL;
    let result = check_stop_with(&CODE, setup, fault(VECTOR_GP, Some(0)));
    assert_eq!(result.interpreter.cpu.icount, 3);
}
