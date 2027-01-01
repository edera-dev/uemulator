//! Litmus tests of what x86 promises about the order in which vCPUs on host threads see each
//! other's memory accesses (TSO: SDM vol. 3, 9.2; AMD APM vol. 2, 7.2), through each of the ways
//! the interpreter and the JIT have of making an access: merged ones behind one probe, stack runs,
//! vectors, read-modify-writes, strings.
//!
//! No test waits between its rounds. Every location only ever takes the round numbers 1, 2, 3..,
//! so what a thread read says how far the other was, and each forbidden outcome is an inequality
//! between rounds, checked in the guest or from the logs it leaves.
//!
//! They can only fail on a host whose memory is weaker than x86's, so not under Rosetta. On an
//! Apple core one or more of them fail with any of these gone: the acquire or the release of the
//! JIT's scalar accesses, the `dmb ishld` after its vector loads and inline `rep movs`, `rep cmps`
//! and `rep scas`, the `dmb ish` before its vector stores and in its fences, `Cpu::full_barrier`,
//! the fences of `Cpu::rep_bulk`, the single host access of `is_wide_access` and of
//! `unaligned_load`. The one after `rep scas` is missed in about every other run, and that access of
//! `unaligned_load` and the `full_barrier` of a locked instruction outside the exclusive section
//! only in runs of a minute. The `full_barrier` after one inside it cannot be missed on an Apple
//! core (`Cpu::exec_locked`). The interpreter's own orderings show in `atomic.rs`'s message-passing
//! test.

use super::smp_tests::{assert_thread_shutdown, both_engines, place, program, start_in_long_mode};
use super::*;
use crate::testkit::{RAX, RBP, RBX, RSI, RSP, ThreadRun, run_threads_with};

/// `RAX` + n for the registers `testkit` has no name for.
const RDI_REGISTER: usize = 7;
const FIRST_NUMBERED_REGISTER: usize = 8;
const R12: usize = FIRST_NUMBERED_REGISTER + 4;
const R13: usize = R12 + 1;
const R14: usize = R12 + 2;
const R15: usize = R12 + 3;

const ARRIVED: u64 = 0x60_0000;
const FINISHED: u64 = 0x60_0100;
/// `LOW` is at +0x78 and `HIGH` at +0x80: next to each other for a push, a pop or one probe, but in
/// different cache lines.
const PAIR: u64 = 0x60_1000;
const STACKS: u64 = 0x61_0000;
const STACK_BYTES: u64 = 0x1000;
const CODES: u64 = 0x62_0000;
const CODE_BYTES: u64 = 0x1000;
const LOGS: u64 = 0x140_0000;
const LOG_BYTES: u64 = 0x20_0000;

/// Rounds each thread runs: enough for every missing barrier to show, and fewer in the
/// interpreter, which is some twenty times slower.
const JIT_ROUNDS: u32 = 60_000;
const INTERPRETER_ROUNDS: u32 = 10_000;

// Starts the threads together: r13 counts arrivals, r14 is how many to wait for.
// lock inc qword ptr [r13]; 1: pause; cmp qword ptr [r13], r14; jb 1b; xor ecx, ecx
const START_TOGETHER: &[u8] = &[
    0xf0, 0x49, 0xff, 0x45, 0x00, 0xf3, 0x90, 0x4d, 0x39, 0x75, 0x00, 0x72, 0xf8, 0x31, 0xc9,
];
// mov [rbx + 0x80], rcx; mov [rbx + 0x78], rcx
const STORES_HELD: &[u8] = &[
    0x48, 0x89, 0x8b, 0x80, 0x00, 0x00, 0x00, 0x48, 0x89, 0x4b, 0x78,
];
// mov [rsi + 0x80], rcx; mov [rbx + 0x78], rcx
const STORES_SEPARATE: &[u8] = &[
    0x48, 0x89, 0x8e, 0x80, 0x00, 0x00, 0x00, 0x48, 0x89, 0x4b, 0x78,
];
// lea rsp, [rbx + 0x88]; push rcx; push rcx; mov rsp, rbp
const STORES_PUSHED: &[u8] = &[
    0x48, 0x8d, 0xa3, 0x88, 0x00, 0x00, 0x00, 0x51, 0x51, 0x48, 0x89, 0xec,
];
// movq xmm0, rcx; punpcklqdq xmm0, xmm0; movdqu [rbx + 0x80], xmm0; movdqu [rbx + 0x70], xmm0
const STORES_VECTOR: &[u8] = &[
    0x66, 0x48, 0x0f, 0x6e, 0xc1, 0x66, 0x0f, 0x6c, 0xc0, 0xf3, 0x0f, 0x7f, 0x83, 0x80, 0x00, 0x00,
    0x00, 0xf3, 0x0f, 0x7f, 0x43, 0x70,
];
// vmovq xmm0, rcx; vpbroadcastq ymm0, xmm0; vmovdqu [rbx + 0x80], ymm0; vmovdqu [rbx + 0x60],
// ymm0
const STORES_YMM: &[u8] = &[
    0xc4, 0xe1, 0xf9, 0x6e, 0xc1, 0xc4, 0xe2, 0x7d, 0x59, 0xc0, 0xc5, 0xfe, 0x7f, 0x83, 0x80, 0x00,
    0x00, 0x00, 0xc5, 0xfe, 0x7f, 0x43, 0x60,
];
// movq xmm0, rcx; movdqu [rbx + 0x80], xmm0; mov [rbx + 0x78], rcx
const STORES_VECTOR_THEN_SCALAR: &[u8] = &[
    0x66, 0x48, 0x0f, 0x6e, 0xc1, 0xf3, 0x0f, 0x7f, 0x83, 0x80, 0x00, 0x00, 0x00, 0x48, 0x89, 0x4b,
    0x78,
];
// movq xmm0, rcx; punpcklqdq xmm0, xmm0; mov [rbx + 0x80], rcx; movdqu [rbx + 0x70], xmm0
const STORES_SCALAR_THEN_VECTOR: &[u8] = &[
    0x66, 0x48, 0x0f, 0x6e, 0xc1, 0x66, 0x0f, 0x6c, 0xc0, 0x48, 0x89, 0x8b, 0x80, 0x00, 0x00, 0x00,
    0xf3, 0x0f, 0x7f, 0x43, 0x70,
];
// add qword ptr [rbx + 0x80], 1; add qword ptr [rbx + 0x78], 1
const STORES_ADDED: &[u8] = &[
    0x48, 0x83, 0x83, 0x80, 0x00, 0x00, 0x00, 0x01, 0x48, 0x83, 0x43, 0x78, 0x01,
];
// mov rax, rcx; lea rdi, [rbx + 0x80]; stosq; mov [rbx + 0x78], rcx
const STORES_STRING: &[u8] = &[
    0x48, 0x89, 0xc8, 0x48, 0x8d, 0xbb, 0x80, 0x00, 0x00, 0x00, 0x48, 0xab, 0x48, 0x89, 0x4b, 0x78,
];
// lock add qword ptr [rbx + 0x80], 1; lock add qword ptr [rbx + 0x78], 1
const STORES_LOCKED: &[u8] = &[
    0xf0, 0x48, 0x83, 0x83, 0x80, 0x00, 0x00, 0x00, 0x01, 0xf0, 0x48, 0x83, 0x43, 0x78, 0x01,
];
// mov rax, [rbx + 0x78]; mov rdx, [rbx + 0x80]
const LOADS_HELD: &[u8] = &[
    0x48, 0x8b, 0x43, 0x78, 0x48, 0x8b, 0x93, 0x80, 0x00, 0x00, 0x00,
];
// mov rax, [rbx + 0x78]; mov rdx, [rsi + 0x80]
const LOADS_SEPARATE: &[u8] = &[
    0x48, 0x8b, 0x43, 0x78, 0x48, 0x8b, 0x96, 0x80, 0x00, 0x00, 0x00,
];
// lea rsp, [rbx + 0x78]; pop rax; pop rdx; mov rsp, rbp
const LOADS_POPPED: &[u8] = &[0x48, 0x8d, 0x63, 0x78, 0x58, 0x5a, 0x48, 0x89, 0xec];
// movdqu xmm0, [rbx + 0x70]; movdqu xmm1, [rbx + 0x80]; punpckhqdq xmm0, xmm0; movq rax, xmm0;
// movq rdx, xmm1
const LOADS_VECTOR: &[u8] = &[
    0xf3, 0x0f, 0x6f, 0x43, 0x70, 0xf3, 0x0f, 0x6f, 0x8b, 0x80, 0x00, 0x00, 0x00, 0x66, 0x0f, 0x6d,
    0xc0, 0x66, 0x48, 0x0f, 0x7e, 0xc0, 0x66, 0x48, 0x0f, 0x7e, 0xca,
];
// vmovdqu ymm0, [rbx + 0x60]; vmovdqu ymm1, [rbx + 0x80]; vextracti128 xmm0, ymm0, 1; vpextrq
// rax, xmm0, 1; vmovq rdx, xmm1
const LOADS_YMM: &[u8] = &[
    0xc5, 0xfe, 0x6f, 0x43, 0x60, 0xc5, 0xfe, 0x6f, 0x8b, 0x80, 0x00, 0x00, 0x00, 0xc4, 0xe3, 0x7d,
    0x39, 0xc0, 0x01, 0xc4, 0xe3, 0xf9, 0x16, 0xc0, 0x01, 0xc4, 0xe1, 0xf9, 0x7e, 0xca,
];
// movdqu xmm0, [rbx + 0x70]; mov rdx, [rbx + 0x80]; punpckhqdq xmm0, xmm0; movq rax, xmm0
const LOADS_VECTOR_THEN_SCALAR: &[u8] = &[
    0xf3, 0x0f, 0x6f, 0x43, 0x70, 0x48, 0x8b, 0x93, 0x80, 0x00, 0x00, 0x00, 0x66, 0x0f, 0x6d, 0xc0,
    0x66, 0x48, 0x0f, 0x7e, 0xc0,
];
// mov rax, [rbx + 0x78]; movdqu xmm1, [rbx + 0x80]; movq rdx, xmm1
const LOADS_SCALAR_THEN_VECTOR: &[u8] = &[
    0x48, 0x8b, 0x43, 0x78, 0xf3, 0x0f, 0x6f, 0x8b, 0x80, 0x00, 0x00, 0x00, 0x66, 0x48, 0x0f, 0x7e,
    0xca,
];
// xor eax, eax; xor edx, edx; add rax, [rbx + 0x78]; add rdx, [rbx + 0x80]
const LOADS_ADDED: &[u8] = &[
    0x31, 0xc0, 0x31, 0xd2, 0x48, 0x03, 0x43, 0x78, 0x48, 0x03, 0x93, 0x80, 0x00, 0x00, 0x00,
];
// lea rsi, [rbx + 0x78]; lodsq; mov rdx, [rsi]; mov rsi, rbx
const LOADS_STRING: &[u8] = &[
    0x48, 0x8d, 0x73, 0x78, 0x48, 0xad, 0x48, 0x8b, 0x16, 0x48, 0x89, 0xde,
];
// mov rax, [rbx + 0x80]; mov rdx, [rbx + 0x78]
const LOADS_HELD_HIGH_FIRST: &[u8] = &[
    0x48, 0x8b, 0x83, 0x80, 0x00, 0x00, 0x00, 0x48, 0x8b, 0x53, 0x78,
];
// movdqu xmm1, [rbx + 0x80]; movdqu xmm0, [rbx + 0x70]; punpckhqdq xmm0, xmm0; movq rax, xmm1;
// movq rdx, xmm0
const LOADS_VECTOR_HIGH_FIRST: &[u8] = &[
    0xf3, 0x0f, 0x6f, 0x8b, 0x80, 0x00, 0x00, 0x00, 0xf3, 0x0f, 0x6f, 0x43, 0x70, 0x66, 0x0f, 0x6d,
    0xc0, 0x66, 0x48, 0x0f, 0x7e, 0xc8, 0x66, 0x48, 0x0f, 0x7e, 0xc2,
];
// mov [rsi], rcx
const STORE_PLAIN: &[u8] = &[0x48, 0x89, 0x0e];
// lea rsp, [rsi + 16]; push rcx; push rcx; mov rsp, rbp
const STORE_PUSHED: &[u8] = &[0x48, 0x8d, 0x66, 0x10, 0x51, 0x51, 0x48, 0x89, 0xec];
// movq xmm0, rcx; movdqu [rsi], xmm0
const STORE_VECTOR: &[u8] = &[0x66, 0x48, 0x0f, 0x6e, 0xc1, 0xf3, 0x0f, 0x7f, 0x06];
// add qword ptr [rsi], 1
const STORE_ADDED: &[u8] = &[0x48, 0x83, 0x06, 0x01];
// lock add qword ptr [rsi], 1
const STORE_LOCKED: &[u8] = &[0xf0, 0x48, 0x83, 0x06, 0x01];
// mov rax, rcx; xchg [rsi], rax
const STORE_EXCHANGED: &[u8] = &[0x48, 0x89, 0xc8, 0x48, 0x87, 0x06];
// mov rax, [rdi]
const LOAD_PLAIN: &[u8] = &[0x48, 0x8b, 0x07];
// lea rsp, [rdi]; pop rax; pop rdx; mov rsp, rbp
const LOAD_POPPED: &[u8] = &[0x48, 0x8d, 0x27, 0x58, 0x5a, 0x48, 0x89, 0xec];
// movdqu xmm1, [rdi]; movq rax, xmm1
const LOAD_VECTOR: &[u8] = &[0xf3, 0x0f, 0x6f, 0x0f, 0x66, 0x48, 0x0f, 0x7e, 0xc8];
// mfence
const FENCE_MFENCE: &[u8] = &[0x0f, 0xae, 0xf0];
// lock add qword ptr [rbp - 8], 0
const FENCE_LOCKED: &[u8] = &[0xf0, 0x48, 0x83, 0x45, 0xf8, 0x00];
// mov eax, 1; lock cmpxchg [rbp - 16], rdx
const FENCE_FAILED_CMPXCHG: &[u8] = &[
    0xb8, 0x01, 0x00, 0x00, 0x00, 0xf0, 0x48, 0x0f, 0xb1, 0x55, 0xf0,
];
// mov [r12 + rcx * 8], rax
const LOG_FIRST: &[u8] = &[0x49, 0x89, 0x04, 0xcc];
// shl rdx, 32; or rax, rdx; mov [r12 + rcx * 8], rax
const LOG_BOTH: &[u8] = &[
    0x48, 0xc1, 0xe2, 0x20, 0x48, 0x09, 0xd0, 0x49, 0x89, 0x04, 0xcc,
];
// r8 counts the rounds in which the second load is older than the first.
// cmp rdx, rax; adc r8, 0
const COUNT_OLDER: &[u8] = &[0x48, 0x39, 0xc2, 0x49, 0x83, 0xd0, 0x00];
// The value that the relaying thread of `WRC` read goes on to the other location.
// mov rcx, [rbx + 0x80]; mov [rbx + 0x78], rcx
const RELAY: &[u8] = &[
    0x48, 0x8b, 0x8b, 0x80, 0x00, 0x00, 0x00, 0x48, 0x89, 0x4b, 0x78,
];
// movq xmm0, rcx; punpcklqdq xmm0, xmm0; movdqa [rbx + 0x80], xmm0
const WIDE_STORE_ALIGNED: &[u8] = &[
    0x66, 0x48, 0x0f, 0x6e, 0xc1, 0x66, 0x0f, 0x6c, 0xc0, 0x66, 0x0f, 0x7f, 0x83, 0x80, 0x00, 0x00,
    0x00,
];
// movq xmm0, rcx; punpcklqdq xmm0, xmm0; vmovdqa64 [rbx + 0x80], xmm0
const WIDE_STORE_EVEX: &[u8] = &[
    0x66, 0x48, 0x0f, 0x6e, 0xc1, 0x66, 0x0f, 0x6c, 0xc0, 0x62, 0xf1, 0xfd, 0x08, 0x7f, 0x83, 0x80,
    0x00, 0x00, 0x00,
];
// vmovq xmm0, rcx; vpbroadcastq ymm0, xmm0; vmovdqa [rbx + 0x80], ymm0
const WIDE_STORE_YMM: &[u8] = &[
    0xc4, 0xe1, 0xf9, 0x6e, 0xc1, 0xc4, 0xe2, 0x7d, 0x59, 0xc0, 0xc5, 0xfd, 0x7f, 0x83, 0x80, 0x00,
    0x00, 0x00,
];
// mov r9, rbx; mov r10, rcx; mov rax, [rbx + 0x80]; mov rdx, [rbx + 0x88]; mov rbx, r10; 1: lock
// cmpxchg16b [r9 + 0x80]; jnz 1b; mov rbx, r9; mov rcx, r10
const WIDE_STORE_EXCHANGED: &[u8] = &[
    0x49, 0x89, 0xd9, 0x49, 0x89, 0xca, 0x48, 0x8b, 0x83, 0x80, 0x00, 0x00, 0x00, 0x48, 0x8b, 0x93,
    0x88, 0x00, 0x00, 0x00, 0x4c, 0x89, 0xd3, 0xf0, 0x49, 0x0f, 0xc7, 0x89, 0x80, 0x00, 0x00, 0x00,
    0x75, 0xf5, 0x4c, 0x89, 0xcb, 0x4c, 0x89, 0xd1,
];
// movdqa xmm0, [rbx + 0x80]; movq rax, xmm0; punpckhqdq xmm0, xmm0; movq rdx, xmm0
const WIDE_LOAD_ALIGNED: &[u8] = &[
    0x66, 0x0f, 0x6f, 0x83, 0x80, 0x00, 0x00, 0x00, 0x66, 0x48, 0x0f, 0x7e, 0xc0, 0x66, 0x0f, 0x6d,
    0xc0, 0x66, 0x48, 0x0f, 0x7e, 0xc2,
];
// vmovdqa ymm1, [rbx + 0x80]; vmovq rax, xmm1; vpextrq rdx, xmm1, 1
const WIDE_LOAD_YMM: &[u8] = &[
    0xc5, 0xfd, 0x6f, 0x8b, 0x80, 0x00, 0x00, 0x00, 0xc4, 0xe1, 0xf9, 0x7e, 0xc8, 0xc4, 0xe3, 0xf9,
    0x16, 0xca, 0x01,
];
// pxor xmm0, xmm0; por xmm0, [rbx + 0x80]; movq rax, xmm0; punpckhqdq xmm0, xmm0; movq rdx, xmm0
const WIDE_LOAD_OPERAND: &[u8] = &[
    0x66, 0x0f, 0xef, 0xc0, 0x66, 0x0f, 0xeb, 0x83, 0x80, 0x00, 0x00, 0x00, 0x66, 0x48, 0x0f, 0x7e,
    0xc0, 0x66, 0x0f, 0x6d, 0xc0, 0x66, 0x48, 0x0f, 0x7e, 0xc2,
];
// mov r9, rbx; mov r10, rcx; xor eax, eax; xor edx, edx; xor ebx, ebx; xor ecx, ecx; lock
// cmpxchg16b [r9 + 0x80]; mov rbx, r9; mov rcx, r10
const WIDE_LOAD_EXCHANGED: &[u8] = &[
    0x49, 0x89, 0xd9, 0x49, 0x89, 0xca, 0x31, 0xc0, 0x31, 0xd2, 0x31, 0xdb, 0x31, 0xc9, 0xf0, 0x49,
    0x0f, 0xc7, 0x89, 0x80, 0x00, 0x00, 0x00, 0x4c, 0x89, 0xcb, 0x4c, 0x89, 0xd1,
];
// cmp rdx, rax; setne r9b; movzx r9d, r9b; add r8, r9
const COUNT_DIFFERENT: &[u8] = &[
    0x48, 0x39, 0xc2, 0x41, 0x0f, 0x95, 0xc1, 0x45, 0x0f, 0xb6, 0xc9, 0x4d, 0x01, 0xc8,
];
// Leaves r8 for the test, says so and stops.
// mov [r12], r8; mov rsp, rbp; lock inc qword ptr [r15]
const FINISH: &[u8] = &[
    0x4d, 0x89, 0x04, 0x24, 0x48, 0x89, 0xec, 0xf0, 0x49, 0xff, 0x07,
];
// 1: pause; cmp qword ptr [r15], r14; jb 1b
const WAIT_FOR_FINISHED: &[u8] = &[0xf3, 0x90, 0x4d, 0x39, 0x37, 0x72, 0xf9];
// A doubleword off its alignment inside one quadword, its halves alike (AMD APM vol. 2, 7.3.2).
// movzx eax, cx; imul eax, eax, 0x10001; mov [rbx + 0x82], eax
const WIDE_STORE_MISALIGNED: &[u8] = &[
    0x0f, 0xb7, 0xc1, 0x69, 0xc0, 0x01, 0x00, 0x01, 0x00, 0x89, 0x83, 0x82, 0x00, 0x00, 0x00,
];
// mov edx, [rbx + 0x82]; movzx eax, dx; shr edx, 16
const WIDE_LOAD_MISALIGNED: &[u8] = &[
    0x8b, 0x93, 0x82, 0x00, 0x00, 0x00, 0x0f, 0xb7, 0xc2, 0xc1, 0xea, 0x10,
];
// mov r9, rbx; mov r10, rcx; mov rax, [rbp - 32]; mov rdx, [rbp - 24]; mov rbx, rax; mov rcx,
// rdx; lock cmpxchg16b [rbp - 32]; mov rbx, r9; mov rcx, r10
const FENCE_SUCCEEDING_CMPXCHG16B: &[u8] = &[
    0x49, 0x89, 0xd9, 0x49, 0x89, 0xca, 0x48, 0x8b, 0x45, 0xe0, 0x48, 0x8b, 0x55, 0xe8, 0x48, 0x89,
    0xc3, 0x48, 0x89, 0xd1, 0xf0, 0x48, 0x0f, 0xc7, 0x4d, 0xe0, 0x4c, 0x89, 0xcb, 0x4c, 0x89, 0xd1,
];
// mov r9, rcx; mov eax, 1; xor edx, edx; lock cmpxchg16b [rbp - 32]; mov rcx, r9
const FENCE_FAILED_CMPXCHG16B: &[u8] = &[
    0x49, 0x89, 0xc9, 0xb8, 0x01, 0x00, 0x00, 0x00, 0x31, 0xd2, 0xf0, 0x48, 0x0f, 0xc7, 0x4d, 0xe0,
    0x4c, 0x89, 0xc9,
];
// mov r9, rbx; mov r10, rcx; xor eax, eax; cpuid; mov rbx, r9; mov rcx, r10
const FENCE_CPUID: &[u8] = &[
    0x49, 0x89, 0xd9, 0x49, 0x89, 0xca, 0x31, 0xc0, 0x0f, 0xa2, 0x4c, 0x89, 0xcb, 0x4c, 0x89, 0xd1,
];
// mov rax, cr3; mov cr3, rax
const FENCE_CR3: &[u8] = &[0x0f, 0x20, 0xd8, 0x0f, 0x22, 0xd8];
// invlpg [rbp]
const FENCE_INVLPG: &[u8] = &[0x0f, 0x01, 0x7d, 0x00];
// mov eax, ss; push rax; push rbp; pushfq; mov eax, cs; push rax; lea rax, [rip + 1f]; push rax;
// iretq; 1: nop
const FENCE_IRETQ: &[u8] = &[
    0x8c, 0xd0, 0x50, 0x55, 0x9c, 0x8c, 0xc8, 0x50, 0x48, 0x8d, 0x05, 0x03, 0x00, 0x00, 0x00, 0x50,
    0x48, 0xcf, 0x90,
];
// mov r9, rcx; mov ecx, 0xc0000103; xor eax, eax; xor edx, edx; wrmsr; mov rcx, r9
const FENCE_WRMSR: &[u8] = &[
    0x49, 0x89, 0xc9, 0xb9, 0x03, 0x01, 0x00, 0xc0, 0x31, 0xc0, 0x31, 0xd2, 0x0f, 0x30, 0x4c, 0x89,
    0xc9,
];
// xor eax, eax; lldt ax
const FENCE_LLDT: &[u8] = &[0x31, 0xc0, 0x0f, 0x00, 0xd0];
const FENCE_WBINVD: &[u8] = &[0x0f, 0x09];
const FENCE_INVD: &[u8] = &[0x0f, 0x08];
const FENCE_TLBSYNC: &[u8] = &[0x0f, 0x01, 0xff];
// mov rax, cr0; lmsw ax
const FENCE_LMSW: &[u8] = &[0x0f, 0x20, 0xc0, 0x0f, 0x01, 0xf0];
// mov eax, 2; invpcid rax, [rbp - 0x60]
const FENCE_INVPCID: &[u8] = &[
    0xb8, 0x02, 0x00, 0x00, 0x00, 0x66, 0x0f, 0x38, 0x82, 0x45, 0xa0,
];
// mov [rsi + 0x11], ecx
const STORE_MISALIGNED: &[u8] = &[0x89, 0x4e, 0x11];
// mov eax, [rdi + 0x11]
const LOAD_MISALIGNED: &[u8] = &[0x8b, 0x47, 0x11];
// mov [rbx + 0x80], rcx; mov r9, rcx; mov rax, rcx; lea rdi, [rbx + 0x60]; mov ecx, 4; rep
// stosq; mov rcx, r9
const STORES_THEN_REP_STOS: &[u8] = &[
    0x48, 0x89, 0x8b, 0x80, 0x00, 0x00, 0x00, 0x49, 0x89, 0xc9, 0x48, 0x89, 0xc8, 0x48, 0x8d, 0x7b,
    0x60, 0xb9, 0x04, 0x00, 0x00, 0x00, 0xf3, 0x48, 0xab, 0x4c, 0x89, 0xc9,
];
// mov r9, rcx; mov rax, rcx; lea rdi, [rbx + 0x80]; mov ecx, 4; rep stosq; mov rcx, r9; mov [rbx
// + 0x78], rcx
const STORES_REP_STOS_THEN_SCALAR: &[u8] = &[
    0x49, 0x89, 0xc9, 0x48, 0x89, 0xc8, 0x48, 0x8d, 0xbb, 0x80, 0x00, 0x00, 0x00, 0xb9, 0x04, 0x00,
    0x00, 0x00, 0xf3, 0x48, 0xab, 0x4c, 0x89, 0xc9, 0x48, 0x89, 0x4b, 0x78,
];
// mov r9, rcx; lea rsi, [rbx + 0x60]; lea rdi, [rbp - 0x80]; mov ecx, 4; rep movsq; mov rcx, r9;
// mov rdx, [rbx + 0x80]; mov rax, [rbp - 0x68]
const LOADS_REP_MOVS_THEN_SCALAR: &[u8] = &[
    0x49, 0x89, 0xc9, 0x48, 0x8d, 0x73, 0x60, 0x48, 0x8d, 0x7d, 0x80, 0xb9, 0x04, 0x00, 0x00, 0x00,
    0xf3, 0x48, 0xa5, 0x4c, 0x89, 0xc9, 0x48, 0x8b, 0x93, 0x80, 0x00, 0x00, 0x00, 0x48, 0x8b, 0x45,
    0x98,
];
// mov rax, [rbx + 0x78]; mov r9, rcx; lea rsi, [rbx + 0x80]; lea rdi, [rbp - 0x80]; mov ecx, 4;
// rep movsq; mov rcx, r9; mov rdx, [rbp - 0x80]
const LOADS_SCALAR_THEN_REP_MOVS: &[u8] = &[
    0x48, 0x8b, 0x43, 0x78, 0x49, 0x89, 0xc9, 0x48, 0x8d, 0xb3, 0x80, 0x00, 0x00, 0x00, 0x48, 0x8d,
    0x7d, 0x80, 0xb9, 0x04, 0x00, 0x00, 0x00, 0xf3, 0x48, 0xa5, 0x4c, 0x89, 0xc9, 0x48, 0x8b, 0x55,
    0x80,
];
// mov [rbx + 0x80], rcx; mov r9, rcx; mov rax, rcx; lea rdi, [rbx + 0x78]; mov ecx, 4; std; rep
// stosq; cld; mov rcx, r9
const STORES_THEN_BACKWARD_REP_STOS: &[u8] = &[
    0x48, 0x89, 0x8b, 0x80, 0x00, 0x00, 0x00, 0x49, 0x89, 0xc9, 0x48, 0x89, 0xc8, 0x48, 0x8d, 0x7b,
    0x78, 0xb9, 0x04, 0x00, 0x00, 0x00, 0xfd, 0xf3, 0x48, 0xab, 0xfc, 0x4c, 0x89, 0xc9,
];
// mov r9, rcx; lea rsi, [rbx + 0x90]; lea rdi, [rbp - 0x68]; mov ecx, 4; std; rep movsq; cld;
// mov rcx, r9; mov rdx, [rbx + 0x80]; mov rax, [rbp - 0x80]
const LOADS_BACKWARD_REP_MOVS_THEN_SCALAR: &[u8] = &[
    0x49, 0x89, 0xc9, 0x48, 0x8d, 0xb3, 0x90, 0x00, 0x00, 0x00, 0x48, 0x8d, 0x7d, 0x98, 0xb9, 0x04,
    0x00, 0x00, 0x00, 0xfd, 0xf3, 0x48, 0xa5, 0xfc, 0x4c, 0x89, 0xc9, 0x48, 0x8b, 0x93, 0x80, 0x00,
    0x00, 0x00, 0x48, 0x8b, 0x45, 0x80,
];

// `HIGH` as a vector, a plain host store: the `stlr` of a scalar one is waited for by any `ldar`
// on the way to `Cpu::rep_bulk`.
// movq xmm0, rcx; punpcklqdq xmm0, xmm0; movdqa [rbx + 0x80], xmm0; mov r9, rcx; mov rax, rcx;
// lea rdi, [rbx + 0x800]; mov ecx, 80; rep stosq; mov rcx, r9
const STORES_THEN_BULK: &[u8] = &[
    0x66, 0x48, 0x0f, 0x6e, 0xc1, 0x66, 0x0f, 0x6c, 0xc0, 0x66, 0x0f, 0x7f, 0x83, 0x80, 0x00, 0x00,
    0x00, 0x49, 0x89, 0xc9, 0x48, 0x89, 0xc8, 0x48, 0x8d, 0xbb, 0x00, 0x08, 0x00, 0x00, 0xb9, 0x50,
    0x00, 0x00, 0x00, 0xf3, 0x48, 0xab, 0x4c, 0x89, 0xc9,
];
// Stores that keep taking `HIGH`'s cache line from the thread that stores there.
// mov [rbx + 0xc0], rcx; mov [rbx + 0xc8], rcx; mov [rbx + 0xd0], rcx; mov [rbx + 0xd8], rcx;
// mov [rbx + 0xe0], rcx; mov [rbx + 0xe8], rcx; mov rax, [rbx + 0x800]
const STIR_HIGH: &[u8] = &[
    0x48, 0x89, 0x8b, 0xc0, 0x00, 0x00, 0x00, 0x48, 0x89, 0x8b, 0xc8, 0x00, 0x00, 0x00, 0x48, 0x89,
    0x8b, 0xd0, 0x00, 0x00, 0x00, 0x48, 0x89, 0x8b, 0xd8, 0x00, 0x00, 0x00, 0x48, 0x89, 0x8b, 0xe0,
    0x00, 0x00, 0x00, 0x48, 0x89, 0x8b, 0xe8, 0x00, 0x00, 0x00, 0x48, 0x8b, 0x83, 0x00, 0x08, 0x00,
    0x00,
];
// The same for `LOW`'s.
// mov [rbx + 0x40], rcx; mov [rbx + 0x48], rcx; mov [rbx + 0x50], rcx; mov [rbx + 0x58], rcx;
// mov rax, [rbx + 0x78]
const STIR_LOW: &[u8] = &[
    0x48, 0x89, 0x4b, 0x40, 0x48, 0x89, 0x4b, 0x48, 0x48, 0x89, 0x4b, 0x50, 0x48, 0x89, 0x4b, 0x58,
    0x48, 0x8b, 0x43, 0x78,
];
// mov rax, [rbx + 0x800]; mov rdx, [rbx + 0x80]
const LOADS_BULK_THEN_HIGH: &[u8] = &[
    0x48, 0x8b, 0x83, 0x00, 0x08, 0x00, 0x00, 0x48, 0x8b, 0x93, 0x80, 0x00, 0x00, 0x00,
];
// Across two cache lines, so in the exclusive section.
// lock inc dword ptr [rbp - 0x42]
const FENCE_SPLIT_LOCK: &[u8] = &[0xf0, 0xff, 0x45, 0xbe];
// A whole thread in 32-bit code, the only one with inline `repe scas`: eax is what `LOW` was, so
// when the scan finds it changed it is at least one more, and `HIGH`, loaded next, must be too.
// ebp counts when it is not. 0x11111111 stands for the last round.
// lock inc dword ptr [0x600000]; 1: pause; cmp dword ptr [0x600000], 3; jb 1b; xor ebp, ebp; mov
// eax, [ebx + 0x78]; 2: lea edi, [ebx + 0x78]; mov ecx, 1; mov edx, [ebx + 0x80]; repe scasd;
// mov edx, [ebx + 0x80]; je 3f; inc eax; cmp edx, eax; adc ebp, 0; 3: mov eax, [ebx + 0x78]; cmp
// eax, 0x11111111; jb 2b; mov [0x1600000], ebp; lock inc dword ptr [0x600100]; cli; hlt
const SCANNER: &[u8] = &[
    0xf0, 0xff, 0x05, 0x00, 0x00, 0x60, 0x00, 0xf3, 0x90, 0x83, 0x3d, 0x00, 0x00, 0x60, 0x00, 0x03,
    0x72, 0xf5, 0x31, 0xed, 0x8b, 0x43, 0x78, 0x8d, 0x7b, 0x78, 0xb9, 0x01, 0x00, 0x00, 0x00, 0x8b,
    0x93, 0x80, 0x00, 0x00, 0x00, 0xf3, 0xaf, 0x8b, 0x93, 0x80, 0x00, 0x00, 0x00, 0x74, 0x06, 0x40,
    0x39, 0xc2, 0x83, 0xd5, 0x00, 0x8b, 0x43, 0x78, 0x3d, 0x11, 0x11, 0x11, 0x11, 0x72, 0xd8, 0x89,
    0x2d, 0x00, 0x00, 0x60, 0x01, 0xf0, 0xff, 0x05, 0x00, 0x01, 0x60, 0x00, 0xfa, 0xf4,
];

/// One vCPU's code and the two locations its single-location fragments use.
struct Thread {
    code: Vec<u8>,
    own: u64,
    other: u64,
    /// The code is 32-bit, for compatibility mode.
    is_32_bit: bool,
}

impl Thread {
    /// `body` for `rounds` rounds, rcx counting from 1.
    fn counted(body: &[&[u8]], rounds: u32) -> Thread {
        // cmp rcx, rounds
        Thread::looping(
            body,
            &[&[0x48, 0x81, 0xf9], &rounds.to_le_bytes()[..]].concat(),
        )
    }

    /// `body` until rax, the first value it reads, is `last`.
    fn until_read(body: &[&[u8]], last: u32) -> Thread {
        // cmp rax, last
        Thread::looping(body, &[&[0x48, 0x3d], &last.to_le_bytes()[..]].concat())
    }

    fn looping(body: &[&[u8]], compare: &[u8]) -> Thread {
        const JB_BYTES: usize = 6;
        // inc rcx
        let mut round = vec![0x48, 0xff, 0xc1];
        round.extend(program(body));
        round.extend(compare);
        let back = -((round.len() + JB_BYTES) as i32);
        // jb round
        round.extend([0x0f, 0x82]);
        round.extend(back.to_le_bytes());
        Thread {
            code: [START_TOGETHER, &round, FINISH].concat(),
            own: PAIR,
            other: PAIR,
            is_32_bit: false,
        }
    }

    fn scanner(last: u32) -> Thread {
        const PLACEHOLDER: [u8; 4] = [0x11; 4];
        let mut code = SCANNER.to_vec();
        let at = code.windows(4).position(|bytes| bytes == PLACEHOLDER);
        code[at.unwrap()..][..4].copy_from_slice(&last.to_le_bytes());
        Thread {
            code,
            own: PAIR,
            other: PAIR,
            is_32_bit: true,
        }
    }

    fn at(self, own: u64, other: u64) -> Thread {
        Thread { own, other, ..self }
    }
}

/// Runs the threads at once, the first of them on the bootstrap processor.
fn run(threads: &[Thread], jit: bool) -> ThreadRun {
    // xor r8d, r8d
    const CLEAR_COUNT: [u8; 3] = [0x45, 0x31, 0xc0];
    const CLI_HLT: [u8; 2] = [0xfa, 0xf4];
    let code = |index: usize| {
        let wait: &[u8] = if index == 0 { WAIT_FOR_FINISHED } else { &[] };
        [&CLEAR_COUNT, &threads[index].code[..], wait, &CLI_HLT].concat()
    };
    let run = run_threads_with(
        &code(0),
        threads.len(),
        jit,
        |cpu| {
            cpu.cr4 |= sys::CR4_OSFXSR | sys::CR4_OSXSAVE;
            cpu.xcr0 = xsave::XCR0_SUPPORTED;
            for index in 1..threads.len() {
                place(cpu, CODES + index as u64 * CODE_BYTES, &code(index));
            }
        },
        |cpus| {
            let (bsp, others) = cpus.split_first_mut().unwrap();
            for (index, other) in others.iter_mut().enumerate() {
                let index = index as u64 + 1;
                start_in_long_mode(other, bsp, CODES + index * CODE_BYTES, 0);
                other.xcr0 = bsp.xcr0;
            }
            for (index, cpu) in cpus.iter_mut().enumerate() {
                let stack = STACKS + (index as u64 + 1) * STACK_BYTES;
                cpu.gpr[RBP] = stack;
                cpu.gpr[RSP] = stack;
                cpu.gpr[RAX] = 0;
                cpu.gpr[RBX] = PAIR;
                cpu.gpr[RSI] = threads[index].own;
                cpu.gpr[RDI_REGISTER] = threads[index].other;
                cpu.gpr[R12] = LOGS + index as u64 * LOG_BYTES;
                cpu.gpr[R13] = ARRIVED;
                cpu.gpr[R14] = threads.len() as u64;
                cpu.gpr[R15] = FINISHED;
                if threads[index].is_32_bit {
                    cpu.seg[SEG_CS].flags &= !SEG_LONG;
                    cpu.seg[SEG_CS].flags |= SEG_DEFAULT_BIG;
                    cpu.seg[SEG_CS].limit = u32::MAX;
                    for data in [SEG_SS, SEG_DS, SEG_ES] {
                        cpu.seg[data].flags |= SEG_DEFAULT_BIG;
                        cpu.seg[data].limit = u32::MAX;
                    }
                    #[cfg(feature = "jit")]
                    assert_eq!(cpu.jit_mode(), Some(modes::JitMode::Flat32));
                }
            }
        },
    );
    assert_thread_shutdown(&run);
    assert_eq!(run.read_u64(FINISHED), threads.len() as u64);
    run
}

/// What thread `index` left in r8.
fn count(run: &ThreadRun, index: usize) -> u64 {
    run.read_u64(LOGS + index as u64 * LOG_BYTES)
}

/// What thread `index` logged in each round, from round 1 at index 1.
fn log(run: &ThreadRun, index: usize, rounds: u32) -> Vec<u64> {
    run.read(LOGS + index as u64 * LOG_BYTES, (rounds as usize + 1) * 8)
        .as_chunks()
        .0
        .iter()
        .map(|&value| u64::from_le_bytes(value))
        .collect()
}

fn rounds(jit: bool) -> u32 {
    let rounds = if jit { JIT_ROUNDS } else { INTERPRETER_ROUNDS };
    rounds / crate::testkit::fewer_rounds() as u32
}

/// Runs `test` on both engines, and again until `UEMULATOR_STRESS_SECONDS` are over if that is
/// set.
pub(super) fn stress(test: impl Fn(bool)) {
    let seconds = std::env::var("UEMULATOR_STRESS_SECONDS")
        .ok()
        .and_then(|text| text.parse().ok())
        .unwrap_or(0);
    let started = std::time::Instant::now();
    loop {
        both_engines(&test);
        if started.elapsed().as_secs() >= seconds {
            break;
        }
    }
}

type Fragments = &'static [(&'static str, &'static [u8])];

/// Each stores the round first to `HIGH` and then to `LOW`.
const STORE_PAIRS: Fragments = &[
    ("held", STORES_HELD),
    ("separate", STORES_SEPARATE),
    ("pushed", STORES_PUSHED),
    ("vector", STORES_VECTOR),
    ("ymm", STORES_YMM),
    ("vector, scalar", STORES_VECTOR_THEN_SCALAR),
    ("scalar, vector", STORES_SCALAR_THEN_VECTOR),
    ("added", STORES_ADDED),
    ("string", STORES_STRING),
    ("locked", STORES_LOCKED),
    ("scalar, rep stos", STORES_THEN_REP_STOS),
    ("rep stos, scalar", STORES_REP_STOS_THEN_SCALAR),
    ("scalar, backward rep stos", STORES_THEN_BACKWARD_REP_STOS),
];

/// Each loads `LOW` into rax and then `HIGH` into rdx.
const LOAD_PAIRS: Fragments = &[
    ("held", LOADS_HELD),
    ("separate", LOADS_SEPARATE),
    ("popped", LOADS_POPPED),
    ("vector", LOADS_VECTOR),
    ("ymm", LOADS_YMM),
    ("vector, scalar", LOADS_VECTOR_THEN_SCALAR),
    ("scalar, vector", LOADS_SCALAR_THEN_VECTOR),
    ("added", LOADS_ADDED),
    ("string", LOADS_STRING),
    ("rep movs, scalar", LOADS_REP_MOVS_THEN_SCALAR),
    ("scalar, rep movs", LOADS_SCALAR_THEN_REP_MOVS),
    (
        "backward rep movs, scalar",
        LOADS_BACKWARD_REP_MOVS_THEN_SCALAR,
    ),
];

/// More ways of making the two stores, each used with every one of `LOAD_PAIRS`; the names say
/// which instructions.
const OTHER_STORE_PAIRS: Fragments = &[
    (
        "movsd",
        &[
            0x66, 0x48, 0x0f, 0x6e, 0xc1, 0xf2, 0x0f, 0x11, 0x83, 0x80, 0x00, 0x00, 0x00, 0xf2,
            0x0f, 0x11, 0x43, 0x78,
        ],
    ),
    (
        "movq",
        &[
            0x66, 0x48, 0x0f, 0x6e, 0xc1, 0x66, 0x0f, 0xd6, 0x83, 0x80, 0x00, 0x00, 0x00, 0x66,
            0x0f, 0xd6, 0x43, 0x78,
        ],
    ),
    (
        "movhps",
        &[
            0x66, 0x48, 0x0f, 0x6e, 0xc1, 0x66, 0x0f, 0x6c, 0xc0, 0x0f, 0x17, 0x83, 0x80, 0x00,
            0x00, 0x00, 0x0f, 0x13, 0x43, 0x78,
        ],
    ),
    (
        "pextrq",
        &[
            0x66, 0x48, 0x0f, 0x6e, 0xc1, 0x66, 0x48, 0x0f, 0x3a, 0x16, 0x83, 0x80, 0x00, 0x00,
            0x00, 0x00, 0x66, 0x48, 0x0f, 0x3a, 0x16, 0x43, 0x78, 0x00,
        ],
    ),
    (
        "push mem",
        &[
            0x48, 0x89, 0x4d, 0xc0, 0x48, 0x8d, 0xa3, 0x88, 0x00, 0x00, 0x00, 0xff, 0x75, 0xc0,
            0xff, 0x75, 0xc0, 0x48, 0x89, 0xec,
        ],
    ),
    (
        "movnti",
        &[
            0x48, 0x0f, 0xc3, 0x8b, 0x80, 0x00, 0x00, 0x00, 0x48, 0x0f, 0xc3, 0x4b, 0x78,
        ],
    ),
    (
        "movntdq then scalar",
        &[
            0x66, 0x48, 0x0f, 0x6e, 0xc1, 0x66, 0x0f, 0xe7, 0x83, 0x80, 0x00, 0x00, 0x00, 0x48,
            0x89, 0x4b, 0x78,
        ],
    ),
    (
        "fistp",
        &[
            0x48, 0x89, 0x4d, 0xc0, 0xdf, 0x6d, 0xc0, 0xdf, 0xbb, 0x80, 0x00, 0x00, 0x00, 0xdf,
            0x6d, 0xc0, 0xdf, 0x7b, 0x78,
        ],
    ),
    (
        "movbe",
        &[
            0x49, 0x89, 0xc9, 0x49, 0x0f, 0xc9, 0x4c, 0x0f, 0x38, 0xf1, 0x8b, 0x80, 0x00, 0x00,
            0x00, 0x4c, 0x0f, 0x38, 0xf1, 0x4b, 0x78,
        ],
    ),
    (
        "vmaskmov",
        &[
            0xc4, 0xe1, 0xf9, 0x6e, 0xc1, 0xc4, 0xe2, 0x7d, 0x59, 0xc0, 0xc5, 0xed, 0x76, 0xd2,
            0xc4, 0xe2, 0xed, 0x8e, 0x83, 0x80, 0x00, 0x00, 0x00, 0xc4, 0xe2, 0xed, 0x8e, 0x43,
            0x60,
        ],
    ),
    (
        "cvtsi2sd, cvttsd2si",
        &[
            0xf2, 0x48, 0x0f, 0x2a, 0xc1, 0xf2, 0x4c, 0x0f, 0x2c, 0xc8, 0x4c, 0x89, 0x8b, 0x80,
            0x00, 0x00, 0x00, 0x4c, 0x89, 0x4b, 0x78,
        ],
    ),
    (
        "movs elements",
        &[
            0x48, 0x89, 0x4d, 0xc0, 0x48, 0x8d, 0x75, 0xc0, 0x48, 0x8d, 0xbb, 0x80, 0x00, 0x00,
            0x00, 0x48, 0xa5, 0x48, 0x8d, 0x75, 0xc0, 0x48, 0x8d, 0x7b, 0x78, 0x48, 0xa5, 0x48,
            0x89, 0xde,
        ],
    ),
    (
        "movups, movq",
        &[
            0x66, 0x48, 0x0f, 0x6e, 0xc1, 0x66, 0x0f, 0x6c, 0xc0, 0x0f, 0x11, 0x83, 0x80, 0x00,
            0x00, 0x00, 0x66, 0x0f, 0xd6, 0x43, 0x78,
        ],
    ),
];
/// The same for the two loads.
const OTHER_LOAD_PAIRS: Fragments = &[
    (
        "movsd",
        &[
            0xf2, 0x0f, 0x10, 0x43, 0x78, 0xf2, 0x0f, 0x10, 0x8b, 0x80, 0x00, 0x00, 0x00, 0x66,
            0x48, 0x0f, 0x7e, 0xc0, 0x66, 0x48, 0x0f, 0x7e, 0xca,
        ],
    ),
    (
        "movq",
        &[
            0xf3, 0x0f, 0x7e, 0x43, 0x78, 0xf3, 0x0f, 0x7e, 0x8b, 0x80, 0x00, 0x00, 0x00, 0x66,
            0x48, 0x0f, 0x7e, 0xc0, 0x66, 0x48, 0x0f, 0x7e, 0xca,
        ],
    ),
    (
        "movhps",
        &[
            0x0f, 0x12, 0x43, 0x78, 0x0f, 0x16, 0x8b, 0x80, 0x00, 0x00, 0x00, 0x66, 0x48, 0x0f,
            0x7e, 0xc0, 0x66, 0x48, 0x0f, 0x3a, 0x16, 0xca, 0x01,
        ],
    ),
    (
        "pinsrq",
        &[
            0x66, 0x48, 0x0f, 0x3a, 0x22, 0x43, 0x78, 0x00, 0x66, 0x48, 0x0f, 0x3a, 0x22, 0x83,
            0x80, 0x00, 0x00, 0x00, 0x01, 0x66, 0x48, 0x0f, 0x7e, 0xc0, 0x66, 0x48, 0x0f, 0x3a,
            0x16, 0xc2, 0x01,
        ],
    ),
    (
        "cvtsi2sd",
        &[
            0xf2, 0x48, 0x0f, 0x2a, 0x43, 0x78, 0xf2, 0x48, 0x0f, 0x2a, 0x8b, 0x80, 0x00, 0x00,
            0x00, 0xf2, 0x48, 0x0f, 0x2c, 0xc0, 0xf2, 0x48, 0x0f, 0x2c, 0xd1,
        ],
    ),
    (
        "paddq mem",
        &[
            0x66, 0x0f, 0xef, 0xc0, 0x66, 0x0f, 0xef, 0xc9, 0x66, 0x0f, 0xd4, 0x4b, 0x70, 0x66,
            0x0f, 0xd4, 0x83, 0x80, 0x00, 0x00, 0x00, 0x66, 0x48, 0x0f, 0x3a, 0x16, 0xc8, 0x01,
            0x66, 0x48, 0x0f, 0x7e, 0xc2,
        ],
    ),
    (
        "fild",
        &[
            0xdf, 0x6b, 0x78, 0xdf, 0xab, 0x80, 0x00, 0x00, 0x00, 0xdf, 0x7d, 0xc0, 0xdf, 0x7d,
            0xb8, 0x48, 0x8b, 0x45, 0xb8, 0x48, 0x8b, 0x55, 0xc0,
        ],
    ),
    (
        "movbe",
        &[
            0x48, 0x0f, 0x38, 0xf0, 0x43, 0x78, 0x48, 0x0f, 0x38, 0xf0, 0x93, 0x80, 0x00, 0x00,
            0x00, 0x48, 0x0f, 0xc8, 0x48, 0x0f, 0xca,
        ],
    ),
    (
        "vmaskmov",
        &[
            0xc5, 0xed, 0x76, 0xd2, 0xc4, 0xe2, 0xed, 0x8c, 0x43, 0x60, 0xc4, 0xe2, 0xed, 0x8c,
            0x8b, 0x80, 0x00, 0x00, 0x00, 0xc4, 0xe3, 0x7d, 0x39, 0xc0, 0x01, 0xc4, 0xe3, 0xf9,
            0x16, 0xc0, 0x01, 0xc4, 0xe1, 0xf9, 0x7e, 0xca,
        ],
    ),
    (
        "vpbroadcastq",
        &[
            0xc4, 0xe2, 0x7d, 0x59, 0x43, 0x78, 0xc4, 0xe2, 0x7d, 0x59, 0x8b, 0x80, 0x00, 0x00,
            0x00, 0xc4, 0xe1, 0xf9, 0x7e, 0xc0, 0xc4, 0xe1, 0xf9, 0x7e, 0xca,
        ],
    ),
    (
        "gather",
        &[
            0xc5, 0xed, 0x76, 0xd2, 0xc5, 0xe5, 0x76, 0xdb, 0xc5, 0xd9, 0xef, 0xe4, 0xc4, 0xe2,
            0xed, 0x91, 0x44, 0x23, 0x78, 0xc4, 0xe2, 0xe5, 0x91, 0x8c, 0x23, 0x80, 0x00, 0x00,
            0x00, 0xc4, 0xe1, 0xf9, 0x7e, 0xc0, 0xc4, 0xe1, 0xf9, 0x7e, 0xca,
        ],
    ),
    (
        "lddqu",
        &[
            0xf2, 0x0f, 0xf0, 0x43, 0x70, 0xf2, 0x0f, 0xf0, 0x8b, 0x80, 0x00, 0x00, 0x00, 0x66,
            0x48, 0x0f, 0x3a, 0x16, 0xc0, 0x01, 0x66, 0x48, 0x0f, 0x7e, 0xca,
        ],
    ),
    (
        "cmov",
        &[
            0x31, 0xc0, 0x31, 0xd2, 0x39, 0xc9, 0x48, 0x0f, 0x44, 0x43, 0x78, 0x48, 0x0f, 0x44,
            0x93, 0x80, 0x00, 0x00, 0x00,
        ],
    ),
    (
        "movsd then scalar",
        &[
            0xf2, 0x0f, 0x10, 0x43, 0x78, 0x48, 0x8b, 0x93, 0x80, 0x00, 0x00, 0x00, 0x66, 0x48,
            0x0f, 0x7e, 0xc0,
        ],
    ),
    (
        "push mem",
        &[
            0xff, 0x73, 0x78, 0xff, 0xb3, 0x80, 0x00, 0x00, 0x00, 0x5a, 0x58,
        ],
    ),
    (
        "movs elements",
        &[
            0x48, 0x8d, 0x73, 0x78, 0x48, 0x8d, 0x7d, 0xc0, 0x48, 0xa5, 0x48, 0xa5, 0x48, 0x89,
            0xde, 0x48, 0x8b, 0x45, 0xc0, 0x48, 0x8b, 0x55, 0xc8,
        ],
    ),
    (
        "leave",
        &[
            0x48, 0x8d, 0x63, 0x78, 0x49, 0x89, 0xe9, 0x58, 0x48, 0x89, 0xdd, 0x48, 0x81, 0xc5,
            0x80, 0x00, 0x00, 0x00, 0xc9, 0x48, 0x89, 0xea, 0x4c, 0x89, 0xcd, 0x48, 0x89, 0xec,
        ],
    ),
];

/// Message passing: a store is not seen before the one ahead of it, nor a load done before the
/// one ahead of it.
fn assert_in_order(store_pairs: Fragments, load_pairs: Fragments, jit: bool) {
    let rounds = rounds(jit);
    for (stores, store) in store_pairs {
        for (loads, load) in load_pairs {
            let run = run(
                &[
                    Thread::until_read(&[load, COUNT_OLDER], rounds),
                    Thread::counted(&[store], rounds),
                ],
                jit,
            );
            let older = count(&run, 0);
            assert_eq!(older, 0, "stores {stores}, loads {loads}, jit {jit}");
        }
    }
}

#[test]
fn a_store_seen_means_the_one_before_it_is_seen_too() {
    stress(|jit| assert_in_order(STORE_PAIRS, LOAD_PAIRS, jit));
}

#[test]
fn other_instructions_store_and_load_in_order_too() {
    stress(|jit| {
        assert_in_order(OTHER_STORE_PAIRS, LOAD_PAIRS, jit);
        assert_in_order(STORE_PAIRS, OTHER_LOAD_PAIRS, jit);
    });
}

#[test]
fn a_bulk_store_is_not_seen_before_the_store_ahead_of_it() {
    stress(|jit| {
        let rounds = rounds(jit);
        let threads = [
            Thread::until_read(&[LOADS_BULK_THEN_HIGH, COUNT_OLDER], rounds),
            Thread::counted(&[STORES_THEN_BULK], rounds),
            Thread::until_read(&[STIR_HIGH], rounds),
            Thread::until_read(&[STIR_HIGH], rounds),
        ];
        assert_eq!(count(&run(&threads, jit), 0), 0, "jit {jit}");
    });
}

#[test]
fn a_load_after_a_scan_is_not_done_before_it() {
    stress(|jit| {
        let rounds = rounds(jit);
        for (stores, store) in STORE_PAIRS {
            let threads = [
                Thread::counted(&[store], rounds),
                Thread::scanner(rounds),
                Thread::until_read(&[STIR_LOW], rounds),
            ];
            let older = count(&run(&threads, jit), 1);
            assert_eq!(older, 0, "stores {stores}, jit {jit}");
        }
    });
}

/// The same through a third vCPU, which passes on what it read: a store is seen by all others at
/// once.
#[test]
fn a_store_passed_on_by_another_vcpu_is_seen_by_a_third() {
    stress(|jit| {
        let rounds = rounds(jit);
        // mov [rbx + 0x80], rcx
        const STORE_HIGH: &[u8] = &[0x48, 0x89, 0x8b, 0x80, 0x00, 0x00, 0x00];
        // mov rax, rcx: `RELAY` counts in rcx what it reads there
        const READ: &[u8] = &[0x48, 0x89, 0xc8];
        for (loads, load) in LOAD_PAIRS {
            let run = run(
                &[
                    Thread::until_read(&[load, COUNT_OLDER], rounds),
                    Thread::until_read(&[RELAY, READ], rounds),
                    Thread::counted(&[STORE_HIGH], rounds),
                ],
                jit,
            );
            assert_eq!(count(&run, 0), 0, "loads {loads}, jit {jit}");
        }
    });
}

const SINGLE_STORES: Fragments = &[
    ("plain", STORE_PLAIN),
    ("pushed", STORE_PUSHED),
    ("vector", STORE_VECTOR),
    ("added", STORE_ADDED),
];
const SINGLE_LOADS: Fragments = &[
    ("plain", LOAD_PLAIN),
    ("popped", LOAD_POPPED),
    ("vector", LOAD_VECTOR),
];
const MISALIGNED: (&str, &[u8], &[u8]) = ("misaligned", STORE_MISALIGNED, LOAD_MISALIGNED);

/// Every store with every load of the same bytes.
fn single_accesses() -> impl Iterator<Item = (String, &'static [u8], &'static [u8])> {
    let (name, store, load) = MISALIGNED;
    SINGLE_STORES
        .iter()
        .flat_map(|(stores, store)| {
            SINGLE_LOADS
                .iter()
                .map(move |(loads, load)| (format!("{stores} store, {loads} load"), *store, *load))
        })
        .chain([(name.to_string(), store, load)])
}

const FENCES: Fragments = &[
    ("mfence", FENCE_MFENCE),
    ("locked", FENCE_LOCKED),
    ("failed cmpxchg", FENCE_FAILED_CMPXCHG),
    ("cmpxchg16b", FENCE_SUCCEEDING_CMPXCHG16B),
    ("failed cmpxchg16b", FENCE_FAILED_CMPXCHG16B),
    ("cpuid", FENCE_CPUID),
    ("mov to cr3", FENCE_CR3),
    ("invlpg", FENCE_INVLPG),
    ("iretq", FENCE_IRETQ),
    ("wrmsr", FENCE_WRMSR),
    ("lldt", FENCE_LLDT),
    ("wbinvd", FENCE_WBINVD),
    ("invd", FENCE_INVD),
    ("tlbsync", FENCE_TLBSYNC),
    ("lmsw", FENCE_LMSW),
    ("invpcid", FENCE_INVPCID),
    ("split lock", FENCE_SPLIT_LOCK),
];

/// Two locations that no single-location fragment's access has in common.
const FIRST: u64 = PAIR;
const SECOND: u64 = PAIR + 0x200;

/// Rounds in which each of two vCPUs stored its own location, did `fence` and still read the
/// other's from before that vCPU's store. The first read `a`, so the second had not stored round
/// `a + 1` yet; its load of that round came later still, and must find the first's store.
fn stores_passed_by_loads(store: &[u8], fence: &[u8], load: &[u8], jit: bool) -> usize {
    let rounds = rounds(jit);
    let thread = || Thread::counted(&[store, fence, load, LOG_FIRST], rounds);
    let run = run(
        &[thread().at(FIRST, SECOND), thread().at(SECOND, FIRST)],
        jit,
    );
    // `FINISH` puts its count at index 0, which no round uses.
    let (first, second) = (log(&run, 0, rounds), log(&run, 1, rounds));
    (1..first.len())
        .filter(|&round| {
            let next = first[round] as usize + 1;
            next < second.len() && second[next] < round as u64
        })
        .count()
}

/// Store buffering, the one reordering x86 has, and what stops it.
#[test]
fn a_fence_keeps_a_load_behind_the_store_before_it() {
    stress(|jit| {
        for (accesses, store, load) in single_accesses() {
            for (fences, fence) in FENCES {
                assert_eq!(
                    stores_passed_by_loads(store, fence, load, jit),
                    0,
                    "{accesses}, fence {fences}, jit {jit}"
                );
            }
        }
        for (stores, store) in [("locked", STORE_LOCKED), ("exchanged", STORE_EXCHANGED)] {
            for (loads, load) in SINGLE_LOADS {
                assert_eq!(
                    stores_passed_by_loads(store, &[], load, jit),
                    0,
                    "store {stores}, load {loads}, jit {jit}"
                );
            }
        }
    });
}

/// Load buffering: no load sees a store that waits for that load. The first read round `a` of the
/// second, which had read its own location before it stored that, so not what the first stores
/// after its load.
#[test]
fn a_store_never_overtakes_the_load_before_it() {
    stress(|jit| {
        let rounds = rounds(jit);
        for (accesses, store, load) in single_accesses() {
            let thread = || Thread::counted(&[load, LOG_FIRST, store], rounds);
            let run = run(
                &[thread().at(FIRST, SECOND), thread().at(SECOND, FIRST)],
                jit,
            );
            let (first, second) = (log(&run, 0, rounds), log(&run, 1, rounds));
            let cycles = (1..first.len())
                .filter(|&round| {
                    let read = first[round] as usize;
                    read > 0 && second[read] >= round as u64
                })
                .count();
            assert_eq!(cycles, 0, "{accesses}, jit {jit}");
        }
    });
}

/// Independent reads of independent writes: two vCPUs reading two others' stores in opposite
/// orders agree on which came first.
#[test]
fn two_readers_agree_on_the_order_of_two_writers() {
    // mov [rbx + 0x78], rcx and mov [rbx + 0x80], rcx
    const STORE_LOW: &[u8] = &[0x48, 0x89, 0x4b, 0x78];
    const STORE_HIGH: &[u8] = &[0x48, 0x89, 0x8b, 0x80, 0x00, 0x00, 0x00];
    const READERS: [(&str, &[u8], &[u8]); 2] = [
        ("held", LOADS_HELD, LOADS_HELD_HIGH_FIRST),
        ("vector", LOADS_VECTOR, LOADS_VECTOR_HIGH_FIRST),
    ];
    stress(|jit| {
        let rounds = rounds(jit);
        for (loads, low_first, high_first) in READERS {
            let run = run(
                &[
                    Thread::counted(&[low_first, LOG_BOTH], rounds),
                    Thread::counted(&[high_first, LOG_BOTH], rounds),
                    Thread::counted(&[STORE_LOW], rounds),
                    Thread::counted(&[STORE_HIGH], rounds),
                ],
                jit,
            );
            let halves = |entry: u64| (entry as u32, (entry >> 32) as u32);
            let low_reader = log(&run, 0, rounds);
            let mut last = 1;
            for &entry in &log(&run, 1, rounds)[1..] {
                let (high, low) = halves(entry);
                // The other's last round to have seen `HIGH` older than this one did: what it had
                // seen of `LOW` by then was there before this `HIGH`.
                while last + 1 < low_reader.len() && halves(low_reader[last + 1]).1 < high {
                    last += 1;
                }
                let (seen_low, seen_high) = halves(low_reader[last]);
                assert!(
                    seen_high >= high || seen_low <= low,
                    "loads {loads}, jit {jit}: ({seen_low}, {seen_high}) and ({low}, {high})"
                );
            }
        }
    });
}

/// An access that x86 makes at once is never seen half done: 16 bytes at a multiple of 16 (with
/// AVX, SDM vol. 3, 9.1.1), a `lock cmpxchg16b`, and what stays inside an aligned quadword.
#[test]
fn aligned_sixteen_bytes_are_stored_and_loaded_at_once() {
    const STORES: Fragments = &[
        ("aligned", WIDE_STORE_ALIGNED),
        ("ymm", WIDE_STORE_YMM),
        ("evex", WIDE_STORE_EVEX),
        ("cmpxchg16b", WIDE_STORE_EXCHANGED),
    ];
    const LOADS: Fragments = &[
        ("aligned", WIDE_LOAD_ALIGNED),
        ("ymm", WIDE_LOAD_YMM),
        ("operand", WIDE_LOAD_OPERAND),
        ("cmpxchg16b", WIDE_LOAD_EXCHANGED),
    ];
    let halves_differ = |store: &[u8], load: &[u8], jit: bool| {
        let rounds = rounds(jit);
        let run = run(
            &[
                Thread::counted(&[load, COUNT_DIFFERENT], rounds),
                Thread::counted(&[store], rounds),
            ],
            jit,
        );
        count(&run, 0)
    };
    stress(|jit| {
        for (stores, store) in STORES {
            for (loads, load) in LOADS {
                let torn = halves_differ(store, load, jit);
                assert_eq!(torn, 0, "store {stores}, load {loads}, jit {jit}");
            }
        }
        let torn = halves_differ(WIDE_STORE_MISALIGNED, WIDE_LOAD_MISALIGNED, jit);
        assert_eq!(torn, 0, "misaligned in a quadword, jit {jit}");
    });
}
