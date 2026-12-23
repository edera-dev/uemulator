//! Microbenchmarks of the JIT, one guest loop per cost the generators pay: register ALU, loads
//! and stores, branches inside a block, call/ret, indirect jumps, `rep stos`, glibc-shaped
//! AVX2 and AVX-512 string loops, and SSE/AVX-512 floating point (packed multiply-add, square
//! root and divide, conversions, FMA). All `#[ignore]`;
//! run them on each backend with
//!
//!   cargo test --release -p uemulator --lib jit::bench -- --ignored --nocapture --test-threads=1
//!
//! (add `--target x86_64-apple-darwin` for the x86-64 backend under Rosetta, or
//! `--target wasm32-wasip1` for the WebAssembly one under Node). Each prints `bench <name>
//! <backend> <ns per guest instruction> <guest instructions>`. The loops run in slices of
//! `EVENT_SLICE` instructions, like `Cpu::run` between event checks, so a chain that stops at the
//! deadline and the run loop's re-entry are part of what is measured. Before timing, a short
//! run of the same loop is checked against the interpreter, so a fast but wrong backend does not
//! report a number.

use crate::testkit::*;
use std::time::Instant;

/// `Cpu::run`'s `EVENT_INTERVAL`: how far a chain of blocks runs before the run loop takes over.
const EVENT_SLICE: u64 = 4096;
const CHECK_ITERATIONS: u64 = 2000;
/// About 0.1 to 0.3 s natively per loop.
const TIMED_ITERATIONS: u64 = 10_000_000;
const R10: usize = 10;
const DATA: u64 = SCRATCH + 0x3000;
/// A linear page in `CODE_BASE`'s soft-TLB slot, so every data access through it evicts the code
/// page's exec tag. Identity-mapped RAM is too small for one (the slots repeat every 16 MiB), so
/// `setup` maps the 2 MiB around it onto `ALIAS_FRAME`, free harness RAM.
const ALIAS_DATA: u64 = 0x4100_0000;
const ALIAS_FRAME: u64 = 0x120_0000;
const PAGE_BYTES: u64 = 4096;
const _: () = assert!(
    (ALIAS_DATA / PAGE_BYTES) % crate::cpu::TLB_ENTRIES_PER_MODE as u64
        == (CODE_BASE / PAGE_BYTES) % crate::cpu::TLB_ENTRIES_PER_MODE as u64
);
/// `boot::load` lays out PML4, PDPT and the page directories back to back from `cr3`.
const FIRST_PAGE_DIRECTORY_OFFSET: u64 = 2 * PAGE_BYTES;
const LARGE_PAGE_SHIFT: u32 = 21;
const PDE_PRESENT_WRITABLE_LARGE: u64 = 1 | 2 | 1 << 7;
/// A page of its own for the far call target, so call and ret cross pages.
const FAR_TARGET: u64 = SCRATCH + 0x8_0000;
/// `cpu::sys`'s CR4 bits, which `cpu` re-exports only to the JIT builds; this module also builds
/// without the `jit` feature.
const CR4_OSFXSR: u64 = 1 << 9;
const CR4_OSXSAVE: u64 = 1 << 18;
const MXCSR_PRECISION_FLAG: u32 = 1 << 5;
/// The second half of the far-jump loop, in another page again.
const FAR_JUMP_TARGET: u64 = SCRATCH + 0x9_0000;
const JMP_REL32_LENGTH: u64 = 5;
const JNZ_REL32_LENGTH: u64 = 6;

// 1: add rax, rbx; xor rdx, rax; add rbx, 3; dec rcx; jnz 1b; hlt
const REGISTER_LOOP: &[u8] = &[
    0x48, 0x01, 0xd8, 0x48, 0x31, 0xc2, 0x48, 0x83, 0xc3, 0x03, 0x48, 0xff, 0xc9, 0x75, 0xf1, 0xf4,
];

// 2: mov r8, 512; 1: mov rax, [rsi + r8*8]; add [rdi + r8*8], rax; dec r8; jnz 1b;
// dec rcx; jnz 2b; hlt   (rcx counts 512-iteration passes)
const LOAD_STORE_LOOP: &[u8] = &[
    0x49, 0xc7, 0xc0, 0x00, 0x02, 0x00, 0x00, 0x4a, 0x8b, 0x04, 0xc6, 0x4a, 0x01, 0x04, 0xc7, 0x49,
    0xff, 0xc8, 0x75, 0xf3, 0x48, 0xff, 0xc9, 0x75, 0xe7, 0xf4,
];
const LOAD_STORE_INNER: u64 = 512;

// Sequential 64-bit reads, the loop of plan 45's mem-read row: a five-instruction block that jumps
// to itself, so what a self-link costs is most of it.
// 2: mov rax, rsi; lea rbx, [rsi + 0x4000]; 1: mov rdx, [rax]; add rax, 8; add rdi, rdx;
// cmp rax, rbx; jne 1b; dec rcx; jnz 2b; hlt   (rcx counts 2048-read passes)
const READ_LOOP: &[u8] = &[
    0x48, 0x89, 0xf0, 0x48, 0x8d, 0x9e, 0x00, 0x40, 0x00, 0x00, 0x48, 0x8b, 0x10, 0x48, 0x83, 0xc0,
    0x08, 0x48, 0x01, 0xd7, 0x48, 0x39, 0xd8, 0x75, 0xf1, 0x48, 0xff, 0xc9, 0x75, 0xe2, 0xf4,
];
const READ_INNER: u64 = 2048;

// 1: test al, 1; jz 2f; add rbx, rax; xor rdx, rbx; jmp 3f; 2: sub rbx, rdx; add rdx, 3;
// 3: cmp rbx, rsi; jae 4f; inc rsi; 4: inc rax; dec rcx; jnz 1b; hlt
const IF_ELSE_LOOP: &[u8] = &[
    0xa8, 0x01, 0x74, 0x08, 0x48, 0x01, 0xc3, 0x48, 0x31, 0xda, 0xeb, 0x07, 0x48, 0x29, 0xd3, 0x48,
    0x83, 0xc2, 0x03, 0x48, 0x39, 0xf3, 0x73, 0x03, 0x48, 0xff, 0xc6, 0x48, 0xff, 0xc0, 0x48, 0xff,
    0xc9, 0x75, 0xdd, 0xf4,
];

// 1: test rax, 1; jnz 2f; add rbx, 1; 2: cmp rbx, rdx; je 3f; add rdx, 2;
// 3: test rbx, 0x40000000; jnz 4f; xor rsi, rbx; 4: inc rax; inc rax; dec rcx; jnz 1b; hlt
const BRANCHY_LOOP: &[u8] = &[
    0x48, 0xa9, 0x01, 0x00, 0x00, 0x00, 0x75, 0x04, 0x48, 0x83, 0xc3, 0x01, 0x48, 0x39, 0xd3, 0x74,
    0x04, 0x48, 0x83, 0xc2, 0x02, 0x48, 0xf7, 0xc3, 0x00, 0x00, 0x00, 0x40, 0x75, 0x03, 0x48, 0x31,
    0xde, 0x48, 0xff, 0xc0, 0x48, 0xff, 0xc0, 0x48, 0xff, 0xc9, 0x75, 0xd4, 0xf4,
];

// 1: call 2f; dec rcx; jnz 1b; hlt; 2: add rax, 1; ret
const CALL_RET_LOOP: &[u8] = &[
    0xe8, 0x06, 0x00, 0x00, 0x00, 0x48, 0xff, 0xc9, 0x75, 0xf6, 0xf4, 0x48, 0x83, 0xc0, 0x01, 0xc3,
];

// A function's callee-saved register save and restore:
// 1: push rbx; push rbp; push r12; push r13; push r14; push r15;
// pop r15; pop r14; pop r13; pop r12; pop rbp; pop rbx; dec rcx; jnz 1b; hlt
const PUSH_POP_LOOP: &[u8] = &[
    0x53, 0x55, 0x41, 0x54, 0x41, 0x55, 0x41, 0x56, 0x41, 0x57, 0x41, 0x5f, 0x41, 0x5e, 0x41, 0x5d,
    0x41, 0x5c, 0x5d, 0x5b, 0x48, 0xff, 0xc9, 0x75, 0xe7, 0xf4,
];

// 1: call r10; dec rcx; jnz 1b; hlt
const FAR_CALL_LOOP: &[u8] = &[0x41, 0xff, 0xd2, 0x48, 0xff, 0xc9, 0x75, 0xf8, 0xf4];
// add rax, 1; ret
const FAR_FUNCTION: &[u8] = &[0x48, 0x83, 0xc0, 0x01, 0xc3];

// Fills a table at [rsi] with four targets, then cycles `jmp [rsi + (rax & 3) * 8]` through them.
const INDIRECT_LOOP: &[u8] = &[
    0x4c, 0x8d, 0x0d, 0x2f, 0x00, 0x00, 0x00, 0x4c, 0x89, 0x0e, 0x4c, 0x8d, 0x0d, 0x2b, 0x00, 0x00,
    0x00, 0x4c, 0x89, 0x4e, 0x08, 0x4c, 0x8d, 0x0d, 0x26, 0x00, 0x00, 0x00, 0x4c, 0x89, 0x4e, 0x10,
    0x4c, 0x8d, 0x0d, 0x21, 0x00, 0x00, 0x00, 0x4c, 0x89, 0x4e, 0x18, 0x31, 0xc0, 0x48, 0x89, 0xc2,
    0x83, 0xe2, 0x03, 0xff, 0x24, 0xd6, 0x48, 0x83, 0xc3, 0x01, 0xeb, 0x10, 0x48, 0x83, 0xc3, 0x02,
    0xeb, 0x0a, 0x48, 0x83, 0xc3, 0x03, 0xeb, 0x04, 0x48, 0x83, 0xc3, 0x04, 0x48, 0xff, 0xc0, 0x48,
    0xff, 0xc9, 0x75, 0xd9, 0xf4,
];

// 1: mov rdi, rsi; mov r8, rcx; mov ecx, 64; rep stosb; mov rcx, r8; add rbx, 1; dec rcx;
// jnz 1b; hlt
const REP_STOS_LOOP: &[u8] = &[
    0x48, 0x89, 0xf7, 0x49, 0x89, 0xc8, 0xb9, 0x40, 0x00, 0x00, 0x00, 0xf3, 0xaa, 0x4c, 0x89, 0xc1,
    0x48, 0x83, 0xc3, 0x01, 0x48, 0xff, 0xc9, 0x75, 0xe7, 0xf4,
];

// The same 64-byte fills, backward: std; 1: lea rdi, [rsi + 63]; mov r8, rcx; mov ecx, 64
// rep stosb; mov rcx, r8; add rbx, 1; dec rcx; jnz 1b; cld; hlt
const REP_STOS_BACKWARD_LOOP: &[u8] = &[
    0xfd, 0x48, 0x8d, 0x7e, 0x3f, 0x49, 0x89, 0xc8, 0xb9, 0x40, 0x00, 0x00, 0x00, 0xf3, 0xaa, 0x4c,
    0x89, 0xc1, 0x48, 0x83, 0xc3, 0x01, 0x48, 0xff, 0xc9, 0x75, 0xe6, 0xfc, 0xf4,
];

// glibc's strlen-avx2 core: 32 bytes a step through vpcmpeqb against zero and vpmovmskb, over
// 4 KiB without a zero. vpxor xmm0, xmm0, xmm0; 2: mov rdx, rsi; mov r8d, 128;
// 1: vpcmpeqb ymm1, ymm0, [rdx]; vpmovmskb eax, ymm1; test eax, eax; jnz 3f; add rdx, 32;
// dec r8d; jnz 1b; 3: dec rcx; jnz 2b; hlt
const AVX2_STRLEN_LOOP: &[u8] = &[
    0xc5, 0xf9, 0xef, 0xc0, 0x48, 0x89, 0xf2, 0x41, 0xb8, 0x80, 0x00, 0x00, 0x00, 0xc5, 0xfd, 0x74,
    0x0a, 0xc5, 0xfd, 0xd7, 0xc1, 0x85, 0xc0, 0x75, 0x09, 0x48, 0x83, 0xc2, 0x20, 0x41, 0xff, 0xc8,
    0x75, 0xeb, 0x48, 0xff, 0xc9, 0x75, 0xdd, 0xf4,
];

// A 4 KiB copy 32 bytes a step. 2: xor r8d, r8d; 1: vmovdqu ymm0, [rsi + r8];
// vmovdqu [rdi + r8], ymm0; add r8, 32; cmp r8, 4096; jb 1b; dec rcx; jnz 2b; hlt
const AVX2_MEMCPY_LOOP: &[u8] = &[
    0x45, 0x31, 0xc0, 0xc4, 0xa1, 0x7e, 0x6f, 0x04, 0x06, 0xc4, 0xa1, 0x7e, 0x7f, 0x04, 0x07, 0x49,
    0x83, 0xc0, 0x20, 0x49, 0x81, 0xf8, 0x00, 0x10, 0x00, 0x00, 0x72, 0xe7, 0x48, 0xff, 0xc9, 0x75,
    0xdf, 0xf4,
];

// glibc's strlen-evex core: 64 bytes a step through vpcmpeqb into an opmask and kmovq.
// vpxorq zmm16, zmm16, zmm16; 2: mov rdx, rsi; mov r8d, 64; 1: vpcmpeqb k0, zmm16, [rdx];
// kmovq rax, k0; test rax, rax; jnz 3f; add rdx, 64; dec r8d; jnz 1b; 3: dec rcx; jnz 2b; hlt
const EVEX_STRLEN_LOOP: &[u8] = &[
    0x62, 0xa1, 0xfd, 0x40, 0xef, 0xc0, 0x48, 0x89, 0xf2, 0x41, 0xb8, 0x40, 0x00, 0x00, 0x00, 0x62,
    0xf1, 0x7d, 0x40, 0x74, 0x02, 0xc4, 0xe1, 0xfb, 0x93, 0xc0, 0x48, 0x85, 0xc0, 0x75, 0x09, 0x48,
    0x83, 0xc2, 0x40, 0x41, 0xff, 0xc8, 0x75, 0xe7, 0x48, 0xff, 0xc9, 0x75, 0xd9, 0xf4,
];

// memchr-evex's shape: the byte broadcast from a general register, 64 bytes a step, and a tail
// through a masked zeroing load. 2: mov eax, 0x11; vpbroadcastb zmm17, eax; mov rdx, rsi;
// mov r8d, 63; 1: vpcmpeqb k1, zmm17, [rdx]; kmovq r9, k1; test r9, r9; jnz 3f; add rdx, 64;
// dec r8d; jnz 1b; mov r9d, 0xffff; kmovq k2, r9; vmovdqu8 zmm18 {k2} {z}, [rdx];
// vpcmpeqb k1 {k2}, zmm17, zmm18; 3: dec rcx; jnz 2b; hlt
const EVEX_MEMCHR_LOOP: &[u8] = &[
    0xb8, 0x11, 0x00, 0x00, 0x00, 0x62, 0xe2, 0x7d, 0x48, 0x7a, 0xc8, 0x48, 0x89, 0xf2, 0x41, 0xb8,
    0x3f, 0x00, 0x00, 0x00, 0x62, 0xf1, 0x75, 0x40, 0x74, 0x0a, 0xc4, 0x61, 0xfb, 0x93, 0xc9, 0x4d,
    0x85, 0xc9, 0x75, 0x20, 0x48, 0x83, 0xc2, 0x40, 0x41, 0xff, 0xc8, 0x75, 0xe7, 0x41, 0xb9, 0xff,
    0xff, 0x00, 0x00, 0xc4, 0xc1, 0xfb, 0x92, 0xd1, 0x62, 0xe1, 0x7f, 0xca, 0x6f, 0x12, 0x62, 0xb1,
    0x75, 0x42, 0x74, 0xca, 0x48, 0xff, 0xc9, 0x75, 0xb7, 0xf4,
];
/// Inner steps of the string loops: 4 KiB at 32 or 64 bytes a step.
const STRING_INNER: u64 = 128;
/// What the string loops scan: no zero byte and no 0x11.
const STRING_FILL: u8 = 0x5a;
const STRING_BYTES: usize = 4096;

// 1: movaps xmm0, xmm6; mulps xmm0, xmm1; addps xmm0, xmm2; movapd xmm3, xmm7; mulpd xmm3, xmm4;
// addpd xmm3, xmm5; dec rcx; jnz 1b; hlt   (1.1 * 0.3 + 0.7, inexact every time)
const PACKED_FP_LOOP: &[u8] = &[
    0x0f, 0x28, 0xc6, 0x0f, 0x59, 0xc1, 0x0f, 0x58, 0xc2, 0x66, 0x0f, 0x28, 0xdf, 0x66, 0x0f, 0x59,
    0xdc, 0x66, 0x0f, 0x58, 0xdd, 0x48, 0xff, 0xc9, 0x75, 0xe6, 0xf4,
];

// 1: minps xmm0, xmm1; maxps xmm0, xmm2; minpd xmm3, xmm4; maxpd xmm3, xmm5; dec rcx; jnz 1b; hlt
// The same dispatch as the arithmetic with almost no work per lane: the floor the lane math sits
// on.
const MIN_MAX_LOOP: &[u8] = &[
    0x0f, 0x5d, 0xc1, 0x0f, 0x5f, 0xc2, 0x66, 0x0f, 0x5d, 0xdc, 0x66, 0x0f, 0x5f, 0xdd, 0x48, 0xff,
    0xc9, 0x75, 0xed, 0xf4,
];

// 1: sqrtps xmm0, xmm1; movaps xmm2, xmm6; divps xmm2, xmm0; sqrtpd xmm3, xmm4;
// movapd xmm5, xmm7; divpd xmm5, xmm3; dec rcx; jnz 1b; hlt
const SQRT_DIV_LOOP: &[u8] = &[
    0x0f, 0x51, 0xc1, 0x0f, 0x28, 0xd6, 0x0f, 0x5e, 0xd0, 0x66, 0x0f, 0x51, 0xdc, 0x66, 0x0f, 0x28,
    0xef, 0x66, 0x0f, 0x5e, 0xeb, 0x48, 0xff, 0xc9, 0x75, 0xe6, 0xf4,
];

// 1: cvtdq2ps xmm0, xmm1; cvtps2dq xmm2, xmm0; cvtsi2sd xmm3, rcx; cvttsd2si rax, xmm3;
// cvtss2sd xmm4, xmm0; cvtsd2ss xmm5, xmm3; dec rcx; jnz 1b; hlt
const CONVERT_LOOP: &[u8] = &[
    0x0f, 0x5b, 0xc1, 0x66, 0x0f, 0x5b, 0xd0, 0xf2, 0x48, 0x0f, 0x2a, 0xd9, 0xf2, 0x48, 0x0f, 0x2c,
    0xc3, 0xf3, 0x0f, 0x5a, 0xe0, 0xf2, 0x0f, 0x5a, 0xeb, 0x48, 0xff, 0xc9, 0x75, 0xe2, 0xf4,
];

// 1: vfmadd231ps zmm0, zmm1, zmm2; vmulps zmm3, zmm0, zmm1; vaddps zmm3, zmm3, zmm2;
// vfmadd231sd xmm4, xmm5, xmm6; dec rcx; jnz 1b; hlt
const FMA_LOOP: &[u8] = &[
    0x62, 0xf2, 0x75, 0x48, 0xb8, 0xc2, 0x62, 0xf1, 0x7c, 0x48, 0x59, 0xd9, 0x62, 0xf1, 0x64, 0x48,
    0x58, 0xda, 0xc4, 0xe2, 0xd1, 0xb9, 0xe6, 0x48, 0xff, 0xc9, 0x75, 0xe4, 0xf4,
];

// 1: crc32 rax, rcx (four times); dec rcx; jnz 1b; hlt
const CRC32_LOOP: &[u8] = &[
    0xf2, 0x48, 0x0f, 0x38, 0xf1, 0xc1, 0xf2, 0x48, 0x0f, 0x38, 0xf1, 0xc1, 0xf2, 0x48, 0x0f, 0x38,
    0xf1, 0xc1, 0xf2, 0x48, 0x0f, 0x38, 0xf1, 0xc1, 0x48, 0xff, 0xc9, 0x75, 0xe3, 0xf4,
];

// 1: insertps xmm0, xmm1, 0x5a; extractps eax, xmm0, 2; vpinsrd xmm16, xmm16, eax, 1
// vpextrq rdx, xmm16, 1; insertps xmm1, dword ptr [rsi], 0x10
// vpextrb byte ptr [rsi + 8], xmm17, 3; dec rcx; jnz 1b; hlt
const INSERT_EXTRACT_LOOP: &[u8] = &[
    0x66, 0x0f, 0x3a, 0x21, 0xc1, 0x5a, 0x66, 0x0f, 0x3a, 0x17, 0xc0, 0x02, 0x62, 0xe3, 0x7d, 0x00,
    0x22, 0xc0, 0x01, 0x62, 0xe3, 0xfd, 0x08, 0x16, 0xc2, 0x01, 0x66, 0x0f, 0x3a, 0x21, 0x0e, 0x10,
    0x62, 0xe3, 0x7d, 0x08, 0x14, 0x4e, 0x08, 0x03, 0x48, 0xff, 0xc9, 0x75, 0xd3, 0xf4,
];

// 1: lock inc byte [rsi]; lock xadd word [rsi + 2], bx; lock or byte [rsi + 5], 1; dec rcx
// jnz 1b; hlt
const LOCK_NARROW_LOOP: &[u8] = &[
    0xf0, 0xfe, 0x06, 0x66, 0xf0, 0x0f, 0xc1, 0x5e, 0x02, 0xf0, 0x80, 0x4e, 0x05, 0x01, 0x48, 0xff,
    0xc9, 0x75, 0xed, 0xf4,
];

// 1: rol ax, 3; ror dx, 5; rol r8b, 1; ror bl, 2; dec rcx; jnz 1b; hlt
const NARROW_ROTATE_LOOP: &[u8] = &[
    0x66, 0xc1, 0xc0, 0x03, 0x66, 0xc1, 0xca, 0x05, 0x41, 0xd0, 0xc0, 0xc0, 0xcb, 0x02, 0x48, 0xff,
    0xc9, 0x75, 0xed, 0xf4,
];

// 1: popcnt ax, bx; popcnt dx, ax; add ebx, eax; dec rcx; jnz 1b; hlt
const POPCNT_WORD_LOOP: &[u8] = &[
    0x66, 0xf3, 0x0f, 0xb8, 0xc3, 0x66, 0xf3, 0x0f, 0xb8, 0xd0, 0x01, 0xc3, 0x48, 0xff, 0xc9, 0x75,
    0xef, 0xf4,
];

// 64-byte copies, as a short memcpy does them: 1: mov r9, rsi; lea rdi, [rsi + 0x800]
// mov r8, rcx; mov ecx, 64; rep movsb; mov rsi, r9; mov rcx, r8; add rbx, 1; dec rcx; jnz 1b
// hlt
const REP_MOVS_LOOP: &[u8] = &[
    0x49, 0x89, 0xf1, 0x48, 0x8d, 0xbe, 0x00, 0x08, 0x00, 0x00, 0x49, 0x89, 0xc8, 0xb9, 0x40, 0x00,
    0x00, 0x00, 0xf3, 0xa4, 0x4c, 0x89, 0xce, 0x4c, 0x89, 0xc1, 0x48, 0x83, 0xc3, 0x01, 0x48, 0xff,
    0xc9, 0x75, 0xdd, 0xf4,
];

// With threads' ordering (`ordered_memory`): 1: lock xadd [rsi], ebx; lock inc qword [rsi + 8]
// dec rcx; jnz 1b; hlt
const LOCKED_ORDERED_LOOP: &[u8] = &[
    0xf0, 0x0f, 0xc1, 0x1e, 0xf0, 0x48, 0xff, 0x46, 0x08, 0x48, 0xff, 0xc9, 0x75, 0xf2, 0xf4,
];

// Whole-page fills, as clear_page_erms does them: 1: lea rdi, [rsi + 0x2000]; mov r8, rcx
// mov ecx, 4096; rep stosb; mov rcx, r8; add rbx, 1; dec rcx; jnz 1b; hlt
const REP_STOS_PAGE_LOOP: &[u8] = &[
    0x48, 0x8d, 0xbe, 0x00, 0x20, 0x00, 0x00, 0x49, 0x89, 0xc8, 0xb9, 0x00, 0x10, 0x00, 0x00, 0xf3,
    0xaa, 0x4c, 0x89, 0xc1, 0x48, 0x83, 0xc3, 0x01, 0x48, 0xff, 0xc9, 0x75, 0xe3, 0xf4,
];

// 192 bytes across a page boundary, which the inline loop leaves to `string_iterations`:
// 1: lea rdi, [rsi + 0xfa0]; mov r8, rcx; mov ecx, 24; rep stosq; mov rcx, r8; add rbx, 1
// dec rcx; jnz 1b; hlt
const REP_STOS_CROSSING_LOOP: &[u8] = &[
    0x48, 0x8d, 0xbe, 0xa0, 0x0f, 0x00, 0x00, 0x49, 0x89, 0xc8, 0xb9, 0x18, 0x00, 0x00, 0x00, 0xf3,
    0x48, 0xab, 0x4c, 0x89, 0xc1, 0x48, 0x83, 0xc3, 0x01, 0x48, 0xff, 0xc9, 0x75, 0xe2, 0xf4,
];

// Whole-page copies: 1: mov r9, rsi; lea rdi, [rsi + 0x2000]; mov r8, rcx; mov ecx, 4096
// rep movsb; mov rsi, r9; mov rcx, r8; add rbx, 1; dec rcx; jnz 1b; hlt
const REP_MOVS_PAGE_LOOP: &[u8] = &[
    0x49, 0x89, 0xf1, 0x48, 0x8d, 0xbe, 0x00, 0x20, 0x00, 0x00, 0x49, 0x89, 0xc8, 0xb9, 0x00, 0x10,
    0x00, 0x00, 0xf3, 0xa4, 0x4c, 0x89, 0xce, 0x4c, 0x89, 0xc1, 0x48, 0x83, 0xc3, 0x01, 0x48, 0xff,
    0xc9, 0x75, 0xdd, 0xf4,
];

/// Every 32-bit lane of a 128-bit register set to `bits`.
fn singles(bits: u32) -> u128 {
    u128::from(bits) * 0x0000_0001_0000_0001_0000_0001_0000_0001
}

/// Both 64-bit lanes set to `bits`.
fn doubles(bits: u64) -> u128 {
    u128::from(bits) << 64 | u128::from(bits)
}

/// Normal operands for the floating-point loops, chosen so that every product and sum is inexact:
/// singles in xmm0-2 and 6, doubles in xmm3-5 and 7 (xmm1 doubles as the integers the conversions
/// start from), AVX-512 enabled with zmm0-2 filled.
fn setup_floating_point(harness: &mut Harness) {
    let cpu = &mut harness.cpu;
    cpu.cr4 |= CR4_OSFXSR | CR4_OSXSAVE;
    cpu.xcr0 = crate::cpu::xsave::XCR0_SUPPORTED;
    cpu.xmm[0] = singles(1.5f32.to_bits());
    cpu.xmm[1] = singles(0.3f32.to_bits());
    cpu.xmm[2] = singles(0.7f32.to_bits());
    cpu.xmm[3] = doubles(1.5f64.to_bits());
    cpu.xmm[4] = doubles(0.3f64.to_bits());
    cpu.xmm[5] = doubles(0.7f64.to_bits());
    cpu.xmm[6] = singles(1.1f32.to_bits());
    cpu.xmm[7] = doubles(1.1f64.to_bits());
    // Every 128-bit lane of zmm0-zmm2, which the 512-bit loop reads: a zero lane would make
    // exact zeros, which the inline float path leaves to the interpreter.
    for register in 0..3 {
        cpu.ymm_hi[register] = cpu.xmm[register];
        cpu.zmm_hi[register] = [cpu.xmm[register]; 2];
    }
}

/// `1: jmp 2f; hlt` at `CODE_BASE` and `2: add rax, 1; dec rcx; jnz 1b; hlt` at
/// `FAR_JUMP_TARGET`: direct jumps between pages both ways (cross-page links).
fn far_jump_loop() -> Vec<u8> {
    let jump = (FAR_JUMP_TARGET.wrapping_sub(CODE_BASE + JMP_REL32_LENGTH) as i32).to_le_bytes();
    [&[0xe9][..], &jump, &[0xf4]].concat()
}

fn far_jump_body() -> Vec<u8> {
    const BEFORE_JNZ: u64 = 7;
    let back = (CODE_BASE.wrapping_sub(FAR_JUMP_TARGET + BEFORE_JNZ + JNZ_REL32_LENGTH) as i32)
        .to_le_bytes();
    [
        &[0x48, 0x83, 0xc0, 0x01, 0x48, 0xff, 0xc9, 0x0f, 0x85][..],
        &back,
        &[0xf4],
    ]
    .concat()
}

fn backend() -> &'static str {
    if cfg!(target_arch = "aarch64") {
        "aarch64"
    } else if cfg!(target_arch = "x86_64") {
        "x86_64"
    } else {
        "wasm"
    }
}

fn setup(harness: &mut Harness, iterations: u64, data: u64) {
    harness.cpu.gpr[RCX] = iterations;
    harness.cpu.gpr[RBX] = 7;
    harness.cpu.gpr[RSI] = data;
    harness.cpu.gpr[RDI] = SCRATCH + 0x1_0000;
    harness.cpu.gpr[R10] = FAR_TARGET;
    harness.write(FAR_TARGET, FAR_FUNCTION);
    // The vector loops need the AVX and AVX-512 state enabled, and data without the bytes they
    // search for.
    harness.cpu.cr4 |= super::diff_evex::CR4_OSXSAVE;
    harness.cpu.xcr0 = crate::cpu::xsave::XCR0_SUPPORTED;
    if data == DATA {
        harness.write(DATA, &[STRING_FILL; STRING_BYTES]);
    }
    harness.write(FAR_JUMP_TARGET, &far_jump_body());
    if data == ALIAS_DATA {
        let directory_entry =
            harness.cpu.cr3 + FIRST_PAGE_DIRECTORY_OFFSET + (ALIAS_DATA >> LARGE_PAGE_SHIFT) * 8;
        harness.write_u64(directory_entry, ALIAS_FRAME | PDE_PRESENT_WRITABLE_LARGE);
        harness.cpu.flush_tlb();
    }
}

fn run_sliced(harness: &mut Harness) {
    loop {
        match harness.run(EVENT_SLICE) {
            Stop::Limit => {}
            Stop::Halted => return,
            other => panic!("benchmark stopped: {other:?}\n{}", harness.cpu.dump_regs()),
        }
    }
}

fn bench(name: &str, code: &[u8], iterations: u64) {
    bench_with_data(name, code, iterations, DATA);
}

fn bench_with_data(name: &str, code: &[u8], iterations: u64, data: u64) {
    bench_with_setup(name, code, iterations, data, |_| {});
}

fn bench_with_setup(
    name: &str,
    code: &[u8],
    iterations: u64,
    data: u64,
    extra_setup: impl Fn(&mut Harness),
) {
    let mut interpreted = Harness::new(code);
    setup(&mut interpreted, CHECK_ITERATIONS, data);
    extra_setup(&mut interpreted);
    run_sliced(&mut interpreted);
    let mut compiled = Harness::new(code);
    if !compiled.enable_jit() {
        println!("bench {name} {} no-jit", backend());
        return;
    }
    setup(&mut compiled, CHECK_ITERATIONS, data);
    extra_setup(&mut compiled);
    run_sliced(&mut compiled);
    assert_eq!(
        compiled.cpu.gpr, interpreted.cpu.gpr,
        "{name}: JIT differs from the interpreter"
    );
    assert_eq!(
        (compiled.cpu.xmm, compiled.cpu.zmm_hi, compiled.cpu.mxcsr),
        (
            interpreted.cpu.xmm,
            interpreted.cpu.zmm_hi,
            interpreted.cpu.mxcsr
        ),
        "{name}: JIT vector state differs from the interpreter"
    );
    assert_eq!(
        compiled.cpu.icount, interpreted.cpu.icount,
        "{name}: retired counts differ"
    );

    let mut timed = Harness::new(code);
    timed.enable_jit();
    setup(&mut timed, iterations, data);
    extra_setup(&mut timed);
    let started = Instant::now();
    run_sliced(&mut timed);
    let elapsed = started.elapsed();
    let instructions = timed.cpu.icount;
    assert_eq!(
        timed.cpu.gpr[RCX],
        0,
        "{name}: stopped early\n{}",
        timed.cpu.dump_regs()
    );
    println!(
        "bench {name:<12} {:<8} {:>8.3} ns/iteration {:>7.3} ns/insn {instructions:>11} insns",
        backend(),
        elapsed.as_nanos() as f64 / iterations as f64,
        elapsed.as_nanos() as f64 / instructions as f64
    );
}

#[test]
#[ignore]
fn register_loop() {
    bench("register", REGISTER_LOOP, TIMED_ITERATIONS);
}

#[test]
#[ignore]
fn load_store_loop() {
    bench(
        "load-store",
        LOAD_STORE_LOOP,
        TIMED_ITERATIONS / LOAD_STORE_INNER,
    );
}

/// The time printed per iteration is that of a pass of `READ_INNER` reads.
#[test]
#[ignore]
fn read_loop() {
    // Enough reads for about 0.3 s: the loop is only a few host cycles.
    const READS_PER_TIMED_ITERATION: u64 = 20;
    bench(
        "read",
        READ_LOOP,
        TIMED_ITERATIONS * READS_PER_TIMED_ITERATION / READ_INNER,
    );
}

#[test]
#[ignore]
fn branchy_loop() {
    bench("branchy", BRANCHY_LOOP, TIMED_ITERATIONS);
}

#[test]
#[ignore]
fn if_else_loop() {
    bench("if-else", IF_ELSE_LOOP, TIMED_ITERATIONS);
}

#[test]
#[ignore]
fn call_ret_loop() {
    bench("call-ret", CALL_RET_LOOP, TIMED_ITERATIONS);
}

#[test]
#[ignore]
fn push_pop_loop() {
    bench("push-pop", PUSH_POP_LOOP, TIMED_ITERATIONS);
}

#[test]
#[ignore]
fn crc32_loop() {
    bench("crc32", CRC32_LOOP, TIMED_ITERATIONS);
}

#[test]
#[ignore]
fn insert_extract_loop() {
    bench_with_setup(
        "insert-extract",
        INSERT_EXTRACT_LOOP,
        TIMED_ITERATIONS,
        DATA,
        setup_floating_point,
    );
}

#[test]
#[ignore]
fn lock_narrow_loop() {
    bench("lock-narrow", LOCK_NARROW_LOOP, TIMED_ITERATIONS);
}

#[test]
#[ignore]
fn narrow_rotate_loop() {
    bench("rotate-narrow", NARROW_ROTATE_LOOP, TIMED_ITERATIONS);
}

#[test]
#[ignore]
fn popcnt_word_loop() {
    bench("popcnt-word", POPCNT_WORD_LOOP, TIMED_ITERATIONS);
}

#[test]
#[ignore]
fn rep_movs_loop() {
    bench("rep-movs", REP_MOVS_LOOP, TIMED_ITERATIONS / 4);
}

#[test]
#[ignore]
fn locked_ordered_loop() {
    bench_with_setup(
        "lock-ordered",
        LOCKED_ORDERED_LOOP,
        TIMED_ITERATIONS,
        DATA,
        |harness| {
            harness.cpu.ordered_memory = true;
            if let Some(jit) = harness.cpu.jit.as_mut() {
                jit.set_ordered_memory(true);
            }
        },
    );
}

#[test]
#[ignore]
fn rep_stos_page_loop() {
    bench("rep-stos-4k", REP_STOS_PAGE_LOOP, TIMED_ITERATIONS / 100);
}

#[test]
#[ignore]
fn rep_stos_crossing_loop() {
    bench(
        "rep-stos-cross",
        REP_STOS_CROSSING_LOOP,
        TIMED_ITERATIONS / 4,
    );
}

#[test]
#[ignore]
fn rep_movs_page_loop() {
    bench("rep-movs-4k", REP_MOVS_PAGE_LOOP, TIMED_ITERATIONS / 100);
}

#[test]
#[ignore]
fn far_call_loop() {
    bench("far-call", FAR_CALL_LOOP, TIMED_ITERATIONS);
}

/// `jmp 1f; <nops to the page's last two bytes>; 1: add rax, 1 (imm32, over the boundary);
/// dec rcx; jnz 1b; hlt`: a block that straddles a page on every iteration, which costs a trip
/// through the run loop where the chain stub does not enter it.
fn straddling_loop() -> Vec<u8> {
    const NOP: u8 = 0x90;
    const BYTES_BEFORE_THE_BOUNDARY: u64 = 2;
    let start = (CODE_BASE | (PAGE_BYTES - 1)) + 1 - BYTES_BEFORE_THE_BOUNDARY - CODE_BASE;
    let mut code = vec![0xe9];
    code.extend_from_slice(&((start - JMP_REL32_LENGTH) as u32).to_le_bytes());
    code.resize(start as usize, NOP);
    code.extend_from_slice(&[
        0x48, 0x05, 0x01, 0x00, 0x00, 0x00, 0x48, 0xff, 0xc9, 0x75, 0xf5, 0xf4,
    ]);
    code
}

#[test]
#[ignore]
fn straddling_instruction_loop() {
    bench("straddle", &straddling_loop(), TIMED_ITERATIONS);
}

#[test]
#[ignore]
fn far_jump_loop_bench() {
    bench("far-jump", &far_jump_loop(), TIMED_ITERATIONS);
}

#[test]
#[ignore]
fn indirect_loop() {
    bench("indirect", INDIRECT_LOOP, TIMED_ITERATIONS);
}

#[test]
#[ignore]
fn rep_stos_loop() {
    bench("rep-stos", REP_STOS_LOOP, TIMED_ITERATIONS / 4);
}

#[test]
#[ignore]
fn rep_stos_backward_loop() {
    bench(
        "rep-stos-back",
        REP_STOS_BACKWARD_LOOP,
        TIMED_ITERATIONS / 4,
    );
}

/// The indirect loop with its jump table on a page that shares the code page's soft-TLB slot.
#[test]
#[ignore]
fn aliased_indirect_loop() {
    bench_with_data("tlb-alias", INDIRECT_LOOP, TIMED_ITERATIONS, ALIAS_DATA);
}

#[test]
#[ignore]
fn avx2_strlen_loop() {
    bench(
        "avx2-strlen",
        AVX2_STRLEN_LOOP,
        TIMED_ITERATIONS / STRING_INNER,
    );
}

#[test]
#[ignore]
fn packed_fp_loop() {
    bench_with_setup(
        "packed-fp",
        PACKED_FP_LOOP,
        TIMED_ITERATIONS / 4,
        DATA,
        setup_floating_point,
    );
}

#[test]
#[ignore]
fn avx2_memcpy_loop() {
    bench(
        "avx2-memcpy",
        AVX2_MEMCPY_LOOP,
        TIMED_ITERATIONS / STRING_INNER,
    );
}

#[test]
#[ignore]
fn min_max_loop() {
    bench_with_setup(
        "min-max",
        MIN_MAX_LOOP,
        TIMED_ITERATIONS / 4,
        DATA,
        setup_floating_point,
    );
}

#[test]
#[ignore]
fn evex_strlen_loop() {
    bench(
        "evex-strlen",
        EVEX_STRLEN_LOOP,
        TIMED_ITERATIONS / STRING_INNER,
    );
}

#[test]
#[ignore]
fn sqrt_div_loop() {
    bench_with_setup(
        "sqrt-div",
        SQRT_DIV_LOOP,
        TIMED_ITERATIONS / 8,
        DATA,
        setup_floating_point,
    );
}

#[test]
#[ignore]
fn evex_memchr_loop() {
    bench(
        "evex-memchr",
        EVEX_MEMCHR_LOOP,
        TIMED_ITERATIONS / STRING_INNER,
    );
}

#[test]
#[ignore]
fn convert_loop() {
    bench_with_setup(
        "convert",
        CONVERT_LOOP,
        TIMED_ITERATIONS / 4,
        DATA,
        setup_floating_point,
    );
}

#[test]
#[ignore]
fn fma_loop() {
    bench_with_setup(
        "fma",
        FMA_LOOP,
        TIMED_ITERATIONS / 8,
        DATA,
        setup_floating_point,
    );
}

/// One AES-128-shaped block per iteration, then a GHASH-shaped carry-less multiply:
/// 1: pxor xmm0, xmm1; aesenc xmm0, xmm2..xmm5; aesenclast xmm0, xmm6;
/// pclmulqdq xmm7, xmm0, 0x11; pxor xmm7, xmm0; dec rcx; jnz 1b; hlt
#[test]
#[ignore]
fn aes_loop() {
    const AES_LOOP: &[u8] = &[
        0x66, 0x0f, 0xef, 0xc1, 0x66, 0x0f, 0x38, 0xdc, 0xc2, 0x66, 0x0f, 0x38, 0xdc, 0xc3, 0x66,
        0x0f, 0x38, 0xdc, 0xc4, 0x66, 0x0f, 0x38, 0xdc, 0xc5, 0x66, 0x0f, 0x38, 0xdd, 0xc6, 0x66,
        0x0f, 0x3a, 0x44, 0xf8, 0x11, 0x66, 0x0f, 0xef, 0xf8, 0x48, 0xff, 0xc9, 0x75, 0xd4, 0xf4,
    ];
    bench_with_setup("aes", AES_LOOP, TIMED_ITERATIONS / 4, DATA, |harness| {
        harness.cpu.cr4 |= CR4_OSFXSR;
        for (register, value) in harness.cpu.xmm.iter_mut().enumerate() {
            *value = (register as u128 + 1).wrapping_mul(0x9e37_79b9_7f4a_7c15_f39c_c060_5ced_c835);
        }
    });
}

/// Four SHA-256 rounds as OpenSSL's SHA-NI code writes them, schedule work between the halves:
/// 1: movdqa xmm0, [rsi]; paddd xmm0, xmm3; sha256rnds2 xmm2, xmm1; pshufd xmm0, xmm0, 0x0e;
/// movdqa xmm7, xmm6; palignr xmm7, xmm5, 4; nop; paddd xmm4, xmm7; sha256msg1 xmm3, xmm4;
/// sha256rnds2 xmm1, xmm2; dec rcx; jnz 1b; hlt
#[test]
#[ignore]
fn sha256_loop() {
    const SHA256_LOOP: &[u8] = &[
        0x66, 0x0f, 0x6f, 0x06, 0x66, 0x0f, 0xfe, 0xc3, 0x0f, 0x38, 0xcb, 0xd1, 0x66, 0x0f, 0x70,
        0xc0, 0x0e, 0x66, 0x0f, 0x6f, 0xfe, 0x66, 0x0f, 0x3a, 0x0f, 0xfd, 0x04, 0x90, 0x66, 0x0f,
        0xfe, 0xe7, 0x0f, 0x38, 0xcc, 0xdc, 0x0f, 0x38, 0xcb, 0xca, 0x48, 0xff, 0xc9, 0x75, 0xd3,
        0xf4,
    ];
    bench_with_setup("sha256", SHA256_LOOP, TIMED_ITERATIONS, DATA, |harness| {
        harness.cpu.cr4 |= CR4_OSFXSR;
        for (register, value) in harness.cpu.xmm.iter_mut().enumerate() {
            *value = (register as u128 + 1).wrapping_mul(0x9e37_79b9_7f4a_7c15_f39c_c060_5ced_c835);
        }
    });
}

/// `setup_floating_point` with the MXCSR of a process whose arithmetic has been inexact.
fn setup_scalar_doubles(harness: &mut Harness, values: [f64; 8]) {
    setup_floating_point(harness);
    harness.cpu.mxcsr |= MXCSR_PRECISION_FLAG;
    for (register, value) in values.into_iter().enumerate() {
        harness.cpu.xmm[register] = value.to_bits() as u128;
    }
}

/// GCC's inner loop of a Mandelbrot set, at a point inside the set:
/// 1: movapd xmm2, xmm3; addsd xmm2, xmm2; subsd xmm1, xmm4; mulsd xmm0, xmm2; movapd xmm3, xmm1;
/// addsd xmm3, xmm5; movapd xmm1, xmm3; addsd xmm0, xmm6; mulsd xmm1, xmm3; movapd xmm4, xmm0;
/// mulsd xmm4, xmm0; movapd xmm2, xmm1; addsd xmm2, xmm4; comisd xmm7, xmm2; jbe 2f; dec rcx;
/// jnz 1b; 2: hlt
#[test]
#[ignore]
fn mandelbrot_loop() {
    const MANDELBROT_LOOP: &[u8] = &[
        0x66, 0x0f, 0x28, 0xd3, 0xf2, 0x0f, 0x58, 0xd2, 0xf2, 0x0f, 0x5c, 0xcc, 0xf2, 0x0f, 0x59,
        0xc2, 0x66, 0x0f, 0x28, 0xd9, 0xf2, 0x0f, 0x58, 0xdd, 0x66, 0x0f, 0x28, 0xcb, 0xf2, 0x0f,
        0x58, 0xc6, 0xf2, 0x0f, 0x59, 0xcb, 0x66, 0x0f, 0x28, 0xe0, 0xf2, 0x0f, 0x59, 0xe0, 0x66,
        0x0f, 0x28, 0xd1, 0xf2, 0x0f, 0x58, 0xd4, 0x66, 0x0f, 0x2f, 0xfa, 0x76, 0x05, 0x48, 0xff,
        0xc9, 0x75, 0xc1, 0xf4,
    ];
    bench_with_setup(
        "mandelbrot",
        MANDELBROT_LOOP,
        TIMED_ITERATIONS,
        DATA,
        |harness| {
            setup_scalar_doubles(harness, [0.1, 0.1, 0.0, 0.1, 0.1, -0.1, 0.1, 4.0]);
        },
    );
}

/// The shape of an n-body step: scalar doubles from and to memory around a square root and a
/// division. 1: movsd xmm3, [rsi]; subsd xmm3, [rsi+8]; movapd xmm4, xmm3; mulsd xmm4, xmm3;
/// addsd xmm4, xmm7; sqrtsd xmm5, xmm4; divsd xmm3, xmm5; addsd xmm3, [rsi+16];
/// movsd [rsi+24], xmm3; dec rcx; jnz 1b; hlt
#[test]
#[ignore]
fn scalar_memory_loop() {
    const SCALAR_MEMORY_LOOP: &[u8] = &[
        0xf2, 0x0f, 0x10, 0x1e, 0xf2, 0x0f, 0x5c, 0x5e, 0x08, 0x66, 0x0f, 0x28, 0xe3, 0xf2, 0x0f,
        0x59, 0xe3, 0xf2, 0x0f, 0x58, 0xe7, 0xf2, 0x0f, 0x51, 0xec, 0xf2, 0x0f, 0x5e, 0xdd, 0xf2,
        0x0f, 0x58, 0x5e, 0x10, 0xf2, 0x0f, 0x11, 0x5e, 0x18, 0x48, 0xff, 0xc9, 0x75, 0xd4, 0xf4,
    ];
    bench_with_setup(
        "fp-memory",
        SCALAR_MEMORY_LOOP,
        TIMED_ITERATIONS,
        DATA,
        |harness| {
            setup_scalar_doubles(harness, [1.1; 8]);
            for (index, value) in [1.3f64, 0.7, 2.9, 0.0].into_iter().enumerate() {
                harness.write_u64(DATA + 8 * index as u64, value.to_bits());
            }
        },
    );
}

/// Whole numbers in doubles (awk, JavaScript), which never set the precision flag:
/// 1: addsd xmm0, [rsi]; movapd xmm1, xmm0; mulsd xmm1, xmm2; cvttsd2si eax, xmm1; dec rcx;
/// jnz 1b; hlt
#[test]
#[ignore]
fn exact_doubles_loop() {
    const EXACT_DOUBLES_LOOP: &[u8] = &[
        0xf2, 0x0f, 0x58, 0x06, 0x66, 0x0f, 0x28, 0xc8, 0xf2, 0x0f, 0x59, 0xca, 0xf2, 0x0f, 0x2c,
        0xc1, 0x48, 0xff, 0xc9, 0x75, 0xeb, 0xf4,
    ];
    bench_with_setup(
        "fp-exact",
        EXACT_DOUBLES_LOOP,
        TIMED_ITERATIONS,
        DATA,
        |harness| {
            setup_scalar_doubles(harness, [1.0, 0.0, 2.0, 0.0, 0.0, 0.0, 0.0, 0.0]);
            harness.cpu.mxcsr &= !MXCSR_PRECISION_FLAG;
            harness.write_u64(DATA, 1.0f64.to_bits());
        },
    );
}

/// long double arithmetic as musl's number conversions do it: 1: fild qword ptr [rsi];
/// fld qword ptr [rsi+8]; faddp; fstp tbyte ptr [rsi+16]; dec rcx; jnz 1b; hlt
#[test]
#[ignore]
fn x87_loop() {
    const X87_LOOP: &[u8] = &[
        0xdf, 0x2e, 0xdd, 0x46, 0x08, 0xde, 0xc1, 0xdb, 0x7e, 0x10, 0x48, 0xff, 0xc9, 0x75, 0xf1,
        0xf4,
    ];
    bench_with_setup("x87", X87_LOOP, TIMED_ITERATIONS, DATA, |harness| {
        harness.write_u64(DATA, 1234);
        harness.write_u64(DATA + 8, 0.1f64.to_bits());
    });
}

/// General registers through vectors: 1: movq xmm1, rcx; paddq xmm0, xmm1; movq xmm2, xmm0;
/// movd eax, xmm2; movd xmm3, eax; pxor xmm0, xmm3; dec rcx; jnz 1b; hlt
#[test]
#[ignore]
fn general_vector_moves() {
    const GENERAL_VECTOR_MOVES: &[u8] = &[
        0x66, 0x48, 0x0f, 0x6e, 0xc9, 0x66, 0x0f, 0xd4, 0xc1, 0xf3, 0x0f, 0x7e, 0xd0, 0x66, 0x0f,
        0x7e, 0xd0, 0x66, 0x0f, 0x6e, 0xd8, 0x66, 0x0f, 0xef, 0xc3, 0x48, 0xff, 0xc9, 0x75, 0xe2,
        0xf4,
    ];
    bench_with_setup(
        "movd",
        GENERAL_VECTOR_MOVES,
        TIMED_ITERATIONS,
        DATA,
        setup_floating_point,
    );
}
