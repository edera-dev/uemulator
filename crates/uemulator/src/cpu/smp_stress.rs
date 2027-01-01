//! Several vCPUs on host threads that change page tables, code, floating-point modes and the
//! dirty log under each other while the JIT has all it keeps in registers and caches in use:
//! held translations, stack runs, vector loops, return rings, displaced TLB entries.
//!
//! Each test runs for a fraction of a second; `UEMULATOR_STRESS_SECONDS` repeats it for longer.
//!
//! Each has been seen to fail without what it is there for. Try that again after changing one:
//! the flushes of a slot's data, displaced and exec entry and of the return rings
//! (`Cpu::invlpg`), `Gen::zero_translations`, the validity bytes and unlinking
//! (`Jit::invalidate_page`), `Cpu::with_generated_code_unused` and what it asks of the others,
//! the block exit INVLPGB asks for (`Cpu::apply_shootdown`), `Cpu::revoke_all_write_tags`.

use super::smp_litmus::stress;
use super::smp_tests::{assert_thread_shutdown, place, program, start_in_long_mode};
use super::test_support::{
    Gate, KERNEL_CS, KERNEL_DS, PTE_P, PTE_PRESENT_WRITABLE_USER, PTE_U, PageTables,
};
use super::*;
use crate::testkit::{
    CODE_BASE, HARNESS_RAM_BYTES, RBP, RBX, RSI, ThreadRun, fewer_rounds, run_threads_with,
};

const R8: usize = 8;
const R9: usize = 9;
const R10: usize = 10;
const R12: usize = 12;
const R13: usize = 13;
const R14: usize = 14;
const R15: usize = 15;
const PAGE: u64 = 0x1000;

// What the guest code below has as numbers.
/// The quadword at 0x60_0000 is twice the number of page-table changes made, and one more while
/// the next is under way. This is its value that ends the run, and the number of changes until then.
const LAST_SEQUENCE: u64 = 0x60_0080;
const CHANGES: u64 = 0x60_0088;
/// How many vCPUs answer an IPI.
const WORKERS: u64 = 0x60_0090;
/// How often the bootstrap processor found a store in a page nobody may store to, with the last
/// change and address.
const LATE_STORES: u64 = 0x60_00c0;
/// Where the leaf entries of the three pages are.
const ENTRIES: u64 = 0x60_0100;
const VERSION: u64 = 0x60_0300;
const LAST_VERSION: u64 = 0x60_0308;
const HANDLER_MXCSR: u64 = 0x60_0310;
/// Per worker: rounds checked, rounds that failed, and notes about the last of those.
const NOTES: u64 = 0x60_1000;
const NOTES_BYTES: u64 = 0x100;
/// Four states of the page tables, `STATE_BYTES` each: the entries of the three pages, then the
/// physical pages nobody may store to in it, then 0.
const STATES: u64 = 0x60_2000;
const STATE_BYTES: u64 = 64;
/// A byte of rights per state (`TRYING`).
const ALLOWED: u64 = 0x60_2800;
const IPI_CODE: u64 = 0x60_4000;
const FAULT_CODE: u64 = 0x60_5000;
const STOP_CODE: u64 = 0x60_6000;
const REBORN_CODE: u64 = 0x60_7000;
const WORKER_CODE: u64 = 0x60_8000;
const JUMPED_TO_CODE: u64 = 0x60_9000;
const RETURN_CODE: u64 = 0x60_a000;
const JUMPING_CODE: u64 = 0x60_a100;
const SUM_CODE: u64 = 0x60_b000;
const IDT: u64 = 0x60_c000;
const GDT: u64 = 0x60_d000;
const TASKS: u64 = 0x60_e000;
const TASK_BYTES: u64 = 0x100;
const KERNEL_STACKS: u64 = 0x61_0000;
const USER_STACKS: u64 = 0x61_8000;
const FRAMES: u64 = 0x62_0000;
/// Three virtual pages: two for data that share a TLB slot (`tlb_slot`), and one for code, whose
/// exec entry would not outlive the next access to them if it shared it too.
const PAGES: [u64; 3] = [0x2000_0000_5000, 0x2000_0100_5000, 0x2000_0200_6000];
/// The half of a data page that is stored to, and what is there while nobody may.
const STORED_HALF: u64 = 0x800;
const NOTHING_STORED: u64 = 0x5a5a_5a5a_5a5a_5a5a;
const IPI_VECTOR: u64 = 0x40;
const INVALID_OPCODE: u64 = 6;
const PAGE_FAULT: u64 = 14;

// The local APIC on in x2APIC mode, then waits for the other vCPUs to have come as far: an IPI
// to an APIC that is still off is lost.
// mov ecx, 0x1b; mov eax, 0xfee00d00; xor edx, edx; wrmsr; mov ecx, 0x80f; mov eax, 0x1ff; xor
// edx, edx; wrmsr; lock inc qword ptr [0x6000e0]; 1: pause; mov rax, [0x600090]; cmp [0x6000e0],
// rax; jbe 1b
const APIC_ON: &[u8] = &[
    0xb9, 0x1b, 0x00, 0x00, 0x00, 0xb8, 0x00, 0x0d, 0xe0, 0xfe, 0x31, 0xd2, 0x0f, 0x30, 0xb9, 0x0f,
    0x08, 0x00, 0x00, 0xb8, 0xff, 0x01, 0x00, 0x00, 0x31, 0xd2, 0x0f, 0x30, 0xf0, 0x48, 0xff, 0x04,
    0x25, 0xe0, 0x00, 0x60, 0x00, 0xf3, 0x90, 0x48, 0x8b, 0x04, 0x25, 0x90, 0x00, 0x60, 0x00, 0x48,
    0x39, 0x04, 0x25, 0xe0, 0x00, 0x60, 0x00, 0x76, 0xec,
];
// Goes on at CPL 3 at rbp, on the stack r12.
// push 0x2b; push r12; push 0x202; push 0x23; push rbp; iretq
const TO_USER: &[u8] = &[
    0x6a, 0x2b, 0x41, 0x54, 0x68, 0x02, 0x02, 0x00, 0x00, 0x6a, 0x23, 0x55, 0x48, 0xcf,
];
// The IPI handler: drops the three pages from the TLB, says so.
// push rax; push rcx; push rdx; movabs rax, 0x200000005000; invlpg [rax]; add rax, 0x1000000;
// invlpg [rax]; add rax, 0x1001000; invlpg [rax]; lock inc qword ptr [0x600040]; mov ecx, 0x80b;
// xor eax, eax; xor edx, edx; wrmsr; pop rdx; pop rcx; pop rax; iretq
const SHOOTDOWN_HANDLER: &[u8] = &[
    0x50, 0x51, 0x52, 0x48, 0xb8, 0x00, 0x50, 0x00, 0x00, 0x00, 0x20, 0x00, 0x00, 0x0f, 0x01, 0x38,
    0x48, 0x05, 0x00, 0x00, 0x00, 0x01, 0x0f, 0x01, 0x38, 0x48, 0x05, 0x00, 0x10, 0x00, 0x01, 0x0f,
    0x01, 0x38, 0xf0, 0x48, 0xff, 0x04, 0x25, 0x40, 0x00, 0x60, 0x00, 0xb9, 0x0b, 0x08, 0x00, 0x00,
    0x31, 0xc0, 0x31, 0xd2, 0x0f, 0x30, 0x5a, 0x59, 0x58, 0x48, 0xcf,
];
// The page fault handler: notes it in r10 and goes on at r15.
// add rsp, 8; mov [rsp], r15; mov r10d, 1; iretq
const RECOVER: &[u8] = &[
    0x48, 0x83, 0xc4, 0x08, 0x4c, 0x89, 0x3c, 0x24, 0x41, 0xba, 0x01, 0x00, 0x00, 0x00, 0x48, 0xcf,
];
// cli; hlt
const STOP: &[u8] = &[0xfa, 0xf4];
// mov r12d, 1; lea r13, [0x602000]; mov rbp, r13
const CHANGE_FIRST: &[u8] = &[
    0x41, 0xbc, 0x01, 0x00, 0x00, 0x00, 0x4c, 0x8d, 0x2c, 0x25, 0x00, 0x20, 0x60, 0x00, 0x4c, 0x89,
    0xed,
];
// The bootstrap processor changes the page tables r12 = 1, 2.. times: lets the others run,
// looks whether anything was stored where nobody has a right to, says that the change is under
// way (an odd `SEQUENCE`), makes state r12 & 3 of `STATES` the page tables', has the others drop
// their translations, marks what they lost the right to store in, and says that it is done.
// imul ecx, r12d, 37; and ecx, 0x1ff; add ecx, 100; 2: pause; dec ecx; jnz 2b; mov rbx,
// 0x5a5a5a5a5a5a5a5a; mov rax, rbx; lea rdx, [rbp + 24]; 3: mov rdi, [rdx]; test rdi, rdi; jz
// 4f; add rdi, 0x800; mov ecx, 0x100; repe scasq; je 5f; lock inc qword ptr [0x6000c0]; mov
// [0x6000c8], r12; mov [0x6000d0], rdi; 5: add rdx, 8; jmp 3b; 4: lea rax, [r12 + r12 - 1]; mov
// [0x600000], rax; mov ebp, r12d; and ebp, 3; shl ebp, 6; add rbp, r13; mov rcx, [0x600100]; mov
// rax, [rbp]; mov [rcx], rax; mov rcx, [0x600108]; mov rax, [rbp + 8]; mov [rcx], rax; mov rcx,
// [0x600110]; mov rax, [rbp + 16]; mov [rcx], rax
const CHANGE: &[u8] = &[
    0x41, 0x6b, 0xcc, 0x25, 0x81, 0xe1, 0xff, 0x01, 0x00, 0x00, 0x83, 0xc1, 0x64, 0xf3, 0x90, 0xff,
    0xc9, 0x75, 0xfa, 0x48, 0xbb, 0x5a, 0x5a, 0x5a, 0x5a, 0x5a, 0x5a, 0x5a, 0x5a, 0x48, 0x89, 0xd8,
    0x48, 0x8d, 0x55, 0x18, 0x48, 0x8b, 0x3a, 0x48, 0x85, 0xff, 0x74, 0x30, 0x48, 0x81, 0xc7, 0x00,
    0x08, 0x00, 0x00, 0xb9, 0x00, 0x01, 0x00, 0x00, 0xf3, 0x48, 0xaf, 0x74, 0x19, 0xf0, 0x48, 0xff,
    0x04, 0x25, 0xc0, 0x00, 0x60, 0x00, 0x4c, 0x89, 0x24, 0x25, 0xc8, 0x00, 0x60, 0x00, 0x48, 0x89,
    0x3c, 0x25, 0xd0, 0x00, 0x60, 0x00, 0x48, 0x83, 0xc2, 0x08, 0xeb, 0xc8, 0x4b, 0x8d, 0x44, 0x24,
    0xff, 0x48, 0x89, 0x04, 0x25, 0x00, 0x00, 0x60, 0x00, 0x44, 0x89, 0xe5, 0x83, 0xe5, 0x03, 0xc1,
    0xe5, 0x06, 0x4c, 0x01, 0xed, 0x48, 0x8b, 0x0c, 0x25, 0x00, 0x01, 0x60, 0x00, 0x48, 0x8b, 0x45,
    0x00, 0x48, 0x89, 0x01, 0x48, 0x8b, 0x0c, 0x25, 0x08, 0x01, 0x60, 0x00, 0x48, 0x8b, 0x45, 0x08,
    0x48, 0x89, 0x01, 0x48, 0x8b, 0x0c, 0x25, 0x10, 0x01, 0x60, 0x00, 0x48, 0x8b, 0x45, 0x10, 0x48,
    0x89, 0x01,
];
// Both ways of telling the others, padded to the same length.
// mov ecx, 0x830; mov edx, 0; mov eax, 0xc0040; wrmsr; mov rax, r12; imul rax, [0x600090]; 1:
// pause; cmp [0x600040], rax; jb 1b
const FLUSH_BY_IPI: &[u8] = &[
    0xb9, 0x30, 0x08, 0x00, 0x00, 0xba, 0x00, 0x00, 0x00, 0x00, 0xb8, 0x40, 0x00, 0x0c, 0x00, 0x0f,
    0x30, 0x4c, 0x89, 0xe0, 0x48, 0x0f, 0xaf, 0x04, 0x25, 0x90, 0x00, 0x60, 0x00, 0xf3, 0x90, 0x48,
    0x39, 0x04, 0x25, 0x40, 0x00, 0x60, 0x00, 0x72, 0xf4,
];
// movabs rax, 0x200000005009; xor ecx, ecx; xor edx, edx; invlpgb; add rax, 0x1000000; invlpgb;
// add rax, 0x1001000; invlpgb; tlbsync
const FLUSH_BY_INVLPGB: &[u8] = &[
    0x48, 0xb8, 0x09, 0x50, 0x00, 0x00, 0x00, 0x20, 0x00, 0x00, 0x31, 0xc9, 0x31, 0xd2, 0x0f, 0x01,
    0xfe, 0x48, 0x05, 0x00, 0x00, 0x00, 0x01, 0x0f, 0x01, 0xfe, 0x48, 0x05, 0x00, 0x10, 0x00, 0x01,
    0x0f, 0x01, 0xfe, 0x0f, 0x01, 0xff,
];
// mov rax, rbx; lea rdx, [rbp + 24]; 3: mov rdi, [rdx]; test rdi, rdi; jz 4f; add rdi, 0x800;
// mov ecx, 0x100; rep stosq; add rdx, 8; jmp 3b; 4: lea rax, [r12 + r12]; mov [0x600000], rax;
// inc r12; cmp r12, [0x600088]
const CHANGED: &[u8] = &[
    0x48, 0x89, 0xd8, 0x48, 0x8d, 0x55, 0x18, 0x48, 0x8b, 0x3a, 0x48, 0x85, 0xff, 0x74, 0x15, 0x48,
    0x81, 0xc7, 0x00, 0x08, 0x00, 0x00, 0xb9, 0x00, 0x01, 0x00, 0x00, 0xf3, 0x48, 0xab, 0x48, 0x83,
    0xc2, 0x08, 0xeb, 0xe3, 0x4b, 0x8d, 0x04, 0x24, 0x48, 0x89, 0x04, 0x25, 0x00, 0x00, 0x60, 0x00,
    0x49, 0xff, 0xc4, 0x4c, 0x3b, 0x24, 0x25, 0x88, 0x00, 0x60, 0x00,
];
// A worker of `REMAP`: reads and stores through the two pages of one TLB slot (rbx, rsi) in every
// way there is, calls into the third (r15), and if nothing changed meanwhile everything it read
// must be from the pages `SEQUENCE` stands for. r13 is its own part of the pages, r14 its notes.
// 9: mov r8, [0x600000]; cmp r8, [0x600080]; je 7f; test r8b, 1; jnz 9b; mov r9d, r8d; shr r9d,
// 1; and r9d, 1; inc r9d; mov r10d, r8d; shr r10d, 2; and r10d, 1; inc r10d; movq xmm6, r9;
// punpcklqdq xmm6, xmm6; movq xmm7, r10; punpcklqdq xmm7, xmm7; pxor xmm5, xmm5; xor r11d, r11d;
// mov ecx, 4; 1: mov rax, [rbx]; xor rax, r9; or r11, rax; mov rax, [rsi + 8]; xor rax, r10; or
// r11, rax; mov rax, [rbx + 16]; xor rax, r9; or r11, rax; mov rax, [rsi + 24]; xor rax, r10; or
// r11, rax; mov [rbx + r13], r8; mov [rsi + r13], r8; mov [rbx + r13 + 8], r8; mov [rsi + r13 +
// 8], r8; mov rax, [rbx + r13 + 8]; xor rax, r8; or r11, rax; mov rax, [rsi + r13]; xor rax, r8;
// or r11, rax; dec ecx; jnz 1b; mov ecx, 4; 2: movdqu xmm0, [rbx + 0x20]; movdqu xmm1, [rsi +
// 0x30]; pxor xmm0, xmm6; pxor xmm1, xmm7; por xmm5, xmm0; por xmm5, xmm1; movdqu [rbx + r13 +
// 0x20], xmm6; movdqu xmm2, [rbx + r13 + 0x20]; pxor xmm2, xmm6; por xmm5, xmm2; dec ecx; jnz
// 2b; movq rax, xmm5; or r11, rax; psrldq xmm5, 8; movq rax, xmm5; or r11, rax; mov rax, [rbx +
// 0x40]; xor rax, r9; or r11, rax; mov [rsi + r13 + 0x40], r8; lock inc dword ptr [r14 + 0x3e];
// mov rax, [rbx + 0x48]; xor rax, r9; or r11, rax; mov [rsi + r13 + 0x48], r8; lock inc dword
// ptr [r14 + 0x3e]; mov rax, [rbx + 0x50]; xor rax, r9; or r11, rax; mov [rsi + r13 + 0x50], r8;
// lea rsp, [rbx + 0x40]; pop rax; pop rdx; pop rcx; pop rdi; mov rsp, r12; xor rax, r9; xor rdx,
// r9; xor rcx, r9; xor rdi, r9; or r11, rax; or r11, rdx; or r11, rcx; or r11, rdi; lea rsp,
// [rsi + r13 + 0x80]; push r8; push r8; push r8; push r8; pop rax; pop rdx; pop rcx; pop rdi;
// mov rsp, r12; xor rax, r8; xor rdx, r8; xor rcx, r8; xor rdi, r8; or r11, rax; or r11, rdx; or
// r11, rcx; or r11, rdi; call r15; xor rax, r9; or r11, rax; mov eax, edx; xor rdx, r9; or r11,
// rdx; mov ecx, edi; shr ecx, 1; and ecx, 1; inc ecx; cmp eax, ecx; je 3f; test dil, 1; jnz 3f;
// cmp rdi, [0x600080]; je 3f; cmp rdi, [0x600000]; jne 3f; inc qword ptr [r14 + 8]; mov [r14 +
// 16], rdi; mov [r14 + 24], rax; 3: mov rax, [0x600000]; cmp rax, r8; jne 9b; inc qword ptr
// [r14]; test r11, r11; jz 9b; inc qword ptr [r14 + 8]; mov [r14 + 16], r8; mov [r14 + 24], r11;
// jmp 9b; 7: ud2
const REMAPPED: &[u8] = &[
    0x4c, 0x8b, 0x04, 0x25, 0x00, 0x00, 0x60, 0x00, 0x4c, 0x3b, 0x04, 0x25, 0x80, 0x00, 0x60, 0x00,
    0x0f, 0x84, 0xda, 0x01, 0x00, 0x00, 0x41, 0xf6, 0xc0, 0x01, 0x75, 0xe4, 0x45, 0x89, 0xc1, 0x41,
    0xd1, 0xe9, 0x41, 0x83, 0xe1, 0x01, 0x41, 0xff, 0xc1, 0x45, 0x89, 0xc2, 0x41, 0xc1, 0xea, 0x02,
    0x41, 0x83, 0xe2, 0x01, 0x41, 0xff, 0xc2, 0x66, 0x49, 0x0f, 0x6e, 0xf1, 0x66, 0x0f, 0x6c, 0xf6,
    0x66, 0x49, 0x0f, 0x6e, 0xfa, 0x66, 0x0f, 0x6c, 0xff, 0x66, 0x0f, 0xef, 0xed, 0x45, 0x31, 0xdb,
    0xb9, 0x04, 0x00, 0x00, 0x00, 0x48, 0x8b, 0x03, 0x4c, 0x31, 0xc8, 0x49, 0x09, 0xc3, 0x48, 0x8b,
    0x46, 0x08, 0x4c, 0x31, 0xd0, 0x49, 0x09, 0xc3, 0x48, 0x8b, 0x43, 0x10, 0x4c, 0x31, 0xc8, 0x49,
    0x09, 0xc3, 0x48, 0x8b, 0x46, 0x18, 0x4c, 0x31, 0xd0, 0x49, 0x09, 0xc3, 0x4e, 0x89, 0x04, 0x2b,
    0x4e, 0x89, 0x04, 0x2e, 0x4e, 0x89, 0x44, 0x2b, 0x08, 0x4e, 0x89, 0x44, 0x2e, 0x08, 0x4a, 0x8b,
    0x44, 0x2b, 0x08, 0x4c, 0x31, 0xc0, 0x49, 0x09, 0xc3, 0x4a, 0x8b, 0x04, 0x2e, 0x4c, 0x31, 0xc0,
    0x49, 0x09, 0xc3, 0xff, 0xc9, 0x75, 0xae, 0xb9, 0x04, 0x00, 0x00, 0x00, 0xf3, 0x0f, 0x6f, 0x43,
    0x20, 0xf3, 0x0f, 0x6f, 0x4e, 0x30, 0x66, 0x0f, 0xef, 0xc6, 0x66, 0x0f, 0xef, 0xcf, 0x66, 0x0f,
    0xeb, 0xe8, 0x66, 0x0f, 0xeb, 0xe9, 0xf3, 0x42, 0x0f, 0x7f, 0x74, 0x2b, 0x20, 0xf3, 0x42, 0x0f,
    0x6f, 0x54, 0x2b, 0x20, 0x66, 0x0f, 0xef, 0xd6, 0x66, 0x0f, 0xeb, 0xea, 0xff, 0xc9, 0x75, 0xcc,
    0x66, 0x48, 0x0f, 0x7e, 0xe8, 0x49, 0x09, 0xc3, 0x66, 0x0f, 0x73, 0xdd, 0x08, 0x66, 0x48, 0x0f,
    0x7e, 0xe8, 0x49, 0x09, 0xc3, 0x48, 0x8b, 0x43, 0x40, 0x4c, 0x31, 0xc8, 0x49, 0x09, 0xc3, 0x4e,
    0x89, 0x44, 0x2e, 0x40, 0xf0, 0x41, 0xff, 0x46, 0x3e, 0x48, 0x8b, 0x43, 0x48, 0x4c, 0x31, 0xc8,
    0x49, 0x09, 0xc3, 0x4e, 0x89, 0x44, 0x2e, 0x48, 0xf0, 0x41, 0xff, 0x46, 0x3e, 0x48, 0x8b, 0x43,
    0x50, 0x4c, 0x31, 0xc8, 0x49, 0x09, 0xc3, 0x4e, 0x89, 0x44, 0x2e, 0x50, 0x48, 0x8d, 0x63, 0x40,
    0x58, 0x5a, 0x59, 0x5f, 0x4c, 0x89, 0xe4, 0x4c, 0x31, 0xc8, 0x4c, 0x31, 0xca, 0x4c, 0x31, 0xc9,
    0x4c, 0x31, 0xcf, 0x49, 0x09, 0xc3, 0x49, 0x09, 0xd3, 0x49, 0x09, 0xcb, 0x49, 0x09, 0xfb, 0x4a,
    0x8d, 0xa4, 0x2e, 0x80, 0x00, 0x00, 0x00, 0x41, 0x50, 0x41, 0x50, 0x41, 0x50, 0x41, 0x50, 0x58,
    0x5a, 0x59, 0x5f, 0x4c, 0x89, 0xe4, 0x4c, 0x31, 0xc0, 0x4c, 0x31, 0xc2, 0x4c, 0x31, 0xc1, 0x4c,
    0x31, 0xc7, 0x49, 0x09, 0xc3, 0x49, 0x09, 0xd3, 0x49, 0x09, 0xcb, 0x49, 0x09, 0xfb, 0x41, 0xff,
    0xd7, 0x4c, 0x31, 0xc8, 0x49, 0x09, 0xc3, 0x89, 0xd0, 0x4c, 0x31, 0xca, 0x49, 0x09, 0xd3, 0x89,
    0xf9, 0xd1, 0xe9, 0x83, 0xe1, 0x01, 0xff, 0xc1, 0x39, 0xc8, 0x74, 0x26, 0x40, 0xf6, 0xc7, 0x01,
    0x75, 0x20, 0x48, 0x3b, 0x3c, 0x25, 0x80, 0x00, 0x60, 0x00, 0x74, 0x16, 0x48, 0x3b, 0x3c, 0x25,
    0x00, 0x00, 0x60, 0x00, 0x75, 0x0c, 0x49, 0xff, 0x46, 0x08, 0x49, 0x89, 0x7e, 0x10, 0x49, 0x89,
    0x46, 0x18, 0x48, 0x8b, 0x04, 0x25, 0x00, 0x00, 0x60, 0x00, 0x4c, 0x39, 0xc0, 0x0f, 0x85, 0x2d,
    0xfe, 0xff, 0xff, 0x49, 0xff, 0x06, 0x4d, 0x85, 0xdb, 0x0f, 0x84, 0x21, 0xfe, 0xff, 0xff, 0x49,
    0xff, 0x46, 0x08, 0x4d, 0x89, 0x46, 0x10, 0x4d, 0x89, 0x5e, 0x18, 0xe9, 0x10, 0xfe, 0xff, 0xff,
    0x0f, 0x0b,
];
// In the third page; the immediates are the page's own.
// mov eax, 0x11111111; mov ecx, 0x60a000; call rcx; mov edx, 0x11111111; ret
const CALLED: &[u8] = &[
    0xb8, 0x11, 0x11, 0x11, 0x11, 0xb9, 0x00, 0xa0, 0x60, 0x00, 0xff, 0xd1, 0xba, 0x11, 0x11, 0x11,
    0x11, 0xc3,
];
// Called from there, long enough for a flush to come: `SEQUENCE` just before it returns goes to
// rdi, and code from before that must not be what it returns to.
// mov edi, 20; 1: dec edi; jnz 1b; mov rdi, [0x600000]; ret
const RETURN: &[u8] = &[
    0xbf, 0x14, 0x00, 0x00, 0x00, 0xff, 0xcf, 0x75, 0xfc, 0x48, 0x8b, 0x3c, 0x25, 0x00, 0x00, 0x60,
    0x00, 0xc3,
];
// Jumps to `JUMPED_TO_CODE` from a page nobody writes to, so that it stays linked.
// 0: mov r8d, [0x600300]; .byte 0xe9; .long 0x609000 - 0x60a100 - (1f - 0b); 1:
const JUMPING: &[u8] = &[
    0x44, 0x8b, 0x04, 0x25, 0x00, 0x03, 0x60, 0x00, 0xe9, 0xf3, 0xee, 0xff, 0xff,
];
// A worker of `RIGHTS`: tries everything on the two pages, and if nothing changed meanwhile it
// must have faulted exactly where `ALLOWED` says. r9 has the rights: bits 0 and 1 to read and
// write the first page, 2 and 3 the second. r11 collects the tries that went the other way.
// 9: mov r8, [0x600000]; cmp r8, [0x600080]; je 7f; test r8b, 1; jnz 9b; mov eax, r8d; shr eax,
// 1; and eax, 3; movzx r9d, byte ptr [rax + 0x602800]; not r9d; xor r11d, r11d; mov ebp, 3; 8:
// xor r10d, r10d; lea r15, [rip + 1f]; mov rax, [rbx]; mov rax, [rbx + 8]; 1: xor r10d, r9d; or
// r11d, r10d; xor r10d, r10d; lea r15, [rip + 1f]; mov rax, [rsi]; mov rax, [rsi + 8]; 1: mov
// eax, r9d; shr eax, 2; xor r10d, eax; or r11d, r10d; xor r10d, r10d; lea r15, [rip + 1f]; mov
// [rbx + r13], r8; mov [rbx + r13 + 8], r8; 1: mov eax, r9d; shr eax, 1; xor r10d, eax; or r11d,
// r10d; xor r10d, r10d; lea r15, [rip + 1f]; mov [rsi + r13], r8; mov [rsi + r13 + 8], r8; 1:
// mov eax, r9d; shr eax, 3; xor r10d, eax; or r11d, r10d; xor r10d, r10d; lea r15, [rip + 1f];
// mov ecx, 3; 2: movdqu xmm0, [rbx + 0x20]; movdqu [rbx + r13 + 0x20], xmm0; dec ecx; jnz 2b; 1:
// mov eax, r9d; shr eax, 1; xor r10d, eax; or r11d, r10d; xor r10d, r10d; lea r15, [rip + 1f];
// lea rsp, [rsi + r13 + 0x80]; push r8; push r8; push r8; 1: mov rsp, r12; mov eax, r9d; shr
// eax, 3; xor r10d, eax; or r11d, r10d; xor r10d, r10d; lea r15, [rip + 1f]; mov [rbx + r13 +
// 0x10], r8; lock inc dword ptr [r14 + 0x3e]; mov [rbx + r13 + 0x18], r8; 1: mov eax, r9d; shr
// eax, 1; xor r10d, eax; or r11d, r10d; xor r10d, r10d; lea r15, [rip + 1f]; lea rsp, [rbx]; pop
// rax; pop rdx; 1: mov rsp, r12; xor r10d, r9d; or r11d, r10d; dec ebp; jnz 8b; mov rax,
// [0x600000]; cmp rax, r8; jne 9b; inc qword ptr [r14]; test r11d, 1; jz 9b; inc qword ptr [r14
// + 8]; mov [r14 + 16], r8; mov [r14 + 24], r11; jmp 9b; 7: ud2
const TRYING: &[u8] = &[
    0x4c, 0x8b, 0x04, 0x25, 0x00, 0x00, 0x60, 0x00, 0x4c, 0x3b, 0x04, 0x25, 0x80, 0x00, 0x60, 0x00,
    0x0f, 0x84, 0x59, 0x01, 0x00, 0x00, 0x41, 0xf6, 0xc0, 0x01, 0x75, 0xe4, 0x44, 0x89, 0xc0, 0xd1,
    0xe8, 0x83, 0xe0, 0x03, 0x44, 0x0f, 0xb6, 0x88, 0x00, 0x28, 0x60, 0x00, 0x41, 0xf7, 0xd1, 0x45,
    0x31, 0xdb, 0xbd, 0x03, 0x00, 0x00, 0x00, 0x45, 0x31, 0xd2, 0x4c, 0x8d, 0x3d, 0x07, 0x00, 0x00,
    0x00, 0x48, 0x8b, 0x03, 0x48, 0x8b, 0x43, 0x08, 0x45, 0x31, 0xca, 0x45, 0x09, 0xd3, 0x45, 0x31,
    0xd2, 0x4c, 0x8d, 0x3d, 0x07, 0x00, 0x00, 0x00, 0x48, 0x8b, 0x06, 0x48, 0x8b, 0x46, 0x08, 0x44,
    0x89, 0xc8, 0xc1, 0xe8, 0x02, 0x41, 0x31, 0xc2, 0x45, 0x09, 0xd3, 0x45, 0x31, 0xd2, 0x4c, 0x8d,
    0x3d, 0x09, 0x00, 0x00, 0x00, 0x4e, 0x89, 0x04, 0x2b, 0x4e, 0x89, 0x44, 0x2b, 0x08, 0x44, 0x89,
    0xc8, 0xd1, 0xe8, 0x41, 0x31, 0xc2, 0x45, 0x09, 0xd3, 0x45, 0x31, 0xd2, 0x4c, 0x8d, 0x3d, 0x09,
    0x00, 0x00, 0x00, 0x4e, 0x89, 0x04, 0x2e, 0x4e, 0x89, 0x44, 0x2e, 0x08, 0x44, 0x89, 0xc8, 0xc1,
    0xe8, 0x03, 0x41, 0x31, 0xc2, 0x45, 0x09, 0xd3, 0x45, 0x31, 0xd2, 0x4c, 0x8d, 0x3d, 0x15, 0x00,
    0x00, 0x00, 0xb9, 0x03, 0x00, 0x00, 0x00, 0xf3, 0x0f, 0x6f, 0x43, 0x20, 0xf3, 0x42, 0x0f, 0x7f,
    0x44, 0x2b, 0x20, 0xff, 0xc9, 0x75, 0xf0, 0x44, 0x89, 0xc8, 0xd1, 0xe8, 0x41, 0x31, 0xc2, 0x45,
    0x09, 0xd3, 0x45, 0x31, 0xd2, 0x4c, 0x8d, 0x3d, 0x0e, 0x00, 0x00, 0x00, 0x4a, 0x8d, 0xa4, 0x2e,
    0x80, 0x00, 0x00, 0x00, 0x41, 0x50, 0x41, 0x50, 0x41, 0x50, 0x4c, 0x89, 0xe4, 0x44, 0x89, 0xc8,
    0xc1, 0xe8, 0x03, 0x41, 0x31, 0xc2, 0x45, 0x09, 0xd3, 0x45, 0x31, 0xd2, 0x4c, 0x8d, 0x3d, 0x0f,
    0x00, 0x00, 0x00, 0x4e, 0x89, 0x44, 0x2b, 0x10, 0xf0, 0x41, 0xff, 0x46, 0x3e, 0x4e, 0x89, 0x44,
    0x2b, 0x18, 0x44, 0x89, 0xc8, 0xd1, 0xe8, 0x41, 0x31, 0xc2, 0x45, 0x09, 0xd3, 0x45, 0x31, 0xd2,
    0x4c, 0x8d, 0x3d, 0x05, 0x00, 0x00, 0x00, 0x48, 0x8d, 0x23, 0x58, 0x5a, 0x4c, 0x89, 0xe4, 0x45,
    0x31, 0xca, 0x45, 0x09, 0xd3, 0xff, 0xcd, 0x0f, 0x85, 0xfa, 0xfe, 0xff, 0xff, 0x48, 0x8b, 0x04,
    0x25, 0x00, 0x00, 0x60, 0x00, 0x4c, 0x39, 0xc0, 0x0f, 0x85, 0xb2, 0xfe, 0xff, 0xff, 0x49, 0xff,
    0x06, 0x41, 0xf7, 0xc3, 0x01, 0x00, 0x00, 0x00, 0x0f, 0x84, 0xa2, 0xfe, 0xff, 0xff, 0x49, 0xff,
    0x46, 0x08, 0x4d, 0x89, 0x46, 0x10, 0x4d, 0x89, 0x5e, 0x18, 0xe9, 0x91, 0xfe, 0xff, 0xff, 0x0f,
    0x0b,
];
// Runs three pieces of code whose immediates another vCPU rewrites: in a loop with a vector
// kept in registers, in a block jumped to in another page, and where a call returns to. None may
// be older than the version (0x600300) read before it.
// sti; 9: mov ecx, 60; 1: mov r8d, [0x600300]; .org 0x13, 0x90; mov eax, 0x11111111; cmp eax,
// r8d; adc r9, 0; movdqu xmm0, [rsi]; paddq xmm1, xmm0; dec ecx; jnz 1b; mov edx, 0x60a100; call
// rdx; .org 0x60, 0x90; mov edx, 0x60a000; mov r8d, [0x600300]; call rdx; .org 0x73, 0x90; mov
// eax, 0x11111111; cmp eax, r8d; adc r9, 0; mov [r14 + 8], r9; inc qword ptr [r14]; mov eax,
// [0x600308]; cmp [0x600300], eax; jb 9b; cli; hlt
const RUNNING_REWRITTEN: &[u8] = &[
    0xfb, 0xb9, 0x3c, 0x00, 0x00, 0x00, 0x44, 0x8b, 0x04, 0x25, 0x00, 0x03, 0x60, 0x00, 0x90, 0x90,
    0x90, 0x90, 0x90, 0xb8, 0x11, 0x11, 0x11, 0x11, 0x44, 0x39, 0xc0, 0x49, 0x83, 0xd1, 0x00, 0xf3,
    0x0f, 0x6f, 0x06, 0x66, 0x0f, 0xd4, 0xc8, 0xff, 0xc9, 0x75, 0xdb, 0xba, 0x00, 0xa1, 0x60, 0x00,
    0xff, 0xd2, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90,
    0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90,
    0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90,
    0xba, 0x00, 0xa0, 0x60, 0x00, 0x44, 0x8b, 0x04, 0x25, 0x00, 0x03, 0x60, 0x00, 0xff, 0xd2, 0x90,
    0x90, 0x90, 0x90, 0xb8, 0x11, 0x11, 0x11, 0x11, 0x44, 0x39, 0xc0, 0x49, 0x83, 0xd1, 0x00, 0x4d,
    0x89, 0x4e, 0x08, 0x49, 0xff, 0x06, 0x8b, 0x04, 0x25, 0x08, 0x03, 0x60, 0x00, 0x39, 0x04, 0x25,
    0x00, 0x03, 0x60, 0x00, 0x0f, 0x82, 0x67, 0xff, 0xff, 0xff, 0xfa, 0xf4,
];
// .org 3, 0x90; mov eax, 0x11111111; cmp eax, r8d; adc r9, 0; ret
const JUMPED_TO: &[u8] = &[
    0x90, 0x90, 0x90, 0xb8, 0x11, 0x11, 0x11, 0x11, 0x44, 0x39, 0xc0, 0x49, 0x83, 0xd1, 0x00, 0xc3,
];
// Rewrites them, tells the others with an IPI (whose iretq serializes them) and only then
// publishes the version.
// mov ebx, 0x608000; mov esi, 0x609000; mov r12d, 1; 1: mov [rbx + 0x14], r12d; mov [rsi + 4],
// r12d; mov [rbx + 0x74], r12d; mov ecx, 0x830; xor edx, edx; mov eax, 0xc0040; wrmsr; mov rax,
// r12; imul rax, [0x600090]; 2: pause; cmp [0x600040], rax; jb 2b; mov [0x600300], r12d; imul
// ecx, r12d, 37; and ecx, 0xff; inc ecx; 3: pause; dec ecx; jnz 3b; inc r12d; cmp r12d,
// [0x600308]; jbe 1b; cli; hlt
const REWRITING: &[u8] = &[
    0xbb, 0x00, 0x80, 0x60, 0x00, 0xbe, 0x00, 0x90, 0x60, 0x00, 0x41, 0xbc, 0x01, 0x00, 0x00, 0x00,
    0x44, 0x89, 0x63, 0x14, 0x44, 0x89, 0x66, 0x04, 0x44, 0x89, 0x63, 0x74, 0xb9, 0x30, 0x08, 0x00,
    0x00, 0x31, 0xd2, 0xb8, 0x40, 0x00, 0x0c, 0x00, 0x0f, 0x30, 0x4c, 0x89, 0xe0, 0x48, 0x0f, 0xaf,
    0x04, 0x25, 0x90, 0x00, 0x60, 0x00, 0xf3, 0x90, 0x48, 0x39, 0x04, 0x25, 0x40, 0x00, 0x60, 0x00,
    0x72, 0xf4, 0x44, 0x89, 0x24, 0x25, 0x00, 0x03, 0x60, 0x00, 0x41, 0x6b, 0xcc, 0x25, 0x81, 0xe1,
    0xff, 0x00, 0x00, 0x00, 0xff, 0xc1, 0xf3, 0x90, 0xff, 0xc9, 0x75, 0xfa, 0x41, 0xff, 0xc4, 0x44,
    0x3b, 0x24, 0x25, 0x08, 0x03, 0x60, 0x00, 0x76, 0xa7, 0xfa, 0xf4,
];
// A sum that rounds in every step: rax the scalar one, rdx half of the packed one.
// mov eax, 1; cvtsi2sd xmm1, eax; movapd xmm2, xmm1; xorpd xmm0, xmm0; movapd xmm3, xmm1;
// cvtsi2ss xmm5, eax; shufps xmm5, xmm5, 0; movaps xmm6, xmm5; xorps xmm4, xmm4; mov ecx, 60; 1:
// movapd xmm7, xmm1; divsd xmm7, xmm2; addsd xmm0, xmm7; addsd xmm2, xmm3; movaps xmm7, xmm5;
// divps xmm7, xmm6; addps xmm4, xmm7; addps xmm6, xmm5; dec ecx; jnz 1b; movq rax, xmm0; movq
// rdx, xmm4; ret
const SUM: &[u8] = &[
    0xb8, 0x01, 0x00, 0x00, 0x00, 0xf2, 0x0f, 0x2a, 0xc8, 0x66, 0x0f, 0x28, 0xd1, 0x66, 0x0f, 0x57,
    0xc0, 0x66, 0x0f, 0x28, 0xd9, 0xf3, 0x0f, 0x2a, 0xe8, 0x0f, 0xc6, 0xed, 0x00, 0x0f, 0x28, 0xf5,
    0x0f, 0x57, 0xe4, 0xb9, 0x3c, 0x00, 0x00, 0x00, 0x66, 0x0f, 0x28, 0xf9, 0xf2, 0x0f, 0x5e, 0xfa,
    0xf2, 0x0f, 0x58, 0xc7, 0xf2, 0x0f, 0x58, 0xd3, 0x0f, 0x28, 0xfd, 0x0f, 0x5e, 0xfe, 0x0f, 0x58,
    0xe7, 0x0f, 0x58, 0xf5, 0xff, 0xc9, 0x75, 0xe0, 0x66, 0x48, 0x0f, 0x7e, 0xc0, 0x66, 0x48, 0x0f,
    0x7e, 0xe2, 0xc3,
];
// Adds up under its own MXCSR ([r14 + 0x20]), first undisturbed and then with interrupts, and
// notes how often the result or MXCSR is not what it was.
// ldmxcsr [r14 + 0x20]; mov ebx, 0x60b000; call rbx; mov r12, rax; mov r13, rdx; stmxcsr [r14 +
// 0x24]; mov r15d, [r14 + 0x24]; mov [r14 + 0x28], rax; mov [r14 + 0x30], rdx; sti; 1: call rbx;
// cmp rax, r12; jne 2f; cmp rdx, r13; jne 2f; stmxcsr [r14 + 0x24]; cmp r15d, [r14 + 0x24]; je
// 3f; 2: inc qword ptr [r14 + 8]; 3: inc qword ptr [r14]; cmp dword ptr [0x600300], 0; je 1b;
// cli; hlt
const SUMMING: &[u8] = &[
    0x41, 0x0f, 0xae, 0x56, 0x20, 0xbb, 0x00, 0xb0, 0x60, 0x00, 0xff, 0xd3, 0x49, 0x89, 0xc4, 0x49,
    0x89, 0xd5, 0x41, 0x0f, 0xae, 0x5e, 0x24, 0x45, 0x8b, 0x7e, 0x24, 0x49, 0x89, 0x46, 0x28, 0x49,
    0x89, 0x56, 0x30, 0xfb, 0xff, 0xd3, 0x4c, 0x39, 0xe0, 0x75, 0x10, 0x4c, 0x39, 0xea, 0x75, 0x0b,
    0x41, 0x0f, 0xae, 0x5e, 0x24, 0x45, 0x3b, 0x7e, 0x24, 0x74, 0x04, 0x49, 0xff, 0x46, 0x08, 0x49,
    0xff, 0x06, 0x83, 0x3c, 0x25, 0x00, 0x03, 0x60, 0x00, 0x00, 0x74, 0xd8, 0xfa, 0xf4,
];
// An interrupt handler with floating point of its own.
// push rax; push rcx; push rdx; push rbx; mov rbx, rsp; sub rsp, 512; and rsp, -16; fxsave
// [rsp]; ldmxcsr [0x600310]; mov eax, 3; cvtsi2sd xmm0, eax; movapd xmm1, xmm0; divsd xmm1,
// xmm0; sqrtsd xmm2, xmm0; divsd xmm1, xmm2; pxor xmm3, xmm3; movapd xmm7, xmm1; fxrstor [rsp];
// mov rsp, rbx; lock inc qword ptr [0x600040]; mov ecx, 0x80b; xor eax, eax; xor edx, edx;
// wrmsr; pop rbx; pop rdx; pop rcx; pop rax; iretq
const FLOAT_HANDLER: &[u8] = &[
    0x50, 0x51, 0x52, 0x53, 0x48, 0x89, 0xe3, 0x48, 0x81, 0xec, 0x00, 0x02, 0x00, 0x00, 0x48, 0x83,
    0xe4, 0xf0, 0x0f, 0xae, 0x04, 0x24, 0x0f, 0xae, 0x14, 0x25, 0x10, 0x03, 0x60, 0x00, 0xb8, 0x03,
    0x00, 0x00, 0x00, 0xf2, 0x0f, 0x2a, 0xc0, 0x66, 0x0f, 0x28, 0xc8, 0xf2, 0x0f, 0x5e, 0xc8, 0xf2,
    0x0f, 0x51, 0xd0, 0xf2, 0x0f, 0x5e, 0xca, 0x66, 0x0f, 0xef, 0xdb, 0x66, 0x0f, 0x28, 0xf9, 0x0f,
    0xae, 0x0c, 0x24, 0x48, 0x89, 0xdc, 0xf0, 0x48, 0xff, 0x04, 0x25, 0x40, 0x00, 0x60, 0x00, 0xb9,
    0x0b, 0x08, 0x00, 0x00, 0x31, 0xc0, 0x31, 0xd2, 0x0f, 0x30, 0x5b, 0x5a, 0x59, 0x58, 0x48, 0xcf,
];
// mov r12d, 1; 1: mov ecx, 0x830; xor edx, edx; mov eax, 0xc0040; wrmsr; mov rax, r12; imul rax,
// [0x600090]; 2: pause; cmp [0x600040], rax; jb 2b; inc r12d; cmp r12d, [0x600308]; jbe 1b; mov
// dword ptr [0x600300], 1; cli; hlt
const INTERRUPTING: &[u8] = &[
    0x41, 0xbc, 0x01, 0x00, 0x00, 0x00, 0xb9, 0x30, 0x08, 0x00, 0x00, 0x31, 0xd2, 0xb8, 0x40, 0x00,
    0x0c, 0x00, 0x0f, 0x30, 0x4c, 0x89, 0xe0, 0x48, 0x0f, 0xaf, 0x04, 0x25, 0x90, 0x00, 0x60, 0x00,
    0xf3, 0x90, 0x48, 0x39, 0x04, 0x25, 0x40, 0x00, 0x60, 0x00, 0x72, 0xf4, 0x41, 0xff, 0xc4, 0x44,
    0x3b, 0x24, 0x25, 0x08, 0x03, 0x60, 0x00, 0x76, 0xcd, 0xc7, 0x04, 0x25, 0x00, 0x03, 0x60, 0x00,
    0x01, 0x00, 0x00, 0x00, 0xfa, 0xf4,
];
// What a vCPU does after each start-up IPI: it sums until the next INIT, and to the same as in
// its first life.
// mov esp, 0x619000; mov r14d, 0x601000; ldmxcsr [r14 + 0x20]; mov ebx, 0x60b000; call rbx; mov
// r12, rax; mov r13, rdx; cmp qword ptr [r14 + 0x28], 0; jne 2f; mov [r14 + 0x28], rax; 2: cmp
// [r14 + 0x28], rax; je 4f; inc qword ptr [r14 + 8]; 4: inc qword ptr [r14]; 5: call rbx; cmp
// rax, r12; jne 6f; cmp rdx, r13; je 5b; 6: inc qword ptr [r14 + 8]; jmp 5b
const REBORN: &[u8] = &[
    0xbc, 0x00, 0x90, 0x61, 0x00, 0x41, 0xbe, 0x00, 0x10, 0x60, 0x00, 0x41, 0x0f, 0xae, 0x56, 0x20,
    0xbb, 0x00, 0xb0, 0x60, 0x00, 0xff, 0xd3, 0x49, 0x89, 0xc4, 0x49, 0x89, 0xd5, 0x49, 0x83, 0x7e,
    0x28, 0x00, 0x75, 0x04, 0x49, 0x89, 0x46, 0x28, 0x49, 0x39, 0x46, 0x28, 0x74, 0x04, 0x49, 0xff,
    0x46, 0x08, 0x49, 0xff, 0x06, 0xff, 0xd3, 0x4c, 0x39, 0xe0, 0x75, 0x05, 0x4c, 0x39, 0xea, 0x74,
    0xf4, 0x49, 0xff, 0x46, 0x08, 0xeb, 0xee,
];
// INIT and start-up IPIs to vCPU 1, each once it says that it is adding up.
// mov r12d, 1; 1: mov ecx, 0x830; mov edx, 1; mov eax, 0x4500; wrmsr; mov eax, 0x4608; wrmsr; 2:
// pause; cmp [0x601000], r12; jb 2b; imul ecx, r12d, 37; and ecx, 0x3ff; inc ecx; 3: pause; dec
// ecx; jnz 3b; inc r12d; cmp r12d, [0x600308]; jbe 1b; mov eax, 0xfe; out 0x64, al; 4: jmp 4b
const RESTARTING: &[u8] = &[
    0x41, 0xbc, 0x01, 0x00, 0x00, 0x00, 0xb9, 0x30, 0x08, 0x00, 0x00, 0xba, 0x01, 0x00, 0x00, 0x00,
    0xb8, 0x00, 0x45, 0x00, 0x00, 0x0f, 0x30, 0xb8, 0x08, 0x46, 0x00, 0x00, 0x0f, 0x30, 0xf3, 0x90,
    0x4c, 0x39, 0x24, 0x25, 0x00, 0x10, 0x60, 0x00, 0x72, 0xf4, 0x41, 0x6b, 0xcc, 0x25, 0x81, 0xe1,
    0xff, 0x03, 0x00, 0x00, 0xff, 0xc1, 0xf3, 0x90, 0xff, 0xc9, 0x75, 0xfa, 0x41, 0xff, 0xc4, 0x44,
    0x3b, 0x24, 0x25, 0x08, 0x03, 0x60, 0x00, 0x76, 0xbd, 0xb8, 0xfe, 0x00, 0x00, 0x00, 0xe6, 0x64,
    0xeb, 0xfe,
];
// mov rax, [0x600080]; mov [0x600000], rax; cli; hlt
const ALL_CHANGED: &[u8] = &[
    0x48, 0x8b, 0x04, 0x25, 0x80, 0x00, 0x60, 0x00, 0x48, 0x89, 0x04, 0x25, 0x00, 0x00, 0x60, 0x00,
    0xfa, 0xf4,
];
// Stores of eight kinds through two pages of one TLB slot (rbx and 16 MiB above it), each kind to
// its own page: one that marks the page would hide another that does not. The pages go from r10
// to r9, again and again.
// 1: mov rbx, r10; 2: lea r15, [rbx + 0x1000000]; mov rax, r8; movq xmm0, r8; punpcklqdq xmm0,
// xmm0; mov ebp, 4; 3: mov [rbx], r8; mov [r15], r8; dec ebp; jnz 3b; add rbx, 0x1000; add r15,
// 0x1000; mov ebp, 4; 3: mov [rbx + 8], r8; mov [rbx + 16], r8; mov [r15 + 8], r8; mov [r15 +
// 16], r8; dec ebp; jnz 3b; add rbx, 0x1000; add r15, 0x1000; mov ebp, 4; 3: lea rsp, [rbx +
// 0x100]; push r8; push r8; push r8; lea rsp, [r15 + 0x100]; push r8; push r8; push r8; dec ebp;
// jnz 3b; add rbx, 0x1000; add r15, 0x1000; mov ebp, 4; 3: movdqu [rbx + 0x20], xmm0; movdqu
// [r15 + 0x20], xmm0; dec ebp; jnz 3b; add rbx, 0x1000; add r15, 0x1000; mov ebp, 4; 3: add
// qword ptr [rbx], 1; add qword ptr [r15], 1; dec ebp; jnz 3b; add rbx, 0x1000; add r15, 0x1000;
// mov ebp, 4; 3: lock inc qword ptr [rbx]; lock inc qword ptr [r15]; dec ebp; jnz 3b; add rbx,
// 0x1000; add r15, 0x1000; mov ebp, 4; 3: mov rdi, rbx; mov ecx, 8; rep stosq; mov rdi, r15; mov
// ecx, 8; rep stosq; dec ebp; jnz 3b; add rbx, 0x1000; add r15, 0x1000; mov ebp, 4; 3: mov rsi,
// r10; mov rdi, rbx; mov ecx, 8; rep movsb; mov rsi, r10; mov rdi, r15; mov ecx, 8; rep movsb;
// dec ebp; jnz 3b; add rbx, 0x1000; add r15, 0x1000; cmp rbx, r9; jb 2b; inc r8; jmp 1b
const DIRTYING: &[u8] = &[
    0x4c, 0x89, 0xd3, 0x4c, 0x8d, 0xbb, 0x00, 0x00, 0x00, 0x01, 0x4c, 0x89, 0xc0, 0x66, 0x49, 0x0f,
    0x6e, 0xc0, 0x66, 0x0f, 0x6c, 0xc0, 0xbd, 0x04, 0x00, 0x00, 0x00, 0x4c, 0x89, 0x03, 0x4d, 0x89,
    0x07, 0xff, 0xcd, 0x75, 0xf6, 0x48, 0x81, 0xc3, 0x00, 0x10, 0x00, 0x00, 0x49, 0x81, 0xc7, 0x00,
    0x10, 0x00, 0x00, 0xbd, 0x04, 0x00, 0x00, 0x00, 0x4c, 0x89, 0x43, 0x08, 0x4c, 0x89, 0x43, 0x10,
    0x4d, 0x89, 0x47, 0x08, 0x4d, 0x89, 0x47, 0x10, 0xff, 0xcd, 0x75, 0xec, 0x48, 0x81, 0xc3, 0x00,
    0x10, 0x00, 0x00, 0x49, 0x81, 0xc7, 0x00, 0x10, 0x00, 0x00, 0xbd, 0x04, 0x00, 0x00, 0x00, 0x48,
    0x8d, 0xa3, 0x00, 0x01, 0x00, 0x00, 0x41, 0x50, 0x41, 0x50, 0x41, 0x50, 0x49, 0x8d, 0xa7, 0x00,
    0x01, 0x00, 0x00, 0x41, 0x50, 0x41, 0x50, 0x41, 0x50, 0xff, 0xcd, 0x75, 0xe2, 0x48, 0x81, 0xc3,
    0x00, 0x10, 0x00, 0x00, 0x49, 0x81, 0xc7, 0x00, 0x10, 0x00, 0x00, 0xbd, 0x04, 0x00, 0x00, 0x00,
    0xf3, 0x0f, 0x7f, 0x43, 0x20, 0xf3, 0x41, 0x0f, 0x7f, 0x47, 0x20, 0xff, 0xcd, 0x75, 0xf1, 0x48,
    0x81, 0xc3, 0x00, 0x10, 0x00, 0x00, 0x49, 0x81, 0xc7, 0x00, 0x10, 0x00, 0x00, 0xbd, 0x04, 0x00,
    0x00, 0x00, 0x48, 0x83, 0x03, 0x01, 0x49, 0x83, 0x07, 0x01, 0xff, 0xcd, 0x75, 0xf4, 0x48, 0x81,
    0xc3, 0x00, 0x10, 0x00, 0x00, 0x49, 0x81, 0xc7, 0x00, 0x10, 0x00, 0x00, 0xbd, 0x04, 0x00, 0x00,
    0x00, 0xf0, 0x48, 0xff, 0x03, 0xf0, 0x49, 0xff, 0x07, 0xff, 0xcd, 0x75, 0xf4, 0x48, 0x81, 0xc3,
    0x00, 0x10, 0x00, 0x00, 0x49, 0x81, 0xc7, 0x00, 0x10, 0x00, 0x00, 0xbd, 0x04, 0x00, 0x00, 0x00,
    0x48, 0x89, 0xdf, 0xb9, 0x08, 0x00, 0x00, 0x00, 0xf3, 0x48, 0xab, 0x4c, 0x89, 0xff, 0xb9, 0x08,
    0x00, 0x00, 0x00, 0xf3, 0x48, 0xab, 0xff, 0xcd, 0x75, 0xe6, 0x48, 0x81, 0xc3, 0x00, 0x10, 0x00,
    0x00, 0x49, 0x81, 0xc7, 0x00, 0x10, 0x00, 0x00, 0xbd, 0x04, 0x00, 0x00, 0x00, 0x4c, 0x89, 0xd6,
    0x48, 0x89, 0xdf, 0xb9, 0x08, 0x00, 0x00, 0x00, 0xf3, 0xa4, 0x4c, 0x89, 0xd6, 0x4c, 0x89, 0xff,
    0xb9, 0x08, 0x00, 0x00, 0x00, 0xf3, 0xa4, 0xff, 0xcd, 0x75, 0xe2, 0x48, 0x81, 0xc3, 0x00, 0x10,
    0x00, 0x00, 0x49, 0x81, 0xc7, 0x00, 0x10, 0x00, 0x00, 0x4c, 0x39, 0xcb, 0x0f, 0x82, 0xb1, 0xfe,
    0xff, 0xff, 0x49, 0xff, 0xc0, 0xe9, 0xa6, 0xfe, 0xff, 0xff,
];
// The code page of `a_block_that_waits_while_its_page_is_remapped_goes_on_in_the_new_one`: waits
// for the others in a split lock and in a MOVDIR64B, and after each reads `SEQUENCE` and then its
// page's own number, which must not be older. r13 counts the locks.
// mov ecx, 8; 1: lock inc dword ptr [r14 + 0x3e]; inc r13; mov rdi, [0x600000]; mov edx,
// 0x11111111; test dil, 1; jnz 2f; cmp rdi, [0x600080]; je 3f; mov eax, edi; shr eax, 1; and
// eax, 1; inc eax; cmp eax, edx; je 2f; cmp rdi, [0x600000]; jne 2f; inc qword ptr [r14 + 8];
// mov [r14 + 16], rdi; mov [r14 + 24], rdx; 2: lea rax, [r14 + 0xc0]; movdir64b rax, [rsi]; mov
// rdi, [0x600000]; mov edx, 0x11111111; test dil, 1; jnz 2f; cmp rdi, [0x600080]; je 3f; mov
// eax, edi; shr eax, 1; and eax, 1; inc eax; cmp eax, edx; je 2f; cmp rdi, [0x600000]; jne 2f;
// inc qword ptr [r14 + 8]; mov [r14 + 16], rdi; mov [r14 + 24], rdx; 2: dec ecx; jnz 1b; 3: ret
const WAITING: &[u8] = &[
    0xb9, 0x08, 0x00, 0x00, 0x00, 0xf0, 0x41, 0xff, 0x46, 0x3e, 0x49, 0xff, 0xc5, 0x48, 0x8b, 0x3c,
    0x25, 0x00, 0x00, 0x60, 0x00, 0xba, 0x11, 0x11, 0x11, 0x11, 0x40, 0xf6, 0xc7, 0x01, 0x75, 0x2d,
    0x48, 0x3b, 0x3c, 0x25, 0x80, 0x00, 0x60, 0x00, 0x74, 0x77, 0x89, 0xf8, 0xd1, 0xe8, 0x83, 0xe0,
    0x01, 0xff, 0xc0, 0x39, 0xd0, 0x74, 0x16, 0x48, 0x3b, 0x3c, 0x25, 0x00, 0x00, 0x60, 0x00, 0x75,
    0x0c, 0x49, 0xff, 0x46, 0x08, 0x49, 0x89, 0x7e, 0x10, 0x49, 0x89, 0x56, 0x18, 0x49, 0x8d, 0x86,
    0xc0, 0x00, 0x00, 0x00, 0x66, 0x0f, 0x38, 0xf8, 0x06, 0x48, 0x8b, 0x3c, 0x25, 0x00, 0x00, 0x60,
    0x00, 0xba, 0x11, 0x11, 0x11, 0x11, 0x40, 0xf6, 0xc7, 0x01, 0x75, 0x2d, 0x48, 0x3b, 0x3c, 0x25,
    0x80, 0x00, 0x60, 0x00, 0x74, 0x2b, 0x89, 0xf8, 0xd1, 0xe8, 0x83, 0xe0, 0x01, 0xff, 0xc0, 0x39,
    0xd0, 0x74, 0x16, 0x48, 0x3b, 0x3c, 0x25, 0x00, 0x00, 0x60, 0x00, 0x75, 0x0c, 0x49, 0xff, 0x46,
    0x08, 0x49, 0x89, 0x7e, 0x10, 0x49, 0x89, 0x56, 0x18, 0xff, 0xc9, 0x0f, 0x85, 0x64, 0xff, 0xff,
    0xff, 0xc3,
];
// Calls it, and compares r13 with the memory the locks counted in.
// xor r13d, r13d; 9: mov r8, [0x600000]; cmp r8, [0x600080]; je 7f; call r15; cmp [r14 + 0x3e],
// r13d; je 1f; inc qword ptr [r14 + 8]; mov [r14 + 24], r13; 1: inc qword ptr [r14]; jmp 9b; 7:
// ud2
const CALLING_WAITING: &[u8] = &[
    0x45, 0x31, 0xed, 0x4c, 0x8b, 0x04, 0x25, 0x00, 0x00, 0x60, 0x00, 0x4c, 0x3b, 0x04, 0x25, 0x80,
    0x00, 0x60, 0x00, 0x74, 0x16, 0x41, 0xff, 0xd7, 0x45, 0x39, 0x6e, 0x3e, 0x74, 0x08, 0x49, 0xff,
    0x46, 0x08, 0x4d, 0x89, 0x6e, 0x18, 0x49, 0xff, 0x06, 0xeb, 0xd8, 0x0f, 0x0b,
];

// Locks a doubleword split over two cache lines, its own, until 0x600300 is set, and leaves how often in [r14].
// 1: lock inc dword ptr [r14 + 0x3e]; inc r13; cmp dword ptr [0x600300], 0; je 1b; mov [r14],
// r13; lock inc dword ptr [0x600304]; cli; hlt
const SPLIT_LOCKER: &[u8] = &[
    0xf0, 0x41, 0xff, 0x46, 0x3e, 0x49, 0xff, 0xc5, 0x83, 0x3c, 0x25, 0x00, 0x03, 0x60, 0x00, 0x00,
    0x74, 0xee, 0x4d, 0x89, 0x2e, 0xf0, 0xff, 0x04, 0x25, 0x04, 0x03, 0x60, 0x00, 0xfa, 0xf4,
];
// Calls 64 functions 64 bytes apart, eight times over, then tells the others and waits for r14 of them.
// mov r12d, 8; 1: mov ebx, 0x630000; mov ebp, 64; 2: call rbx; add rbx, 64; dec ebp; jnz 2b; dec
// r12d; jnz 1b; mov dword ptr [0x600300], 1; 3: pause; cmp [0x600304], r14d; jb 3b; cli; hlt
const CALLS_MANY: &[u8] = &[
    0x41, 0xbc, 0x08, 0x00, 0x00, 0x00, 0xbb, 0x00, 0x00, 0x63, 0x00, 0xbd, 0x40, 0x00, 0x00, 0x00,
    0xff, 0xd3, 0x48, 0x83, 0xc3, 0x40, 0xff, 0xcd, 0x75, 0xf6, 0x41, 0xff, 0xcc, 0x75, 0xe7, 0xc7,
    0x04, 0x25, 0x00, 0x03, 0x60, 0x00, 0x01, 0x00, 0x00, 0x00, 0xf3, 0x90, 0x44, 0x39, 0x34, 0x25,
    0x04, 0x03, 0x60, 0x00, 0x72, 0xf4, 0xfa, 0xf4,
];

// The start-up IPI's code at 0x8000, real mode: straight to long mode with the page tables whose
// address is at 0x610 and the GDT described at 0x600, and on to `REBORN_CODE`.
// cli; lgdt [0x600]; mov eax, 0x6a0; mov cr4, eax; mov eax, [0x610]; mov cr3, eax;
// mov ecx, 0xc0000080; mov eax, 0x100; xor edx, edx; wrmsr; mov eax, 0x80010001; mov cr0, eax;
// jmp 0x10:0x607000
const TRAMPOLINE: [u8; 56] = [
    0xfa, 0x0f, 0x01, 0x16, 0x00, 0x06, 0x66, 0xb8, 0xa0, 0x06, 0x00, 0x00, 0x0f, 0x22, 0xe0, 0x66,
    0xa1, 0x10, 0x06, 0x0f, 0x22, 0xd8, 0x66, 0xb9, 0x80, 0x00, 0x00, 0xc0, 0x66, 0xb8, 0x00, 0x01,
    0x00, 0x00, 0x66, 0x31, 0xd2, 0x0f, 0x30, 0x66, 0xb8, 0x01, 0x00, 0x01, 0x80, 0x0f, 0x22, 0xc0,
    0x66, 0xea, 0x00, 0x70, 0x60, 0x00, 0x10, 0x00,
];
const TRAMPOLINE_CODE: u64 = 0x8000;
const TRAMPOLINE_GDT: u64 = 0x600;
const TRAMPOLINE_CR3: u64 = 0x610;

fn write(cpu: &mut Cpu, address: u64, value: u64) {
    place(cpu, address, &value.to_le_bytes());
}

fn notes(worker: usize) -> u64 {
    NOTES + worker as u64 * NOTES_BYTES
}

/// Fills quadwords from `address` on.
fn fill(cpu: &mut Cpu, address: u64, bytes: u64, value: u64) {
    for offset in (0..bytes).step_by(8) {
        write(cpu, address + offset, value);
    }
}

/// How small the code cache is, so that others empty it under a running vCPU.
#[derive(Clone, Copy, Debug, PartialEq)]
enum CodeCache {
    Roomy,
    /// Everything goes every few blocks.
    FewBlocks,
    /// A segment is evicted for each new block.
    SmallSegments,
}

/// How often the page tables change with a roomy code cache.
const CHANGES_MADE: u64 = 1500;

const CODE_CACHES: [CodeCache; 3] = [
    CodeCache::Roomy,
    CodeCache::FewBlocks,
    CodeCache::SmallSegments,
];

impl CodeCache {
    /// Fewer of them where every block is translated again and again.
    fn rounds(self, roomy: u64) -> u64 {
        match self {
            CodeCache::Roomy => roomy / fewer_rounds(),
            CodeCache::FewBlocks | CodeCache::SmallSegments => roomy / 8 / fewer_rounds(),
        }
    }

    fn apply(self, cpu: &Cpu) {
        const FEW_BLOCKS: usize = 5;
        let Some(jit) = &cpu.jit else { return };
        match self {
            CodeCache::Roomy => {}
            CodeCache::FewBlocks => jit.set_block_limit(FEW_BLOCKS),
            CodeCache::SmallSegments => jit.set_segment_limit(1),
        }
    }
}

/// Maps all of RAM to itself with 4 KiB pages, and gives the machine a GDT with user segments, an
/// IDT and the code all tests share. Returns the page tables for more.
fn set_up(cpu: &mut Cpu) -> PageTables {
    const NULL: u64 = 0;
    const KERNEL_CODE: u64 = 0x00af_9a00_0000_ffff;
    const KERNEL_DATA: u64 = 0x00cf_9200_0000_ffff;
    const USER_CODE: u64 = 0x00af_fa00_0000_ffff;
    const USER_DATA: u64 = 0x00cf_f200_0000_ffff;
    let mut tables = PageTables::new(cpu);
    for page in (0..HARNESS_RAM_BYTES as u64).step_by(PAGE as usize) {
        tables.map_4k(cpu, page, page, PTE_PRESENT_WRITABLE_USER);
    }
    for (index, descriptor) in [NULL, NULL, KERNEL_CODE, KERNEL_DATA, USER_CODE, USER_DATA]
        .into_iter()
        .enumerate()
    {
        write(cpu, GDT + 8 * index as u64, descriptor);
    }
    cpu.gdtr.base = GDT;
    cpu.gdtr.limit = 6 * 8 - 1;
    cpu.idtr.base = IDT;
    cpu.idtr.limit = 256 * 16 - 1;
    for (vector, code) in [
        (IPI_VECTOR, IPI_CODE),
        (PAGE_FAULT, FAULT_CODE),
        (INVALID_OPCODE, STOP_CODE),
    ] {
        place(cpu, IDT + vector * 16, &Gate::interrupt(code).encode());
    }
    place(cpu, FAULT_CODE, RECOVER);
    place(cpu, STOP_CODE, STOP);
    place(cpu, RETURN_CODE, RETURN);
    place(cpu, JUMPING_CODE, JUMPING);
    place(cpu, SUM_CODE, SUM);
    cpu.cr4 |= sys::CR4_OSFXSR | sys::CR4_OSXMMEXCPT;
    tables
}

/// Puts every vCPU but the first at `rip` with its notes in r14 and a kernel stack.
fn start(cpus: &mut [Cpu], rip: u64) {
    let (first, others) = cpus.split_first_mut().unwrap();
    first.seg[SEG_CS] = first.load_desc_seg(KERNEL_CS, true).unwrap();
    first.seg[SEG_SS] = first.load_desc_seg(KERNEL_DS, true).unwrap();
    for (index, cpu) in others.iter_mut().enumerate() {
        let stack = KERNEL_STACKS + (index as u64 + 1) * PAGE;
        start_in_long_mode(cpu, first, rip, stack);
        cpu.gpr[R14] = notes(index);
        cpu.gpr[R9] = 0;
        // Interrupts at CPL 3 take their stack from the TSS.
        const RSP0: u64 = 4;
        let task = TASKS + index as u64 * TASK_BYTES;
        write(cpu, task + RSP0, stack);
        cpu.tr.base = task;
        cpu.tr.limit = 0x67;
    }
}

/// `CHANGE` and what goes with it, as a loop.
fn changing(flush: &[u8]) -> Vec<u8> {
    const JBE_BYTES: usize = 6;
    let round = program(&[CHANGE, flush, CHANGED]);
    let back = -((round.len() + JBE_BYTES) as i32);
    program(&[
        APIC_ON,
        CHANGE_FIRST,
        &round,
        &[0x0f, 0x86],
        &back.to_le_bytes(),
        ALL_CHANGED,
    ])
}

const REMAPPERS: usize = 2;

/// A state of the page tables.
struct State {
    /// The leaf entries of `PAGES`.
    entries: [u64; 3],
    /// The physical pages nobody may store to meanwhile.
    guarded: Vec<u64>,
    /// The rights to the first two pages, for `TRYING`.
    allowed: u8,
}

/// Runs `worker` at CPL 3 on `REMAPPERS` vCPUs while the bootstrap processor goes through the
/// states. `set_up_frames` fills the physical pages they map.
fn change_page_tables(
    worker: &[u8],
    states: [State; 4],
    set_up_frames: impl Fn(&mut Cpu),
    flush: &[u8],
    changes: u64,
    cache: CodeCache,
    jit: bool,
) -> ThreadRun {
    let changes = cache.rounds(changes);
    let run = run_threads_with(
        &changing(flush),
        1 + REMAPPERS,
        jit,
        |cpu| {
            cache.apply(cpu);
            let mut tables = set_up(cpu);
            set_up_frames(cpu);
            for (index, page) in PAGES.into_iter().enumerate() {
                let entry = tables.map_4k(cpu, page, 0, PTE_PRESENT_WRITABLE_USER);
                write(cpu, entry, states[0].entries[index]);
                write(cpu, ENTRIES + 8 * index as u64, entry);
            }
            for (index, state) in states.iter().enumerate() {
                let index = index as u64;
                let quadwords = state.entries.iter().chain(&state.guarded);
                for (offset, &value) in (0..).step_by(8).zip(quadwords) {
                    write(cpu, STATES + index * STATE_BYTES + offset, value);
                }
                place(cpu, ALLOWED + index, &[state.allowed]);
            }
            for &page in &states[0].guarded {
                fill(cpu, page + STORED_HALF, PAGE - STORED_HALF, NOTHING_STORED);
            }
            write(cpu, CHANGES, changes);
            write(cpu, LAST_SEQUENCE, 2 * changes + 2);
            write(cpu, WORKERS, REMAPPERS as u64);
            place(cpu, IPI_CODE, SHOOTDOWN_HANDLER);
            place(cpu, WORKER_CODE, &program(&[APIC_ON, TO_USER]));
            place(cpu, WORKER_CODE + PAGE / 2, worker);
        },
        |cpus| {
            start(cpus, WORKER_CODE);
            for (index, cpu) in cpus[1..].iter_mut().enumerate() {
                let index = index as u64;
                cpu.gpr[RBP] = WORKER_CODE + PAGE / 2;
                cpu.gpr[RBX] = PAGES[0];
                cpu.gpr[RSI] = PAGES[1];
                cpu.gpr[R15] = PAGES[2];
                cpu.gpr[R12] = USER_STACKS + (index + 1) * PAGE;
                cpu.gpr[R13] = STORED_HALF + index * NOTES_BYTES;
            }
        },
    );
    assert_thread_shutdown(&run);
    run
}

/// Runs `run` and checks what the workers noted, again if one of them has checked nothing: all
/// the changes can take a few milliseconds, in which a busy host need not run every thread. With
/// a small code cache a worker may translate all the time and never see the same page tables
/// before and after a round.
fn check_page_tables(cache: CodeCache, what: &str, run: impl Fn() -> ThreadRun) {
    const ATTEMPTS: usize = 20;
    for _ in 0..ATTEMPTS {
        let run = run();
        assert_page_tables_held(&run, what);
        let checked = |worker| run.read_u64(notes(worker)) > 0;
        if cache != CodeCache::Roomy || (0..REMAPPERS).all(checked) {
            return;
        }
    }
    // With fewer changes than this takes, on a host that emulates its hypervisor, a worker may
    // get to a check between two of them in no run.
    if fewer_rounds() > 1 {
        eprintln!("{what}: a worker checked nothing in {ATTEMPTS} runs");
        return;
    }
    panic!("{what}: a worker checked nothing in {ATTEMPTS} runs");
}

fn assert_page_tables_held(run: &ThreadRun, what: &str) {
    for worker in 0..REMAPPERS {
        let note = |index: u64| run.read_u64(notes(worker) + 8 * index);
        assert_eq!(
            note(1),
            0,
            "{what}: worker {worker} of {} rounds, last at {:#x}: {:#x}",
            note(0),
            note(2),
            note(3)
        );
    }
    let late = |index: u64| run.read_u64(LATE_STORES + 8 * index);
    assert_eq!(
        late(0),
        0,
        "{what}: late stores, last seen at change {} before {:#x}",
        late(1),
        late(2)
    );
}

const FLUSHES: [(&str, &[u8]); 2] = [("IPI", FLUSH_BY_IPI), ("INVLPGB", FLUSH_BY_INVLPGB)];

/// Goes on mapping the three pages to one physical page and then another, with each kind of
/// flush, while `worker` runs with `code` (its `PLACEHOLDER`s the version of the page) in the
/// third.
fn remap_pages(worker: &[u8], code: &[u8], changes: u64, jit: bool) {
    let frame = |page: u64, version: u64| FRAMES + (2 * page + version) * PAGE;
    // The workers expect these versions of the three pages in `state`.
    let versions = |state: u64| [state & 1, state >> 1, state & 1];
    let states = || {
        [0, 1, 2, 3].map(|state| {
            let [first, second, code] = versions(state);
            State {
                entries: [frame(0, first), frame(1, second), frame(2, code)]
                    .map(|frame| frame | PTE_PRESENT_WRITABLE_USER),
                guarded: vec![frame(0, 1 - first), frame(1, 1 - second)],
                allowed: 0,
            }
        })
    };
    let set_up_frames = |cpu: &mut Cpu| {
        const PLACEHOLDER: [u8; 4] = [0x11; 4];
        for version in [0, 1] {
            let own = version as u32 + 1;
            for page in [0, 1] {
                fill(cpu, frame(page, version), STORED_HALF, own as u64);
            }
            let mut code = code.to_vec();
            while let Some(at) = code.windows(4).position(|bytes| bytes == PLACEHOLDER) {
                code[at..at + 4].copy_from_slice(&own.to_le_bytes());
            }
            place(cpu, frame(2, version), &code);
        }
    };
    for (name, flush) in FLUSHES {
        for cache in CODE_CACHES {
            if !jit && cache != CodeCache::Roomy {
                continue;
            }
            let what = format!("{name}, {cache:?}, jit {jit}");
            check_page_tables(cache, &what, || {
                change_page_tables(worker, states(), set_up_frames, flush, changes, cache, jit)
            });
        }
    }
}

/// Flushes and evictions while the other vCPUs do nothing but split locks, so that some of them
/// wait for each other inside a block at any time: the code cache is still emptied, again and
/// again, and every lock has run exactly once.
#[test]
fn the_code_cache_is_emptied_while_others_keep_waiting_in_helpers() {
    const FUNCTIONS: u64 = 0x63_0000;
    const FUNCTION_BYTES: u64 = 64;
    const LOCKER: u64 = 0x60_8000;
    const SPLIT: u64 = 0x3e;
    // mov eax, 1; ret
    const FUNCTION: &[u8] = &[0xb8, 0x01, 0x00, 0x00, 0x00, 0xc3];
    stress(|jit| {
        for cache in [CodeCache::FewBlocks, CodeCache::SmallSegments] {
            for lockers in 1..=4 {
                let run = run_threads_with(
                    CALLS_MANY,
                    1 + lockers as usize,
                    jit,
                    |cpu| {
                        cache.apply(cpu);
                        cpu.gpr[R14] = lockers;
                        for index in 0..64 {
                            place(cpu, FUNCTIONS + index * FUNCTION_BYTES, FUNCTION);
                        }
                        place(cpu, LOCKER, SPLIT_LOCKER);
                    },
                    |cpus| {
                        let (first, others) = cpus.split_first_mut().unwrap();
                        for (index, other) in (0..).zip(others) {
                            let stack = 0x61_0000 + (index + 1) * PAGE;
                            start_in_long_mode(other, first, LOCKER, stack);
                            other.gpr[R14] = NOTES + index * NOTES_BYTES;
                        }
                    },
                );
                assert_thread_shutdown(&run);
                for index in 0..lockers {
                    let notes = NOTES + index * NOTES_BYTES;
                    let locks = run.read_u64(notes);
                    let counted = run.read_u64(notes + SPLIT) & u32::MAX as u64;
                    assert!(locks != 0, "{cache:?}, {lockers} lockers, jit {jit}");
                    assert_eq!(counted, locks, "{cache:?}, {lockers} lockers, jit {jit}");
                }
            }
        }
    });
}

/// Page tables that map three pages elsewhere again and again: once a flush is done, by an IPI
/// whose handler does INVLPG or by INVLPGB and TLBSYNC, no vCPU reads, stores or runs anything
/// through what it had of the old ones, whether in a register, in a displaced TLB entry or in
/// its return ring.
#[test]
fn a_remapped_page_is_gone_from_other_vcpus_after_the_flush() {
    stress(|jit| remap_pages(REMAPPED, CALLED, CHANGES_MADE, jit));
}

/// A vCPU that waits for the others in the middle of a block, in a split lock or a MOVDIR64B,
/// while one of them maps the block's own page elsewhere: once TLBSYNC is done it runs the new
/// page, not the rest of the block, and the instruction that waited has run exactly once.
#[test]
fn a_block_that_waits_while_its_page_is_remapped_goes_on_in_the_new_one() {
    // Every wait stops all the vCPUs. On a loaded host under Rosetta that leaves some 17 changes a
    // second, and the watchdog allows 30 seconds.
    const FEWER_CHANGES: u64 = CHANGES_MADE / 10;
    stress(|jit| remap_pages(CALLING_WAITING, WAITING, FEWER_CHANGES, jit));
}

/// The same with rights: writable to read-only to supervisor to nothing and back, for two pages
/// of one TLB slot at different times. Another vCPU faults exactly when the entry says so, and
/// stores nothing it may not.
#[test]
fn rights_taken_from_a_page_are_gone_from_other_vcpus_after_the_flush() {
    const READ: u8 = 1;
    const WRITE: u8 = 2;
    const SECOND_PAGE: u32 = 2;
    // Entry flags and what they leave CPL 3.
    const RIGHTS: [(u64, u8); 4] = [
        (PTE_PRESENT_WRITABLE_USER, READ | WRITE),
        (PTE_P | PTE_U, READ),
        (PTE_PRESENT_WRITABLE_USER & !PTE_U, 0),
        (0, 0),
    ];
    stress(|jit| {
        let frame = |page: u64| FRAMES + page * PAGE;
        // The second page runs through the states backwards from the middle.
        let of_second = |state: usize| (6 - state) % 4;
        let states = || {
            [0, 1, 2, 3].map(|state| {
                let (first, second) = (RIGHTS[state], RIGHTS[of_second(state)]);
                let guarded = [(frame(0), first), (frame(1), second)]
                    .into_iter()
                    .filter(|(_, (_, allowed))| allowed & WRITE == 0)
                    .map(|(frame, _)| frame)
                    .collect();
                State {
                    entries: [frame(0) | first.0, frame(1) | second.0, 0],
                    guarded,
                    allowed: first.1 | second.1 << SECOND_PAGE,
                }
            })
        };
        for (name, flush) in FLUSHES {
            let what = format!("{name}, jit {jit}");
            let cache = CodeCache::Roomy;
            check_page_tables(cache, &what, || {
                change_page_tables(TRYING, states(), |_| {}, flush, CHANGES_MADE, cache, jit)
            });
        }
    });
}

/// One vCPU rewrites an immediate in a loop the others are in (`Gen::vector_loop`'s second copy,
/// which nothing but its own checks ends), in a block they jump to, and where a call returns to.
/// Once they answered an IPI none runs an older one.
#[test]
fn rewritten_code_is_gone_from_other_vcpus_after_an_ipi() {
    const RUNNERS: usize = 3;
    stress(|jit| {
        for cache in CODE_CACHES {
            if !jit && cache != CodeCache::Roomy {
                continue;
            }
            let versions = cache.rounds(1000);
            let run = run_threads_with(
                &program(&[APIC_ON, REWRITING]),
                1 + RUNNERS,
                jit,
                |cpu| {
                    cache.apply(cpu);
                    set_up(cpu);
                    write(cpu, LAST_VERSION, versions);
                    write(cpu, WORKERS, RUNNERS as u64);
                    place(cpu, IPI_CODE, SHOOTDOWN_HANDLER);
                    place(cpu, WORKER_CODE, RUNNING_REWRITTEN);
                    place(cpu, JUMPED_TO_CODE, JUMPED_TO);
                    place(cpu, REBORN_CODE, APIC_ON);
                    // jmp WORKER_CODE
                    let jump = (PAGE as i32 - APIC_ON.len() as i32 - 5).to_le_bytes();
                    let at = REBORN_CODE + APIC_ON.len() as u64;
                    place(cpu, at, &program(&[&[0xe9], &jump]));
                },
                |cpus| {
                    start(cpus, REBORN_CODE);
                    for cpu in &mut cpus[1..] {
                        cpu.gpr[RSI] = FRAMES;
                    }
                },
            );
            assert_thread_shutdown(&run);
            assert_eq!(run.read_u64(VERSION), versions);
            for runner in 0..RUNNERS {
                assert!(run.read_u64(notes(runner)) > 0);
                assert_eq!(
                    run.read_u64(notes(runner) + 8),
                    0,
                    "{cache:?}, jit {jit}: runner {runner} ran old code"
                );
            }
        }
    });
}

/// vCPUs adding up with a rounding mode each, while IPIs whose handler has a third interrupt
/// them: every sum and every MXCSR is what it was undisturbed.
#[test]
fn interrupts_leave_each_vcpus_floating_point_alone() {
    const ALL_MASKED: u32 = 0x1f80;
    const ROUND_DOWN: u32 = 1 << 13;
    const ROUND_UP: u32 = 2 << 13;
    const FLUSH_TO_ZERO: u32 = 1 << 15;
    const MODES: [u32; 3] = [ALL_MASKED, ALL_MASKED | ROUND_DOWN, ALL_MASKED | ROUND_UP];
    const SUMS: u64 = 0x28;
    stress(|jit| {
        for cache in CODE_CACHES {
            if !jit && cache != CodeCache::Roomy {
                continue;
            }
            let run = run_threads_with(
                &program(&[APIC_ON, INTERRUPTING]),
                1 + MODES.len(),
                jit,
                |cpu| {
                    cache.apply(cpu);
                    set_up(cpu);
                    write(cpu, LAST_VERSION, cache.rounds(1000));
                    write(cpu, WORKERS, MODES.len() as u64);
                    let handler = ALL_MASKED | ROUND_DOWN | ROUND_UP | FLUSH_TO_ZERO;
                    write(cpu, HANDLER_MXCSR, handler as u64);
                    for (worker, &mode) in MODES.iter().enumerate() {
                        write(cpu, notes(worker) + 0x20, mode as u64);
                    }
                    place(cpu, IPI_CODE, FLOAT_HANDLER);
                    place(cpu, WORKER_CODE, &program(&[APIC_ON, SUMMING]));
                },
                |cpus| start(cpus, WORKER_CODE),
            );
            assert_thread_shutdown(&run);
            let sums: Vec<u64> = (0..MODES.len())
                .map(|worker| {
                    assert!(run.read_u64(notes(worker)) > 0);
                    assert_eq!(
                        run.read_u64(notes(worker) + 8),
                        0,
                        "{cache:?}, jit {jit}: sums of worker {worker} changed"
                    );
                    run.read_u64(notes(worker) + SUMS)
                })
                .collect();
            assert!(sums[1] < sums[0] && sums[0] < sums[2], "{sums:x?}");
        }
    });
}

/// INIT and a start-up IPI, over and over, into a vCPU that is adding up with the host's
/// rounding mode set to the guest's: its next life adds up to the same. Then the machine is reset out of the loop.
#[test]
fn init_and_reset_end_a_floating_point_loop_anywhere() {
    const ROUNDING_DOWN: u64 = 0x3fa0;
    stress(|jit| {
        let lives = if jit { 1000 } else { 200 };
        let run = run_threads_with(
            &program(&[APIC_ON, RESTARTING]),
            2,
            jit,
            |cpu| {
                set_up(cpu);
                write(cpu, LAST_VERSION, lives);
                write(cpu, notes(0) + 0x20, ROUNDING_DOWN);
                place(cpu, REBORN_CODE, REBORN);
                place(cpu, TRAMPOLINE_CODE, &TRAMPOLINE);
                let limit = cpu.gdtr.limit.to_le_bytes();
                place(cpu, TRAMPOLINE_GDT, &limit);
                place(cpu, TRAMPOLINE_GDT + 2, &(GDT as u32).to_le_bytes());
                let root = cpu.cr3;
                write(cpu, TRAMPOLINE_CR3, root);
            },
            |cpus| start(&mut cpus[..1], 0),
        );
        assert!(
            matches!(run.exit, ExitReason::Reset),
            "{:?}\n{}",
            run.exit,
            run.summary
        );
        assert!(run.read_u64(notes(0)) >= lives);
        assert_eq!(run.read_u64(notes(0) + 8), 0, "jit {jit}");
    });
}

/// Checkpoints of a machine whose vCPUs store all the time: each time they are stopped, wherever
/// they are, every page they changed since the last time is in the dirty log.
#[test]
fn stores_between_checkpoints_all_reach_the_dirty_log() {
    const VCPUS: usize = 3;
    const CHECKPOINTS: u8 = 25;
    /// How long the vCPUs run once each has stored something, which on a busy host takes a while.
    const BETWEEN: std::time::Duration = std::time::Duration::from_millis(3);
    const GIVE_UP: std::time::Duration = std::time::Duration::from_secs(10);
    /// Each vCPU's pages, and as many a TLB's worth of linear addresses above them. A multiple
    /// of the eight kinds of stores.
    const STORED: u64 = 0x90_0000;
    const STORED_PAGES: u64 = 48;
    stress(|jit| {
        let mut ram = crate::testkit::harness_ram();
        let kernel = crate::testkit::fake_bzimage(DIRTYING);
        let state = crate::boot::load(&mut ram, &kernel, None, "").unwrap();
        let stop = Arc::new(AtomicBool::new(false));
        let mut cpu = Cpu::new(
            ram,
            state,
            Default::default(),
            stop.clone(),
            None,
            DevConfig {
                cpus: VCPUS,
                ..Default::default()
            },
        );
        cpu.wall_clock = Some(WallClock::new(std_host_clock()));
        let _turn = jit.then(crate::jit::serialize_jit_tests);
        if jit {
            crate::testkit::give_jit(&mut cpu);
        }
        set_up(&mut cpu);
        let jit_source = cpu.jit.as_ref().map(|jit| jit.sibling());
        let make_jit = || jit_source.as_ref().map(|jit| Box::new(jit.sibling()));
        let mut cpus = smp::secondary_cpus(cpu);
        start(&mut cpus, CODE_BASE);
        for (index, cpu) in cpus.iter_mut().enumerate() {
            let first = STORED + index as u64 * 2 * STORED_PAGES * PAGE;
            cpu.gpr[R8] = 1;
            cpu.gpr[R10] = first;
            cpu.gpr[R9] = first + STORED_PAGES * PAGE;
        }
        let spawner = vcpus::std_thread_spawner();
        for checkpoint in 1..=CHECKPOINTS {
            let copy = cpus[0].ram.duplicate().unwrap();
            // As `machine/suspend.rs` arms it.
            cpus[0].page_has_code.dirty_log().arm([checkpoint; 16]);
            for cpu in cpus.iter_mut() {
                cpu.revoke_all_write_tags();
            }
            stop.store(false, Ordering::SeqCst);
            let stopper = {
                let stop = stop.clone();
                let pages = cpus[0].page_has_code.clone();
                let first_pages: Vec<u64> = cpus.iter().map(|cpu| cpu.gpr[R10]).collect();
                std::thread::spawn(move || {
                    let started = std::time::Instant::now();
                    let dirty =
                        |page: &u64| pages.dirty_log().is_dirty((page >> PAGE_SHIFT) as usize);
                    while !first_pages.iter().all(dirty) && started.elapsed() < GIVE_UP {
                        std::thread::yield_now();
                    }
                    std::thread::sleep(BETWEEN);
                    stop.store(true, Ordering::SeqCst);
                })
            };
            let (exit, stopped, summary) = vcpus::run_threaded(cpus, &spawner, &make_jit);
            stopper.join().unwrap();
            assert_eq!(exit, ExitReason::Stopped, "{summary}");
            cpus = stopped;
            let log = cpus[0].page_has_code.dirty_log();
            let changed = |page: &usize| {
                let bytes = page * PAGE as usize..(page + 1) * PAGE as usize;
                cpus[0].ram[bytes.clone()] != copy[bytes]
            };
            let missed: Vec<usize> = (0..HARNESS_RAM_BYTES / PAGE as usize)
                .filter(|&page| !log.is_dirty(page))
                .filter(changed)
                .collect();
            assert!(missed.is_empty(), "{checkpoint}, jit {jit}: {missed:x?}");
            let stored = |cpu: &Cpu| log.is_dirty((cpu.gpr[R10] >> PAGE_SHIFT) as usize);
            assert!(
                cpus.iter().all(stored),
                "{checkpoint}: a vCPU stored nothing"
            );
        }
    });
}
