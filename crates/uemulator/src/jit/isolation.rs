//! Guest programs that walk an address out of the guest's half and into the library's memory,
//! which a direct block has in its address space (`docs/plans/53-host-mmu-vm.md`).
//!
//! Each is a loop that has a second copy for the later rounds (`Gen::vector_loop`) and moves its
//! pointer by a constant each round, but uses it only in the first round, where it is a good
//! address, and in the last. What the first copy proved about the pointer must not hold in the
//! second.
use super::host_mmu::biased;
use crate::cpu::Cpu;
use crate::cpu::legacy_support::make_identity_map_user_accessible;
use crate::cpu::sys::CR4_OSFXSR;
use crate::testkit::*;

const RAX: usize = 0;
const RCX: usize = 1;
const RDX: usize = 2;
const RBX: usize = 3;
const RSP: usize = 4;
const RSI: usize = 6;
const R8: usize = 8;
const R9: usize = 9;

/// Where the first round's access is, or up to a round's step above it.
const FIRST: u64 = 16 << 20;
const WRITTEN: u64 = 0x4141_4141_4141_4141;

/// A loop whose accesses are at `[rbx]`, after `lea rbx, [rbx - BASE_STEP]`.
const BASE_STEP: u64 = 1 << 20;
// jmp 2f; 3: inc r9; hlt; 2: mov ecx, 1; 1: lea rbx, [rbx - 0x100000]; paddd xmm0, xmm0;
// sub rcx, 1; jnz 1b; ACCESS; mov rcx, r8; mov r8d, 1; sub rcx, 1; jnz 1b; jmp 3b
// The accesses are on the only way to the end of the block, and nothing after them calls the
// interpreter: what is known at that end is what the second copy would start with if
// `Gen::vector_loop` did not forget it.
const BASE_ACCESS_AT: usize = 28;
#[rustfmt::skip]
const BASE_LOOP: [u8; 51] = [
    0xeb, 0x04, 0x49, 0xff, 0xc1, 0xf4, 0xb9, 0x01, 0x00, 0x00, 0x00, 0x48, 0x8d, 0x9b, 0x00, 0x00,
    0xf0, 0xff, 0x66, 0x0f, 0xfe, 0xc0, 0x48, 0x83, 0xe9, 0x01, 0x75, 0xef, 0x48, 0x8b, 0x03, 0x48,
    0x8b, 0x13, 0x4c, 0x89, 0xc1, 0x41, 0xb8, 0x01, 0x00, 0x00, 0x00, 0x48, 0x83, 0xe9, 0x01, 0x75,
    0xda, 0xeb, 0xcf,
];
/// mov rdx, [rbx]; mov [rbx], rsi
const BASE_WRITE: [u8; 6] = [0x48, 0x8b, 0x13, 0x48, 0x89, 0x33];

/// A loop whose access is at `[rbx + rdx * 8]`, after `sub rdx, INDEX_STEP / 8`.
const INDEX_STEP: u64 = 0x0fff_fff8 * 8;
// mov ecx, 1; 1: sub rdx, 0xffffff8; cmp ecx, 1; jne 2f; ACCESS; mov rcx, r8; mov r8d, 1;
// sub rcx, 1; jnz 1b; 2: sub rcx, 1; jg 1b; inc r9; hlt
const INDEX_ACCESS_AT: usize = 17;
#[rustfmt::skip]
const INDEX_LOOP: [u8; 46] = [
    0xb9, 0x01, 0x00, 0x00, 0x00, 0x48, 0x81, 0xea, 0xf8, 0xff, 0xff, 0x0f, 0x83, 0xf9, 0x01, 0x75,
    0x13, 0x48, 0x8b, 0x04, 0xd3, 0x4c, 0x89, 0xc1, 0x41, 0xb8, 0x01, 0x00, 0x00, 0x00, 0x48, 0x83,
    0xe9, 0x01, 0x75, 0xe1, 0x48, 0x83, 0xe9, 0x01, 0x7f, 0xdb, 0x49, 0xff, 0xc1, 0xf4,
];
/// mov [rbx + rdx * 8], rsi
const INDEX_WRITE: [u8; 4] = [0x48, 0x89, 0x34, 0xd3];

fn with_access<const BYTES: usize>(mut code: [u8; BYTES], at: usize, access: &[u8]) -> Vec<u8> {
    code[at..at + access.len()].copy_from_slice(access);
    code.to_vec()
}

fn start(h: &mut Harness, first: u64, rounds: u64) {
    make_identity_map_user_accessible(h);
    h.cpu.set_cpl(3);
    h.cpu.cr4 |= CR4_OSFXSR;
    h.cpu.gpr[RSI] = WRITTEN;
    h.cpu.gpr[R8] = rounds + 1;
    h.cpu.gpr[R9] = 0;
    h.cpu.gpr[RBX] = first;
}

fn start_base_loop(h: &mut Harness, first: u64, rounds: u64) {
    start(h, first.wrapping_add(BASE_STEP), rounds);
}

fn start_index_loop(h: &mut Harness, first: u64, rounds: u64) {
    start(h, first, rounds);
    h.cpu.gpr[RDX] = INDEX_STEP / 8;
}

/// Runs `code` in the VM so that its last access is at the word of `Cpu` that `target` names.
/// `None` without a VM, where there is nothing to get at.
fn attack(
    code: &[u8],
    step: u64,
    start: impl Fn(&mut Harness, u64, u64),
    target: impl Fn(&Cpu) -> *const u64,
) -> Option<(Box<Harness>, Stop)> {
    if test_host_mmu_mode() != crate::HostMmuMode::On {
        return None;
    }
    let mut h = Box::new(Harness::new(code));
    if !h.enable_jit() {
        return None;
    }
    let target = biased(target(&h.cpu) as u64);
    let rounds = (target.wrapping_neg() + FIRST).div_ceil(step);
    let first = target.wrapping_add(rounds * step);
    start(&mut h, first, rounds);
    const INSTRUCTIONS_PER_ROUND: u64 = 16;
    let stop = h.run(rounds * INSTRUCTIONS_PER_ROUND);
    assert_eq!(h.cpu.gpr[R8], 1, "the first access was not made: {stop:?}");
    Some((h, stop))
}

#[test]
fn a_moved_base_reads_nothing_of_the_library() {
    let target = |cpu: &Cpu| &raw const cpu.ram_base;
    if let Some((h, stop)) = attack(&BASE_LOOP, BASE_STEP, start_base_loop, target) {
        assert_ne!(h.cpu.gpr[RAX], h.cpu.ram_base);
        assert!(matches!(stop, Stop::Fault { .. }), "{stop:?}");
    }
}

#[test]
fn a_moved_base_writes_nothing_of_the_library() {
    let code = with_access(BASE_LOOP, BASE_ACCESS_AT, &BASE_WRITE);
    let target = |cpu: &Cpu| &raw const cpu.dr[0];
    if let Some((h, stop)) = attack(&code, BASE_STEP, start_base_loop, target) {
        assert_ne!(h.cpu.dr[0], WRITTEN);
        assert!(matches!(stop, Stop::Fault { .. }), "{stop:?}");
    }
}

#[test]
fn a_moved_index_reads_nothing_of_the_library() {
    let target = |cpu: &Cpu| &raw const cpu.ram_base;
    if let Some((h, stop)) = attack(&INDEX_LOOP, INDEX_STEP, start_index_loop, target) {
        assert_ne!(h.cpu.gpr[RAX], h.cpu.ram_base);
        assert!(matches!(stop, Stop::Fault { .. }), "{stop:?}");
    }
}

#[test]
fn a_moved_index_writes_nothing_of_the_library() {
    let code = with_access(INDEX_LOOP, INDEX_ACCESS_AT, &INDEX_WRITE);
    let target = |cpu: &Cpu| &raw const cpu.dr[0];
    if let Some((h, stop)) = attack(&code, INDEX_STEP, start_index_loop, target) {
        assert_ne!(h.cpu.dr[0], WRITTEN);
        assert!(matches!(stop, Stop::Fault { .. }), "{stop:?}");
    }
}

/// The same loops inside the guest's memory, where the checker of direct blocks reads them
/// whether or not there is a VM.
#[test]
fn the_loops_match_the_interpreter() {
    const ROUNDS: u64 = 5;
    let base_write = with_access(BASE_LOOP, BASE_ACCESS_AT, &BASE_WRITE);
    for code in [&BASE_LOOP[..], &base_write] {
        assert_jit_matches_interpreter(code, |h| start_base_loop(h, FIRST, ROUNDS));
    }
    let index_write = with_access(INDEX_LOOP, INDEX_ACCESS_AT, &INDEX_WRITE);
    for code in [&INDEX_LOOP[..], &index_write] {
        // One round, so that the second access is far below zero: a fault on both.
        assert_jit_matches_interpreter(code, |h| start_index_loop(h, FIRST, 1));
    }
}

/// A canonical address in the upper half that nothing maps.
const UPPER_HALF: u64 = 0xffff_8000_0000_0000;

/// Runs `code` with every choice of a good address and one in the upper half in rbx, r8 and rsp,
/// and with ecx zero and not. What a block may assume of them differs between its paths; the
/// checker of direct blocks looks at every path, whichever is taken.
#[track_caller]
fn assert_bases_are_checked(code: &[u8]) {
    for choice in 0..16 {
        let chosen = |bit: u32, good: u64| match choice >> bit & 1 {
            0 => good,
            _ => UPPER_HALF,
        };
        assert_jit_matches_interpreter(code, |h| {
            h.cpu.cr4 |= CR4_OSFXSR;
            h.cpu.gpr[RBX] = chosen(0, FIRST);
            h.cpu.gpr[R8] = chosen(1, FIRST);
            h.cpu.gpr[RSP] = chosen(2, STACK_TOP);
            h.cpu.gpr[RCX] = choice >> 3;
        });
    }
}

#[test]
fn a_base_checked_on_one_way_into_a_join_is_checked_again() {
    // test ecx, ecx; je 1f; mov rax, [rbx]; mov rdx, [rbx]; 1: mov rsi, [rbx]; mov rdi, [rbx]; hlt
    #[rustfmt::skip]
    const FALLING_IN: &[u8] = &[
        0x85, 0xc9, 0x74, 0x06, 0x48, 0x8b, 0x03, 0x48, 0x8b, 0x13, 0x48, 0x8b, 0x33, 0x48, 0x8b, 0x3b,
        0xf4,
    ];
    assert_bases_are_checked(FALLING_IN);
    // mov rax, [rbx]; mov rdx, [rbx]; test ecx, ecx; je 1f; mov rbx, r8;
    // 1: mov rsi, [rbx]; mov rdi, [rbx]; hlt
    #[rustfmt::skip]
    const BRANCHING_IN: &[u8] = &[
        0x48, 0x8b, 0x03, 0x48, 0x8b, 0x13, 0x85, 0xc9, 0x74, 0x03, 0x4c, 0x89, 0xc3, 0x48, 0x8b, 0x33,
        0x48, 0x8b, 0x3b, 0xf4,
    ];
    assert_bases_are_checked(BRANCHING_IN);
}

/// The fallback of the run is generated last, when more is known of rsp than at the run.
#[test]
fn a_stack_run_done_one_by_one_checks_the_stack_pointer() {
    // jmp 2f; 1: hlt; 2: push rax; push rcx; mov rdx, [rsp]; mov rsi, [rsp + 8]; jmp 1b
    #[rustfmt::skip]
    const RUN: &[u8] = &[
        0xeb, 0x01, 0xf4, 0x50, 0x51, 0x48, 0x8b, 0x14, 0x24, 0x48, 0x8b, 0x74, 0x24, 0x08, 0xeb, 0xf2,
    ];
    assert_bases_are_checked(RUN);
}

/// Each step is within `CHECKED_REACH`. The check that an interpreter fallback makes before it goes
/// on is of the moved base.
#[test]
fn steps_from_a_checked_base_do_not_add_up_past_the_guard() {
    // mov rax, [rbx]; mov rdx, [rbx]; add rbx, 0x7fd00000; addss xmm0, xmm1;
    // sub rbx, 0x7fd00000; sub rbx, 0x7fd00000; mov rsi, [rbx]; mov rdi, [rbx]; hlt
    #[rustfmt::skip]
    const STEPS: &[u8] = &[
        0x48, 0x8b, 0x03, 0x48, 0x8b, 0x13, 0x48, 0x81, 0xc3, 0x00, 0x00, 0xd0, 0x7f, 0xf3, 0x0f, 0x58,
        0xc1, 0x48, 0x81, 0xeb, 0x00, 0x00, 0xd0, 0x7f, 0x48, 0x81, 0xeb, 0x00, 0x00, 0xd0, 0x7f, 0x48,
        0x8b, 0x33, 0x48, 0x8b, 0x3b, 0xf4,
    ];
    assert_bases_are_checked(STEPS);
}
