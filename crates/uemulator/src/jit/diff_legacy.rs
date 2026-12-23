//! Flat 32-bit protected mode (`JitMode::Flat32`, `docs/plans/42-legacy-jit.md`): every form
//! `helpers::legacy_inlinable` lets the generators lower runs here against the interpreter,
//! with and without paging, at low and high (above 2 GiB) addresses, with the 4 GiB wraps of
//! EIP, ESP and effective addresses, and next to the instructions that stay in the interpreter
//! or end the block. Snippets are `BITS=32 hack/asm.sh`.

use super::diff_tests::*;
use crate::cpu::legacy_support::{enter_protected32, enter_ring3, set_descriptor};
use crate::cpu::test_support::{FOUR_MIB, LegacyTables, PTE_P, PTE_W, descriptor};
use crate::cpu::{CR0_WP, CR4_OSFXSR, SEG_FS, SEG_GS, SEG_PRESENT, SEG_TYPE_READ_WRITE};
use crate::testkit::*;

/// A 4 MiB page above 2 GiB mapping the seeded scratch data, as a kernel's direct map would.
const HIGH_DATA: u64 = 0xc040_0000;
/// Where `paged_high_code` maps the snippet's pages a second time.
const HIGH_CODE: u64 = 0xc100_0000;
/// The last page below 4 GiB, mapped by every paged setup (to `TOP_PAGE_PHYS`).
const TOP_PAGE: u64 = 0xffff_f000;
const TOP_PAGE_PHYS: u64 = SCRATCH + 0x1_0000;
/// Pages of the snippet `paged_high_code` maps.
const CODE_PAGES: u64 = 4;
const PAGE_BYTES: u64 = 0x1000;
/// A data descriptor with base 0x1000 (4 GiB, writable), for leaving flat mode.
const BASED_DS: u16 = 0x70;
const BASED_DS_BASE: u32 = 0x1000;
const ACCESS_DATA: u8 = 0x92;
const FLAGS_BIG_PAGE: u8 = 0xc;
const FS_BASE: u64 = SCRATCH + 0x2000;
const GS_BASE: u64 = SCRATCH + 0x3000;
/// A Windows TEB-sized FS: one page.
const SMALL_LIMIT: u32 = 0xfff;
/// An FS base near the top of the address space, so offsets past 0x1000 wrap to low memory.
const WRAPPING_BASE: u64 = 0xffff_f000;

fn flat(h: &mut Harness) {
    seed_registers_and_memory(h);
    enter_protected32(h);
    // SSE enabled, as by any OS that uses it.
    h.cpu.cr4 |= CR4_OSFXSR;
}

/// 32-bit paging: all of RAM identity-mapped, `HIGH_DATA` and `TOP_PAGE`.
fn paged_tables(h: &mut Harness) -> LegacyTables {
    flat(h);
    let mut tables = LegacyTables::new(&mut h.cpu);
    // `LegacyTables::new` sets CR4 whole.
    h.cpu.cr4 |= CR4_OSFXSR;
    tables.identity_map(&mut h.cpu, HARNESS_RAM_BYTES as u64 >> 20);
    assert_eq!(SCRATCH % FOUR_MIB, 0);
    tables.map_4m(&mut h.cpu, HIGH_DATA, SCRATCH, PTE_P | PTE_W);
    tables.map_4k(
        &mut h.cpu,
        TOP_PAGE,
        TOP_PAGE_PHYS,
        PTE_P | PTE_W,
        PTE_P | PTE_W,
    );
    tables
}

fn paged(h: &mut Harness) {
    paged_tables(h);
}

fn flat_high_rsp(h: &mut Harness) {
    flat(h);
    h.cpu.gpr[RSP] |= 0x1234_5678_0000_0000;
}

fn paged_stack_at_zero(h: &mut Harness) {
    paged(h);
    h.cpu.gpr[RSP] = 0;
}

fn paged_high_code(h: &mut Harness) {
    let mut tables = paged_tables(h);
    let code_page = CODE_BASE & !(PAGE_BYTES - 1);
    for page in 0..CODE_PAGES {
        tables.map_4k(
            &mut h.cpu,
            HIGH_CODE + page * PAGE_BYTES,
            code_page + page * PAGE_BYTES,
            PTE_P | PTE_W,
            PTE_P | PTE_W,
        );
    }
    h.cpu.flush_tlb();
    h.cpu.rip = HIGH_CODE + (CODE_BASE - code_page);
}

fn flat_fs_base(h: &mut Harness) {
    flat(h);
    h.cpu.seg[SEG_FS].base = FS_BASE;
}

fn flat_fs_gs_bases(h: &mut Harness) {
    flat_fs_base(h);
    h.cpu.seg[SEG_GS].base = GS_BASE;
}

fn flat_small_fs(h: &mut Harness) {
    flat_fs_base(h);
    h.cpu.seg[SEG_FS].limit = SMALL_LIMIT;
}

fn flat_read_only_fs(h: &mut Harness) {
    flat_small_fs(h);
    h.cpu.seg[SEG_FS].flags &= !SEG_TYPE_READ_WRITE;
}

fn flat_null_fs(h: &mut Harness) {
    flat_fs_base(h);
    h.cpu.seg[SEG_FS].flags &= !SEG_PRESENT;
}

fn flat_wrapping_fs(h: &mut Harness) {
    flat(h);
    h.cpu.seg[SEG_FS].base = WRAPPING_BASE;
}

fn flat_based_ds(h: &mut Harness) {
    flat(h);
    set_descriptor(
        h,
        BASED_DS,
        descriptor(BASED_DS_BASE, 0xfffff, ACCESS_DATA, FLAGS_BIG_PAGE),
    );
    h.cpu.gdtr.limit = h.cpu.gdtr.limit.max(BASED_DS + 7);
}

/// Register ALU at 32 bits, every flag reader after it.
#[test]
fn register_alu_sets_the_flags_jcc_and_setcc_read() {
    // mov eax, 0x7fffffff; add eax, 1; mov ecx, eax; sub ecx, 3; xor edx, edx; adc edx, ecx; sbb
    // eax, edx; and eax, 0xf0f0; or ecx, 0x11; cmp eax, ecx; setl bl; setb bh; cmovg esi, ecx; test
    // eax, 0x80; setz dl; neg ecx; not edx; hlt
    let code = [
        0xb8, 0xff, 0xff, 0xff, 0x7f, 0x83, 0xc0, 0x01, 0x89, 0xc1, 0x83, 0xe9, 0x03, 0x31, 0xd2,
        0x11, 0xca, 0x19, 0xd0, 0x25, 0xf0, 0xf0, 0x00, 0x00, 0x83, 0xc9, 0x11, 0x39, 0xc8, 0x0f,
        0x9c, 0xc3, 0x0f, 0x92, 0xc7, 0x0f, 0x4f, 0xf1, 0xa9, 0x80, 0x00, 0x00, 0x00, 0x0f, 0x94,
        0xc2, 0xf7, 0xd9, 0xf7, 0xd2, 0xf4,
    ];
    check_with(&code, flat);
}

/// Byte registers 4..7 are ah..bh in 32-bit code.
#[test]
fn byte_registers_without_rex_are_ah_to_bh() {
    // mov eax, 0x11223344; mov ebx, 0x55667788; add ah, al; mov ch, ah; xor bl, ch; inc dh; dec ch;
    // movzx esi, bh; movsx edi, ah; hlt
    let code = [
        0xb8, 0x44, 0x33, 0x22, 0x11, 0xbb, 0x88, 0x77, 0x66, 0x55, 0x00, 0xc4, 0x88, 0xe5, 0x30,
        0xeb, 0xfe, 0xc6, 0xfe, 0xcd, 0x0f, 0xb6, 0xf7, 0x0f, 0xbe, 0xfc, 0xf4,
    ];
    check_with(&code, flat);
}

/// inc/dec r32 (40+r, 48+r), rewritten to ff /0 and /1, and the 16-bit form.
#[test]
fn one_byte_inc_and_dec_keep_the_carry() {
    // mov eax, 0x7fffffff; stc; inc eax; setc bl; seto bh; mov ecx, 0; dec ecx; adc esi, 0; mov edx,
    // 0xffff; inc dx; inc ebp; dec edi; hlt
    let code = [
        0xb8, 0xff, 0xff, 0xff, 0x7f, 0xf9, 0x40, 0x0f, 0x92, 0xc3, 0x0f, 0x90, 0xc7, 0xb9, 0x00,
        0x00, 0x00, 0x00, 0x49, 0x83, 0xd6, 0x00, 0xba, 0xff, 0xff, 0x00, 0x00, 0x66, 0x42, 0x45,
        0x4f, 0xf4,
    ];
    check_with(&code, flat);
}

/// Loads, stores, read-modify-writes, movzx/movsx and lea through 32-bit addressing.
#[test]
fn memory_operands_use_32_bit_addresses() {
    // mov ebx, 0x400100; mov ecx, 3; mov eax, [ebx+ecx*4+0x10]; mov [ebx+0x40], eax; add [ebx+0x44],
    // eax; movzx edx, byte ptr [ebx+5]; movsx esi, word ptr [ebx+6]; lea edi, [ebx+ecx*8-4]; sub
    // dword ptr [ebx+0x48], 0x1234; mov byte ptr [ebx+0x4c], 0x7f; mov word ptr [ebx+0x4e], 0x1357;
    // cmp [ebx+0x50], esi; sbb eax, [ebx+0x54]; hlt
    let code = [
        0xbb, 0x00, 0x01, 0x40, 0x00, 0xb9, 0x03, 0x00, 0x00, 0x00, 0x8b, 0x44, 0x8b, 0x10, 0x89,
        0x43, 0x40, 0x01, 0x43, 0x44, 0x0f, 0xb6, 0x53, 0x05, 0x0f, 0xbf, 0x73, 0x06, 0x8d, 0x7c,
        0xcb, 0xfc, 0x81, 0x6b, 0x48, 0x34, 0x12, 0x00, 0x00, 0xc6, 0x43, 0x4c, 0x7f, 0x66, 0xc7,
        0x43, 0x4e, 0x57, 0x13, 0x39, 0x73, 0x50, 0x1b, 0x43, 0x54, 0xf4,
    ];
    check_with(&code, flat);
}

/// Base plus displacement past 4 GiB, negative displacements and a wrapping lea.
#[test]
fn an_effective_address_wraps_at_4_gib() {
    // mov ebx, 0xfff00000; mov eax, [ebx+0x00500100]; mov [ebx+0x00500180], eax; mov ecx, 0x400200;
    // mov edx, [ecx-0x100]; lea esi, [ecx+0xfffff000]; lea edi, [ebx+ebx*2]; mov ebp, 0x80000000;
    // mov esi, [ebp+ebp+0x400000]; hlt
    let code = [
        0xbb, 0x00, 0x00, 0xf0, 0xff, 0x8b, 0x83, 0x00, 0x01, 0x50, 0x00, 0x89, 0x83, 0x80, 0x01,
        0x50, 0x00, 0xb9, 0x00, 0x02, 0x40, 0x00, 0x8b, 0x91, 0x00, 0xff, 0xff, 0xff, 0x8d, 0xb1,
        0x00, 0xf0, 0xff, 0xff, 0x8d, 0x3c, 0x5b, 0xbd, 0x00, 0x00, 0x00, 0x80, 0x8b, 0xb4, 0x2d,
        0x00, 0x00, 0x40, 0x00, 0xf4,
    ];
    check_with(&code, flat);
}

/// disp32-only operands above 2 GiB, as a kernel at 0xc0000000 uses them.
#[test]
fn absolute_addresses_above_2_gib_are_not_sign_extended() {
    // mov eax, [0xc0400100]; mov [0xc0400200], eax; add dword ptr [0xc0400204], 7; inc dword ptr
    // [0xc0400208]; movzx ecx, byte ptr [0xc040020c]; hlt
    let code = [
        0xa1, 0x00, 0x01, 0x40, 0xc0, 0xa3, 0x00, 0x02, 0x40, 0xc0, 0x83, 0x05, 0x04, 0x02, 0x40,
        0xc0, 0x07, 0xff, 0x05, 0x08, 0x02, 0x40, 0xc0, 0x0f, 0xb6, 0x0d, 0x0c, 0x02, 0x40, 0xc0,
        0xf4,
    ];
    check_with(&code, paged);
}

/// Base registers holding addresses above 2 GiB, with an index.
#[test]
fn base_registers_above_2_gib() {
    // mov ebx, 0xc0400000; mov eax, [ebx+0x100]; mov esi, 0xc0400300; mov [esi], eax; mov ecx, 0x40;
    // add [ebx+ecx*2], eax; lea edi, [ebx+ecx*4+0x10]; mov edx, [edi]; hlt
    let code = [
        0xbb, 0x00, 0x00, 0x40, 0xc0, 0x8b, 0x83, 0x00, 0x01, 0x00, 0x00, 0xbe, 0x00, 0x03, 0x40,
        0xc0, 0x89, 0x06, 0xb9, 0x40, 0x00, 0x00, 0x00, 0x01, 0x04, 0x4b, 0x8d, 0x7c, 0x8b, 0x10,
        0x8b, 0x17, 0xf4,
    ];
    check_with(&code, paged);
}

/// push/pop of registers and immediates, push esp and pop esp.
#[test]
fn push_and_pop_move_four_bytes() {
    // mov eax, 0x12345678; push eax; push 0x7f; push -2; push 0x12345; pop ebx; pop ecx; pop edx;
    // pop esi; push esp; pop edi; push eax; pop esp; hlt
    let code = [
        0xb8, 0x78, 0x56, 0x34, 0x12, 0x50, 0x6a, 0x7f, 0x6a, 0xfe, 0x68, 0x45, 0x23, 0x01, 0x00,
        0x5b, 0x59, 0x5a, 0x5e, 0x54, 0x5f, 0x50, 0x5c, 0xf4,
    ];
    check_with(&code, flat);
}

/// With RSP's upper half set, push and pop use ESP and clear the upper half.
#[test]
fn the_stack_ignores_the_upper_half_of_rsp() {
    // mov eax, 0x11111111; push eax; pop ebx; push ebx; hlt
    let code = [0xb8, 0x11, 0x11, 0x11, 0x11, 0x50, 0x5b, 0x53, 0xf4];
    check_with(&code, flat_high_rsp);
}

/// A push at ESP 0 writes below 4 GiB and leaves ESP 0xfffffffc; the pop wraps back to 0.
#[test]
fn esp_wraps_at_4_gib() {
    // mov eax, 0x55667788; push eax; mov ebx, [esp]; mov ecx, esp; pop edx; mov esi, esp; hlt
    let code = [
        0xb8, 0x88, 0x77, 0x66, 0x55, 0x50, 0x8b, 0x1c, 0x24, 0x89, 0xe1, 0x5a, 0x89, 0xe6, 0xf4,
    ];
    check_with(&code, paged_stack_at_zero);
}

/// Near call and ret, nested, and ret imm16 (stdcall).
#[test]
fn call_and_ret_push_four_byte_return_addresses() {
    // call f; push 1; push 2; call g; jmp done; f: mov eax, [esp]; call h; ret; h: add eax, 1; ret;
    // g: mov ecx, [esp+4]; mov edx, [esp+8]; ret 8; done: hlt
    let code = [
        0xe8, 0x0b, 0x00, 0x00, 0x00, 0x6a, 0x01, 0x6a, 0x02, 0xe8, 0x0f, 0x00, 0x00, 0x00, 0xeb,
        0x18, 0x8b, 0x04, 0x24, 0xe8, 0x01, 0x00, 0x00, 0x00, 0xc3, 0x83, 0xc0, 0x01, 0xc3, 0x8b,
        0x4c, 0x24, 0x04, 0x8b, 0x54, 0x24, 0x08, 0xc2, 0x08, 0x00, 0xf4,
    ];
    check_with(&code, flat);
}

/// An ebp frame and leave.
#[test]
fn leave_restores_esp_and_ebp() {
    // push ebp; mov ebp, esp; sub esp, 16; mov dword ptr [ebp-4], 9; mov eax, [ebp-4]; leave; pop
    // ecx; hlt
    let code = [
        0x55, 0x89, 0xe5, 0x83, 0xec, 0x10, 0xc7, 0x45, 0xfc, 0x09, 0x00, 0x00, 0x00, 0x8b, 0x45,
        0xfc, 0xc9, 0x59, 0xf4,
    ];
    check_with(&code, flat);
}

/// A counted loop, and forward branches taken and not taken.
#[test]
fn a_loop_runs_its_conditional_branch_inline() {
    // mov ecx, 10; xor eax, eax; l: add eax, ecx; dec ecx; jnz l; cmp eax, 55; je ok; mov eax, -1;
    // ok: cmp eax, 56; jae bad; jl small; bad: mov ebx, 1; small: jmp end; mov ebx, 2; end: hlt
    let code = [
        0xb9, 0x0a, 0x00, 0x00, 0x00, 0x31, 0xc0, 0x01, 0xc8, 0x49, 0x75, 0xfb, 0x83, 0xf8, 0x37,
        0x74, 0x05, 0xb8, 0xff, 0xff, 0xff, 0xff, 0x83, 0xf8, 0x38, 0x73, 0x02, 0x7c, 0x05, 0xbb,
        0x01, 0x00, 0x00, 0x00, 0xeb, 0x05, 0xbb, 0x02, 0x00, 0x00, 0x00, 0xf4,
    ];
    check_with(&code, flat);
}

/// The block runs at 0xc1000000+ (another mapping of the snippet's page): the pushed return address and the branch targets are that EIP.
#[test]
fn code_at_a_high_virtual_address_pushes_its_own_eip() {
    // call f; mov ebx, [0xc0400100]; hlt; f: mov eax, [esp]; ret
    let code = [
        0xe8, 0x07, 0x00, 0x00, 0x00, 0x8b, 0x1d, 0x00, 0x01, 0x40, 0xc0, 0xf4, 0x8b, 0x04, 0x24,
        0xc3,
    ];
    check_with(&code, paged_high_code);
}

/// Locked read-modify-writes and xchg/cmpxchg/xadd with 32-bit addresses.
#[test]
fn lock_xchg_cmpxchg_and_xadd_with_memory() {
    // mov ebx, 0x400100; mov eax, 1; lock xadd [ebx], eax; lock inc dword ptr [ebx+4]; mov ecx, 5;
    // xchg [ebx+8], ecx; mov eax, [ebx+12]; mov edx, 77; lock cmpxchg [ebx+12], edx; lock or byte
    // ptr [ebx+16], 0x80; lock sub word ptr [ebx+18], 3; hlt
    let code = [
        0xbb, 0x00, 0x01, 0x40, 0x00, 0xb8, 0x01, 0x00, 0x00, 0x00, 0xf0, 0x0f, 0xc1, 0x03, 0xf0,
        0xff, 0x43, 0x04, 0xb9, 0x05, 0x00, 0x00, 0x00, 0x87, 0x4b, 0x08, 0x8b, 0x43, 0x0c, 0xba,
        0x4d, 0x00, 0x00, 0x00, 0xf0, 0x0f, 0xb1, 0x53, 0x0c, 0xf0, 0x80, 0x4b, 0x10, 0x80, 0x66,
        0xf0, 0x83, 0x6b, 0x12, 0x03, 0xf4,
    ];
    check_with(&code, flat);
}

/// `lock` on a register destination, a compare or a one-byte inc, which is a REX in 64-bit code.
#[test]
fn an_illegal_lock_prefix_raises_ud() {
    let illegal: [&[u8]; 3] = [
        &[0xf0, 0x01, 0xd8], // lock add eax, ebx
        &[0xf0, 0x39, 0x03], // lock cmp [ebx], eax
        &[0xf0, 0x40],       // lock inc eax
    ];
    for instruction in illegal {
        // mov ebx, 0x400100; the instruction; inc edx; hlt
        let code = [&[0xbb, 0x00, 0x01, 0x40, 0x00], instruction, &[0x42, 0xf4]].concat();
        check_stop_with(&code, flat, fault(6, None));
    }
}

/// Shifts, imul, bt/bts, bsf/bsr, bswap, cdq, cwde, shld and cmovcc on registers and memory.
#[test]
fn shifts_multiplies_bit_operations_and_extensions() {
    // mov eax, 0x80000001; mov cl, 5; shl eax, cl; sar eax, 3; shr eax, 1; rol eax, 7; mov ebx,
    // 0x400100; imul edx, [ebx], 13; imul eax, ebx; bt eax, 3; bts dword ptr [ebx+4], 9; bsf esi,
    // eax; bsr edi, eax; bswap esi; cdq; cwde; shld eax, edx, 4; shrd [ebx+8], edx, cl; cmovs ebp,
    // eax; mov ecx, 100; xor edx, edx; mov eax, 12345; div ecx; hlt
    let code = [
        0xb8, 0x01, 0x00, 0x00, 0x80, 0xb1, 0x05, 0xd3, 0xe0, 0xc1, 0xf8, 0x03, 0xd1, 0xe8, 0xc1,
        0xc0, 0x07, 0xbb, 0x00, 0x01, 0x40, 0x00, 0x6b, 0x13, 0x0d, 0x0f, 0xaf, 0xc3, 0x0f, 0xba,
        0xe0, 0x03, 0x0f, 0xba, 0x6b, 0x04, 0x09, 0x0f, 0xbc, 0xf0, 0x0f, 0xbd, 0xf8, 0x0f, 0xce,
        0x99, 0x98, 0x0f, 0xa4, 0xd0, 0x04, 0x0f, 0xad, 0x53, 0x08, 0x0f, 0x48, 0xe8, 0xb9, 0x64,
        0x00, 0x00, 0x00, 0x31, 0xd2, 0xb8, 0x39, 0x30, 0x00, 0x00, 0xf7, 0xf1, 0xf4,
    ];
    check_with(&code, flat);
}

/// FS has a base: an operand through it next to flat ones.
#[test]
fn an_fs_operand_adds_its_base_between_flat_ones() {
    // mov ebx, 0x400100; mov eax, fs:[0x10]; add eax, [ebx]; mov fs:[0x20], eax; inc eax; hlt
    let code = [
        0xbb, 0x00, 0x01, 0x40, 0x00, 0x64, 0xa1, 0x10, 0x00, 0x00, 0x00, 0x03, 0x03, 0x64, 0xa3,
        0x20, 0x00, 0x00, 0x00, 0x40, 0xf4,
    ];
    check_with(&code, flat_fs_base);
}

/// FS and GS operands in every allowed shape: loads, stores, read-modify-writes, a locked one,
/// moffs, a scaled index, a byte store and a push from memory.
#[test]
fn fs_and_gs_operands_add_their_bases() {
    // mov eax, fs:[0x10]; add eax, fs:[0x14]; mov fs:[0x20], eax; add dword ptr fs:[0x24], 7;
    // lock add fs:[0x28], eax; inc dword ptr gs:[0x2c]; movzx ecx, byte ptr fs:[0x31];
    // mov edx, fs:[ecx*4+0x40]; mov eax, gs:[0x8]; mov fs:[0x40], dl; push dword ptr fs:[0x10];
    // pop esi; hlt
    let code = [
        0x64, 0xa1, 0x10, 0x00, 0x00, 0x00, 0x64, 0x03, 0x05, 0x14, 0x00, 0x00, 0x00, 0x64, 0xa3,
        0x20, 0x00, 0x00, 0x00, 0x64, 0x83, 0x05, 0x24, 0x00, 0x00, 0x00, 0x07, 0x64, 0xf0, 0x01,
        0x05, 0x28, 0x00, 0x00, 0x00, 0x65, 0xff, 0x05, 0x2c, 0x00, 0x00, 0x00, 0x64, 0x0f, 0xb6,
        0x0d, 0x31, 0x00, 0x00, 0x00, 0x64, 0x8b, 0x14, 0x8d, 0x40, 0x00, 0x00, 0x00, 0x65, 0xa1,
        0x08, 0x00, 0x00, 0x00, 0x64, 0x88, 0x15, 0x40, 0x00, 0x00, 0x00, 0x64, 0xff, 0x35, 0x10,
        0x00, 0x00, 0x00, 0x5e, 0xf4,
    ];
    check_with(&code, flat_fs_gs_bases);
    check_with(&code, flat_small_fs);
}

/// The last whole dword of a one-page FS is inline, a byte after it takes the interpreter (the
/// inline check covers 4 bytes), with a compare's flags waiting across both for the jcc.
#[test]
fn an_fs_operand_near_its_limit_keeps_the_flags_for_the_jcc() {
    // cmp eax, ebx; mov ecx, fs:[0xffc]; jz 1f; mov edx, 1; 1: cmp eax, eax;
    // movzx ecx, byte ptr fs:[0xffd]; jz 2f; mov esi, 1; 2: hlt
    let code = [
        0x39, 0xd8, 0x64, 0x8b, 0x0d, 0xfc, 0x0f, 0x00, 0x00, 0x74, 0x05, 0xba, 0x01, 0x00, 0x00,
        0x00, 0x39, 0xc0, 0x64, 0x0f, 0xb6, 0x0d, 0xfd, 0x0f, 0x00, 0x00, 0x74, 0x05, 0xbe, 0x01,
        0x00, 0x00, 0x00, 0xf4,
    ];
    check_with(&code, flat_small_fs);
}

/// The same byte offsets, with the instruction that takes the interpreter writing the flags itself:
/// what the inline path would have left for later must not replace the interpreter's.
#[test]
fn flags_of_an_fs_operand_near_its_limit_are_the_interpreters() {
    // mov al, 5; cmp al, fs:[0xffd]; hlt
    let compare = [0xb0, 0x05, 0x64, 0x3a, 0x05, 0xfd, 0x0f, 0x00, 0x00, 0xf4];
    // mov al, 5; test fs:[0xffe], al; setz bl; hlt
    let test = [
        0xb0, 0x05, 0x64, 0x84, 0x05, 0xfe, 0x0f, 0x00, 0x00, 0x0f, 0x94, 0xc3, 0xf4,
    ];
    // stc; mov eax, 0x7fffffff; adc al, fs:[0xfff]; jo 1f; mov esi, 1; 1: hlt
    let add_with_carry = [
        0xf9, 0xb8, 0xff, 0xff, 0xff, 0x7f, 0x64, 0x12, 0x05, 0xff, 0x0f, 0x00, 0x00, 0x70, 0x05,
        0xbe, 0x01, 0x00, 0x00, 0x00, 0xf4,
    ];
    for code in [&compare[..], &test, &add_with_carry] {
        check_with(code, flat_small_fs);
    }
    // cmp dword ptr fs:[0x10], 0x58; hlt: a read-only segment is never inline.
    let read_only = [0x64, 0x83, 0x3d, 0x10, 0x00, 0x00, 0x00, 0x58, 0xf4];
    check_with(&read_only, flat_read_only_fs);
}

/// A dword straddling FS's limit is #GP; a byte in the last 3 bytes is fine (through the
/// interpreter); a read-only FS takes loads and refuses stores; a null FS refuses both.
#[test]
fn fs_limit_type_and_presence_faults_match_the_interpreter() {
    // mov eax, fs:[0xffe]; hlt
    let straddle = [0x64, 0xa1, 0xfe, 0x0f, 0x00, 0x00, 0xf4];
    // mov al, fs:[0xfff]; mov fs:[0], eax; hlt
    let byte_then_store = [
        0x64, 0xa0, 0xff, 0x0f, 0x00, 0x00, 0x64, 0xa3, 0x00, 0x00, 0x00, 0x00, 0xf4,
    ];
    let faults = |code: &[u8], setup: fn(&mut Harness)| {
        let result = run_checked(code, setup);
        assert!(
            matches!(result.interpreter_stop, Stop::Fault { .. }),
            "{:?}",
            result.interpreter_stop
        );
    };
    faults(&straddle, flat_small_fs);
    check_with(&byte_then_store, flat_small_fs);
    faults(&byte_then_store, flat_read_only_fs);
    faults(&byte_then_store, flat_null_fs);
}

/// The base plus the offset wraps at 4 GiB.
#[test]
fn an_fs_linear_address_wraps_at_4_gib() {
    // mov eax, fs:[0x1010]; mov fs:[0x1014], eax; hlt
    let code = [
        0x64, 0xa1, 0x10, 0x10, 0x00, 0x00, 0x64, 0xa3, 0x14, 0x10, 0x00, 0x00, 0xf4,
    ];
    check_with(&code, flat_wrapping_fs);
}

/// Four bytes that are inside FS but whose linear address runs past 4 GiB: no limit is violated, so
/// the access goes on at 0 as the interpreter's does, or takes the page fault it takes.
#[test]
fn an_fs_operand_can_run_over_the_top_of_the_linear_addresses() {
    const FS_BASE: u64 = 0x1000;
    let codes: [&[u8]; 5] = [
        &[0x64, 0x8b, 0x07], // mov eax, fs:[edi]
        &[0x64, 0x89, 0x07], // mov fs:[edi], eax
        &[0x64, 0x01, 0x07], // add fs:[edi], eax
        &[0x64, 0xff, 0x37], // push dword ptr fs:[edi]
        &[0x64, 0x8f, 0x07], // pop dword ptr fs:[edi]
    ];
    let mut wrong = Vec::new();
    let (mut halted, mut second_page_faults) = (0, 0);
    for code in codes {
        for linear in 0xffff_fffcu64..=0xffff_ffff {
            for [top_mapped, bottom_mapped] in [[true, true], [false, true], [true, false]] {
                let snippet = [code, &[HLT]].concat();
                let result = run_serialized(&snippet, |h| {
                    let mut tables = paged_tables(h);
                    let flags = |mapped| if mapped { PTE_P | PTE_W } else { 0 };
                    let top = flags(top_mapped);
                    tables.map_4k(&mut h.cpu, TOP_PAGE, TOP_PAGE_PHYS, PTE_P | PTE_W, top);
                    tables.map_4m(&mut h.cpu, 0, 0, flags(bottom_mapped));
                    h.cpu.seg[SEG_FS].base = FS_BASE;
                    h.cpu.seg[SEG_FS].limit = u32::MAX;
                    h.cpu.flush_tlb();
                    h.cpu.gpr[RDI] = linear - FS_BASE;
                });
                match result.interpreter_stop {
                    Stop::Halted => halted += 1,
                    _ if top_mapped => second_page_faults += 1,
                    _ => {}
                }
                if let Some(difference) = difference_in(&result, HOT_RAM) {
                    wrong.push(format!(
                        "{code:02x?} {linear:#x} {top_mapped} {bottom_mapped}: {}",
                        &difference[..difference.len().min(160)]
                    ));
                }
            }
        }
    }
    assert!(halted > 0 && second_page_faults > 0);
    assert!(
        wrong.is_empty(),
        "{} wrong:\n{}",
        wrong.len(),
        wrong.join("\n")
    );
}

/// mov al/eax/ax with an absolute offset, with explicit DS and FS/GS overrides.
#[test]
fn moffs_moves_use_the_absolute_offset() {
    // mov eax, ds:[0x400100]; mov ds:[0x400108], eax; mov al, ds:[0x400111];
    // mov ds:[0x400109], al; mov eax, fs:[0x10]; mov gs:[0x20], eax; mov ax, ds:[0x400104]; hlt
    let code = [
        0x3e, 0xa1, 0x00, 0x01, 0x40, 0x00, 0x3e, 0xa3, 0x08, 0x01, 0x40, 0x00, 0x3e, 0xa0, 0x11,
        0x01, 0x40, 0x00, 0x3e, 0xa2, 0x09, 0x01, 0x40, 0x00, 0x64, 0xa1, 0x10, 0x00, 0x00, 0x00,
        0x65, 0xa3, 0x20, 0x00, 0x00, 0x00, 0x3e, 0x66, 0xa1, 0x04, 0x01, 0x40, 0x00, 0xf4,
    ];
    check_with(&code, flat_fs_gs_bases);
    check_with(&code, paged);
}

/// lea ignores its segment override, FS and GS included (gcc pads with `2e` lea).
#[test]
fn lea_ignores_segment_overrides() {
    // lea esi, cs:[esi]; lea eax, fs:[ebx+8]; lea ecx, gs:[0x10]; hlt
    let code = [
        0x2e, 0x8d, 0x36, 0x64, 0x8d, 0x43, 0x08, 0x65, 0x8d, 0x0d, 0x10, 0x00, 0x00, 0x00, 0xf4,
    ];
    check_with(&code, flat_fs_gs_bases);
}

/// bt with a register offset moves the address by the offset's dwords, and the sum wraps at
/// 4 GiB like any 32-bit offset: a negative offset from a low address lands in the top page.
#[test]
fn a_bit_test_register_offset_wraps_at_4_gib() {
    // mov ebx, 0x10; mov eax, -0x100; bt [ebx], eax; bts [ebx], eax; mov eax, 0x7f;
    // btc [ebx], eax; hlt
    let code = [
        0xbb, 0x10, 0x00, 0x00, 0x00, 0xb8, 0x00, 0xff, 0xff, 0xff, 0x0f, 0xa3, 0x03, 0x0f, 0xab,
        0x03, 0xb8, 0x7f, 0x00, 0x00, 0x00, 0x0f, 0xbb, 0x03, 0xf4,
    ];
    check_with(&code, paged);
}

/// call, jmp and push through a register and through memory (FS included) move 4-byte targets
/// and slots; at a high EIP too.
#[test]
fn indirect_calls_jumps_and_pushes_move_four_bytes() {
    // call L; L: pop ebx; lea eax, [ebx+t1-L]; call eax; lea ecx, [ebx+t2-L]; push ecx;
    // call dword ptr [esp]; pop ecx; lea edx, [ebx+t3-L]; push edx; push dword ptr [esp];
    // pop esi; mov fs:[0x10], edx; push dword ptr fs:[0x10]; pop eax; jmp dword ptr [esp];
    // t1: inc edi; ret; t2: add edi, 2; ret; t3: lea eax, [ebx+t4-L]; jmp eax; t4: hlt
    let code = [
        0xe8, 0x00, 0x00, 0x00, 0x00, 0x5b, 0x8d, 0x83, 0x31, 0x00, 0x00, 0x00, 0xff, 0xd0, 0x8d,
        0x8b, 0x33, 0x00, 0x00, 0x00, 0x51, 0xff, 0x14, 0x24, 0x59, 0x8d, 0x93, 0x37, 0x00, 0x00,
        0x00, 0x52, 0xff, 0x34, 0x24, 0x5e, 0x64, 0x89, 0x15, 0x10, 0x00, 0x00, 0x00, 0x64, 0xff,
        0x35, 0x10, 0x00, 0x00, 0x00, 0x58, 0xff, 0x24, 0x24, 0x47, 0xc3, 0x83, 0xc7, 0x02, 0xc3,
        0x8d, 0x83, 0x3f, 0x00, 0x00, 0x00, 0xff, 0xe0, 0xf4,
    ];
    check_with(&code, flat_fs_base);
    check_with(&code, paged_high_code);
}

/// movs, lods, stos, cmps and scas without rep at every size, forwards and backwards (DF read
/// at run time), with flags for setcc, jcc and an interpreted pushfd, and an FS source.
#[test]
fn string_instructions_step_by_their_size_in_either_direction() {
    // mov esi, 0x400100; mov edi, 0x400200; movsb; movsw; movsd; lodsb; lodsw; lodsd; stosb;
    // stosw; stosd; std; movsd; movsw; lodsb; stosw; cld; mov esi, 0x400100; mov edi, 0x400100;
    // cmpsb; setz al; cmpsw; setb ah; cmpsd; seta bl; scasb; setz bh; scasw; sets cl;
    // mov eax, ds:[0x400200]; mov edi, 0x400200; scasd; jz 1f; inc ecx; 1: cmpsb; pushfd;
    // pop edx; mov esi, 0x10; mov eax, fs:[0x10]; lodsd fs:[esi]; movsb fs:[esi]; hlt
    let code = [
        0xbe, 0x00, 0x01, 0x40, 0x00, 0xbf, 0x00, 0x02, 0x40, 0x00, 0xa4, 0x66, 0xa5, 0xa5, 0xac,
        0x66, 0xad, 0xad, 0xaa, 0x66, 0xab, 0xab, 0xfd, 0xa5, 0x66, 0xa5, 0xac, 0x66, 0xab, 0xfc,
        0xbe, 0x00, 0x01, 0x40, 0x00, 0xbf, 0x00, 0x01, 0x40, 0x00, 0xa6, 0x0f, 0x94, 0xc0, 0x66,
        0xa7, 0x0f, 0x92, 0xc4, 0xa7, 0x0f, 0x97, 0xc3, 0xae, 0x0f, 0x94, 0xc7, 0x66, 0xaf, 0x0f,
        0x98, 0xc1, 0x3e, 0xa1, 0x00, 0x02, 0x40, 0x00, 0xbf, 0x00, 0x02, 0x40, 0x00, 0xaf, 0x74,
        0x01, 0x41, 0xa6, 0x9c, 0x5a, 0xbe, 0x10, 0x00, 0x00, 0x00, 0x64, 0xa1, 0x10, 0x00, 0x00,
        0x00, 0x64, 0xad, 0x64, 0xa4, 0xf4,
    ];
    check_with(&code, flat_fs_base);
    check_with(&code, paged);
}

/// ESI and EDI wrap at 4 GiB, both ways.
#[test]
fn string_index_registers_wrap_at_4_gib() {
    // mov esi, 0xfffffffc; mov edi, 0xfffffff8; movsd; movsd; std; mov esi, 2; lodsw; lodsw;
    // lodsw; hlt
    let code = [
        0xbe, 0xfc, 0xff, 0xff, 0xff, 0xbf, 0xf8, 0xff, 0xff, 0xff, 0xa5, 0xa5, 0xfd, 0xbe, 0x02,
        0x00, 0x00, 0x00, 0x66, 0xad, 0x66, 0xad, 0x66, 0xad, 0xf4,
    ];
    check_with(&code, paged);
}

/// A movs whose store faults leaves ESI and EDI as they were.
#[test]
fn a_faulting_string_store_moves_neither_index() {
    // mov esi, 0x400100; mov edi, 0x80000000; movsd; hlt
    let code = [
        0xbe, 0x00, 0x01, 0x40, 0x00, 0xbf, 0x00, 0x00, 0x00, 0x80, 0xa5, 0xf4,
    ];
    let result = run_checked(&code, paged);
    assert!(matches!(
        result.interpreter_stop,
        Stop::Fault { vector: 14, .. }
    ));
}

/// Every memory form the allow-list admits, with an FS override and an absolute offset: at a low
/// offset (the inline path) and in the last bytes of a one-page FS (the interpreter fallback,
/// which finishes a byte or word access and faults a dword one). Catches a lowering that forms
/// its address twice or declines after forming it.
#[test]
fn every_allowed_memory_form_with_an_fs_override() {
    const INLINE_OFFSET: u32 = 0x10;
    const FALLBACK_OFFSET: u32 = SMALL_LIMIT - 1;
    // (encoding before the disp32 of a mod=00 rm=101 operand, bytes after it)
    let forms: &[(&[u8], &[u8])] = &[
        (&[0x01, 0x05], &[]),
        (&[0x03, 0x05], &[]),
        (&[0x11, 0x05], &[]),
        (&[0x39, 0x05], &[]),
        (&[0x85, 0x05], &[]),
        (&[0x87, 0x05], &[]),
        (&[0x88, 0x05], &[]),
        (&[0x8a, 0x05], &[]),
        (&[0x66, 0x89, 0x05], &[]),
        (&[0x0f, 0xb1, 0x05], &[]),
        (&[0x0f, 0xc1, 0x05], &[]),
        (&[0xf0, 0x0f, 0xc1, 0x05], &[]),
        (&[0xf0, 0x80, 0x05], &[0x09]),
        (&[0x0f, 0xa4, 0x05], &[0x03]),
        (&[0x0f, 0xad, 0x05], &[]),
        (&[0x0f, 0xba, 0x2d], &[0x05]),
        (&[0x0f, 0xa3, 0x05], &[]),
        (&[0x0f, 0x94, 0x05], &[]),
        (&[0x0f, 0x44, 0x05], &[]),
        (&[0x0f, 0xaf, 0x05], &[]),
        (&[0x6b, 0x05], &[0x07]),
        (&[0xf7, 0x35], &[]),
        (&[0xf7, 0x05], &[0x78, 0x56, 0x34, 0x12]),
        (&[0x0f, 0xbf, 0x05], &[]),
        (&[0x0f, 0xb6, 0x05], &[]),
        (&[0xc6, 0x05], &[0x5a]),
        (&[0xc7, 0x05], &[0x78, 0x56, 0x34, 0x12]),
        (&[0x80, 0x05], &[0x7f]),
        (&[0x81, 0x2d], &[0x78, 0x56, 0x34, 0x12]),
        (&[0x83, 0x3d], &[0x05]),
        (&[0xd1, 0x25], &[]),
        (&[0xc1, 0x25], &[0x03]),
        (&[0xd3, 0x2d], &[]),
        (&[0xfe, 0x05], &[]),
        (&[0xff, 0x0d], &[]),
        (&[0xf6, 0x1d], &[]),
        (&[0xf7, 0x15], &[]),
        (&[0xff, 0x35], &[]),
        (&[0x8d, 0x05], &[]),
    ];
    for (before, after) in forms {
        for (offset, setup) in [
            (INLINE_OFFSET, flat_fs_base as fn(&mut Harness)),
            (FALLBACK_OFFSET, flat_small_fs),
        ] {
            // cmp eax, ebx first, so a fallback that loses live host flags shows in setz.
            let code = [
                &[0x39, 0xd8, 0x64][..],
                before,
                &offset.to_le_bytes(),
                after,
                &[0x0f, 0x94, 0xc1, HLT],
            ]
            .concat();
            run_checked(&code, setup);
        }
    }
}

/// An interpreted FS store (past the inline limit check) into the next instruction of its own
/// block: the block must stop and the new instruction run.
#[test]
fn an_fs_store_through_the_fallback_into_its_own_block() {
    const NEXT_INSTRUCTION: u32 = 10;
    // xor eax, eax; mov byte ptr fs:[10], 0x40 (inc eax); nop; hlt
    let code = [
        0x31, 0xc0, 0x64, 0xc6, 0x05, 0x0a, 0x00, 0x00, 0x00, 0x40, 0x90, 0xf4,
    ];
    let result = check_with(&code, |h: &mut Harness| {
        flat(h);
        h.cpu.seg[SEG_FS].base = CODE_BASE;
        h.cpu.seg[SEG_FS].limit = NEXT_INSTRUCTION;
    });
    assert_eq!(result.interpreter.cpu.gpr[RAX], 1);
}

/// mov ds to a segment with a base, an access through it (interpreted), then back to the flat one.
#[test]
fn a_segment_load_ends_the_block_and_leaves_flat_mode() {
    // mov ax, 0x70; mov ds, ax; mov eax, [0x400100]; mov cx, 0x10; mov ds, cx; mov ebx, [0x400100];
    // push ds; pop es; mov edx, es:[0x400104]; hlt
    let code = [
        0x66, 0xb8, 0x70, 0x00, 0x66, 0x8e, 0xd8, 0xa1, 0x00, 0x01, 0x40, 0x00, 0x66, 0xb9, 0x10,
        0x00, 0x66, 0x8e, 0xd9, 0x8b, 0x1d, 0x00, 0x01, 0x40, 0x00, 0x66, 0x1e, 0x66, 0x07, 0x26,
        0x8b, 0x15, 0x04, 0x01, 0x40, 0x00, 0xf4,
    ];
    check_with(&code, flat_based_ds);
}

/// A store to an unmapped page faults with the right EIP, CR2 and error code.
#[test]
fn a_page_fault_in_a_block_reports_the_faulting_instruction() {
    // mov ebx, 0xd0000000; mov eax, 1; add eax, 2; mov [ebx+4], eax; hlt
    let code = [
        0xbb, 0x00, 0x00, 0x00, 0xd0, 0xb8, 0x01, 0x00, 0x00, 0x00, 0x83, 0xc0, 0x02, 0x89, 0x43,
        0x04, 0xf4,
    ];
    let result = run_checked(&code, paged);
    assert!(
        matches!(result.interpreter_stop, Stop::Fault { .. }),
        "{:?}",
        result.interpreter_stop
    );
}

/// A 4-byte load at 0xfffffffe crosses the flat limit: #GP(0), as the interpreter's limit check says.
#[test]
fn an_access_running_past_4_gib_is_a_general_protection_fault() {
    // mov ebx, 0xfffffffe; mov eax, 1; mov eax, [ebx]; hlt
    let code = [
        0xbb, 0xfe, 0xff, 0xff, 0xff, 0xb8, 0x01, 0x00, 0x00, 0x00, 0x8b, 0x03, 0xf4,
    ];
    let result = run_checked(&code, flat);
    assert!(
        matches!(result.interpreter_stop, Stop::Fault { .. }),
        "{:?}",
        result.interpreter_stop
    );
}

/// #DE from an inline div.
#[test]
fn divide_by_zero_faults_in_a_block() {
    // mov eax, 5; xor edx, edx; xor ecx, ecx; inc eax; div ecx; hlt
    let code = [
        0xb8, 0x05, 0x00, 0x00, 0x00, 0x31, 0xd2, 0x31, 0xc9, 0x40, 0xf7, 0xf1, 0xf4,
    ];
    let result = run_checked(&code, flat);
    assert!(
        matches!(result.interpreter_stop, Stop::Fault { .. }),
        "{:?}",
        result.interpreter_stop
    );
}

/// cli and sti at CPL 0 (sti ends the block), and pushfd's 4-byte image of IF going off and on.
#[test]
fn cli_sti_and_pushf_move_if() {
    // cli; pushfd; pop eax; sti; nop; pushfd; pop ebx; cli; pushfd; pop ecx; hlt
    let code = [
        0xfa, 0x9c, 0x58, 0xfb, 0x90, 0x9c, 0x5b, 0xfa, 0x9c, 0x59, 0xf4,
    ];
    check_with(&code, flat);
    check_with(&code, paged_stack_at_zero);
}

#[test]
fn xchg_of_byte_registers_reaches_the_high_bytes() {
    // mov eax, 0x11223344; mov ecx, 0x55667788; mov ebx, 0x99aabbcc; xchg al, ah; xchg cl, dh;
    // xchg bh, bl; xchg ch, ch; xchg dl, al; hlt
    let code = [
        0xb8, 0x44, 0x33, 0x22, 0x11, 0xb9, 0x88, 0x77, 0x66, 0x55, 0xbb, 0xcc, 0xbb, 0xaa, 0x99,
        0x86, 0xc4, 0x86, 0xce, 0x86, 0xfb, 0x86, 0xed, 0x86, 0xd0, 0xf4,
    ];
    check_with(&code, flat);
}

/// jecxz taken and not, and closing a loop.
#[test]
fn jecxz_branches_on_ecx() {
    // xor ecx, ecx; jecxz 1f; mov eax, 1; 1: mov ecx, 2; jecxz 2f; mov ebx, 3; 2: mov ecx, 5;
    // xor edx, edx; 3: add edx, ecx; dec ecx; jecxz 4f; jmp 3b; 4: hlt
    let code = [
        0x31, 0xc9, 0xe3, 0x05, 0xb8, 0x01, 0x00, 0x00, 0x00, 0xb9, 0x02, 0x00, 0x00, 0x00, 0xe3,
        0x05, 0xbb, 0x03, 0x00, 0x00, 0x00, 0xb9, 0x05, 0x00, 0x00, 0x00, 0x31, 0xd2, 0x01, 0xca,
        0x49, 0xe3, 0x02, 0xeb, 0xf9, 0xf4,
    ];
    check_with(&code, flat);
    check_with(&code, flat_high_rsp);
}

/// SSE moves with 32-bit addresses, movntps (Windows' page zeroing) included, and the #GP of
/// an unaligned one.
#[test]
fn sse_moves_use_32_bit_addresses() {
    // mov ebx, 0x400100; movaps xmm0, [ebx]; movntps [ebx+0x20], xmm0; movdqu xmm1, [ebx+3];
    // movntpd [ebx+0x40], xmm1; movups [ebx+0x51], xmm1; movdqa xmm2, [ebx+0x40];
    // movups xmm3, [ebx+0x51]; hlt
    let code = [
        0xbb, 0x00, 0x01, 0x40, 0x00, 0x0f, 0x28, 0x03, 0x0f, 0x2b, 0x43, 0x20, 0xf3, 0x0f, 0x6f,
        0x4b, 0x03, 0x66, 0x0f, 0x2b, 0x4b, 0x40, 0x0f, 0x11, 0x4b, 0x51, 0x66, 0x0f, 0x6f, 0x53,
        0x40, 0x0f, 0x10, 0x5b, 0x51, 0xf4,
    ];
    check_with(&code, flat);
    check_with(&code, paged);
    // mov ebx, 0x400100; movntps [ebx+8], xmm0; hlt
    let unaligned = [0xbb, 0x00, 0x01, 0x40, 0x00, 0x0f, 0x2b, 0x43, 0x08, 0xf4];
    let result = run_checked(&unaligned, flat);
    assert!(
        matches!(result.interpreter_stop, Stop::Fault { .. }),
        "{:?}",
        result.interpreter_stop
    );
}

/// movntdq and movntdqa with 32-bit addresses, and the #GP of an unaligned one.
#[test]
fn non_temporal_moves_use_32_bit_addresses() {
    // mov ebx, 0x400100; movntdqa xmm0, [ebx]; movntdq [ebx+0x20], xmm0; movntdq [ebx+0x30], xmm5;
    // movdqa xmm2, [ebx+0x30]; hlt
    let code = [
        0xbb, 0x00, 0x01, 0x40, 0x00, 0x66, 0x0f, 0x38, 0x2a, 0x03, 0x66, 0x0f, 0xe7, 0x43, 0x20,
        0x66, 0x0f, 0xe7, 0x6b, 0x30, 0x66, 0x0f, 0x6f, 0x53, 0x30, 0xf4,
    ];
    check_with(&code, flat);
    check_with(&code, paged);
    // mov ebx, 0x400100; movntdq [ebx+8], xmm0; hlt, then the same with movntdqa xmm0, [ebx+8]
    for unaligned in [
        [
            0xbb, 0x00, 0x01, 0x40, 0x00, 0x66, 0x0f, 0xe7, 0x43, 0x08, 0xf4, 0x90,
        ],
        [
            0xbb, 0x00, 0x01, 0x40, 0x00, 0x66, 0x0f, 0x38, 0x2a, 0x43, 0x08, 0xf4,
        ],
    ] {
        let result = run_checked(&unaligned, flat);
        assert!(
            matches!(result.interpreter_stop, Stop::Fault { .. }),
            "{:?}",
            result.interpreter_stop
        );
    }
}

/// cmovcc at 16 bits in 32-bit code: the low word moves or not, the upper half stays.
#[test]
fn word_cmovs_in_32_bit_code() {
    // mov eax, 0x11112222; mov ecx, 0x33334444; mov ebx, 0x400100; cmp eax, ecx; cmova ax, cx;
    // cmovb dx, [ebx+2]; test eax, eax; cmovnz si, ax; cmovz di, [ebx]; hlt
    let code = [
        0xb8, 0x22, 0x22, 0x11, 0x11, 0xb9, 0x44, 0x44, 0x33, 0x33, 0xbb, 0x00, 0x01, 0x40, 0x00,
        0x39, 0xc8, 0x66, 0x0f, 0x47, 0xc1, 0x66, 0x0f, 0x42, 0x53, 0x02, 0x85, 0xc0, 0x66, 0x0f,
        0x45, 0xf0, 0x66, 0x0f, 0x44, 0x3b, 0xf4,
    ];
    check_with(&code, flat);
    check_with(&code, paged);
}

/// ECX, ESI and EDI set for a string instruction, with garbage in their upper halves (which
/// compatibility mode keeps and the interpreter masks off).
fn flat_with_string_registers(h: &mut Harness, count: u64, source: u64, destination: u64) {
    flat(h);
    h.cpu.gpr[RCX] = 0xdead_beef_0000_0000 | count;
    h.cpu.gpr[RSI] = 0x1234_5678_0000_0000 | source;
    h.cpu.gpr[RDI] = 0x9abc_def0_0000_0000 | destination;
    h.cpu.gpr[RAX] |= 0x5555_0000_0000_0000;
}

/// rep movs and rep stos within a page inline, and everything else through the interpreter:
/// ECX = 0, an overlapping copy, DF set, more than `INLINE_REP_MAX_BYTES`, a page crossing.
#[test]
fn rep_moves_and_stores_use_32_bit_indexes() {
    // rep movsd; rep movsb; mov ecx, 7; rep stosb; mov ecx, 3; rep stosw;
    // mov esi, 0x400100; mov edi, 0x400101; mov ecx, 20; rep movsb; std; mov ecx, 3; rep movsd;
    // cld; mov ecx, 0x2000; mov edi, 0x400100; rep stosd; mov edi, 0x400ffe; mov ecx, 2;
    // rep stosw; mov esi, 0x400ffe; mov edi, 0x400200; mov ecx, 2; repne movsw; hlt
    let code = [
        0xf3, 0xa5, 0xf3, 0xa4, 0xb9, 0x07, 0x00, 0x00, 0x00, 0xf3, 0xaa, 0xb9, 0x03, 0x00, 0x00,
        0x00, 0xf3, 0x66, 0xab, 0xbe, 0x00, 0x01, 0x40, 0x00, 0xbf, 0x01, 0x01, 0x40, 0x00, 0xb9,
        0x14, 0x00, 0x00, 0x00, 0xf3, 0xa4, 0xfd, 0xb9, 0x03, 0x00, 0x00, 0x00, 0xf3, 0xa5, 0xfc,
        0xb9, 0x00, 0x20, 0x00, 0x00, 0xbf, 0x00, 0x01, 0x40, 0x00, 0xf3, 0xab, 0xbf, 0xfe, 0x0f,
        0x40, 0x00, 0xb9, 0x02, 0x00, 0x00, 0x00, 0xf3, 0x66, 0xab, 0xbe, 0xfe, 0x0f, 0x40, 0x00,
        0xbf, 0x00, 0x02, 0x40, 0x00, 0xb9, 0x02, 0x00, 0x00, 0x00, 0xf2, 0x66, 0xa5, 0xf4,
    ];
    let registers =
        |h: &mut Harness| flat_with_string_registers(h, 5, SCRATCH + 0x100, SCRATCH + 0x300);
    check_with(&code, registers);
    check_with(&code, |h: &mut Harness| {
        registers(h);
        let mut tables = LegacyTables::new(&mut h.cpu);
        h.cpu.cr4 |= CR4_OSFXSR;
        tables.identity_map(&mut h.cpu, HARNESS_RAM_BYTES as u64 >> 20);
    });
}

/// A rep movs that reads up to the top of the address space leaves ESI at 0, and a rep stos
/// or a repne scas that goes up to it EDI (the first two instructions put the top page in the TLB, without
/// which both would go to the interpreter).
#[test]
fn rep_strings_up_to_4_gib_wrap_their_indexes_to_zero() {
    // mov dword ptr [0xfffffff0], 0; mov eax, [0xfffffff8]; mov esi, 0xfffffff8;
    // mov edi, 0x400100; mov ecx, 2; rep movsd; mov edi, 0xfffffff0; mov ecx, 4; rep stosd; hlt
    let code = [
        0xc7, 0x05, 0xf0, 0xff, 0xff, 0xff, 0x00, 0x00, 0x00, 0x00, 0xa1, 0xf8, 0xff, 0xff, 0xff,
        0xbe, 0xf8, 0xff, 0xff, 0xff, 0xbf, 0x00, 0x01, 0x40, 0x00, 0xb9, 0x02, 0x00, 0x00, 0x00,
        0xf3, 0xa5, 0xbf, 0xf0, 0xff, 0xff, 0xff, 0xb9, 0x04, 0x00, 0x00, 0x00, 0xf3, 0xab, 0xf4,
    ];
    check_with(&code, paged);
    // mov dword ptr [0xfffffff0], 0; mov edi, 0xfffffff0; xor eax, eax; mov ecx, 4; rep stosd;
    // mov edi, 0xfffffff0; mov al, 0x5a; mov ecx, 16; repne scasb; hlt
    let scan = [
        0xc7, 0x05, 0xf0, 0xff, 0xff, 0xff, 0x00, 0x00, 0x00, 0x00, 0xbf, 0xf0, 0xff, 0xff, 0xff,
        0x31, 0xc0, 0xb9, 0x04, 0x00, 0x00, 0x00, 0xf3, 0xab, 0xbf, 0xf0, 0xff, 0xff, 0xff, 0xb0,
        0x5a, 0xb9, 0x10, 0x00, 0x00, 0x00, 0xf2, 0xae, 0xf4,
    ];
    check_with(&scan, paged);
}

/// repe/repne cmps and scas: ending on the count, on the compare, with ECX = 0 (the flags of
/// the cmp before survive), read by setcc and by a jcc, and running off a page (the interpreter
/// takes it whole). The first one runs on garbage-topped registers.
#[test]
fn rep_compares_and_scans_stop_where_the_interpreter_does() {
    // repe cmpsb; setz dl; mov edi, 0x400100; mov eax, 0x41424344; mov ecx, 4; rep stosd;
    // mov byte ptr [0x40010d], 0; mov edi, 0x400100; xor eax, eax; mov ecx, 0xffffffff;
    // repne scasb; setz al; mov esi, 0x400100; mov edi, 0x400100; mov ecx, 16; repe cmpsb;
    // jnz 1f; inc ebx; 1: mov esi, 0x400100; mov edi, 0x400104; mov ecx, 3; repe cmpsd;
    // setz bl; mov esi, 0x400100; mov edi, 0x400102; mov ecx, 5; repne cmpsw; sets bh;
    // mov ecx, 0; cmp al, 0x80; repe cmpsb; setb dl; sets dh; mov edi, 0x400f00; mov al, 0x41;
    // mov ecx, 0x100; rep stosb; mov edi, 0x400f00; mov ecx, 0x300; repe scasb; setz cl;
    // mov esi, 0x400ff8; mov edi, 0x400100; mov ecx, 0x40; repe cmpsb; std; mov ecx, 3;
    // repne scasd; cld; hlt
    let code = [
        0xf3, 0xa6, 0x0f, 0x94, 0xc2, 0xbf, 0x00, 0x01, 0x40, 0x00, 0xb8, 0x44, 0x43, 0x42, 0x41,
        0xb9, 0x04, 0x00, 0x00, 0x00, 0xf3, 0xab, 0xc6, 0x05, 0x0d, 0x01, 0x40, 0x00, 0x00, 0xbf,
        0x00, 0x01, 0x40, 0x00, 0x31, 0xc0, 0xb9, 0xff, 0xff, 0xff, 0xff, 0xf2, 0xae, 0x0f, 0x94,
        0xc0, 0xbe, 0x00, 0x01, 0x40, 0x00, 0xbf, 0x00, 0x01, 0x40, 0x00, 0xb9, 0x10, 0x00, 0x00,
        0x00, 0xf3, 0xa6, 0x75, 0x01, 0x43, 0xbe, 0x00, 0x01, 0x40, 0x00, 0xbf, 0x04, 0x01, 0x40,
        0x00, 0xb9, 0x03, 0x00, 0x00, 0x00, 0xf3, 0xa7, 0x0f, 0x94, 0xc3, 0xbe, 0x00, 0x01, 0x40,
        0x00, 0xbf, 0x02, 0x01, 0x40, 0x00, 0xb9, 0x05, 0x00, 0x00, 0x00, 0xf2, 0x66, 0xa7, 0x0f,
        0x98, 0xc7, 0xb9, 0x00, 0x00, 0x00, 0x00, 0x3c, 0x80, 0xf3, 0xa6, 0x0f, 0x92, 0xc2, 0x0f,
        0x98, 0xc6, 0xbf, 0x00, 0x0f, 0x40, 0x00, 0xb0, 0x41, 0xb9, 0x00, 0x01, 0x00, 0x00, 0xf3,
        0xaa, 0xbf, 0x00, 0x0f, 0x40, 0x00, 0xb9, 0x00, 0x03, 0x00, 0x00, 0xf3, 0xae, 0x0f, 0x94,
        0xc1, 0xbe, 0xf8, 0x0f, 0x40, 0x00, 0xbf, 0x00, 0x01, 0x40, 0x00, 0xb9, 0x40, 0x00, 0x00,
        0x00, 0xf3, 0xa6, 0xfd, 0xb9, 0x03, 0x00, 0x00, 0x00, 0xf2, 0xaf, 0xfc, 0xf4,
    ];
    let registers =
        |h: &mut Harness| flat_with_string_registers(h, 9, SCRATCH + 0x100, SCRATCH + 0x100);
    check_with(&code, registers);
    check_with(&code, |h: &mut Harness| {
        registers(h);
        h.cpu.gpr[RCX] |= 0x7f0;
    });
    check_with(&code, paged);
}

/// A repne scas whose destination is not mapped: the interpreter raises the #PF.
#[test]
fn a_rep_scan_of_an_unmapped_page_faults() {
    // mov edi, 0x80000000; mov ecx, 4; repne scasb; hlt
    let code = [
        0xbf, 0x00, 0x00, 0x00, 0x80, 0xb9, 0x04, 0x00, 0x00, 0x00, 0xf2, 0xae, 0xf4,
    ];
    let result = run_checked(&code, paged);
    assert!(matches!(
        result.interpreter_stop,
        Stop::Fault { vector: 14, .. }
    ));
}

/// IOPL 3 in EFLAGS, for a ring 3 popf that may load IF.
const IOPL_THREE: u64 = 3 << 12;

fn flat_ring3(h: &mut Harness) {
    flat(h);
    enter_ring3(h, STACK_TOP);
}

fn flat_ring3_iopl3(h: &mut Harness) {
    flat_ring3(h);
    h.cpu.eflags |= IOPL_THREE;
}

/// popfd loads every flag the privilege allows (IF at CPL <= IOPL, IOPL at CPL 0, never RF or
/// VM) and ends its block; the flags are read back by pushfd, setcc and a jcc.
#[test]
fn popf_loads_the_flags_the_privilege_allows() {
    // pushfd; pop eax; push 0x277ed5; popfd; pushfd; pop ebx; setc dl; seto dh; push 0; popfd;
    // pushfd; pop ecx; push 0x277ed5; popfd; jnz 1f; inc esi; 1: push eax; popfd; pushfd;
    // pop edi; hlt
    let code = [
        0x9c, 0x58, 0x68, 0xd5, 0x7e, 0x27, 0x00, 0x9d, 0x9c, 0x5b, 0x0f, 0x92, 0xc2, 0x0f, 0x90,
        0xc6, 0x6a, 0x00, 0x9d, 0x9c, 0x59, 0x68, 0xd5, 0x7e, 0x27, 0x00, 0x9d, 0x75, 0x01, 0x46,
        0x50, 0x9d, 0x9c, 0x5f, 0xf4,
    ];
    check_with(&code, flat);
    check_with(&code, paged_stack_at_zero);
    check_with(&code, flat_high_rsp);
    // hlt at CPL 3 is #GP(0).
    check_stop_with(&code, flat_ring3, fault(13, Some(0)));
    check_stop_with(&code, flat_ring3_iopl3, fault(13, Some(0)));
}

/// cmpxchg8b, with and without LOCK, matching and not, on garbage-topped edx:eax and ecx:ebx
/// (the seeded registers); a misaligned one goes to the interpreter.
#[test]
fn cmpxchg8b_compares_and_exchanges_8_bytes() {
    // cmpxchg8b [esi]; jz 1f; inc ebp; 1: lock cmpxchg8b [esi]; jnz 2f; inc ebp;
    // 2: cmpxchg8b [esi+8]; lock cmpxchg8b [esi+4]; cmpxchg8b [esi+0x10]; hlt
    let code = [
        0x0f, 0xc7, 0x0e, 0x74, 0x01, 0x45, 0xf0, 0x0f, 0xc7, 0x0e, 0x75, 0x01, 0x45, 0x0f, 0xc7,
        0x4e, 0x08, 0xf0, 0x0f, 0xc7, 0x4e, 0x04, 0x0f, 0xc7, 0x4e, 0x10, 0xf4,
    ];
    check_with(&code, flat);
    check_with(&code, paged);
}

/// Forms `legacy_inlinable` allows, each with its encoding: the aarch64 and WebAssembly
/// generators must lower them all.
#[cfg(any(target_arch = "aarch64", target_arch = "wasm32"))]
const LOWERED: &[(&str, &[u8])] = &[
    ("add eax, ebx", &[0x01, 0xd8]),
    ("add [ebx], eax", &[0x01, 0x03]),
    ("sub eax, [ebx+8]", &[0x2b, 0x43, 0x08]),
    ("mov eax, [ebx+ecx*4+8]", &[0x8b, 0x44, 0x8b, 0x08]),
    ("mov [ebx+4], eax", &[0x89, 0x43, 0x04]),
    ("lea eax, [ebx+esi*2+3]", &[0x8d, 0x44, 0x73, 0x03]),
    ("movzx eax, byte ptr [ebx]", &[0x0f, 0xb6, 0x03]),
    ("movsx eax, word ptr [ebx+2]", &[0x0f, 0xbf, 0x43, 0x02]),
    ("inc eax", &[0x40]),
    ("dec ecx", &[0x49]),
    ("inc dword ptr [ebx]", &[0xff, 0x03]),
    ("push eax", &[0x50]),
    ("pop edx", &[0x5a]),
    ("push 5", &[0x6a, 0x05]),
    ("jz 1f; 1:", &[0x74, 0x00]),
    ("shl eax, cl", &[0xd3, 0xe0]),
    ("imul eax, [ebx]", &[0x0f, 0xaf, 0x03]),
    ("cmovz eax, ebx", &[0x0f, 0x44, 0xc3]),
    ("setz al", &[0x0f, 0x94, 0xc0]),
    ("test eax, ebx", &[0x85, 0xd8]),
    ("cmp [ebx], eax", &[0x39, 0x03]),
    ("xchg eax, ecx", &[0x91]),
    ("cdq", &[0x99]),
    ("mov eax, 0x12345678", &[0xb8, 0x78, 0x56, 0x34, 0x12]),
    ("lock add [ebx], eax", &[0xf0, 0x01, 0x03]),
    ("mov ah, bh", &[0x88, 0xfc]),
    (
        "and dword ptr [ebx+12], 0xff",
        &[0x81, 0x63, 0x0c, 0xff, 0x00, 0x00, 0x00],
    ),
    ("call 1f; 1:", &[0xe8, 0x00, 0x00, 0x00, 0x00]),
    ("jmp 1f; 1:", &[0xeb, 0x00]),
    ("bt eax, 5", &[0x0f, 0xba, 0xe0, 0x05]),
    ("mov eax, fs:[ebx]", &[0x64, 0x8b, 0x03]),
    ("add gs:[ebx], eax", &[0x65, 0x01, 0x03]),
    ("mov eax, ds:[moffs]", &[0xa1, 0x00, 0x01, 0x40, 0x00]),
    ("mov ds:[moffs], al", &[0xa2, 0x00, 0x01, 0x40, 0x00]),
    ("lea esi, cs:[esi]", &[0x2e, 0x8d, 0x36]),
    ("push dword ptr [ebx]", &[0xff, 0x33]),
    ("movsb", &[0xa4]),
    ("movsw", &[0x66, 0xa5]),
    ("lodsd", &[0xad]),
    ("stosb", &[0xaa]),
    ("scasb", &[0xae]),
    ("cmpsd", &[0xa7]),
    ("cli", &[0xfa]),
    ("pushfd", &[0x9c]),
    ("xchg al, ah", &[0x86, 0xc4]),
    ("jecxz 1f; 1:", &[0xe3, 0x00]),
    ("movntps [ebx], xmm0", &[0x0f, 0x2b, 0x03]),
    ("movntdq [ebx], xmm0", &[0x66, 0x0f, 0xe7, 0x03]),
    ("movntdqa xmm1, [ebx]", &[0x66, 0x0f, 0x38, 0x2a, 0x0b]),
    ("cmovz ax, bx", &[0x66, 0x0f, 0x44, 0xc3]),
    ("cmovnz cx, [ebx]", &[0x66, 0x0f, 0x45, 0x0b]),
    ("movdqu xmm1, [ebx+3]", &[0xf3, 0x0f, 0x6f, 0x4b, 0x03]),
    ("pushfd; popfd", &[0x9c, 0x9d]),
    ("cmpxchg8b [ebx]", &[0x0f, 0xc7, 0x0b]),
    ("lock cmpxchg8b [ebx]", &[0xf0, 0x0f, 0xc7, 0x0b]),
    // mov ecx, 4; mov esi, 0x400100; mov edi, 0x400200; rep movsd
    (
        "rep movsd",
        &[
            0xb9, 0x04, 0x00, 0x00, 0x00, 0xbe, 0x00, 0x01, 0x40, 0x00, 0xbf, 0x00, 0x02, 0x40,
            0x00, 0xf3, 0xa5,
        ],
    ),
    // mov ecx, 3; mov edi, 0x400200; rep stosw
    (
        "rep stosw",
        &[
            0xb9, 0x03, 0x00, 0x00, 0x00, 0xbf, 0x00, 0x02, 0x40, 0x00, 0xf3, 0x66, 0xab,
        ],
    ),
    // mov ecx, 8; mov esi, 0x400100; mov edi, 0x400100; repe cmpsb
    (
        "repe cmpsb",
        &[
            0xb9, 0x08, 0x00, 0x00, 0x00, 0xbe, 0x00, 0x01, 0x40, 0x00, 0xbf, 0x00, 0x01, 0x40,
            0x00, 0xf3, 0xa6,
        ],
    ),
    // mov ecx, 0xffffffff; mov edi, 0x400100; mov al, [edi+5]; repne scasb
    (
        "repne scasb",
        &[
            0xb9, 0xff, 0xff, 0xff, 0xff, 0xbf, 0x00, 0x01, 0x40, 0x00, 0x8a, 0x47, 0x05, 0xf2,
            0xae,
        ],
    ),
];

/// Every form of `LOWERED`, run three times in flat 32-bit code, never reaches the interpreter:
/// a generator that declines one silently would still pass the differential cases. Only the
/// aarch64 and WebAssembly generators lower them (`helpers::LOWERS_LEGACY`).
#[cfg(any(target_arch = "aarch64", target_arch = "wasm32"))]
#[test]
fn the_allowed_forms_never_reach_the_interpreter() {
    const REPEATS: usize = 3;
    let mut missed = Vec::new();
    for (name, instruction) in LOWERED {
        // add dword ptr [ebx], 0; push eax; pop eax: the TLB has the data and stack pages for
        // writing before the form runs (a locked access with a TLB miss goes to the
        // interpreter, by design).
        let warm_up = [0x83, 0x03, 0x00, 0x50, 0x58];
        let code = [&warm_up[..], &instruction.repeat(REPEATS), &[HLT]].concat();
        let mut harness = Harness::new(&code);
        if !harness.enable_jit() {
            return;
        }
        flat(&mut harness);
        assert!(harness.cpu.uses_jit());
        harness.cpu.helper_histogram = Some(Default::default());
        let _generated_code_turn = crate::jit::serialize_jit_tests();
        assert_eq!(harness.run(1000), Stop::Halted, "{name}");
        // The `hlt` at the end is the one instruction that may go through the interpreter.
        let hlt = crate::cpu::decode::decode_in_mode(&[HLT], crate::cpu::decode::CodeMode::Bits32)
            .unwrap()
            .histogram_key();
        let histogram = harness.cpu.helper_histogram.as_ref().unwrap();
        if histogram.keys().any(|&key| key != hlt) {
            missed.push(*name);
        }
    }
    assert!(missed.is_empty(), "through the interpreter: {missed:?}");
}

/// The same physical bytes are different instructions in 64-bit and 32-bit code (`40` is a REX
/// prefix or `inc eax`): each mode gets its own block, in either order, and neither runs the
/// other's from the block map, the jump cache or the chain stub.
#[test]
fn the_same_bytes_compile_to_a_block_per_mode() {
    // 64-bit: rex nop; hlt. 32-bit: inc eax; nop; hlt.
    let code = [0x40, 0x90, HLT];
    let mut harness = Harness::new(&code);
    if !harness.enable_jit() {
        return;
    }
    let long_mode = (
        harness.cpu.seg,
        harness.cpu.cr0,
        harness.cpu.cr3,
        harness.cpu.cr4,
        harness.cpu.efer,
        harness.cpu.gdtr,
        harness.cpu.gpr[RSP],
    );
    let _generated_code_turn = crate::jit::serialize_jit_tests();
    let run_once = |harness: &mut Harness, flat32: bool| {
        if flat32 {
            enter_protected32(harness);
        } else {
            let (seg, cr0, cr3, cr4, efer, gdtr, rsp) = long_mode;
            let cpu = &mut harness.cpu;
            (cpu.seg, cpu.cr0, cpu.cr3, cpu.cr4, cpu.efer, cpu.gdtr) =
                (seg, cr0, cr3, cr4, efer, gdtr);
            cpu.gpr[RSP] = rsp;
            cpu.flush_tlb();
        }
        harness.cpu.rip = CODE_BASE;
        harness.cpu.halted = false;
        harness.cpu.gpr[RAX] = 0;
        assert!(harness.cpu.uses_jit());
        assert_eq!(harness.run(100), Stop::Halted);
        harness.cpu.gpr[RAX]
    };
    for flat32_first in [false, true] {
        // A fresh code cache for each order.
        harness.cpu.jit = crate::jit::Jit::new(true).map(Box::new);
        let first = run_once(&mut harness, flat32_first);
        let second = run_once(&mut harness, !flat32_first);
        let (in_64_bit, in_32_bit) = if flat32_first {
            (second, first)
        } else {
            (first, second)
        };
        assert_eq!(in_64_bit, 0, "64-bit code ran the 32-bit block");
        assert_eq!(in_32_bit, 1, "32-bit code ran the 64-bit block");
    }
}

/// Which operand faults first when both can, and that the other one's page is then left alone:
/// the interpreter checks both segment limits before it reads anything. `HOT_RAM` holds the page
/// tables, so their accessed and dirty bits are compared. In flat code the only offset past a limit is one whose
/// operand runs over 4 GiB. Each case is a new CPU, so the source's TLB entry is missing: with
/// it there, its accessed bit is already set.
#[test]
fn string_and_stack_instructions_fault_on_the_operand_the_interpreter_does() {
    const GOOD_DESTINATION: u64 = 0xd000_0000;
    const READ_ONLY: u64 = 0xd000_1000;
    const NOT_MAPPED: u64 = 0x8000_0000;
    /// Behind a 16-bit address (`67`).
    const LOW_WORD: u64 = 0xffff;
    let addresses = [
        HIGH_DATA + 0x100,
        GOOD_DESTINATION + 0x200,
        READ_ONLY + 0x300,
        NOT_MAPPED,
        0xffff_ffff,
        0xffff_fffe,
        0xffff_fffc,
    ];
    let mut codes: Vec<Vec<u8>> = Vec::new();
    for opcode in [0xa4u8, 0xa6, 0xaa, 0xac, 0xae] {
        for element in [vec![opcode], vec![0x66, opcode | 1], vec![opcode | 1]] {
            for prefix in [&[][..], &[0xf3], &[0xf2], &[0x64], &[0x36], &[0x67]] {
                codes.push([prefix, &element[..]].concat());
            }
        }
    }
    codes.push(vec![0xff, 0x36]); // push dword ptr [esi]
    codes.push(vec![0x8f, 0x07]); // pop dword ptr [edi]
    codes.push(vec![0x56]); // push esi
    codes.push(vec![0x5e]); // pop esi
    codes.push(vec![0xff, 0x16]); // call dword ptr [esi]
    codes.push(vec![0x9c]); // pushfd
    codes.push(vec![0x9d]); // popfd
    codes.push(vec![0xe8, 0, 0, 0, 0]); // call to the next instruction
    codes.push(vec![0xc3]); // ret
    codes.push(vec![0xc9]); // leave
    // Operands through SS, by default and by prefix, and one that is not.
    codes.push(vec![0x8b, 0x45, 0]); // mov eax, [ebp]
    codes.push(vec![0x89, 0x45, 0]); // mov [ebp], eax
    codes.push(vec![0xff, 0x75, 0]); // push dword ptr [ebp]
    codes.push(vec![0x36, 0x8b, 0x07]); // mov eax, ss:[edi]
    codes.push(vec![0x3e, 0x8b, 0x45, 0]); // mov eax, ds:[ebp]
    let mut wrong = Vec::new();
    let mut faults = [0; 256];
    for code in &codes {
        let stack = !matches!(code[code.len() - 1], 0xa4..=0xaf);
        for source in addresses {
            for destination in addresses {
                let snippet = [&[0x39, 0xd0], &code[..], &[0xf4]].concat(); // cmp eax, edx first
                let result = run_serialized(&snippet, |h| {
                    let mut tables = paged_tables(h);
                    for (page, flags) in [(GOOD_DESTINATION, PTE_P | PTE_W), (READ_ONLY, PTE_P)] {
                        let physical = SCRATCH + 0x2000 + (page & PAGE_BYTES);
                        tables.map_4k(&mut h.cpu, page, physical, PTE_P | PTE_W, flags);
                    }
                    h.cpu.cr0 |= CR0_WP;
                    h.cpu.seg[SEG_FS].base = 0;
                    h.cpu.seg[SEG_FS].limit = u32::MAX;
                    h.cpu.flush_tlb();
                    let mask = if code[0] == 0x67 { LOW_WORD } else { u64::MAX };
                    h.cpu.gpr[RCX] = 1;
                    h.cpu.gpr[RSI] = source & mask;
                    h.cpu.gpr[RDI] = destination & mask;
                    if stack {
                        // A push writes below ESP.
                        let push = if matches!(code[0], 0x8f | 0x5e | 0x9d | 0xc3) {
                            0
                        } else {
                            4
                        };
                        h.cpu.gpr[RSP] = destination.wrapping_add(push) & u32::MAX as u64;
                        h.cpu.gpr[RDI] = source;
                        h.cpu.gpr[RBP] = destination;
                    }
                });
                if let Stop::Fault { vector, .. } = result.interpreter_stop {
                    faults[vector as usize] += 1;
                }
                if let Some(difference) = difference_in(&result, HOT_RAM) {
                    wrong.push(format!(
                        "{code:02x?} {source:#x} {destination:#x}: {}",
                        &difference[..difference.len().min(160)]
                    ));
                }
            }
        }
    }
    assert!(faults[12] > 0 && faults[13] > 0 && faults[14] > 0);
    assert!(
        wrong.is_empty(),
        "{} wrong:\n{}",
        wrong.len(),
        wrong.join("\n")
    );
}
