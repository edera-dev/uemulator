//! Memory access paths: faults at every offset of a page, accesses that straddle a page
//! boundary, non-canonical and unbacked addresses, read-only pages, stack faults, and TLB refills.
//! The expected faults are derived from the page layout below (the architecture's rules), not
//! from what the interpreter returns; the JIT must also agree with the interpreter on the exact
//! state the fault leaves behind.

use super::diff_tests::*;
use crate::testkit::*;

const PAGE_BYTES: u64 = 4096;
const PTE_PRESENT: u64 = 1;
const PTE_WRITABLE: u64 = 2;
pub(super) const CR0_WRITE_PROTECT: u64 = 1 << 16;
/// A page table (free RAM) that maps the 2 MiB around `SCRATCH` with 4 KiB pages, so single pages
/// can be made absent or read-only. `boot::load` identity-maps everything with 2 MiB pages.
const PAGE_TABLE: u64 = 0x30_0000;
/// `boot::load` lays out PML4, PDPT and the first page directory back to back from `cr3`.
const FIRST_PAGE_DIRECTORY_OFFSET: u64 = 2 * PAGE_BYTES;
const PDE_BYTES: u64 = 8;
const HUGE_PAGE_SHIFT: u32 = 21;

/// Five consecutive pages of `SCRATCH` with different permissions, in address order.
pub(super) const RW_BEFORE_UNMAPPED: u64 = SCRATCH + 0x10_000;
const UNMAPPED: u64 = SCRATCH + 0x11_000;
const RW_AFTER_UNMAPPED: u64 = SCRATCH + 0x12_000;
pub(super) const READ_ONLY: u64 = SCRATCH + 0x13_000;
pub(super) const RW_AFTER_READ_ONLY: u64 = SCRATCH + 0x14_000;
pub(super) const LAYOUT_PAGES: [u64; 5] = [
    RW_BEFORE_UNMAPPED,
    UNMAPPED,
    RW_AFTER_UNMAPPED,
    READ_ONLY,
    RW_AFTER_READ_ONLY,
];

/// Page offsets worth trying: the start, an aligned qword inside, and every position within 8
/// bytes of the end, where 2/4/8-byte accesses straddle into the next page.
const PAGE_OFFSETS: [u64; 8] = [0, 8, 0xff8, 0xffb, 0xffc, 0xffd, 0xffe, 0xfff];

fn pte_address(linear: u64) -> usize {
    (PAGE_TABLE + (linear - (SCRATCH & !((1 << HUGE_PAGE_SHIFT) - 1))) / PAGE_BYTES * 8) as usize
}

/// 2 MiB frames of harness RAM that nothing else uses (above the stack, around the fake kernel
/// at 16 MiB). The TLB tests map linear windows onto them: identity-mapped RAM is too small to
/// sweep more pages than the TLB holds or to put eight pages in one slot.
const FREE_LARGE_FRAMES: [u64; 11] = [
    0x80_0000, 0xa0_0000, 0xc0_0000, 0xe0_0000, 0x120_0000, 0x140_0000, 0x160_0000, 0x180_0000,
    0x1a0_0000, 0x1c0_0000, 0x1e0_0000,
];
const PDE_LARGE_PAGE: u64 = 1 << 7;
/// Linear addresses this far apart share a TLB slot.
const TLB_SLOT_STRIDE: u64 = crate::cpu::TLB_ENTRIES_PER_MODE as u64 * PAGE_BYTES;
/// The window the sweeps walk through, one 2 MiB frame after another.
const SWEEP_WINDOW: u64 = 0x4000_0000;
const SWEEP_WINDOW_FRAMES: usize = 9;
/// Pages per half of a sweep; the two halves together visit more pages than the TLB has slots.
const SWEEP_HALF_PAGES: u64 = 2304;
const _: () = assert!(2 * SWEEP_HALF_PAGES > crate::cpu::TLB_ENTRIES_PER_MODE as u64);
const _: () = assert!(
    2 * SWEEP_HALF_PAGES * PAGE_BYTES <= SWEEP_WINDOW_FRAMES as u64 * (1 << HUGE_PAGE_SHIFT)
);
/// The conflict tests' pages: `TLB_SLOT_STRIDE` apart, one frame each.
const CONFLICT_WINDOW: u64 = 0x5000_0000;
const _: () = assert!(
    TLB_SLOT_STRIDE == 0x100_0000,
    "the conflict programs encode the stride"
);

/// Points the 2 MiB page-directory entry for `linear` (below 4 GiB, where `boot::load`'s page
/// directories are consecutive) at `frame`.
fn map_large(harness: &mut Harness, linear: u64, frame: u64) {
    let directory_entry =
        harness.cpu.cr3 + FIRST_PAGE_DIRECTORY_OFFSET + (linear >> HUGE_PAGE_SHIFT) * PDE_BYTES;
    harness.write_u64(
        directory_entry,
        frame | PTE_PRESENT | PTE_WRITABLE | PDE_LARGE_PAGE,
    );
}

fn sweep_window_setup(harness: &mut Harness) {
    seed_registers_and_memory(harness);
    for (index, frame) in FREE_LARGE_FRAMES[..SWEEP_WINDOW_FRAMES].iter().enumerate() {
        map_large(
            harness,
            SWEEP_WINDOW + ((index as u64) << HUGE_PAGE_SHIFT),
            *frame,
        );
    }
    harness.cpu.flush_tlb();
}

fn conflict_window_setup(harness: &mut Harness) {
    seed_registers_and_memory(harness);
    for (index, frame) in FREE_LARGE_FRAMES[..8].iter().enumerate() {
        map_large(
            harness,
            CONFLICT_WINDOW + index as u64 * TLB_SLOT_STRIDE,
            *frame,
        );
    }
    harness.cpu.flush_tlb();
}

/// Replaces the 2 MiB mapping that covers `SCRATCH` by a page table with identical translations,
/// then edits individual entries.
fn map_scratch_with_small_pages(harness: &mut Harness) {
    let region_base = SCRATCH & !((1 << HUGE_PAGE_SHIFT) - 1);
    for page in 0..PAGE_BYTES / 8 {
        let entry = (region_base + page * PAGE_BYTES) | PTE_PRESENT | PTE_WRITABLE;
        harness.write_u64(PAGE_TABLE + page * 8, entry);
    }
    let directory_entry =
        harness.cpu.cr3 + FIRST_PAGE_DIRECTORY_OFFSET + (SCRATCH >> HUGE_PAGE_SHIFT) * PDE_BYTES;
    harness.write_u64(directory_entry, PAGE_TABLE | PTE_PRESENT | PTE_WRITABLE);
}

fn set_page_flags(harness: &mut Harness, linear: u64, flags: u64) {
    let entry = (linear & !(PAGE_BYTES - 1)) | flags;
    harness.cpu.ram[pte_address(linear)..][..8].copy_from_slice(&entry.to_le_bytes());
}

/// Seeds registers and memory, maps the layout pages, and gives each page distinct contents.
pub(super) fn layout_setup(harness: &mut Harness) {
    seed_registers_and_memory(harness);
    map_scratch_with_small_pages(harness);
    set_page_flags(harness, UNMAPPED, 0);
    set_page_flags(harness, READ_ONLY, PTE_PRESENT);
    harness.cpu.cr0 |= CR0_WRITE_PROTECT;
    for (index, page) in LAYOUT_PAGES.iter().enumerate() {
        let pattern: Vec<u8> = (0..PAGE_BYTES)
            .map(|byte| {
                (byte as u8)
                    .wrapping_mul(7)
                    .wrapping_add(index as u8 * 0x31)
            })
            .collect();
        harness.write(*page, &pattern);
    }
    harness.cpu.flush_tlb();
}

#[derive(Clone, Copy, PartialEq)]
enum Permission {
    ReadWrite,
    Absent,
    ReadOnly,
}

fn permission(linear: u64) -> Permission {
    match linear & !(PAGE_BYTES - 1) {
        UNMAPPED => Permission::Absent,
        READ_ONLY => Permission::ReadOnly,
        _ => Permission::ReadWrite,
    }
}

/// The page fault the architecture raises for a `size`-byte access at `address`: error code and
/// CR2. The pages are checked in address order and a straddling access reports the first page
/// that fails, with CR2 at the first byte of that page (or the access address on the first).
fn expected_page_fault(address: u64, size: u64, writes: bool) -> Option<(u32, u64)> {
    let first_page = address & !(PAGE_BYTES - 1);
    let last_page = (address + size - 1) & !(PAGE_BYTES - 1);
    for page in [first_page, last_page] {
        let faulting_address = address.max(page);
        match permission(page) {
            Permission::Absent => return Some((if writes { 2 } else { 0 }, faulting_address)),
            Permission::ReadOnly if writes => return Some((3, faulting_address)),
            _ => {}
        }
        if first_page == last_page {
            break;
        }
    }
    None
}

struct Access {
    code: &'static [u8],
    /// Bytes of `code` before the instruction that touches memory (setup instructions).
    leading_bytes: u64,
    size: u64,
    writes: bool,
}

/// Runs prelude, the access with `rsi = address`, epilogue on both engines and checks the
/// outcome against the page layout.
#[track_caller]
fn check_access(access: &Access, address: u64) {
    let code = [&PRELUDE[..], access.code, &EPILOGUE[..]].concat();
    let result = run_checked(&code, |harness| {
        layout_setup(harness);
        harness.cpu.gpr[RSI] = address;
    });
    let fault_expectation = expected_page_fault(address, access.size, access.writes);
    let context = format!(
        "access {:02x?} at {address:#x}: {}",
        access.code,
        result.interpreter.cpu.dump_regs()
    );
    let interpreter = &result.interpreter;
    match fault_expectation {
        None => {
            assert_eq!(result.interpreter_stop, Stop::Halted, "{context}");
            assert_eq!(interpreter.cpu.gpr[R11], SEED_GPRS_R11 + 1, "epilogue ran");
        }
        Some((error_code, cr2)) => {
            assert_eq!(
                result.interpreter_stop,
                fault(14, Some(error_code)),
                "{context}"
            );
            assert_eq!(interpreter.cpu.cr2, cr2, "{context}");
            assert_eq!(
                interpreter.cpu.rip,
                CODE_BASE + PRELUDE.len() as u64 + access.leading_bytes,
                "rip stays on the faulting instruction: {context}"
            );
            assert_eq!(interpreter.cpu.gpr[R9], SEED_GPRS_R9 + 1, "prelude ran");
            assert_eq!(
                interpreter.cpu.gpr[R11], SEED_GPRS_R11,
                "epilogue did not run"
            );
            if access.writes {
                let mut untouched = Harness::new(&code);
                layout_setup(&mut untouched);
                for page in LAYOUT_PAGES {
                    assert_eq!(
                        interpreter.read(page, PAGE_BYTES as usize),
                        untouched.read(page, PAGE_BYTES as usize),
                        "a faulting store must not modify memory (page {page:#x}): {context}"
                    );
                }
            }
        }
    }
}

const SEED_GPRS_R9: u64 = 1;
const SEED_GPRS_R11: u64 = 0x8000_0000;

fn all_layout_addresses() -> Vec<u64> {
    LAYOUT_PAGES
        .iter()
        .flat_map(|page| PAGE_OFFSETS.iter().map(move |offset| page + offset))
        .collect()
}

macro_rules! access_tests {
    ($($name:ident => ($code:expr, $leading:expr, $size:expr, $writes:expr),)*) => {
        $(#[test]
        fn $name() {
            let access = Access { code: &$code, leading_bytes: $leading, size: $size, writes: $writes };
            for address in all_layout_addresses() {
                check_access(&access, address);
            }
        })*
    };
}

access_tests! {
    load_byte_at_every_page_offset => (LOAD_BYTE, 0, 1, false),
    load_word_at_every_page_offset => (LOAD_WORD, 0, 2, false),
    load_dword_at_every_page_offset => (LOAD_DWORD, 0, 4, false),
    load_qword_at_every_page_offset => (LOAD_QWORD, 0, 8, false),
    movzx_word_load_at_every_page_offset => (MOVZX_WORD, 0, 2, false),
    movsx_byte_load_at_every_page_offset => (MOVSX_BYTE, 0, 1, false),
    add_from_memory_at_every_page_offset => (ADD_FROM_MEMORY_QWORD, 0, 8, false),
    cmp_memory_operand_at_every_page_offset => (CMP_MEMORY_DWORD, 0, 4, false),
    test_memory_operand_at_every_page_offset => (TEST_MEMORY_BYTE, 0, 1, false),
    high_byte_load_at_every_page_offset => (MOVZX_FROM_MEMORY_BYTE_TO_HIGH_REGISTER, 0, 1, false),
    store_byte_at_every_page_offset => (STORE_BYTE, 0, 1, true),
    store_word_at_every_page_offset => (STORE_WORD, 0, 2, true),
    store_dword_at_every_page_offset => (STORE_DWORD, 0, 4, true),
    store_qword_at_every_page_offset => (STORE_QWORD, 0, 8, true),
    store_immediate_dword_at_every_page_offset => (STORE_IMM_DWORD, 0, 4, true),
    store_immediate_qword_at_every_page_offset => (STORE_IMM_QWORD, 0, 8, true),
    store_high_byte_register_at_every_page_offset => (STORE_HIGH_BYTE_REGISTER, 0, 1, true),
    stosq_at_every_page_offset => (STOSQ_TO_RSI, 3, 8, true),
    setcc_to_memory_at_every_page_offset => (SETE_TO_MEMORY, 0, 1, true),
    pop_to_memory_at_every_page_offset => (POP_MEMORY, 0, 8, true),
    push_memory_at_every_page_offset => (PUSH_MEMORY_QWORD, 0, 8, false),
    cmov_from_memory_at_every_page_offset => (CMOVNE_FROM_MEMORY_DWORD, 0, 4, false),
    imul_from_memory_at_every_page_offset => (IMUL_FROM_MEMORY_DWORD, 0, 4, false),
    imul_immediate_from_memory_at_every_page_offset => (IMUL_IMMEDIATE_FROM_MEMORY_QWORD, 0, 8, false),
    test_immediate_memory_byte_at_every_page_offset => (TEST_IMMEDIATE_MEMORY_BYTE, 0, 1, false),
}

/// Read-modify-write instructions: the access is a write for permission purposes, and a straddling
/// one must not leave half of its result behind. Only the engines' agreement is checked, plus
/// that the fault is a page fault exactly when some page is absent or read-only.
macro_rules! read_modify_write_tests {
    ($($name:ident => ($code:expr, $size:expr),)*) => {
        $(#[test]
        fn $name() {
            for address in all_layout_addresses() {
                let code = [&PRELUDE[..], &$code[..], &EPILOGUE[..]].concat();
                let result = run_checked(&code, |harness| {
                    layout_setup(harness);
                    harness.cpu.gpr[RSI] = address;
                });
                let faults = expected_page_fault(address, $size, true).is_some();
                match result.interpreter_stop {
                    Stop::Halted => assert!(!faults, "{address:#x} should fault"),
                    Stop::Fault { vector: 14, .. } => assert!(faults, "{address:#x} must not fault"),
                    ref other => panic!("{address:#x}: {other:?}"),
                }
            }
        })*
    };
}

read_modify_write_tests! {
    add_to_memory_at_every_page_offset => (ADD_TO_MEMORY_QWORD, 8),
    inc_memory_at_every_page_offset => (INC_MEMORY_DWORD, 4),
    xchg_memory_at_every_page_offset => (XCHG_MEMORY_DWORD, 4),
    cmpxchg_memory_at_every_page_offset => (CMPXCHG_MEMORY_QWORD, 8),
    lock_add_memory_at_every_page_offset => (LOCK_ADD_MEMORY_WORD, 2),
    shl_memory_at_every_page_offset => (SHL_MEMORY_QWORD, 8),
    adc_memory_at_every_page_offset => (ADC_MEMORY_DWORD, 4),
    neg_memory_at_every_page_offset => (NEG_MEMORY_WORD, 2),
    not_memory_at_every_page_offset => (NOT_MEMORY_BYTE, 1),
    bts_memory_at_every_page_offset => (BTS_MEMORY_IMM, 8),
    add_register_to_memory_byte_at_every_page_offset => (ADD_REGISTER_TO_MEMORY_BYTE, 1),
    add_high_register_to_memory_byte_at_every_page_offset => (ADD_HIGH_REGISTER_TO_MEMORY_BYTE, 1),
    or_immediate_to_memory_word_at_every_page_offset => (OR_IMMEDIATE_TO_MEMORY_WORD, 2),
    xor_register_to_memory_word_at_every_page_offset => (XOR_REGISTER_TO_MEMORY_WORD, 2),
    sub_immediate_from_memory_dword_at_every_page_offset => (SUB_IMMEDIATE_FROM_MEMORY_DWORD, 4),
    and_immediate_to_memory_byte_at_every_page_offset => (AND_IMMEDIATE_TO_MEMORY_BYTE, 1),
    inc_memory_byte_at_every_page_offset => (INC_MEMORY_BYTE, 1),
    dec_memory_word_at_every_page_offset => (DEC_MEMORY_WORD, 2),
    shr_immediate_memory_dword_at_every_page_offset => (SHR_IMMEDIATE_MEMORY_DWORD, 4),
    sar_cl_memory_qword_at_every_page_offset => (SAR_CL_MEMORY_QWORD, 8),
    neg_memory_dword_at_every_page_offset => (NEG_MEMORY_DWORD, 4),
    not_memory_qword_at_every_page_offset => (NOT_MEMORY_QWORD, 8),
}

/// cmpxchg8b: the engines must agree at every offset. Whether a failed comparison still counts as
/// a write for permission purposes is not asserted (see the report notes).
#[test]
fn cmpxchg8b_at_every_page_offset_agrees_between_engines() {
    for address in all_layout_addresses() {
        let code = [&PRELUDE[..], &CMPXCHG8B_MEMORY[..], &EPILOGUE[..]].concat();
        run_checked(&code, |harness| {
            layout_setup(harness);
            harness.cpu.gpr[RSI] = address;
        });
    }
}

#[test]
fn a_write_to_a_read_only_page_succeeds_when_cr0_wp_is_clear() {
    let code = [&PRELUDE[..], &STORE_QWORD[..], &EPILOGUE[..]].concat();
    let result = check_with(&code, |harness| {
        layout_setup(harness);
        harness.cpu.cr0 &= !CR0_WRITE_PROTECT;
        harness.cpu.gpr[RSI] = READ_ONLY + 0x20;
    });
    assert_eq!(
        result.interpreter.read_u64(READ_ONLY + 0x20),
        SEED_RAX,
        "supervisor writes ignore the read-only bit without CR0.WP"
    );
}

/// A page table entry gains the right to write and another frame, without INVLPG: the TLB still has
/// the old one until a store walks. The loads around it share a probe, whose host address the
/// second one must not use any more.
#[test]
fn a_walk_for_a_store_moves_the_page_under_a_shared_probe() {
    // mov rax, [rdi] (fills the TLB entry, which a shared probe has to find); mov rax, [rsi]
    // mov [rbx], rcx; mov [rdi+8], rdx; mov r8, [rsi+8]; hlt
    const REMAP_BETWEEN_LOADS: [u8; 18] = [
        0x48, 0x8b, 0x07, 0x48, 0x8b, 0x06, 0x48, 0x89, 0x0b, 0x48, 0x89, 0x57, 0x08, 0x4c, 0x8b,
        0x46, 0x08, 0xf4,
    ];
    const STORED: u64 = 0x0123_4567_89ab_cdef;
    let result = check_with(&REMAP_BETWEEN_LOADS, |harness| {
        layout_setup(harness);
        harness.cpu.gpr[RSI] = READ_ONLY + 0x40;
        harness.cpu.gpr[RDI] = READ_ONLY + 0x40;
        harness.cpu.gpr[RBX] = pte_address(READ_ONLY) as u64;
        harness.cpu.gpr[RCX] = RW_AFTER_READ_ONLY | PTE_PRESENT | PTE_WRITABLE;
        harness.cpu.gpr[RDX] = STORED;
    });
    assert_eq!(result.interpreter.cpu.gpr[8], STORED);
}

/// mulx writes two registers, by a path of its own in the generators. An address through either is
/// a new one, which a host address held for the old value must not serve.
#[test]
fn an_address_register_written_by_mulx_is_a_new_address() {
    const OLD: u64 = RW_BEFORE_UNMAPPED + 0x40;
    const NEW: u64 = RW_AFTER_UNMAPPED + 0x40;
    // (mulx, rdx, r10): the half of the product that goes to rbx is NEW.
    let cases: [([u8; 5], u64, u64); 4] = [
        // mulx rbx, r9, r10
        ([0xc4, 0xc2, 0xb3, 0xf6, 0xda], 1 << 32, NEW << 32),
        // mulx r9, rbx, r10
        ([0xc4, 0x42, 0xe3, 0xf6, 0xca], 1, NEW),
        // mulx ebx, r9d, r10d
        ([0xc4, 0xc2, 0x33, 0xf6, 0xda], 1 << 31, NEW << 1),
        // mulx r9d, ebx, r10d
        ([0xc4, 0x42, 0x63, 0xf6, 0xca], 1, NEW),
    ];
    for (mulx, multiplicand, multiplier) in cases {
        // mov rax, [rdi] (fills the TLB entry, which a shared probe has to find)
        // mov rax, [rbx]; mov rcx, [rbx+8]; mulx; mov r8, [rbx]; hlt
        let code = [
            &[0x48, 0x8b, 0x07, 0x48, 0x8b, 0x03, 0x48, 0x8b, 0x4b, 0x08][..],
            &mulx,
            &[0x4c, 0x8b, 0x03, 0xf4],
        ]
        .concat();
        let result = check_with(&code, |harness| {
            layout_setup(harness);
            harness.cpu.gpr[RDI] = OLD;
            harness.cpu.gpr[RBX] = OLD;
            harness.cpu.gpr[RDX] = multiplicand;
            harness.cpu.gpr[10] = multiplier;
        });
        let cpu = &result.interpreter.cpu;
        assert_eq!(cpu.gpr[RBX], NEW);
        assert_ne!(cpu.gpr[8], cpu.gpr[RAX]);
    }
}

const SEED_RAX: u64 = 0x8899_aabb_ccdd_eeff;

/// The WebAssembly generator keeps the last flag writer's record pending and stores it only on
/// the way out (`emit_wasm::Gen::pending_record`). A read-modify-write whose load succeeds and
/// whose store faults computes its result into the locals that pending record lives in, so the
/// exception must still see the flags from before it: the cmp's (CF and SF set, ZF clear).
#[test]
fn a_store_that_faults_after_its_load_leaves_the_flags_of_the_instruction_before() {
    // mov rcx, [rsi] (warms the TLB entry the load hits); cmp rax, rbx; <op>; hlt
    const WARM_THEN_CMP: [u8; 6] = [0x48, 0x8b, 0x0e, 0x48, 0x39, 0xd8];
    let forms: [&[u8]; 6] = [
        &[0x48, 0x01, 0x0e], // add [rsi], rcx
        &[0x48, 0xff, 0x06], // inc qword ptr [rsi]
        &[0x48, 0xf7, 0x1e], // neg qword ptr [rsi]
        &[0x83, 0x2e, 0x05], // sub dword ptr [rsi], 5
        &[0x08, 0x06],       // or byte ptr [rsi], al
        &[0x48, 0x89, 0x0e], // mov [rsi], rcx: no load, the store faults straight away
    ];
    for form in forms {
        let code = [&WARM_THEN_CMP[..], form, &[0xf4]].concat();
        check_stop_with(
            &code,
            |harness| {
                layout_setup(harness);
                harness.cpu.gpr[RSI] = READ_ONLY + 0x30;
                harness.cpu.gpr[RAX] = 1;
                harness.cpu.gpr[RBX] = 2;
            },
            fault(14, Some(PF_PRESENT | PF_WRITE)),
        );
    }
}

/// #PF error code bits (SDM 4.7): the page was present, the access was a write.
const PF_PRESENT: u32 = 1;
const PF_WRITE: u32 = 2;

#[test]
fn a_read_only_page_can_be_read_and_the_data_matches_memory() {
    let code = [&PRELUDE[..], &LOAD_QWORD[..], &EPILOGUE[..]].concat();
    let result = check_with(&code, |harness| {
        layout_setup(harness);
        harness.cpu.gpr[RSI] = READ_ONLY + 0x40;
    });
    let expected = u64::from_le_bytes(
        (0..8u64)
            .map(|byte| ((0x40 + byte) as u8).wrapping_mul(7).wrapping_add(3 * 0x31))
            .collect::<Vec<u8>>()
            .try_into()
            .unwrap(),
    );
    assert_eq!(result.interpreter.cpu.gpr[RAX], expected);
}

/// Addresses outside the 48-bit canonical range raise #GP(0) for every kind of access and leave
/// CR2 alone.
const NON_CANONICAL_ADDRESSES: [u64; 5] = [
    0x0000_8000_0000_0000,
    0xffff_7fff_ffff_ffff,
    0x8000_0000_0000_0000,
    0x1234_5678_9abc_def0,
    0x0001_0000_0000_0000,
];

macro_rules! non_canonical_tests {
    ($($name:ident => $code:expr,)*) => {
        $(#[test]
        fn $name() {
            for address in NON_CANONICAL_ADDRESSES {
                let code = [&PRELUDE[..], &$code[..], &EPILOGUE[..]].concat();
                let result = check_stop_with(
                    &code,
                    |harness| {
                        seed_registers_and_memory(harness);
                        harness.cpu.gpr[RSI] = address;
                    },
                    fault(13, Some(0)),
                );
                assert_eq!(result.interpreter.cpu.cr2, 0, "#GP does not set CR2");
                assert_eq!(result.interpreter.cpu.rip, CODE_BASE + PRELUDE.len() as u64);
            }
        })*
    };
}

non_canonical_tests! {
    non_canonical_byte_load_raises_general_protection => LOAD_BYTE,
    non_canonical_qword_load_raises_general_protection => LOAD_QWORD,
    non_canonical_qword_store_raises_general_protection => STORE_QWORD,
    non_canonical_byte_store_raises_general_protection => STORE_BYTE,
    non_canonical_read_modify_write_raises_general_protection => ADD_TO_MEMORY_QWORD,
    non_canonical_cmp_raises_general_protection => CMP_MEMORY_DWORD,
    non_canonical_push_memory_raises_general_protection => PUSH_MEMORY,
    non_canonical_indirect_call_raises_general_protection => CALL_INDIRECT_MEMORY,
    non_canonical_movsx_raises_general_protection => MOVSX_BYTE,
}

#[test]
fn an_access_straddling_the_canonical_boundary_faults() {
    // The last canonical page is not mapped, so the first page already fails.
    let code = [&PRELUDE[..], &LOAD_QWORD[..], &EPILOGUE[..]].concat();
    for address in [0x0000_7fff_ffff_fffc_u64, 0xffff_8000_0000_0000 - 4] {
        let result = run_checked(&code, |harness| {
            seed_registers_and_memory(harness);
            harness.cpu.gpr[RSI] = address;
        });
        assert!(
            matches!(
                result.interpreter_stop,
                Stop::Fault {
                    vector: 13 | 14,
                    ..
                }
            ),
            "{address:#x}: {:?}",
            result.interpreter_stop
        );
    }
}

#[test]
fn addresses_beyond_the_four_gib_identity_map_raise_page_faults() {
    for (access, writes) in [(&LOAD_QWORD[..], false), (&STORE_DWORD[..], true)] {
        let code = [&PRELUDE[..], access, &EPILOGUE[..]].concat();
        let address = 0x1_0000_0000_u64;
        let result = check_stop_with(
            &code,
            |harness| {
                seed_registers_and_memory(harness);
                harness.cpu.gpr[RSI] = address;
            },
            fault(14, Some(if writes { 2 } else { 0 })),
        );
        assert_eq!(result.interpreter.cpu.cr2, address);
    }
}

#[test]
fn an_access_straddling_the_four_gib_boundary_faults_on_the_second_page() {
    // The last identity-mapped page has no RAM behind it (reads return ones, writes vanish), so
    // the first page is fine and the second page is not present.
    let code = [&PRELUDE[..], &LOAD_QWORD[..], &EPILOGUE[..]].concat();
    let result = check_stop_with(
        &code,
        |harness| {
            seed_registers_and_memory(harness);
            harness.cpu.gpr[RSI] = 0xffff_fffc;
        },
        fault(14, Some(0)),
    );
    assert_eq!(result.interpreter.cpu.cr2, 0x1_0000_0000);
}

/// Physical addresses with no RAM behind them (identity-mapped): loads must give the same values
/// on both engines and stores must have the same (device or no) effect.
#[test]
fn accesses_to_unbacked_physical_addresses_agree() {
    for address in [
        0x2000_0000_u64,
        0xfee0_0000,
        0xfed0_0000,
        0x1ff_fff8,
        0x1ff_fffc,
        0x1ff_fffd,
        0x1ff_ffff,
        0x200_0000,
    ] {
        for access in [
            &LOAD_BYTE[..],
            &LOAD_WORD,
            &LOAD_DWORD,
            &LOAD_QWORD,
            &STORE_DWORD,
            &STORE_QWORD,
            &CMP_MEMORY_DWORD,
            &ADD_TO_MEMORY_QWORD,
        ] {
            let code = [&PRELUDE[..], access, &EPILOGUE[..]].concat();
            run_checked(&code, |harness| {
                seed_registers_and_memory(harness);
                harness.cpu.gpr[RSI] = address;
            });
        }
    }
}

macro_rules! stack_fault_tests {
    ($($name:ident => ($code:expr, $stack_pointer:expr, $error_code:expr, $cr2:expr),)*) => {
        $(#[test]
        fn $name() {
            let code = [&PRELUDE[..], &$code[..], &EPILOGUE[..]].concat();
            let stack_pointer: u64 = $stack_pointer;
            let result = check_stop_with(
                &code,
                |harness| {
                    layout_setup(harness);
                    harness.cpu.gpr[RSP] = stack_pointer;
                    harness.cpu.gpr[RBP] = stack_pointer;
                    harness.cpu.gpr[RSI] = RW_BEFORE_UNMAPPED + 0x100;
                },
                fault(14, Some($error_code)),
            );
            assert_eq!(result.interpreter.cpu.cr2, $cr2);
            assert_eq!(
                result.interpreter.cpu.gpr[RSP], stack_pointer,
                "rsp is unchanged by a faulting stack access"
            );
            assert_eq!(result.interpreter.cpu.rip, CODE_BASE + PRELUDE.len() as u64);
        })*
    };
}

stack_fault_tests! {
    push_below_an_unmapped_page_faults_with_rsp_unchanged => (PUSH_RAX, UNMAPPED + 8, 2, UNMAPPED),
    push_straddling_into_an_unmapped_page_faults => (PUSH_RAX, UNMAPPED + 4, 2, UNMAPPED),
    pop_from_an_unmapped_page_faults_with_rsp_unchanged => (POP_RAX, UNMAPPED, 0, UNMAPPED),
    pop_straddling_into_an_unmapped_page_faults => (POP_RAX, UNMAPPED - 4, 0, UNMAPPED),
    call_with_an_unwritable_stack_faults_before_changing_rsp => (CALL_REL32_TO_NEXT, UNMAPPED + 8, 2, UNMAPPED),
    ret_from_an_unmapped_stack_faults_with_rsp_unchanged => (RET_NEAR, UNMAPPED, 0, UNMAPPED),
    ret_imm16_from_an_unmapped_stack_faults_with_rsp_unchanged => (RET_IMM16, UNMAPPED, 0, UNMAPPED),
    pushfq_to_an_unwritable_stack_faults => (PUSHFQ, UNMAPPED + 8, 2, UNMAPPED),
    popfq_from_an_unmapped_stack_faults => (POPFQ, UNMAPPED, 0, UNMAPPED),
    push_to_a_read_only_stack_faults => (PUSH_RAX, READ_ONLY + 8, 3, READ_ONLY),
    push_straddling_into_a_read_only_page_faults => (PUSH_RAX, READ_ONLY + 4, 3, READ_ONLY),
    push_memory_operand_with_unmapped_stack_faults_before_rsp_changes => (PUSH_MEMORY, UNMAPPED + 8, 2, UNMAPPED),
}

#[test]
fn leave_with_an_unmapped_frame_pointer_keeps_rbp() {
    let code = [&PRELUDE[..], &LEAVE[..], &EPILOGUE[..]].concat();
    let result = check_stop_with(
        &code,
        |harness| {
            layout_setup(harness);
            harness.cpu.gpr[RBP] = UNMAPPED + 0x10;
        },
        fault(14, Some(0)),
    );
    assert_eq!(result.interpreter.cpu.gpr[RBP], UNMAPPED + 0x10);
}

#[test]
fn pop_to_a_faulting_memory_destination_leaves_rsp_unchanged() {
    let code = [&PRELUDE[..], &POP_MEMORY[..], &EPILOGUE[..]].concat();
    let stack_pointer = RW_AFTER_UNMAPPED + 0x100;
    let result = check_stop_with(
        &code,
        |harness| {
            layout_setup(harness);
            harness.cpu.gpr[RSP] = stack_pointer;
            harness.cpu.gpr[RSI] = UNMAPPED + 0x10;
        },
        fault(14, Some(2)),
    );
    assert_eq!(result.interpreter.cpu.gpr[RSP], stack_pointer);
}

#[test]
fn faulting_load_leaves_the_destination_register_untouched() {
    for load in [
        &LOAD_BYTE[..],
        &LOAD_WORD,
        &LOAD_DWORD,
        &LOAD_QWORD,
        &MOVSX_BYTE,
        &MOVZX_WORD,
    ] {
        let code = [&PRELUDE[..], load, &EPILOGUE[..]].concat();
        let result = check_stop_with(
            &code,
            |harness| {
                layout_setup(harness);
                harness.cpu.gpr[RSI] = UNMAPPED + 0x10;
            },
            fault(14, Some(0)),
        );
        assert_eq!(result.interpreter.cpu.gpr[RAX], SEED_RAX);
    }
}

#[test]
fn a_fault_after_inline_instructions_reports_their_effects_and_count() {
    // Three inline instructions retire, then the load faults: the engines must agree on the
    // instruction count too (Snapshot.icount), which counts the faulting instruction.
    let code = [
        &PRELUDE[..],
        &[0x48, 0x01, 0xc8][..],
        &LOAD_QWORD[..],
        &EPILOGUE[..],
    ]
    .concat();
    let result = check_stop_with(
        &code,
        |harness| {
            layout_setup(harness);
            harness.cpu.gpr[RSI] = UNMAPPED;
        },
        fault(14, Some(0)),
    );
    assert_eq!(result.interpreter.cpu.icount, 4);
}

/// The sweeps visit `2 * SWEEP_HALF_PAGES` pages of `SWEEP_WINDOW`, more than the TLB has slots,
/// so every slot is refilled at least once.
#[test]
fn loads_sweeping_more_pages_than_the_tlb_holds_agree() {
    let both = [&SWEEP_LOAD_LOW[..], &SWEEP_LOAD_HIGH].concat();
    check_with(&both, sweep_window_setup);
}

#[test]
fn stores_sweeping_more_pages_than_the_tlb_holds_agree() {
    let both = [&SWEEP_STORE_LOW[..], &SWEEP_STORE_HIGH].concat();
    check_with(&both, sweep_window_setup);
}

#[test]
fn read_modify_write_sweeping_more_pages_than_the_tlb_holds_agree() {
    check_with(&SWEEP_READ_MODIFY_WRITE, sweep_window_setup);
}

#[test]
fn values_stored_through_a_full_tlb_sweep_read_back_the_same() {
    let result = check_with(&SWEEP_STORE_THEN_LOAD_BACK, sweep_window_setup);
    let pages = 2 * SWEEP_HALF_PAGES;
    // sum of rcx over pages..=1
    assert_eq!(result.interpreter.cpu.gpr[RDX], pages * (pages + 1) / 2);
}

#[test]
fn two_pages_that_share_a_tlb_slot_evict_each_other_correctly() {
    check_with(&TLB_CONFLICT_PING_PONG, conflict_window_setup);
}

#[test]
fn eight_pages_sharing_one_tlb_slot_are_accessed_round_robin() {
    check_with(&TLB_CONFLICT_EIGHT_WAY, conflict_window_setup);
}

/// Loads and stores of every size and extension, each with its counterpart in the other page of the
/// slot, and a push and a pop in a third: on aarch64 most of them go through
/// `arch_a64::displaced_access`. Aligned, misaligned and across pages, ordered too.
#[test]
fn pages_of_one_slot_used_in_turns_agree_at_every_width() {
    check_turns(&TURNS_AT_EVERY_WIDTH);
}

/// Loads and stores that share a probe, vectors and a stack run, whose misses go through
/// `arch_a64::displaced_probe`.
#[test]
fn pages_of_one_slot_used_in_turns_agree_behind_shared_probes() {
    check_turns(&TURNS_BEHIND_SHARED_PROBES);
}

#[track_caller]
fn check_turns(code: &[u8]) {
    /// Stack pointers whose pushes cross into the page below, one of them within a slot.
    const ACROSS_PAGES: [u64; 3] = [PAGE_BYTES + 8, PAGE_BYTES + 12, PAGE_BYTES + 16];
    for ordered in [false, true] {
        for (index, offset) in [
            0x100, 0x101, 0x104, 0xfb8, 0xfc0, 0xfd0, 0xfe4, 0xfe7, 0xff8, 0xffd,
        ]
        .into_iter()
        .enumerate()
        {
            let stack = match index % 2 {
                0 => offset | 0x10,
                _ => ACROSS_PAGES[index / 2 % ACROSS_PAGES.len()],
            };
            let setup = |harness: &mut Harness| {
                conflict_window_setup(harness);
                // Every byte negative and unlike its neighbours, for the sign extensions.
                for frame in &FREE_LARGE_FRAMES[..3] {
                    let bytes = &mut harness.cpu.ram[*frame as usize..][..2 * PAGE_BYTES as usize];
                    for (index, byte) in bytes.iter_mut().enumerate() {
                        *byte = 0x80 | (index * 7) as u8;
                    }
                }
                harness.cpu.gpr[RSI] = CONFLICT_WINDOW + offset;
                harness.cpu.gpr[RDI] = CONFLICT_WINDOW + TLB_SLOT_STRIDE + offset;
                harness.cpu.gpr[RSP] = CONFLICT_WINDOW + 2 * TLB_SLOT_STRIDE + stack;
                harness.cpu.cr4 |= crate::cpu::sys::CR4_OSFXSR;
                harness.cpu.ordered_memory = ordered;
            };
            let run = |jit: bool| {
                let mut harness = Harness::new(code);
                setup(&mut harness);
                if jit {
                    if !harness.enable_jit() {
                        return None;
                    }
                    let compiler = harness.cpu.jit.as_mut().unwrap();
                    compiler.set_ordered_memory(ordered);
                }
                let stop = harness.run(1_000_000);
                Some((harness, stop))
            };
            let (interpreter, interpreter_stop) = run(false).unwrap();
            assert_eq!(interpreter_stop, Stop::Halted);
            let result = Differential {
                interpreter,
                interpreter_stop,
                jit: run(true),
            };
            let written: Vec<_> = FREE_LARGE_FRAMES[..3]
                .iter()
                .map(|&frame| frame as usize..(frame + 2 * PAGE_BYTES) as usize)
                .collect();
            if let Some(difference) = difference_in(&result, &written) {
                panic!("offset {offset:#x}, stack {stack:#x}, ordered {ordered}: {difference}");
            }
        }
    }
}

fn remap_setup(harness: &mut Harness) {
    layout_setup(harness);
    harness.cpu.gpr[RSI] = RW_AFTER_UNMAPPED;
    harness.cpu.gpr[RDI] = pte_address(RW_AFTER_UNMAPPED) as u64;
    harness.cpu.gpr[RDX] = READ_ONLY_FRAME | PTE_PRESENT | PTE_WRITABLE;
}

/// Frame the remapped entry is pointed at; its contents differ from the page's original frame.
const READ_ONLY_FRAME: u64 = READ_ONLY;

#[test]
fn invlpg_makes_a_remapped_page_visible() {
    let result = check_with(&READ_REMAP_FLUSH_READ, remap_setup);
    assert_ne!(
        result.interpreter.cpu.gpr[RAX], result.interpreter.cpu.gpr[RCX],
        "the load after invlpg sees the frame the entry now points to"
    );
}

#[test]
fn reloading_cr3_makes_a_remapped_page_visible() {
    let result = check_with(&READ_REMAP_RELOAD_CR3_READ, remap_setup);
    assert_ne!(
        result.interpreter.cpu.gpr[RAX],
        result.interpreter.cpu.gpr[RCX]
    );
}

#[test]
fn a_store_after_invlpg_lands_in_the_new_frame() {
    let result = check_with(&WRITE_THEN_REMAP_AND_FLUSH, remap_setup);
    // The first store went to the old frame, the second one (after the flush) to the new frame.
    assert_eq!(result.interpreter.read_u64(RW_AFTER_UNMAPPED), SEED_RAX);
    assert_eq!(result.interpreter.cpu.gpr[R8], 4);
}

// mov rsi, SWEEP_WINDOW; mov ecx, SWEEP_HALF_PAGES; 1: add rdx, [rsi]; add rsi, 4096
// dec ecx; jnz 1b
const SWEEP_LOAD_LOW: [u8; 26] = [
    0x48, 0xc7, 0xc6, 0x00, 0x00, 0x00, 0x40, 0xb9, 0x00, 0x09, 0x00, 0x00, 0x48, 0x03, 0x16, 0x48,
    0x81, 0xc6, 0x00, 0x10, 0x00, 0x00, 0xff, 0xc9, 0x75, 0xf2,
];

// mov rsi, SWEEP_WINDOW + SWEEP_HALF_PAGES pages; mov ecx, SWEEP_HALF_PAGES
// 1: add rdx, [rsi]; add rsi, 4096; dec ecx; jnz 1b; hlt
const SWEEP_LOAD_HIGH: [u8; 27] = [
    0x48, 0xc7, 0xc6, 0x00, 0x00, 0x90, 0x40, 0xb9, 0x00, 0x09, 0x00, 0x00, 0x48, 0x03, 0x16, 0x48,
    0x81, 0xc6, 0x00, 0x10, 0x00, 0x00, 0xff, 0xc9, 0x75, 0xf2, 0xf4,
];

// mov rsi, SWEEP_WINDOW; mov ecx, SWEEP_HALF_PAGES; mov rdx, 5; 1: mov [rsi], rdx
// add rdx, rcx; add rsi, 4096; dec ecx; jnz 1b
const SWEEP_STORE_LOW: [u8; 36] = [
    0x48, 0xc7, 0xc6, 0x00, 0x00, 0x00, 0x40, 0xb9, 0x00, 0x09, 0x00, 0x00, 0x48, 0xc7, 0xc2, 0x05,
    0x00, 0x00, 0x00, 0x48, 0x89, 0x16, 0x48, 0x01, 0xca, 0x48, 0x81, 0xc6, 0x00, 0x10, 0x00, 0x00,
    0xff, 0xc9, 0x75, 0xef,
];

// mov rsi, SWEEP_WINDOW + SWEEP_HALF_PAGES pages; mov ecx, SWEEP_HALF_PAGES; mov rdx, 5
// 1: mov [rsi], rdx; add rdx, rcx; add rsi, 4096; dec ecx; jnz 1b; hlt
const SWEEP_STORE_HIGH: [u8; 37] = [
    0x48, 0xc7, 0xc6, 0x00, 0x00, 0x90, 0x40, 0xb9, 0x00, 0x09, 0x00, 0x00, 0x48, 0xc7, 0xc2, 0x05,
    0x00, 0x00, 0x00, 0x48, 0x89, 0x16, 0x48, 0x01, 0xca, 0x48, 0x81, 0xc6, 0x00, 0x10, 0x00, 0x00,
    0xff, 0xc9, 0x75, 0xef, 0xf4,
];

// mov rsi, SWEEP_WINDOW; mov ecx, 2 * SWEEP_HALF_PAGES; 1: add [rsi + 8], rcx
// add rsi, 4096; dec ecx; jnz 1b; hlt
const SWEEP_READ_MODIFY_WRITE: [u8; 28] = [
    0x48, 0xc7, 0xc6, 0x00, 0x00, 0x00, 0x40, 0xb9, 0x00, 0x12, 0x00, 0x00, 0x48, 0x01, 0x4e, 0x08,
    0x48, 0x81, 0xc6, 0x00, 0x10, 0x00, 0x00, 0xff, 0xc9, 0x75, 0xf1, 0xf4,
];

// mov rsi, SWEEP_WINDOW; mov ecx, 2 * SWEEP_HALF_PAGES; 1: mov [rsi + 16], rcx
// add rsi, 4096; dec ecx; jnz 1b; mov rsi, SWEEP_WINDOW; mov ecx, 2 * SWEEP_HALF_PAGES
// xor edx, edx; 2: add rdx, [rsi + 16]; add rsi, 4096; dec ecx; jnz 2b; hlt
const SWEEP_STORE_THEN_LOAD_BACK: [u8; 57] = [
    0x48, 0xc7, 0xc6, 0x00, 0x00, 0x00, 0x40, 0xb9, 0x00, 0x12, 0x00, 0x00, 0x48, 0x89, 0x4e, 0x10,
    0x48, 0x81, 0xc6, 0x00, 0x10, 0x00, 0x00, 0xff, 0xc9, 0x75, 0xf1, 0x48, 0xc7, 0xc6, 0x00, 0x00,
    0x00, 0x40, 0xb9, 0x00, 0x12, 0x00, 0x00, 0x31, 0xd2, 0x48, 0x03, 0x56, 0x10, 0x48, 0x81, 0xc6,
    0x00, 0x10, 0x00, 0x00, 0xff, 0xc9, 0x75, 0xf1, 0xf4,
];

// mov rsi, CONFLICT_WINDOW; mov rdi, CONFLICT_WINDOW + TLB_SLOT_STRIDE; mov ecx, 400
// 1: mov [rsi], rcx; add rdx, [rdi]; mov [rdi + 8], rcx; add rdx, [rsi + 8]; dec ecx; jnz 1b
// hlt
const TLB_CONFLICT_PING_PONG: [u8; 38] = [
    0x48, 0xc7, 0xc6, 0x00, 0x00, 0x00, 0x50, 0x48, 0xc7, 0xc7, 0x00, 0x00, 0x00, 0x51, 0xb9, 0x90,
    0x01, 0x00, 0x00, 0x48, 0x89, 0x0e, 0x48, 0x03, 0x17, 0x48, 0x89, 0x4f, 0x08, 0x48, 0x03, 0x56,
    0x08, 0xff, 0xc9, 0x75, 0xee, 0xf4,
];

// mov rsi, CONFLICT_WINDOW; mov r8d, 100; 1: mov ecx, 8; mov rdi, rsi; 2: add rdx, [rdi]
// mov [rdi + 8], rdx; add rdi, TLB_SLOT_STRIDE; dec ecx; jnz 2b; dec r8d; jnz 1b; hlt
const TLB_CONFLICT_EIGHT_WAY: [u8; 45] = [
    0x48, 0xc7, 0xc6, 0x00, 0x00, 0x00, 0x50, 0x41, 0xb8, 0x64, 0x00, 0x00, 0x00, 0xb9, 0x08, 0x00,
    0x00, 0x00, 0x48, 0x89, 0xf7, 0x48, 0x03, 0x17, 0x48, 0x89, 0x57, 0x08, 0x48, 0x81, 0xc7, 0x00,
    0x00, 0x00, 0x01, 0xff, 0xc9, 0x75, 0xee, 0x41, 0xff, 0xc8, 0x75, 0xe1, 0xf4,
];

// mov rax, [rsi]; mov [rdi], rdx; invlpg [rsi]; mov rcx, [rsi]; hlt
const READ_REMAP_FLUSH_READ: [u8; 13] = [
    0x48, 0x8b, 0x06, 0x48, 0x89, 0x17, 0x0f, 0x01, 0x3e, 0x48, 0x8b, 0x0e, 0xf4,
];

// mov rax, [rsi]; mov [rdi], rdx; mov r8, cr3; mov cr3, r8; mov rcx, [rsi]; hlt
const READ_REMAP_RELOAD_CR3_READ: [u8; 18] = [
    0x48, 0x8b, 0x06, 0x48, 0x89, 0x17, 0x41, 0x0f, 0x20, 0xd8, 0x41, 0x0f, 0x22, 0xd8, 0x48, 0x8b,
    0x0e, 0xf4,
];

// mov [rsi], rax; mov [rdi], rdx; invlpg [rsi]; mov [rsi], rcx; mov r8, [rsi]; hlt
const WRITE_THEN_REMAP_AND_FLUSH: [u8; 16] = [
    0x48, 0x89, 0x06, 0x48, 0x89, 0x17, 0x0f, 0x01, 0x3e, 0x48, 0x89, 0x0e, 0x4c, 0x8b, 0x06, 0xf4,
];

// add r9, 1; add r10, 2
const PRELUDE: [u8; 8] = [0x49, 0x83, 0xc1, 0x01, 0x49, 0x83, 0xc2, 0x02];

// add r11, 1; hlt
const EPILOGUE: [u8; 5] = [0x49, 0x83, 0xc3, 0x01, 0xf4];

// mov al, [rsi]
const LOAD_BYTE: [u8; 2] = [0x8a, 0x06];

// mov ax, [rsi]
const LOAD_WORD: [u8; 3] = [0x66, 0x8b, 0x06];

// mov eax, [rsi]
const LOAD_DWORD: [u8; 2] = [0x8b, 0x06];

// mov rax, [rsi]
const LOAD_QWORD: [u8; 3] = [0x48, 0x8b, 0x06];

// movzx eax, word ptr [rsi]
const MOVZX_WORD: [u8; 3] = [0x0f, 0xb7, 0x06];

// movsx rax, byte ptr [rsi]
const MOVSX_BYTE: [u8; 4] = [0x48, 0x0f, 0xbe, 0x06];

// add rax, [rsi]
const ADD_FROM_MEMORY_QWORD: [u8; 3] = [0x48, 0x03, 0x06];

// cmp [rsi], eax
const CMP_MEMORY_DWORD: [u8; 2] = [0x39, 0x06];

// test [rsi], al
const TEST_MEMORY_BYTE: [u8; 2] = [0x84, 0x06];

// mov [rsi], al
const STORE_BYTE: [u8; 2] = [0x88, 0x06];

// mov [rsi], ax
const STORE_WORD: [u8; 3] = [0x66, 0x89, 0x06];

// mov [rsi], eax
const STORE_DWORD: [u8; 2] = [0x89, 0x06];

// mov [rsi], rax
const STORE_QWORD: [u8; 3] = [0x48, 0x89, 0x06];

// mov dword ptr [rsi], 0x11223344
const STORE_IMM_DWORD: [u8; 6] = [0xc7, 0x06, 0x44, 0x33, 0x22, 0x11];

// mov qword ptr [rsi], -2
const STORE_IMM_QWORD: [u8; 7] = [0x48, 0xc7, 0x06, 0xfe, 0xff, 0xff, 0xff];

// add [rsi], rax
const ADD_TO_MEMORY_QWORD: [u8; 3] = [0x48, 0x01, 0x06];

// inc dword ptr [rsi]
const INC_MEMORY_DWORD: [u8; 2] = [0xff, 0x06];

// xchg [rsi], eax
const XCHG_MEMORY_DWORD: [u8; 2] = [0x87, 0x06];

// cmpxchg [rsi], rcx
const CMPXCHG_MEMORY_QWORD: [u8; 4] = [0x48, 0x0f, 0xb1, 0x0e];

// lock add [rsi], ax
const LOCK_ADD_MEMORY_WORD: [u8; 4] = [0x66, 0xf0, 0x01, 0x06];

// shl qword ptr [rsi], 1
const SHL_MEMORY_QWORD: [u8; 3] = [0x48, 0xd1, 0x26];

// mov ah, [rsi]
const MOVZX_FROM_MEMORY_BYTE_TO_HIGH_REGISTER: [u8; 2] = [0x8a, 0x26];

// mov [rsi], ah
const STORE_HIGH_BYTE_REGISTER: [u8; 2] = [0x88, 0x26];

// push rax
const PUSH_RAX: [u8; 1] = [0x50];

// pop rax
const POP_RAX: [u8; 1] = [0x58];

// push qword ptr [rsi]
const PUSH_MEMORY: [u8; 2] = [0xff, 0x36];

// pop qword ptr [rsi]
const POP_MEMORY: [u8; 2] = [0x8f, 0x06];

// call 1f; 1: nop
const CALL_REL32_TO_NEXT: [u8; 6] = [0xe8, 0x00, 0x00, 0x00, 0x00, 0x90];

// ret
const RET_NEAR: [u8; 1] = [0xc3];

// ret 8
const RET_IMM16: [u8; 3] = [0xc2, 0x08, 0x00];

// leave
const LEAVE: [u8; 1] = [0xc9];

// pushfq
const PUSHFQ: [u8; 1] = [0x9c];

// popfq
const POPFQ: [u8; 1] = [0x9d];

// call [rsi]
const CALL_INDIRECT_MEMORY: [u8; 2] = [0xff, 0x16];

// cmpxchg8b [rsi]
const CMPXCHG8B_MEMORY: [u8; 3] = [0x0f, 0xc7, 0x0e];

// mov rdi, rsi; stosq
const STOSQ_TO_RSI: [u8; 5] = [0x48, 0x89, 0xf7, 0x48, 0xab];

// adc [rsi], eax
const ADC_MEMORY_DWORD: [u8; 2] = [0x11, 0x06];

// neg word ptr [rsi]
const NEG_MEMORY_WORD: [u8; 3] = [0x66, 0xf7, 0x1e];

// not byte ptr [rsi]
const NOT_MEMORY_BYTE: [u8; 2] = [0xf6, 0x16];

// bts qword ptr [rsi], 3
const BTS_MEMORY_IMM: [u8; 5] = [0x48, 0x0f, 0xba, 0x2e, 0x03];

// push qword ptr [rsi]
const PUSH_MEMORY_QWORD: [u8; 2] = [0xff, 0x36];
// cmovne eax, [rsi]
const CMOVNE_FROM_MEMORY_DWORD: [u8; 3] = [0x0f, 0x45, 0x06];
// imul eax, [rsi]
const IMUL_FROM_MEMORY_DWORD: [u8; 3] = [0x0f, 0xaf, 0x06];
// imul rax, [rsi], 7
const IMUL_IMMEDIATE_FROM_MEMORY_QWORD: [u8; 4] = [0x48, 0x6b, 0x06, 0x07];
// test byte ptr [rsi], 4
const TEST_IMMEDIATE_MEMORY_BYTE: [u8; 3] = [0xf6, 0x06, 0x04];
// add byte ptr [rsi], al
const ADD_REGISTER_TO_MEMORY_BYTE: [u8; 2] = [0x00, 0x06];
// add [rsi], ah
const ADD_HIGH_REGISTER_TO_MEMORY_BYTE: [u8; 2] = [0x00, 0x26];
// or word ptr [rsi], 0x1234
const OR_IMMEDIATE_TO_MEMORY_WORD: [u8; 5] = [0x66, 0x81, 0x0e, 0x34, 0x12];
// xor [rsi], ax
const XOR_REGISTER_TO_MEMORY_WORD: [u8; 3] = [0x66, 0x31, 0x06];
// sub dword ptr [rsi], 5
const SUB_IMMEDIATE_FROM_MEMORY_DWORD: [u8; 3] = [0x83, 0x2e, 0x05];
// and byte ptr [rsi], 0x7f
const AND_IMMEDIATE_TO_MEMORY_BYTE: [u8; 3] = [0x80, 0x26, 0x7f];
// inc byte ptr [rsi]
const INC_MEMORY_BYTE: [u8; 2] = [0xfe, 0x06];
// dec word ptr [rsi]
const DEC_MEMORY_WORD: [u8; 3] = [0x66, 0xff, 0x0e];
// shr dword ptr [rsi], 3
const SHR_IMMEDIATE_MEMORY_DWORD: [u8; 3] = [0xc1, 0x2e, 0x03];
// sar qword ptr [rsi], cl
const SAR_CL_MEMORY_QWORD: [u8; 3] = [0x48, 0xd3, 0x3e];
// neg dword ptr [rsi]
const NEG_MEMORY_DWORD: [u8; 2] = [0xf7, 0x1e];
// not qword ptr [rsi]
const NOT_MEMORY_QWORD: [u8; 3] = [0x48, 0xf7, 0x16];

// sete [rsi]
const SETE_TO_MEMORY: [u8; 3] = [0x0f, 0x94, 0x06];

// enter 16, 0
const ENTER_16: [u8; 4] = [0xc8, 0x10, 0x00, 0x00];
// push 5
const PUSH_IMM: [u8; 2] = [0x6a, 0x05];
// call rax
const CALL_RAX: [u8; 2] = [0xff, 0xd0];

/// Stack pointers whose implicit accesses (at `rsp` or `rsp - 8`) are non-canonical.
const NON_CANONICAL_STACK_POINTERS: [u64; 3] = [
    0x0000_8000_0000_0008,
    0x8000_0000_0000_0000,
    0x1234_5678_9abc_def0,
];
/// Vector of #SS.
const STACK_FAULT_VECTOR: u8 = 12;

macro_rules! non_canonical_stack_tests {
    ($($name:ident => $code:expr,)*) => {
        $(#[test]
        fn $name() {
            for stack_pointer in NON_CANONICAL_STACK_POINTERS {
                let code = [&PRELUDE[..], &$code[..], &EPILOGUE[..]].concat();
                let result = check_stop_with(
                    &code,
                    |harness| {
                        seed_registers_and_memory(harness);
                        harness.cpu.gpr[RSP] = stack_pointer;
                        harness.cpu.gpr[RBP] = stack_pointer;
                    },
                    fault(STACK_FAULT_VECTOR, Some(0)),
                );
                assert_eq!(result.interpreter.cpu.gpr[RSP], stack_pointer, "rsp is unchanged");
                assert_eq!(result.interpreter.cpu.rip, CODE_BASE + PRELUDE.len() as u64);
                assert_eq!(result.interpreter.cpu.cr2, 0);
            }
        })*
    };
}

non_canonical_stack_tests! {
    push_register_with_a_non_canonical_stack_raises_stack_fault => PUSH_RAX,
    push_immediate_with_a_non_canonical_stack_raises_stack_fault => PUSH_IMM,
    pop_register_with_a_non_canonical_stack_raises_stack_fault => POP_RAX,
    call_with_a_non_canonical_stack_raises_stack_fault => CALL_REL32_TO_NEXT,
    indirect_call_with_a_non_canonical_stack_raises_stack_fault => CALL_RAX,
    ret_with_a_non_canonical_stack_raises_stack_fault => RET_NEAR,
    ret_imm16_with_a_non_canonical_stack_raises_stack_fault => RET_IMM16,
    leave_with_a_non_canonical_frame_pointer_raises_stack_fault => LEAVE,
    enter_with_a_non_canonical_stack_raises_stack_fault => ENTER_16,
    pushfq_with_a_non_canonical_stack_raises_stack_fault => PUSHFQ,
    popfq_with_a_non_canonical_stack_raises_stack_fault => POPFQ,
}

/// A return after its page was remapped between the call and the ret. The page at `CALLER`
/// calls `CALLEE` twice; the second time the callee points `CALLER`'s entry at
/// `REMAPPED_CALLER`, a copy whose continuation adds `REMAPPED_STEP` to r8 instead of 1, and
/// flushes. The first round linked the call's return-ring landing (`Gen::return_landing`) to
/// the old continuation and put it in the jump cache; the ret must take neither.
fn return_after_remap(callee: &[u8]) {
    const CALLER: u64 = SCRATCH + 0x1000;
    const CALLEE: u64 = SCRATCH + 0x2000;
    const REMAPPED_CALLER: u64 = SCRATCH + 0x3000;
    const REMAPPED_STEP: u8 = 0x40;
    // mov ecx, 2; mov eax, CALLER; jmp rax
    const START: [u8; 12] = [
        0xb9, 0x02, 0x00, 0x00, 0x00, 0xb8, 0x00, 0x10, 0x40, 0x00, 0xff, 0xe0,
    ];
    // again: mov ebx, CALLEE; call rbx; add r8, 1; dec ecx; jnz again; hlt
    const CALLER_CODE: [u8; 16] = [
        0xbb, 0x00, 0x20, 0x40, 0x00, 0xff, 0xd3, 0x49, 0x83, 0xc0, 0x01, 0xff, 0xc9, 0x75, 0xf1,
        0xf4,
    ];
    const STEP_OFFSET: usize = 10;
    let mut remapped = CALLER_CODE;
    remapped[STEP_OFFSET] = REMAPPED_STEP;
    let caller_entry = PAGE_TABLE + ((CALLER - SCRATCH) / PAGE_BYTES) * 8;
    let result = check_with(&START, |harness| {
        seed_registers_and_memory(harness);
        map_scratch_with_small_pages(harness);
        harness.write(CALLER, &CALLER_CODE);
        harness.write(CALLEE, callee);
        harness.write(REMAPPED_CALLER, &remapped);
        harness.cpu.gpr[RDI] = caller_entry;
        harness.cpu.gpr[RDX] = REMAPPED_CALLER | PTE_PRESENT | PTE_WRITABLE;
        harness.cpu.gpr[RSI] = CALLER;
        harness.cpu.gpr[R8] = 0;
        harness.cpu.flush_tlb();
    });
    assert_eq!(
        result.interpreter.cpu.gpr[R8],
        1 + REMAPPED_STEP as u64,
        "the second return continues in the new frame"
    );
}

#[test]
fn a_return_after_invlpg_of_a_remapped_return_page_runs_the_new_frame() {
    // cmp ecx, 1; jne 1f; mov [rdi], rdx; invlpg [rsi]; 1: ret
    return_after_remap(&[
        0x83, 0xf9, 0x01, 0x75, 0x06, 0x48, 0x89, 0x17, 0x0f, 0x01, 0x3e, 0xc3,
    ]);
}

#[test]
fn a_return_after_a_cr3_reload_of_a_remapped_return_page_runs_the_new_frame() {
    // cmp ecx, 1; jne 1f; mov [rdi], rdx; mov rax, cr3; mov cr3, rax; 1: ret
    return_after_remap(&[
        0x83, 0xf9, 0x01, 0x75, 0x09, 0x48, 0x89, 0x17, 0x0f, 0x20, 0xd8, 0x0f, 0x22, 0xd8, 0xc3,
    ]);
}

// mov r9d, 100
// 1: add rax, [rsi+8]; add rbx, [rdi+8]; movsx rcx, byte [rsi+3]; movsx r8, byte [rdi+3]
// movsx r10d, word [rsi+6]; movsx r11, word [rdi+6]; movsxd r12, dword [rsi+12]; mov r13d, [rdi+12]
// movzx r14d, word [rsi+10]; mov r15b, [rdi+1]; add [rsi+16], rbx; mov [rdi+16], eax
// mov [rsi+24], cx; mov [rdi+26], bl; mov [rsi+32], rax; push rax; mov rbp, [rdi+32]; pop rdx
// add rbx, each of rdx, rcx, r8, r10..r15; dec r9d; jnz 1b; hlt
const TURNS_AT_EVERY_WIDTH: [u8; 108] = [
    0x41, 0xb9, 0x64, 0x00, 0x00, 0x00, 0x48, 0x03, 0x46, 0x08, 0x48, 0x03, 0x5f, 0x08, 0x48, 0x0f,
    0xbe, 0x4e, 0x03, 0x4c, 0x0f, 0xbe, 0x47, 0x03, 0x44, 0x0f, 0xbf, 0x56, 0x06, 0x4c, 0x0f, 0xbf,
    0x5f, 0x06, 0x4c, 0x63, 0x66, 0x0c, 0x44, 0x8b, 0x6f, 0x0c, 0x44, 0x0f, 0xb7, 0x76, 0x0a, 0x44,
    0x8a, 0x7f, 0x01, 0x48, 0x01, 0x5e, 0x10, 0x89, 0x47, 0x10, 0x66, 0x89, 0x4e, 0x18, 0x88, 0x5f,
    0x1a, 0x48, 0x89, 0x46, 0x20, 0x50, 0x48, 0x8b, 0x6f, 0x20, 0x5a, 0x48, 0x01, 0xd3, 0x48, 0x01,
    0xcb, 0x4c, 0x01, 0xc3, 0x4c, 0x01, 0xd3, 0x4c, 0x01, 0xdb, 0x4c, 0x01, 0xe3, 0x4c, 0x01, 0xeb,
    0x4c, 0x01, 0xf3, 0x4c, 0x01, 0xfb, 0x41, 0xff, 0xc9, 0x75, 0x9b, 0xf4,
];

// mov r9d, 100
// 1:
// mov rax, [rsi]; mov rcx, [rsi+8]; add rbx, [rsi+16]
// mov [rdi], rax; mov [rdi+8], ecx; add [rdi+16], rbx
// movups xmm0, [rsi+32]; paddq xmm1, xmm0
// movups [rdi+32], xmm1; movups xmm2, [rdi+40]
// pxor xmm3, xmm2; movups [rsi+48], xmm3
// movsd xmm4, [rdi+64]; movq [rsi+64], xmm4
// push rax; push rbx; push rcx
// mov r10, [rsi+24]; mov r11, [rdi+24]
// pop r12; pop r13; pop r14
// add rbx, r10; add rbx, r11; add rbx, r12; add rbx, r13; add rbx, r14
// dec r9d
// jnz 1b
// hlt
const TURNS_BEHIND_SHARED_PROBES: [u8; 99] = [
    0x41, 0xb9, 0x64, 0x00, 0x00, 0x00, 0x48, 0x8b, 0x06, 0x48, 0x8b, 0x4e, 0x08, 0x48, 0x03, 0x5e,
    0x10, 0x48, 0x89, 0x07, 0x89, 0x4f, 0x08, 0x48, 0x01, 0x5f, 0x10, 0x0f, 0x10, 0x46, 0x20, 0x66,
    0x0f, 0xd4, 0xc8, 0x0f, 0x11, 0x4f, 0x20, 0x0f, 0x10, 0x57, 0x28, 0x66, 0x0f, 0xef, 0xda, 0x0f,
    0x11, 0x5e, 0x30, 0xf2, 0x0f, 0x10, 0x67, 0x40, 0x66, 0x0f, 0xd6, 0x66, 0x40, 0x50, 0x53, 0x51,
    0x4c, 0x8b, 0x56, 0x18, 0x4c, 0x8b, 0x5f, 0x18, 0x41, 0x5c, 0x41, 0x5d, 0x41, 0x5e, 0x4c, 0x01,
    0xd3, 0x4c, 0x01, 0xdb, 0x4c, 0x01, 0xe3, 0x4c, 0x01, 0xeb, 0x4c, 0x01, 0xf3, 0x41, 0xff, 0xc9,
    0x75, 0xa4, 0xf4,
];

/// Generated code serves a displaced page itself on aarch64 (`arch_a64::displaced_access` for one
/// access, `arch_a64::displaced_probe` for a probe that several share or a vector's) and x86-64
/// (`arch_x64::displaced_probe`): Rust sees the walks that fill the entries and one probe in
/// `TLB_DISPLACED_HITS_PER_SWAP`, no more. The WebAssembly blocks have `helper_tlb_entry` find it,
/// which swaps too, and come to the slow path for the walks alone.
#[cfg(feature = "jit")]
#[test]
fn two_pages_of_one_slot_used_in_turns_stay_in_generated_code() {
    use super::helpers::SLOW_ACCESSES;
    use crate::cpu::mem::tlb_slot;
    #[cfg(not(target_arch = "wasm32"))]
    use crate::cpu::mem::tlb_stack_index;
    const ITERATIONS: u64 = 3200;
    /// xchg rsi, rdi; dec edx; jnz to the start of the loop
    const TURN: [u8; 5] = [0x48, 0x87, 0xfe, 0xff, 0xca];
    const MOV_RSP_RDI: [u8; 3] = [0x48, 0x89, 0xfc];
    let accesses: [(&str, &[u8]); 16] = [
        ("load 1", &[0x8a, 0x07]),
        ("load 2", &[0x66, 0x8b, 0x07]),
        ("load 4", &[0x8b, 0x07]),
        ("load 8", &[0x48, 0x8b, 0x07]),
        ("load 1, signed", &[0x48, 0x0f, 0xbe, 0x07]),
        ("store 1", &[0x88, 0x07]),
        ("store 8", &[0x48, 0x89, 0x07]),
        ("push", &[0x48, 0x89, 0xfc, 0x50]),
        ("pop", &[0x48, 0x89, 0xfc, 0x58]),
        // movaps xmm0, [rdi]; movups xmm0, [rdi+4]; movaps [rdi], xmm0; paddd xmm0, [rdi]
        ("vector load", &[0x0f, 0x28, 0x07]),
        ("unaligned vector load", &[0x0f, 0x10, 0x47, 0x04]),
        ("vector store", &[0x0f, 0x29, 0x07]),
        ("vector operand", &[0x66, 0x0f, 0xfe, 0x07]),
        // mov rax, [rdi]; mov rcx, [rdi+8]; mov rbx, [rdi+16]
        (
            "loads that share a probe",
            &[
                0x48, 0x8b, 0x07, 0x48, 0x8b, 0x4f, 0x08, 0x48, 0x8b, 0x5f, 0x10,
            ],
        ),
        // mov [rdi], rax; mov [rdi+8], rcx; mov rbx, [rdi+16]
        (
            "stores that share a probe",
            &[
                0x48, 0x89, 0x07, 0x48, 0x89, 0x4f, 0x08, 0x48, 0x8b, 0x5f, 0x10,
            ],
        ),
        // mov rsp, rdi; push rax; push rbx; push rcx; pop rcx; pop rbx; pop rax
        (
            "stack run",
            &[0x48, 0x89, 0xfc, 0x50, 0x53, 0x51, 0x59, 0x5b, 0x58],
        ),
    ];
    // lock add [rdi], eax; movd xmm0, [rdi]; movq [rdi], xmm0
    #[cfg(target_arch = "x86_64")]
    let accesses = accesses.into_iter().chain([
        ("locked", &[0xf0, 0x01, 0x07][..]),
        ("movd load", &[0x66, 0x0f, 0x6e, 0x07]),
        ("movq store", &[0x66, 0x0f, 0xd6, 0x07]),
    ]);
    // Direct blocks have no use for the TLB this looks into.
    if crate::testkit::test_host_mmu_mode() == crate::HostMmuMode::On {
        return;
    }
    for (name, access) in accesses {
        let mut code = [access, &TURN].concat();
        code.extend([0x75, (-(code.len() as i64 + 2)) as u8, 0xf4]);
        let mut harness = Harness::new(&code);
        conflict_window_setup(&mut harness);
        if !harness.enable_jit() {
            return;
        }
        harness.cpu.gpr[RSI] = CONFLICT_WINDOW + 0x100;
        harness.cpu.gpr[RDI] = CONFLICT_WINDOW + TLB_SLOT_STRIDE + 0x100;
        harness.cpu.gpr[RDX] = ITERATIONS;
        harness.cpu.cr4 |= crate::cpu::sys::CR4_OSFXSR;
        let pages = [RSI, RDI].map(|register| harness.cpu.gpr[register]);
        assert_eq!(tlb_slot(pages[0], false), tlb_slot(pages[1], false));
        // Only aarch64 has a stack entry in use.
        let through_rsp = cfg!(target_arch = "aarch64") && access.starts_with(&MOV_RSP_RDI);
        if through_rsp {
            // Only a page that stores may use gets the stack entry, and pops would never ask.
            for page in pages {
                harness.cpu.write(page, 8, 0).unwrap();
            }
        }
        SLOW_ACCESSES.set(0);
        #[cfg(target_arch = "wasm32")]
        super::helpers::TLB_ENTRY_CALLS.set(0);
        harness.run_to_halt();
        let in_rust = SLOW_ACCESSES.get();
        #[cfg(target_arch = "wasm32")]
        {
            const FIRST_TOUCHES: u64 = 8;
            let _ = through_rsp;
            let found = super::helpers::TLB_ENTRY_CALLS.get();
            assert!(
                in_rust <= FIRST_TOUCHES && found >= ITERATIONS / 4,
                "{name}: {in_rust} of {ITERATIONS} accesses took the slow path, {found} \
                 looked for a displaced entry"
            );
            continue;
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            let swaps = ITERATIONS / 2 / crate::cpu::TLB_DISPLACED_HITS_PER_SWAP;
            // What goes through rsp copies either page's entry to the stack's, without a swap; the
            // rest swaps, or it never used the displaced entry at all.
            let expected = if through_rsp {
                let held = harness.cpu.tlb[tlb_stack_index(false)];
                assert!(
                    pages.contains(&(held.tag << 12 | 0x100)),
                    "{name}: the stack entry has {held:x?}"
                );
                0..=8
            } else if test_host_mmu_mode() == crate::HostMmuMode::On {
                // Direct blocks do not read the TLB, so there is no slot to fight for.
                0..=8
            } else {
                swaps / 2..=swaps + 8
            };
            assert!(
                expected.contains(&in_rust),
                "{name}: {in_rust} of {ITERATIONS} accesses went through Rust, {swaps} swaps expected"
            );
        }
    }
}
