//! The ring-3 machine a recorded case saw: the segments, page tables and control registers of a
//! 64-bit Linux process whose only memory below 4 GiB is what `runner.c` mapped. Cases with a
//! mode override (`OVERRIDE_MODE`) replay in it, so privilege checks, page faults with their
//! error codes and CR2, segment loads and 32-bit code all behave as they did natively.

use std::sync::OnceLock;

use super::{SCRATCH, STACK_MAP, STACK_MAP_END};
use crate::cpu::flags::IF;
use crate::cpu::sys::{CR0_NE, CR4_FSGSBASE, EFER_SCE};
use crate::cpu::test_support::{
    GDT_BASE, PAGE, PTE_NX, PTE_P, PTE_PRESENT_WRITABLE_USER, PTE_PS, PTE_W, PageTables,
    TABLE_POOL, descriptor,
};
use crate::cpu::{
    CR0_MP, CR0_WP, DescriptorTable, EFER_NXE, SEG_CS, SEG_DS, SEG_ES, SEG_FS, SEG_GS, SEG_SS, Seg,
};
use crate::testkit::{Harness, SCRATCH_BYTES};

/// Where `runner.c` maps the code page (`CODE_PAGE`) and how much of it.
const CODE_MAP: u64 = 0x100_0000;
const CODE_MAP_BYTES: u64 = 0x20_0000;

/// The selectors of Linux's x86-64 GDT that a user program can see (`asm/segment.h`).
const KERNEL32_CS: u16 = 0x08;
const KERNEL_CS: u16 = 0x10;
const KERNEL_DS: u16 = 0x18;
const USER32_CS: u16 = 0x23;
const USER_DS: u16 = 0x2b;
const USER_CS: u16 = 0x33;
/// Linear address of the GDT: in the kernel half, so that no low address is mapped which the
/// recorder's process did not have.
pub(super) const GDT_LINEAR: u64 = 0xffff_8000_0000_0000 + GDT_BASE;
const GDT_LIMIT: u16 = 127;
/// Where in the GDT's page a segmented case's LDT is (`segment_state`).
pub(super) const LDT_OFFSET: u64 = 0x800;
const RING_3: u8 = 3;

const FLAT_LIMIT: u32 = 0xf_ffff;
/// Access bytes: present, accessed, code or data, by DPL.
const KERNEL_CODE: u8 = 0x9b;
const KERNEL_DATA: u8 = 0x93;
const USER_CODE: u8 = 0xfb;
const USER_DATA: u8 = 0xf3;
const PAGE_GRANULAR_LONG: u8 = 0xa;
const PAGE_GRANULAR_32: u8 = 0xc;

const TABLES: u64 = 16;

/// The page tables of `runner.c`'s process.
fn runner_page_tables() -> Vec<u8> {
    page_tables(&[
        (CODE_MAP, CODE_MAP_BYTES),
        (SCRATCH, SCRATCH_BYTES),
        (STACK_MAP, STACK_MAP_END - STACK_MAP),
    ])
}

/// The page tables of a process with `regions` (start and length) mapped, as they lie from
/// `TABLE_POOL` on; the root is first. Only the region at `CODE_MAP` is executable.
fn page_tables(regions: &[(u64, u64)]) -> Vec<u8> {
    let mut h = Harness::new(&[]);
    let mut tables = PageTables::new(&mut h.cpu);
    assert_eq!(tables.pml4, TABLE_POOL);
    let mut regions = regions.to_vec();
    // Code first: `map_4k` gives the upper levels, which they share, the flags of the first page.
    regions.sort_by_key(|&(start, _)| start != CODE_MAP);
    for (start, bytes) in regions {
        let protection = if start == CODE_MAP { 0 } else { PTE_NX };
        for page in (start..start + bytes).step_by(PAGE as usize) {
            tables.map_4k(
                &mut h.cpu,
                page,
                page,
                PTE_PRESENT_WRITABLE_USER | protection,
            );
        }
    }
    tables.map_4k(&mut h.cpu, GDT_LINEAR, GDT_BASE, PTE_P | PTE_W);
    assert!(tables.alloc(&mut h.cpu) < TABLE_POOL + TABLES * PAGE);
    h.read(TABLE_POOL, (TABLES * PAGE) as usize)
}

/// Drops `h` to ring 3 as the recorder's process ran, in compatibility mode if `compat32`.
pub(super) fn enter_user_process(h: &mut Harness, compat32: bool) {
    // The tables are the same for every case, and building them takes longer than most cases run.
    static TABLES: OnceLock<Vec<u8>> = OnceLock::new();
    enter_process(h, compat32, TABLES.get_or_init(runner_page_tables));
}

/// `enter_user_process` for a process with other memory: `regions`, by start and length.
pub(super) fn enter_integer_process(h: &mut Harness, compat32: bool, regions: &[(u64, u64)]) {
    enter_process(h, compat32, &page_tables(regions));
}

fn enter_process(h: &mut Harness, compat32: bool, tables: &[u8]) {
    h.write(TABLE_POOL, tables);
    h.cpu.cr3 = TABLE_POOL;
    let entries = [
        (KERNEL32_CS, KERNEL_CODE, PAGE_GRANULAR_32),
        (KERNEL_CS, KERNEL_CODE, PAGE_GRANULAR_LONG),
        (KERNEL_DS, KERNEL_DATA, PAGE_GRANULAR_32),
        (USER32_CS, USER_CODE, PAGE_GRANULAR_32),
        (USER_DS, USER_DATA, PAGE_GRANULAR_32),
        (USER_CS, USER_CODE, PAGE_GRANULAR_LONG),
    ];
    h.write(GDT_BASE, &[0; GDT_LIMIT as usize + 1]);
    for (selector, access, flags) in entries {
        let offset = (selector & !7) as u64;
        h.write_u64(GDT_BASE + offset, descriptor(0, FLAT_LIMIT, access, flags));
    }
    h.cpu.gdtr = DescriptorTable {
        base: GDT_LINEAR,
        limit: GDT_LIMIT,
    };
    let code = if compat32 { USER32_CS } else { USER_CS };
    h.cpu.seg[SEG_CS] = h.cpu.load_desc_seg(code, true).unwrap();
    let data = h.cpu.load_desc_seg(USER_DS, true).unwrap();
    h.cpu.seg[SEG_SS] = data;
    for index in [SEG_DS, SEG_ES] {
        // 64-bit processes run with null DS and ES; the recorder loads them for 32-bit code.
        h.cpu.seg[index] = if compat32 { data } else { Seg::default() };
    }
    for index in [SEG_FS, SEG_GS] {
        h.cpu.seg[index] = Seg::default();
    }
    h.cpu.cr0 |= CR0_MP | CR0_NE | CR0_WP;
    h.cpu.cr4 |= CR4_FSGSBASE;
    h.cpu.efer |= EFER_NXE | EFER_SCE;
    h.cpu.eflags |= IF;
    h.cpu.set_cpl(RING_3);
    h.cpu.flush_tlb();
    h.cpu.flush_decode();
}

/// Maps the code page's mapping a second time at `alias`, as `runner.c` does for the cases that
/// store to code through another address. Both ends are 2 MiB aligned, so one large page does it.
pub(super) fn map_code_alias(h: &mut Harness, alias: u64) {
    const ENTRY_ADDRESS: u64 = 0x000f_ffff_ffff_f000;
    const PAGE_DIRECTORY_POINTER_SHIFT: u64 = 30;
    const PAGE_DIRECTORY_SHIFT: u64 = 21;
    assert!(alias.is_multiple_of(CODE_MAP_BYTES) && alias >> PAGE_DIRECTORY_POINTER_SHIFT == 0);
    let pointers = h.read_u64(TABLE_POOL) & ENTRY_ADDRESS;
    let directory = h.read_u64(pointers) & ENTRY_ADDRESS;
    let entry = directory + (alias >> PAGE_DIRECTORY_SHIFT) * 8;
    assert_eq!(h.read_u64(entry), 0, "the alias covers something else");
    h.write_u64(entry, CODE_MAP | PTE_PRESENT_WRITABLE_USER | PTE_PS);
    h.cpu.flush_tlb();
}
