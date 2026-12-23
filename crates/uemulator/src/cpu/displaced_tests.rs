//! The displaced TLB entries (`TLB_DISPLACED_OFFSET`): what a page pushed out of its slot may still
//! be used for, and that everything that takes a translation or a right away from a data entry
//! takes it from the displaced one too. A stale one hands the guest memory it no longer maps.
//! Generated code uses them through `arch_a64::displaced_access` and
//! `arch_a64::displaced_probe` (`jit/diff_memory.rs`); vCPUs
//! that invalidate each other's are in `smp_tests.rs`, SVM's parked TLB in `svm.rs`.

use super::cet::{CET_SH_STK_EN, CET_WR_SHSTK_EN, CR4_CET};
use super::mem::{AccessKind, tlb_data_index, tlb_displaced_index, tlb_slot};
use super::sys::{CR3_NO_FLUSH, CR4_OSFXSR, CR4_PCIDE, CR4_PGE, CR4_PKE, CR4_SMAP};
use super::test_support::*;
use super::*;
use crate::testkit::{
    CODE_BASE, HLT, Harness, R8, R9, R10, RAX, RCX, RDI, RDX, RSI, RSP, SCRATCH, Stop,
};

const VA: u64 = 0x0000_7f12_3456_0000;
/// In `VA`'s slot.
const RIVAL: u64 = VA + TLB_ENTRIES_PER_MODE as u64 * PAGE;
const THIRD: u64 = RIVAL + TLB_ENTRIES_PER_MODE as u64 * PAGE;
const PA: u64 = SCRATCH;
const RIVAL_PA: u64 = SCRATCH + 5 * PAGE;
const THIRD_PA: u64 = SCRATCH + 6 * PAGE;
const NEW_PA: u64 = SCRATCH + 7 * PAGE;
const FULL: u64 = PTE_PRESENT_WRITABLE_USER;
const PTE_GLOBAL: u64 = 1 << 8;

/// `VA`, `RIVAL` and `THIRD` mapped with `flags`, at supervisor privilege.
fn mapped(flags: [u64; 3]) -> (Harness, PageTables) {
    let mut h = Harness::new(&[HLT]);
    let mut tables = PageTables::new(&mut h.cpu);
    for ((linear, physical), flags) in [(VA, PA), (RIVAL, RIVAL_PA), (THIRD, THIRD_PA)]
        .into_iter()
        .zip(flags)
    {
        // Rights below the leaf only: the upper levels are shared by the three.
        tables.map(&mut h.cpu, linear, physical, &[FULL, FULL, FULL, flags]);
    }
    (h, tables)
}

fn touch(h: &mut Harness, linear: u64, access: AccessKind) -> u64 {
    h.cpu.translate(linear, access, false).unwrap()
}

fn displaced_page(cpu: &Cpu) -> Option<u64> {
    cpu.tlb[tlb_displaced_index(tlb_slot(VA, cpu.cpl == USER_CPL))].page()
}

/// `VA`, stored to, and pushed out by `RIVAL`.
fn displaced(flags: [u64; 3]) -> (Harness, PageTables) {
    let (mut h, tables) = mapped(flags);
    touch(&mut h, VA, AccessKind::Write);
    touch(&mut h, RIVAL, AccessKind::Write);
    assert_eq!(displaced_page(&h.cpu), Some(VA));
    assert_eq!(h.cpu.cached_physical(VA, AccessKind::Write), Some(PA));
    (h, tables)
}

/// Points `VA` at `NEW_PA` without telling the TLB.
fn remap(h: &mut Harness, tables: &PageTables) {
    let entry = tables.entry_address(&h.cpu, VA, 0);
    write_pte(&mut h.cpu, entry, NEW_PA | FULL);
}

#[test]
fn two_pages_of_one_slot_are_both_held() {
    let (mut h, tables) = displaced([FULL; 3]);
    remap(&mut h, &tables);
    // More hits than it takes to swap them, several times over: neither page walks again.
    for _ in 0..5 * TLB_DISPLACED_HITS_PER_SWAP {
        assert_eq!(touch(&mut h, VA + 8, AccessKind::Write), PA + 8);
        assert_eq!(touch(&mut h, RIVAL, AccessKind::Read), RIVAL_PA);
    }
}

/// The JIT's helper for the fills its inline loop leaves (`rep_stos_short`): both translations
/// from the TLB, one of them displaced, and nothing done when one of them needs a walk.
#[test]
#[cfg(feature = "jit")]
fn a_short_fill_uses_displaced_pages_and_leaves_misses_alone() {
    const REP_STOSQ: &[u8] = &[0xf3, 0x48, 0xab];
    const COUNT: u64 = 3;
    const BYTES: u64 = COUNT * 8;
    const FILL: u64 = 0x5a5a_5a5a_5a5a_5a5a;
    let insn = decode::decode(REP_STOSQ).unwrap();
    let next = CODE_BASE + REP_STOSQ.len() as u64;
    let start = VA + PAGE - 12;
    let run = |h: &mut Harness| {
        h.cpu.gpr[RDI] = start;
        h.cpu.gpr[RCX] = COUNT;
        h.cpu.gpr[RAX] = FILL;
        h.cpu.rep_stos_short(&insn, next, BYTES)
    };
    let (mut h, mut tables) = displaced([FULL; 3]);
    tables.map(&mut h.cpu, VA + PAGE, NEW_PA, &[FULL; 4]);
    assert!(!run(&mut h), "the second page is not in the TLB");
    assert_eq!((h.cpu.gpr[RDI], h.cpu.gpr[RCX]), (start, COUNT));
    assert_eq!(h.cpu.ram[(PA + PAGE - 12) as usize], 0);
    touch(&mut h, VA + PAGE, AccessKind::Write);
    let icount = h.cpu.icount;
    assert!(run(&mut h));
    assert_eq!((h.cpu.gpr[RDI], h.cpu.gpr[RCX]), (start + BYTES, 0));
    assert_eq!((h.cpu.icount - icount, h.cpu.rip), (COUNT, next));
    let first = (PA + PAGE - 13) as usize;
    assert_eq!(
        h.cpu.ram[first..first + 13],
        [[0].as_slice(), &[0x5a; 12]].concat()[..]
    );
    let second = NEW_PA as usize;
    assert_eq!(
        h.cpu.ram[second..second + 13],
        [[0x5a; 12].as_slice(), &[0]].concat()[..]
    );
    h.cpu.gpr[RAX] = 1;
    h.cpu.gpr[RCX] = COUNT;
    assert!(
        !h.cpu.rep_stos_short(&insn, next, BYTES),
        "not one repeated byte"
    );
}

#[test]
fn a_displaced_page_in_use_comes_back_to_the_data_entry() {
    let (mut h, _tables) = displaced([FULL; 3]);
    let slot = tlb_slot(VA, false);
    for _ in 1..TLB_DISPLACED_HITS_PER_SWAP {
        touch(&mut h, VA, AccessKind::Read);
        assert_eq!(h.cpu.tlb[tlb_data_index(slot)].page(), Some(RIVAL));
    }
    touch(&mut h, VA, AccessKind::Read);
    assert_eq!(h.cpu.tlb[tlb_data_index(slot)].page(), Some(VA));
    assert_eq!(displaced_page(&h.cpu), Some(RIVAL));
}

#[test]
fn a_third_page_pushes_out_the_displaced_one() {
    let (mut h, tables) = displaced([FULL; 3]);
    touch(&mut h, THIRD, AccessKind::Read);
    assert_eq!(displaced_page(&h.cpu), Some(RIVAL));
    remap(&mut h, &tables);
    assert_eq!(touch(&mut h, VA, AccessKind::Read), NEW_PA);
}

#[test]
fn invlpg_drops_a_displaced_page() {
    for user in [false, true] {
        let (mut h, tables) = mapped([FULL; 3]);
        h.cpu.set_cpl(if user { USER_CPL } else { 0 });
        touch(&mut h, VA, AccessKind::Read);
        touch(&mut h, RIVAL, AccessKind::Read);
        assert_eq!(displaced_page(&h.cpu), Some(VA));
        remap(&mut h, &tables);
        assert_eq!(touch(&mut h, VA, AccessKind::Read), PA);
        h.cpu.invlpg(VA);
        assert_eq!(touch(&mut h, VA, AccessKind::Read), NEW_PA, "user {user}");
    }
}

#[test]
fn flushes_drop_a_displaced_page() {
    type Flush = fn(&mut Cpu);
    let flushes: [(&str, Flush); 3] = [
        ("flush_tlb", |cpu| cpu.flush_tlb()),
        ("non-global", |cpu| cpu.flush_tlb_non_global()),
        ("cr3", |cpu| cpu.write_cr3(cpu.cr3).unwrap()),
    ];
    for (name, flush) in flushes {
        let (mut h, tables) = displaced([FULL; 3]);
        remap(&mut h, &tables);
        flush(&mut h.cpu);
        assert_eq!(touch(&mut h, VA, AccessKind::Read), NEW_PA, "{name}");
    }
}

/// A slot has one global bit for all its pages.
#[test]
fn a_cr3_write_drops_a_displaced_page_unless_the_whole_slot_is_global() {
    const GLOBAL: u64 = FULL | PTE_GLOBAL;
    for (flags, kept) in [
        ([FULL, GLOBAL, FULL], false),
        ([GLOBAL, FULL, FULL], false),
        ([GLOBAL, GLOBAL, FULL], true),
    ] {
        let (mut h, tables) = mapped(flags);
        h.cpu.cr4 |= CR4_PGE;
        touch(&mut h, VA, AccessKind::Read);
        touch(&mut h, RIVAL, AccessKind::Read);
        remap(&mut h, &tables);
        let cr3 = h.cpu.cr3;
        h.cpu.write_cr3(cr3).unwrap();
        let expected = if kept { PA } else { NEW_PA };
        assert_eq!(touch(&mut h, VA, AccessKind::Read), expected, "{flags:x?}");
    }
    // The bit must not come back while the page that cleared it is there.
    let (mut h, tables) = mapped([FULL, GLOBAL, GLOBAL]);
    h.cpu.cr4 |= CR4_PGE;
    touch(&mut h, RIVAL, AccessKind::Read);
    touch(&mut h, VA, AccessKind::Read);
    touch(&mut h, THIRD, AccessKind::Read);
    assert_eq!(displaced_page(&h.cpu), Some(VA));
    remap(&mut h, &tables);
    let cr3 = h.cpu.cr3;
    h.cpu.write_cr3(cr3).unwrap();
    assert_eq!(touch(&mut h, VA, AccessKind::Read), NEW_PA);
}

/// INVLPG of one address in a 2 MiB leaf drops the leaf's other pages wherever they are.
#[test]
fn invlpg_elsewhere_in_a_large_leaf_drops_its_displaced_pages() {
    const LEAF: u64 = 0x0000_5000_0020_0000;
    const LEAF_PA: u64 = 0x40_0000;
    const NEW_LEAF_PA: u64 = 0x60_0000;
    const PAGE_IN_LEAF: u64 = LEAF + 3 * PAGE;
    // A 4 KiB page, in another 1 GiB region.
    const SMALL: u64 = PAGE_IN_LEAF + (1 << 32);
    for swapped in [false, true] {
        let mut h = Harness::new(&[HLT]);
        let mut tables = PageTables::new(&mut h.cpu);
        let leaf = tables.map(
            &mut h.cpu,
            LEAF,
            LEAF_PA,
            &[FULL, FULL, FULL | PTE_A | PTE_D],
        );
        tables.map_4k(&mut h.cpu, SMALL, PA, FULL);
        let pages = [PAGE_IN_LEAF, SMALL];
        touch(&mut h, pages[swapped as usize], AccessKind::Read);
        touch(&mut h, pages[!swapped as usize], AccessKind::Read);
        write_pte(
            &mut h.cpu,
            leaf,
            NEW_LEAF_PA | FULL | PTE_PS | PTE_A | PTE_D,
        );
        assert_eq!(
            h.cpu.cached_physical(PAGE_IN_LEAF, AccessKind::Read),
            Some(LEAF_PA + 3 * PAGE)
        );
        h.cpu.invlpg(LEAF + 9 * PAGE);
        assert_eq!(
            touch(&mut h, PAGE_IN_LEAF, AccessKind::Read),
            NEW_LEAF_PA + 3 * PAGE,
            "swapped {swapped}"
        );
        assert_eq!(touch(&mut h, SMALL, AccessKind::Read), PA);
    }
}

#[test]
fn a_supervisor_page_displaced_in_its_half_faults_for_the_user() {
    let (mut h, _tables) = displaced([PTE_P | PTE_W; 3]);
    h.cpu.set_cpl(USER_CPL);
    for access in [AccessKind::Read, AccessKind::Write] {
        assert!(h.cpu.translate(VA, access, false).is_err());
    }
}

/// SMAP: the kernel's use of a user page under EFLAGS.AC ends with AC.
#[test]
fn clearing_ac_drops_a_displaced_user_page() {
    let supervisor = PTE_P | PTE_W;
    for flags in [[FULL, supervisor, FULL], [supervisor, FULL, FULL]] {
        let (mut h, _tables) = mapped(flags);
        h.cpu.cr4 |= CR4_SMAP;
        h.cpu.eflags |= flags::AC;
        touch(&mut h, VA, AccessKind::Read);
        touch(&mut h, RIVAL, AccessKind::Read);
        // The slot's `tlb_needs_ac` bit must survive the supervisor page's fill.
        let user_page = if flags[0] == FULL { VA } else { RIVAL };
        h.cpu.eflags &= !flags::AC;
        h.cpu.forget_ac_translations();
        assert!(
            h.cpu.translate(user_page, AccessKind::Read, false).is_err(),
            "{flags:x?}"
        );
    }
}

#[test]
fn a_protection_key_change_reaches_a_displaced_page() {
    const KEY_1: u64 = 1 << 59;
    const DENY_KEY_1: u32 = 1 << 2;
    let (mut h, _tables) = mapped([FULL | KEY_1, FULL, FULL]);
    h.cpu.cr4 |= CR4_PKE;
    touch(&mut h, VA, AccessKind::Read);
    touch(&mut h, RIVAL, AccessKind::Read);
    assert_eq!(displaced_page(&h.cpu), Some(VA));
    h.cpu.set_pkru(DENY_KEY_1);
    assert!(h.cpu.translate(VA, AccessKind::Read, false).is_err());
}

#[test]
fn a_page_that_becomes_code_loses_its_displaced_write_right() {
    let (mut h, _tables) = displaced([FULL; 3]);
    h.cpu.mark_code(PA);
    assert_eq!(h.cpu.cached_physical(VA, AccessKind::Write), None);
    assert_eq!(h.cpu.cached_physical(VA, AccessKind::Read), Some(PA));
    h.cpu.write(VA, 8, 1).unwrap();
    assert_eq!(
        h.cpu.page_has_code[(PA >> PAGE_SHIFT) as usize],
        0,
        "the store skipped `code_written`"
    );
}

/// Generated code stores through a displaced entry without going by `phys_write`, which marks every
/// page it writes: the log depends on the entry having lost its write right.
#[test]
fn arming_the_dirty_log_takes_a_displaced_write_right() {
    /// mov [rdi], rax; mov [rsi], rax; mov [rdi], rax; hlt
    const STORE_IN_TURNS: [u8; 10] = [0x48, 0x89, 0x07, 0x48, 0x89, 0x06, 0x48, 0x89, 0x07, 0xf4];
    for jit in [false, true] {
        let mut h = Harness::new(&STORE_IN_TURNS);
        let mut tables = PageTables::new(&mut h.cpu);
        for (linear, physical) in [(CODE_BASE, CODE_BASE), (VA, PA), (RIVAL, RIVAL_PA)] {
            tables.map_4k(&mut h.cpu, linear, physical, FULL);
        }
        if jit && !h.enable_jit() {
            continue;
        }
        h.cpu.gpr[RDI] = VA;
        h.cpu.gpr[RSI] = RIVAL;
        h.run_to_halt();
        h.cpu.page_has_code.dirty_log().arm([7; 16]);
        h.cpu.revoke_all_write_tags();
        assert_eq!(h.cpu.cached_physical(VA, AccessKind::Read), Some(PA));
        assert_eq!(h.cpu.cached_physical(VA, AccessKind::Write), None);
        h.cpu.rip = CODE_BASE;
        h.cpu.halted = false;
        h.run_to_halt();
        for page in [PA, RIVAL_PA] {
            let log = h.cpu.page_has_code.dirty_log();
            assert!(
                log.is_dirty((page >> PAGE_SHIFT) as usize),
                "jit {jit}, page {page:#x}"
            );
        }
    }
}

/// A store that a displaced read-only entry stops walks and fills the data entry. The displaced
/// one must go: nothing would find the older of two entries for a page to take rights from it.
#[test]
fn a_page_never_has_both_entries_of_a_slot() {
    let (mut h, _tables) = mapped([FULL; 3]);
    touch(&mut h, VA, AccessKind::Read);
    touch(&mut h, RIVAL, AccessKind::Read);
    assert_eq!(h.cpu.cached_physical(VA, AccessKind::Write), None);
    touch(&mut h, VA, AccessKind::Write);
    let slot = tlb_slot(VA, false);
    assert_eq!(h.cpu.tlb[tlb_data_index(slot)].page(), Some(VA));
    assert_eq!(displaced_page(&h.cpu), Some(RIVAL));
    // With the data entry empty nothing is pushed out over the displaced one.
    h.cpu.tlb[tlb_data_index(slot)] = TlbEntry::empty(slot);
    h.cpu.tlb[tlb_displaced_index(slot)] = TlbEntry {
        tag: VA | TLB_TAG_READ_ONLY,
        addend: h.cpu.ram_base.wrapping_add(PA).wrapping_sub(VA),
    };
    touch(&mut h, VA, AccessKind::Write);
    assert_eq!(displaced_page(&h.cpu), None);
}

#[test]
fn a_user_page_displaced_by_the_user_is_not_the_kernels() {
    let (mut h, _tables) = mapped([FULL; 3]);
    h.cpu.set_cpl(USER_CPL);
    touch(&mut h, VA, AccessKind::Read);
    touch(&mut h, RIVAL, AccessKind::Read);
    h.cpu.set_cpl(0);
    assert_eq!(h.cpu.cached_physical(VA, AccessKind::Read), None);
}

/// The page-table entry of `VA` is written by the guest itself in the tests below, through this.
const TABLE_ALIAS: u64 = 0x0000_6000_0000_0000;
/// An identity-mapped page, for invpcid's descriptor and the stack.
const LOW_PAGE: u64 = SCRATCH + 9 * PAGE;
const OLD_VALUE: u64 = 0x1111;
const NEW_VALUE: u64 = 0x2222;
/// mov rcx, [rdi]; mov rbx, [rsi]: `VA`, pushed out by `RIVAL`.
const READ_IN_TURNS: [u8; 6] = [0x48, 0x8b, 0x0f, 0x48, 0x8b, 0x1e];
/// mov rsp, rdi; pop rcx; push rcx; mov rsp, rdi; pop rcx: `VA` in the stack entry too
/// (`TLB_HEADER_ENTRIES`), with generated code on aarch64. The push gives the page the write right
/// it needs for that, the second pop finds it.
const READ_THROUGH_RSP: [u8; 9] = [0x48, 0x89, 0xfc, 0x59, 0x51, 0x48, 0x89, 0xfc, 0x59];
/// The ways into the TLB: `VA` displaced, or in the stack entry.
const WARMS: [&[u8]; 2] = [&READ_IN_TURNS, &READ_THROUGH_RSP];
/// mov rcx, [rdi]
const READ_AGAIN: [u8; 3] = [0x48, 0x8b, 0x0f];

/// mov rdi, r8, the same address: ends the use of a probe made through rdi, so that the next access
/// makes its own.
const NEW_PROBE: [u8; 3] = [0x4c, 0x89, 0xc7];
/// `READ_AGAIN`, and the ways that go through `arch_a64::displaced_probe`: loads that share a
/// probe, a vector's, a stack run.
const READS_AGAIN: [&[u8]; 4] = [
    &READ_AGAIN,
    // mov rcx, [rdi]; mov rax, [rdi+8]; mov rdx, [rdi+16]
    &[
        0x48, 0x8b, 0x0f, 0x48, 0x8b, 0x47, 0x08, 0x48, 0x8b, 0x57, 0x10,
    ],
    // movdqu xmm0, [rdi]; movq rcx, xmm0
    &[0xf3, 0x0f, 0x6f, 0x07, 0x66, 0x48, 0x0f, 0x7e, 0xc1],
    // mov rsp, rdi; pop rcx; pop rax; pop rdx
    &[0x48, 0x89, 0xfc, 0x59, 0x58, 0x5a],
];
/// The same for stores to `VA`.
const WRITES: [&[u8]; 4] = [
    &WRITE_VA,
    // mov rcx, [rdi]; mov [rdi+8], rcx; mov [rdi+16], rcx
    &[
        0x48, 0x8b, 0x0f, 0x48, 0x89, 0x4f, 0x08, 0x48, 0x89, 0x4f, 0x10,
    ],
    // movups [rdi], xmm0
    &[0x0f, 0x11, 0x07],
    // lea rsp, [rdi+24]; push rcx; push rcx; push rcx
    &[0x48, 0x8d, 0x67, 0x18, 0x51, 0x51, 0x51],
];
/// mov [rdi], rcx
const WRITE_VA: [u8; 3] = [0x48, 0x89, 0x0f];
const PF_PRESENT: u32 = 1;
const PF_WRITE: u32 = 1 << 1;
const PF_USER: u32 = 1 << 2;

fn page_fault(error_code: u32) -> Stop {
    Stop::Fault {
        vector: super::exception::VECTOR_PAGE_FAULT,
        error_code: Some(error_code),
        software: false,
    }
}

/// Supervisor code at `CODE_BASE`, `VA` and `RIVAL` mapped with `flags`, rdi and rsi on them.
fn program(code: &[&[u8]], flags: u64, jit: bool) -> Option<(Harness, PageTables)> {
    let mut h = Harness::new(&code.concat());
    let mut tables = PageTables::new(&mut h.cpu);
    for (linear, physical, flags) in [
        (CODE_BASE, CODE_BASE, PTE_P | PTE_W),
        (LOW_PAGE, LOW_PAGE, PTE_P | PTE_W),
        (VA, PA, flags),
        (RIVAL, RIVAL_PA, flags),
    ] {
        assert!([VA, RIVAL].contains(&linear) || tlb_slot(linear, false) != tlb_slot(VA, false));
        tables.map(&mut h.cpu, linear, physical, &[FULL, FULL, FULL, flags]);
    }
    h.write_u64(PA, OLD_VALUE);
    h.write_u64(NEW_PA, NEW_VALUE);
    h.cpu.gpr[RDI] = VA;
    h.cpu.gpr[R8] = VA;
    h.cpu.gpr[RSI] = RIVAL;
    h.cpu.gpr[RSP] = LOW_PAGE + PAGE;
    h.cpu.cr4 |= CR4_OSFXSR;
    (!jit || h.enable_jit()).then_some((h, tables))
}

/// The guest remaps `VA` while its translation is displaced and then runs `flush`. Each
/// instruction that must drop the translation does, and without one the old page is still read,
/// so the displaced entry really was in use.
#[test]
fn every_flushing_instruction_reaches_a_displaced_page() {
    const OTHER_PCID: u64 = 5;
    /// mov [r9], r10
    const WRITE_ENTRY: [u8; 3] = [0x4d, 0x89, 0x11];
    /// invpcid rax, [rdx]
    const INVPCID: [u8; 5] = [0x66, 0x0f, 0x38, 0x82, 0x02];
    /// mov cr0, rax and so on
    const TO_CR0: [u8; 3] = [0x0f, 0x22, 0xc0];
    const TO_CR3: [u8; 3] = [0x0f, 0x22, 0xd8];
    const TO_CR4: [u8; 3] = [0x0f, 0x22, 0xe0];
    const GLOBAL: u64 = FULL | PTE_GLOBAL;
    type Operand = fn(&mut Cpu) -> u64;
    let cases: [(&str, &[u8], Operand, u64, bool); 13] = [
        ("nothing", &[0x90], |_| 0, FULL, false),
        ("invlpg", &[0x0f, 0x01, 0x3f], |_| 0, FULL, true),
        ("invlpg, global", &[0x0f, 0x01, 0x3f], |_| 0, GLOBAL, true),
        ("invpcid 0", &INVPCID, |_| 0, FULL, true),
        ("invpcid 1", &INVPCID, |_| 1, FULL, true),
        ("invpcid 2, global", &INVPCID, |_| 2, GLOBAL, true),
        ("invpcid 3", &INVPCID, |_| 3, FULL, true),
        ("cr3", &TO_CR3, |cpu| cpu.cr3, FULL, true),
        ("cr3, global", &TO_CR3, |cpu| cpu.cr3, GLOBAL, false),
        (
            "cr3 with a PCID",
            &TO_CR3,
            |cpu| {
                cpu.cr4 |= CR4_PCIDE;
                cpu.cr3 | OTHER_PCID
            },
            FULL,
            true,
        ),
        (
            // The no-flush bit keeps the new PCID's translations, and these are the old one's.
            "cr3 with a PCID and no flush",
            &TO_CR3,
            |cpu| {
                cpu.cr4 |= CR4_PCIDE;
                cpu.cr3 | OTHER_PCID | CR3_NO_FLUSH
            },
            FULL,
            true,
        ),
        (
            "cr4.pge, global",
            &TO_CR4,
            |cpu| cpu.cr4 & !CR4_PGE,
            GLOBAL,
            true,
        ),
        ("cr0.wp", &TO_CR0, |cpu| cpu.cr0 ^ CR0_WP, FULL, true),
    ];
    let runs = cases
        .iter()
        .flat_map(|case| READS_AGAIN.map(|read| (*case, read)))
        .flat_map(|(case, read)| WARMS.map(|warm| (case, read, warm)));
    for jit in [false, true] {
        for ((name, flush, operand, flags, flushed), read, warm) in runs.clone() {
            let code: [&[u8]; 5] = [warm, &WRITE_ENTRY, flush, read, &[HLT]];
            let Some((mut h, mut tables)) = program(&code, flags, jit) else {
                continue;
            };
            let entry = tables.entry_address(&h.cpu, VA, 0);
            let table = entry & !(PAGE - 1);
            tables.map_4k(&mut h.cpu, TABLE_ALIAS, table, FULL);
            h.cpu.gpr[R9] = TABLE_ALIAS + (entry - table);
            h.cpu.gpr[R10] = NEW_PA | flags;
            h.cpu.gpr[RDX] = LOW_PAGE;
            h.write_u64(LOW_PAGE + 8, VA);
            h.cpu.cr4 |= CR4_PGE;
            h.cpu.gpr[RAX] = operand(&mut h.cpu);
            h.run_to_halt();
            let expected = if flushed { NEW_VALUE } else { OLD_VALUE };
            assert_eq!(
                h.cpu.gpr[RCX], expected,
                "{name}, {warm:02x?}, {read:02x?}, jit {jit}"
            );
        }
    }
}

/// Stores the kernel made with CR0.WP clear must not leave a write right behind for when it is set.
#[test]
fn setting_write_protect_takes_a_displaced_write_right() {
    /// mov [rdi], rcx; mov [rsi], rcx
    const STORES: [u8; 6] = [0x48, 0x89, 0x0f, 0x48, 0x89, 0x0e];
    /// mov cr0, rax
    const TO_CR0: [u8; 3] = [0x0f, 0x22, 0xc0];
    let warms: [&[u8]; 2] = [&STORES, &READ_THROUGH_RSP];
    for (jit, write, warm) in [false, true]
        .map(|jit| WRITES.map(|write| warms.map(|warm| (jit, write, warm))))
        .concat()
        .concat()
    {
        let code: [&[u8]; 4] = [warm, &TO_CR0, write, &[HLT]];
        let Some((mut h, _tables)) = program(&code, PTE_P, jit) else {
            continue;
        };
        h.cpu.gpr[RAX] = h.cpu.cr0 | CR0_WP;
        h.cpu.cr0 &= !CR0_WP;
        let stop = h.run(100);
        assert_eq!(
            stop,
            page_fault(PF_PRESENT | PF_WRITE),
            "{write:02x?}, jit {jit}"
        );
    }
}

/// A page only read so far has a displaced entry that lets no store through: each store finds the
/// right by a walk, and a page without it faults.
#[test]
fn a_displaced_page_that_was_only_read_takes_no_store() {
    for (jit, write) in [false, true]
        .map(|jit| WRITES.map(|write| (jit, write)))
        .concat()
    {
        for (flags, expected) in [
            (PTE_P, page_fault(PF_PRESENT | PF_WRITE)),
            (PTE_P | PTE_W, Stop::Halted),
        ] {
            let code: [&[u8]; 4] = [&READ_IN_TURNS, &NEW_PROBE, write, &[HLT]];
            let Some((mut h, tables)) = program(&code, flags, jit) else {
                continue;
            };
            h.cpu.cr0 |= CR0_WP;
            let stop = h.run(100);
            assert_eq!(stop, expected, "{write:02x?}, jit {jit}");
            let entry = h.read_u64(tables.entry_address(&h.cpu, VA, 0));
            let dirty = entry & PTE_D != 0;
            assert_eq!(dirty, stop == Stop::Halted, "{write:02x?}, jit {jit}");
        }
    }
}

/// A range that starts in a displaced page and ends in the next one, which is elsewhere in memory,
/// is no hit, though the entry has the page of its first byte.
#[test]
fn a_range_that_leaves_a_displaced_page_is_no_hit() {
    const NEXT_PA: u64 = SCRATCH + 11 * PAGE;
    /// What follows the page in physical memory, which the guest must not reach.
    const UNRELATED: u64 = 0xbad;
    const BEFORE_END: u64 = PAGE - 8;
    let values = [OLD_VALUE, NEW_VALUE, 0x3333];
    let places = [PA + BEFORE_END, NEXT_PA, NEXT_PA + 8];
    let reads: [&[u8]; 3] = [
        // mov rcx, [rdi]; mov rax, [rdi+8]; mov rdx, [rdi+16]
        &[
            0x48, 0x8b, 0x0f, 0x48, 0x8b, 0x47, 0x08, 0x48, 0x8b, 0x57, 0x10,
        ],
        // movdqu xmm0, [rdi]; movq rcx, xmm0; pshufd xmm0, xmm0, 0xee; movq rax, xmm0; mov rdx, [rdi+16]
        &[
            0xf3, 0x0f, 0x6f, 0x07, 0x66, 0x48, 0x0f, 0x7e, 0xc1, 0x66, 0x0f, 0x70, 0xc0, 0xee,
            0x66, 0x48, 0x0f, 0x7e, 0xc0, 0x48, 0x8b, 0x57, 0x10,
        ],
        // mov rsp, rdi; pop rcx; pop rax; pop rdx
        &[0x48, 0x89, 0xfc, 0x59, 0x58, 0x5a],
    ];
    let writes: [&[u8]; 3] = [
        // mov [rdi], rcx; mov [rdi+8], rax; mov [rdi+16], rdx
        &[
            0x48, 0x89, 0x0f, 0x48, 0x89, 0x47, 0x08, 0x48, 0x89, 0x57, 0x10,
        ],
        // movq xmm0, rcx; movq xmm1, rax; punpcklqdq xmm0, xmm1; movdqu [rdi], xmm0; mov [rdi+16], rdx
        &[
            0x66, 0x48, 0x0f, 0x6e, 0xc1, 0x66, 0x48, 0x0f, 0x6e, 0xc8, 0x66, 0x0f, 0x6c, 0xc1,
            0xf3, 0x0f, 0x7f, 0x07, 0x48, 0x89, 0x57, 0x10,
        ],
        // lea rsp, [rdi+24]; push rdx; push rax; push rcx
        &[0x48, 0x8d, 0x67, 0x18, 0x52, 0x50, 0x51],
    ];
    for jit in [false, true] {
        for (stores, access) in reads
            .map(|read| (false, read))
            .into_iter()
            .chain(writes.map(|write| (true, write)))
        {
            // The first two touch `VA` and `RIVAL` only: one mov each, a store for the store's
            // rights.
            let warm: &[u8] = if stores {
                &[0x48, 0x89, 0x0f, 0x48, 0x89, 0x0e]
            } else {
                &READ_IN_TURNS
            };
            let Some((mut h, mut tables)) = program(&[warm, &NEW_PROBE, access, &[HLT]], FULL, jit)
            else {
                continue;
            };
            tables.map_4k(&mut h.cpu, VA + PAGE, NEXT_PA, FULL);
            h.cpu.gpr[RDI] = VA + BEFORE_END;
            h.cpu.gpr[R8] = VA + BEFORE_END;
            h.write_u64(PA + PAGE, UNRELATED);
            h.write_u64(PA + PAGE + 8, UNRELATED);
            let registers = [RCX, RAX, RDX];
            for ((value, place), register) in values.into_iter().zip(places).zip(registers) {
                if stores {
                    h.cpu.gpr[register] = value;
                } else {
                    h.write_u64(place, value);
                }
            }
            h.run_to_halt();
            assert_eq!(
                registers.map(|register| h.cpu.gpr[register]),
                values,
                "{access:02x?}, jit {jit}"
            );
            assert_eq!(
                places.map(|place| h.read_u64(place)),
                values,
                "{access:02x?}, jit {jit}"
            );
            assert_eq!(h.read_u64(PA + PAGE), UNRELATED, "{access:02x?}, jit {jit}");
        }
    }
}

/// `clearing_ac_drops_a_displaced_user_page` with stac and clac, in generated code too.
#[test]
fn clac_ends_the_use_of_a_displaced_user_page() {
    const STAC: [u8; 3] = [0x0f, 0x01, 0xcb];
    const CLAC: [u8; 3] = [0x0f, 0x01, 0xca];
    /// pop rcx
    const POP: [u8; 1] = [0x59];
    let accesses: [(&[u8], &[u8]); 2] = [(&READ_IN_TURNS, &READ_AGAIN), (&READ_THROUGH_RSP, &POP)];
    for (jit, (warm, again)) in [false, true].map(|jit| accesses.map(|a| (jit, a))).concat() {
        let code: [&[u8]; 5] = [&STAC, warm, &CLAC, again, &[HLT]];
        let Some((mut h, _tables)) = program(&code, FULL, jit) else {
            continue;
        };
        h.cpu.cr4 |= CR4_SMAP;
        let stop = h.run(100);
        assert_eq!(stop, page_fault(PF_PRESENT), "jit {jit}");
    }
}

/// The two halves of the TLB have displaced entries of their own. The kernel's, for a page the
/// user may not touch, must not serve the user, whether Rust or generated code looks.
#[test]
fn the_kernels_displaced_page_does_not_serve_the_user() {
    for jit in [false, true] {
        for (access, write) in [(READ_AGAIN, 0), (WRITE_VA, PF_WRITE)] {
            // The kernel: stores to both pages, then the access that the displaced entry serves.
            let kernel = [0x48, 0x89, 0x0f, 0x48, 0x89, 0x0e, 0x48, 0x8b, 0x0f, HLT];
            let user_code = kernel.len() as u64;
            let code: [&[u8]; 3] = [&kernel, &access, &[HLT]];
            let Some((mut h, mut tables)) = program(&code, PTE_P | PTE_W, jit) else {
                continue;
            };
            tables.map(
                &mut h.cpu,
                CODE_BASE,
                CODE_BASE,
                &[FULL, FULL, FULL, PTE_P | PTE_U],
            );
            h.run_to_halt();
            assert_eq!(displaced_page(&h.cpu), Some(VA));
            h.cpu.halted = false;
            h.cpu.set_cpl(USER_CPL);
            h.cpu.rip = CODE_BASE + user_code;
            let stop = h.run(100);
            let error_code = PF_PRESENT | PF_USER | write;
            assert_eq!(stop, page_fault(error_code), "jit {jit}");
        }
    }
}

/// A 1 GiB leaf: invlpg of another address in it drops a page of it that was pushed out.
#[test]
fn invlpg_elsewhere_in_a_gigabyte_leaf_drops_its_displaced_pages() {
    const LEAF: u64 = 0x0000_5000_4000_0000;
    const PAGE_IN_LEAF: u64 = LEAF + PA;
    const SMALL: u64 = PAGE_IN_LEAF + (1 << 32);
    let mut h = Harness::new(&[HLT]);
    let mut tables = PageTables::new(&mut h.cpu);
    let leaf = tables.map(&mut h.cpu, LEAF, 0, &[FULL, FULL | PTE_A | PTE_D]);
    tables.map_4k(&mut h.cpu, SMALL, RIVAL_PA, FULL);
    touch(&mut h, PAGE_IN_LEAF, AccessKind::Read);
    touch(&mut h, SMALL, AccessKind::Read);
    assert_eq!(
        h.cpu.cached_physical(PAGE_IN_LEAF, AccessKind::Read),
        Some(PA)
    );
    write_pte(&mut h.cpu, leaf, 0);
    h.cpu.invlpg(LEAF + 700 * PAGE);
    assert!(
        h.cpu
            .translate(PAGE_IN_LEAF, AccessKind::Read, false)
            .is_err()
    );
}

/// `program` with a supervisor shadow stack on `VA`, its top at `VA + SHADOW_STACK_OFFSET`.
fn shadow_stack_program(code: &[&[u8]], jit: bool) -> Option<(Harness, PageTables)> {
    let (mut h, tables) = program(code, FULL, jit)?;
    let shadow_stack_page = PTE_P | PTE_A | PTE_D;
    let entry = tables.entry_address(&h.cpu, VA, 0);
    write_pte(&mut h.cpu, entry, PA | shadow_stack_page);
    h.cpu.cr0 |= CR0_WP;
    h.cpu.cr4 |= CR4_CET;
    h.cpu.cet.s_cet = CET_SH_STK_EN | CET_WR_SHSTK_EN;
    h.cpu.cet.ssp = VA + SHADOW_STACK_OFFSET;
    Some((h, tables))
}

const SHADOW_STACK_OFFSET: u64 = 0x800;
/// wrssq [rdi], rcx; mov rbx, [rsi]: a shadow-stack page, pushed out by `RIVAL`.
const SHADOW_STORE_THEN_RIVAL: [u8; 8] = [0x48, 0x0f, 0x38, 0xf6, 0x0f, 0x48, 0x8b, 0x1e];

/// A shadow-stack store takes no displaced entry, and what it fills instead must not leave the
/// displaced one behind with a write right that was since taken from the page.
#[test]
fn a_shadow_stack_store_to_a_displaced_page_goes_by_the_pages_rights() {
    /// wrssq [rdi + 8], rcx
    const SHADOW_STORE_AGAIN: [u8; 6] = [0x48, 0x0f, 0x38, 0xf6, 0x4f, 0x08];
    const FRAME: usize = (PA >> PAGE_SHIFT) as usize;
    for jit in [false, true] {
        let code: [&[u8]; 4] = [
            &SHADOW_STORE_THEN_RIVAL,
            &[HLT],
            &SHADOW_STORE_AGAIN,
            &[HLT],
        ];
        for (armed, has_code) in [(false, false), (true, false), (false, true)] {
            let Some((mut h, _tables)) = shadow_stack_program(&code, jit) else {
                continue;
            };
            h.cpu.gpr[RCX] = NEW_VALUE;
            h.run_to_halt();
            assert_eq!(displaced_page(&h.cpu), Some(VA));
            if armed {
                h.cpu.page_has_code.dirty_log().arm([7; 16]);
                h.cpu.revoke_all_write_tags();
            }
            if has_code {
                h.cpu.mark_code(PA);
            }
            h.cpu.halted = false;
            h.run_to_halt();
            assert_eq!(h.read_u64(PA + 8), NEW_VALUE);
            // A page with code is not cached again, so its displaced entry, read-only now, may stay.
            assert!(has_code || displaced_page(&h.cpu) != Some(VA));
            assert!(!armed || h.cpu.page_has_code.dirty_log().is_dirty(FRAME));
            assert_eq!(h.cpu.page_has_code[FRAME], 0, "jit {jit}");
        }
    }
}

/// The shadow-stack tag lets ordinary reads through and no ordinary store, displaced or not.
#[test]
fn an_ordinary_store_to_a_displaced_shadow_stack_page_faults() {
    for jit in [false, true] {
        let code: [&[u8]; 4] = [&SHADOW_STORE_THEN_RIVAL, &READ_AGAIN, &WRITE_VA, &[HLT]];
        let Some((mut h, _tables)) = shadow_stack_program(&code, jit) else {
            continue;
        };
        h.cpu.gpr[RCX] = NEW_VALUE;
        let stop = h.run(100);
        assert_eq!(stop, page_fault(PF_PRESENT | PF_WRITE), "jit {jit}");
        assert_eq!(displaced_page(&h.cpu), Some(VA));
        assert_eq!(h.cpu.gpr[RCX], NEW_VALUE);
    }
}

/// The inline `call` and `ret` find the shadow stack's page displaced and leave it to the
/// interpreter.
#[test]
fn a_return_pops_from_a_displaced_shadow_stack_page() {
    // call f; call f; hlt; f: mov rbx, [rsi]; ret
    const CALLS: [u8; 15] = [
        0xe8, 0x06, 0x00, 0x00, 0x00, 0xe8, 0x01, 0x00, 0x00, 0x00, HLT, 0x48, 0x8b, 0x1e, 0xc3,
    ];
    for jit in [false, true] {
        let Some((mut h, _tables)) = shadow_stack_program(&[&CALLS], jit) else {
            continue;
        };
        h.run_to_halt();
        assert_eq!(h.cpu.cet.ssp, VA + SHADOW_STACK_OFFSET);
        assert_eq!(h.read_u64(PA + SHADOW_STACK_OFFSET - 8), CODE_BASE + 10);
    }
}

/// The stack entry (`TLB_HEADER_ENTRIES`) on `VA`, by a push in generated code; `None` where the
/// backend does not use it.
fn stack_entry_on(flags: u64) -> Option<(Harness, PageTables)> {
    if !cfg!(target_arch = "aarch64") {
        return None;
    }
    let (mut h, tables) = program(&[&READ_THROUGH_RSP, &[HLT]], flags, true)?;
    h.run_to_halt();
    assert_eq!(stack_page(&h.cpu), Some(VA));
    h.cpu.rip = CODE_BASE;
    h.cpu.halted = false;
    Some((h, tables))
}

fn stack_page(cpu: &Cpu) -> Option<u64> {
    let entry = cpu.tlb[super::mem::tlb_stack_index(cpu.cpl == USER_CPL)];
    (entry != EMPTY_STACK_ENTRY).then_some(entry.tag << PAGE_SHIFT)
}

#[test]
fn whatever_takes_a_translation_or_the_write_right_empties_the_stack_entry() {
    type Take = fn(&mut Cpu);
    let takes: [(&str, Take); 11] = [
        ("flush_tlb", |cpu| cpu.flush_tlb()),
        ("non-global", |cpu| cpu.flush_tlb_non_global()),
        ("cr3", |cpu| cpu.write_cr3(cpu.cr3).unwrap()),
        ("pkru", |cpu| cpu.set_pkru(1)),
        ("another vCPU's code", |cpu| {
            cpu.page_has_code.set((PA >> PAGE_SHIFT) as usize, 1);
            cpu.code_mark_epoch += 1;
            cpu.revoke_stale_write_tags();
        }),
        ("invlpg", |cpu| cpu.invlpg(VA)),
        // The page may be part of a large leaf.
        ("invlpg elsewhere", |cpu| cpu.invlpg(VA + 9 * PAGE)),
        ("mark_code", |cpu| cpu.mark_code(PA)),
        ("dirty log", |cpu| {
            cpu.page_has_code.dirty_log().arm([7; 16]);
            cpu.revoke_all_write_tags();
        }),
        ("AC", |cpu| {
            cpu.tlb_holds_ac_translations = true;
            cpu.forget_ac_translations();
        }),
        // An older walk's rights.
        ("a new walk", |cpu| {
            let slot = tlb_slot(VA, false);
            cpu.tlb[tlb_data_index(slot)] = TlbEntry::empty(slot);
            cpu.translate(VA, AccessKind::Read, false).unwrap();
        }),
    ];
    let mut kept = Vec::new();
    for (name, take) in takes {
        let Some((mut h, _tables)) = stack_entry_on(FULL) else {
            return;
        };
        take(&mut h.cpu);
        if stack_page(&h.cpu).is_some() {
            kept.push(name);
        }
    }
    assert!(kept.is_empty(), "the entry survived {kept:?}");
}

/// popf in generated code leaves AC clear with the translations made under it still held, and an
/// interrupt can be delivered before the next step: its frame must fault on the user page, and
/// the handler must not find the page in the stack entry.
#[test]
fn an_interrupt_frame_does_not_go_to_a_user_page_held_since_ac_was_set() {
    const STAC: [u8; 3] = [0x0f, 0x01, 0xcb];
    const VECTOR: u8 = 0x40;
    const FRAME_TOP: u64 = 0x100;
    for jit in [false, true] {
        let code: [&[u8]; 3] = [&STAC, &READ_THROUGH_RSP, &[HLT]];
        let Some((mut h, mut tables)) = program(&code, FULL, jit) else {
            continue;
        };
        install_idt(&mut h);
        for page in [IDT_BASE, GDT_BASE] {
            tables.map(&mut h.cpu, page, page, &[FULL, FULL, FULL, PTE_P | PTE_W]);
        }
        h.cpu.cr4 |= CR4_SMAP;
        h.run_to_halt();
        if jit && cfg!(target_arch = "aarch64") {
            assert_eq!(stack_page(&h.cpu), Some(VA));
        }
        h.cpu.eflags &= !flags::AC;
        h.cpu.gpr[RSP] = VA + FRAME_TOP;
        let before = h.read_u64(PA + FRAME_TOP - 8);
        // The page fault cannot push its frame either: a triple fault.
        let exit = h.cpu.deliver_hardware_interrupt(VECTOR);
        assert!(exit.is_some(), "jit {jit}: the frame was pushed");
        assert_eq!(h.cpu.cr2, VA + FRAME_TOP - 8, "jit {jit}");
        assert_eq!(h.read_u64(PA + FRAME_TOP - 8), before, "jit {jit}");
        assert_eq!(stack_page(&h.cpu), None, "jit {jit}");
    }
}

/// SVM's parked TLB comes back with its stack entry, so a right is taken from that one too.
#[test]
fn a_page_that_becomes_code_empties_the_parked_stack_entry() {
    let Some((mut h, _tables)) = stack_entry_on(FULL) else {
        return;
    };
    let mut parked = super::svm::ParkedTlb::empty();
    core::mem::swap(&mut parked.entries, &mut h.cpu.tlb);
    h.cpu.svm.parked_tlb = Some(parked);
    h.cpu.mark_code(PA);
    let parked = h.cpu.svm.parked_tlb.take().unwrap();
    assert_eq!(
        parked.entries[super::mem::tlb_stack_index(false)],
        EMPTY_STACK_ENTRY
    );
}

#[test]
fn the_kernels_stack_entry_does_not_serve_the_user() {
    let Some((mut h, mut tables)) = stack_entry_on(PTE_P | PTE_W) else {
        return;
    };
    let user_code = PTE_P | PTE_U;
    tables.map(
        &mut h.cpu,
        CODE_BASE,
        CODE_BASE,
        &[FULL, FULL, FULL, user_code],
    );
    h.cpu.flush_tlb();
    h.run_to_halt();
    assert_eq!(stack_page(&h.cpu), Some(VA));
    h.cpu.halted = false;
    h.cpu.set_cpl(USER_CPL);
    h.cpu.rip = CODE_BASE;
    assert_eq!(h.run(100), page_fault(PF_PRESENT | PF_USER));
}

/// A shadow-stack page can be read through rsp, but the entry it is read through is not the
/// stack's: a push still faults.
#[test]
fn a_shadow_stack_page_does_not_get_the_stack_entry() {
    for jit in [false, true] {
        // mov rsp, rdi; pop rbx; pop rbx; push rbx
        let through_rsp = [0x48, 0x89, 0xfc, 0x5b, 0x90, 0x5b, 0x90, 0x53];
        let code: [&[u8]; 3] = [&SHADOW_STORE_THEN_RIVAL, &through_rsp, &[HLT]];
        let Some((mut h, _tables)) = shadow_stack_program(&code, jit) else {
            continue;
        };
        assert_eq!(h.run(100), page_fault(PF_PRESENT | PF_WRITE), "jit {jit}");
        assert_ne!(stack_page(&h.cpu), Some(VA));
    }
}

/// Accesses through rsp around the end of a page, with either page in the stack entry, or
/// neither: the two are not neighbours in memory, and what is must stay as it was.
#[test]
fn accesses_across_the_stack_entrys_page_are_split() {
    const NEXT_PA: u64 = SCRATCH + 11 * PAGE;
    const WINDOW: u64 = 32;
    let accesses: [&[u8]; 13] = [
        &[0x8a, 0x04, 0x24],             // mov al, [rsp]
        &[0x88, 0x0c, 0x24],             // mov [rsp], cl
        &[0x48, 0x8b, 0x04, 0x24],       // mov rax, [rsp]
        &[0x48, 0x89, 0x0c, 0x24],       // mov [rsp], rcx
        &[0x48, 0x8b, 0x44, 0x24, 0x05], // mov rax, [rsp+5]
        &[0x89, 0x4c, 0x24, 0x03],       // mov [rsp+3], ecx
        &[0x0f, 0x10, 0x04, 0x24],       // movups xmm0, [rsp]
        &[0x0f, 0x11, 0x4c, 0x24, 0x04], // movups [rsp+4], xmm1
        &[0x51],                         // push rcx
        &[0x58],                         // pop rax
        &[0x51, 0x52, 0x51],             // push rcx; push rdx; push rcx
        &[0x58, 0x5a, 0x5b],             // pop rax; pop rdx; pop rbx
        // mov rax, [rsp]; mov [rsp+8], rcx; mov rdx, [rsp+16]
        &[
            0x48, 0x8b, 0x04, 0x24, 0x48, 0x89, 0x4c, 0x24, 0x08, 0x48, 0x8b, 0x54, 0x24, 0x10,
        ],
    ];
    // mov rsp, rbp; push rbx; mov rsp, rdi
    const TOUCH: [u8; 7] = [0x48, 0x89, 0xec, 0x53, 0x48, 0x89, 0xfc];
    for (access, ordered) in accesses.iter().flat_map(|&a| [(a, false), (a, true)]) {
        for start in VA + PAGE - WINDOW..VA + PAGE + WINDOW {
            for touched in [VA + 0x100, VA + PAGE + 0x100] {
                let run = |jit: bool| {
                    // Past the exit of the block the touch is in, so that it is in the entry.
                    let code: [&[u8]; 4] = [&TOUCH, &[0xeb, 0x00], access, &[HLT]];
                    let (mut h, mut tables) = program(&code, FULL, false).unwrap();
                    tables.map_4k(&mut h.cpu, VA + PAGE, NEXT_PA, FULL);
                    for (index, page) in [PA, PA + PAGE, NEXT_PA - PAGE, NEXT_PA].iter().enumerate()
                    {
                        for (at, byte) in h.cpu.ram[*page as usize..][..PAGE as usize]
                            .iter_mut()
                            .enumerate()
                        {
                            *byte = (index * 50 + at * 7) as u8;
                        }
                    }
                    h.cpu.gpr[RDI] = start;
                    h.cpu.gpr[crate::testkit::RBP] = touched;
                    h.cpu.gpr[RCX] = 0x0102_0304_0506_0708;
                    h.cpu.gpr[RDX] = 0x1112_1314_1516_1718;
                    h.cpu.ordered_memory = ordered;
                    if jit {
                        if !h.enable_jit() {
                            return None;
                        }
                        h.cpu.jit.as_mut().unwrap().set_ordered_memory(ordered);
                    }
                    h.run_to_halt();
                    let memory = h.cpu.ram[SCRATCH as usize..][..12 * PAGE as usize].to_vec();
                    let xmm = h.cpu.xmm;
                    Some((h.cpu.gpr, xmm, memory))
                };
                let expected = run(false).unwrap();
                let Some(actual) = run(true) else {
                    return;
                };
                assert!(
                    actual == expected,
                    "{access:02x?} at {start:#x}, {touched:#x} touched, ordered {ordered}"
                );
            }
        }
    }
}

/// An empty stack entry is no page's, whatever is in rsp.
#[test]
fn an_empty_stack_entry_misses_every_address() {
    // pop rax; hlt
    for rsp in [
        0,
        7,
        1 << 47,
        1 << 63,
        u64::MAX << 12,
        u64::MAX - 7,
        u64::MAX,
        u64::MAX >> 12,
    ] {
        let run = |jit: bool| {
            let (mut h, _tables) = program(&[&[0x58, HLT]], FULL, jit)?;
            h.cpu.gpr[RSP] = rsp;
            Some(h.run(100))
        };
        let expected = run(false).unwrap();
        assert_ne!(expected, Stop::Halted);
        assert!(run(true).is_none_or(|stop| stop == expected), "{rsp:#x}");
    }
}
