//! The displaced TLB entries (`TLB_DISPLACED_OFFSET`): what a page pushed out of its slot may still
//! be used for, and that everything that takes a translation or a right away from a data entry
//! takes it from the displaced one too. A stale one hands the guest memory it no longer maps.
//! Generated code uses them through `arch_a64::displaced_access` (`jit/diff_memory.rs`); vCPUs
//! that invalidate each other's are in `smp_tests.rs`, SVM's parked TLB in `svm.rs`.

use super::mem::{AccessKind, tlb_data_index, tlb_displaced_index, tlb_slot};
use super::sys::{CR4_PGE, CR4_PKE, CR4_SMAP};
use super::test_support::*;
use super::*;
use crate::testkit::{CODE_BASE, HLT, Harness, RDI, RSI, SCRATCH};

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
