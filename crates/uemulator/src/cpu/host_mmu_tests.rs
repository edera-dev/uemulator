//! That the VM's tables hold no more than the soft TLB would allow: what goes in, and that
//! everything that takes a translation or a right away takes it out of them. No hypervisor is
//! needed: the tests read the tables. Running the code in the VM is the differential corpus' part,
//! with `UEMULATOR_TEST_HOST_MMU=on`.

use super::*;
use crate::cpu::flags::AC;
use crate::cpu::sys::{CR4_PKE, CR4_SMAP};
use crate::cpu::test_support::*;
use crate::testkit::{HLT, Harness, SCRATCH};

const VA: u64 = 0x0000_7f12_3456_0000;
const PA: u64 = SCRATCH;
const NEW_PA: u64 = SCRATCH + 0x40_000;
/// Where the tests' RAM is in the VM's physical space.
const RAM_PHYSICAL: u64 = 0x10_0000_0000;
const FULL: u64 = PTE_PRESENT_WRITABLE_USER;
/// A leaf that has been stored through.
const USED: u64 = FULL | PTE_A | PTE_D;
const WRITE: bool = true;
const READ: bool = false;

/// What the VM may do at `linear`: the guest-physical address and whether it may store.
fn mapping(cpu: &Cpu, linear: u64) -> Option<(u64, bool)> {
    let tables = &cpu.host_mmu.as_ref().unwrap().tables;
    let (physical, rights) = tables.walk(linear)?;
    Some((physical - RAM_PHYSICAL, rights.write))
}

/// A user program's vCPU with the 4 KiB page `VA` at `PA`, and tables that have seen nothing.
fn guest(leaf: u64) -> (Harness, PageTables) {
    let mut h = Harness::new(&[HLT]);
    let mut tables = PageTables::new(&mut h.cpu);
    tables.map(&mut h.cpu, VA, PA, &[FULL, FULL, FULL, leaf]);
    h.cpu.host_mmu = Some(Box::new(HostMmu::without_vm(RAM_PHYSICAL)));
    set_cpl(&mut h.cpu, USER_CPL);
    (h, tables)
}

fn set_cpl(cpu: &mut Cpu, cpl: u8) {
    cpu.set_cpl(cpl);
    cpu.host_mmu_follow_cpl();
}

/// `guest` after a store to `VA`.
fn stored() -> (Harness, PageTables) {
    let (mut h, tables) = guest(FULL);
    assert!(h.cpu.host_mmu_map(VA, WRITE));
    assert_eq!(mapping(&h.cpu, VA), Some((PA, true)));
    (h, tables)
}

fn set_leaf(h: &mut Harness, tables: &PageTables, linear: u64, value: u64) {
    let entry = tables.entry_address(&h.cpu, linear, 0);
    write_pte(&mut h.cpu, entry, value);
}

#[test]
fn a_load_maps_the_page_for_loads_until_a_store_sets_dirty() {
    let (mut h, tables) = guest(FULL);
    assert!(h.cpu.host_mmu_map(VA + 8, READ));
    assert_eq!(mapping(&h.cpu, VA), Some((PA, false)));
    let leaf = tables.entry_address(&h.cpu, VA, 0);
    assert_eq!(read_pte(&h.cpu, leaf) & (PTE_A | PTE_D), PTE_A);
    assert!(h.cpu.host_mmu_map(VA + 8, WRITE));
    assert_eq!(mapping(&h.cpu, VA), Some((PA, true)));
    assert_eq!(read_pte(&h.cpu, leaf) & (PTE_A | PTE_D), PTE_A | PTE_D);
}

#[test]
fn what_the_guest_may_not_do_is_not_mapped_and_leaves_no_trace() {
    for (leaf, access) in [(0, READ), (PTE_P | PTE_U, WRITE), (PTE_P | PTE_W, READ)] {
        let (mut h, _tables) = guest(leaf);
        h.cpu.cr2 = 0x1234;
        assert!(!h.cpu.host_mmu_map(VA, access), "{leaf:#x}");
        assert_eq!(mapping(&h.cpu, VA), None, "{leaf:#x}");
        assert_eq!(h.cpu.cr2, 0x1234);
    }
    let (mut h, _tables) = guest(FULL);
    for linear in [GUEST_LINEAR_LIMIT, 1 << 63, u64::MAX] {
        assert!(!h.cpu.host_mmu_map(linear, READ));
    }
}

/// Neither an address that no RAM is at, nor the APIC's page.
#[test]
fn a_devices_page_is_never_mapped() {
    const LAPIC: u64 = 0xfee0_0000;
    for physical in [LAPIC, HARNESS_END] {
        let (mut h, tables) = guest(FULL);
        set_leaf(&mut h, &tables, VA, physical | USED);
        for access in [READ, WRITE] {
            assert!(!h.cpu.host_mmu_map(VA, access));
            assert_eq!(mapping(&h.cpu, VA), None);
        }
    }
}
const HARNESS_END: u64 = crate::testkit::HARNESS_RAM_BYTES as u64;

#[test]
fn neighbours_come_along_with_the_rights_they_already_have() {
    let (mut h, mut tables) = guest(FULL);
    let neighbours = [
        (1, USED, Some(true)),
        (2, FULL | PTE_A, Some(false)),
        (3, FULL, None),
        (4, FULL | PTE_D, None),
        (5, USED & !PTE_U, None),
        (6, USED & !PTE_W, Some(false)),
        (7, 0, None),
        (FAULT_AROUND_PAGES, USED, None),
    ];
    for (page, flags, _) in neighbours {
        tables.map(
            &mut h.cpu,
            VA + page * PAGE,
            PA + page * PAGE,
            &[FULL, FULL, FULL, flags],
        );
    }
    // Code, which stores have to be told about.
    let code = PA + 8 * PAGE;
    tables.map(&mut h.cpu, VA + 8 * PAGE, code, &[FULL, FULL, FULL, USED]);
    h.cpu.mark_code(code);
    assert!(h.cpu.host_mmu_map(VA, READ));
    for (page, flags, writable) in neighbours {
        let expected = writable.map(|writable| (PA + page * PAGE, writable));
        let linear = VA + page * PAGE;
        assert_eq!(mapping(&h.cpu, linear), expected, "page {page}");
        let entry = tables.entry_address(&h.cpu, linear, 0);
        assert_eq!(read_pte(&h.cpu, entry) & 0xfff, flags, "page {page}");
    }
    assert_eq!(mapping(&h.cpu, VA + 8 * PAGE), Some((code, false)));
}

#[test]
fn a_large_leaf_brings_its_pages_and_loses_them_together() {
    const LINEAR: u64 = VA & !(TWO_MIB - 1);
    const PHYSICAL: u64 = 2 * TWO_MIB;
    let (mut h, mut tables) = guest(FULL);
    // In another table than `VA`'s.
    let linear = LINEAR + TWO_MIB;
    tables.map(&mut h.cpu, linear, PHYSICAL, &[FULL, FULL, USED]);
    assert!(h.cpu.host_mmu_map(linear + 5 * PAGE, WRITE));
    for page in 0..FAULT_AROUND_LARGE_PAGES {
        let expected = Some((PHYSICAL + page * PAGE, true));
        assert_eq!(mapping(&h.cpu, linear + page * PAGE), expected);
    }
    // Any address in the leaf takes all of it.
    h.cpu.invlpg(linear + 9 * PAGE);
    for page in 0..FAULT_AROUND_LARGE_PAGES {
        assert_eq!(mapping(&h.cpu, linear + page * PAGE), None);
    }
}

#[test]
fn whatever_flushes_the_tlb_empties_the_tables() {
    type Flush = fn(&mut Cpu);
    let flushes: [(&str, Flush); 6] = [
        ("invlpg", |cpu| cpu.invlpg(VA + 1)),
        ("flush", |cpu| cpu.flush_tlb()),
        ("non-global", |cpu| cpu.flush_tlb_non_global()),
        ("cr3", |cpu| cpu.write_cr3(cpu.cr3).unwrap()),
        ("pkru", |cpu| {
            cpu.cr4 |= CR4_PKE;
            cpu.set_pkru(cpu.pkru ^ 0b11);
        }),
        ("privilege", |cpu| set_cpl(cpu, 0)),
    ];
    for (name, flush) in flushes {
        let (mut h, tables) = stored();
        set_leaf(&mut h, &tables, VA, NEW_PA | USED);
        flush(&mut h.cpu);
        assert_eq!(mapping(&h.cpu, VA), None, "{name}");
        assert!(h.cpu.host_mmu_map(VA, READ), "{name}");
        assert_eq!(mapping(&h.cpu, VA), Some((NEW_PA, true)), "{name}");
    }
}

/// `mprotect` to read-only, then INVLPG.
#[test]
fn a_narrowed_page_is_read_only_after_its_invlpg() {
    let (mut h, tables) = stored();
    set_leaf(&mut h, &tables, VA, PA | USED & !PTE_W);
    h.cpu.invlpg(VA);
    assert!(!h.cpu.host_mmu_map(VA, WRITE));
    assert!(h.cpu.host_mmu_map(VA, READ));
    assert_eq!(mapping(&h.cpu, VA), Some((PA, false)));
}

#[test]
fn an_invlpg_elsewhere_leaves_the_page() {
    let (mut h, _tables) = stored();
    h.cpu.invlpg(VA + PAGE);
    assert_eq!(mapping(&h.cpu, VA), Some((PA, true)));
}

#[test]
fn stores_to_a_page_that_gains_code_are_seen_again() {
    let (mut h, _tables) = stored();
    h.cpu.mark_code(PA);
    assert_eq!(mapping(&h.cpu, VA), Some((PA, false)));
    assert!(!h.cpu.host_mmu_map(VA, WRITE), "the store has to be seen");
    assert_eq!(mapping(&h.cpu, VA), Some((PA, false)));
}

/// `mark_code` of another vCPU, which this one hears of later.
#[test]
fn a_page_another_vcpu_marked_loses_its_stores() {
    let (mut h, _tables) = stored();
    h.cpu.page_has_code.set((PA / PAGE) as usize, 1);
    h.cpu.code_mark_epoch += 1;
    h.cpu.revoke_stale_write_tags();
    assert_eq!(mapping(&h.cpu, VA), Some((PA, false)));
}

#[test]
fn the_first_store_after_a_checkpoint_is_seen() {
    let (mut h, _tables) = stored();
    h.cpu.page_has_code.dirty_log().arm([7; 16]);
    h.cpu.revoke_all_write_tags();
    assert_eq!(mapping(&h.cpu, VA), Some((PA, false)));
    assert!(
        !h.cpu
            .page_has_code
            .dirty_log()
            .is_dirty((PA / PAGE) as usize)
    );
    let may_retry = h.cpu.host_mmu_map(VA, WRITE);
    let marked = h
        .cpu
        .page_has_code
        .dirty_log()
        .is_dirty((PA / PAGE) as usize);
    assert!(marked || !may_retry, "a store the log did not see");
}

#[test]
fn a_page_smap_opens_with_ac_goes_when_ac_is_cleared() {
    let (mut h, _tables) = guest(FULL);
    set_cpl(&mut h.cpu, 0);
    h.cpu.cr4 |= CR4_SMAP;
    assert!(!h.cpu.host_mmu_map(VA, READ));
    assert_eq!(mapping(&h.cpu, VA), None);
    h.cpu.eflags |= AC;
    if h.cpu.host_mmu_map(VA, READ) {
        assert_eq!(mapping(&h.cpu, VA), Some((PA, false)));
    }
    h.cpu.eflags &= !AC;
    h.cpu.forget_ac_translations();
    assert_eq!(mapping(&h.cpu, VA), None);
}

/// A device's page in place of the RAM that was there: nothing of the old one stays behind, even
/// without an INVLPG, once the guest's access has gone to the walk.
#[test]
fn a_page_that_cannot_be_mapped_any_more_is_unmapped() {
    let (mut h, tables) = guest(FULL);
    assert!(h.cpu.host_mmu_map(VA, READ));
    set_leaf(&mut h, &tables, VA, HARNESS_END | USED);
    h.cpu.flush_tlb();
    assert!(!h.cpu.host_mmu_map(VA, READ));
    assert_eq!(mapping(&h.cpu, VA), None);
}
