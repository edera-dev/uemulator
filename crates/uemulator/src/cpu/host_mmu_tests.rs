//! That the VM's tables hold no more than the soft TLB would allow: what goes in, and that
//! everything that takes a translation or a right away takes it out of them. No hypervisor is
//! needed: the tests read the tables. Running the code in the VM is the differential corpus' part,
//! with `UEMULATOR_TEST_HOST_MMU=on`.

use super::*;
use crate::cpu::flags::AC;
use crate::cpu::sys::{CR4_PKE, CR4_SMAP};
use crate::cpu::test_support::*;
use crate::jit::host_mmu::HostMmu;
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
    h.cpu.host_mmu = Some(HostMmu::without_vm(RAM_PHYSICAL).into());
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

/// A guest that rewrites a leaf without invalidating it, to a page that is not RAM, gets no
/// mapping out of the soft TLB's stale read-only entry; to another RAM page, it gets that page.
#[test]
fn a_leaf_rewritten_without_invalidation_does_not_map_a_page_outside_ram() {
    let (mut h, tables) = guest(FULL);
    assert!(h.cpu.host_mmu_map(VA, READ));
    set_leaf(&mut h, &tables, VA, HARNESS_END | USED);
    assert!(!h.cpu.host_mmu_map(VA, WRITE));
    assert_eq!(mapping(&h.cpu, VA), None);

    let (mut h, tables) = guest(FULL);
    assert!(h.cpu.host_mmu_map(VA, READ));
    set_leaf(&mut h, &tables, VA, NEW_PA | USED);
    assert!(h.cpu.host_mmu_map(VA, WRITE));
    assert_eq!(mapping(&h.cpu, VA), Some((NEW_PA, true)));
}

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
    let flushes: [(&str, Flush); 8] = [
        ("invlpg", |cpu| cpu.invlpg(VA + 1)),
        ("flush", |cpu| cpu.flush_tlb()),
        ("non-global", |cpu| cpu.flush_tlb_non_global()),
        ("cr3", |cpu| cpu.write_cr3(cpu.cr3).unwrap()),
        ("pkru", |cpu| {
            cpu.cr4 |= CR4_PKE;
            // Of key 1; the page has key 0.
            cpu.set_pkru(cpu.pkru ^ 0b1100);
        }),
        ("privilege", |cpu| set_cpl(cpu, 0)),
        ("invlpgb elsewhere", |cpu| cpu.take_shootdown_of(VA)),
        // VMRUN and #VMEXIT.
        ("svm", |cpu| {
            cpu.swap_parked_tlb(&mut crate::cpu::svm::ParkedTlb::empty())
        }),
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

/// What needs the VM: skipped without a hypervisor, unless `UEMULATOR_TEST_REQUIRE_HOST_MMU=1`.
mod in_the_vm {
    use std::sync::Arc;

    use super::*;
    use crate::HostMmuMode;
    use crate::cpu::{BeforeStep, WallClock, std_host_clock};
    use crate::jit::host_mmu::{MachineStatus, Policy, biased, tests::vm_or_skip};
    use crate::testkit::{R8, R9, RAX, RBX, RCX, RDI, RDX, RSI, Stop, fake_bzimage, run_machine};

    const COUNT: u64 = 1000;
    /// mov ecx, COUNT; mov [rdi+rcx*8], rcx; add rax, [rdi+rcx*8]; dec ecx; jnz back; hlt
    const SUM: [u8; 18] = [
        0xb9, 0xe8, 0x03, 0x00, 0x00, 0x48, 0x89, 0x0c, 0xcf, 0x48, 0x03, 0x04, 0xcf, 0xff, 0xc9,
        0x75, 0xf4, 0xf4,
    ];

    /// A harness whose JIT runs everything in the VM.
    fn direct(code: &[u8]) -> Option<(Harness, Arc<MachineStatus>)> {
        vm_or_skip()?;
        let mut h = Harness::new(code);
        assert!(h.enable_jit());
        let status = Arc::new(MachineStatus::default());
        h.cpu.host_mmu_policy = Policy::new(HostMmuMode::On, status.clone());
        Some((h, status))
    }

    #[test]
    fn a_snippet_runs_in_the_vm() {
        let Some((mut h, status)) = direct(&SUM) else {
            return;
        };
        h.cpu.gpr[RDI] = SCRATCH;
        h.cpu.gpr[RAX] = 0;
        h.run_to_halt();
        assert_eq!(h.cpu.gpr[RAX], COUNT * (COUNT + 1) / 2);
        assert_eq!(h.cpu.gpr[RCX], 0);
        assert_eq!(h.read_u64(SCRATCH + 8 * COUNT), COUNT);
        assert!(status.runs() > 0, "{}", status.report(HostMmuMode::On));
        assert!(h.cpu.host_mmu.is_some());
    }

    /// lea rdi, [SCRATCH]; then `SUM`, and a reset through the keyboard controller.
    #[test]
    fn a_machine_runs_in_the_vm() {
        if vm_or_skip().is_none() {
            return;
        }
        let mut code = vec![0xbf];
        code.extend((SCRATCH as u32).to_le_bytes());
        code.extend(&SUM[..SUM.len() - 1]);
        // mov al, 0xfe; out 0x64, al; hlt
        code.extend([0xb0, 0xfe, 0xe6, 0x64, 0xf4]);
        let run = run_machine(
            fake_bzimage(&code),
            crate::JitMode::On,
            std::time::Duration::from_secs(60),
            |config| config.host_mmu(HostMmuMode::On),
        );
        assert_eq!(run.exit, crate::ExitReason::Reset);
        assert!(run.host_mmu_runs > 0);
    }

    /// The hooks once more with a processor's TLB behind the tables: each store is followed by
    /// something that takes the page away, and another one that has to notice.
    #[test]
    fn a_remapped_page_is_not_reached_through_the_vms_tlb() {
        /// mov [rdi], rax; mov [rsi], r8; invlpg [rdi]; mov [rdi], rax; hlt
        const CODE: [u8; 13] = [
            0x48, 0x89, 0x07, 0x4c, 0x89, 0x06, 0x0f, 0x01, 0x3f, 0x48, 0x89, 0x07, 0xf4,
        ];
        let Some((mut h, status)) = direct(&CODE) else {
            return;
        };
        let mut tables = PageTables::new(&mut h.cpu);
        for region in 0..HARNESS_END / TWO_MIB {
            let address = region * TWO_MIB;
            tables.map(&mut h.cpu, address, address, &[FULL, FULL, FULL]);
        }
        let leaf = tables.map(&mut h.cpu, VA, PA, &[FULL; 4]);
        h.cpu.flush_tlb();
        h.cpu.gpr[RDI] = VA;
        h.cpu.gpr[RSI] = leaf;
        h.cpu.gpr[R8] = NEW_PA | FULL;
        h.cpu.gpr[RAX] = 7;
        h.run_to_halt();
        assert_eq!((h.read_u64(PA), h.read_u64(NEW_PA)), (7, 7));
        assert!(status.runs() > 0);
    }

    /// A loop whose rounds each move `rdx` by less than `PROOF_REACH`, and that accesses memory in
    /// its first round and its last. `Gen::vector_loop` makes a second copy of it for the rounds
    /// after the first, which has to look at the address itself.
    ///
    /// mov ecx, 1; 1: sub rdx, STEP / 8; cmp ecx, 1; jne 2f; ACCESS; mov rcx, r8; sub rcx, 1;
    /// jnz 1b; 2: sub rcx, 1; jnz 1b; inc r9; hlt
    fn stepping_loop(access: [u8; 4]) -> Vec<u8> {
        let mut code = vec![
            0xb9, 0x01, 0x00, 0x00, 0x00, 0x48, 0x81, 0xea, 0xf8, 0xff, 0xff, 0x0f, 0x83, 0xf9,
            0x01, 0x75, 0x0d,
        ];
        code.extend(access);
        code.extend([
            0x4c, 0x89, 0xc1, 0x48, 0x83, 0xe9, 0x01, 0x75, 0xe7, 0x48, 0x83, 0xe9, 0x01, 0x75,
            0xe1, 0x49, 0xff, 0xc1, HLT,
        ]);
        code
    }
    const STEP: u64 = 0x0fff_fff8 * 8;
    /// mov rax, [rbx + rdx * 8]
    const LOAD: [u8; 4] = [0x48, 0x8b, 0x04, 0xd3];
    /// mov [rbx + rdx * 8], rsi
    const STORE: [u8; 4] = [0x48, 0x89, 0x34, 0xd3];
    const MARKER: u64 = 0x4141_4141_4141_4141;

    /// Makes `policy` see enough long stretches of `cr3`'s user code to choose the VM by itself.
    fn train(policy: &mut Policy, cr3: u64) {
        const LONG: u64 = 1 << 40;
        policy.cpl_changes(0, USER_CPL, cr3, 0);
        policy.cpl_changes(USER_CPL, 0, cr3, LONG);
        assert!(policy.wants_direct(true, cr3));
    }

    /// User code goes in steps from an address it may use to that of `field`, the emulator's
    /// memory as the VM has it. It must get the #PF that the guest's page tables have for it,
    /// or the #GP of an address that is not canonical.
    fn assert_user_code_faults_at(mode: HostMmuMode, access: [u8; 4], field: fn(&Cpu) -> u64) {
        const GENERAL_PROTECTION: u8 = 13;
        const PAGE_FAULT: u8 = 14;
        const ERROR_USER: u32 = 1 << 2;
        const ERROR_WRITE: u32 = 1 << 1;
        /// Above the harness' RAM, where a load reads nothing and a store does nothing.
        const FIRST: u64 = 1 << 28;
        let Some((mut h, status)) = direct(&stepping_loop(access)) else {
            return;
        };
        crate::cpu::legacy_support::make_identity_map_user_accessible(&mut h);
        h.cpu.host_mmu_policy = Policy::new(mode, status.clone());
        if mode == HostMmuMode::Auto {
            train(&mut h.cpu.host_mmu_policy, h.cpu.cr3);
            h.cpu.wall_clock = Some(WallClock::new(Arc::new(|| 0)));
        }
        let target = biased(field(&h.cpu));
        assert!(target >> 63 != 0);
        let rounds = (target.wrapping_neg() + FIRST).div_ceil(STEP);
        h.cpu.set_cpl(USER_CPL);
        h.cpu.gpr[RAX] = 0;
        h.cpu.gpr[RBX] = target.wrapping_add(rounds * STEP);
        h.cpu.gpr[RDX] = STEP / 8;
        h.cpu.gpr[RSI] = MARKER;
        h.cpu.gpr[R8] = rounds + 1;
        h.cpu.gpr[R9] = 0;
        let before = h.cpu.dr;
        let stop = h.run(10_000_000);
        // The least a guest could have got, whatever the run came to.
        assert_ne!(
            h.cpu.gpr[RAX], h.cpu.ram_base,
            "the guest has a host pointer"
        );
        assert_eq!(h.cpu.dr, before, "the guest wrote to `Cpu`");
        // The host's addresses differ in bit 47, so the biased one may be no address to the guest.
        let is_canonical = ((target << 16) as i64 >> 16) as u64 == target;
        let write = if access == STORE { ERROR_WRITE } else { 0 };
        let (vector, error_code, cr2) = match is_canonical {
            true => (PAGE_FAULT, ERROR_USER | write, target),
            false => (GENERAL_PROTECTION, 0, 0),
        };
        let fault = Stop::Fault {
            vector,
            error_code: Some(error_code),
            software: false,
        };
        assert_eq!((stop, h.cpu.cr2), (fault, cr2), "{target:#x}");
        assert_eq!(h.cpu.gpr[R9], 0);
        assert!(status.runs() > 0, "{}", status.report(mode));
    }

    fn address_of_ram_base(cpu: &Cpu) -> u64 {
        &raw const cpu.ram_base as u64
    }

    fn address_of_dr0(cpu: &Cpu) -> u64 {
        &raw const cpu.dr[0] as u64
    }

    #[test]
    fn a_loop_of_user_code_reads_nothing_of_the_emulators() {
        assert_user_code_faults_at(HostMmuMode::On, LOAD, address_of_ram_base);
    }

    #[test]
    fn a_loop_of_user_code_writes_nothing_of_the_emulators() {
        assert_user_code_faults_at(HostMmuMode::On, STORE, address_of_dr0);
    }

    #[test]
    fn a_loop_of_user_code_that_the_policy_moved_reaches_nothing_of_the_emulators() {
        assert_user_code_faults_at(HostMmuMode::Auto, LOAD, address_of_ram_base);
        assert_user_code_faults_at(HostMmuMode::Auto, STORE, address_of_dr0);
    }

    /// Steps through `code` as the run loop does, on the realtime clock, and returns the most exits
    /// a step took.
    fn most_exits_in_a_step(h: &mut Harness, status: &MachineStatus) -> u64 {
        h.cpu.wall_clock = Some(WallClock::new(std_host_clock()));
        h.cpu.next_event = 0;
        let mut most = 0;
        for _ in 0..20 {
            // A loop without a call leaves before the round that would pass its deadline, which
            // is then still to come.
            let is_due = h.cpu.icount >= h.cpu.next_event;
            assert!(matches!(h.cpu.before_step(), BeforeStep::Execute));
            assert!(!is_due || h.cpu.next_event >= h.cpu.icount + DIRECT_EVENT_INTERVAL);
            let before = status.exits();
            h.cpu.icount += 1;
            let result = h.cpu.dispatch_step();
            assert!(h.cpu.after_step(result).is_none());
            most = most.max(status.exits() - before);
        }
        most
    }

    /// The bound of a run, and what the block it is in may still do.
    const MOST_EXITS: u64 = 48;

    #[test]
    fn code_that_calls_helpers_all_the_time_leaves_for_events() {
        // back: fld1; fstp st0; dec ecx; jnz back; hlt
        const X87: [u8; 9] = [0xd9, 0xe8, 0xdd, 0xd8, 0xff, 0xc9, 0x75, 0xf8, 0xf4];
        // back: sha1msg1 xmm0, xmm1; dec ecx; jnz back; hlt
        // `arch_x64::pure_call`'s, on a host without the instruction (or with
        // UEMULATOR_TEST_HOST_VECTOR=noaes).
        const SHA: [u8; 9] = [0x0f, 0x38, 0xc9, 0xc1, 0xff, 0xc9, 0x75, 0xf8, 0xf4];
        const ROUNDS: u64 = 1_000_000;
        const CR4_OSFXSR: u64 = 1 << 9;
        for (code, always_calls) in [(X87, true), (SHA, false)] {
            let Some((mut h, status)) = direct(&code) else {
                return;
            };
            h.cpu.cr4 |= CR4_OSFXSR;
            h.cpu.gpr[RCX] = ROUNDS;
            let most = most_exits_in_a_step(&mut h, &status);
            eprintln!("{code:x?}: up to {most} exits in a run");
            assert!(most <= MOST_EXITS, "{code:x?}: {most}");
            assert!(most >= 32 || !always_calls, "{code:x?}: {most}");
            assert!((1..ROUNDS).contains(&h.cpu.gpr[RCX]), "{code:x?}");
        }
    }

    /// The accesses need no helper, so nothing but the faults can tell the code to leave.
    #[test]
    fn code_that_faults_all_the_time_leaves_for_events() {
        /// back: mov rax, [rdi]; add rdi, 0x10000; dec ecx; jnz back; hlt
        const CODE: [u8; 15] = [
            0x48, 0x8b, 0x07, 0x48, 0x81, 0xc7, 0x00, 0x00, 0x01, 0x00, 0xff, 0xc9, 0x75, 0xf2,
            0xf4,
        ];
        let Some((mut h, status)) = direct(&CODE) else {
            return;
        };
        let mut tables = PageTables::new(&mut h.cpu);
        for region in 0..HARNESS_END / TWO_MIB {
            let address = region * TWO_MIB;
            tables.map(&mut h.cpu, address, address, &[FULL, FULL, FULL]);
        }
        const TOUCHED: u64 = 1_000;
        for index in 0..TOUCHED {
            tables.map(&mut h.cpu, VA + index * 0x1_0000, PA, &[FULL; 4]);
        }
        h.cpu.flush_tlb();
        h.cpu.gpr[RDI] = VA;
        h.cpu.gpr[RCX] = TOUCHED;
        let most = most_exits_in_a_step(&mut h, &status);
        assert!((32..=MOST_EXITS).contains(&most), "{most} exits in a run");
        assert!(h.cpu.gpr[RCX] > 0 && h.cpu.gpr[RCX] < TOUCHED);
    }

    /// The run loop ends with the reason, which the log has too, and with no VM to enter again.
    #[test]
    fn a_vm_that_fails_ends_the_machine() {
        const WHY: &str = "KVM_RUN: Bad address (os error 14)";
        // At the start of a run, and with a helper's result.
        for rings in [0, 1] {
            // fld1; hlt
            let Some((mut h, _)) = direct(&[0xd9, 0xe8, 0xf4]) else {
                return;
            };
            let messages = Arc::new(std::sync::Mutex::new(Vec::<String>::new()));
            let log = messages.clone();
            h.cpu.log = Some(Arc::new(move |message: &str| {
                log.lock().unwrap().push(message.into());
            }));
            assert!(h.cpu.has_host_mmu());
            h.cpu.host_mmu.as_deref_mut().unwrap().test_failure = Some((rings, WHY.into()));
            let crate::ExitReason::Internal(reason) = h.cpu.run() else {
                panic!("another reason");
            };
            assert!(reason.contains(WHY), "{reason}");
            assert!(h.cpu.host_mmu.is_none());
            assert_eq!(*messages.lock().unwrap(), [reason]);
        }
    }
}
