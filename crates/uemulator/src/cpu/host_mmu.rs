//! What ties a vCPU to its VM (`jit/host_mmu/`, `docs/plans/53-host-mmu-vm.md`): keeping the VM's
//! guest mappings a subset of what the soft TLB would allow, filling them, and choosing the tier.
//!
//! The VM's tables hold translations of one privilege level at a time (`HostMmuView`), as the soft
//! TLB's two halves cannot be told apart by address. Every place that empties, narrows or swaps
//! the soft TLB calls one of the `host_mmu_forget_*` and `host_mmu_revoke_*` functions, which are
//! there in every build and do nothing without a VM.

use super::Cpu;

#[cfg(host_mmu)]
use super::{
    Exception, LargeRegions, TLB_FLAG_USER, TLB_LARGE_REGION_SHIFT, USER_CPL,
    mem::{AccessKind, tlb_data_index, tlb_displaced_index, tlb_slot},
    modes::HOST_MMU_CODE_TAG,
    sys::CR4_SMAP,
};
#[cfg(host_mmu)]
use crate::jit::host_mmu::{GUEST_LINEAR_LIMIT, HostMemory};
#[cfg(host_mmu)]
use crate::machine::ExitReason;

#[cfg(host_mmu)]
const PAGE_BYTES: u64 = super::PAGE_SIZE;
/// Pages a fault maps when the guest's leaf is a 4 KiB one: the aligned group around the address.
/// Every fault costs a VM exit, some thousand times the look at one more entry.
#[cfg(host_mmu)]
const FAULT_AROUND_PAGES: u64 = 16;
/// Likewise for a page of a large leaf, whose other pages need no page-table entry read: a 2 MiB
/// leaf's worth, also of a 1 GiB leaf.
#[cfg(host_mmu)]
const FAULT_AROUND_LARGE_PAGES: u64 = 512;

/// Instructions between two event checks while direct code runs on the realtime clock, in place of
/// `EVENT_INTERVAL` to `MAX_EVENT_INTERVAL`: each check is a VM exit, which at those would eat what
/// the VM gains. How late the vCPU takes a timer, an IPI or another vCPU's request to stop is up to
/// the time these take, some 25 microseconds, and that of the exits on the way, which
/// `EXITS_PER_RUN` bounds: one to three microseconds each, so some 100 more.
#[cfg(host_mmu)]
pub(super) const DIRECT_EVENT_INTERVAL: u64 = 65_536;

/// What the guest's half of the VM's tables holds, besides the mappings.
#[cfg(host_mmu)]
#[derive(Clone, Copy)]
pub(crate) struct HostMmuView {
    /// Whose translations: CPL 3's, or those of the levels below.
    user: bool,
    /// Some are there only because EFLAGS.AC was set (`Cpu::tlb_needs_ac`).
    needs_ac: bool,
    /// Where pages of large leaves may be, like `Cpu::tlb_large_regions`, which forgets regions
    /// whose entries left the soft TLB while the VM's tables still hold them.
    large_regions: LargeRegions,
    /// `Cpu::next_event` was set `DIRECT_EVENT_INTERVAL` ahead.
    long_deadline: bool,
}

#[cfg(host_mmu)]
impl HostMmuView {
    pub(crate) const EMPTY: HostMmuView = HostMmuView {
        user: false,
        needs_ac: false,
        large_regions: LargeRegions::EMPTY,
        long_deadline: false,
    };
}

impl Cpu {
    /// The soft TLB was emptied, wholly or but for its global entries, or swapped for another.
    /// Global pages go with the rest: in user space there are next to none.
    #[inline]
    pub(super) fn host_mmu_forget_all(&mut self) {
        #[cfg(host_mmu)]
        if let Some(vm) = &mut self.host_mmu {
            vm.tables.clear_guest();
            self.host_mmu_view.needs_ac = false;
            self.host_mmu_view.large_regions = LargeRegions::EMPTY;
        }
    }

    /// EFLAGS.AC was cleared: what SMAP allowed only with it goes. Which pages those are is not
    /// kept, so all go.
    #[inline]
    pub(super) fn host_mmu_forget_ac(&mut self) {
        #[cfg(host_mmu)]
        if self.host_mmu_view.needs_ac {
            self.host_mmu_forget_all();
        }
    }

    /// INVLPG of `linear`: its page, or its GiB where pages of large leaves are (`Cpu::invlpg`).
    #[inline]
    pub(super) fn host_mmu_forget_page(&mut self, linear: u64) {
        #[cfg(host_mmu)]
        if let Some(vm) = &mut self.host_mmu
            && linear < GUEST_LINEAR_LIMIT
        {
            let regions = &self.host_mmu_view.large_regions;
            let shift = if regions.may_hold(linear >> TLB_LARGE_REGION_SHIFT) {
                TLB_LARGE_REGION_SHIFT
            } else {
                super::PAGE_SHIFT
            };
            vm.tables.unmap_guest(linear, shift);
        }
        #[cfg(not(host_mmu))]
        let _ = linear;
    }

    /// Stores to the physical page have to be seen again (`revoke_write_tags_for`).
    #[inline]
    pub(super) fn host_mmu_revoke_writes_to(&mut self, page: usize) {
        #[cfg(host_mmu)]
        if let Some(vm) = &mut self.host_mmu {
            let physical = vm.ram_physical() + ((page as u64) << super::PAGE_SHIFT);
            vm.tables.revoke_guest_writes_to(physical);
        }
        #[cfg(not(host_mmu))]
        let _ = page;
    }

    /// Stores to every page have to be seen again.
    #[inline]
    pub(super) fn host_mmu_revoke_writes(&mut self) {
        #[cfg(host_mmu)]
        if let Some(vm) = &mut self.host_mmu {
            vm.tables.revoke_guest_writes();
        }
    }
}

#[cfg(host_mmu)]
impl Cpu {
    /// For a direct access that faulted in the VM: puts the page of `linear` into the VM's tables
    /// if the guest may access it and nothing has to see the access. Returns whether the access
    /// may run again; if not, it takes its slow path, which does whatever is left to do: raise the
    /// guest's fault, ask a device, invalidate code.
    ///
    /// The guest is about to make this access, so `translate` may set Accessed and Dirty and mark
    /// the page in the dirty log. It leaves no exception, CR2 included.
    pub(crate) fn host_mmu_map(&mut self, linear: u64, write: bool) -> bool {
        if linear >= GUEST_LINEAR_LIMIT {
            return false;
        }
        let access = if write {
            AccessKind::Write
        } else {
            AccessKind::Read
        };
        let cr2 = self.cr2;
        let Ok(physical) = self.translate(linear, access, false) else {
            self.cr2 = cr2;
            self.drop_vmexit_request();
            return false;
        };
        let page = linear & !(PAGE_BYTES - 1);
        let page_pa = physical & !(PAGE_BYTES - 1);
        let user = self.cpl == USER_CPL;
        // The VM gets what the soft TLB just got or had: no entry means the page may not be
        // accessed without a walk (a device's, or SMAP's), a read-only one that stores may not.
        let slot = tlb_slot(linear, user);
        let entry = [tlb_data_index(slot), tlb_displaced_index(slot)]
            .into_iter()
            .map(|index| self.tlb[index])
            .find(|entry| entry.reads(page));
        // An entry that an older walk filled only speaks for the walk just made if it names the
        // same RAM page: a guest that rewrote the entry without invalidating gets no mapping of
        // the new physical page (maybe outside RAM, where the emulator's own memory sits).
        let writable = entry
            .filter(|entry| {
                entry.addend.wrapping_add(page) == self.ram_base.wrapping_add(page_pa)
                    && self.ram.contains(page_pa, PAGE_BYTES)
            })
            .map(|entry| entry.writes(page));
        let Some(writable) = writable else {
            // Not even what an older translation of the page let through.
            self.host_mmu_forget_page(linear);
            return false;
        };
        let word = slot / u64::BITS as usize;
        let bit = 1 << (slot % u64::BITS as usize);
        let large = self.tlb_large[word] & bit != 0;
        if self.tlb_holds_ac_translations && self.tlb_needs_ac[word] & bit != 0 {
            self.host_mmu_view.needs_ac = true;
        }
        debug_assert_eq!(self.host_mmu_view.user, user);
        self.map_in_vm(page, page_pa, writable, large);
        self.fault_around(page);
        #[cfg(test)]
        if crate::testkit::refuses_host_mapping(page) {
            return false;
        }
        writable || !write
    }

    fn map_in_vm(&mut self, page: u64, page_pa: u64, writable: bool, large: bool) {
        #[cfg(test)]
        if crate::testkit::refuses_host_mapping(page) {
            return;
        }
        let Some(vm) = &mut self.host_mmu else {
            return;
        };
        let physical = vm.ram_physical() + page_pa;
        vm.tables.map_guest(page, physical, writable);
        if large {
            self.host_mmu_view
                .large_regions
                .add(page >> TLB_LARGE_REGION_SHIFT);
        }
    }

    /// Maps the pages around `page` that the guest could access without anything changing: their
    /// entries are Accessed already, and Dirty for a writable mapping. As a processor may fill its
    /// TLB ahead of any access.
    fn fault_around(&mut self, page: u64) {
        let Some(leaves) = self.accessed_leaves(page) else {
            return;
        };
        let pages = if leaves.is_large() {
            FAULT_AROUND_LARGE_PAGES
        } else {
            FAULT_AROUND_PAGES
        };
        let first = page & !(pages * PAGE_BYTES - 1);
        let user = self.cpl == USER_CPL;
        let smap = self.cr4 & CR4_SMAP != 0;
        for other in (0..pages).map(|index| first + index * PAGE_BYTES) {
            if other == page {
                continue;
            }
            let Some((page_pa, flags)) = self.accessed_leaf(&leaves, other) else {
                continue;
            };
            // AC could be all that lets a supervisor at a user page; the page of the fault itself
            // has been through `translate`, which keeps track of that.
            let skip = !user && smap && flags & TLB_FLAG_USER != 0;
            if skip || !self.ram.contains(page_pa, PAGE_BYTES) {
                continue;
            }
            if let Some(tag) = self.data_tag(other, page_pa, flags, user) {
                self.map_in_vm(other, page_pa, tag == other, leaves.is_large());
            }
        }
    }

    /// The VM's tables now have to hold translations of the current privilege level.
    pub(crate) fn host_mmu_follow_cpl(&mut self) {
        let user = self.cpl == USER_CPL;
        if self.host_mmu_view.user != user {
            self.host_mmu_forget_all();
            self.host_mmu_view.user = user;
        }
    }

    /// The part of `code_tag` that says the code about to run is to run in the VM. The mode says
    /// for which code it may, `Policy` for which it pays.
    #[inline]
    pub(super) fn host_mmu_code_tag(&self) -> u64 {
        // The policy says no for nearly all code, so it goes first.
        let user = self.cpl == USER_CPL;
        if self.host_mmu_policy.may_run()
            && self.host_mmu_policy.wants_direct(user, self.cr3)
            && self.runs_direct()
        {
            HOST_MMU_CODE_TAG
        } else {
            0
        }
    }

    fn runs_direct(&self) -> bool {
        // An SVM guest has translations of its own; a debugger may want to see every access;
        // blocks that do not chain are `--verify`'s or a test's; vCPUs that take turns on one
        // thread do so every few thousand instructions, and lend each other the `Jit`.
        // RAM that starts inside a page of the host's (some tests') has no mapping at all.
        self.is_long64()
            && self.svm.guest.is_none()
            && self.debugger.is_none()
            && !(self.multi && self.threads.is_none())
            && self.ram_base & (PAGE_BYTES - 1) == 0
            && self.jit.as_ref().is_none_or(|jit| jit.chains())
            && !self.shadow_stack_active()
            // On the virtual clock the event deadlines have to stay where they are, which are too
            // close together for the VM to pay.
            && (self.wall_clock.is_some() || self.host_mmu_policy.is_always())
    }

    /// Whether the vCPU has a VM, made now if this is the first use. On the vCPU's own thread.
    /// Without one the policy gives up for the whole machine and says why in its log, once.
    pub(crate) fn has_host_mmu(&mut self) -> bool {
        if self.host_mmu.is_some() {
            return true;
        }
        if self.host_mmu_policy.is_given_up() {
            self.give_up_host_mmu("");
            return false;
        }
        match crate::jit::host_mmu::for_vcpu() {
            Ok(vm) => {
                self.host_mmu_view = HostMmuView::EMPTY;
                self.host_mmu = Some(vm);
                true
            }
            Err(why) => {
                self.give_up_host_mmu(&why.0);
                false
            }
        }
    }

    /// For `step_block`, about to run code with code tag `tag`: makes the VM ready if that is
    /// direct code. The tag to go on with, the soft tier's if there is no VM.
    pub(crate) fn prepare_tier(&mut self, tag: u64) -> u64 {
        if tag & HOST_MMU_CODE_TAG == 0 {
            // What a run of the VM left of its long deadline is not for the soft tier.
            if self.host_mmu_view.long_deadline {
                self.host_mmu_view.long_deadline = false;
                self.next_event = self.next_event.min(self.icount + super::EVENT_INTERVAL);
            }
            return tag;
        }
        if self.has_host_mmu() && self.set_vm_regions() {
            tag
        } else {
            tag & !HOST_MMU_CODE_TAG
        }
    }

    /// Tells the VM where the memory is that direct code uses. Most of it never moves, but a
    /// `Cpu` may between runs.
    fn set_vm_regions(&mut self) -> bool {
        // The generated code's `Cpu` is this one, wherever it is by now.
        let cpu = (
            HostMemory::Cpu,
            core::ptr::from_ref(self) as u64,
            size_of::<Cpu>() as u64,
        );
        let (Some(jit), Some(vm)) = (&self.jit, &mut self.host_mmu) else {
            return false;
        };
        let [code, jump_cache, valid, returns] = jit.vm_regions();
        let regions = [
            (HostMemory::Ram, self.ram_base, self.ram.len() as u64),
            (
                HostMemory::Tlb,
                self.tlb.as_ptr() as u64,
                size_of_val(&self.tlb[..]) as u64,
            ),
            code,
            jump_cache,
            valid,
            returns,
            cpu,
        ];
        match vm.set_regions(&regions) {
            Ok(()) => true,
            Err(why) => {
                self.give_up_host_mmu(&why.0);
                false
            }
        }
    }

    /// Whether the event deadline may be `DIRECT_EVENT_INTERVAL` away, asked as it is set.
    pub(super) fn takes_long_deadline(&mut self) -> bool {
        let long = self.wall_clock.is_some() && self.host_mmu_code_tag() != 0;
        self.host_mmu_view.long_deadline = long;
        long
    }

    /// After a run of the VM that began at `icount` in the address space `cr3`.
    pub(crate) fn count_direct_run(&mut self, cr3: u64, icount: u64) {
        let Some(vm) = &mut self.host_mmu else {
            return;
        };
        let counts = vm.take_counts();
        let instructions = self.icount.wrapping_sub(icount);
        self.host_mmu_policy
            .ran(cr3, self.icount, instructions, counts);
    }

    /// The running direct code has cost so many exits that its deadline comes now, at the end of
    /// its block once a helper has returned (`arch_x64::load_icount`, `arch_a64::reload_pinned`).
    /// False on the virtual clock, where deadlines may not depend on exits and are close anyway.
    pub(crate) fn end_direct_run(&mut self) -> bool {
        if self.wall_clock.is_none() {
            return false;
        }
        self.next_event = 0;
        true
    }

    /// `HostMmu::run` failed: what ends the machine.
    #[cold]
    pub(crate) fn host_mmu_failed(&mut self, why: &str) -> Exception {
        // Not left for anything to enter again.
        self.host_mmu = None;
        let message = format!("vCPU {}: the host MMU's VM failed: {why}", self.cpu_index);
        if let Some(log) = &self.log {
            log(&message);
        }
        Exception::Exit(ExitReason::Internal(message))
    }

    /// Goes on without the VM for the rest of the run.
    pub(crate) fn give_up_host_mmu(&mut self, why: &str) {
        #[cfg(test)]
        crate::testkit::missing_host_mmu(why);
        self.host_mmu = None;
        if self.host_mmu_policy.give_up(why)
            && let Some(log) = &self.log
        {
            log(&format!(
                "host MMU: not used, guest memory goes through the soft TLB ({why})"
            ));
        }
    }

    /// Drops the VM, on the thread that made it: the vCPU may go on on another one.
    pub(crate) fn release_host_mmu(&mut self) {
        self.host_mmu = None;
    }
}

#[cfg(all(test, host_mmu))]
#[path = "host_mmu_tests.rs"]
mod tests;
