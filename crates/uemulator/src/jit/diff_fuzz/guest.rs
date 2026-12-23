//! Programs that run as an SVM guest under nested paging, for `Config::guest`: a nested page can be
//! missing, read-only or no-execute, the guest's page table and code among them, so any access may
//! end in a #VMEXIT with half its instruction done. The host is `hlt`; the harness then does what a
//! hypervisor would and enters the guest again. No event is injected: there is no IDT.

use super::*;
use crate::cpu::EFER_NXE;

const VMCB: u64 = 0x73_0000;
const NESTED_TABLES: u64 = 0x74_0000;
/// The table of the 2 MiB with the window and its page table, and that of the code.
const DATA_LEAVES: u64 = NESTED_TABLES + 3 * PAGE;
const CODE_LEAVES: u64 = NESTED_TABLES + 4 * PAGE;
const DATA: u64 = WINDOW_PHYS & !(PDE_SPAN - 1);
/// Past the code and its twins, where linear is physical in every mode.
const HOST_CODE: u64 = 0x1f0_0000;
const NESTED_NO_EXECUTE: u64 = 1 << 63;
const FULL: u64 = PTE_P | PTE_W | PTE_U;

fn leaf(physical: u64) -> Option<u64> {
    let table = match physical & !(PDE_SPAN - 1) {
        DATA => DATA_LEAVES,
        CODE_AREA => CODE_LEAVES,
        _ => return None,
    };
    Some(table + (physical % PDE_SPAN) / PAGE * 8)
}

impl Machine {
    pub(super) fn install_guest(&mut self) {
        let h = &mut self.harness;
        h.write(HOST_CODE, &[HLT]);
        h.write_u64(NESTED_TABLES, (NESTED_TABLES + PAGE) | FULL);
        h.write_u64(NESTED_TABLES + PAGE, (NESTED_TABLES + 2 * PAGE) | FULL);
        for index in 0..512 {
            let base = index * PDE_SPAN;
            let entry = match base {
                DATA => DATA_LEAVES,
                CODE_AREA => CODE_LEAVES,
                _ => base | PTE_LARGE,
            };
            h.write_u64(NESTED_TABLES + 2 * PAGE + index * 8, entry | FULL);
            h.write_u64(DATA_LEAVES + index * 8, (DATA + index * PAGE) | FULL);
            h.write_u64(CODE_LEAVES + index * 8, (CODE_AREA + index * PAGE) | FULL);
        }
        // Without it a no-execute entry has a reserved bit set.
        h.cpu.efer |= EFER_NXE;
    }

    /// Back in the host, for the next round to be set up.
    pub(super) fn leave_guest(&mut self) {
        const HOST_ASKED: u64 = 0x60;
        if self.harness.cpu.runs_guest() {
            self.harness.cpu.vmexit(HOST_ASKED, 0, 0, 0);
        }
    }

    pub(super) fn enter_guest(&mut self, slot_address: u64, seed: u64) {
        let mut rng = Rng(seed ^ 0x3c3c_c3c3 | 1);
        rng.next();
        for _ in 0..rng.below(4) {
            self.take_nested_rights(slot_address, &mut rng);
        }
        let cpu = &mut self.harness.cpu;
        cpu.enter_guest_as_it_is(VMCB, NESTED_TABLES, HOST_CODE);
    }

    fn take_nested_rights(&mut self, slot_address: u64, rng: &mut Rng) {
        let physical = match rng.below(12) {
            0 => self.table,
            1 | 2 => slot_address + rng.below(CODE_SLOT_BYTES / PAGE) * PAGE,
            _ => WINDOW_PHYS + rng.below(WINDOW_PAGES) * PAGE,
        };
        let rights = match rng.below(4) {
            0 => 0,
            1 => FULL | NESTED_NO_EXECUTE,
            _ => PTE_P | PTE_U,
        };
        // The page table of 32-bit code is elsewhere.
        if let Some(entry) = leaf(physical) {
            self.harness.write_u64(entry, physical | rights);
        }
    }

    /// The hypervisor's part after a #VMEXIT. False if it gives up: a wild access can be to a
    /// guest-physical address past the nested tables.
    pub(super) fn handle_exit(&mut self, slot_address: u64, seed: u64) -> bool {
        let mut rng = Rng(seed | 1);
        rng.next();
        let flush = rng.below(4) == 0;
        if flush {
            self.take_nested_rights(slot_address, &mut rng);
        }
        match self.harness.cpu.nested_fault_address(VMCB) {
            Some(address) => {
                let page = address & !(PAGE - 1);
                let Some(entry) = leaf(page) else {
                    return false;
                };
                self.harness.write_u64(entry, page | FULL);
            }
            None => self.harness.cpu.skip_intercepted(VMCB),
        }
        let cpu = &mut self.harness.cpu;
        cpu.halted = false;
        cpu.enter_guest_again(VMCB, flush, HOST_CODE);
        true
    }
}

/// What `Lockstep::compare` looks at besides. Not the leaves of the code: the JIT reads ahead and
/// sets their Accessed bits early, as a processor may.
pub(super) const CHANGING_MEMORY: [(&str, u64, u64); 2] =
    [("VMCB", VMCB, PAGE), ("nested table", DATA_LEAVES, PAGE)];
