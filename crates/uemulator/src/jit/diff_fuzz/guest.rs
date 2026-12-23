//! Programs that run as an SVM guest under nested paging, for `Config::guest`: a nested page can be
//! missing, read-only or no-execute, the guest's page table and code among them, so any access may
//! end in a #VMEXIT with half its instruction done. The host is `hlt`; the harness then does what a
//! hypervisor would and enters the guest again. With `Config::system` that goes for the tables and
//! stacks of `system.rs` too, and an event whose delivery was cut short is injected again.
//!
//! With `Config::transparent` only the JIT's machine is a guest, and without intercepts, so that it
//! must end up where the interpreter does without any of this. That sees what the engines share:
//! an exit that is lost, or that leaves something of the instruction or delivery behind.

use super::*;
use crate::cpu::EFER_NXE;

const VMCB: u64 = 0x73_0000;
const NESTED_TABLES: u64 = 0x74_0000;
/// The table of the 2 MiB with the window and its page table, and that of the code.
const DATA_LEAVES: u64 = NESTED_TABLES + 3 * PAGE;
const CODE_LEAVES: u64 = NESTED_TABLES + 4 * PAGE;
const EMPTY_GIB_TABLE: u64 = NESTED_TABLES + 5 * PAGE;
/// Holds no memory, like everything from 512 GiB up, which is mapped to it.
const EMPTY_GIB: u64 = 256 << 30;
const DATA: u64 = WINDOW_PHYS & !(PDE_SPAN - 1);
/// Past the code and its twins, where linear is physical in every mode.
const HOST_CODE: u64 = 0x1f0_0000;
const EFER_SVME: u64 = 1 << 12;
const NESTED_NO_EXECUTE: u64 = 1 << 63;
const GIB: u64 = 1 << 30;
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
            if index != 0 {
                let entry = (index * GIB) | PTE_LARGE | FULL;
                h.write_u64(NESTED_TABLES + PAGE + index * 8, entry);
            }
            if index != 0 {
                h.write_u64(NESTED_TABLES + index * 8, EMPTY_GIB_TABLE | FULL);
            }
            h.write_u64(EMPTY_GIB_TABLE + index * 8, EMPTY_GIB | PTE_LARGE | FULL);
            h.write_u64(DATA_LEAVES + index * 8, (DATA + index * PAGE) | FULL);
            h.write_u64(CODE_LEAVES + index * 8, (CODE_AREA + index * PAGE) | FULL);
        }
        // Without it a no-execute entry has a reserved bit set.
        h.cpu.efer |= EFER_NXE | EFER_SVME;
    }

    /// Back in the host, for the next round to be set up, but in the guest's state: the
    /// interpreter of `Config::transparent` goes on in it.
    pub(super) fn leave_guest(&mut self) {
        const HOST_ASKED: u64 = 0x60;
        if self.harness.cpu.runs_guest() {
            let cpu = &mut self.harness.cpu;
            let (seg, gdtr, idtr, dr, cpl) = (cpu.seg, cpu.gdtr, cpu.idtr, cpu.dr, cpu.cpl);
            let (cr0, cr3, cr4, efer) = (cpu.cr0, cpu.cr3, cpu.cr4, cpu.efer);
            let (gpr, s_cet) = (cpu.gpr, cpu.cet.s_cet);
            cpu.vmexit(HOST_ASKED, 0, 0, 0);
            (cpu.seg, cpu.gdtr, cpu.idtr, cpu.dr) = (seg, gdtr, idtr, dr);
            (cpu.cr0, cpu.cr3, cpu.cr4, cpu.efer) = (cr0, cr3, cr4, efer);
            (cpu.gpr, cpu.cet.s_cet) = (gpr, s_cet);
            cpu.set_cpl(cpl);
        }
    }

    pub(super) fn enter_guest(&mut self, config: Config, slot_address: u64, seed: u64) {
        let mut rng = Rng(seed ^ 0x3c3c_c3c3 | 1);
        rng.next();
        for _ in 0..rng.below(4) {
            self.take_nested_rights(config, slot_address, &mut rng);
        }
        let cpu = &mut self.harness.cpu;
        cpu.enter_guest_as_it_is(VMCB, NESTED_TABLES, !config.transparent, HOST_CODE);
    }

    fn take_nested_rights(&mut self, config: Config, slot_address: u64, rng: &mut Rng) {
        let physical = match rng.below(12) {
            0..=5 if config.system => *rng.pick(&system::SYSTEM_PAGES),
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
    /// guest-physical address past the nested tables, and an injected event can end in a triple
    /// fault.
    pub(super) fn handle_exit(
        &mut self,
        config: Config,
        slot_address: u64,
        seed: u64,
        coverage: &mut Coverage,
    ) -> bool {
        let mut rng = Rng(seed | 1);
        rng.next();
        let flush = rng.below(4) == 0;
        if flush {
            self.take_nested_rights(config, slot_address, &mut rng);
        }
        coverage.vm_exits += 1;
        let cpu = &mut self.harness.cpu;
        let delivery = cpu.inject_event_in_flight(VMCB, self.after_interrupt);
        coverage.delivery_exits += delivery as u64;
        if config.transparent {
            // The host's `hlt`, if it got to it, and the instruction that has to run again.
            cpu.icount -= cpu.halted as u64 + !delivery as u64;
        }
        match self.harness.cpu.nested_fault_address(VMCB) {
            Some(address) => {
                let page = address & !(PAGE - 1);
                let Some(entry) = leaf(page) else {
                    return false;
                };
                self.harness.write_u64(entry, page | FULL);
            }
            // An instruction of SVM, which does something else in the interpreter's machine.
            None if config.transparent => return false,
            None => self.harness.cpu.skip_intercepted(VMCB),
        }
        let cpu = &mut self.harness.cpu;
        cpu.halted = false;
        cpu.enter_guest_again(VMCB, flush, HOST_CODE)
    }
}

impl Lockstep {
    /// Runs the JIT's machine for `budget` instructions. With `Config::transparent` it stops where
    /// a machine that is no guest would.
    pub(super) fn run_jit(&mut self, slot_address: u64, budget: u64, rng: &mut Rng) -> Stop {
        if !self.config.transparent {
            return self.jit.harness.run(budget);
        }
        const LONGEST_INSTRUCTION: u64 = 15;
        let start = self.jit.harness.cpu.icount;
        let code = |machine: &Machine| {
            let bytes = CODE_SLOT_BYTES + LONGEST_INSTRUCTION;
            machine.harness.read(slot_address, bytes as usize)
        };
        let code_before = code(&self.jit);
        loop {
            // At least one after an exit, which left an instruction half done.
            let used = self.jit.harness.cpu.icount - start;
            let stop = self.jit.harness.run(budget.saturating_sub(used).max(1));
            if self.jit.harness.cpu.runs_guest() {
                return stop;
            }
            // A `rep` that overwrote itself does the rest of its iterations if nothing stops it,
            // and is another instruction after an exit.
            let at = (self.jit.harness.cpu.guest_rip(VMCB) % CODE_SLOT_BYTES) as usize;
            let instruction = at..at + LONGEST_INSTRUCTION as usize;
            self.gave_up = code(&self.jit)[instruction.clone()] != code_before[instruction];
            if self.gave_up || !self.settle(slot_address, rng) {
                return Stop::Exit(TRIPLE_FAULT.into());
            }
        }
    }

    /// Handles exits until the JIT's machine is in its guest. False if it was shut down.
    pub(super) fn settle(&mut self, slot_address: u64, rng: &mut Rng) -> bool {
        while !self.jit.harness.cpu.runs_guest() {
            let coverage = &mut self.coverage;
            if !self
                .jit
                .handle_exit(self.config, slot_address, rng.next(), coverage)
            {
                self.gave_up = !self.jit.harness.cpu.guest_was_shut_down(VMCB);
                return false;
            }
        }
        true
    }
}

/// `ExitReason` as `Machine::interrupt` reports it.
pub(super) const TRIPLE_FAULT: &str = "TripleFault";

/// What `Lockstep::compare` looks at besides. Not the leaves of the code: the JIT reads ahead and
/// sets their Accessed bits early, as a processor may.
pub(super) const CHANGING_MEMORY: [(&str, u64, u64); 2] =
    [("VMCB", VMCB, PAGE), ("nested table", DATA_LEAVES, PAGE)];
