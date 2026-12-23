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
/// The harness's own pages in the 2 MiB of `DATA`, and the 2 MiB of the host's code. The guest may
/// not write there: `run_jit` gives up on a program with a pointer that wild.
const HARNESS_PAGES: std::ops::Range<u64> = VMCB..EMPTY_GIB_TABLE + PAGE;
const HOST_CODE_AREA: u64 = HOST_CODE & !(PDE_SPAN - 1);
const DATA: u64 = WINDOW_PHYS & !(PDE_SPAN - 1);
/// Past the code and its twins, where linear is physical in every mode.
const HOST_CODE: u64 = 0x1f0_0000;
const EFER_SVME: u64 = 1 << 12;
const NESTED_NO_EXECUTE: u64 = 1 << 63;
const LONGEST_INSTRUCTION: u64 = 15;
const GIB: u64 = 1 << 30;
const FULL: u64 = PTE_P | PTE_W | PTE_U;
const READ_ONLY: u64 = PTE_P | PTE_U;

/// The nested entry of a page whose rights change.
fn leaf(physical: u64) -> Option<u64> {
    if HARNESS_PAGES.contains(&physical) {
        return None;
    }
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
            let rights = if base == HOST_CODE_AREA {
                READ_ONLY
            } else {
                FULL
            };
            h.write_u64(NESTED_TABLES + 2 * PAGE + index * 8, entry | rights);
            if index != 0 {
                let entry = (index * GIB) | PTE_LARGE | FULL;
                h.write_u64(NESTED_TABLES + PAGE + index * 8, entry);
            }
            if index != 0 {
                h.write_u64(NESTED_TABLES + index * 8, EMPTY_GIB_TABLE | FULL);
            }
            h.write_u64(EMPTY_GIB_TABLE + index * 8, EMPTY_GIB | PTE_LARGE | FULL);
            let data = DATA + index * PAGE;
            let rights = if HARNESS_PAGES.contains(&data) {
                READ_ONLY
            } else {
                FULL
            };
            h.write_u64(DATA_LEAVES + index * 8, data | rights);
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
                self.note_read_ahead();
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

    fn note_read_ahead(&mut self) {
        let start = self.harness.cpu.guest_rip(VMCB);
        // However many it got: the nested tables can refuse a page whose bit is already set.
        let last = start.wrapping_add(LONGEST_INSTRUCTION - 1);
        if start / PAGE == last / PAGE {
            return;
        }
        for window in [WINDOW, WINDOW_AGAIN, WINDOW_THIRD] {
            let page = last.wrapping_sub(window) / PAGE;
            if page < WINDOW_PAGES {
                self.read_ahead.push(page);
            }
        }
    }
}

impl Lockstep {
    /// An exit fetches 15 bytes at rip for the hypervisor, so it can set the Accessed bit of a
    /// page that the program does not get to. The interpreter's machine gets the bit too then.
    pub(super) fn allow_read_ahead(&mut self) {
        if !self.config.transparent {
            return;
        }
        for page in &self.jit.read_ahead {
            let entry = self.interpreter.table + page * 8;
            let accessed = self.interpreter.harness.read_u64(entry) | PTE_ACCESSED;
            if self.jit.harness.read_u64(entry) == accessed {
                self.interpreter.harness.write_u64(entry, accessed);
            }
        }
    }

    /// Runs the JIT's machine for `budget` instructions. With `Config::transparent` it stops where
    /// a machine that is no guest would.
    pub(super) fn run_jit(&mut self, slot_address: u64, budget: u64, rng: &mut Rng) -> Stop {
        if !self.config.transparent {
            return self.jit.harness.run(budget);
        }
        const MOST_SLICES: u32 = 64;
        let start = self.jit.harness.cpu.icount;
        self.clock_slack = 0;
        let mut cut_rep = None;
        let mut slices = 0;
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
                // Halfway through a cut `rep` there may be no state both machines go through.
                if stop == Stop::Limit && cut_rep == Some(self.jit.harness.cpu.rip) {
                    slices += 1;
                    self.gave_up = slices > MOST_SLICES;
                    if !self.gave_up {
                        continue;
                    }
                }
                return stop;
            }
            // A `rep` that overwrote itself does the rest of its iterations if nothing stops it,
            // and is another instruction after an exit.
            let rip = self.jit.harness.cpu.guest_rip(VMCB);
            let at = (rip % CODE_SLOT_BYTES) as usize;
            let instruction = at..at + LONGEST_INSTRUCTION as usize;
            self.gave_up = code(&self.jit)[instruction.clone()] != code_before[instruction];
            if self.cut_long_rep(self.jit.harness.cpu.icount - start) {
                self.clock_slack += 1;
                cut_rep = Some(rip);
            }
            if self.gave_up || !self.settle(slot_address, rng) {
                return Stop::Exit(TRIPLE_FAULT.into());
            }
        }
    }

    /// Whether the last exit cut a `rep` long enough to go back to the run loop now and then, which
    /// is a tick of the clock each time. After the exit it counts its bytes anew, so it may do that
    /// once more or less than in the interpreter's machine.
    fn cut_long_rep(&mut self, ticks: u64) -> bool {
        /// `REP_BYTES_PER_SLICE` in quadwords, and `REP_ITERATIONS_PER_SLICE`.
        const SHORTEST_SLICE: u64 = 4096;
        let mode = if self.config.legacy {
            CodeMode::Bits32
        } else {
            CodeMode::Long64
        };
        // The program may be running somewhere in the window, not in its slot.
        let cpu = &mut self.jit.harness.cpu;
        let instruction = cpu.guest_instruction(VMCB);
        // The registers are still the guest's, but for rax and rsp.
        let left = cpu.gpr[RCX];
        if instruction.is_empty() {
            // It may be one.
            let left = left & u32::MAX as u64;
            return !cpu.guest_was_fetching(VMCB) && ticks + left >= SHORTEST_SLICE;
        }
        decode::decode_in_mode(&instruction, mode).is_ok_and(|insn| {
            let string = matches!(insn.op, 0x6c..=0x6f | 0xa4..=0xa7 | 0xaa..=0xaf);
            let left = if insn.addr32 || self.config.legacy {
                left & u32::MAX as u64
            } else {
                left
            };
            string && insn.rep != 0 && ticks.saturating_add(left) >= SHORTEST_SLICE
        })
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
