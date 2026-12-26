//! Running a program at CPL 3 with no guest kernel, for `user`: the host's code is the kernel, so
//! exceptions come back to it instead of going through an IDT.

use super::decode::Insn;

use super::sys::{CR4_FSGSBASE, CR4_OSFXSR, CR4_OSXMMEXCPT, CR4_OSXSAVE, RAX, RDX};
use super::xsave::enabled_area_size;
use super::{Cpu, Exception, ExecResult, FCW_RESET, MXCSR_RESET, PAGE_SHIFT};

const EFER_SCE: u64 = 1 << 0;
const EFER_NXE: u64 = 1 << 11;
/// Selectors of Linux's GDT, which programs can read: SYSRET makes CS 0x33 and SS 0x2b of it.
const STAR_LINUX: u64 = (0x23 << 48) | (0x10 << 32);
/// x87, SSE, AVX and the three AVX-512 components.
const XCR0_LINUX: u64 = 0xe7;
const OPERAND_SIZE_64: u8 = 8;
const SYSCALL_INSTRUCTION_BYTES: u64 = 2;

impl Cpu {
    /// Leaves the CPU at CPL 3 in 64-bit mode with the features a Linux kernel would have turned
    /// on. EFER.SCE stays clear, which sends `syscall` to `hosted_system_call`.
    pub(crate) fn enter_hosted_user_mode(&mut self) {
        self.cr4 |= CR4_OSFXSR | CR4_OSXMMEXCPT | CR4_FSGSBASE | CR4_OSXSAVE;
        self.xcr0 = XCR0_LINUX;
        self.efer |= EFER_SCE | EFER_NXE;
        self.star = STAR_LINUX;
        let sysretq = Insn {
            opsize: OPERAND_SIZE_64,
            ..Default::default()
        };
        // Fails only outside long mode or CPL 0.
        let entered = self.do_sysret(&sysretq);
        debug_assert!(entered.is_ok());
        self.efer &= !EFER_SCE;
        self.hosted = true;
        self.flush_tlb();
    }

    /// Leaves RIP on the `syscall`, so that a call can be run again. Prefixes, which do nothing,
    /// are skipped: whoever finishes the call adds the length of the bare instruction.
    pub(super) fn hosted_system_call(&mut self, next: u64) -> Exception {
        self.rip = next.wrapping_sub(SYSCALL_INSTRUCTION_BYTES);
        Exception::HostedSystemCall
    }

    /// Makes the page table in physical page `root` the current one.
    pub(crate) fn switch_page_tables(&mut self, root: u32) {
        let cr3 = (root as u64) << PAGE_SHIFT;
        if self.cr3 != cr3 {
            self.cr3 = cr3;
            self.flush_tlb();
        }
    }

    /// With `others_wait`, `pause` ends the quantum: whoever a spinning task waits for has to run.
    pub(crate) fn begin_quantum(&mut self, instructions: u64, others_wait: bool) {
        self.multi = others_wait;
        self.pause_resume_event = 0;
        self.next_event = self.icount + instructions;
    }

    /// Runs until the quantum is over or an instruction raises an exception, which is not
    /// delivered: RIP and the registers are as the fault found them.
    pub(crate) fn run_quantum(&mut self) -> ExecResult<()> {
        while self.icount < self.next_event {
            self.interrupt_shadow = false;
            self.icount += 1;
            self.dispatch_step()?;
        }
        Ok(())
    }

    /// Size of the XSAVE image of everything `enter_hosted_user_mode` enabled.
    pub(crate) fn extended_state_bytes(&self) -> u64 {
        enabled_area_size(self.xcr0) as u64
    }

    /// Writes the XSAVE image to `address`, whose header must be zeroed.
    pub(crate) fn save_extended_state(&mut self, address: u64) -> ExecResult<()> {
        self.with_requested_components(u64::MAX, |cpu| cpu.xsave(address))
    }

    /// Loads `components` from the XSAVE image at `address`, and leaves the others.
    pub(crate) fn load_extended_state(&mut self, address: u64, components: u64) -> ExecResult<()> {
        self.with_requested_components(components, |cpu| cpu.xrstor(address))
    }

    /// The instructions take their component bitmap from EDX:EAX.
    fn with_requested_components(
        &mut self,
        components: u64,
        instruction: impl FnOnce(&mut Self) -> ExecResult<()>,
    ) -> ExecResult<()> {
        let kept = (self.gpr[RAX], self.gpr[RDX]);
        self.gpr[RAX] = components as u32 as u64;
        self.gpr[RDX] = components >> 32;
        let result = instruction(self);
        (self.gpr[RAX], self.gpr[RDX]) = kept;
        result
    }

    /// x87 and vector state as a new program has it.
    pub(crate) fn reset_extended_state(&mut self) {
        self.fcw = FCW_RESET;
        self.fsw = 0;
        self.ftw = 0;
        self.st = Default::default();
        self.mxcsr = MXCSR_RESET;
        self.xmm = Default::default();
        self.ymm_hi = Default::default();
        self.zmm_hi = Default::default();
        self.zmm_extra = Default::default();
        self.opmask = Default::default();
    }

    /// For a CPU with a JIT, which interprets only what is cold: entries of neighbouring
    /// instructions are pages apart in the full-size cache, and touching those for the first time
    /// costs more than the decoding.
    pub(crate) fn shrink_decode_cache(&mut self) {
        const ENTRIES: usize = 1 << 12;
        self.decode_cache = super::empty_decode_cache(ENTRIES);
    }

    /// Interprets from RIP, whose first instruction the caller has counted, up to the first taken
    /// branch: whoever enters the code there next counts it (`Jit::interpret_first`).
    #[cfg(feature = "jit")]
    #[cfg_attr(target_arch = "wasm32", allow(dead_code))]
    pub(crate) fn interpret_straight_line(&mut self) -> ExecResult<()> {
        loop {
            let insn = self.fetch_decode()?;
            let next = self.rip.wrapping_add(insn.len as u64);
            self.exec_interpreted(&insn)?;
            if self.rip != next || self.icount >= self.next_event {
                return Ok(());
            }
            self.interrupt_shadow = false;
            self.icount += 1;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::empty_decode_cache;
    use super::*;

    #[test]
    fn a_zeroed_decode_cache_entry_is_an_empty_one() {
        for entry in empty_decode_cache(4) {
            assert_eq!((entry.gpa, entry.generation), (0, 0));
            assert_eq!(
                format!("{:?}", entry.insn),
                format!("{:?}", Insn::default())
            );
        }
    }
}
