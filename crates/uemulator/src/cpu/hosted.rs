//! Running a program at CPL 3 with no guest kernel, for `user`: the host's code is the kernel, so
//! exceptions come back to it instead of going through an IDT.

use super::decode::Insn;

use super::sys::{CR4_FSGSBASE, CR4_OSFXSR, CR4_OSXMMEXCPT, CR4_OSXSAVE};
use super::{Cpu, ExecResult, PAGE_SHIFT};

const EFER_SCE: u64 = 1 << 0;
const EFER_NXE: u64 = 1 << 11;
/// Selectors of Linux's GDT, which programs can read: SYSRET makes CS 0x33 and SS 0x2b of it.
const STAR_LINUX: u64 = (0x23 << 48) | (0x10 << 32);
/// x87, SSE, AVX and the three AVX-512 components.
const XCR0_LINUX: u64 = 0xe7;
const OPERAND_SIZE_64: u8 = 8;

impl Cpu {
    /// Leaves the CPU at CPL 3 in 64-bit mode with the features a Linux kernel would have turned
    /// on. EFER.SCE stays clear, so `syscall` is a #UD with RIP still at it.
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
        self.flush_tlb();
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
}
