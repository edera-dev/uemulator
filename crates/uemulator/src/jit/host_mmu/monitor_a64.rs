//! The VM's side of the mailbox on arm64, and the state its vCPU starts in.
//!
//! Everything runs at EL1 on SP_EL1 with interrupts masked. TPIDR_EL1 is the mailbox. TPIDR_EL0
//! and TPIDRRO_EL0 are the fault handler's to put registers aside in. Nothing else uses the
//! three: the VM has no EL0 and no operating system.

use core::mem::offset_of;

use super::{Mailbox, Platform as _, Reason, platform::Platform};
use crate::jit::a64::{Asm, XZR, system_register};

/// What a platform sets before the vCPU first runs at EL1h with interrupts masked; everything
/// else stays as the hypervisor makes it.
#[derive(Clone, Copy, Debug)]
pub(crate) struct VcpuState {
    pub pc: u64,
    pub sp_el1: u64,
    /// The processor state, in the layout of SPSR_EL1.
    pub pstate: u64,
    pub sctlr_el1: u64,
    pub tcr_el1: u64,
    pub ttbr0_el1: u64,
    /// Bits 63:48 are the ASID of both halves (`TCR_A1`), zero here. A platform whose vCPUs share
    /// a VMID (one VM for the process) must give each its own, below 256: nothing else keeps one
    /// vCPU from using another's translations. The monitor reads it from the register.
    pub ttbr1_el1: u64,
    pub mair_el1: u64,
    pub vbar_el1: u64,
    pub cpacr_el1: u64,
    /// The mailbox, biased.
    pub tpidr_el1: u64,
}

/// How a platform's VM rings.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[allow(dead_code)]
pub(crate) enum Doorbell {
    /// `hvc #0`.
    Hvc,
    /// A store to this physical page, which the platform leaves unmapped. The tables map
    /// `DOORBELL_ADDRESS` to it, as device memory.
    Store(u64),
}

/// Where the doorbell's page is for `Doorbell::Store`: the first of the biased half, inside
/// `BIAS_GUARD`, so no region is there. One `movz` makes it. No guest address can: with bit 63
/// clear and a 32-bit displacement it stays below 0x8000_0000_8000_0000 or in the last 2 GiB.
pub(crate) const DOORBELL_ADDRESS: u64 = 0xffff << DOORBELL_ADDRESS_SHIFT;
const DOORBELL_ADDRESS_SHIFT: u32 = 48;

const TPIDR_EL1: u32 = system_register(3, 0, 13, 0, 4);
const TTBR1_EL1: u32 = system_register(3, 0, 2, 0, 1);

const DSB_ISH: u32 = 0xd503_3b9f;
const DSB_ISHST: u32 = 0xd503_3a9f;
const ISB: u32 = 0xd503_3fdf;
const HVC_0: u32 = 0xd400_0002;
/// `tlbi aside1, x0`; the register is in the low bits.
const TLBI_ASIDE1: u32 = 0xd508_8740;

/// The registers a helper call may change besides its result: AAPCS64's own two for calls.
const SCRATCH: u32 = 16;
const MAILBOX: u32 = 17;

/// Rings. `MAILBOX` and NZCV keep their values, `SCRATCH` does not.
fn ring(asm: &mut Asm) {
    match Platform::DOORBELL {
        Doorbell::Hvc => asm.system(HVC_0),
        Doorbell::Store(_) => {
            asm.movz(SCRATCH, 0xffff, DOORBELL_ADDRESS_SHIFT / 16);
            // Without write-back or a second register: KVM needs the syndrome to describe it.
            asm.str_w(XZR, SCRATCH, 0);
        }
    }
}

/// Drops this vCPU's translations if the library asked for it (`Mailbox::flush`), with the
/// mailbox in `MAILBOX`. Clobbers `SCRATCH`; keeps NZCV.
///
/// The library changes a live entry in place, also the page it maps to, with no invalid entry
/// and `tlbi` in between (break-before-make). That is sound because nothing accesses such an
/// address before this runs: the VM stands still while the library writes, and what the monitor
/// itself touches (its code, the mailbox, the stack) is never remapped.
fn drop_translations(asm: &mut Asm) {
    let done = asm.label();
    asm.ldr_w(SCRATCH, MAILBOX, offset_of!(Mailbox, flush) as u32);
    asm.cbz(SCRATCH, done, false);
    asm.str_w(XZR, MAILBOX, offset_of!(Mailbox, flush) as u32);
    asm.mrs(SCRATCH, TTBR1_EL1);
    assert!(asm.and_imm(SCRATCH, SCRATCH, ASID_MASK, true));
    // The table writes were the library's, at another address. Inner shareable although `tlbi`
    // is local, because a hypervisor may broadcast it (HCR_EL2.FB) to cover a vCPU that moves
    // between cores.
    asm.system(DSB_ISHST);
    asm.system(TLBI_ASIDE1 | SCRATCH);
    asm.system(DSB_ISH);
    asm.system(ISB);
    asm.bind(done);
}

const ASID_MASK: u64 = 0xffff << 48;

/// A helper call, in place of `blr x16`: the function in x16, arguments in x0 to x3, the result
/// in x0. Clobbers x16 and x17 and nothing else, neither NZCV nor the registers a C function may
/// clobber. A biased pointer in x0 reaches the function as the host's.
pub(crate) fn emit_call(asm: &mut Asm) {
    asm.mrs(MAILBOX, TPIDR_EL1);
    asm.str(SCRATCH, MAILBOX, offset_of!(Mailbox, function) as u32);
    let arguments = offset_of!(Mailbox, arguments) as i32;
    asm.stp_off(0, 1, MAILBOX, arguments);
    asm.stp_off(2, 3, MAILBOX, arguments + 16);
    asm.movz(SCRATCH, Reason::Call as u32, 0);
    asm.str_w(SCRATCH, MAILBOX, offset_of!(Mailbox, reason) as u32);
    ring(asm);
    drop_translations(asm);
    asm.ldr(0, MAILBOX, offset_of!(Mailbox, result) as u32);
}
