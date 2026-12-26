//! The VM's side of the mailbox on arm64, and the state its vCPU starts in.

/// What a platform sets before the vCPU first runs at EL1h with interrupts masked; everything
/// else stays as the hypervisor makes it.
pub(crate) struct VcpuState {
    pub pc: u64,
    pub sp_el1: u64,
    pub sctlr_el1: u64,
    pub tcr_el1: u64,
    pub ttbr0_el1: u64,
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
    /// A store to this physical address, which the platform leaves unmapped. The monitor maps a
    /// page of the biased half to it, as device memory.
    Store(u64),
}
