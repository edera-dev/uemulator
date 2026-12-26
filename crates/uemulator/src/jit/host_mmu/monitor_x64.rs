//! The VM's side of the mailbox on x86-64, and the state its vCPU starts in.

/// What a platform sets before the vCPU first runs; everything else stays as the hypervisor
/// makes it. Segments are flat 64-bit ring 0 ones, whose GDT nothing reads again but `iretq`.
pub(crate) struct VcpuState {
    pub rip: u64,
    pub rsp: u64,
    pub rflags: u64,
    pub cr0: u64,
    pub cr3: u64,
    pub cr4: u64,
    pub efer: u64,
    /// What XCR0 must be for the vector registers the JIT uses.
    pub xcr0: u64,
    /// The mailbox, biased.
    pub gs_base: u64,
    pub gdt_base: u64,
    pub gdt_limit: u16,
    pub idt_base: u64,
    pub idt_limit: u16,
    pub tss_base: u64,
    pub tss_limit: u32,
    pub code_selector: u16,
    pub data_selector: u16,
    pub task_selector: u16,
}

/// The doorbell is `out DOORBELL_PORT, al`.
pub(crate) const DOORBELL_PORT: u8 = 0xe9;
