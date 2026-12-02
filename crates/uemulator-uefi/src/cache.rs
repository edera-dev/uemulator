//! Making memory the CPU wrote visible to a device that reads it without snooping the CPU's
//! caches: a core started with its caches off (`psci.rs`), or an IOMMU whose table walks are not
//! coherent (`smmu.rs`, `vtd.rs`).

/// Writes `start..start + len` back from the data caches to memory and waits for it.
#[cfg(target_arch = "aarch64")]
pub fn flush_to_memory(start: usize, len: usize) {
    /// `CTR_EL0.DminLine`: log2 of the smallest data cache line, in 4-byte words.
    const CTR_DMINLINE_SHIFT: u64 = 16;
    const CTR_DMINLINE_MASK: u64 = 0xf;
    const CTR_LINE_UNIT_BYTES: usize = 4;
    let ctr: u64;
    unsafe {
        core::arch::asm!("mrs {}, ctr_el0", out(reg) ctr, options(nomem, nostack, preserves_flags));
    }
    let line = CTR_LINE_UNIT_BYTES << ((ctr >> CTR_DMINLINE_SHIFT) & CTR_DMINLINE_MASK);
    let mut address = start & !(line - 1);
    while address < start + len {
        // Clean to the point of coherency (Arm ARM D7.5.9): what every observer reads.
        unsafe {
            core::arch::asm!("dc cvac, {}", in(reg) address, options(nostack, preserves_flags));
        }
        address += line;
    }
    unsafe {
        core::arch::asm!("dsb sy", options(nostack, preserves_flags));
    }
}

/// `clflush` writes a line back and evicts it (SDM Vol. 2A, CLFLUSH); the fence orders the
/// flushes before whatever tells the device to look.
#[cfg(target_arch = "x86_64")]
pub fn flush_to_memory(start: usize, len: usize) {
    /// CLFLUSH works on 64-byte lines on every x86-64 part (CPUID.1:EBX[15:8] reports 8 quadwords).
    const LINE_BYTES: usize = 64;
    let mut address = start & !(LINE_BYTES - 1);
    while address < start + len {
        unsafe { core::arch::x86_64::_mm_clflush(address as *const u8) };
        address += LINE_BYTES;
    }
    unsafe { core::arch::x86_64::_mm_mfence() };
}
