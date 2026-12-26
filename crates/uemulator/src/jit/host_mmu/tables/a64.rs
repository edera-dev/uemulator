//! arm64 stage 1 descriptors with 4 KiB granules and 48-bit addresses (Arm ARM D8.3). TTBR0's
//! root translates the guest's half, TTBR1's the biased one. The access flag is set in advance, and
//! TCR_EL1 leaves hardware updates off, so the CPU never writes to the tables.

use super::super::monitor::{ATTRIBUTE_DEVICE, ATTRIBUTE_NORMAL};
use super::Rights;

pub const ROOTS: usize = 2;

/// A permission fault does not drop the TLB entry behind it.
pub const WIDENS_WITHOUT_FLUSH: bool = false;

/// AttrIndx, into MAIR_EL1.
const ATTRIBUTE_SHIFT: u32 = 2;
const VALID: u64 = 1 << 0;
/// A table above the last level, a page in it.
const TABLE_OR_PAGE: u64 = 1 << 1;
/// AP\[2\]: read-only. AP\[1\], access from EL0, stays clear.
const READ_ONLY: u64 = 1 << 7;
const INNER_SHAREABLE: u64 = 0b11 << 8;
/// Set in advance, or the first access faults.
const ACCESSED: u64 = 1 << 10;
/// The TLB entry belongs to the ASID. Both halves are different for every vCPU, and a platform
/// may run several under one VMID (`VcpuState::ttbr1_el1`).
const NOT_GLOBAL: u64 = 1 << 11;
const PRIVILEGED_EXECUTE_NEVER: u64 = 1 << 53;
const EXECUTE_NEVER: u64 = 1 << 54;
const PHYSICAL: u64 = 0x0000_ffff_ffff_f000;

pub fn root_of(address: u64) -> usize {
    (address >> 63) as usize
}

pub fn table(physical: u64) -> u64 {
    physical | VALID | TABLE_OR_PAGE
}

const COMMON: u64 = VALID | INNER_SHAREABLE | ACCESSED | NOT_GLOBAL | EXECUTE_NEVER;

/// A page of device memory, read-write: the doorbell.
pub fn device_page(physical: u64) -> u64 {
    physical
        | COMMON
        | TABLE_OR_PAGE
        | PRIVILEGED_EXECUTE_NEVER
        | ATTRIBUTE_DEVICE << ATTRIBUTE_SHIFT
}

pub fn leaf(physical: u64, rights: Rights, large: bool) -> u64 {
    let mut entry = physical | COMMON | ATTRIBUTE_NORMAL << ATTRIBUTE_SHIFT;
    if !rights.write {
        entry |= READ_ONLY;
    }
    if !rights.execute {
        entry |= PRIVILEGED_EXECUTE_NEVER;
    }
    if !large {
        entry |= TABLE_OR_PAGE;
    }
    entry
}

pub fn is_present(entry: u64) -> bool {
    entry & VALID != 0
}

/// Only for entries above the last level.
pub fn is_large(entry: u64) -> bool {
    entry & TABLE_OR_PAGE == 0
}

pub fn physical(entry: u64) -> u64 {
    entry & PHYSICAL
}

#[cfg(test)]
pub fn rights(entry: u64) -> Rights {
    Rights {
        write: entry & READ_ONLY == 0,
        execute: entry & PRIVILEGED_EXECUTE_NEVER == 0,
    }
}
