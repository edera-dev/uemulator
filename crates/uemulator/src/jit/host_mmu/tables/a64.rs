//! arm64 stage 1 descriptors with 4 KiB granules and 48-bit addresses (Arm ARM D8.3). TTBR0's
//! root translates the guest's half, TTBR1's the biased one. Memory attributes: index 0 of
//! MAIR_EL1 is normal write-back memory.

use super::Rights;

pub const ROOTS: usize = 2;

/// A permission fault does not drop the TLB entry behind it.
pub const WIDENS_WITHOUT_FLUSH: bool = false;

const VALID: u64 = 1 << 0;
/// A table above the last level, a page in it.
const TABLE_OR_PAGE: u64 = 1 << 1;
/// AP\[2\]: read-only. AP\[1\], access from EL0, stays clear.
const READ_ONLY: u64 = 1 << 7;
const INNER_SHAREABLE: u64 = 0b11 << 8;
/// Set in advance, or the first access faults.
const ACCESSED: u64 = 1 << 10;
const PRIVILEGED_EXECUTE_NEVER: u64 = 1 << 53;
const EXECUTE_NEVER: u64 = 1 << 54;
const PHYSICAL: u64 = 0x0000_ffff_ffff_f000;

pub fn root_of(address: u64) -> usize {
    (address >> 63) as usize
}

pub fn table(physical: u64) -> u64 {
    physical | VALID | TABLE_OR_PAGE
}

pub fn leaf(physical: u64, rights: Rights, large: bool) -> u64 {
    let mut entry = physical | VALID | INNER_SHAREABLE | ACCESSED | EXECUTE_NEVER;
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
