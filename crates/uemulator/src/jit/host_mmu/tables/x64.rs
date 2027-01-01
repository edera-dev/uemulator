//! x86-64 page table entries (SDM Vol. 3A 4.5.4, tables 4-15 to 4-20). One root translates both
//! halves. Every entry is a supervisor one: the VM has no user mode.

use super::Rights;

pub const ROOTS: usize = 1;

/// The CPU drops a translation on the fault it causes and walks again (SDM Vol. 3A 4.10.4.3), so
/// a stale read-only one costs one more fault at worst.
pub const WIDENS_WITHOUT_FLUSH: bool = true;

const PRESENT: u64 = 1 << 0;
const WRITE: u64 = 1 << 1;
/// Set in advance, so that the CPU never writes to the tables.
const ACCESSED: u64 = 1 << 5;
const DIRTY: u64 = 1 << 6;
const LARGE: u64 = 1 << 7;
const NO_EXECUTE: u64 = 1 << 63;
const PHYSICAL: u64 = 0x000f_ffff_ffff_f000;

pub fn root_of(_address: u64) -> usize {
    0
}

/// An entry that points to a table, with every right: the leaf decides.
pub fn table(physical: u64) -> u64 {
    physical | PRESENT | WRITE | ACCESSED
}

pub fn leaf(physical: u64, rights: Rights, large: bool) -> u64 {
    let mut entry = physical | PRESENT | ACCESSED | DIRTY;
    if rights.write {
        entry |= WRITE;
    }
    if !rights.execute {
        entry |= NO_EXECUTE;
    }
    if large {
        entry |= LARGE;
    }
    entry
}

pub fn is_present(entry: u64) -> bool {
    entry & PRESENT != 0
}

/// Only for entries above the last level, where the bit means something else.
pub fn is_large(entry: u64) -> bool {
    entry & LARGE != 0
}

pub fn physical(entry: u64) -> u64 {
    entry & PHYSICAL
}

#[cfg(test)]
pub fn rights(entry: u64) -> Rights {
    Rights {
        write: entry & WRITE != 0,
        execute: entry & NO_EXECUTE == 0,
    }
}
