//! MSI-X (PCI Local Bus 3.0, 6.8.2): the vector table, the pending bit array and the function
//! mask, for every emulated function that has the capability (virtio, NVMe, e1000e). The
//! capability itself is in each function's config space; this is what its BAR holds and how a
//! vector fires.
//!
//! The state lives in each device as a message control word and a `Vec<MsixEntry>` rather than
//! a struct of its own: virtio's `Transport` saved them under those field names before this
//! module existed, and a snapshot's tags hash the field names.

#[cfg(freestanding)]
use crate::prelude::*;
use crate::snapshot::Snapshot;

/// Table entry layout: message address (low, high), message data, vector control.
pub(crate) const ENTRY_BYTES: u64 = 16;
pub(crate) const ENTRY_ADDRESS_LOW: u64 = 0;
pub(crate) const ENTRY_ADDRESS_HIGH: u64 = 4;
pub(crate) const ENTRY_DATA: u64 = 8;
pub(crate) const ENTRY_CONTROL: u64 = 12;
pub(crate) const ENTRY_MASKED: u32 = 1;
/// Message control bits (capability offset +2).
pub(crate) const CONTROL_FUNCTION_MASK: u16 = 1 << 14;
pub(crate) const CONTROL_ENABLE: u16 = 1 << 15;
/// The two bits the guest may write; the table size is read-only.
pub(crate) const CONTROL_WRITABLE: u16 = CONTROL_ENABLE | CONTROL_FUNCTION_MASK;
const PENDING_BITS_PER_QWORD: u64 = 64;

/// One table entry. Masked at reset, as the PCI spec requires.
#[derive(Clone, Copy, Snapshot)]
pub(crate) struct MsixEntry {
    address: u64,
    data: u32,
    masked: bool,
    /// The pending bit: the vector fired while masked and has not been delivered.
    pending: bool,
}

impl MsixEntry {
    pub const RESET: MsixEntry = MsixEntry {
        address: 0,
        data: 0,
        masked: true,
        pending: false,
    };
}

pub(crate) fn enabled(control: u16) -> bool {
    control & CONTROL_ENABLE != 0
}

/// Sends vector `vector`'s message into `messages`, or latches its pending bit while the entry
/// or the whole function is masked. A vector past the table is dropped, as the hardware would.
pub(crate) fn signal(
    control: u16,
    table: &mut [MsixEntry],
    vector: usize,
    messages: &mut Vec<(u64, u32)>,
) {
    let Some(entry) = table.get_mut(vector) else {
        return;
    };
    if entry.masked || control & CONTROL_FUNCTION_MASK != 0 {
        entry.pending = true;
    } else {
        messages.push((entry.address, entry.data));
    }
}

/// Delivers what fired while masked, once the function is enabled and unmasked. Call after
/// every write to the message control or to an entry's vector control.
pub(crate) fn flush_pending(control: u16, table: &mut [MsixEntry], messages: &mut Vec<(u64, u32)>) {
    if !enabled(control) || control & CONTROL_FUNCTION_MASK != 0 {
        return;
    }
    for entry in table {
        if entry.pending && !entry.masked {
            entry.pending = false;
            messages.push((entry.address, entry.data));
        }
    }
}

fn narrow(value: u64, size: u8) -> u32 {
    let mask = if size >= 4 {
        u32::MAX
    } else {
        (1u32 << (8 * size)) - 1
    };
    value as u32 & mask
}

/// A read at `offset` into the table.
pub(crate) fn read_table(table: &[MsixEntry], offset: u64, size: u8) -> u32 {
    let Some(entry) = table.get((offset / ENTRY_BYTES) as usize) else {
        return 0;
    };
    let field = offset % ENTRY_BYTES;
    let (base, word) = match field & !3 {
        ENTRY_ADDRESS_LOW => (ENTRY_ADDRESS_LOW, entry.address as u32),
        ENTRY_ADDRESS_HIGH => (ENTRY_ADDRESS_HIGH, (entry.address >> 32) as u32),
        ENTRY_DATA => (ENTRY_DATA, entry.data),
        ENTRY_CONTROL => (ENTRY_CONTROL, entry.masked as u32),
        _ => return 0,
    };
    narrow((word >> (8 * (field - base))) as u64, size)
}

/// A read at `offset` into the pending bit array: one bit per vector, packed into qwords.
pub(crate) fn read_pending(table: &[MsixEntry], offset: u64, size: u8) -> u32 {
    let qword = offset / 8;
    let bits = table
        .iter()
        .enumerate()
        .filter(|(index, entry)| entry.pending && *index as u64 / PENDING_BITS_PER_QWORD == qword)
        .fold(0u64, |bits, (index, _)| {
            bits | 1 << (index as u64 % PENDING_BITS_PER_QWORD)
        });
    narrow(bits >> (8 * (offset % 8)), size)
}

/// A write at `offset` into the table. Table writes are dword accesses (a qword write arrives as
/// two), as the spec requires; others are dropped. Returns whether a vector control changed, after
/// which the caller runs `flush_pending`.
pub(crate) fn write_table(table: &mut [MsixEntry], offset: u64, size: u8, value: u32) -> bool {
    if size != 4 {
        return false;
    }
    let Some(entry) = table.get_mut((offset / ENTRY_BYTES) as usize) else {
        return false;
    };
    match offset % ENTRY_BYTES {
        ENTRY_ADDRESS_LOW => entry.address = (entry.address & !0xffff_ffff) | value as u64,
        ENTRY_ADDRESS_HIGH => {
            entry.address = (entry.address & 0xffff_ffff) | (value as u64) << 32;
        }
        ENTRY_DATA => entry.data = value,
        ENTRY_CONTROL => {
            entry.masked = value & ENTRY_MASKED != 0;
            return true;
        }
        _ => {}
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;

    fn programmed(vectors: usize) -> Vec<MsixEntry> {
        let mut table = vec![MsixEntry::RESET; vectors];
        for vector in 0..vectors {
            let at = vector as u64 * ENTRY_BYTES;
            write_table(&mut table, at, 4, 0xfee0_0000);
            write_table(&mut table, at + ENTRY_DATA, 4, 0x40 + vector as u32);
        }
        table
    }

    #[test]
    fn a_masked_vector_is_pending_until_unmasked_then_delivered_once() {
        let mut table = programmed(2);
        let mut messages = Vec::new();
        signal(CONTROL_ENABLE, &mut table, 1, &mut messages);
        assert!(messages.is_empty(), "entries start masked");
        assert_eq!(read_pending(&table, 0, 4), 0b10);
        assert!(write_table(&mut table, ENTRY_BYTES + ENTRY_CONTROL, 4, 0));
        flush_pending(CONTROL_ENABLE, &mut table, &mut messages);
        assert_eq!(messages, vec![(0xfee0_0000, 0x41)]);
        assert_eq!(read_pending(&table, 0, 4), 0);
        flush_pending(CONTROL_ENABLE, &mut table, &mut messages);
        assert_eq!(messages.len(), 1);
    }

    #[test]
    fn the_function_mask_holds_every_vector_and_disabled_msix_delivers_nothing() {
        let mut table = programmed(1);
        write_table(&mut table, ENTRY_CONTROL, 4, 0);
        let mut messages = Vec::new();
        let masked = CONTROL_ENABLE | CONTROL_FUNCTION_MASK;
        signal(masked, &mut table, 0, &mut messages);
        flush_pending(masked, &mut table, &mut messages);
        flush_pending(0, &mut table, &mut messages);
        assert!(messages.is_empty());
        flush_pending(CONTROL_ENABLE, &mut table, &mut messages);
        assert_eq!(messages, vec![(0xfee0_0000, 0x40)]);
    }

    #[test]
    fn table_reads_return_what_was_written_and_narrow_writes_are_dropped() {
        let mut table = programmed(1);
        write_table(&mut table, ENTRY_ADDRESS_HIGH, 4, 0x1234);
        write_table(&mut table, ENTRY_DATA, 2, 0xffff);
        assert_eq!(read_table(&table, ENTRY_ADDRESS_LOW, 4), 0xfee0_0000);
        assert_eq!(read_table(&table, ENTRY_ADDRESS_HIGH, 4), 0x1234);
        assert_eq!(read_table(&table, ENTRY_DATA, 4), 0x40);
        assert_eq!(read_table(&table, ENTRY_DATA + 1, 1), 0);
        assert_eq!(read_table(&table, ENTRY_CONTROL, 4), 1, "masked");
        assert_eq!(read_table(&table, 4 * ENTRY_BYTES, 4), 0, "past the table");
    }
}
