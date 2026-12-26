//! Places in the VM's physical space.

use core::ops::Range;
use std::sync::Mutex;

use super::tables::LARGE_PAGE_BYTES;

/// Above the holes that x86-64 platforms have below 4 GiB (local and I/O APIC, KVM's own pages).
const START: u64 = 1 << 32;

/// A physical address space shared by all VMs that use it.
pub(crate) struct PhysicalSpace {
    taken: Mutex<Vec<Range<u64>>>,
}

impl PhysicalSpace {
    pub const fn new() -> PhysicalSpace {
        PhysicalSpace {
            taken: Mutex::new(Vec::new()),
        }
    }

    /// The first free `length` bytes below `end` with the offset in a large page that `host` has.
    pub fn reserve(&self, host: u64, length: u64, end: u64) -> Option<u64> {
        let mut taken = self.taken.lock().unwrap_or_else(|error| error.into_inner());
        let place = core::iter::once(START)
            .chain(taken.iter().map(|range| range.end))
            .map(|from| from + host.wrapping_sub(from) % LARGE_PAGE_BYTES)
            .filter(|&start| {
                start.saturating_add(length) <= end
                    && taken
                        .iter()
                        .all(|range| start + length <= range.start || range.end <= start)
            })
            .min()?;
        taken.push(place..place + length);
        Some(place)
    }

    pub fn release(&self, physical: u64, length: u64) {
        let mut taken = self.taken.lock().unwrap_or_else(|error| error.into_inner());
        taken.retain(|range| *range != (physical..physical + length));
    }
}
