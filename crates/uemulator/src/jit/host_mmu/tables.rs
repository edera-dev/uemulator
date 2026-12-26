//! The page tables of the VM (`docs/plans/53-host-mmu-vm.md`): the biased half, which maps the
//! library's regions, and the guest's half, a cache of the guest's own translations.

use super::Region;

/// The tables of one VM. Their pages are one block of host memory, itself a region. Every
/// function that removes or narrows a mapping leaves `needs_flush` set until `take_flush`.
pub(crate) struct Tables {}

impl Tables {
    /// The block of host memory the table pages are in, to map like any other region.
    pub fn memory(&self) -> Region {
        unimplemented!()
    }

    /// Maps `region` at `region.host | HOST_BIAS`.
    pub fn map_region(&mut self, _region: &Region) {
        unimplemented!()
    }

    pub fn unmap_region(&mut self, _region: &Region) {
        unimplemented!()
    }

    /// Maps the guest's 4 KiB page at `linear` (below `GUEST_LINEAR_LIMIT`) to the VM's
    /// `physical` page, over whatever was there. Out of table pages, it empties the guest's half
    /// first.
    pub fn map_guest(&mut self, _linear: u64, _physical: u64, _writable: bool) {
        unimplemented!()
    }

    /// Unmaps every guest page in the naturally aligned `1 << shift` bytes around `linear`.
    pub fn unmap_guest(&mut self, _linear: u64, _shift: u32) {
        unimplemented!()
    }

    /// Empties the guest's half: a flush of the guest's TLB. Costs what was mapped, not what
    /// could be.
    pub fn clear_guest(&mut self) {}

    /// Makes every guest page read-only.
    pub fn revoke_guest_writes(&mut self) {}

    /// Makes every guest page that maps the VM's `physical` page read-only.
    pub fn revoke_guest_writes_to(&mut self, _physical: u64) {}

    /// Whether the VM's TLB may hold something the tables no longer say; clears it.
    pub fn take_flush(&mut self) -> bool {
        false
    }
}
