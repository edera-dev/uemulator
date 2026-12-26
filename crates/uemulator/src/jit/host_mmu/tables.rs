//! The page tables of the VM (`docs/plans/53-host-mmu-vm.md`): the biased half, which maps the
//! library's regions, and the guest's half, a cache of the guest's own translations.
//!
//! x86-64 and arm64 with 4 KiB granules walk the same four levels of 512 entries; what the entries
//! look like, and how many roots there are, is in `tables/{x64,a64}.rs`. The VM never runs while
//! this changes the tables (one thread does both), and the monitor drops the VM's TLB before it
//! goes on if `take_flush` says so, so a table page may be used anew at once.

#[cfg_attr(target_arch = "x86_64", path = "tables/x64.rs")]
#[cfg_attr(target_arch = "aarch64", path = "tables/a64.rs")]
mod format;

use super::{BIAS_GUARD, GUEST_LINEAR_LIMIT, Memory, Region, Unavailable, biased};

pub(crate) const PAGE_SHIFT: u32 = 12;
pub(crate) const PAGE_BYTES: u64 = 1 << PAGE_SHIFT;
const LARGE_PAGE_SHIFT: u32 = 21;
pub(crate) const LARGE_PAGE_BYTES: u64 = 1 << LARGE_PAGE_SHIFT;
const LEVEL_BITS: u32 = 9;
const ENTRIES: usize = 1 << LEVEL_BITS;
/// Levels count from the last: a level 0 entry maps 4 KiB, a level 1 entry 2 MiB or a table.
const ROOT_LEVEL: u32 = 3;
const LARGE_PAGE_LEVEL: u32 = 1;

/// The pages the tables may have: 8 MiB of address space, of which only what is used is ever
/// touched. The guest's half takes one per 2 MiB in use and the biased half one per GiB of RAM.
const TABLE_PAGES: usize = 2048;
/// `Tables::writable` is cleaned of what no longer holds when it reaches this.
const WRITABLE_LIMIT: usize = 1 << 14;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Rights {
    pub write: bool,
    pub execute: bool,
}

impl Rights {
    pub const READ: Rights = Rights {
        write: false,
        execute: false,
    };
    pub const WRITE: Rights = Rights {
        write: true,
        execute: false,
    };
    pub const EXECUTE: Rights = Rights {
        write: false,
        execute: true,
    };
}

/// A table: its page's number in `Tables::memory`.
type Table = u32;

/// A 4 KiB mapping of the guest's half that was writable when it was made.
#[derive(Clone, Copy)]
struct Writable {
    table: Table,
    index: u32,
    physical: u64,
}

/// The tables of one VM. Their pages are one block of host memory, itself a region. Every
/// function that removes or narrows a mapping leaves `needs_flush` set until `take_flush`.
pub(crate) struct Tables {
    memory: Memory,
    /// Where `memory` is in the VM's physical space.
    physical: u64,
    /// Pages from here on were never used, and are zero.
    fresh: Table,
    /// Pages in use no more, with whatever they held.
    free: Vec<Table>,
    /// The guest half's tables, without the root.
    guest: Vec<Table>,
    /// Every writable guest page is here. One that was unmapped or narrowed since may be too.
    writable: Vec<Writable>,
    writable_limit: usize,
    needs_flush: bool,
}

impl Tables {
    /// The bytes `new`'s memory needs.
    pub const BYTES: usize = TABLE_PAGES << PAGE_SHIFT;

    /// Empty tables in `memory` (`BYTES`, zeroed), which is at `physical` in the VM.
    pub fn new(memory: Memory, physical: u64) -> Tables {
        assert!(physical.is_multiple_of(PAGE_BYTES));
        Tables {
            memory,
            physical,
            fresh: format::ROOTS as Table,
            free: Vec::new(),
            guest: Vec::new(),
            writable: Vec::new(),
            writable_limit: WRITABLE_LIMIT,
            needs_flush: false,
        }
    }

    /// The block of host memory the table pages are in, to map like any other region.
    pub fn memory(&self) -> Region {
        Region {
            host: self.memory.base() as u64,
            length: Self::BYTES as u64,
            physical: self.physical,
            writable: true,
            executable: false,
        }
    }

    /// The physical address of root `index` (`format::ROOTS`).
    pub fn root(&self, index: usize) -> u64 {
        assert!(index < format::ROOTS);
        self.physical_of(index as Table)
    }

    fn physical_of(&self, table: Table) -> u64 {
        self.physical + ((table as u64) << PAGE_SHIFT)
    }

    fn table_at(&self, entry: u64) -> Table {
        ((format::physical(entry) - self.physical) >> PAGE_SHIFT) as Table
    }

    fn slot(&self, table: Table, index: usize) -> *mut u64 {
        assert!((table as usize) < TABLE_PAGES && index < ENTRIES);
        // SAFETY: within `memory`.
        unsafe {
            self.memory
                .base()
                .cast::<u64>()
                .add(table as usize * ENTRIES + index)
        }
    }

    // Volatile, because the VM's page walker reads what is written here.
    fn entry(&self, table: Table, index: usize) -> u64 {
        // SAFETY: `slot` is in bounds and aligned.
        unsafe { self.slot(table, index).read_volatile() }
    }

    fn set(&mut self, table: Table, index: usize, entry: u64) {
        // SAFETY: as in `entry`, and only this thread writes the tables.
        unsafe { self.slot(table, index).write_volatile(entry) }
    }

    fn allocate(&mut self) -> Option<Table> {
        if let Some(table) = self.free.pop() {
            // SAFETY: a whole page of `memory`.
            unsafe { self.slot(table, 0).write_bytes(0, ENTRIES) };
            return Some(table);
        }
        if self.fresh as usize == TABLE_PAGES {
            return None;
        }
        self.fresh += 1;
        Some(self.fresh - 1)
    }

    /// The table of `level` that translates `address`, made with the ones above it if missing.
    /// `None` when out of table pages.
    fn table_for(&mut self, address: u64, level: u32) -> Option<Table> {
        let mut table = format::root_of(address) as Table;
        for above in (level + 1..=ROOT_LEVEL).rev() {
            let index = index_at(address, above);
            let entry = self.entry(table, index);
            if format::is_present(entry) {
                assert!(!format::is_large(entry), "a table where a large page is");
                table = self.table_at(entry);
                continue;
            }
            let new = self.allocate()?;
            if !is_biased(address) {
                self.guest.push(new);
            }
            self.set(table, index, format::table(self.physical_of(new)));
            table = new;
        }
        Some(table)
    }

    /// Maps `region` at `biased(region.host)`.
    pub fn map_region(&mut self, region: &Region) -> Result<(), Unavailable> {
        let rights = Rights {
            write: region.writable,
            execute: region.executable,
        };
        self.map_biased(region.host, region.length, region.physical, rights)
    }

    /// Maps the pages at `host` at their biased addresses, over what was there.
    pub fn map_biased(
        &mut self,
        host: u64,
        length: u64,
        physical: u64,
        rights: Rights,
    ) -> Result<(), Unavailable> {
        assert!(
            (host | length | physical).is_multiple_of(PAGE_BYTES),
            "{host:#x}+{length:#x} to {physical:#x} is not whole pages"
        );
        let start = biased(host);
        // The end is out of the biased half, or in the middle of the region if the bias takes the
        // region apart.
        let end = start.checked_add(length);
        let Some(end) = end.filter(|&end| {
            start >= BIASED_START && end <= BIASED_END && biased(host + (length - 1)) == end - 1
        }) else {
            return Err(Unavailable(format!(
                "host memory at {host:#x} has no place in the VM's half of the address space"
            )));
        };
        let mut at = start;
        while at < end {
            let physical = physical + (at - start);
            let large = (at | physical).is_multiple_of(LARGE_PAGE_BYTES)
                && end - at >= LARGE_PAGE_BYTES
                && !self.has_table_below(at);
            let (level, bytes) = match large {
                true => (LARGE_PAGE_LEVEL, LARGE_PAGE_BYTES),
                false => (0, PAGE_BYTES),
            };
            let table = self
                .table_for(at, level)
                .ok_or_else(|| Unavailable("out of page tables".into()))?;
            let index = index_at(at, level);
            self.needs_flush |= format::is_present(self.entry(table, index));
            self.set(table, index, format::leaf(physical, rights, large));
            at += bytes;
        }
        Ok(())
    }

    /// Maps one page of the biased half that is no memory of the host's
    /// (`monitor::Doorbell::Store`).
    #[cfg(target_arch = "aarch64")]
    pub fn map_device(&mut self, address: u64, physical: u64) -> Result<(), Unavailable> {
        assert!(is_biased(address) && (address | physical).is_multiple_of(PAGE_BYTES));
        let table = self
            .table_for(address, 0)
            .ok_or_else(|| Unavailable("out of page tables".into()))?;
        self.set(table, index_at(address, 0), format::device_page(physical));
        Ok(())
    }

    /// Whether 4 KiB pages are mapped in the 2 MiB around `address`, which a large page would
    /// have to replace.
    fn has_table_below(&self, address: u64) -> bool {
        self.find(address, LARGE_PAGE_LEVEL)
            .is_some_and(|(table, index)| {
                let entry = self.entry(table, index);
                format::is_present(entry) && !format::is_large(entry)
            })
    }

    /// The entry of `level` for `address`, if the tables above it exist.
    fn find(&self, address: u64, level: u32) -> Option<(Table, usize)> {
        let mut table = format::root_of(address) as Table;
        for above in (level + 1..=ROOT_LEVEL).rev() {
            let entry = self.entry(table, index_at(address, above));
            if !format::is_present(entry) || format::is_large(entry) {
                return None;
            }
            table = self.table_at(entry);
        }
        Some((table, index_at(address, level)))
    }

    /// Undoes `map_region` of the same region.
    pub fn unmap_region(&mut self, region: &Region) {
        let start = biased(region.host);
        self.unmap(
            format::root_of(start) as Table,
            ROOT_LEVEL,
            start,
            start + (region.length - 1),
        );
    }

    /// Unmaps `first..=last` in `table`. A table of the biased half that has nothing left goes
    /// back to the free ones; the guest half's wait for `clear_guest`.
    fn unmap(&mut self, table: Table, level: u32, first: u64, last: u64) {
        let shift = PAGE_SHIFT + level * LEVEL_BITS;
        for index in index_at(first, level)..=index_at(last, level) {
            let entry = self.entry(table, index);
            if !format::is_present(entry) {
                continue;
            }
            let start =
                (first >> (shift + LEVEL_BITS) << (shift + LEVEL_BITS)) + ((index as u64) << shift);
            let end = start + ((1 << shift) - 1);
            if level == 0 || format::is_large(entry) {
                assert!(first <= start && end <= last, "half a large page unmapped");
                self.set(table, index, 0);
                self.needs_flush = true;
                continue;
            }
            let below = self.table_at(entry);
            self.unmap(below, level - 1, first.max(start), last.min(end));
            if is_biased(first)
                && (0..ENTRIES).all(|index| !format::is_present(self.entry(below, index)))
            {
                self.set(table, index, 0);
                self.needs_flush = true;
                self.free.push(below);
            }
        }
    }

    /// Maps the guest's 4 KiB page at `linear` (below `GUEST_LINEAR_LIMIT`) to the VM's
    /// `physical` page, over whatever was there. Out of table pages, it empties the guest's half
    /// first.
    pub fn map_guest(&mut self, linear: u64, physical: u64, writable: bool) {
        assert!(linear < GUEST_LINEAR_LIMIT && physical.is_multiple_of(PAGE_BYTES));
        let table = self.table_for(linear, 0).unwrap_or_else(|| {
            self.clear_guest();
            self.table_for(linear, 0)
                .expect("the biased half left no page tables")
        });
        let index = index_at(linear, 0);
        let rights = if writable {
            Rights::WRITE
        } else {
            Rights::READ
        };
        let (old, new) = (
            self.entry(table, index),
            format::leaf(physical, rights, false),
        );
        if old == new {
            return;
        }
        let only_widened = writable && old == format::leaf(physical, Rights::READ, false);
        self.needs_flush |=
            format::is_present(old) && !(only_widened && format::WIDENS_WITHOUT_FLUSH);
        self.set(table, index, new);
        if writable {
            self.note_writable(Writable {
                table,
                index: index as u32,
                physical,
            });
        }
    }

    fn note_writable(&mut self, page: Writable) {
        if self.writable.len() >= self.writable_limit {
            // Twice the same page is as harmless as a stale one, but must not add up.
            let mut pages = core::mem::take(&mut self.writable);
            pages.retain(|page| self.still_writable(page));
            pages.sort_unstable_by_key(|page| (page.table, page.index));
            pages.dedup_by_key(|page| (page.table, page.index));
            self.writable_limit = WRITABLE_LIMIT.max(2 * pages.len());
            self.writable = pages;
        }
        self.writable.push(page);
    }

    fn still_writable(&self, page: &Writable) -> bool {
        let entry = self.entry(page.table, page.index as usize);
        entry == format::leaf(page.physical, Rights::WRITE, false)
    }

    /// Unmaps every guest page in the naturally aligned `1 << shift` bytes around `linear`.
    pub fn unmap_guest(&mut self, linear: u64, shift: u32) {
        let start = match shift {
            0..64 => linear >> shift << shift,
            _ => 0,
        };
        if start >= GUEST_LINEAR_LIMIT {
            return;
        }
        let length = 1u64
            .checked_shl(shift)
            .unwrap_or(u64::MAX)
            .min(GUEST_LINEAR_LIMIT - start);
        if length <= PAGE_BYTES {
            if let Some((table, index)) = self.find(start, 0)
                && format::is_present(self.entry(table, index))
            {
                self.set(table, index, 0);
                self.needs_flush = true;
            }
            return;
        }
        let root = format::root_of(start) as Table;
        self.unmap(root, ROOT_LEVEL, start, start + (length - 1));
    }

    /// Empties the guest's half: a flush of the guest's TLB. Costs what was mapped, not what
    /// could be.
    pub fn clear_guest(&mut self) {
        if self.guest.is_empty() {
            return;
        }
        let root = format::root_of(0) as Table;
        for index in 0..=index_at(GUEST_LINEAR_LIMIT - 1, ROOT_LEVEL) {
            self.set(root, index, 0);
        }
        self.free.append(&mut self.guest);
        self.writable.clear();
        self.needs_flush = true;
    }

    /// Makes every guest page read-only.
    pub fn revoke_guest_writes(&mut self) {
        for page in core::mem::take(&mut self.writable) {
            self.revoke(&page);
        }
    }

    /// Makes every guest page that maps the VM's `physical` page read-only.
    pub fn revoke_guest_writes_to(&mut self, physical: u64) {
        let physical = physical >> PAGE_SHIFT << PAGE_SHIFT;
        let mut at = 0;
        while at < self.writable.len() {
            if self.writable[at].physical == physical {
                let page = self.writable.swap_remove(at);
                self.revoke(&page);
            } else {
                at += 1;
            }
        }
    }

    fn revoke(&mut self, page: &Writable) {
        if self.still_writable(page) {
            let entry = format::leaf(page.physical, Rights::READ, false);
            self.set(page.table, page.index as usize, entry);
            self.needs_flush = true;
        }
    }

    /// Whether the VM's TLB may hold something the tables no longer say; clears it.
    pub fn take_flush(&mut self) -> bool {
        core::mem::take(&mut self.needs_flush)
    }

    /// What the VM's page walker finds for an address in the VM: the physical address and rights.
    #[cfg(test)]
    pub fn walk(&self, address: u64) -> Option<(u64, Rights)> {
        let mut table = format::root_of(address) as Table;
        for level in (0..=ROOT_LEVEL).rev() {
            let entry = self.entry(table, index_at(address, level));
            if !format::is_present(entry) {
                return None;
            }
            if level == 0 || format::is_large(entry) {
                let offset = address & ((1 << (PAGE_SHIFT + level * LEVEL_BITS)) - 1);
                return Some((format::physical(entry) + offset, format::rights(entry)));
            }
            table = self.table_at(entry);
        }
        unreachable!()
    }
}

/// Host memory is mapped from here on: from the start of the canonical upper half, and on arm64
/// from `BIAS_GUARD` past it, which leaves `monitor::DOORBELL_ADDRESS` out.
#[cfg(target_arch = "x86_64")]
const BIASED_START: u64 = 0xffff_8000_0000_0000;
#[cfg(target_arch = "aarch64")]
const BIASED_START: u64 = 0xffff_0000_0000_0000 + BIAS_GUARD;
/// Mappings of the biased half end here.
const BIASED_END: u64 = BIAS_GUARD.wrapping_neg();

fn index_at(address: u64, level: u32) -> usize {
    (address >> (PAGE_SHIFT + level * LEVEL_BITS)) as usize & (ENTRIES - 1)
}

fn is_biased(address: u64) -> bool {
    address >> 63 != 0
}

#[cfg(test)]
#[path = "tables_tests.rs"]
mod tests;
