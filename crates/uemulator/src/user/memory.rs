//! Physical pages of the emulated RAM and the page tables in them.

use crate::cpu::Cpu;
use crate::cpu::PAGE_SHIFT;
#[cfg(freestanding)]
use crate::prelude::*;
use crate::ram;
use crate::user::page_cache::PageCache;

pub(crate) const PAGE_BYTES: u64 = 1 << PAGE_SHIFT;
pub(crate) const PAGE_MASK: u64 = PAGE_BYTES - 1;

const PTE_PRESENT: u64 = 1 << 0;
const PTE_WRITABLE: u64 = 1 << 1;
const PTE_USER: u64 = 1 << 2;
const PTE_ACCESSED: u64 = 1 << 5;
const PTE_DIRTY: u64 = 1 << 6;
/// One of the bits the CPU ignores, in an entry that is not present: it still holds a page, which
/// PROT_NONE hides from the program.
const PTE_HIDDEN: u64 = 1 << 9;
const PTE_NO_EXECUTE: u64 = 1 << 63;
const PTE_ADDRESS: u64 = 0x000f_ffff_ffff_f000;
const TABLE_LEVELS: u32 = 4;
const TABLE_INDEX_BITS: u32 = 9;
const TABLE_ENTRIES: u64 = 1 << TABLE_INDEX_BITS;
/// Bytes that one last-level table maps.
const TABLE_SPAN: u64 = PAGE_BYTES << TABLE_INDEX_BITS;
/// Past this many pages, dropping the whole TLB costs less than dropping them one by one.
const MOST_SINGLE_FLUSHES: usize = 16;

/// A physical page number.
pub(crate) type Frame = u32;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Mapping {
    pub frame: Frame,
    /// False with PROT_NONE: any access faults, and the page keeps its contents.
    pub accessible: bool,
    pub writable: bool,
    pub executable: bool,
}

/// The vCPU with its RAM, and who uses which page of it.
pub(crate) struct Memory {
    pub cpu: Box<Cpu>,
    /// Address spaces and caches that hold each page; 0 is free. Zeroed lazily by the host.
    references: Vec<u32>,
    free: Vec<Frame>,
    /// Pages from here on have never been used.
    next: Frame,
    /// Pages in use, for the tests that look for leaks.
    used: usize,
    pub cache: PageCache,
}

impl Memory {
    pub fn new(cpu: Box<Cpu>) -> Self {
        let frames = cpu.ram.len() >> PAGE_SHIFT;
        Memory {
            cpu,
            references: vec![0; frames],
            free: Vec::new(),
            // Physical address 0 stays unused, so frame 0 can mean "none".
            next: 1,
            used: 0,
            cache: PageCache::default(),
        }
    }

    pub fn total_bytes(&self) -> u64 {
        (self.references.len() as u64) << PAGE_SHIFT
    }

    #[cfg(test)]
    pub fn used(&self) -> usize {
        self.used
    }

    /// A zeroed page with one reference, or `None` when RAM is used up.
    pub fn allocate(&mut self) -> Option<Frame> {
        let (frame, is_zeroed) = self.take_free()?;
        if !is_zeroed {
            self.page_mut(frame).fill(0);
        }
        Some(frame)
    }

    /// A page with one reference, and whether it is known to be zero. The caller has to write the
    /// others through `page_mut`, which also drops the code translated from their last use.
    fn take_free(&mut self) -> Option<(Frame, bool)> {
        loop {
            if let Some(frame) = self.free.pop() {
                self.references[frame as usize] = 1;
                self.used += 1;
                return Some((frame, false));
            }
            while (self.next as usize) < self.references.len() {
                let frame = self.next;
                self.next += 1;
                let address = (frame as u64) << PAGE_SHIFT;
                if ram::is_ram_range(self.cpu.ram.len() as u64, address, PAGE_BYTES) {
                    self.references[frame as usize] = 1;
                    self.used += 1;
                    return Some((frame, true));
                }
            }
            if !self.reclaim() {
                return None;
            }
        }
    }

    /// A copy of `from`, which must have another reference than the page cache's, or be held.
    pub fn allocate_copy(&mut self, from: Frame) -> Option<Frame> {
        let (copy, _) = self.take_free()?;
        let mut bytes = [0; PAGE_BYTES as usize];
        bytes.copy_from_slice(self.page(from));
        self.page_mut(copy).copy_from_slice(&bytes);
        Some(copy)
    }

    pub fn free_and_total_pages(&self) -> (u64, u64) {
        let total = self.references.len();
        let free = self.free.len() + total - self.next as usize;
        (free as u64, total as u64)
    }

    pub fn retain(&mut self, frame: Frame) {
        self.references[frame as usize] += 1;
    }

    pub fn release(&mut self, frame: Frame) {
        let references = &mut self.references[frame as usize];
        *references -= 1;
        if *references == 0 {
            self.used -= 1;
            self.free.push(frame);
        }
    }

    pub fn references(&self, frame: Frame) -> u32 {
        self.references[frame as usize]
    }

    pub fn is_shared(&self, frame: Frame) -> bool {
        self.references[frame as usize] > 1
    }

    pub fn page(&self, frame: Frame) -> &[u8] {
        let start = (frame as usize) << PAGE_SHIFT;
        &self.cpu.ram[start..start + PAGE_BYTES as usize]
    }

    /// The page's bytes to write. Code translated from them is dropped first: these stores do not
    /// go through the vCPU, which would otherwise notice.
    pub fn page_mut(&mut self, frame: Frame) -> &mut [u8] {
        if self.cpu.page_has_code[frame as usize] != 0 {
            self.cpu.code_written(frame as usize);
        }
        let start = (frame as usize) << PAGE_SHIFT;
        &mut self.cpu.ram[start..start + PAGE_BYTES as usize]
    }

    fn entry(&self, table: Frame, index: u64) -> u64 {
        let start = ((table as usize) << PAGE_SHIFT) + index as usize * 8;
        u64::from_le_bytes(self.cpu.ram[start..start + 8].try_into().unwrap())
    }

    fn set_entry(&mut self, table: Frame, index: u64, entry: u64) {
        let start = ((table as usize) << PAGE_SHIFT) + index as usize * 8;
        self.cpu.ram[start..start + 8].copy_from_slice(&entry.to_le_bytes());
    }

    /// The last-level table and index for `address`, making the tables above it if `create`.
    fn leaf(&mut self, root: Frame, address: u64, create: bool) -> Option<(Frame, u64)> {
        let mut table = root;
        for level in (1..TABLE_LEVELS).rev() {
            let index = table_index(address, level);
            let entry = self.entry(table, index);
            table = if entry & PTE_PRESENT != 0 {
                frame_of(entry)
            } else if create {
                let made = self.allocate()?;
                let entry = ((made as u64) << PAGE_SHIFT)
                    | (PTE_PRESENT | PTE_WRITABLE | PTE_USER | PTE_ACCESSED);
                self.set_entry(table, index, entry);
                made
            } else {
                return None;
            };
        }
        Some((table, table_index(address, 0)))
    }

    /// The last-level table for `address`, or the first address after it that may have one.
    fn find_leaf(&self, root: Frame, address: u64) -> Result<Frame, u64> {
        let mut table = root;
        for level in (1..TABLE_LEVELS).rev() {
            let entry = self.entry(table, table_index(address, level));
            if entry & PTE_PRESENT == 0 {
                let span = PAGE_BYTES << (TABLE_INDEX_BITS * level);
                return Err((address | (span - 1)) + 1);
            }
            table = frame_of(entry);
        }
        Ok(table)
    }

    /// The page at `address`, hidden or not. `address` must be below `USER_END`.
    pub fn mapping(&self, root: Frame, address: u64) -> Option<Mapping> {
        let table = self.find_leaf(root, address).ok()?;
        mapping_of(self.entry(table, table_index(address, 0)))
    }

    /// Makes the table for `address`, so that `set_mapping` there cannot fail.
    pub fn reserve_table(&mut self, root: Frame, address: u64) -> Option<()> {
        self.leaf(root, address, true).map(|_| ())
    }

    /// Replaces the mapping of one page. References are the caller's, and so is the TLB when a
    /// present mapping changes other than by gaining rights (`forget_translations`): neither a
    /// missing entry nor a missing right is cached. `None` when there is no RAM for a table.
    pub fn set_mapping(&mut self, root: Frame, address: u64, mapping: Mapping) -> Option<()> {
        let (table, index) = self.leaf(root, address, true)?;
        // Dirty from the start: nothing reads it, and the walker would have to set it.
        let mut entry = ((mapping.frame as u64) << PAGE_SHIFT)
            | PTE_USER
            | PTE_ACCESSED
            | PTE_DIRTY
            | if mapping.accessible {
                PTE_PRESENT
            } else {
                PTE_HIDDEN
            };
        if mapping.writable {
            entry |= PTE_WRITABLE;
        }
        if !mapping.executable {
            entry |= PTE_NO_EXECUTE;
        }
        self.set_entry(table, index, entry);
        Some(())
    }

    /// Unmaps one page and returns what was there, whose reference is now the caller's.
    pub fn take_mapping(&mut self, root: Frame, address: u64) -> Option<Mapping> {
        let table = self.find_leaf(root, address).ok()?;
        let index = table_index(address, 0);
        let mapping = mapping_of(self.entry(table, index))?;
        self.set_entry(table, index, 0);
        Some(mapping)
    }

    /// Drops what the TLB holds for pages that were unmapped, moved, or lost a right.
    pub fn forget_translations(&mut self, pages: &[u64]) {
        if pages.len() > MOST_SINGLE_FLUSHES {
            self.cpu.flush_tlb();
        } else {
            for &page in pages {
                self.cpu.invlpg(page);
            }
        }
    }

    /// Every mapped page in `start..end`, hidden ones too, skipping missing tables of any level.
    pub fn mapped_pages(&self, root: Frame, start: u64, end: u64) -> Vec<(u64, Mapping)> {
        let mut pages = Vec::new();
        let mut address = start;
        while address < end {
            let table = match self.find_leaf(root, address) {
                Ok(table) => table,
                Err(next) => {
                    address = next;
                    continue;
                }
            };
            let table_end = ((address | (TABLE_SPAN - 1)) + 1).min(end);
            while address < table_end {
                if let Some(mapping) = mapping_of(self.entry(table, table_index(address, 0))) {
                    pages.push((address, mapping));
                }
                address += PAGE_BYTES;
            }
        }
        pages
    }

    /// Frees the tables that serve only `start..end`, where nothing may be mapped any more.
    pub fn release_unused_tables(&mut self, root: Frame, start: u64, end: u64) {
        if end - start >= TABLE_SPAN && self.release_tables_in(root, TABLE_LEVELS - 1, start, end) {
            // The CPU remembers where tables are.
            self.cpu.flush_tlb();
        }
    }

    /// `start..end` lies in what `table`, of `level`, maps. Returns whether a table went.
    fn release_tables_in(&mut self, table: Frame, level: u32, start: u64, end: u64) -> bool {
        let span = PAGE_BYTES << (TABLE_INDEX_BITS * level);
        let mut released = false;
        let mut address = start;
        while address < end {
            let entry_start = address & !(span - 1);
            let entry_end = entry_start + span;
            let index = table_index(address, level);
            let entry = self.entry(table, index);
            if entry & PTE_PRESENT != 0 {
                if entry_start >= start && entry_end <= end {
                    self.set_entry(table, index, 0);
                    self.release_table(frame_of(entry), level - 1);
                    released = true;
                } else if level > 1 {
                    let end = end.min(entry_end);
                    released |= self.release_tables_in(frame_of(entry), level - 1, address, end);
                }
            }
            address = entry_end;
        }
        released
    }

    /// Frees the tables under `root` and `root` itself. The pages they map must be gone already.
    pub fn release_tables(&mut self, root: Frame) {
        self.release_table(root, TABLE_LEVELS - 1);
    }

    fn release_table(&mut self, table: Frame, level: u32) {
        if level > 0 {
            for index in 0..TABLE_ENTRIES {
                let entry = self.entry(table, index);
                if entry & PTE_PRESENT != 0 {
                    self.release_table(frame_of(entry), level - 1);
                }
            }
        }
        self.release(table);
    }
}

fn mapping_of(entry: u64) -> Option<Mapping> {
    (entry & (PTE_PRESENT | PTE_HIDDEN) != 0).then(|| Mapping {
        frame: frame_of(entry),
        accessible: entry & PTE_PRESENT != 0,
        writable: entry & PTE_WRITABLE != 0,
        executable: entry & PTE_NO_EXECUTE == 0,
    })
}

fn table_index(address: u64, level: u32) -> u64 {
    (address >> (PAGE_SHIFT + TABLE_INDEX_BITS * level)) & (TABLE_ENTRIES - 1)
}

fn frame_of(entry: u64) -> Frame {
    ((entry & PTE_ADDRESS) >> PAGE_SHIFT) as Frame
}
