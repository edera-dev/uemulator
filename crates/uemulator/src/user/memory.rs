//! Physical pages of the emulated RAM and the page tables in them.

use crate::cpu::Cpu;
use crate::cpu::PAGE_SHIFT;
#[cfg(freestanding)]
use crate::prelude::*;
use crate::ram;

pub(crate) const PAGE_BYTES: u64 = 1 << PAGE_SHIFT;
pub(crate) const PAGE_MASK: u64 = PAGE_BYTES - 1;

const PTE_PRESENT: u64 = 1 << 0;
const PTE_WRITABLE: u64 = 1 << 1;
const PTE_USER: u64 = 1 << 2;
const PTE_ACCESSED: u64 = 1 << 5;
const PTE_DIRTY: u64 = 1 << 6;
const PTE_NO_EXECUTE: u64 = 1 << 63;
const PTE_ADDRESS: u64 = 0x000f_ffff_ffff_f000;
const TABLE_LEVELS: u32 = 4;
const TABLE_INDEX_BITS: u32 = 9;
const TABLE_ENTRIES: u64 = 1 << TABLE_INDEX_BITS;

/// A physical page number.
pub(crate) type Frame = u32;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Mapping {
    pub frame: Frame,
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
        }
    }

    /// A zeroed page with one reference, or `None` when RAM is used up.
    pub fn allocate(&mut self) -> Option<Frame> {
        if let Some(frame) = self.free.pop() {
            // Zeroing here rather than when it is freed also drops the code translated from it.
            self.page_mut(frame).fill(0);
            self.references[frame as usize] = 1;
            return Some(frame);
        }
        while (self.next as usize) < self.references.len() {
            let frame = self.next;
            self.next += 1;
            let address = (frame as u64) << PAGE_SHIFT;
            if ram::is_ram_range(self.cpu.ram.len() as u64, address, PAGE_BYTES) {
                self.references[frame as usize] = 1;
                return Some(frame);
            }
        }
        None
    }

    /// Pages in all, and pages nobody uses.
    pub fn page_counts(&self) -> (u64, u64) {
        let total = self.references.len() as u64;
        (total, total - self.next as u64 + self.free.len() as u64)
    }

    pub fn retain(&mut self, frame: Frame) {
        self.references[frame as usize] += 1;
    }

    pub fn release(&mut self, frame: Frame) {
        let references = &mut self.references[frame as usize];
        *references -= 1;
        if *references == 0 {
            self.free.push(frame);
        }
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

    pub fn copy_page(&mut self, from: Frame, to: Frame) {
        let mut bytes = [0; PAGE_BYTES as usize];
        bytes.copy_from_slice(self.page(from));
        self.page_mut(to).copy_from_slice(&bytes);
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

    pub fn mapping(&mut self, root: Frame, address: u64) -> Option<Mapping> {
        let (table, index) = self.leaf(root, address, false)?;
        let entry = self.entry(table, index);
        (entry & PTE_PRESENT != 0).then(|| Mapping {
            frame: frame_of(entry),
            writable: entry & PTE_WRITABLE != 0,
            executable: entry & PTE_NO_EXECUTE == 0,
        })
    }

    /// Replaces the mapping of one page. References are the caller's, and so is the TLB when a
    /// present mapping changes (`Cpu::flush_tlb`). `None` when there is no RAM for a table.
    pub fn set_mapping(&mut self, root: Frame, address: u64, mapping: Mapping) -> Option<()> {
        let (table, index) = self.leaf(root, address, true)?;
        // Dirty from the start: nothing reads it, and the walker would have to set it.
        let mut entry = ((mapping.frame as u64) << PAGE_SHIFT)
            | PTE_PRESENT
            | PTE_USER
            | PTE_ACCESSED
            | PTE_DIRTY;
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
    pub fn take_mapping(&mut self, root: Frame, address: u64) -> Option<Frame> {
        let (table, index) = self.leaf(root, address, false)?;
        let entry = self.entry(table, index);
        if entry & PTE_PRESENT == 0 {
            return None;
        }
        self.set_entry(table, index, 0);
        Some(frame_of(entry))
    }

    /// Every mapped page in `start..end`, skipping holes a table at a time.
    pub fn mapped_pages(&mut self, root: Frame, start: u64, end: u64) -> Vec<(u64, Mapping)> {
        const LEAF_TABLE_SPAN: u64 = PAGE_BYTES * TABLE_ENTRIES;
        let mut pages = Vec::new();
        let mut address = start;
        while address < end {
            if self.leaf(root, address, false).is_none() {
                address = (address | (LEAF_TABLE_SPAN - 1)) + 1;
                continue;
            }
            if let Some(mapping) = self.mapping(root, address) {
                pages.push((address, mapping));
            }
            address += PAGE_BYTES;
        }
        pages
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

fn table_index(address: u64, level: u32) -> u64 {
    (address >> (PAGE_SHIFT + TABLE_INDEX_BITS * level)) & (TABLE_ENTRIES - 1)
}

fn frame_of(entry: u64) -> Frame {
    ((entry & PTE_ADDRESS) >> PAGE_SHIFT) as Frame
}
