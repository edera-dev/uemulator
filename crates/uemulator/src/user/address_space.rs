//! A process's memory: which ranges are mapped to what (`Area`), and the page tables that the
//! vCPU walks. Pages are filled in when they are touched.

use alloc::collections::BTreeMap;
use core::ops::Range;

use super::errno::Errno;
use super::file::OpenFile;
use super::memory::{Frame, Mapping, Memory, PAGE_BYTES, PAGE_MASK};
#[cfg(freestanding)]
use crate::prelude::*;
use crate::sync::Arc;

/// Where Linux ends the lower half with 4-level paging.
pub(crate) const USER_END: u64 = 0x7fff_ffff_f000;
/// `vm.mmap_min_addr`: a null pointer with an offset has to fault.
pub(crate) const LOWEST_ADDRESS: u64 = 0x1_0000;
/// `mmap` without an address goes down from here; the stack is above.
const MMAP_TOP: u64 = 0x7fff_0000_0000;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(crate) struct Protection {
    pub read: bool,
    pub write: bool,
    pub execute: bool,
}

impl Protection {
    pub const READ_WRITE: Protection = Protection {
        read: true,
        write: true,
        execute: false,
    };

    fn accessible(self) -> bool {
        self.read || self.write || self.execute
    }

    fn allows(self, access: Access) -> bool {
        match access {
            // x86 has no write-only or execute-only pages (without protection keys).
            Access::Read => self.accessible(),
            Access::Write => self.write,
            Access::Execute => self.execute,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Access {
    Read,
    Write,
    Execute,
}

#[derive(Clone)]
pub(crate) enum Backing {
    Anonymous,
    /// `offset` is the file offset of the area's first byte.
    File {
        file: Arc<OpenFile>,
        offset: u64,
    },
}

#[derive(Clone)]
pub(crate) struct Area {
    pub end: u64,
    pub protection: Protection,
    pub shared: bool,
    pub backing: Backing,
}

impl Area {
    /// The same area seen from `start + skip` on.
    fn advanced(&self, skip: u64) -> Area {
        let mut area = self.clone();
        if let Backing::File { offset, .. } = &mut area.backing {
            *offset += skip;
        }
        area
    }
}

pub(crate) struct MapRequest {
    /// A hint, or with `fixed` the address, whose old mappings go.
    pub address: u64,
    pub fixed: bool,
    pub length: u64,
    pub protection: Protection,
    pub shared: bool,
    pub backing: Backing,
}

/// Why an access could not be made to work.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum AccessFault {
    /// Nothing mapped there: SIGSEGV with SEGV_MAPERR.
    Unmapped,
    /// SIGSEGV with SEGV_ACCERR.
    Forbidden,
    /// Past the end of a mapped file, or it could not be read: SIGBUS.
    Bus,
    OutOfMemory,
}

pub(crate) struct AddressSpace {
    /// The top-level page table, for CR3.
    pub root: Frame,
    /// By start address; never overlapping.
    pub areas: BTreeMap<u64, Area>,
    pub break_start: u64,
    pub break_end: u64,
    /// Where the program's argument and environment strings are, for `/proc`.
    pub arguments: Range<u64>,
    pub environment: Range<u64>,
}

pub(crate) fn page_up(address: u64) -> Option<u64> {
    Some(address.checked_add(PAGE_MASK)? & !PAGE_MASK)
}

impl AddressSpace {
    pub fn new(memory: &mut Memory) -> Option<Self> {
        Some(AddressSpace {
            root: memory.allocate()?,
            areas: BTreeMap::new(),
            break_start: 0,
            break_end: 0,
            arguments: 0..0,
            environment: 0..0,
        })
    }

    pub fn mapped_files(&self) -> impl Iterator<Item = &Arc<OpenFile>> {
        self.areas.values().filter_map(|area| match &area.backing {
            Backing::File { file, .. } => Some(file),
            Backing::Anonymous => None,
        })
    }

    pub fn area_at(&self, address: u64) -> Option<(u64, &Area)> {
        let (&start, area) = self.areas.range(..=address).next_back()?;
        (address < area.end).then_some((start, area))
    }

    pub fn is_free(&self, start: u64, end: u64) -> bool {
        self.areas
            .range(..end)
            .next_back()
            .is_none_or(|(_, area)| area.end <= start)
    }

    /// The highest free range of `length` bytes below `MMAP_TOP`.
    pub fn find_free(&self, length: u64) -> Option<u64> {
        let mut top = MMAP_TOP;
        for (&start, area) in self.areas.range(..MMAP_TOP).rev() {
            if area.end < top && top - area.end >= length {
                break;
            }
            top = top.min(start);
        }
        let start = top.checked_sub(length)?;
        (start >= LOWEST_ADDRESS && self.is_free(start, start + length)).then_some(start)
    }

    pub fn map(&mut self, memory: &mut Memory, request: MapRequest) -> Result<u64, Errno> {
        let length = page_up(request.length).ok_or(Errno::ENOMEM)?;
        if length == 0 {
            return Err(Errno::EINVAL);
        }
        let in_range = |start: u64| {
            start >= LOWEST_ADDRESS && start.checked_add(length).is_some_and(|end| end <= USER_END)
        };
        let start = if request.fixed {
            if request.address & PAGE_MASK != 0 {
                return Err(Errno::EINVAL);
            }
            if !in_range(request.address) {
                return Err(Errno::ENOMEM);
            }
            self.unmap(memory, request.address, length)?;
            request.address
        } else {
            let hint = request.address & !PAGE_MASK;
            if hint != 0 && in_range(hint) && self.is_free(hint, hint + length) {
                hint
            } else {
                self.find_free(length).ok_or(Errno::ENOMEM)?
            }
        };
        self.areas.insert(
            start,
            Area {
                end: start + length,
                protection: request.protection,
                shared: request.shared,
                backing: request.backing,
            },
        );
        Ok(start)
    }

    /// Splits the areas that `address` lies inside of, so one starts there.
    fn split_at(&mut self, address: u64) {
        let Some((start, area)) = self.area_at(address) else {
            return;
        };
        if start == address {
            return;
        }
        let upper = area.advanced(address - start);
        self.areas.get_mut(&start).expect("just found").end = address;
        self.areas.insert(address, upper);
    }

    pub fn unmap(&mut self, memory: &mut Memory, start: u64, length: u64) -> Result<(), Errno> {
        let end = page_up(length)
            .and_then(|length| start.checked_add(length))
            .filter(|&end| end <= USER_END && start & PAGE_MASK == 0 && end > start)
            .ok_or(Errno::EINVAL)?;
        self.split_at(start);
        self.split_at(end);
        let gone: Vec<u64> = self.areas.range(start..end).map(|(&at, _)| at).collect();
        for at in gone {
            let area = self.areas.remove(&at).expect("listed");
            for (address, _) in memory.mapped_pages(self.root, at, area.end) {
                if let Some(frame) = memory.take_mapping(self.root, address) {
                    memory.release(frame);
                }
            }
        }
        memory.cpu.flush_tlb();
        Ok(())
    }

    pub fn protect(
        &mut self,
        memory: &mut Memory,
        start: u64,
        length: u64,
        protection: Protection,
    ) -> Result<(), Errno> {
        if start & PAGE_MASK != 0 {
            return Err(Errno::EINVAL);
        }
        let end = page_up(length)
            .and_then(|length| start.checked_add(length))
            .ok_or(Errno::ENOMEM)?;
        self.split_at(start);
        self.split_at(end);
        // Linux changes what is mapped before the first hole and then fails.
        let mut covered = start;
        let mut changed = Vec::new();
        for (&at, area) in self.areas.range_mut(start..end) {
            if at != covered {
                break;
            }
            area.protection = protection;
            covered = area.end;
            changed.push((at, area.end));
        }
        for (at, area_end) in changed {
            for (address, mapping) in memory.mapped_pages(self.root, at, area_end) {
                if protection.accessible() {
                    // Writable only by the next write fault, which knows whether to copy.
                    let mapping = Mapping {
                        writable: mapping.writable && protection.write,
                        executable: protection.execute,
                        ..mapping
                    };
                    memory
                        .set_mapping(self.root, address, mapping)
                        .ok_or(Errno::ENOMEM)?;
                } else if let Some(frame) = memory.take_mapping(self.root, address) {
                    // TODO(memory): this loses private pages' contents; PROT_NONE must keep them.
                    memory.release(frame);
                }
            }
        }
        memory.cpu.flush_tlb();
        if covered < end {
            return Err(Errno::ENOMEM);
        }
        Ok(())
    }

    /// Makes the page at `address` usable for `access`, or says why it cannot be. Called for page
    /// faults and by the kernel's own accesses.
    pub fn touch(
        &mut self,
        memory: &mut Memory,
        address: u64,
        access: Access,
    ) -> Result<Frame, AccessFault> {
        let page = address & !PAGE_MASK;
        let (start, area) = self.area_at(page).ok_or(AccessFault::Unmapped)?;
        if !area.protection.allows(access) {
            return Err(AccessFault::Forbidden);
        }
        let mapping = memory.mapping(self.root, page);
        let write = access == Access::Write;
        let frame = match mapping {
            Some(mapping) if !write || mapping.writable => return Ok(mapping.frame),
            Some(mapping) if area.shared || !memory.is_shared(mapping.frame) => mapping.frame,
            Some(mapping) => {
                let copy = memory.allocate().ok_or(AccessFault::OutOfMemory)?;
                memory.copy_page(mapping.frame, copy);
                memory.release(mapping.frame);
                copy
            }
            None => {
                let frame = memory.allocate().ok_or(AccessFault::OutOfMemory)?;
                if let Backing::File { file, offset } = &area.backing {
                    // TODO(memory): a page cache, so mappings of a file share pages and code, and
                    // shared ones are written back.
                    let offset = offset + (page - start);
                    if let Err(fault) = fill_from_file(memory, frame, file, offset) {
                        memory.release(frame);
                        return Err(fault);
                    }
                }
                frame
            }
        };
        let mapping = Mapping {
            frame,
            writable: write,
            executable: area.protection.execute,
        };
        memory
            .set_mapping(self.root, page, mapping)
            .ok_or(AccessFault::OutOfMemory)?;
        // The TLB may hold the page read-only, or the one just copied.
        memory.cpu.flush_tlb();
        Ok(frame)
    }

    /// A copy for `fork`: private pages become shared until one side writes.
    pub fn duplicate(&self, memory: &mut Memory) -> Option<AddressSpace> {
        let copy = AddressSpace {
            root: memory.allocate()?,
            areas: self.areas.clone(),
            break_start: self.break_start,
            break_end: self.break_end,
            arguments: self.arguments.clone(),
            environment: self.environment.clone(),
        };
        for (&start, area) in &self.areas {
            for (address, mapping) in memory.mapped_pages(self.root, start, area.end) {
                let mapping = Mapping {
                    writable: mapping.writable && area.shared,
                    ..mapping
                };
                memory.retain(mapping.frame);
                memory.set_mapping(self.root, address, mapping)?;
                memory.set_mapping(copy.root, address, mapping)?;
            }
        }
        memory.cpu.flush_tlb();
        Some(copy)
    }

    /// Gives everything back. The vCPU must be on another address space before it runs again.
    pub fn destroy(&mut self, memory: &mut Memory) {
        let areas = core::mem::take(&mut self.areas);
        for (start, area) in areas {
            for (address, _) in memory.mapped_pages(self.root, start, area.end) {
                if let Some(frame) = memory.take_mapping(self.root, address) {
                    memory.release(frame);
                }
            }
        }
        memory.release_tables(self.root);
        memory.cpu.flush_tlb();
    }

    /// Runs `visit` over the host bytes behind `length` bytes at `address`, page by page.
    fn for_each_piece(
        &mut self,
        memory: &mut Memory,
        address: u64,
        length: usize,
        access: Access,
        mut visit: impl FnMut(&mut [u8], usize),
    ) -> Result<(), Errno> {
        let mut done = 0;
        while done < length {
            let at = address.checked_add(done as u64).ok_or(Errno::EFAULT)?;
            let frame = self.touch(memory, at, access).map_err(|_| Errno::EFAULT)?;
            let offset = (at & PAGE_MASK) as usize;
            let piece = (PAGE_BYTES as usize - offset).min(length - done);
            if access == Access::Write {
                visit(&mut memory.page_mut(frame)[offset..offset + piece], done);
            } else {
                let mut bytes = [0; PAGE_BYTES as usize];
                bytes[..piece].copy_from_slice(&memory.page(frame)[offset..offset + piece]);
                visit(&mut bytes[..piece], done);
            }
            done += piece;
        }
        Ok(())
    }

    pub fn read(
        &mut self,
        memory: &mut Memory,
        address: u64,
        buffer: &mut [u8],
    ) -> Result<(), Errno> {
        let length = buffer.len();
        self.for_each_piece(memory, address, length, Access::Read, |bytes, at| {
            buffer[at..at + bytes.len()].copy_from_slice(bytes)
        })
    }

    pub fn write(&mut self, memory: &mut Memory, address: u64, bytes: &[u8]) -> Result<(), Errno> {
        self.for_each_piece(memory, address, bytes.len(), Access::Write, |page, at| {
            page.copy_from_slice(&bytes[at..at + page.len()])
        })
    }
}

fn fill_from_file(
    memory: &mut Memory,
    frame: Frame,
    file: &OpenFile,
    offset: u64,
) -> Result<(), AccessFault> {
    let mut bytes = [0; PAGE_BYTES as usize];
    let mut filled = 0;
    while filled < bytes.len() {
        match file
            .object
            .read_at(&mut bytes[filled..], offset + filled as u64)
        {
            Ok(0) => break,
            Ok(count) => filled += count,
            Err(_) => return Err(AccessFault::Bus),
        }
    }
    if filled == 0 {
        return Err(AccessFault::Bus);
    }
    memory.page_mut(frame).copy_from_slice(&bytes);
    Ok(())
}
