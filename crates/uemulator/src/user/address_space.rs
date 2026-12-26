//! A process's memory: which ranges are mapped to what (`Area`), and the page tables that the
//! vCPU walks. Pages are filled in when they are touched.

use alloc::collections::BTreeMap;
use core::ops::Range;

use super::errno::Errno;
use super::file::{O_ACCMODE, O_RDWR, OpenFile};
use super::free_ranges::FreeRanges;
use super::memory::{Frame, Mapping, Memory, PAGE_BYTES, PAGE_MASK};
use super::page_cache::FileIdentity;
#[cfg(freestanding)]
use crate::prelude::*;
use crate::sync::Arc;

/// Where Linux ends the lower half with 4-level paging.
pub(crate) const USER_END: u64 = 0x7fff_ffff_f000;
/// `vm.mmap_min_addr`: a null pointer with an offset has to fault.
pub(crate) const LOWEST_ADDRESS: u64 = 0x1_0000;
/// `mmap` without an address goes down from here; the stack is above.
const MMAP_TOP: u64 = 0x7fff_0000_0000;
/// Where `MAP_32BIT` looks for room.
const LOW_MMAP: core::ops::Range<u64> = 0x4000_0000..0x8000_0000;
/// The default of `vm.max_map_count`.
const MAX_AREAS: usize = 65530;
/// A stack stops growing this far from what is mapped below it.
const STACK_GUARD_GAP: u64 = 256 * PAGE_BYTES;
pub(crate) const DEFAULT_STACK_LIMIT: u64 = 8 << 20;
/// How much of a file is read and mapped around the page that was touched.
const FAULT_AROUND_BYTES: u64 = 16 * PAGE_BYTES;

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

    pub fn accessible(self) -> bool {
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

/// What a child gets of an area, which `madvise` can change.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum OnFork {
    Copy,
    Nothing,
    /// The area, but zeros in it.
    Zeros,
}

#[derive(Clone)]
pub(crate) struct Area {
    pub end: u64,
    pub protection: Protection,
    pub shared: bool,
    pub backing: Backing,
    /// A stack: a touch below it makes it longer.
    pub grows_down: bool,
    pub on_fork: OnFork,
}

impl Area {
    fn is_private_anonymous(&self) -> bool {
        !self.shared && matches!(self.backing, Backing::Anonymous)
    }

    /// What RLIMIT_DATA counts.
    fn is_data(&self) -> bool {
        !self.shared && self.protection.write && !self.grows_down
    }

    /// The file, and which of its pages is at `address`, of this area that starts at `start`.
    fn file_page(&self, start: u64, address: u64) -> Option<(&Arc<OpenFile>, u64)> {
        match &self.backing {
            Backing::Anonymous => None,
            Backing::File { file, offset } => {
                Some((file, (offset + (address - start)) / PAGE_BYTES))
            }
        }
    }

    /// Whether `next`, right behind this area that starts at `start`, continues it.
    pub fn continues_in(&self, start: u64, next: &Area) -> bool {
        self.protection == next.protection
            && self.shared == next.shared
            && self.on_fork == next.on_fork
            && !self.grows_down
            && !next.grows_down
            && match (&self.backing, &next.backing) {
                (Backing::Anonymous, Backing::Anonymous) => true,
                (
                    Backing::File { file, offset },
                    Backing::File {
                        file: next_file,
                        offset: next_offset,
                    },
                ) => Arc::ptr_eq(file, next_file) && offset + (self.end - start) == *next_offset,
                _ => false,
            }
    }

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

/// Resource limits, in bytes.
#[derive(Debug, Clone, Copy)]
pub(crate) struct MemoryLimits {
    pub address_space: u64,
    pub data: u64,
    pub stack: u64,
}

impl Default for MemoryLimits {
    fn default() -> Self {
        MemoryLimits {
            address_space: u64::MAX,
            data: u64::MAX,
            stack: DEFAULT_STACK_LIMIT,
        }
    }
}

/// Where `mremap` may put a mapping.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Destination {
    InPlace,
    Anywhere,
    At(u64),
}

pub(crate) struct AddressSpace {
    /// The top-level page table, for CR3.
    pub root: Frame,
    /// By start address; never overlapping, and neighbours that could be one are one.
    pub areas: BTreeMap<u64, Area>,
    /// What `areas` leaves.
    free: FreeRanges,
    pub break_start: u64,
    pub break_end: u64,
    /// Where the program's argument and environment strings are, for `/proc`.
    pub arguments: Range<u64>,
    pub environment: Range<u64>,
    pub limits: MemoryLimits,
}

pub(crate) fn page_up(address: u64) -> Option<u64> {
    Some(address.checked_add(PAGE_MASK)? & !PAGE_MASK)
}

impl AddressSpace {
    pub fn new(memory: &mut Memory) -> Option<Self> {
        Some(AddressSpace {
            root: memory.allocate()?,
            areas: BTreeMap::new(),
            free: FreeRanges::new(LOWEST_ADDRESS, USER_END),
            break_start: 0,
            break_end: 0,
            limits: MemoryLimits::default(),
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
        self.free.highest(length, LOWEST_ADDRESS, MMAP_TOP)
    }

    /// The same where a 31-bit address reaches it.
    pub fn find_free_low(&self, length: u64) -> Option<u64> {
        self.free.highest(length, LOW_MMAP.start, LOW_MMAP.end)
    }

    #[cfg(test)]
    pub fn free_ranges(&self) -> Vec<(u64, u64)> {
        self.free.iter().collect()
    }

    #[cfg(test)]
    pub fn highest_free_below(&self, length: u64, top: u64) -> Option<u64> {
        self.free.highest(length, LOWEST_ADDRESS, top)
    }

    /// The areas in `start..end`, clipped to it, and whether they fill it.
    fn areas_in(&self, start: u64, end: u64) -> (Vec<(u64, Area)>, bool) {
        let first = self.area_at(start).map_or(start, |(at, _)| at);
        let mut covered = start;
        let mut is_filled = true;
        let mut found = Vec::new();
        for (&at, area) in self.areas.range(first..end) {
            let from = at.max(start);
            is_filled &= from == covered;
            covered = area.end.min(end);
            let mut area = area.advanced(from - at);
            area.end = covered;
            found.push((from, area));
        }
        (found, is_filled && covered >= end)
    }

    /// Fails if `added` more bytes would break a limit.
    fn check_limits(&self, added: u64, is_data: bool) -> Result<(), Errno> {
        let used = |counts: fn(&Area) -> bool| {
            self.areas
                .iter()
                .filter(|(_, area)| counts(area))
                .map(|(start, area)| area.end - start)
                .sum::<u64>()
        };
        let exceeds = |limit: u64, counts: fn(&Area) -> bool| {
            limit != u64::MAX && used(counts).saturating_add(added) > limit
        };
        if exceeds(self.limits.address_space, |_| true)
            || (is_data && exceeds(self.limits.data, Area::is_data))
        {
            return Err(Errno::ENOMEM);
        }
        Ok(())
    }

    pub fn map(&mut self, memory: &mut Memory, request: MapRequest) -> Result<u64, Errno> {
        let length = page_up(request.length).ok_or(Errno::ENOMEM)?;
        if length == 0 {
            return Err(Errno::EINVAL);
        }
        let in_range = |start: u64| {
            start >= LOWEST_ADDRESS && start.checked_add(length).is_some_and(|end| end <= USER_END)
        };
        let is_data = !request.shared && request.protection.write;
        self.check_limits(length, is_data)?;
        if self.areas.len() >= MAX_AREAS {
            return Err(Errno::ENOMEM);
        }
        let start = if request.fixed {
            if request.address & PAGE_MASK != 0 {
                return Err(Errno::EINVAL);
            }
            if request.address < LOWEST_ADDRESS {
                return Err(Errno::EPERM);
            }
            if !in_range(request.address) {
                return Err(Errno::ENOMEM);
            }
            self.unmap(memory, request.address, length)?;
            request.address
        } else {
            let hint = match request.address & !PAGE_MASK {
                0 => 0,
                hint => hint.max(LOWEST_ADDRESS),
            };
            if hint != 0 && in_range(hint) && self.is_free(hint, hint + length) {
                hint
            } else {
                self.find_free(length).ok_or(Errno::ENOMEM)?
            }
        };
        if let Backing::File { file, .. } = &request.backing {
            memory.attach_file(file);
        }
        self.insert(
            start,
            Area {
                end: start + length,
                protection: request.protection,
                shared: request.shared,
                backing: request.backing,
                grows_down: false,
                on_fork: OnFork::Copy,
            },
        );
        Ok(start)
    }

    /// Makes the area at `start` a stack.
    pub fn set_grows_down(&mut self, start: u64) {
        if let Some(area) = self.areas.get_mut(&start) {
            area.grows_down = true;
        }
    }

    /// Adds an area where nothing is.
    fn insert(&mut self, start: u64, area: Area) {
        let end = area.end;
        self.free.occupy(start, end);
        self.areas.insert(start, area);
        self.merge(start, end);
    }

    /// Joins the areas that touch or lie in `start..=end` where one continues the other.
    fn merge(&mut self, start: u64, end: u64) {
        let mut at = end;
        while let Some((&upper, area)) = self.areas.range(..=at).next_back() {
            if upper < start {
                break;
            }
            let upper_end = area.end;
            if let Some((&lower, below)) = self.areas.range(..upper).next_back()
                && below.end == upper
                && below.continues_in(lower, area)
            {
                self.areas.remove(&upper);
                if let Some(below) = self.areas.get_mut(&lower) {
                    below.end = upper_end;
                }
            }
            at = upper - 1;
        }
    }

    /// Splits the area that `address` lies inside of, so one starts there.
    fn split_at(&mut self, address: u64) -> Result<(), Errno> {
        let Some((start, area)) = self.area_at(address) else {
            return Ok(());
        };
        if start == address {
            return Ok(());
        }
        if self.areas.len() >= MAX_AREAS {
            return Err(Errno::ENOMEM);
        }
        let upper = area.advanced(address - start);
        if let Some(lower) = self.areas.get_mut(&start) {
            lower.end = address;
        }
        self.areas.insert(address, upper);
        Ok(())
    }

    pub fn unmap(&mut self, memory: &mut Memory, start: u64, length: u64) -> Result<(), Errno> {
        let end = page_up(length)
            .and_then(|length| start.checked_add(length))
            .filter(|&end| end <= USER_END && start & PAGE_MASK == 0 && end > start)
            .ok_or(Errno::EINVAL)?;
        if self.is_free(start, end) {
            return Ok(());
        }
        let split = self.split_at(start).and_then(|()| self.split_at(end));
        if split.is_err() {
            self.merge(start, end);
            return split;
        }
        self.remove(memory, start, end);
        Ok(())
    }

    /// Removes the areas that start in `start..end`, which all end in it.
    fn remove(&mut self, memory: &mut Memory, start: u64, end: u64) {
        while let Some((&at, _)) = self.areas.range(start..end).next() {
            let Some(area) = self.areas.remove(&at) else {
                break;
            };
            self.free.vacate(at, area.end);
            self.drop_pages(memory, at, &area);
            if let Backing::File { file, .. } = &area.backing
                && Arc::strong_count(file) <= 1 + memory.cache.holds(file)
            {
                memory.file_ended(file);
            }
        }
        memory.release_unused_tables(self.root, start, end);
    }

    /// Unmaps the pages of `area`, which may be a part of one, that starts at `start`. The next
    /// touch gets what the backing has.
    fn drop_pages(&mut self, memory: &mut Memory, start: u64, area: &Area) {
        let mut stale = Vec::new();
        for (address, mapping) in memory.mapped_pages(self.root, start, area.end) {
            memory.take_mapping(self.root, address);
            memory.release(mapping.frame);
            stale.push(address);
        }
        memory.forget_translations(&stale);
        // Private mappings too: they may have the page of a shared one that went before them.
        if let (Some(first), Some(last)) = (stale.first(), stale.last())
            && let Some((file, first)) = area.file_page(start, *first)
        {
            memory.mappings_ended(file, first..=first + (last - stale[0]) / PAGE_BYTES);
        }
    }

    /// Splits areas at the ends of `start..end` and runs `change` over those in it, up to the
    /// first hole. Returns where it stopped. The caller merges.
    fn change_areas(
        &mut self,
        start: u64,
        end: u64,
        mut change: impl FnMut(&mut Area) -> Result<(), Errno>,
    ) -> Result<u64, Errno> {
        self.split_at(start)?;
        self.split_at(end)?;
        let mut covered = start;
        for (&at, area) in self.areas.range_mut(start..end) {
            if at != covered {
                break;
            }
            change(area)?;
            covered = area.end;
        }
        Ok(covered)
    }

    /// With `whole_stack`, from the start of the stack that `start` is in (PROT_GROWSDOWN).
    pub fn protect(
        &mut self,
        memory: &mut Memory,
        start: u64,
        length: u64,
        protection: Protection,
        whole_stack: bool,
    ) -> Result<(), Errno> {
        if start & PAGE_MASK != 0 {
            return Err(Errno::EINVAL);
        }
        let end = page_up(length)
            .and_then(|length| start.checked_add(length))
            .ok_or(Errno::ENOMEM)?;
        if start == end {
            return Ok(());
        }
        let start = if whole_stack {
            let (at, area) = self.area_at(start).ok_or(Errno::ENOMEM)?;
            if !area.grows_down {
                return Err(Errno::EINVAL);
            }
            at
        } else {
            start
        };
        // Linux changes what is mapped before the first hole, or the first area it may not
        // change, and then fails.
        let mut refused = Ok(());
        let covered = self.change_areas(start, end, |area| {
            if protection.write
                && area.shared
                && let Backing::File { file, .. } = &area.backing
                && file.flags() & O_ACCMODE != O_RDWR
            {
                refused = Err(Errno::EACCES);
                return refused;
            }
            area.protection = protection;
            Ok(())
        });
        let result = match covered {
            Ok(covered) => {
                self.protect_pages(memory, start, covered);
                (covered >= end).then_some(()).ok_or(Errno::ENOMEM)
            }
            Err(errno) => {
                self.protect_pages(memory, start, end);
                Err(errno)
            }
        };
        self.merge(start, end);
        result
    }

    /// Brings the page tables of `start..end` in line with the areas' protection.
    fn protect_pages(&mut self, memory: &mut Memory, start: u64, end: u64) {
        let mut stale = Vec::new();
        let areas = self.areas.range(start..end);
        for (&at, area) in areas {
            let protection = area.protection;
            for (address, old) in memory.mapped_pages(self.root, at, area.end) {
                // Pages that a write has to copy, or mark dirty, get writable by that write.
                let is_own = !area.shared && !memory.is_shared(old.frame);
                let new = Mapping {
                    frame: old.frame,
                    accessible: protection.accessible(),
                    writable: protection.write && (old.writable || is_own),
                    executable: protection.execute,
                };
                if new == old {
                    continue;
                }
                // Its table exists, so this does not fail.
                let _ = memory.set_mapping(self.root, address, new);
                if old.accessible
                    && (!new.accessible
                        || (old.writable && !new.writable)
                        || (old.executable && !new.executable))
                {
                    stale.push(address);
                }
            }
        }
        memory.forget_translations(&stale);
    }

    /// Makes the page at `address` usable for `access`, or says why it cannot be. Called for page
    /// faults and by the kernel's own accesses.
    pub fn touch(
        &mut self,
        memory: &mut Memory,
        address: u64,
        access: Access,
    ) -> Result<Frame, AccessFault> {
        // The page tables ignore the bits above.
        if address >= USER_END {
            return Err(AccessFault::Unmapped);
        }
        let page = address & !PAGE_MASK;
        let mapping = memory.mapping(self.root, page);
        if let Some(mapping) = mapping
            && mapping.accessible
            && match access {
                Access::Read => true,
                Access::Write => mapping.writable,
                Access::Execute => mapping.executable,
            }
        {
            return Ok(mapping.frame);
        }
        if self.area_at(page).is_none() {
            self.grow_stack(page)?;
        }
        let (start, area) = self.area_at(page).ok_or(AccessFault::Unmapped)?;
        if !area.protection.allows(access) {
            return Err(AccessFault::Forbidden);
        }
        let write = access == Access::Write;
        let file_page = area.file_page(start, page);
        let (frame, writable) = match (mapping, file_page) {
            (Some(mapping), file_page) if area.shared || !memory.is_shared(mapping.frame) => {
                if let Some((file, index)) = file_page
                    && area.shared
                    && write
                {
                    memory.mark_dirty(file, index);
                }
                (mapping.frame, write)
            }
            (Some(mapping), file_page) => {
                let copy = memory
                    .allocate_copy(mapping.frame)
                    .ok_or(AccessFault::OutOfMemory)?;
                memory.take_mapping(self.root, page);
                memory.release(mapping.frame);
                memory.forget_translations(&[page]);
                if let Some((file, index)) = file_page {
                    memory.mappings_ended(file, index..=index);
                }
                (copy, true)
            }
            (None, None) => {
                let frame = memory.allocate().ok_or(AccessFault::OutOfMemory)?;
                // Nobody shares it, so a write needs no second fault.
                (frame, area.protection.write)
            }
            (None, Some((file, index))) => {
                let window_start = (page & !(FAULT_AROUND_BYTES - 1)).max(start);
                let window_end = ((page | (FAULT_AROUND_BYTES - 1)) + 1).min(area.end);
                let first = index - (page - window_start) / PAGE_BYTES;
                let window = first..index + (window_end - page) / PAGE_BYTES;
                let cached = memory.file_page(file, index, window.clone())?;
                // Out of the reach of `Memory::reclaim`.
                memory.retain(cached);
                if write && !area.shared {
                    let copy = memory.allocate_copy(cached);
                    memory.release(cached);
                    (copy.ok_or(AccessFault::OutOfMemory)?, true)
                } else {
                    if write {
                        memory.mark_dirty(file, index);
                    } else if memory.reserve_table(self.root, page).is_some() {
                        map_neighbours(memory, self.root, area, page, window_start, window);
                    }
                    (cached, write)
                }
            }
        };
        let new = Mapping {
            frame,
            accessible: true,
            writable,
            executable: area.protection.execute,
        };
        if memory.set_mapping(self.root, page, new).is_none() {
            memory.release(frame);
            return Err(AccessFault::OutOfMemory);
        }
        Ok(frame)
    }

    /// Makes the stack above `page`, if there is one, reach down to it.
    fn grow_stack(&mut self, page: u64) -> Result<(), AccessFault> {
        let Some((&start, area)) = self.areas.range(page..).next() else {
            return Err(AccessFault::Unmapped);
        };
        let has_gap = self
            .areas
            .range(..page)
            .next_back()
            .is_none_or(|(_, below)| {
                !below.protection.accessible() || page - below.end >= STACK_GUARD_GAP
            });
        if !area.grows_down
            || page < LOWEST_ADDRESS
            || area.end - page > self.limits.stack
            || !has_gap
            || self.check_limits(start - page, false).is_err()
        {
            return Err(AccessFault::Unmapped);
        }
        if let Some(area) = self.areas.remove(&start) {
            self.areas.insert(page, area);
            self.free.occupy(page, start);
        }
        Ok(())
    }

    /// `mremap`: the `old_length` bytes at `old` become `new_length`, elsewhere if need be and
    /// `destination` allows. With `keep`, the old range stays mapped, without its pages.
    pub fn remap(
        &mut self,
        memory: &mut Memory,
        old: u64,
        old_length: u64,
        new_length: u64,
        destination: Destination,
        keep: bool,
    ) -> Result<u64, Errno> {
        let old_length = page_up(old_length).ok_or(Errno::EINVAL)?;
        let new_length = page_up(new_length).ok_or(Errno::EINVAL)?;
        if old & PAGE_MASK != 0
            || new_length == 0
            || (keep && (old_length != new_length || destination == Destination::InPlace))
        {
            return Err(Errno::EINVAL);
        }
        let old_end = old.checked_add(old_length).ok_or(Errno::EINVAL)?;
        if let Destination::At(new) = destination {
            let new_end = new
                .checked_add(new_length)
                .filter(|&end| end <= USER_END && new & PAGE_MASK == 0)
                .ok_or(Errno::EINVAL)?;
            if new < old_end && old < new_end {
                return Err(Errno::EINVAL);
            }
            if new < LOWEST_ADDRESS {
                return Err(Errno::EPERM);
            }
        }
        let (start, area) = self.area_at(old).ok_or(Errno::EFAULT)?;
        if old_length == 0 && (!area.shared || destination == Destination::InPlace) {
            return Err(Errno::EINVAL);
        }
        if old_end > area.end {
            return Err(Errno::EFAULT);
        }
        let mut moved = area.advanced(old - start);
        if let Backing::File { offset, .. } = &moved.backing {
            offset.checked_add(new_length).ok_or(Errno::EINVAL)?;
        }
        let is_end = old_end == area.end;
        let is_data = area.is_data();
        let mut old_end = old_end;
        if new_length < old_length {
            self.unmap(memory, old + new_length, old_length - new_length)?;
            old_end = old + new_length;
        }
        let is_moved = matches!(destination, Destination::At(_)) || keep;
        if new_length <= old_length && !is_moved {
            return Ok(old);
        }
        if new_length > old_length {
            self.check_limits(new_length - old_length, is_data)?;
            let new_end = old.checked_add(new_length).filter(|&end| end <= USER_END);
            if let Some(new_end) = new_end
                && !is_moved
                && is_end
                && old_length != 0
                && self.free.is_free(old_end, new_end)
            {
                let mut area = moved.advanced(old_length);
                area.end = new_end;
                area.grows_down = false;
                self.insert(old_end, area);
                return Ok(old);
            }
        }
        let new = match destination {
            Destination::InPlace => return Err(Errno::ENOMEM),
            Destination::Anywhere => self.find_free(new_length).ok_or(Errno::ENOMEM)?,
            Destination::At(new) => {
                self.unmap(memory, new, new_length)?;
                new
            }
        };
        if old_length != 0 {
            self.split_at(old)?;
            self.split_at(old_end)?;
            let pages = memory.mapped_pages(self.root, old, old_end);
            for (address, _) in &pages {
                memory
                    .reserve_table(self.root, address - old + new)
                    .ok_or(Errno::ENOMEM)?;
            }
            let mut stale = Vec::new();
            for (address, mapping) in pages {
                memory.take_mapping(self.root, address);
                // The table is there.
                let _ = memory.set_mapping(self.root, address - old + new, mapping);
                stale.push(address);
            }
            memory.forget_translations(&stale);
            if keep {
                self.merge(old, old_end);
            } else {
                self.areas.remove(&old);
                self.free.vacate(old, old_end);
                memory.release_unused_tables(self.root, old, old_end);
            }
        }
        moved.end = new + new_length;
        self.insert(new, moved);
        Ok(new)
    }

    /// `madvise(MADV_DONTNEED)`: gives the pages back. Errors as Linux's: ENOMEM for a hole, after
    /// doing the rest. `only_anonymous` is for MADV_FREE, which refuses anything else.
    pub fn discard(
        &mut self,
        memory: &mut Memory,
        start: u64,
        end: u64,
        only_anonymous: bool,
    ) -> Result<(), Errno> {
        let (areas, is_filled) = self.areas_in(start, end);
        for (at, area) in areas {
            if only_anonymous && !area.is_private_anonymous() {
                return Err(Errno::EINVAL);
            }
            self.drop_pages(memory, at, &area);
        }
        is_filled.then_some(()).ok_or(Errno::ENOMEM)
    }

    pub fn set_on_fork(&mut self, start: u64, end: u64, on_fork: OnFork) -> Result<(), Errno> {
        let covered = self.change_areas(start, end, |area| {
            if on_fork == OnFork::Zeros && !area.is_private_anonymous() {
                return Err(Errno::EINVAL);
            }
            area.on_fork = on_fork;
            Ok(())
        });
        self.merge(start, end);
        (covered? >= end).then_some(()).ok_or(Errno::ENOMEM)
    }

    /// Whether every page of `start..end` is mapped to something.
    pub fn is_filled(&self, start: u64, end: u64) -> bool {
        self.areas_in(start, end).1
    }

    /// Touches every page of `start..end`, for writing where that is allowed and `write`.
    pub fn populate(
        &mut self,
        memory: &mut Memory,
        start: u64,
        end: u64,
        write: bool,
    ) -> Result<(), AccessFault> {
        let mut page = start;
        while page < end {
            let (_, area) = self.area_at(page).ok_or(AccessFault::Unmapped)?;
            let access = if write && area.protection.write {
                Access::Write
            } else {
                Access::Read
            };
            self.touch(memory, page, access)?;
            page += PAGE_BYTES;
        }
        Ok(())
    }

    /// For `mincore`: whether touching the page costs no I/O. `None` where nothing is mapped.
    pub fn is_resident(&self, memory: &mut Memory, page: u64) -> Option<bool> {
        let (start, area) = self.area_at(page)?;
        if memory.mapping(self.root, page).is_some() {
            return Some(true);
        }
        Some(area.file_page(start, page).is_some_and(|(file, index)| {
            let identity = memory.cache.identity(file);
            memory.cache.page(identity, index).is_some()
        }))
    }

    /// `msync`: writes what shared mappings in `start..end` changed to their files, and with
    /// `wait` from there to the disk.
    pub fn sync(
        &mut self,
        memory: &mut Memory,
        start: u64,
        end: u64,
        wait: bool,
    ) -> Result<(), Errno> {
        let (areas, is_filled) = self.areas_in(start, end);
        for (at, area) in areas {
            let Some((file, first)) = area.file_page(at, at) else {
                continue;
            };
            if !area.shared {
                continue;
            }
            // Read-only until the next write, which marks the page dirty again.
            let mut stale = Vec::new();
            let mut mapped = Vec::new();
            for (address, mapping) in memory.mapped_pages(self.root, at, area.end) {
                mapped.push(first + (address - at) / PAGE_BYTES);
                if mapping.writable {
                    let mapping = Mapping {
                        writable: false,
                        ..mapping
                    };
                    let _ = memory.set_mapping(self.root, address, mapping);
                    stale.push(address);
                }
            }
            memory.forget_translations(&stale);
            let last = first + (area.end - at) / PAGE_BYTES - 1;
            memory.write_back_mapped(file, first..=last, &mapped)?;
            if wait {
                file.object.sync()?;
            }
        }
        is_filled.then_some(()).ok_or(Errno::ENOMEM)
    }

    /// Unmaps the pages of the file from `first` on, private copies too: the file has become
    /// shorter, and touching them is a SIGBUS now.
    pub fn forget_file_pages(&mut self, memory: &mut Memory, identity: FileIdentity, first: u64) {
        let mut gone = Vec::new();
        for (&start, area) in &self.areas {
            if let Backing::File { file, offset } = &area.backing
                && memory.cache.identity(file) == identity
            {
                let skip = first.saturating_mul(PAGE_BYTES).saturating_sub(*offset);
                if skip < area.end - start {
                    gone.push((start + skip, area.advanced(skip)));
                }
            }
        }
        for (start, area) in gone {
            self.drop_pages(memory, start, &area);
        }
    }

    /// A copy for `fork`: private pages become shared until one side writes.
    pub fn duplicate(&self, memory: &mut Memory) -> Option<AddressSpace> {
        let mut copy = AddressSpace {
            root: memory.allocate()?,
            areas: self.areas.clone(),
            free: self.free.clone(),
            break_start: self.break_start,
            break_end: self.break_end,
            arguments: self.arguments.clone(),
            environment: self.environment.clone(),
            limits: self.limits,
        };
        let copied = self.share_pages(memory, copy.root);
        if copied.is_none() {
            copy.destroy(memory);
            return None;
        }
        for (&start, area) in &self.areas {
            if area.on_fork == OnFork::Nothing {
                copy.areas.remove(&start);
                copy.free.vacate(start, area.end);
            }
        }
        Some(copy)
    }

    fn share_pages(&self, memory: &mut Memory, copy_root: Frame) -> Option<()> {
        let mut stale = Vec::new();
        for (&start, area) in &self.areas {
            if area.on_fork != OnFork::Copy {
                continue;
            }
            for (address, mapping) in memory.mapped_pages(self.root, start, area.end) {
                let shared = Mapping {
                    writable: mapping.writable && area.shared,
                    ..mapping
                };
                memory.reserve_table(copy_root, address)?;
                memory.retain(mapping.frame);
                let _ = memory.set_mapping(copy_root, address, shared);
                if shared != mapping {
                    let _ = memory.set_mapping(self.root, address, shared);
                    stale.push(address);
                }
            }
        }
        memory.forget_translations(&stale);
        Some(())
    }

    /// Gives everything back. The vCPU must be on another address space before it runs again.
    pub fn destroy(&mut self, memory: &mut Memory) {
        self.remove(memory, 0, USER_END);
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
        mut visit: impl FnMut(&mut Memory, Frame, usize, core::ops::Range<usize>),
    ) -> Result<(), Errno> {
        let mut done = 0;
        while done < length {
            let at = address.checked_add(done as u64).ok_or(Errno::EFAULT)?;
            let frame = self.touch(memory, at, access).map_err(|_| Errno::EFAULT)?;
            let offset = (at & PAGE_MASK) as usize;
            let piece = (PAGE_BYTES as usize - offset).min(length - done);
            visit(memory, frame, offset, done..done + piece);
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
        self.for_each_piece(
            memory,
            address,
            length,
            Access::Read,
            |memory, frame, offset, bytes| {
                let page = &memory.page(frame)[offset..offset + bytes.len()];
                buffer[bytes].copy_from_slice(page);
            },
        )
    }

    pub fn write(&mut self, memory: &mut Memory, address: u64, bytes: &[u8]) -> Result<(), Errno> {
        let length = bytes.len();
        self.for_each_piece(
            memory,
            address,
            length,
            Access::Write,
            |memory, frame, offset, piece| {
                let page = &mut memory.page_mut(frame)[offset..offset + piece.len()];
                page.copy_from_slice(&bytes[piece]);
            },
        )
    }
}

/// Maps the pages of `area` around `page` that are in the page cache and not mapped yet, for
/// reading. `window` is the file's pages from the address `window_start` on.
fn map_neighbours(
    memory: &mut Memory,
    root: Frame,
    area: &Area,
    page: u64,
    window_start: u64,
    window: core::ops::Range<u64>,
) {
    let Backing::File { file, .. } = &area.backing else {
        return;
    };
    let identity = memory.cache.identity(file);
    for index in window.clone() {
        let address = window_start + (index - window.start) * PAGE_BYTES;
        if address != page
            && memory.mapping(root, address).is_none()
            && let Some(frame) = memory.cache.page(identity, index)
        {
            memory.retain(frame);
            let mapping = Mapping {
                frame,
                accessible: true,
                writable: false,
                executable: area.protection.execute,
            };
            // In the table of `page`, which exists: the window is smaller and aligned.
            let _ = memory.set_mapping(root, address, mapping);
        }
    }
}
