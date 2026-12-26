//! The pages of files that are mapped, or were: every mapping of a file, in any process, uses the
//! same physical pages until it writes to a private one. The JIT keys its blocks by physical
//! address, so the processes that run a library share its code as well.
//!
//! The host's file stays the truth. Pages written through a shared mapping are dirty until they
//! are written back: before something reads the file (`before_file_read`), at `msync` and `fsync`,
//! and when the last mapping of the page goes.

use alloc::collections::BTreeMap;
use core::ops::{Range, RangeInclusive};

use super::address_space::AccessFault;
use super::errno::Errno;
use super::file::{O_APPEND, OpenFile};
use super::host::FileKind;
use super::memory::{Frame, Memory, PAGE_BYTES};
#[cfg(freestanding)]
use crate::prelude::*;
use crate::sync::Arc;

/// Which file an `OpenFile` leads to.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum FileIdentity {
    Host {
        device: u64,
        inode: u64,
    },
    /// The host has no name for it, or it exists only here: every `OpenFile` is its own file.
    Unique(u64),
}

/// What changes when somebody else writes to a file.
#[derive(Clone, Copy, PartialEq, Eq)]
struct Version {
    size: u64,
    modified_ns: i64,
    changed_ns: i64,
}

#[derive(Clone, Copy)]
struct CachedPage {
    /// One reference to it is the cache's; the others are mappings.
    frame: Frame,
    /// Written, or mapped writable, since it was last written back.
    dirty: bool,
}

struct CachedFile {
    /// By offset in pages.
    pages: BTreeMap<u64, CachedPage>,
    version: Option<Version>,
    dirty_pages: usize,
    /// To write back with: whoever does may have the file open only for reading. `None` without
    /// dirty pages, so that the cache keeps no file open.
    writer: Option<Arc<OpenFile>>,
}

#[derive(Default)]
pub(crate) struct PageCache {
    files: BTreeMap<FileIdentity, CachedFile>,
    /// Files with dirty pages: reads look no further while there are none.
    dirty_files: usize,
    next_unique: u64,
    /// For reading several pages at once, kept to not clear it each time.
    buffer: Vec<u8>,
}

impl CachedFile {
    fn clean(&mut self, index: u64) {
        if let Some(page) = self.pages.get_mut(&index)
            && page.dirty
        {
            page.dirty = false;
            self.dirty_pages -= 1;
        }
    }

    fn remove(&mut self, index: u64) -> Option<Frame> {
        self.clean(index);
        self.pages.remove(&index).map(|page| page.frame)
    }
}

impl PageCache {
    pub fn identity(&mut self, file: &OpenFile) -> FileIdentity {
        if let Some(identity) = file.identity() {
            return identity;
        }
        let identity = match file.object.metadata() {
            Ok(metadata)
                if metadata.inode != 0
                    && matches!(metadata.kind, FileKind::Regular | FileKind::BlockDevice) =>
            {
                FileIdentity::Host {
                    device: metadata.device,
                    inode: metadata.inode,
                }
            }
            _ => self.new_unique(),
        };
        file.set_identity(identity);
        identity
    }

    pub fn new_unique(&mut self) -> FileIdentity {
        self.next_unique += 1;
        FileIdentity::Unique(self.next_unique)
    }

    pub fn page(&self, identity: FileIdentity, index: u64) -> Option<Frame> {
        Some(self.files.get(&identity)?.pages.get(&index)?.frame)
    }

    /// Whether a shared mapping may be writing to the file.
    pub fn has_writable_mapping(&mut self, file: &OpenFile) -> bool {
        let identity = self.identity(file);
        self.files
            .get(&identity)
            .is_some_and(|cached| cached.dirty_pages > 0)
    }

    fn file(&mut self, identity: FileIdentity, file: &OpenFile) -> &mut CachedFile {
        self.files.entry(identity).or_insert_with(|| CachedFile {
            pages: BTreeMap::new(),
            version: version(file),
            dirty_pages: 0,
            writer: None,
        })
    }

    /// Lets go of the writer when nothing is left to write.
    fn settle(&mut self, identity: FileIdentity) {
        if let Some(cached) = self.files.get_mut(&identity)
            && cached.dirty_pages == 0
            && cached.writer.take().is_some()
        {
            self.dirty_files -= 1;
        }
    }

    /// How many references to `file` the cache has itself.
    pub fn holds(&self, file: &Arc<OpenFile>) -> usize {
        file.identity()
            .and_then(|identity| self.files.get(&identity)?.writer.as_ref())
            .is_some_and(|writer| Arc::ptr_eq(writer, file)) as usize
    }
}

fn version(file: &OpenFile) -> Option<Version> {
    file.object.metadata().ok().map(|metadata| Version {
        size: metadata.size,
        modified_ns: metadata.modified_ns,
        changed_ns: metadata.changed_ns,
    })
}

/// As much of `buffer` as the file has from `offset` on.
fn read_up_to(file: &OpenFile, buffer: &mut [u8], offset: u64) -> Result<usize, Errno> {
    let mut filled = 0;
    while filled < buffer.len() {
        match file
            .object
            .read_at(&mut buffer[filled..], offset + filled as u64)?
        {
            0 => break,
            count => filled += count,
        }
    }
    Ok(filled)
}

/// The pages that `length` bytes at `offset` touch; `length` is not 0.
fn pages_of(offset: u64, length: u64) -> RangeInclusive<u64> {
    offset / PAGE_BYTES..=offset.saturating_add(length - 1) / PAGE_BYTES
}

impl Memory {
    /// Called when `file` is mapped: brings its cached pages up to date if the file has changed
    /// behind them.
    pub fn attach_file(&mut self, file: &OpenFile) {
        let identity = self.cache.identity(file);
        let Some(cached) = self.cache.files.get_mut(&identity) else {
            return;
        };
        let now = version(file);
        if core::mem::replace(&mut cached.version, now) == now {
            return;
        }
        let clean: Vec<(u64, Frame)> = cached
            .pages
            .iter()
            .filter(|(_, page)| !page.dirty)
            .map(|(&index, page)| (index, page.frame))
            .collect();
        let mut current = [0; PAGE_BYTES as usize];
        for (index, frame) in clean {
            let is_mapped = self.is_shared(frame);
            let filled = if is_mapped {
                current.fill(0);
                read_up_to(file, &mut current, index * PAGE_BYTES).unwrap_or(0)
            } else {
                0
            };
            if filled == 0 {
                // Nobody uses it, or the file has become shorter.
                if let Some(cached) = self.cache.files.get_mut(&identity) {
                    cached.remove(index);
                }
                self.release(frame);
            } else if self.page(frame) != current {
                self.page_mut(frame).copy_from_slice(&current);
            }
        }
    }

    /// The page at `index` pages into `file`, still the cache's: retain it before allocating.
    /// Missing pages next to it in `window` are read along with it.
    pub fn file_page(
        &mut self,
        file: &OpenFile,
        index: u64,
        window: Range<u64>,
    ) -> Result<Frame, AccessFault> {
        let identity = self.cache.identity(file);
        let cached = self.cache.file(identity, file);
        if let Some(page) = cached.pages.get(&index) {
            return Ok(page.frame);
        }
        let first = cached
            .pages
            .range(window.start..index)
            .next_back()
            .map_or(window.start, |(&before, _)| before + 1);
        let end = cached
            .pages
            .range(index..window.end)
            .next()
            .map_or(window.end, |(&after, _)| after);
        let mut buffer = core::mem::take(&mut self.cache.buffer);
        buffer.resize(((end - first) * PAGE_BYTES) as usize, 0);
        let result = self.read_pages(identity, file, index, first, &mut buffer);
        self.cache.buffer = buffer;
        result
    }

    fn read_pages(
        &mut self,
        identity: FileIdentity,
        file: &OpenFile,
        wanted: u64,
        first: u64,
        buffer: &mut [u8],
    ) -> Result<Frame, AccessFault> {
        const PAGE: usize = PAGE_BYTES as usize;
        let offset = first.checked_mul(PAGE_BYTES).ok_or(AccessFault::Bus)?;
        let filled = read_up_to(file, buffer, offset).map_err(|_| AccessFault::Bus)?;
        let buffer = &mut buffer[..filled.next_multiple_of(PAGE)];
        buffer[filled..].fill(0);
        let count = buffer.len() / PAGE;
        if wanted - first >= count as u64 {
            return Err(AccessFault::Bus);
        }
        // All of them before the first goes into the cache, where running out of memory would
        // throw it out again.
        let mut frames = Vec::new();
        while frames.len() < count
            && let Some(frame) = self.allocate()
        {
            frames.push(frame);
        }
        let mut indices = first..first + count as u64;
        if frames.len() < count {
            indices = wanted..wanted + 1;
            for frame in frames.drain(1.min(frames.len())..).collect::<Vec<_>>() {
                self.release(frame);
            }
        }
        for (index, &frame) in indices.zip(&frames) {
            let start = (index - first) as usize * PAGE;
            self.page_mut(frame)
                .copy_from_slice(&buffer[start..start + PAGE]);
            let page = CachedPage {
                frame,
                dirty: false,
            };
            self.cache.file(identity, file).pages.insert(index, page);
        }
        self.cache
            .page(identity, wanted)
            .ok_or(AccessFault::OutOfMemory)
    }

    /// A shared mapping is about to write to the page.
    pub fn mark_dirty(&mut self, file: &Arc<OpenFile>, index: u64) {
        let identity = self.cache.identity(file);
        if let Some(cached) = self.cache.files.get_mut(&identity)
            && let Some(page) = cached.pages.get_mut(&index)
            && !page.dirty
        {
            page.dirty = true;
            cached.dirty_pages += 1;
            if cached.writer.is_none() {
                cached.writer = Some(file.clone());
                self.cache.dirty_files += 1;
            }
        }
    }

    /// Writes the dirty pages of `indices` to the file. A page stays dirty while it has more than
    /// `read_only(index)` mappings: the others may write to it without a fault.
    fn write_back(
        &mut self,
        identity: FileIdentity,
        indices: RangeInclusive<u64>,
        read_only: impl Fn(u64) -> u32,
        is_wanted: impl Fn(u32) -> bool,
    ) -> Result<(), Errno> {
        let Some(cached) = self.cache.files.get(&identity) else {
            return Ok(());
        };
        let Some(writer) = cached.writer.clone() else {
            return Ok(());
        };
        let dirty: Vec<(u64, Frame)> = cached
            .pages
            .range(indices)
            .filter(|(_, page)| page.dirty && is_wanted(self.references(page.frame) - 1))
            .map(|(&index, page)| (index, page.frame))
            .collect();
        if dirty.is_empty() {
            return Ok(());
        }
        let mut result = Ok(());
        // What a mapping writes behind the end of the file is lost.
        let size = writer.object.metadata()?.size;
        for (index, frame) in dirty {
            let start = index * PAGE_BYTES;
            let length = size.saturating_sub(start).min(PAGE_BYTES) as usize;
            let mut done = 0;
            let mut is_lost = false;
            while done < length {
                let bytes = &self.page(frame)[done..length];
                match writer.object.write_at(bytes, start + done as u64) {
                    Ok(count) if count > 0 => done += count,
                    failed => {
                        result = Err(failed.err().unwrap_or(Errno::EIO));
                        is_lost = true;
                        break;
                    }
                }
            }
            if self.page(frame)[length..].iter().any(|&byte| byte != 0) {
                self.page_mut(frame)[length..].fill(0);
            }
            // Linux drops what a disk did not take. A file that exists only here keeps it.
            let keep = is_lost && matches!(identity, FileIdentity::Unique(_));
            if !keep
                && self.references(frame) - 1 <= read_only(index)
                && let Some(cached) = self.cache.files.get_mut(&identity)
            {
                cached.clean(index);
            }
        }
        self.cache.settle(identity);
        result
    }

    /// For `msync`: the caller has the pages of `indices` mapped, those in `mapped` (sorted) not
    /// writable any more and the others not touched.
    pub fn write_back_mapped(
        &mut self,
        file: &OpenFile,
        indices: RangeInclusive<u64>,
        mapped: &[u64],
    ) -> Result<(), Errno> {
        if self.cache.dirty_files == 0 {
            return Ok(());
        }
        let identity = self.cache.identity(file);
        let read_only = |index| mapped.binary_search(&index).is_ok() as u32;
        self.write_back(identity, indices, read_only, |_| true)
    }

    /// Mappings of these pages have gone. Writes back the pages that have none left.
    pub fn mappings_ended(&mut self, file: &OpenFile, indices: RangeInclusive<u64>) {
        if self.cache.dirty_files != 0 {
            let identity = self.cache.identity(file);
            // As on Linux, `munmap` and `exit` have nobody to tell about an error.
            let _ = self.write_back(identity, indices, |_| 0, |mappings| mappings == 0);
        }
    }

    /// The last mapping and the last descriptor of the file have gone. If nothing else can reach
    /// it, its pages go, dirty or not.
    pub fn file_ended(&mut self, file: &OpenFile) {
        if let Some(identity @ FileIdentity::Unique(_)) = file.identity()
            && let Some(cached) = self.cache.files.remove(&identity)
        {
            self.cache.dirty_files -= cached.writer.is_some() as usize;
            for page in cached.pages.values() {
                self.release(page.frame);
            }
        }
    }

    /// `OpenFile::read`, and the other three below: what programs read and write other than through
    /// mappings goes this way, so that both see one file.
    pub fn read_file(&mut self, file: &OpenFile, buffer: &mut [u8]) -> Result<usize, Errno> {
        self.before_file_read(file, file.position(), buffer.len() as u64);
        file.read(buffer)
    }

    pub fn read_file_at(
        &mut self,
        file: &OpenFile,
        buffer: &mut [u8],
        offset: u64,
    ) -> Result<usize, Errno> {
        self.before_file_read(file, offset, buffer.len() as u64);
        file.read_at(buffer, offset)
    }

    pub fn write_file(&mut self, file: &OpenFile, bytes: &[u8]) -> Result<usize, Errno> {
        let count = file.write(bytes)?;
        let start = file.position().saturating_sub(count as u64);
        self.after_file_write(file, start, &bytes[..count]);
        Ok(count)
    }

    pub fn write_file_at(
        &mut self,
        file: &OpenFile,
        bytes: &[u8],
        offset: u64,
    ) -> Result<usize, Errno> {
        // It is written at the end then (`OpenFile::write_at`).
        let start = if file.flags() & O_APPEND != 0 && file.object.is_seekable() {
            file.object.metadata()?.size
        } else {
            offset
        };
        let count = file.write_at(bytes, offset)?;
        self.after_file_write(file, start, &bytes[..count]);
        Ok(count)
    }

    /// Before anything reads `length` bytes at `offset` of `file` other than through a mapping.
    pub fn before_file_read(&mut self, file: &OpenFile, offset: u64, length: u64) {
        if self.cache.dirty_files != 0 && length != 0 && file.object.is_seekable() {
            let identity = self.cache.identity(file);
            // The reader gets what the file has.
            let _ = self.write_back(identity, pages_of(offset, length), |_| 0, |_| true);
        }
    }

    /// For `fsync`, before the host's.
    pub fn before_file_sync(&mut self, file: &OpenFile) -> Result<(), Errno> {
        if self.cache.dirty_files == 0 {
            return Ok(());
        }
        let identity = self.cache.identity(file);
        self.write_back(identity, 0..=u64::MAX, |_| 0, |_| true)
    }

    /// After `bytes` were written at `offset` of `file` other than through a mapping.
    pub fn after_file_write(&mut self, file: &OpenFile, offset: u64, bytes: &[u8]) {
        if self.cache.files.is_empty() || bytes.is_empty() || !file.object.is_seekable() {
            return;
        }
        let identity = self.cache.identity(file);
        let Some(cached) = self.cache.files.get(&identity) else {
            return;
        };
        let pages: Vec<(u64, Frame)> = cached
            .pages
            .range(pages_of(offset, bytes.len() as u64))
            .map(|(&index, page)| (index * PAGE_BYTES, page.frame))
            .collect();
        for (page_start, frame) in pages {
            let start = page_start.max(offset);
            let end = (page_start + PAGE_BYTES).min(offset + bytes.len() as u64);
            self.page_mut(frame)[(start - page_start) as usize..(end - page_start) as usize]
                .copy_from_slice(&bytes[(start - offset) as usize..(end - offset) as usize]);
        }
    }

    /// The file now has `size` bytes: forgets the pages behind them and clears the rest of the
    /// last one. Returns whether some of the forgotten ones are still mapped.
    pub fn truncate_cached(&mut self, file: &OpenFile, size: u64) -> bool {
        if self.cache.files.is_empty() {
            return false;
        }
        let identity = self.cache.identity(file);
        let Some(cached) = self.cache.files.get_mut(&identity) else {
            return false;
        };
        let gone: Vec<u64> = cached
            .pages
            .range(size.div_ceil(PAGE_BYTES)..)
            .map(|(&index, _)| index)
            .collect();
        let frames: Vec<Frame> = gone
            .into_iter()
            .filter_map(|index| cached.remove(index))
            .collect();
        let tail = (size % PAGE_BYTES) as usize;
        let last = cached.pages.get(&(size / PAGE_BYTES)).copied();
        self.cache.settle(identity);
        if let Some(last) = last {
            self.page_mut(last.frame)[tail..].fill(0);
        }
        let mut still_mapped = false;
        for frame in frames {
            still_mapped |= self.is_shared(frame);
            self.release(frame);
        }
        still_mapped
    }

    /// Everything a mapping wrote goes to its file: the emulator is about to end.
    pub fn write_back_everything(&mut self) {
        let identities: Vec<FileIdentity> = self.cache.files.keys().copied().collect();
        for identity in identities {
            if let FileIdentity::Host { .. } = identity {
                let _ = self.write_back(identity, 0..=u64::MAX, |_| 0, |_| true);
            }
        }
    }

    /// Drops the pages that only the cache holds. Returns whether there were any.
    pub fn reclaim(&mut self) -> bool {
        let mut files = core::mem::take(&mut self.cache.files);
        let mut any = false;
        files.retain(|_, cached| {
            cached.pages.retain(|_, page| {
                let is_unused = !page.dirty && self.references(page.frame) == 1;
                if is_unused {
                    self.release(page.frame);
                    any = true;
                }
                !is_unused
            });
            !cached.pages.is_empty()
        });
        self.cache.files = files;
        any
    }
}
