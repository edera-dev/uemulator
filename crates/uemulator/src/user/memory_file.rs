//! Files that exist only here: `memfd_create`, and what shared anonymous mappings map.

use alloc::collections::BTreeMap;

use super::errno::Errno;
use super::file::FileObject;
use super::host::{FileKind, Metadata};
use super::memory::PAGE_BYTES;
#[cfg(freestanding)]
use crate::prelude::*;
use crate::sync::Mutex;

pub(crate) const SEAL_SEAL: u32 = 1 << 0;
pub(crate) const SEAL_SHRINK: u32 = 1 << 1;
pub(crate) const SEAL_GROW: u32 = 1 << 2;
pub(crate) const SEAL_WRITE: u32 = 1 << 3;
/// Not the newer ones: F_SEAL_FUTURE_WRITE, which lets existing mappings go on writing, and
/// F_SEAL_EXEC.
const ALL_SEALS: u32 = SEAL_SEAL | SEAL_SHRINK | SEAL_GROW | SEAL_WRITE;

const SECTORS_PER_PAGE: u64 = PAGE_BYTES / 512;
/// The device of Linux's internal tmpfs mount.
const MEMORY_DEVICE: u64 = 1;
/// Clear of the inode numbers a host's file on such a device could have.
const FIRST_INODE: u64 = 1 << 48;
const MAX_SIZE: u64 = i64::MAX as u64;

pub(crate) struct MemoryFile {
    state: Mutex<State>,
    inode: u64,
    /// The most pages it may hold: programs choose what they write.
    capacity: usize,
}

struct State {
    size: u64,
    /// By offset in pages; missing ones read as zeros.
    pages: BTreeMap<u64, Box<[u8]>>,
    seals: u32,
}

impl MemoryFile {
    /// `number` tells it from the others. Unless it `can_be_sealed`, it is sealed against that.
    pub fn new(number: u64, size: u64, capacity: usize, can_be_sealed: bool) -> Self {
        MemoryFile {
            state: Mutex::new(State {
                size,
                pages: BTreeMap::new(),
                seals: if can_be_sealed { 0 } else { SEAL_SEAL },
            }),
            inode: FIRST_INODE + number,
            capacity,
        }
    }
}

/// Splits `length` bytes at `offset` by page: the page, where in it, and which of the bytes.
fn pieces(
    offset: u64,
    length: usize,
) -> impl Iterator<Item = (u64, usize, core::ops::Range<usize>)> {
    let mut done = 0;
    core::iter::from_fn(move || {
        let at = offset + done as u64;
        let within = (at % PAGE_BYTES) as usize;
        let count = (PAGE_BYTES as usize - within).min(length - done);
        let piece = (at / PAGE_BYTES, within, done..done + count);
        done += count;
        (count > 0).then_some(piece)
    })
}

impl FileObject for MemoryFile {
    fn read_at(&self, buffer: &mut [u8], offset: u64) -> Result<usize, Errno> {
        let state = self.state.lock().unwrap();
        let length = state.size.saturating_sub(offset).min(buffer.len() as u64) as usize;
        for (index, within, bytes) in pieces(offset, length) {
            let target = &mut buffer[bytes];
            match state.pages.get(&index) {
                Some(page) => target.copy_from_slice(&page[within..within + target.len()]),
                None => target.fill(0),
            }
        }
        Ok(length)
    }

    fn write_at(&self, bytes: &[u8], offset: u64) -> Result<usize, Errno> {
        let mut state = self.state.lock().unwrap();
        if bytes.is_empty() {
            return Ok(0);
        }
        if state.seals & SEAL_WRITE != 0 {
            return Err(Errno::EPERM);
        }
        let end = offset
            .checked_add(bytes.len() as u64)
            .filter(|&end| end <= MAX_SIZE)
            .ok_or(Errno::EFBIG)?;
        if end > state.size && state.seals & SEAL_GROW != 0 {
            return Err(Errno::EPERM);
        }
        let mut written = 0;
        for (index, within, range) in pieces(offset, bytes.len()) {
            if !state.pages.contains_key(&index) {
                if state.pages.len() >= self.capacity {
                    break;
                }
                let page = vec![0; PAGE_BYTES as usize].into_boxed_slice();
                state.pages.insert(index, page);
            }
            if let Some(page) = state.pages.get_mut(&index) {
                page[within..within + range.len()].copy_from_slice(&bytes[range.clone()]);
            }
            written = range.end;
        }
        if written == 0 {
            return Err(Errno::ENOSPC);
        }
        state.size = state.size.max(offset + written as u64);
        Ok(written)
    }

    fn is_seekable(&self) -> bool {
        true
    }

    fn metadata(&self) -> Result<Metadata, Errno> {
        let state = self.state.lock().unwrap();
        Ok(Metadata {
            kind: FileKind::Regular,
            permissions: 0o777,
            device: MEMORY_DEVICE,
            inode: self.inode,
            size: state.size,
            blocks: state.pages.len() as u64 * SECTORS_PER_PAGE,
            ..Default::default()
        })
    }

    fn set_size(&self, size: u64) -> Result<(), Errno> {
        let mut state = self.state.lock().unwrap();
        if size > MAX_SIZE {
            return Err(Errno::EINVAL);
        }
        let sealed = match size.cmp(&state.size) {
            core::cmp::Ordering::Less => SEAL_SHRINK,
            core::cmp::Ordering::Equal => 0,
            core::cmp::Ordering::Greater => SEAL_GROW,
        };
        if state.seals & sealed != 0 {
            return Err(Errno::EPERM);
        }
        state.pages.split_off(&size.div_ceil(PAGE_BYTES));
        if let Some(last) = state.pages.get_mut(&(size / PAGE_BYTES)) {
            last[(size % PAGE_BYTES) as usize..].fill(0);
        }
        state.size = size;
        Ok(())
    }

    fn sync(&self) -> Result<(), Errno> {
        Ok(())
    }

    fn seals(&self) -> Result<u32, Errno> {
        Ok(self.state.lock().unwrap().seals)
    }

    fn add_seals(&self, seals: u32) -> Result<(), Errno> {
        let mut state = self.state.lock().unwrap();
        if seals & !ALL_SEALS != 0 {
            return Err(Errno::EINVAL);
        }
        if state.seals & SEAL_SEAL != 0 {
            return Err(Errno::EPERM);
        }
        state.seals |= seals;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn holes_read_as_zeros_and_a_shorter_file_forgets_its_end() {
        let file = MemoryFile::new(1, 0, 8, true);
        assert_eq!(file.write_at(b"abc", PAGE_BYTES + 4094), Ok(3));
        assert_eq!(file.metadata().unwrap().size, 2 * PAGE_BYTES + 1);
        let mut bytes = [1; 6];
        assert_eq!(file.read_at(&mut bytes, 2 * PAGE_BYTES - 4), Ok(5));
        assert_eq!(&bytes, b"\0\0abc\x01");
        file.set_size(2 * PAGE_BYTES - 1).unwrap();
        file.set_size(3 * PAGE_BYTES).unwrap();
        assert_eq!(file.read_at(&mut bytes, 2 * PAGE_BYTES - 3), Ok(6));
        assert_eq!(&bytes, b"\0a\0\0\0\0");
        assert_eq!(file.read_at(&mut bytes, 3 * PAGE_BYTES), Ok(0));
    }

    #[test]
    fn it_holds_no_more_than_its_capacity() {
        let file = MemoryFile::new(1, 0, 2, true);
        assert_eq!(file.write_at(&[7; 10000], 0), Ok(8192));
        assert_eq!(file.write_at(&[7; 1], 8192), Err(Errno::ENOSPC));
        assert_eq!(file.write_at(&[7; 1], u64::MAX), Err(Errno::EFBIG));
    }

    #[test]
    fn seals_hold() {
        let file = MemoryFile::new(1, 10, 2, true);
        file.add_seals(SEAL_SHRINK | SEAL_GROW).unwrap();
        assert_eq!(file.set_size(9), Err(Errno::EPERM));
        assert_eq!(file.write_at(&[1; 11], 0), Err(Errno::EPERM));
        assert_eq!(file.write_at(&[1; 10], 0), Ok(10));
        file.add_seals(SEAL_WRITE | SEAL_SEAL).unwrap();
        assert_eq!(file.write_at(&[1; 10], 0), Err(Errno::EPERM));
        assert_eq!(file.add_seals(SEAL_GROW), Err(Errno::EPERM));
        let unsealable = MemoryFile::new(2, 10, 2, false);
        assert_eq!(unsealable.add_seals(SEAL_GROW), Err(Errno::EPERM));
    }
}
