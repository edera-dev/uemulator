//! A disk the firmware addresses in whole blocks (`EFI_BLOCK_IO_PROTOCOL`) made into the byte
//! addressed `BlockBackend` the guest's virtio-blk device reads and writes. Hardware independent,
//! so the alignment and read-modify-write logic is tested on the host against a fake.

use alloc::alloc::{Layout, alloc_zeroed, dealloc};
use alloc::string::String;
use core::ptr::NonNull;

use uemulator::BlockBackend;
use uemulator::disk_io as io;

/// How much one firmware call moves at most. Bigger transfers are split; the bounce buffer is
/// this size, so it is also the memory each disk costs.
const BOUNCE_BYTES: usize = 256 << 10;

/// What the firmware's block device offers, minus everything this module does not need.
pub trait Blocks: Send {
    /// Bytes per block; a power of two, at least 512 on every real device.
    fn block_size(&self) -> usize;
    fn block_count(&self) -> u64;
    /// Alignment the firmware needs for the buffers it is given (`IoAlign`; 0 or 1 is none).
    fn io_align(&self) -> usize;
    fn read_only(&self) -> bool;
    /// `buffer.len()` is a whole number of blocks.
    fn read_blocks(&mut self, lba: u64, buffer: &mut [u8]) -> Result<(), String>;
    /// `data.len()` is a whole number of blocks.
    fn write_blocks(&mut self, lba: u64, data: &[u8]) -> Result<(), String>;
    fn flush(&mut self) -> Result<(), String>;
}

/// Zeroed memory at an alignment `Vec` cannot promise.
struct AlignedBuffer {
    pointer: NonNull<u8>,
    layout: Layout,
}

// Owned memory, only touched through `&mut self`.
unsafe impl Send for AlignedBuffer {}

impl AlignedBuffer {
    fn new(len: usize, align: usize) -> Option<AlignedBuffer> {
        let layout = Layout::from_size_align(len, align.max(1)).ok()?;
        let pointer = NonNull::new(unsafe { alloc_zeroed(layout) })?;
        Some(AlignedBuffer { pointer, layout })
    }

    fn bytes(&mut self) -> &mut [u8] {
        unsafe { core::slice::from_raw_parts_mut(self.pointer.as_ptr(), self.layout.size()) }
    }
}

impl Drop for AlignedBuffer {
    fn drop(&mut self) {
        unsafe { dealloc(self.pointer.as_ptr(), self.layout) };
    }
}

pub struct BlockDisk<B: Blocks> {
    blocks: B,
    block_size: u64,
    len: u64,
    bounce: AlignedBuffer,
}

impl<B: Blocks> BlockDisk<B> {
    pub fn new(blocks: B) -> Result<BlockDisk<B>, String> {
        let block_size = blocks.block_size();
        if !block_size.is_power_of_two() || block_size > BOUNCE_BYTES {
            return Err(alloc::format!("unusable block size {block_size}"));
        }
        let len = blocks
            .block_count()
            .checked_mul(block_size as u64)
            .ok_or_else(|| String::from("disk size overflows"))?;
        let bounce = AlignedBuffer::new(BOUNCE_BYTES, blocks.io_align())
            .ok_or_else(|| String::from("no memory for the disk's bounce buffer"))?;
        Ok(BlockDisk {
            blocks,
            block_size: block_size as u64,
            len,
            bounce,
        })
    }

    fn check_range(&self, offset: u64, len: usize) -> io::Result<()> {
        match offset.checked_add(len as u64) {
            Some(end) if end <= self.len => Ok(()),
            _ => Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                alloc::format!("{len} bytes at {offset:#x} are past the end of the disk"),
            )),
        }
    }

    /// The span of whole blocks the next piece of a transfer at `offset` touches, at most
    /// `remaining` bytes of it and never more than the bounce buffer: (first block, blocks,
    /// offset of `offset` within the first block, bytes of the transfer in the span).
    fn span(&self, offset: u64, remaining: usize) -> (u64, usize, usize, usize) {
        let lba = offset / self.block_size;
        let within = (offset % self.block_size) as usize;
        let bounce_blocks = BOUNCE_BYTES / self.block_size as usize;
        let wanted_blocks = (within + remaining).div_ceil(self.block_size as usize);
        let blocks = wanted_blocks.min(bounce_blocks);
        let bytes = (blocks * self.block_size as usize - within).min(remaining);
        (lba, blocks, within, bytes)
    }
}

fn device_error(message: String) -> io::Error {
    io::Error::other(message)
}

impl<B: Blocks> BlockBackend for BlockDisk<B> {
    fn len(&self) -> u64 {
        self.len
    }

    fn read_at(&mut self, mut offset: u64, mut buf: &mut [u8]) -> io::Result<()> {
        self.check_range(offset, buf.len())?;
        while !buf.is_empty() {
            let (lba, blocks, within, bytes) = self.span(offset, buf.len());
            let span = blocks * self.block_size as usize;
            let bounce = &mut self.bounce.bytes()[..span];
            self.blocks.read_blocks(lba, bounce).map_err(device_error)?;
            let (now, rest) = buf.split_at_mut(bytes);
            now.copy_from_slice(&bounce[within..within + bytes]);
            buf = rest;
            offset += bytes as u64;
        }
        Ok(())
    }

    fn write_at(&mut self, mut offset: u64, mut data: &[u8]) -> io::Result<()> {
        self.check_range(offset, data.len())?;
        if self.blocks.read_only() {
            return Err(io::Error::other("the disk is read-only"));
        }
        while !data.is_empty() {
            let (lba, blocks, within, bytes) = self.span(offset, data.len());
            let block_size = self.block_size as usize;
            let span = blocks * block_size;
            let bounce = &mut self.bounce.bytes()[..span];
            // A partial first or last block keeps the bytes around the write: read it first.
            if within != 0 {
                self.blocks
                    .read_blocks(lba, &mut bounce[..block_size])
                    .map_err(device_error)?;
            }
            let end = within + bytes;
            if !end.is_multiple_of(block_size) && (within == 0 || blocks > 1) {
                let last = span - block_size;
                self.blocks
                    .read_blocks(lba + blocks as u64 - 1, &mut bounce[last..])
                    .map_err(device_error)?;
            }
            bounce[within..end].copy_from_slice(&data[..bytes]);
            self.blocks
                .write_blocks(lba, bounce)
                .map_err(device_error)?;
            data = &data[bytes..];
            offset += bytes as u64;
        }
        Ok(())
    }

    fn flush(&mut self) -> io::Result<()> {
        self.blocks.flush().map_err(device_error)
    }

    fn read_only(&self) -> bool {
        self.blocks.read_only()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec;
    use alloc::vec::Vec;

    const SECTOR: usize = 512;
    const ALIGN: usize = 64;
    /// Room for transfers bigger than the bounce buffer at any block size.
    const DISK_BYTES: usize = 1 << 20;

    /// A disk in memory that checks the contract the firmware imposes: whole blocks, aligned
    /// buffers, inside the device.
    struct FakeBlocks {
        block_size: usize,
        data: Vec<u8>,
        read_only: bool,
        calls: usize,
    }

    impl FakeBlocks {
        fn new(block_size: usize, blocks: usize) -> FakeBlocks {
            let data = (0..block_size * blocks)
                .map(|i| (i * 7 % 251) as u8)
                .collect();
            FakeBlocks {
                block_size,
                data,
                read_only: false,
                calls: 0,
            }
        }

        fn check(&mut self, lba: u64, len: usize, address: usize) -> core::ops::Range<usize> {
            self.calls += 1;
            assert!(
                len.is_multiple_of(self.block_size),
                "{len} is not whole blocks"
            );
            assert!(
                address.is_multiple_of(ALIGN),
                "buffer at {address:#x} is misaligned"
            );
            let start = lba as usize * self.block_size;
            assert!(start + len <= self.data.len(), "past the end");
            start..start + len
        }
    }

    impl Blocks for FakeBlocks {
        fn block_size(&self) -> usize {
            self.block_size
        }
        fn block_count(&self) -> u64 {
            (self.data.len() / self.block_size) as u64
        }
        fn io_align(&self) -> usize {
            ALIGN
        }
        fn read_only(&self) -> bool {
            self.read_only
        }
        fn read_blocks(&mut self, lba: u64, buffer: &mut [u8]) -> Result<(), String> {
            let range = self.check(lba, buffer.len(), buffer.as_ptr() as usize);
            buffer.copy_from_slice(&self.data[range]);
            Ok(())
        }
        fn write_blocks(&mut self, lba: u64, data: &[u8]) -> Result<(), String> {
            let range = self.check(lba, data.len(), data.as_ptr() as usize);
            self.data[range].copy_from_slice(data);
            Ok(())
        }
        fn flush(&mut self) -> Result<(), String> {
            Ok(())
        }
    }

    fn disk(block_size: usize, blocks: usize) -> BlockDisk<FakeBlocks> {
        BlockDisk::new(FakeBlocks::new(block_size, blocks)).unwrap()
    }

    #[test]
    fn the_length_is_every_block() {
        assert_eq!(disk(SECTOR, 10).len(), 5120);
        assert_eq!(disk(4096, 3).len(), 12288);
    }

    #[test]
    fn reads_at_any_offset_and_length_see_the_devices_bytes() {
        for block_size in [SECTOR, 4096] {
            let mut disk = disk(block_size, DISK_BYTES / block_size);
            let expected = disk.blocks.data.clone();
            for (offset, len) in [
                (0, 1),
                (0, block_size),
                (1, block_size),
                (block_size - 1, 2),
                (3, 5 * block_size + 7),
                (block_size, BOUNCE_BYTES + 3 * block_size + 1),
                (expected.len() - 9, 9),
            ] {
                let mut buffer = vec![0; len];
                disk.read_at(offset as u64, &mut buffer).unwrap();
                assert_eq!(
                    buffer,
                    expected[offset..offset + len],
                    "{block_size} {offset} {len}"
                );
            }
        }
    }

    #[test]
    fn writes_at_any_offset_change_exactly_their_bytes() {
        for block_size in [SECTOR, 4096] {
            let mut disk = disk(block_size, DISK_BYTES / block_size);
            let mut expected = disk.blocks.data.clone();
            for (index, (offset, len)) in [
                (0, 1),
                (block_size - 1, 2),
                (7, block_size),
                (block_size * 3, block_size * 2),
                (5, 3 * block_size),
                (block_size + 11, BOUNCE_BYTES + 2 * block_size + 3),
                (expected.len() - 3, 3),
            ]
            .into_iter()
            .enumerate()
            {
                let data: Vec<u8> = (0..len).map(|i| (i + index * 31) as u8 ^ 0xa5).collect();
                disk.write_at(offset as u64, &data).unwrap();
                expected[offset..offset + len].copy_from_slice(&data);
                assert_eq!(disk.blocks.data, expected, "{block_size} {offset} {len}");
            }
        }
    }

    #[test]
    fn a_write_inside_one_block_keeps_the_bytes_on_both_sides() {
        let mut disk = disk(SECTOR, 4);
        let before = disk.blocks.data.clone();
        disk.write_at(SECTOR as u64 + 100, &[1, 2, 3]).unwrap();
        assert_eq!(disk.blocks.data[SECTOR + 100..SECTOR + 103], [1, 2, 3]);
        assert_eq!(disk.blocks.data[..SECTOR + 100], before[..SECTOR + 100]);
        assert_eq!(disk.blocks.data[SECTOR + 103..], before[SECTOR + 103..]);
    }

    #[test]
    fn aligned_whole_block_writes_read_nothing_first() {
        let mut disk = disk(SECTOR, 8);
        disk.write_at(SECTOR as u64, &[9; 2 * SECTOR]).unwrap();
        assert_eq!(disk.blocks.calls, 1);
    }

    #[test]
    fn transfers_past_the_end_fail_without_touching_the_device() {
        let mut disk = disk(SECTOR, 2);
        let mut buffer = [0; 2];
        assert!(disk.read_at(2 * SECTOR as u64 - 1, &mut buffer).is_err());
        assert!(disk.write_at(u64::MAX, &[1]).is_err());
        assert_eq!(disk.blocks.calls, 0);
    }

    #[test]
    fn a_read_only_device_refuses_writes_and_says_so() {
        let mut blocks = FakeBlocks::new(SECTOR, 2);
        blocks.read_only = true;
        let mut disk = BlockDisk::new(blocks).unwrap();
        assert!(disk.read_only());
        assert!(disk.write_at(0, &[1]).is_err());
        assert_eq!(disk.blocks.calls, 0);
    }

    #[test]
    fn odd_block_sizes_are_refused() {
        assert!(BlockDisk::new(FakeBlocks::new(520, 2)).is_err());
    }
}
