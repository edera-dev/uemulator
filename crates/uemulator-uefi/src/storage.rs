//! The guest's disks, from what the firmware offers: image files on the filesystem the
//! application was loaded from, and whole disks through `EFI_BLOCK_IO_PROTOCOL`.
//!
//! Firmware protocols may only be called from the processor that runs boot services, and none of
//! them is reentrant. The vCPU runs on that processor and the device code calls these from it,
//! which is what makes the `Send` impls below sound; a vCPU on another processor must not reach
//! them (`docs/plans/36-arm64-metal.md`, M2).

use alloc::boxed::Box;
use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec::Vec;

use uefi::boot::{self, ScopedProtocol};
use uefi::proto::device_path::DevicePath;
use uefi::proto::device_path::text::{AllowShortcuts, DisplayOnly};
use uefi::proto::loaded_image::LoadedImage;
use uefi::proto::media::block::BlockIO;
use uefi::proto::media::file::{File, FileAttribute, FileInfo, FileMode, RegularFile};
use uefi::{CString16, Handle};
use uemulator::disk_io as io;
use uemulator::{Disk, ImageStorage, RawImage, Udisk};

use crate::blocks::{BlockDisk, Blocks};
use crate::config::DiskSource;

const MIB: u64 = 1 << 20;
/// Bytes of the end-of-path node every device path finishes with.
const END_NODE_BYTES: usize = 4;
const UDISK_EXTENSION: &str = ".udisk";

/// A whole disk the firmware sees (no partition, media present).
pub struct WholeDisk {
    handle: Handle,
    pub description: String,
    pub bytes: u64,
    pub read_only: bool,
    /// The application was loaded from a partition on it: giving it to the guest would have the
    /// firmware and the guest write the same filesystem.
    pub holds_boot_filesystem: bool,
}

/// Every whole disk, in the firmware's handle order, which is what `disk=blockio:N` counts in.
pub fn whole_disks() -> Vec<WholeDisk> {
    let boot_path = boot_device_path();
    let Ok(handles) = boot::find_handles::<BlockIO>() else {
        return Vec::new();
    };
    let mut disks = Vec::new();
    for handle in handles {
        // Not exclusive: listing must not disconnect the drivers above a disk nobody chose.
        let Ok(io) = (unsafe {
            boot::open_protocol::<BlockIO>(
                boot::OpenProtocolParams {
                    handle,
                    agent: boot::image_handle(),
                    controller: None,
                },
                boot::OpenProtocolAttributes::GetProtocol,
            )
        }) else {
            continue;
        };
        let media = io.media();
        if media.is_logical_partition() || !media.is_media_present() {
            continue;
        }
        let bytes = (media.last_block() + 1) * media.block_size() as u64;
        let path = device_path_bytes(handle);
        let holds_boot_filesystem = match (&path, &boot_path) {
            (Some(disk), Some(boot)) => {
                let prefix = &disk[..disk.len().saturating_sub(END_NODE_BYTES)];
                boot.starts_with(prefix)
            }
            _ => false,
        };
        disks.push(WholeDisk {
            handle,
            description: device_path_text(handle).unwrap_or_else(|| "?".to_string()),
            bytes,
            read_only: media.is_read_only(),
            holds_boot_filesystem,
        });
    }
    disks
}

/// One line per whole disk, for the console at startup.
pub fn describe(disks: &[WholeDisk]) -> String {
    let mut text = String::new();
    for (index, disk) in disks.iter().enumerate() {
        text.push_str(&format!(
            "uemulator: blockio:{index}: {} MiB{}{} {}\n",
            disk.bytes / MIB,
            if disk.read_only { ", read-only" } else { "" },
            if disk.holds_boot_filesystem {
                ", holds this application"
            } else {
                ""
            },
            disk.description
        ));
    }
    text
}

fn boot_device_path() -> Option<Vec<u8>> {
    let image = boot::open_protocol_exclusive::<LoadedImage>(boot::image_handle()).ok()?;
    device_path_bytes(image.device()?)
}

/// Only looks: an exclusive open of a disk's device path would have the firmware disconnect
/// every driver on that disk, which for the boot disk takes down the filesystem this
/// application is reading.
fn device_path(handle: Handle) -> Option<ScopedProtocol<DevicePath>> {
    unsafe {
        boot::open_protocol::<DevicePath>(
            boot::OpenProtocolParams {
                handle,
                agent: boot::image_handle(),
                controller: None,
            },
            boot::OpenProtocolAttributes::GetProtocol,
        )
    }
    .ok()
}

fn device_path_bytes(handle: Handle) -> Option<Vec<u8>> {
    Some(device_path(handle)?.as_bytes().to_vec())
}

fn device_path_text(handle: Handle) -> Option<String> {
    let path = device_path(handle)?;
    let text = path
        .to_string16(DisplayOnly(true), AllowShortcuts(true))
        .ok()?;
    Some(String::from(&text))
}

/// The guest disk `source` names. `disks` is `whole_disks()`; `root` is the boot filesystem.
pub fn open(
    source: &DiskSource,
    disks: &[WholeDisk],
    root: &mut uefi::proto::media::file::Directory,
) -> Result<Disk, String> {
    match source {
        DiskSource::BlockIo(index) => {
            let disk = disks
                .get(*index)
                .ok_or_else(|| format!("no disk blockio:{index}"))?;
            if disk.holds_boot_filesystem {
                return Err(format!(
                    "blockio:{index} holds the filesystem this application runs from"
                ));
            }
            // Exclusive: the firmware disconnects its partition and filesystem drivers from the
            // disk, so it does not cache what the guest is about to change underneath it.
            let io = boot::open_protocol_exclusive::<BlockIO>(disk.handle)
                .map_err(|e| format!("blockio:{index}: {e}"))?;
            let blocks = FirmwareBlocks::new(io);
            Ok(Disk::from_backend(BlockDisk::new(blocks)?))
        }
        DiskSource::File(path) => {
            let storage = FileStorage::open(root, path)?;
            if path.to_ascii_lowercase().ends_with(UDISK_EXTENSION) {
                // An overlay names its base by a path relative to itself, which this filesystem
                // could resolve; not done yet, so `Udisk::open` refuses one.
                let image = Udisk::open(storage, None).map_err(|e| format!("{path}: {e}"))?;
                Ok(Disk::from_backend(image))
            } else {
                Ok(Disk::from_backend(RawImage::new(storage)))
            }
        }
    }
}

struct FirmwareBlocks {
    io: ScopedProtocol<BlockIO>,
    media_id: u32,
}

// See the module comment: only the boot-services processor calls into it.
unsafe impl Send for FirmwareBlocks {}

impl FirmwareBlocks {
    fn new(io: ScopedProtocol<BlockIO>) -> FirmwareBlocks {
        let media_id = io.media().media_id();
        FirmwareBlocks { io, media_id }
    }
}

impl Blocks for FirmwareBlocks {
    fn block_size(&self) -> usize {
        self.io.media().block_size() as usize
    }

    fn block_count(&self) -> u64 {
        self.io.media().last_block() + 1
    }

    fn io_align(&self) -> usize {
        self.io.media().io_align() as usize
    }

    fn read_only(&self) -> bool {
        self.io.media().is_read_only()
    }

    fn read_blocks(&mut self, lba: u64, buffer: &mut [u8]) -> Result<(), String> {
        self.io
            .read_blocks(self.media_id, lba, buffer)
            .map_err(|e| format!("read at block {lba}: {e}"))
    }

    fn write_blocks(&mut self, lba: u64, data: &[u8]) -> Result<(), String> {
        self.io
            .write_blocks(self.media_id, lba, data)
            .map_err(|e| format!("write at block {lba}: {e}"))
    }

    fn flush(&mut self) -> Result<(), String> {
        self.io.flush_blocks().map_err(|e| format!("flush: {e}"))
    }
}

/// An image file, read and written in place.
struct FileStorage {
    file: RegularFile,
    len: u64,
    read_only: bool,
}

// See the module comment.
unsafe impl Send for FileStorage {}

impl FileStorage {
    fn open(
        root: &mut uefi::proto::media::file::Directory,
        path: &str,
    ) -> Result<FileStorage, String> {
        let name = CString16::try_from(path).map_err(|_| format!("bad path {path:?}"))?;
        let (handle, read_only) =
            match root.open(&name, FileMode::ReadWrite, FileAttribute::empty()) {
                Ok(handle) => (handle, false),
                Err(_) => (
                    root.open(&name, FileMode::Read, FileAttribute::empty())
                        .map_err(|e| format!("cannot open {path}: {e}"))?,
                    true,
                ),
            };
        let mut file = handle
            .into_regular_file()
            .ok_or_else(|| format!("{path} is a directory"))?;
        let info: Box<FileInfo> = file.get_boxed_info().map_err(|e| format!("{path}: {e}"))?;
        let len = info.file_size();
        Ok(FileStorage {
            file,
            len,
            read_only: read_only || info.attribute().contains(FileAttribute::READ_ONLY),
        })
    }
}

fn file_error(what: &str, offset: u64, error: impl core::fmt::Display) -> io::Error {
    io::Error::other(format!("{what} at {offset:#x}: {error}"))
}

impl ImageStorage for FileStorage {
    fn len(&self) -> u64 {
        self.len
    }

    fn read_at(&mut self, offset: u64, buf: &mut [u8]) -> io::Result<()> {
        if offset
            .checked_add(buf.len() as u64)
            .is_none_or(|end| end > self.len)
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "read past the end",
            ));
        }
        self.file
            .set_position(offset)
            .map_err(|e| file_error("seek", offset, e))?;
        let mut done = 0;
        while done < buf.len() {
            let read = self
                .file
                .read(&mut buf[done..])
                .map_err(|e| file_error("read", offset, e))?;
            if read == 0 {
                return Err(file_error("read", offset, "unexpected end of file"));
            }
            done += read;
        }
        Ok(())
    }

    fn write_at(&mut self, offset: u64, data: &[u8]) -> io::Result<()> {
        if self.read_only {
            return Err(io::Error::other("the image file is read-only"));
        }
        self.file
            .set_position(offset)
            .map_err(|e| file_error("seek", offset, e))?;
        self.file
            .write(data)
            .map_err(|e| file_error("write", offset, e.status()))?;
        self.len = self.len.max(offset + data.len() as u64);
        Ok(())
    }

    fn flush(&mut self) -> io::Result<()> {
        self.file
            .flush()
            .map_err(|e| io::Error::other(format!("flush: {e}")))
    }

    fn read_only(&self) -> bool {
        self.read_only
    }
}
