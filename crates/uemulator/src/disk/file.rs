use std::fs::{File, OpenOptions};
use std::io;
use std::path::Path;

use super::{BlockBackend, Disk, ImageStorage, checked_range};

/// A host file and whether it holds writes no `sync` has made durable.
struct SyncedFile {
    file: File,
    /// True from the start: whoever wrote the file before may not have synced it.
    unsynced: bool,
    /// A sync failed. The host kernel may have dropped the pages it could not write and forgotten
    /// about them, so the next sync can succeed with their data gone (Linux clears the error once
    /// it is reported): no later one says that the data is safe. QEMU's `file-posix.c` does the
    /// same (`page_cache_inconsistent`).
    lost_writes: bool,
    #[cfg(test)]
    syncs: u32,
    /// Makes the next sync fail, once.
    #[cfg(test)]
    fail_next_sync: bool,
}

impl SyncedFile {
    fn new(file: File) -> Self {
        SyncedFile {
            file,
            unsynced: true,
            lost_writes: false,
            #[cfg(test)]
            syncs: 0,
            #[cfg(test)]
            fail_next_sync: false,
        }
    }

    fn write_all_at(&mut self, data: &[u8], offset: u64) -> io::Result<()> {
        // Before the write: one that fails may have stored a part.
        self.unsynced = true;
        write_all_at(&self.file, data, offset)
    }

    /// Guests flush after each of the few writes of a journal commit and again when they
    /// unmount, and `F_FULLFSYNC` empties the drive's whole cache each time, so a flush with
    /// nothing behind it is left out, as QEMU does (`bdrv_co_flush`'s `flushed_gen`).
    fn sync(&mut self) -> io::Result<()> {
        self.check_lost_writes()?;
        if !self.unsynced {
            return Ok(());
        }
        #[cfg(test)]
        {
            self.syncs += 1;
        }
        self.sync_file().inspect_err(|_| self.lost_writes = true)?;
        self.unsynced = false;
        Ok(())
    }

    fn sync_file(&mut self) -> io::Result<()> {
        #[cfg(test)]
        if core::mem::take(&mut self.fail_next_sync) {
            return Err(io::Error::other("injected"));
        }
        self.file.sync_data()
    }

    fn check_lost_writes(&self) -> io::Result<()> {
        match self.lost_writes {
            true => Err(io::Error::other(
                "an earlier sync of this file failed, so writes may be lost",
            )),
            false => Ok(()),
        }
    }

    /// Orders the writes so far before later ones. `F_BARRIERFSYNC` does that without waiting
    /// for the drive to empty its cache, which `sync_data`'s `F_FULLFSYNC` does; file systems
    /// without it (anything but APFS and HFS+) get the sync.
    fn barrier(&mut self) -> io::Result<()> {
        self.check_lost_writes()?;
        #[cfg(all(target_vendor = "apple", feature = "jit"))]
        if self.unsynced {
            use std::os::fd::AsRawFd;
            // SAFETY: a plain call on a descriptor this file keeps open; the command takes no
            // argument.
            if unsafe { libc::fcntl(self.file.as_raw_fd(), libc::F_BARRIERFSYNC) } != -1 {
                return Ok(());
            }
            let error = io::Error::last_os_error();
            // Only a refusal of the command itself may be tried another way: after a write
            // error the next sync can succeed with the data gone.
            let unsupported = [libc::ENOTSUP, libc::EINVAL, libc::ENOTTY];
            if !error
                .raw_os_error()
                .is_some_and(|code| unsupported.contains(&code))
            {
                self.lost_writes = true;
                return Err(error);
            }
        }
        self.sync()
    }
}

struct FileDisk {
    file: SyncedFile,
    /// Captured at open; a file that grows or shrinks afterwards does not change the capacity
    /// the guest was told.
    len: u64,
    read_only: bool,
}

// Positional I/O (no shared seek offset). Unix has it natively; Windows `seek_*` can return
// short counts and moves the file pointer, so loop to match `read_exact_at`/`write_all_at`. WASI's
// positional calls are unstable in `std`, and a WASI module has one thread, so seeking is safe.
#[cfg(unix)]
pub(super) fn read_exact_at(file: &File, buf: &mut [u8], offset: u64) -> io::Result<()> {
    std::os::unix::fs::FileExt::read_exact_at(file, buf, offset)
}

#[cfg(unix)]
pub(super) fn write_all_at(file: &File, data: &[u8], offset: u64) -> io::Result<()> {
    std::os::unix::fs::FileExt::write_all_at(file, data, offset)
}

#[cfg(target_os = "wasi")]
pub(super) fn read_exact_at(mut file: &File, buf: &mut [u8], offset: u64) -> io::Result<()> {
    use std::io::{Read, Seek, SeekFrom};
    file.seek(SeekFrom::Start(offset))?;
    file.read_exact(buf)
}

#[cfg(target_os = "wasi")]
pub(super) fn write_all_at(mut file: &File, data: &[u8], offset: u64) -> io::Result<()> {
    use std::io::{Seek, SeekFrom, Write};
    file.seek(SeekFrom::Start(offset))?;
    file.write_all(data)
}

#[cfg(windows)]
pub(super) fn read_exact_at(file: &File, mut buf: &mut [u8], mut offset: u64) -> io::Result<()> {
    use std::os::windows::fs::FileExt;
    while !buf.is_empty() {
        let count = file.seek_read(buf, offset)?;
        if count == 0 {
            return Err(io::ErrorKind::UnexpectedEof.into());
        }
        buf = &mut buf[count..];
        offset += count as u64;
    }
    Ok(())
}

#[cfg(windows)]
pub(super) fn write_all_at(file: &File, mut data: &[u8], mut offset: u64) -> io::Result<()> {
    use std::os::windows::fs::FileExt;
    while !data.is_empty() {
        let count = file.seek_write(data, offset)?;
        if count == 0 {
            return Err(io::ErrorKind::WriteZero.into());
        }
        data = &data[count..];
        offset += count as u64;
    }
    Ok(())
}

impl BlockBackend for FileDisk {
    fn len(&self) -> u64 {
        self.len
    }
    fn read_at(&mut self, offset: u64, buf: &mut [u8]) -> io::Result<()> {
        checked_range(self.len, offset, buf.len())?;
        read_exact_at(&self.file.file, buf, offset)
    }
    fn write_at(&mut self, offset: u64, data: &[u8]) -> io::Result<()> {
        if self.read_only {
            return Err(io::Error::from(io::ErrorKind::PermissionDenied));
        }
        // A write past the captured capacity would grow the file, which the trait forbids.
        checked_range(self.len, offset, data.len())?;
        self.file.write_all_at(data, offset)
    }
    fn flush(&mut self) -> io::Result<()> {
        if self.read_only {
            Ok(())
        } else {
            self.file.sync()
        }
    }
    fn read_only(&self) -> bool {
        self.read_only
    }
}

impl Disk {
    /// Raw image file, opened for writing unless `read_only`. Guest writes go straight to the file;
    /// `flush` is `sync_data`.
    pub fn open(path: impl AsRef<Path>, read_only: bool) -> io::Result<Disk> {
        let file = OpenOptions::new().read(true).write(!read_only).open(path)?;
        let len = file.metadata()?.len();
        Ok(Disk {
            backend: Box::new(FileDisk {
                file: SyncedFile::new(file),
                len,
                read_only,
            }),
        })
    }
}

/// A host file as image storage (the container of a udisk image, or a raw image through
/// `RawImage`). Writes past the end grow the file; `flush` is `sync_data`.
pub struct ImageFile {
    file: SyncedFile,
    len: u64,
    read_only: bool,
}

impl ImageFile {
    pub fn open(path: impl AsRef<Path>, read_only: bool) -> io::Result<ImageFile> {
        let file = OpenOptions::new().read(true).write(!read_only).open(path)?;
        let len = file.metadata()?.len();
        Ok(ImageFile {
            file: SyncedFile::new(file),
            len,
            read_only,
        })
    }

    /// Claims the file for this handle until it is closed; false when another one, of this process
    /// or another, has claimed it. A udisk image has one writer (the spec's "Writing"): a second
    /// one overwrites the clusters the first appended. Advisory: readers are not kept out. Always
    /// true on Windows, where a lock would refuse the others' reads too, and on file systems
    /// without locks.
    pub fn claim(&self) -> bool {
        #[cfg(unix)]
        return !matches!(
            self.file.file.try_lock(),
            Err(std::fs::TryLockError::WouldBlock)
        );
        #[cfg(not(unix))]
        true
    }

    /// A new, empty file; fails if `path` exists, so an image is never created over another.
    pub fn create(path: impl AsRef<Path>) -> io::Result<ImageFile> {
        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .create_new(true)
            .open(path)?;
        Ok(ImageFile {
            file: SyncedFile::new(file),
            len: 0,
            read_only: false,
        })
    }
}

impl ImageStorage for ImageFile {
    fn len(&self) -> u64 {
        self.len
    }
    fn read_at(&mut self, offset: u64, buf: &mut [u8]) -> io::Result<()> {
        checked_range(self.len, offset, buf.len())?;
        read_exact_at(&self.file.file, buf, offset)
    }
    fn write_at(&mut self, offset: u64, data: &[u8]) -> io::Result<()> {
        if self.read_only {
            return Err(io::ErrorKind::PermissionDenied.into());
        }
        let end = offset
            .checked_add(data.len() as u64)
            .ok_or(io::ErrorKind::InvalidInput)?;
        self.file.write_all_at(data, offset)?;
        self.len = self.len.max(end);
        Ok(())
    }
    fn flush(&mut self) -> io::Result<()> {
        match self.read_only {
            true => Ok(()),
            false => self.file.sync(),
        }
    }
    fn write_barrier(&mut self) -> io::Result<()> {
        match self.read_only {
            true => Ok(()),
            false => self.file.barrier(),
        }
    }
    fn read_only(&self) -> bool {
        self.read_only
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn after_a_failed_sync_no_flush_or_barrier_says_that_the_data_is_safe() {
        let path = std::env::temp_dir().join(format!("uemulator-lost-test-{}", std::process::id()));
        let _ = std::fs::remove_file(&path);
        let mut image = ImageFile::create(&path).unwrap();
        image.write_at(0, &[1; 512]).unwrap();
        image.file.fail_next_sync = true;
        assert!(image.flush().is_err());
        assert!(image.flush().is_err(), "the retry");
        image.write_at(0, &[2; 512]).unwrap();
        assert!(image.write_barrier().is_err());
        assert!(image.flush().is_err());
        drop(image);
        std::fs::remove_file(&path).unwrap();
    }

    #[test]
    fn a_flush_syncs_the_file_once_per_batch_of_writes_and_a_barrier_does_not_count() {
        let path = std::env::temp_dir().join(format!("uemulator-sync-test-{}", std::process::id()));
        let _ = std::fs::remove_file(&path);
        let mut image = ImageFile::create(&path).unwrap();
        image.flush().unwrap();
        assert_eq!(
            image.file.syncs, 1,
            "what is in it at open may not be synced"
        );
        image.flush().unwrap();
        assert_eq!(image.file.syncs, 1, "nothing was written");
        image.write_at(0, &[1; 512]).unwrap();
        image.write_barrier().unwrap();
        let before = image.file.syncs;
        image.write_at(512, &[2; 512]).unwrap();
        image.flush().unwrap();
        assert_eq!(image.file.syncs, before + 1, "a barrier is no sync");
        image.write_at(0, &[1; 512]).unwrap();
        image.write_barrier().unwrap();
        #[cfg(all(target_vendor = "apple", feature = "jit"))]
        {
            let before = image.file.syncs;
            image.flush().unwrap();
            assert_eq!(image.file.syncs, before + 1, "after a barrier too");
        }
        drop(image);
        std::fs::remove_file(&path).unwrap();
    }
}
