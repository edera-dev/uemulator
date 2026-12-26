//! Files and directories of Windows' file systems.

use std::ffi::c_void;
use std::fs::{File, OpenOptions as StdOpenOptions};
use std::os::windows::fs::{FileExt, OpenOptionsExt};
use std::os::windows::io::{AsRawHandle, FromRawHandle};

use uemulator::{Errno, FileKind, FilesystemStatistics, HostFile, Metadata, OpenOptions};
use windows_sys::Win32::Foundation::{ERROR_ACCESS_DENIED, HANDLE, INVALID_HANDLE_VALUE};
use windows_sys::Win32::Storage::FileSystem::*;
use windows_sys::Win32::System::IO::DeviceIoControl;
use windows_sys::Win32::System::Ioctl::FSCTL_GET_REPARSE_POINT;
use windows_sys::Win32::System::SystemServices::{
    IO_REPARSE_TAG_MOUNT_POINT, IO_REPARSE_TAG_SYMLINK,
};

use super::directory;
use super::errors::{check, errno, last_errno};
use crate::user_host::windows_names::{link_to_guest, to_guest};

/// Open files can be renamed and removed, as on Linux.
pub const SHARE_ALL: u32 = FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE;
/// The link WSL makes: the target is Linux's text, and making one needs no privilege.
pub const IO_REPARSE_TAG_LX_SYMLINK: u32 = 0xa000_001d;
pub const REPARSE_HEADER_BYTES: usize = 8;
/// A version number is before the target of a WSL link.
const LX_TARGET_OFFSET: usize = 4;
const SYMLINK_NAMES_OFFSET: usize = 12;
const MOUNT_POINT_NAMES_OFFSET: usize = 8;

const TICKS_PER_SECOND: i64 = 10_000_000;
const NS_PER_TICK: i64 = 100;
/// From 1601, where Windows starts, to 1970.
const EPOCH_DIFFERENCE_TICKS: i64 = 11_644_473_600 * TICKS_PER_SECOND;
const SECTOR_BYTES: u64 = 512;

pub const WRITE_PERMISSIONS: u16 = 0o222;
pub const EXECUTE_PERMISSIONS: u16 = 0o111;
const FILE_PERMISSIONS: u16 = 0o644;
const DIRECTORY_PERMISSIONS: u16 = 0o755;
const LINK_PERMISSIONS: u16 = 0o777;

const ELF_TYPE_OFFSET: usize = 16;
const ELF_TYPE_OBJECT: u8 = 1;
/// Enough to tell a program: ELF's identification and type.
const MAGIC_BYTES: usize = 18;

/// What a handle's file is, before anybody follows it.
pub enum Entry {
    File,
    Directory,
    /// With the target in the guest's terms.
    Link(Vec<u8>),
}

/// Opens what `path` itself names; of a link, the link.
pub fn open_entry(path: &str, access: u32, root: Option<&str>) -> Result<(File, Entry), Errno> {
    let open = |flags| {
        StdOpenOptions::new()
            .access_mode(access)
            .share_mode(SHARE_ALL)
            .custom_flags(FILE_FLAG_BACKUP_SEMANTICS | flags)
            .open(path)
            .map_err(errno)
    };
    let file = open(FILE_FLAG_OPEN_REPARSE_POINT)?;
    let attributes = attributes(&file)?;
    if attributes & FILE_ATTRIBUTE_REPARSE_POINT != 0 {
        if let Some(target) = link_target(&file, root) {
            return Ok((file, Entry::Link(target)));
        }
        // A mounted volume, a file in the cloud: Windows knows what to do.
        let file = open(0)?;
        let entry = kind_of(self::attributes(&file)?);
        return Ok((file, entry));
    }
    Ok((file, kind_of(attributes)))
}

fn kind_of(attributes: u32) -> Entry {
    if attributes & FILE_ATTRIBUTE_DIRECTORY != 0 {
        Entry::Directory
    } else {
        Entry::File
    }
}

fn information(file: &File) -> Result<BY_HANDLE_FILE_INFORMATION, Errno> {
    let mut information = BY_HANDLE_FILE_INFORMATION::default();
    // SAFETY: an open handle, and a structure of the right type.
    check(unsafe { GetFileInformationByHandle(file.as_raw_handle(), &mut information) })?;
    Ok(information)
}

/// # Safety
/// `T` must be what `class` fills in, without pointers.
unsafe fn information_of_class<T: Default>(file: &File, class: i32) -> Result<T, Errno> {
    let mut information = T::default();
    // SAFETY: the size is that of the structure, which the caller matched to the class.
    check(unsafe {
        GetFileInformationByHandleEx(
            file.as_raw_handle(),
            class,
            (&raw mut information).cast::<c_void>(),
            size_of::<T>() as u32,
        )
    })?;
    Ok(information)
}

fn attributes(file: &File) -> Result<u32, Errno> {
    Ok(information(file)?.dwFileAttributes)
}

/// Reads a link's target. `None` for reparse points that are no links, which a mounted volume is.
fn link_target(file: &File, root: Option<&str>) -> Option<Vec<u8>> {
    let mut buffer = vec![0u8; MAXIMUM_REPARSE_DATA_BUFFER_SIZE as usize];
    let mut size = 0;
    // SAFETY: the output buffer is writable for the length given.
    let result = unsafe {
        DeviceIoControl(
            file.as_raw_handle(),
            FSCTL_GET_REPARSE_POINT,
            std::ptr::null(),
            0,
            buffer.as_mut_ptr().cast(),
            buffer.len() as u32,
            &mut size,
            std::ptr::null_mut(),
        )
    };
    if result == 0 {
        return None;
    }
    parse_reparse_point(buffer.get(..size as usize)?, root)
}

fn parse_reparse_point(buffer: &[u8], root: Option<&str>) -> Option<Vec<u8>> {
    let tag = u32::from_le_bytes(buffer.get(..4)?.try_into().ok()?);
    let data = buffer.get(REPARSE_HEADER_BYTES..)?;
    let half =
        |at: usize| Some(u16::from_le_bytes(data.get(at..at + 2)?.try_into().ok()?) as usize);
    let names = match tag {
        IO_REPARSE_TAG_LX_SYMLINK => return Some(data.get(LX_TARGET_OFFSET..)?.to_vec()),
        IO_REPARSE_TAG_SYMLINK => SYMLINK_NAMES_OFFSET,
        IO_REPARSE_TAG_MOUNT_POINT => MOUNT_POINT_NAMES_OFFSET,
        _ => return None,
    };
    let start = names + half(0)?;
    let units = data.get(start..start + half(2)?)?.as_chunks::<2>().0;
    let units: Vec<u16> = units.iter().map(|&unit| u16::from_le_bytes(unit)).collect();
    let target = String::from_utf16_lossy(&units);
    if tag == IO_REPARSE_TAG_MOUNT_POINT {
        return to_guest(&target, root);
    }
    Some(link_to_guest(&target, root))
}

pub fn metadata(file: &File, entry: &Entry) -> Result<Metadata, Errno> {
    let information = information(file)?;
    // SAFETY: each structure is its class's.
    let (basic, standard) = unsafe {
        (
            information_of_class::<FILE_BASIC_INFO>(file, FileBasicInfo)?,
            information_of_class::<FILE_STANDARD_INFO>(file, FileStandardInfo)?,
        )
    };
    let attributes = information.dwFileAttributes;
    let size = (information.nFileSizeHigh as u64) << 32 | information.nFileSizeLow as u64;
    let (kind, permissions, size) = match entry {
        Entry::Link(target) => (FileKind::Symlink, LINK_PERMISSIONS, target.len() as u64),
        // Read-only means nothing for a directory.
        Entry::Directory => (FileKind::Directory, DIRECTORY_PERMISSIONS, size),
        Entry::File => {
            let mut permissions = FILE_PERMISSIONS;
            if attributes & FILE_ATTRIBUTE_READONLY != 0 {
                permissions &= !WRITE_PERMISSIONS;
            }
            // Reading would fetch a file that is only in the cloud.
            let remote = FILE_ATTRIBUTE_RECALL_ON_DATA_ACCESS | FILE_ATTRIBUTE_OFFLINE;
            if attributes & remote == 0 && has_program_magic(file) {
                permissions |= EXECUTE_PERMISSIONS;
            }
            (FileKind::Regular, permissions, size)
        }
    };
    Ok(Metadata {
        kind,
        permissions,
        device: information.dwVolumeSerialNumber as u64,
        inode: (information.nFileIndexHigh as u64) << 32 | information.nFileIndexLow as u64,
        links: information.nNumberOfLinks as u64,
        size,
        blocks: (standard.AllocationSize as u64).div_ceil(SECTOR_BYTES),
        accessed_ns: unix_ns(basic.LastAccessTime),
        modified_ns: unix_ns(basic.LastWriteTime),
        // FAT has none.
        changed_ns: unix_ns(match basic.ChangeTime {
            0 => basic.LastWriteTime,
            time => time,
        }),
        created_ns: (basic.CreationTime != 0).then(|| unix_ns(basic.CreationTime)),
        ..Default::default()
    })
}

fn unix_ns(ticks: i64) -> i64 {
    (ticks - EPOCH_DIFFERENCE_TICKS).saturating_mul(NS_PER_TICK)
}

/// Never zero, which would mean to leave a time as it is.
pub fn windows_ticks(unix_ns: i64) -> i64 {
    (unix_ns.div_euclid(NS_PER_TICK) + EPOCH_DIFFERENCE_TICKS).max(1)
}

/// Windows keeps no execute permission. A file is a program if it starts like one.
fn has_program_magic(file: &File) -> bool {
    let mut magic = [0; MAGIC_BYTES];
    let count = file.seek_read(&mut magic, 0).or_else(|_| {
        // The handle may be for writing only, or for attributes.
        reopen_for_reading(file).and_then(|file| file.seek_read(&mut magic, 0))
    });
    is_program(&magic[..count.unwrap_or(0)])
}

fn is_program(start: &[u8]) -> bool {
    start.starts_with(b"#!")
        || start.starts_with(b"\x7fELF")
            && start
                .get(ELF_TYPE_OFFSET)
                .is_some_and(|&kind| kind != ELF_TYPE_OBJECT)
}

fn reopen_for_reading(file: &File) -> std::io::Result<File> {
    reopen(file, FILE_GENERIC_READ)
}

fn reopen(file: &File, access: u32) -> std::io::Result<File> {
    // SAFETY: an open handle; the one that is returned is new and nobody else's.
    unsafe {
        let handle = ReOpenFile(file.as_raw_handle(), access, SHARE_ALL, 0);
        if handle == INVALID_HANDLE_VALUE {
            return Err(std::io::Error::last_os_error());
        }
        Ok(File::from_raw_handle(handle))
    }
}

/// The metadata of a handle that is not a `File` of ours.
pub fn handle_metadata(handle: HANDLE) -> Result<Metadata, Errno> {
    // SAFETY: the caller's handle is open, and `ManuallyDrop` leaves it so.
    let file = std::mem::ManuallyDrop::new(unsafe { File::from_raw_handle(handle) });
    metadata(&file, &Entry::File)
}

pub struct DiskFile {
    file: File,
    entry: Entry,
    writable: bool,
}

impl DiskFile {
    pub fn open(path: &str, options: &OpenOptions, root: Option<&str>) -> Result<Self, Errno> {
        if options.unnamed {
            return Err(Errno::EOPNOTSUPP);
        }
        let access = access_rights(options);
        let (file, entry) = if options.create {
            let created = Self::create(path, access, options)?;
            let attributes = attributes(&created)?;
            if attributes & FILE_ATTRIBUTE_REPARSE_POINT != 0 {
                drop(created);
                open_entry(path, access, root)?
            } else {
                (created, kind_of(attributes))
            }
        } else {
            open_entry(path, access, root).map_err(|errno| {
                if errno == Errno::EACCES && options.write && is_directory(path) {
                    return Errno::EISDIR;
                }
                errno
            })?
        };
        match entry {
            Entry::Link(_) if options.no_follow => return Err(Errno::ELOOP),
            Entry::Link(_) => return Self::follow(path, access, options),
            Entry::Directory if options.write || options.create => return Err(Errno::EISDIR),
            Entry::File if options.directory => return Err(Errno::ENOTDIR),
            _ => {}
        }
        Self::opened(file, entry, options)
    }

    /// Not through the attribute `truncate` of `create`, which refuses hidden files.
    fn opened(file: File, entry: Entry, options: &OpenOptions) -> Result<Self, Errno> {
        if options.truncate && options.write {
            file.set_len(0).map_err(errno)?;
        }
        Ok(DiskFile {
            file,
            entry,
            writable: options.write,
        })
    }

    fn create(path: &str, access: u32, options: &OpenOptions) -> Result<File, Errno> {
        let read_only = options.permissions & WRITE_PERMISSIONS == 0;
        let mut open = StdOpenOptions::new();
        // `write` only satisfies `std`, which wants it for `create`; `access_mode` is what counts.
        open.write(true)
            .access_mode(access)
            .share_mode(SHARE_ALL)
            .custom_flags(FILE_FLAG_BACKUP_SEMANTICS | FILE_FLAG_OPEN_REPARSE_POINT)
            .attributes(if read_only {
                FILE_ATTRIBUTE_READONLY
            } else {
                FILE_ATTRIBUTE_NORMAL
            });
        if options.exclusive {
            open.create_new(true);
        } else {
            open.create(true);
        }
        open.open(path).map_err(|error| {
            let denied = error.raw_os_error() == Some(ERROR_ACCESS_DENIED as i32);
            if denied && is_directory(path) {
                return Errno::EISDIR;
            }
            errno(error)
        })
    }

    /// Lets Windows follow a link, which it can if Windows made it.
    fn follow(path: &str, access: u32, options: &OpenOptions) -> Result<Self, Errno> {
        let file = StdOpenOptions::new()
            .access_mode(access)
            .share_mode(SHARE_ALL)
            .custom_flags(FILE_FLAG_BACKUP_SEMANTICS)
            .open(path)
            .map_err(errno)?;
        let entry = kind_of(attributes(&file)?);
        match entry {
            Entry::Directory if options.write => Err(Errno::EISDIR),
            Entry::File if options.directory => Err(Errno::ENOTDIR),
            entry => Self::opened(file, entry, options),
        }
    }

    fn check_is_file(&self) -> Result<(), Errno> {
        match self.entry {
            Entry::Directory => Err(Errno::EISDIR),
            _ => Ok(()),
        }
    }
}

fn access_rights(options: &OpenOptions) -> u32 {
    let mut access = FILE_READ_ATTRIBUTES;
    if options.read || !options.write {
        access |= FILE_GENERIC_READ;
    }
    if options.write {
        access |= FILE_GENERIC_WRITE;
    }
    access
}

fn is_directory(path: &str) -> bool {
    std::fs::symlink_metadata(path).is_ok_and(|metadata| metadata.is_dir())
}

/// The metadata of what `path` names.
pub fn path_metadata(path: &str, follow: bool, root: Option<&str>) -> Result<Metadata, Errno> {
    let opened = open_entry(path, FILE_READ_ATTRIBUTES | FILE_READ_DATA, root);
    // Some files are readable to nobody, or in exclusive use; their attributes are not.
    let (file, entry) = match opened {
        Err(Errno::EACCES | Errno::EBUSY) => open_entry(path, FILE_READ_ATTRIBUTES, root)?,
        opened => opened?,
    };
    if follow && matches!(entry, Entry::Link(_)) {
        let options = OpenOptions::default();
        return DiskFile::follow(path, FILE_READ_ATTRIBUTES, &options)?.metadata();
    }
    metadata(&file, &entry)
}

pub fn read_link(path: &str, root: Option<&str>) -> Result<Vec<u8>, Errno> {
    match open_entry(path, FILE_READ_ATTRIBUTES, root)?.1 {
        Entry::Link(target) => Ok(target),
        _ => Err(Errno::EINVAL),
    }
}

impl HostFile for DiskFile {
    fn read(&self, _buffer: &mut [u8]) -> Result<usize, Errno> {
        self.check_is_file()?;
        Err(Errno::EINVAL)
    }
    fn write(&self, _bytes: &[u8]) -> Result<usize, Errno> {
        Err(Errno::EINVAL)
    }
    fn read_at(&self, buffer: &mut [u8], offset: u64) -> Result<usize, Errno> {
        self.check_is_file()?;
        self.file.seek_read(buffer, offset).map_err(errno)
    }
    fn write_at(&self, bytes: &[u8], offset: u64) -> Result<usize, Errno> {
        self.file.seek_write(bytes, offset).map_err(errno)
    }
    /// A directory as well, so that reading one is EISDIR and not ESPIPE.
    fn is_seekable(&self) -> bool {
        true
    }
    fn metadata(&self) -> Result<Metadata, Errno> {
        metadata(&self.file, &self.entry)
    }
    fn set_size(&self, size: u64) -> Result<(), Errno> {
        if !self.writable {
            return Err(Errno::EINVAL);
        }
        self.file.set_len(size).map_err(errno)
    }
    fn sync(&self) -> Result<(), Errno> {
        // Windows flushes only what may be written, and there is nothing else to flush.
        if !self.writable {
            return Ok(());
        }
        // SAFETY: an open handle.
        match unsafe { FlushFileBuffers(self.file.as_raw_handle()) } {
            0 => Err(last_errno()),
            _ => Ok(()),
        }
    }
    fn set_permissions(&self, permissions: u16) -> Result<(), Errno> {
        if matches!(self.entry, Entry::Directory) {
            return Ok(());
        }
        let file = reopen(&self.file, FILE_READ_ATTRIBUTES | FILE_WRITE_ATTRIBUTES);
        directory::set_file_permissions(&file.map_err(errno)?, permissions)
    }
    fn set_owner(&self, user: Option<u32>, group: Option<u32>) -> Result<(), Errno> {
        directory::check_owner(user, group)
    }
    fn set_times(&self, accessed: Option<i64>, modified: Option<i64>) -> Result<(), Errno> {
        let file = reopen(&self.file, FILE_WRITE_ATTRIBUTES).map_err(errno)?;
        directory::set_file_times(&file, accessed, modified)
    }
    fn statistics(&self) -> Result<FilesystemStatistics, Errno> {
        directory::statistics(&directory::path_of(&self.file)?, None)
    }
    fn reopen(&self, options: &OpenOptions) -> Result<Box<dyn HostFile>, Errno> {
        let file = reopen(&self.file, access_rights(options)).map_err(errno)?;
        let entry = kind_of(attributes(&file)?);
        Ok(Box::new(Self::opened(file, entry, options)?))
    }
}

/// `/` when the guest sees the drives: a directory that Windows does not have.
pub struct DriveList;

impl DriveList {
    pub fn metadata() -> Metadata {
        Metadata {
            kind: FileKind::Directory,
            permissions: DIRECTORY_PERMISSIONS,
            inode: 1,
            links: 1,
            ..Default::default()
        }
    }
}

impl HostFile for DriveList {
    fn read(&self, _buffer: &mut [u8]) -> Result<usize, Errno> {
        Err(Errno::EISDIR)
    }
    fn write(&self, _bytes: &[u8]) -> Result<usize, Errno> {
        Err(Errno::EBADF)
    }
    fn metadata(&self) -> Result<Metadata, Errno> {
        Ok(DriveList::metadata())
    }
}

#[cfg(test)]
pub mod tests {
    use super::*;

    pub struct Directory(pub String);

    impl Directory {
        pub fn new(name: &str) -> Self {
            let path =
                std::env::temp_dir().join(format!("uemulator-{name}-{}", std::process::id()));
            std::fs::create_dir_all(&path).unwrap();
            Directory(path.to_str().unwrap().into())
        }
        pub fn path(&self, name: &str) -> String {
            format!("{}\\{name}", self.0)
        }
    }

    impl Drop for Directory {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    const CREATE: OpenOptions = OpenOptions {
        read: true,
        write: true,
        create: true,
        exclusive: false,
        truncate: false,
        directory: false,
        no_follow: false,
        unnamed: false,
        permissions: 0o644,
    };

    #[test]
    fn a_file_keeps_its_contents_and_its_identity() {
        let directory = Directory::new("identity");
        let path = directory.path("file");
        let file = DiskFile::open(&path, &CREATE, None).unwrap();
        assert_eq!(file.write_at(b"hello", 3), Ok(5));
        let mut buffer = [0xff; 16];
        assert_eq!(file.read_at(&mut buffer, 0), Ok(8));
        assert_eq!(&buffer[..8], b"\0\0\0hello");
        assert_eq!(file.read_at(&mut buffer, 100), Ok(0));
        let metadata = file.metadata().unwrap();
        assert_eq!((metadata.size, metadata.links), (8, 1));
        assert_eq!(metadata.permissions, 0o644);
        std::fs::hard_link(&path, directory.path("other")).unwrap();
        let other = path_metadata(&directory.path("other"), true, None).unwrap();
        assert_eq!(
            (other.inode, other.device),
            (metadata.inode, metadata.device)
        );
        assert_eq!(other.links, 2);
        let options = OpenOptions {
            truncate: true,
            ..CREATE
        };
        assert_eq!(
            DiskFile::open(&path, &options, None)
                .unwrap()
                .metadata()
                .unwrap()
                .size,
            0
        );
    }

    #[test]
    fn open_reports_linux_errors() {
        let directory = Directory::new("errors");
        let error = |path: &str, options| DiskFile::open(path, &options, None).err();
        let read = OpenOptions {
            read: true,
            ..Default::default()
        };
        assert_eq!(error(&directory.path("none"), read), Some(Errno::ENOENT));
        assert_eq!(error(&directory.0, CREATE), Some(Errno::EISDIR));
        let path = directory.path("file");
        std::fs::write(&path, "").unwrap();
        let exclusive = OpenOptions {
            exclusive: true,
            ..CREATE
        };
        assert_eq!(error(&path, exclusive), Some(Errno::EEXIST));
        let as_directory = OpenOptions {
            directory: true,
            ..read
        };
        assert_eq!(error(&path, as_directory), Some(Errno::ENOTDIR));
        let opened = DiskFile::open(&directory.0, &as_directory, None).unwrap();
        assert_eq!(opened.read_at(&mut [0; 4], 0), Err(Errno::EISDIR));
        assert_eq!(opened.metadata().unwrap().kind, FileKind::Directory);
    }

    #[test]
    fn an_open_file_can_be_renamed_and_removed() {
        let directory = Directory::new("removal");
        let path = directory.path("file");
        let file = DiskFile::open(&path, &CREATE, None).unwrap();
        file.write_at(b"x", 0).unwrap();
        std::fs::rename(&path, directory.path("renamed")).unwrap();
        std::fs::remove_file(directory.path("renamed")).unwrap();
        assert_eq!(file.read_at(&mut [0], 0), Ok(1));
    }

    #[test]
    fn permissions_come_from_the_contents_and_the_attributes() {
        let directory = Directory::new("permissions");
        let permissions = |name: &str, contents: &[u8]| {
            let path = directory.path(name);
            std::fs::write(&path, contents).unwrap();
            path_metadata(&path, false, None).unwrap().permissions
        };
        assert_eq!(permissions("script", b"#!/bin/sh\n"), 0o755);
        assert_eq!(
            permissions("program", b"\x7fELF\x02\x01\x01\0\0\0\0\0\0\0\0\0\x02\0"),
            0o755
        );
        assert_eq!(
            permissions("object", b"\x7fELF\x02\x01\x01\0\0\0\0\0\0\0\0\0\x01\0"),
            0o644
        );
        let path = directory.path("read-only");
        let options = OpenOptions {
            permissions: 0o444,
            ..CREATE
        };
        let file = DiskFile::open(&path, &options, None).unwrap();
        assert_eq!(file.write_at(b"x", 0), Ok(1));
        drop(file);
        assert_eq!(
            path_metadata(&path, false, None).unwrap().permissions,
            0o444
        );
        let mut attributes = std::fs::metadata(&path).unwrap().permissions();
        #[allow(clippy::permissions_set_readonly_false)]
        attributes.set_readonly(false);
        std::fs::set_permissions(&path, attributes).unwrap();
    }

    #[test]
    fn times_are_unix_times() {
        let directory = Directory::new("times");
        let path = directory.path("file");
        let file = File::create(&path).unwrap();
        let time = std::time::UNIX_EPOCH + std::time::Duration::from_secs(1_577_836_800);
        file.set_modified(time).unwrap();
        let metadata = path_metadata(&path, false, None).unwrap();
        assert_eq!(metadata.modified_ns, 1_577_836_800_000_000_000);
    }

    #[test]
    fn links_are_read_in_every_form() {
        let point = |tag: u32, data: &[u8]| {
            let mut buffer = tag.to_le_bytes().to_vec();
            buffer.extend((data.len() as u16).to_le_bytes());
            buffer.extend([0; 2]);
            buffer.extend(data);
            parse_reparse_point(&buffer, None)
        };
        let names = |extra: &[u8], target: &str| {
            let text: Vec<u8> = target.encode_utf16().flat_map(u16::to_le_bytes).collect();
            let mut data = vec![0, 0];
            data.extend((text.len() as u16).to_le_bytes());
            data.extend([0; 4]);
            data.extend(extra);
            data.extend(text);
            data
        };
        let linux = point(IO_REPARSE_TAG_LX_SYMLINK, b"\x02\0\0\0/usr/lib");
        assert_eq!(linux.unwrap(), b"/usr/lib");
        let relative = point(IO_REPARSE_TAG_SYMLINK, &names(&[1, 0, 0, 0], r"..\a"));
        assert_eq!(relative.unwrap(), b"../a");
        let junction = point(IO_REPARSE_TAG_MOUNT_POINT, &names(&[], r"\??\C:\Users"));
        assert_eq!(junction.unwrap(), b"/c/Users");
        let volume = names(&[], r"\??\Volume{3b2d1a66-0000-0000-0000-100000000000}\");
        assert_eq!(point(IO_REPARSE_TAG_MOUNT_POINT, &volume), None);
        assert_eq!(point(IO_REPARSE_TAG_SYMLINK, &[0, 0, 0xff, 0xff]), None);
    }
}
