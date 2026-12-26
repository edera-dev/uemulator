//! Names on Windows' file systems: making, moving, removing and listing them, and what is kept
//! with them. Paths are verbatim, and a link at their end is never followed.

use std::ffi::c_void;
use std::fs::{File, OpenOptions as StdOpenOptions};
use std::os::windows::fs::OpenOptionsExt;
use std::os::windows::io::AsRawHandle;

use uemulator::{DirectoryEntry, Errno, FileAccess, FileKind, FilesystemStatistics, RenameMode};
use windows_sys::Win32::Foundation::*;
use windows_sys::Win32::Storage::FileSystem::*;
use windows_sys::Win32::System::IO::DeviceIoControl;
use windows_sys::Win32::System::Ioctl::FSCTL_SET_REPARSE_POINT;
use windows_sys::Win32::System::SystemServices::{
    IO_REPARSE_TAG_MOUNT_POINT, IO_REPARSE_TAG_SYMLINK,
};

use super::disk::{
    Entry, IO_REPARSE_TAG_LX_SYMLINK, REPARSE_HEADER_BYTES, SHARE_ALL, WRITE_PERMISSIONS,
    open_entry, path_metadata, windows_ticks,
};
use super::errors::{check, errno, last_errno};
use crate::user_host::windows_names::{from_windows, link_to_windows};

/// Of `FILE_RENAME_INFO_EX` (ntifs.h), which `windows-sys` has not.
const FILE_RENAME_FLAG_REPLACE_IF_EXISTS: u32 = 0x1;
const FILE_RENAME_FLAG_POSIX_SEMANTICS: u32 = 0x2;
const FILE_RENAME_FLAG_IGNORE_READONLY_ATTRIBUTE: u32 = 0x40;

const LISTING_BYTES: usize = 64 << 10;
/// What `FSCTL_SET_REPARSE_POINT` takes at most, the header included.
const MAX_REPARSE_BYTES: usize = 16 << 10;
const LX_SYMLINK_VERSION: u32 = 2;
/// The number Linux gives NTFS in `statfs`.
const NTFS_SUPER_MAGIC: u64 = 0x5346_544e;
const LONGEST_NAME: u64 = 255;

fn wide(text: &str) -> Vec<u16> {
    text.encode_utf16().chain([0]).collect()
}

pub fn read_directory(path: &str, root: Option<&str>) -> Result<Vec<DirectoryEntry>, Errno> {
    let access = FILE_LIST_DIRECTORY | FILE_READ_ATTRIBUTES;
    let (file, Entry::Directory) = open_entry(path, access, root)? else {
        return Err(Errno::ENOTDIR);
    };
    let mut entries = Vec::new();
    // Aligned as the records in it need.
    let mut buffer = vec![0u64; LISTING_BYTES / size_of::<u64>()];
    loop {
        // SAFETY: the buffer is writable for the length given.
        let result = unsafe {
            GetFileInformationByHandleEx(
                file.as_raw_handle(),
                FileIdBothDirectoryInfo,
                buffer.as_mut_ptr().cast::<c_void>(),
                LISTING_BYTES as u32,
            )
        };
        if result == 0 {
            // SAFETY: reads a variable of this thread.
            return match unsafe { GetLastError() } {
                ERROR_NO_MORE_FILES => Ok(entries),
                _ => Err(last_errno()),
            };
        }
        let mut offset = 0;
        loop {
            // SAFETY: Windows filled the buffer with records, each at the offset the one before
            // gives, with a name of the length it gives behind it.
            let (record, name) = unsafe {
                let record = buffer
                    .as_ptr()
                    .byte_add(offset)
                    .cast::<FILE_ID_BOTH_DIR_INFO>();
                let units = (*record).FileNameLength as usize / size_of::<u16>();
                let name =
                    std::slice::from_raw_parts((&raw const (*record).FileName).cast(), units);
                (&*record, String::from_utf16_lossy(name))
            };
            if name != "." && name != ".." {
                entries.push(DirectoryEntry {
                    kind: listed_kind(record, path, &name, root),
                    inode: record.FileId as u64,
                    name: from_windows(&name),
                });
            }
            if record.NextEntryOffset == 0 {
                break;
            }
            offset += record.NextEntryOffset as usize;
        }
    }
}

fn listed_kind(
    record: &FILE_ID_BOTH_DIR_INFO,
    directory: &str,
    name: &str,
    root: Option<&str>,
) -> FileKind {
    if record.FileAttributes & FILE_ATTRIBUTE_REPARSE_POINT != 0 {
        // The field has the tag for these.
        match record.EaSize {
            IO_REPARSE_TAG_SYMLINK | IO_REPARSE_TAG_LX_SYMLINK => return FileKind::Symlink,
            IO_REPARSE_TAG_MOUNT_POINT => {
                let path = format!(r"{}\{name}", directory.trim_end_matches('\\'));
                if let Ok((_, Entry::Link(_))) = open_entry(&path, FILE_READ_ATTRIBUTES, root) {
                    return FileKind::Symlink;
                }
            }
            _ => {}
        }
    }
    if record.FileAttributes & FILE_ATTRIBUTE_DIRECTORY != 0 {
        FileKind::Directory
    } else {
        FileKind::Regular
    }
}

/// The names of the drives there are, as directories of `/`.
pub fn drives() -> Vec<DirectoryEntry> {
    // SAFETY: no arguments.
    let present = unsafe { GetLogicalDrives() };
    let letters = (b'a'..=b'z')
        .zip(0..)
        .filter(|(_, bit)| present & (1 << bit) != 0);
    letters
        .map(|(letter, bit)| DirectoryEntry {
            name: vec![letter],
            kind: FileKind::Directory,
            // Not zero, which programs take for a removed entry; `stat` knows the real one.
            inode: bit + 2,
        })
        .collect()
}

pub fn create_directory(path: &str) -> Result<(), Errno> {
    std::fs::create_dir(path).map_err(errno)
}

pub fn remove(path: &str, directory: bool, root: Option<&str>) -> Result<(), Errno> {
    let (file, entry) = open_entry(path, DELETE | FILE_READ_ATTRIBUTES, root)?;
    match (directory, entry) {
        (true, Entry::Directory) | (false, Entry::File | Entry::Link(_)) => {}
        (true, _) => return Err(Errno::ENOTDIR),
        (false, Entry::Directory) => return Err(Errno::EISDIR),
    }
    let information = FILE_DISPOSITION_INFO_EX {
        // The name goes at once, whoever has the file open.
        Flags: FILE_DISPOSITION_FLAG_DELETE
            | FILE_DISPOSITION_FLAG_POSIX_SEMANTICS
            | FILE_DISPOSITION_FLAG_IGNORE_READONLY_ATTRIBUTE,
    };
    // SAFETY: the structure is the class's.
    if unsafe { set_information(&file, FileDispositionInfoEx, &information) }.is_ok() {
        return Ok(());
    }
    // Before Windows 10, on FAT, or because of the file: only this one says which.
    // SAFETY: as above.
    unsafe {
        let information = FILE_DISPOSITION_INFO { DeleteFile: true };
        set_information(&file, FileDispositionInfo, &information)
    }
}

/// # Safety
/// `T` must be what `class` takes.
unsafe fn set_information<T>(file: &File, class: i32, information: &T) -> Result<(), Errno> {
    // SAFETY: the size is that of the structure, which the caller matched to the class.
    check(unsafe {
        SetFileInformationByHandle(
            file.as_raw_handle(),
            class,
            (&raw const *information).cast::<c_void>(),
            size_of::<T>() as u32,
        )
    })
}

pub fn rename(from: &str, to: &str, mode: RenameMode, root: Option<&str>) -> Result<(), Errno> {
    if mode == RenameMode::Exchange {
        return Err(Errno::EINVAL);
    }
    let (file, _) = open_entry(from, DELETE | FILE_READ_ATTRIBUTES, root)?;
    let old = path_metadata(from, false, root)?;
    let replace = mode == RenameMode::Replace;
    if replace && let Ok(new) = path_metadata(to, false, root) {
        let is_same = (new.device, new.inode) == (old.device, old.inode);
        let changes_case = from.to_lowercase() == to.to_lowercase();
        match (old.kind, new.kind) {
            // Two names of one file: Linux leaves both.
            _ if is_same && !changes_case => return Ok(()),
            _ if is_same => {}
            (FileKind::Directory, FileKind::Directory) => remove(to, true, root)?,
            (FileKind::Directory, _) => return Err(Errno::ENOTDIR),
            (_, FileKind::Directory) => return Err(Errno::EISDIR),
            _ => {}
        }
    }
    let flags = FILE_RENAME_FLAG_POSIX_SEMANTICS
        | if replace {
            FILE_RENAME_FLAG_REPLACE_IF_EXISTS | FILE_RENAME_FLAG_IGNORE_READONLY_ATTRIBUTE
        } else {
            0
        };
    let renamed = set_name(
        &file,
        to,
        FileRenameInfoEx,
        FILE_RENAME_INFO_0 { Flags: flags },
    );
    match renamed {
        // Before Windows 10, or on FAT.
        Err(Errno::EINVAL | Errno::EOPNOTSUPP) => {
            let how = FILE_RENAME_INFO_0 {
                ReplaceIfExists: replace,
            };
            set_name(&file, to, FileRenameInfo, how)
        }
        renamed => renamed,
    }
}

fn set_name(file: &File, to: &str, class: i32, how: FILE_RENAME_INFO_0) -> Result<(), Errno> {
    let name = wide(to);
    let size = std::mem::offset_of!(FILE_RENAME_INFO, FileName) + size_of_val(name.as_slice());
    let mut buffer = vec![
        0u64;
        size.max(size_of::<FILE_RENAME_INFO>())
            .div_ceil(size_of::<u64>())
    ];
    let information = buffer.as_mut_ptr().cast::<FILE_RENAME_INFO>();
    // SAFETY: the buffer is aligned and has room for the structure with the name behind it.
    check(unsafe {
        (*information).Anonymous = how;
        // Without the terminating zero, which is there all the same.
        (*information).FileNameLength = (size_of_val(name.as_slice()) - size_of::<u16>()) as u32;
        let target = (&raw mut (*information).FileName).cast::<u16>();
        target.copy_from_nonoverlapping(name.as_ptr(), name.len());
        SetFileInformationByHandle(
            file.as_raw_handle(),
            class,
            information.cast::<c_void>(),
            size as u32,
        )
    })
}

pub fn link(from: &str, to: &str) -> Result<(), Errno> {
    std::fs::hard_link(from, to).map_err(|error| {
        let is_directory = std::fs::symlink_metadata(from).is_ok_and(|metadata| metadata.is_dir());
        if is_directory {
            Errno::EPERM
        } else {
            errno(error)
        }
    })
}

/// Makes WSL's kind of link, which needs no privilege and keeps the target as it is. Where the
/// file system has none, tries Windows' own, for which Windows wants developer mode.
pub fn create_symlink(target: &[u8], path: &str) -> Result<(), Errno> {
    if target.is_empty() {
        return Err(Errno::ENOENT);
    }
    let file = StdOpenOptions::new()
        .write(true)
        .access_mode(FILE_GENERIC_WRITE | DELETE)
        .share_mode(SHARE_ALL)
        .custom_flags(FILE_FLAG_OPEN_REPARSE_POINT)
        .create_new(true)
        .open(path)
        .map_err(errno)?;
    let mut data = LX_SYMLINK_VERSION.to_le_bytes().to_vec();
    data.extend_from_slice(target);
    let mut point = IO_REPARSE_TAG_LX_SYMLINK.to_le_bytes().to_vec();
    point.extend_from_slice(&(data.len() as u16).to_le_bytes());
    point.resize(REPARSE_HEADER_BYTES, 0);
    point.extend_from_slice(&data);
    if point.len() > MAX_REPARSE_BYTES {
        return Err(Errno::ENAMETOOLONG);
    }
    let mut unused = 0;
    // SAFETY: the pointer and the length are those of a live vector.
    let made = check(unsafe {
        DeviceIoControl(
            file.as_raw_handle(),
            FSCTL_SET_REPARSE_POINT,
            point.as_ptr().cast::<c_void>(),
            point.len() as u32,
            std::ptr::null_mut(),
            0,
            &mut unused,
            std::ptr::null_mut(),
        )
    });
    if made.is_ok() {
        return Ok(());
    }
    drop(file);
    remove(path, false, None)?;
    create_native_symlink(target, path).ok_or(Errno::EPERM)
}

fn create_native_symlink(target: &[u8], path: &str) -> Option<()> {
    let target = link_to_windows(target)?;
    let (directory, _) = path.rsplit_once('\\')?;
    // Not verbatim: Windows has to take the target's `..` apart.
    let place = format!(r"{}\{target}", directory.trim_start_matches(r"\\?\"));
    let mut flags = SYMBOLIC_LINK_FLAG_ALLOW_UNPRIVILEGED_CREATE;
    if std::fs::metadata(place).is_ok_and(|metadata| metadata.is_dir()) {
        flags |= SYMBOLIC_LINK_FLAG_DIRECTORY;
    }
    let (link, target) = (wide(path), wide(&target));
    // SAFETY: zero-terminated strings.
    let made = unsafe { CreateSymbolicLinkW(link.as_ptr(), target.as_ptr(), flags) };
    // Wine 9 claims success and makes nothing.
    (made && std::fs::symlink_metadata(path).is_ok()).then_some(())
}

fn open_attributes(path: &str, root: Option<&str>) -> Result<(File, Entry), Errno> {
    open_entry(path, FILE_READ_ATTRIBUTES | FILE_WRITE_ATTRIBUTES, root)
}

pub fn set_permissions(path: &str, permissions: u16, root: Option<&str>) -> Result<(), Errno> {
    match open_attributes(path, root)? {
        (file, Entry::File) => set_file_permissions(&file, permissions),
        // Read-only means nothing for a directory, and Linux has no permissions for a link.
        _ => Ok(()),
    }
}

/// Only whether anybody may write; whether it can be executed is in the contents.
pub fn set_file_permissions(file: &File, permissions: u16) -> Result<(), Errno> {
    let mut information = FILE_BASIC_INFO::default();
    // SAFETY: the structure is the class's.
    check(unsafe {
        GetFileInformationByHandleEx(
            file.as_raw_handle(),
            FileBasicInfo,
            (&raw mut information).cast::<c_void>(),
            size_of::<FILE_BASIC_INFO>() as u32,
        )
    })?;
    let mut attributes = information.FileAttributes & !FILE_ATTRIBUTE_READONLY;
    if permissions & WRITE_PERMISSIONS == 0 {
        attributes |= FILE_ATTRIBUTE_READONLY;
    }
    if attributes == 0 {
        // Zero would mean to leave them alone.
        attributes = FILE_ATTRIBUTE_NORMAL;
    }
    let information = FILE_BASIC_INFO {
        FileAttributes: attributes,
        ..Default::default()
    };
    // SAFETY: as above.
    unsafe { set_information(file, FileBasicInfo, &information) }
}

/// Everything belongs to root here, so only that can be asked for.
pub fn check_owner(user: Option<u32>, group: Option<u32>) -> Result<(), Errno> {
    if user.unwrap_or(0) == 0 && group.unwrap_or(0) == 0 {
        Ok(())
    } else {
        Err(Errno::EPERM)
    }
}

pub fn set_times(
    path: &str,
    accessed: Option<i64>,
    modified: Option<i64>,
    root: Option<&str>,
) -> Result<(), Errno> {
    set_file_times(&open_attributes(path, root)?.0, accessed, modified)
}

pub fn set_file_times(
    file: &File,
    accessed: Option<i64>,
    modified: Option<i64>,
) -> Result<(), Errno> {
    // Zero leaves a time alone.
    let ticks = |time: Option<i64>| time.map_or(0, windows_ticks);
    let information = FILE_BASIC_INFO {
        LastAccessTime: ticks(accessed),
        LastWriteTime: ticks(modified),
        ..Default::default()
    };
    // SAFETY: the structure is the class's.
    unsafe { set_information(file, FileBasicInfo, &information) }
}

pub fn check_access(path: &str, access: FileAccess, root: Option<&str>) -> Result<(), Errno> {
    let permissions = path_metadata(path, false, root)?.permissions;
    // The program is root, which may read and search everything.
    let denied = access.write && permissions & WRITE_PERMISSIONS == 0
        || access.execute && permissions & super::disk::EXECUTE_PERMISSIONS == 0;
    if denied { Err(Errno::EACCES) } else { Ok(()) }
}

pub fn statistics(path: &str, root: Option<&str>) -> Result<FilesystemStatistics, Errno> {
    let metadata = path_metadata(path, false, root)?;
    let directory = match metadata.kind {
        FileKind::Directory => path,
        _ => path.rsplit_once('\\').ok_or(Errno::ENOENT)?.0,
    };
    let directory = wide(&format!(r"{}\", directory.trim_end_matches('\\')));
    let (mut available, mut total, mut free) = (0u64, 0u64, 0u64);
    // SAFETY: a zero-terminated string and three numbers to write.
    check(unsafe {
        GetDiskFreeSpaceExW(directory.as_ptr(), &mut available, &mut total, &mut free)
    })?;
    const BLOCK_BYTES: u64 = 4096;
    Ok(FilesystemStatistics {
        kind: NTFS_SUPER_MAGIC,
        block_bytes: BLOCK_BYTES,
        blocks: total / BLOCK_BYTES,
        free_blocks: free / BLOCK_BYTES,
        available_blocks: available / BLOCK_BYTES,
        id: metadata.device,
        longest_name: LONGEST_NAME,
        ..Default::default()
    })
}

/// The path of an open file, verbatim; an error if it has none any more.
pub fn path_of(file: &File) -> Result<String, Errno> {
    let mut buffer = vec![0u16; MAX_PATH as usize];
    loop {
        // SAFETY: the buffer is writable for the length given.
        let length = unsafe {
            GetFinalPathNameByHandleW(
                file.as_raw_handle(),
                buffer.as_mut_ptr(),
                buffer.len() as u32,
                FILE_NAME_NORMALIZED | VOLUME_NAME_DOS,
            )
        } as usize;
        match length {
            0 => return Err(last_errno()),
            // It is the size needed if there was no room.
            _ if length > buffer.len() => buffer.resize(length, 0),
            _ => return String::from_utf16(&buffer[..length]).map_err(|_| Errno::ENOENT),
        }
    }
}

#[cfg(test)]
mod tests {
    use uemulator::{HostFile, OpenOptions};

    use super::super::disk::DiskFile;
    use super::super::disk::tests::Directory;
    use super::*;

    fn exists(path: &str) -> bool {
        path_metadata(path, false, None).is_ok()
    }

    #[test]
    fn a_listing_has_names_kinds_and_inodes() {
        let directory = Directory::new("listing");
        std::fs::create_dir(directory.path("inner")).unwrap();
        const FILES: usize = 1500;
        for number in 0..FILES {
            std::fs::write(directory.path(&format!("file-{number}")), "").unwrap();
        }
        std::fs::write(directory.path("a\u{f03a}b"), "").unwrap();
        let entries = read_directory(&directory.0, None).unwrap();
        assert_eq!(entries.len(), FILES + 2);
        let find = |name: &[u8]| entries.iter().find(|entry| entry.name == name).unwrap();
        assert_eq!(find(b"inner").kind, FileKind::Directory);
        let escaped = find(b"a:b");
        assert_eq!(escaped.kind, FileKind::Regular);
        let metadata = path_metadata(&directory.path("a\u{f03a}b"), false, None).unwrap();
        assert_eq!(escaped.inode, metadata.inode);
        let file = directory.path("file-0");
        assert_eq!(read_directory(&file, None), Err(Errno::ENOTDIR));
    }

    #[test]
    fn removing_minds_what_it_is() {
        let directory = Directory::new("remove");
        let (inner, file) = (directory.path("inner"), directory.path(r"inner\file"));
        create_directory(&inner).unwrap();
        assert_eq!(create_directory(&inner), Err(Errno::EEXIST));
        std::fs::write(&file, "").unwrap();
        assert_eq!(remove(&inner, false, None), Err(Errno::EISDIR));
        assert_eq!(remove(&file, true, None), Err(Errno::ENOTDIR));
        assert_eq!(remove(&inner, true, None), Err(Errno::ENOTEMPTY));
        let open = DiskFile::open(&file, &OpenOptions::default(), None).unwrap();
        remove(&file, false, None).unwrap();
        drop(open);
        remove(&inner, true, None).unwrap();
        assert_eq!(remove(&inner, true, None), Err(Errno::ENOENT));
    }

    #[test]
    fn renaming_replaces_as_linux_does() {
        let directory = Directory::new("rename");
        let [a, b, folder, full] = ["a", "b", "folder", "full"].map(|name| directory.path(name));
        let replace = |from: &str, to: &str| rename(from, to, RenameMode::Replace, None);
        std::fs::write(&a, "a").unwrap();
        std::fs::write(&b, "b").unwrap();
        std::fs::create_dir(&folder).unwrap();
        std::fs::create_dir_all(format!(r"{full}\inner")).unwrap();
        let keep = rename(&a, &b, RenameMode::KeepExisting, None);
        assert_eq!(keep, Err(Errno::EEXIST));
        assert_eq!(
            rename(&a, &b, RenameMode::Exchange, None),
            Err(Errno::EINVAL)
        );
        replace(&a, &b).unwrap();
        assert_eq!(std::fs::read(&b).unwrap(), b"a");
        assert!(!exists(&a));
        assert_eq!(replace(&b, &folder), Err(Errno::EISDIR));
        assert_eq!(replace(&folder, &b), Err(Errno::ENOTDIR));
        assert_eq!(replace(&folder, &full), Err(Errno::ENOTEMPTY));
        replace(&full, &folder).unwrap();
        assert!(exists(&format!(r"{folder}\inner")) && !exists(&full));
        link(&b, &a).unwrap();
        replace(&a, &b).unwrap();
        assert!(exists(&a) && exists(&b), "two names of one file stay");
        assert_eq!(link(&folder, &directory.path("c")), Err(Errno::EPERM));
        assert_eq!(link(&a, &b), Err(Errno::EEXIST));
    }

    #[test]
    fn permissions_owners_and_times_can_be_set() {
        let directory = Directory::new("attributes");
        let path = directory.path("file");
        std::fs::write(&path, "").unwrap();
        let access = FileAccess {
            write: true,
            ..Default::default()
        };
        set_permissions(&path, 0o444, None).unwrap();
        assert_eq!(check_access(&path, access, None), Err(Errno::EACCES));
        set_permissions(&path, 0o600, None).unwrap();
        assert_eq!(check_access(&path, access, None), Ok(()));
        assert_eq!(check_owner(Some(0), None), Ok(()));
        assert_eq!(check_owner(Some(1000), None), Err(Errno::EPERM));
        let modified = 1_577_836_800_123_456_700;
        set_times(&path, None, Some(modified), None).unwrap();
        let metadata = path_metadata(&path, false, None).unwrap();
        assert_eq!(metadata.modified_ns, modified);
        let file = DiskFile::open(&path, &OpenOptions::default(), None).unwrap();
        file.set_times(None, Some(modified + 100)).unwrap();
        file.set_permissions(0o444).unwrap();
        let metadata = file.metadata().unwrap();
        assert_eq!(metadata.modified_ns, modified + 100);
        assert_eq!(metadata.permissions, 0o444);
        file.set_permissions(0o644).unwrap();
        let statistics = file.statistics().unwrap();
        assert!(statistics.blocks >= statistics.free_blocks && statistics.blocks > 0);
    }

    #[test]
    fn a_link_keeps_its_target_where_there_are_links() {
        let directory = Directory::new("links");
        let path = directory.path("link");
        match create_symlink(b"../some/where", &path) {
            // FAT has none.
            Err(Errno::EPERM) => assert!(!exists(&path)),
            made => {
                made.unwrap();
                let target = super::super::disk::read_link(&path, None);
                assert_eq!(target.unwrap(), b"../some/where");
                assert_eq!(create_symlink(b"x", &path), Err(Errno::EEXIST));
                remove(&path, false, None).unwrap();
            }
        }
        assert_eq!(create_symlink(b"", &path), Err(Errno::ENOENT));
    }

    #[test]
    fn a_file_knows_its_path() {
        let directory = Directory::new("path");
        let path = directory.path("File");
        let file = File::create(&path).unwrap();
        assert!(path_of(&file).unwrap().ends_with(r"\File"));
        assert!(drives().iter().any(|entry| entry.name == b"c"));
    }
}
