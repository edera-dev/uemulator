//! Linux and macOS.

use std::ffi::OsStr;
use std::fs::{File, Permissions};
use std::io::{self, Read, Write};
use std::os::fd::AsRawFd;
use std::os::unix::ffi::OsStrExt;
use std::os::unix::fs::{FileExt, MetadataExt, PermissionsExt};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant, UNIX_EPOCH};

use uemulator::{
    ClockKind, DirectoryEntry, Errno, FileAccess, FileAllocation, FileKind, FilesystemStatistics,
    HostFile, Identity, Metadata, OpenOptions, PollEvents, PollRequest, RenameMode, SeekOrigin,
    UserHost,
};
use uemulator::{HostSocket, NetworkInterface, SocketFamily, SocketKind};

use super::signals::HostSignals;
use super::stream::StreamFile;
use super::terminal::SavedTerminals;
use super::unix_errors::errno;
use super::unix_poll::poll;
use super::{clock_ns, fill_random};
use crate::user_files;
use crate::user_sockets;

/// Where people keep their files, which the program sees beside the `--sysroot`'s directories.
#[cfg(target_vendor = "apple")]
const HOST_DIRECTORIES: &[&[u8]] = &[b"Users", b"Volumes", b"private"];
#[cfg(not(target_vendor = "apple"))]
const HOST_DIRECTORIES: &[&[u8]] = &[b"home", b"root", b"mnt", b"media", b"tmp"];

pub struct StdHost {
    tree: Arc<Tree>,
    debug: bool,
    has_network: bool,
    started: Instant,
    signals: HostSignals,
    terminals: SavedTerminals,
}

/// Where the program's paths lead.
pub(super) struct Tree {
    root: PathBuf,
    /// Paths go to the host as they are.
    is_host_root: bool,
    /// What is not in `HOST_DIRECTORIES` comes from here.
    sysroot: Option<PathBuf>,
}

impl Tree {
    /// Whether the top-level directory of `relative` is the host's.
    fn is_host_path(&self, relative: &[u8]) -> bool {
        let top = relative.split(|&byte| byte == b'/').next();
        self.sysroot.is_none() || top.is_some_and(|top| HOST_DIRECTORIES.contains(&top))
    }

    fn host_path(&self, path: &[u8]) -> PathBuf {
        let relative = relative(path);
        let root = match &self.sysroot {
            Some(sysroot) if !self.is_host_path(relative) => sysroot,
            _ => &self.root,
        };
        root.join(OsStr::from_bytes(relative))
    }

    /// The program's name for the host's `path`, if it can see it.
    pub fn guest_path(&self, path: &Path) -> Option<Vec<u8>> {
        let path = path.as_os_str().as_bytes();
        (self.is_host_root && self.is_host_path(relative(path))).then(|| path.to_vec())
    }
}

impl StdHost {
    pub fn new(root: Option<PathBuf>, debug: bool) -> io::Result<Self> {
        Ok(StdHost {
            tree: Arc::new(Tree {
                is_host_root: root.is_none(),
                root: root.map_or_else(|| Ok(PathBuf::from("/")), |root| root.canonicalize())?,
                sysroot: None,
            }),
            debug,
            has_network: true,
            started: Instant::now(),
            signals: HostSignals::install()?,
            terminals: SavedTerminals::default(),
        })
    }

    pub fn sysroot(mut self, directory: &Path) -> io::Result<Self> {
        self.tree = Arc::new(Tree {
            root: self.tree.root.clone(),
            is_host_root: self.tree.is_host_root,
            sysroot: Some(directory.canonicalize()?),
        });
        Ok(self)
    }

    /// No sockets of this host's, neither internet ones nor connections to its programs.
    pub fn without_network(mut self) -> Self {
        self.has_network = false;
        self
    }

    /// Where the program starts: here, unless it cannot see here.
    pub fn working_directory(&self) -> Vec<u8> {
        let directory = std::env::current_dir().ok();
        directory
            .and_then(|directory| self.tree.guest_path(&directory))
            .unwrap_or_else(|| b"/".to_vec())
    }

    /// What the user typed for the program.
    pub fn program_path(&self, program: &OsStr) -> Vec<u8> {
        program.as_bytes().to_vec()
    }

    pub fn environment(&self) -> Vec<Vec<u8>> {
        let variables = std::env::vars_os()
            .map(|(name, value)| (name.as_bytes().to_vec(), value.as_bytes().to_vec()));
        #[cfg(target_vendor = "apple")]
        return super::environment::from_macos(variables, self.tree.is_host_root);
        #[cfg(not(target_vendor = "apple"))]
        variables
            .map(|(name, value)| [name.as_slice(), b"=", &value].concat())
            .collect()
    }

    fn host_path(&self, path: &[u8]) -> Result<PathBuf, Errno> {
        Ok(self.tree.host_path(path))
    }
}

fn relative(path: &[u8]) -> &[u8] {
    let start = path.iter().position(|&byte| byte != b'/');
    start.map_or(&[], |start| &path[start..])
}

impl UserHost for StdHost {
    fn now_ns(&self, clock: ClockKind) -> u64 {
        clock_ns(clock, self.started)
    }

    fn random(&mut self, buffer: &mut [u8]) {
        fill_random(buffer);
    }

    fn identity(&self) -> Identity {
        // SAFETY: these take no pointers but `groups`, which has room for as many as it says.
        unsafe {
            let count = libc::getgroups(0, std::ptr::null_mut()).max(0);
            let mut groups = vec![0; count as usize];
            let count = libc::getgroups(count, groups.as_mut_ptr()).max(0);
            groups.truncate(count as usize);
            Identity {
                user: libc::geteuid(),
                group: libc::getegid(),
                groups,
            }
        }
    }

    fn standard_stream(&mut self, number: u32) -> Option<Box<dyn HostFile>> {
        Some(Box::new(StreamFile::standard(
            number,
            self.tree.clone(),
            self.terminals.clone(),
        )))
    }

    fn open(&mut self, path: &[u8], options: &OpenOptions) -> Result<Box<dyn HostFile>, Errno> {
        let file = user_files::open(&self.host_path(path)?, options).map_err(errno)?;
        let kind = file.metadata().map_err(errno)?.file_type();
        if !kind.is_file() && !kind.is_dir() {
            let stream = StreamFile::owned(file, self.tree.clone(), self.terminals.clone());
            return Ok(Box::new(stream));
        }
        Ok(Box::new(DiskFile {
            file,
            seekable: kind.is_file(),
            tree: self.tree.clone(),
        }))
    }

    fn metadata(&mut self, path: &[u8], follow: bool) -> Result<Metadata, Errno> {
        let path = self.host_path(path)?;
        let metadata = if follow {
            std::fs::metadata(path)
        } else {
            std::fs::symlink_metadata(path)
        };
        Ok(convert_metadata(&metadata.map_err(errno)?))
    }

    fn read_link(&mut self, path: &[u8]) -> Result<Vec<u8>, Errno> {
        let target = std::fs::read_link(self.host_path(path)?).map_err(errno)?;
        Ok(target.as_os_str().as_encoded_bytes().to_vec())
    }

    fn read_directory(&mut self, path: &[u8]) -> Result<Vec<DirectoryEntry>, Errno> {
        let mut entries = user_files::read_directory(&self.host_path(path)?).map_err(errno)?;
        if self.tree.sysroot.is_some() && relative(path).is_empty() {
            // The sysroot's own directories of these names cannot be reached.
            entries.retain(|entry| !HOST_DIRECTORIES.contains(&entry.name.as_slice()));
            let host = user_files::read_directory(&self.tree.root).map_err(errno)?;
            let is_shown = |entry: &DirectoryEntry| HOST_DIRECTORIES.contains(&&*entry.name);
            entries.extend(host.into_iter().filter(is_shown));
        }
        Ok(entries)
    }

    fn socket(
        &mut self,
        family: SocketFamily,
        kind: SocketKind,
    ) -> Result<Box<dyn HostSocket>, Errno> {
        if !self.has_network {
            return Err(Errno::EAFNOSUPPORT);
        }
        user_sockets::open(family, kind)
    }

    fn connect_unix(
        &mut self,
        path: &[u8],
        kind: SocketKind,
    ) -> Result<Box<dyn HostSocket>, Errno> {
        if !self.has_network {
            return Err(Errno::ECONNREFUSED);
        }
        user_sockets::connect_unix(&self.host_path(path)?, kind)
    }

    fn create_socket_file(&mut self, path: &[u8], permissions: u16) -> Result<(), Errno> {
        user_sockets::create_socket_file(&self.host_path(path)?, permissions)
    }

    fn network_interfaces(&mut self) -> Vec<NetworkInterface> {
        if !self.has_network {
            return vec![NetworkInterface::loopback()];
        }
        user_sockets::network_interfaces()
    }
    fn create_directory(&mut self, path: &[u8], permissions: u16) -> Result<(), Errno> {
        user_files::create_directory(&self.host_path(path)?, permissions).map_err(errno)
    }
    fn create_special(
        &mut self,
        path: &[u8],
        kind: FileKind,
        permissions: u16,
        device: u64,
    ) -> Result<(), Errno> {
        user_files::create_special(&self.host_path(path)?, kind, permissions, device).map_err(errno)
    }
    fn remove_directory(&mut self, path: &[u8]) -> Result<(), Errno> {
        std::fs::remove_dir(self.host_path(path)?).map_err(errno)
    }
    fn remove_file(&mut self, path: &[u8]) -> Result<(), Errno> {
        std::fs::remove_file(self.host_path(path)?).map_err(errno)
    }
    fn rename(&mut self, from: &[u8], to: &[u8], mode: RenameMode) -> Result<(), Errno> {
        user_files::rename(&self.host_path(from)?, &self.host_path(to)?, mode).map_err(errno)
    }
    fn link(&mut self, from: &[u8], to: &[u8]) -> Result<(), Errno> {
        std::fs::hard_link(self.host_path(from)?, self.host_path(to)?).map_err(errno)
    }
    fn create_symlink(&mut self, target: &[u8], path: &[u8]) -> Result<(), Errno> {
        std::os::unix::fs::symlink(OsStr::from_bytes(target), self.host_path(path)?).map_err(errno)
    }
    fn set_permissions(&mut self, path: &[u8], permissions: u16) -> Result<(), Errno> {
        user_files::set_permissions(&self.host_path(path)?, permissions).map_err(errno)
    }
    fn set_owner(
        &mut self,
        path: &[u8],
        user: Option<u32>,
        group: Option<u32>,
    ) -> Result<(), Errno> {
        std::os::unix::fs::lchown(self.host_path(path)?, user, group).map_err(errno)
    }
    fn set_times(
        &mut self,
        path: &[u8],
        accessed: Option<i64>,
        modified: Option<i64>,
    ) -> Result<(), Errno> {
        user_files::set_times(&self.host_path(path)?, accessed, modified).map_err(errno)
    }
    fn check_access(&mut self, path: &[u8], access: FileAccess) -> Result<(), Errno> {
        user_files::check_access(&self.host_path(path)?, access).map_err(errno)
    }
    fn statistics(&mut self, path: &[u8]) -> Result<FilesystemStatistics, Errno> {
        user_files::statistics(&self.host_path(path)?).map_err(errno)
    }
    fn sync(&mut self) {
        // SAFETY: no arguments.
        unsafe { libc::sync() };
    }

    fn wait(&mut self, requests: &[PollRequest], timeout_ns: Option<u64>) {
        let mut entries: Vec<_> = requests
            .iter()
            .map(|request| (request.token.0 as libc::c_int, request.events))
            .collect();
        entries.push((self.signals.wake_descriptor(), PollEvents::IN));
        poll(&mut entries, timeout_ns.map(Duration::from_nanos));
    }

    fn take_signal(&mut self) -> Option<u8> {
        self.signals.take()
    }

    fn ignored_signals(&self) -> u64 {
        self.signals.ignored
    }

    fn stop(&mut self, signal: u8) -> bool {
        self.signals.stop(signal);
        true
    }

    fn log(&mut self, message: &str) {
        if self.debug {
            eprintln!("uemulator: {message}");
        }
    }
}

struct DiskFile {
    file: File,
    seekable: bool,
    tree: Arc<Tree>,
}

impl HostFile for DiskFile {
    fn read(&self, buffer: &mut [u8]) -> Result<usize, Errno> {
        (&self.file).read(buffer).map_err(errno)
    }
    fn write(&self, bytes: &[u8]) -> Result<usize, Errno> {
        (&self.file).write(bytes).map_err(errno)
    }
    fn read_at(&self, buffer: &mut [u8], offset: u64) -> Result<usize, Errno> {
        self.file.read_at(buffer, offset).map_err(errno)
    }
    fn write_at(&self, bytes: &[u8], offset: u64) -> Result<usize, Errno> {
        self.file.write_at(bytes, offset).map_err(errno)
    }
    fn is_seekable(&self) -> bool {
        self.seekable
    }
    fn metadata(&self) -> Result<Metadata, Errno> {
        Ok(convert_metadata(&self.file.metadata().map_err(errno)?))
    }
    fn set_size(&self, size: u64) -> Result<(), Errno> {
        self.file.set_len(size).map_err(errno)
    }
    fn sync(&self) -> Result<(), Errno> {
        self.file.sync_all().map_err(errno)
    }
    fn seek(&self, offset: i64, from: SeekOrigin) -> Result<u64, Errno> {
        user_files::seek(self.file.as_raw_fd(), offset, from).map_err(errno)
    }
    fn find_extent(&self, offset: u64, hole: bool) -> Result<u64, Errno> {
        user_files::find_extent(&self.file, offset, hole).map_err(errno)
    }
    fn allocate(&self, how: FileAllocation, offset: u64, length: u64) -> Result<(), Errno> {
        if let Some(result) = user_files::allocate(&self.file, how, offset, length) {
            return result.map_err(errno);
        }
        match how {
            FileAllocation::Reserve if offset + length > self.metadata()?.size => {
                self.set_size(offset + length)
            }
            FileAllocation::Reserve | FileAllocation::ReserveKeepingSize => Ok(()),
            _ => Err(Errno::EOPNOTSUPP),
        }
    }
    fn set_permissions(&self, permissions: u16) -> Result<(), Errno> {
        set_file_permissions(&self.file, permissions)
    }
    fn set_owner(&self, user: Option<u32>, group: Option<u32>) -> Result<(), Errno> {
        std::os::unix::fs::fchown(&self.file, user, group).map_err(errno)
    }
    fn set_times(&self, accessed: Option<i64>, modified: Option<i64>) -> Result<(), Errno> {
        user_files::set_file_times(&self.file, accessed, modified).map_err(errno)
    }
    fn statistics(&self) -> Result<FilesystemStatistics, Errno> {
        user_files::file_statistics(&self.file).map_err(errno)
    }
    fn reopen(&self, options: &OpenOptions) -> Result<Box<dyn HostFile>, Errno> {
        Ok(Box::new(DiskFile {
            file: user_files::reopen(&self.file, options).map_err(errno)?,
            seekable: self.seekable,
            tree: self.tree.clone(),
        }))
    }
    fn link_to(&self, path: &[u8]) -> Result<(), Errno> {
        user_files::link_to(&self.file, &self.tree.host_path(path)).map_err(errno)
    }
}

pub(super) fn set_file_permissions(file: &File, permissions: u16) -> Result<(), Errno> {
    let permissions = Permissions::from_mode(permissions as u32);
    file.set_permissions(permissions).map_err(errno)
}

pub(super) fn convert_metadata(metadata: &std::fs::Metadata) -> Metadata {
    const NS_PER_SECOND: i64 = 1_000_000_000;
    Metadata {
        kind: user_files::file_kind(metadata.file_type()),
        permissions: metadata.mode() as u16 & 0o7777,
        device: linux_device(metadata.dev()),
        inode: metadata.ino(),
        links: metadata.nlink(),
        user: metadata.uid(),
        group: metadata.gid(),
        special_device: linux_device(metadata.rdev()),
        size: metadata.size(),
        blocks: metadata.blocks(),
        accessed_ns: metadata.atime() * NS_PER_SECOND + metadata.atime_nsec(),
        modified_ns: metadata.mtime() * NS_PER_SECOND + metadata.mtime_nsec(),
        changed_ns: metadata.ctime() * NS_PER_SECOND + metadata.ctime_nsec(),
        created_ns: metadata
            .created()
            .ok()
            .and_then(|time| time.duration_since(UNIX_EPOCH).ok())
            .map(|time| time.as_nanos() as i64),
    }
}

/// A device number as Linux writes it, which is the host's own on Linux.
fn linux_device(device: u64) -> u64 {
    const LOW_MINOR: u64 = 0xff;
    const LOW_MAJOR: u64 = 0xfff;
    let device = device as libc::dev_t;
    let (major, minor) = (libc::major(device) as u64, libc::minor(device) as u64);
    (minor & LOW_MINOR)
        | (major & LOW_MAJOR) << 8
        | (minor & !LOW_MINOR) << 12
        | (major & !LOW_MAJOR) << 32
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_sysroot_leaves_the_directories_of_people_to_the_host() {
        let directory = std::env::temp_dir().canonicalize().unwrap();
        let host = StdHost::new(None, false)
            .unwrap()
            .sysroot(&directory)
            .unwrap();
        let path = |path: &[u8]| host.tree.host_path(path);
        assert_eq!(path(b"/lib64/ld.so"), directory.join("lib64/ld.so"));
        assert_eq!(path(b"/"), directory);
        let top = String::from_utf8(HOST_DIRECTORIES[0].to_vec()).unwrap();
        let mine = format!("/{top}/me/program");
        assert_eq!(path(mine.as_bytes()), Path::new(&mine));
        assert_eq!(
            path(format!("/{top}2").as_bytes()),
            directory.join(format!("{top}2"))
        );
    }

    #[test]
    #[cfg(target_os = "linux")]
    fn device_numbers_are_those_linux_reports() {
        for (major, minor) in [(1, 3), (136, 0), (253, 1), (259, 70_000), (5000, 2)] {
            let device = libc::makedev(major, minor);
            assert_eq!(linux_device(device), device);
        }
    }
}
