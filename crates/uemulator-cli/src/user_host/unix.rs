//! Linux and macOS.

use std::ffi::OsStr;
use std::fs::{File, OpenOptions as StdOpenOptions};
use std::io::{self, Read, Write};
use std::os::fd::BorrowedFd;
use std::os::unix::ffi::OsStrExt;
use std::os::unix::fs::{FileExt, FileTypeExt, MetadataExt, OpenOptionsExt};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use uemulator::{
    ClockKind, Errno, FileKind, HostFile, HostToken, Metadata, OpenOptions, PollEvents,
    PollRequest, UserHost,
};

use super::unix_errors::errno;
use super::unix_poll::poll;
use super::{clock_ns, fill_random};

/// Where people keep their files, which the program sees beside the `--sysroot`'s directories.
#[cfg(target_vendor = "apple")]
const HOST_DIRECTORIES: &[&[u8]] = &[b"Users", b"Volumes", b"private"];
#[cfg(not(target_vendor = "apple"))]
const HOST_DIRECTORIES: &[&[u8]] = &[b"home", b"root", b"mnt", b"media", b"tmp"];

pub struct StdHost {
    root: PathBuf,
    /// Paths go to the host as they are.
    is_host_root: bool,
    /// What is not in `HOST_DIRECTORIES` comes from here.
    sysroot: Option<PathBuf>,
    debug: bool,
    started: Instant,
}

impl StdHost {
    pub fn new(root: Option<PathBuf>, debug: bool) -> io::Result<Self> {
        Ok(StdHost {
            is_host_root: root.is_none(),
            root: root.map_or_else(|| Ok(PathBuf::from("/")), |root| root.canonicalize())?,
            sysroot: None,
            debug,
            started: Instant::now(),
        })
    }

    pub fn sysroot(mut self, directory: &Path) -> io::Result<Self> {
        self.sysroot = Some(directory.canonicalize()?);
        Ok(self)
    }

    /// Whether the top-level directory of `relative` is the host's.
    fn is_host_path(&self, relative: &[u8]) -> bool {
        let top = relative.split(|&byte| byte == b'/').next();
        self.sysroot.is_none() || top.is_some_and(|top| HOST_DIRECTORIES.contains(&top))
    }

    /// Where the program starts: here, unless it cannot see here.
    pub fn working_directory(&self) -> Vec<u8> {
        let directory = std::env::current_dir().ok();
        directory
            .map(|directory| directory.as_os_str().as_bytes().to_vec())
            .filter(|path| self.is_host_root && self.is_host_path(relative(path)))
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
        return super::environment::from_macos(variables, self.is_host_root);
        #[cfg(not(target_vendor = "apple"))]
        variables
            .map(|(name, value)| [name.as_slice(), b"=", &value].concat())
            .collect()
    }

    fn host_path(&self, path: &[u8]) -> Result<PathBuf, Errno> {
        let relative = relative(path);
        let root = match &self.sysroot {
            Some(sysroot) if !self.is_host_path(relative) => sysroot,
            _ => &self.root,
        };
        Ok(root.join(OsStr::from_bytes(relative)))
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

    fn standard_stream(&mut self, number: u32) -> Option<Box<dyn HostFile>> {
        Some(Box::new(StandardStream { number }))
    }

    fn open(&mut self, path: &[u8], options: &OpenOptions) -> Result<Box<dyn HostFile>, Errno> {
        let path = self.host_path(path)?;
        let mut open = StdOpenOptions::new();
        open.read(options.read || !options.write)
            .write(options.write)
            .truncate(options.truncate && options.write)
            .create(options.create && options.write)
            .create_new(options.create && options.write && options.exclusive);
        let mut flags = 0;
        if options.directory {
            flags |= libc::O_DIRECTORY;
        }
        if options.no_follow {
            flags |= libc::O_NOFOLLOW;
        }
        open.mode(options.permissions as u32).custom_flags(flags);
        let file = open.open(path).map_err(errno)?;
        let seekable = file.metadata().map_err(errno)?.is_file();
        Ok(Box::new(DiskFile { file, seekable }))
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

    fn wait(&mut self, requests: &[PollRequest], timeout_ns: Option<u64>) {
        let mut entries: Vec<_> = requests
            .iter()
            .map(|request| (request.token.0 as libc::c_int, request.events))
            .collect();
        poll(&mut entries, timeout_ns.map(Duration::from_nanos));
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
}

struct StandardStream {
    number: u32,
}

impl StandardStream {
    /// Readiness of this moment. The descriptor itself stays blocking: other programs share it.
    fn ready(&self) -> PollEvents {
        let wanted = PollEvents::IN | PollEvents::OUT;
        let mut entry = [(self.number as libc::c_int, wanted)];
        poll(&mut entry, Some(Duration::ZERO));
        entry[0].1
    }
}

impl HostFile for StandardStream {
    fn read(&self, buffer: &mut [u8]) -> Result<usize, Errno> {
        if !self
            .ready()
            .intersects(PollEvents::IN | PollEvents::HUP | PollEvents::ERR)
        {
            return Err(Errno::EAGAIN);
        }
        // `std`'s stdin buffers, which would make `ready` lie.
        // SAFETY: `buffer` is writable for its length.
        let count = unsafe {
            libc::read(
                self.number as libc::c_int,
                buffer.as_mut_ptr().cast(),
                buffer.len(),
            )
        };
        usize::try_from(count).map_err(|_| errno(io::Error::last_os_error()))
    }
    fn write(&self, bytes: &[u8]) -> Result<usize, Errno> {
        let result = match self.number {
            2 => io::stderr().write(bytes),
            _ => {
                let mut stdout = io::stdout();
                stdout
                    .write(bytes)
                    .and_then(|count| stdout.flush().map(|()| count))
            }
        };
        result.map_err(errno)
    }
    fn metadata(&self) -> Result<Metadata, Errno> {
        // SAFETY: descriptors 0 to 2 stay open for the whole run.
        let descriptor = unsafe { BorrowedFd::borrow_raw(self.number as libc::c_int) };
        let file = File::from(descriptor.try_clone_to_owned().map_err(errno)?);
        Ok(convert_metadata(&file.metadata().map_err(errno)?))
    }
    fn poll(&self) -> PollEvents {
        self.ready()
    }
    fn token(&self) -> Option<HostToken> {
        Some(HostToken(self.number as u64))
    }
}

fn convert_metadata(metadata: &std::fs::Metadata) -> Metadata {
    const NS_PER_SECOND: i64 = 1_000_000_000;
    let kind = metadata.file_type();
    Metadata {
        kind: if kind.is_dir() {
            FileKind::Directory
        } else if kind.is_symlink() {
            FileKind::Symlink
        } else if kind.is_char_device() {
            FileKind::CharacterDevice
        } else if kind.is_block_device() {
            FileKind::BlockDevice
        } else if kind.is_fifo() {
            FileKind::Fifo
        } else if kind.is_socket() {
            FileKind::Socket
        } else {
            FileKind::Regular
        },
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
        let path = |path: &[u8]| host.host_path(path).unwrap();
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
