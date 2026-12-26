//! Windows. TODO(hosts): everything that `std` does not offer.

use std::ffi::OsStr;
use std::fs::{File, OpenOptions as StdOpenOptions};
use std::io::{self, Read, Write};
use std::os::windows::fs::FileExt;
use std::path::PathBuf;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use uemulator::{
    ClockKind, Errno, FileKind, HostFile, HostToken, Metadata, OpenOptions, PollEvents,
    PollRequest, UserHost,
};

use super::{clock_ns, fill_random};

pub struct StdHost {
    root: PathBuf,
    debug: bool,
    started: Instant,
}

impl StdHost {
    pub fn new(root: Option<PathBuf>, debug: bool) -> io::Result<Self> {
        Ok(StdHost {
            root: root.map_or_else(|| Ok(PathBuf::from("/")), |root| root.canonicalize())?,
            debug,
            started: Instant::now(),
        })
    }

    /// TODO(hosts): there are no sockets of the host's yet, so nothing to cut off.
    pub fn without_network(self) -> Self {
        self
    }

    pub fn working_directory(&self) -> Vec<u8> {
        b"/".to_vec()
    }

    fn host_path(&self, path: &[u8]) -> Result<PathBuf, Errno> {
        let path = std::str::from_utf8(path).map_err(|_| Errno::ENOENT)?;
        Ok(self.root.join(OsStr::new(path.trim_start_matches('/'))))
    }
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
        let file = StdOpenOptions::new()
            .read(options.read || !options.write)
            .write(options.write)
            .truncate(options.truncate && options.write)
            .create(options.create && options.write)
            .create_new(options.create && options.write && options.exclusive)
            .open(self.host_path(path)?)
            .map_err(errno)?;
        Ok(Box::new(DiskFile { file }))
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
        if requests.is_empty()
            && let Some(timeout) = timeout_ns
        {
            std::thread::sleep(Duration::from_nanos(timeout));
        }
    }

    fn log(&mut self, message: &str) {
        if self.debug {
            eprintln!("uemulator: {message}");
        }
    }
}

struct DiskFile {
    file: File,
}

impl HostFile for DiskFile {
    fn read(&self, buffer: &mut [u8]) -> Result<usize, Errno> {
        (&self.file).read(buffer).map_err(errno)
    }
    fn write(&self, bytes: &[u8]) -> Result<usize, Errno> {
        (&self.file).write(bytes).map_err(errno)
    }
    fn read_at(&self, buffer: &mut [u8], offset: u64) -> Result<usize, Errno> {
        self.file.seek_read(buffer, offset).map_err(errno)
    }
    fn write_at(&self, bytes: &[u8], offset: u64) -> Result<usize, Errno> {
        self.file.seek_write(bytes, offset).map_err(errno)
    }
    fn is_seekable(&self) -> bool {
        true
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

impl HostFile for StandardStream {
    fn read(&self, buffer: &mut [u8]) -> Result<usize, Errno> {
        io::stdin().read(buffer).map_err(errno)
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
        Ok(Metadata {
            kind: FileKind::CharacterDevice,
            permissions: 0o620,
            ..Default::default()
        })
    }
    fn token(&self) -> Option<HostToken> {
        Some(HostToken(self.number as u64))
    }
    fn poll(&self) -> PollEvents {
        PollEvents::IN | PollEvents::OUT
    }
}

fn convert_metadata(metadata: &std::fs::Metadata) -> Metadata {
    let ns = |time: io::Result<SystemTime>| {
        time.ok()
            .and_then(|time| time.duration_since(UNIX_EPOCH).ok())
            .map_or(0, |time| time.as_nanos() as i64)
    };
    const SECTOR: u64 = 512;
    Metadata {
        kind: if metadata.is_dir() {
            FileKind::Directory
        } else if metadata.is_symlink() {
            FileKind::Symlink
        } else {
            FileKind::Regular
        },
        permissions: 0o755,
        links: 1,
        size: metadata.len(),
        blocks: metadata.len().div_ceil(SECTOR),
        accessed_ns: ns(metadata.accessed()),
        modified_ns: ns(metadata.modified()),
        changed_ns: ns(metadata.modified()),
        ..Default::default()
    }
}

fn errno(error: io::Error) -> Errno {
    match error.kind() {
        io::ErrorKind::NotFound => Errno::ENOENT,
        io::ErrorKind::PermissionDenied => Errno::EACCES,
        io::ErrorKind::AlreadyExists => Errno::EEXIST,
        _ => Errno::EIO,
    }
}
