//! Windows: the drives are `/c`, `/d` and so on, and names that Windows does not allow are escaped
//! (`windows_names`). Paths of a server (`\\server\share`) have no name in the guest.

mod disk;
mod errors;
mod stream;

use std::ffi::{OsStr, OsString};
use std::io;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};

use uemulator::{ClockKind, Errno, HostFile, Metadata, OpenOptions, PollRequest, UserHost};

use super::windows_names::{NameError, components, drive_directory, drive_letter, join, to_guest};
use super::{clock_ns, environment, fill_random};
use disk::{DiskFile, DriveList, path_metadata};
use stream::{Console, StandardStream};

pub struct StdHost {
    /// A verbatim path: all the program sees, or with `has_drives` what is not on a drive.
    root: Option<String>,
    has_drives: bool,
    console: Option<Arc<Console>>,
    debug: bool,
    started: Instant,
}

/// Where a guest path leads.
enum Place {
    /// `/` when nothing but the drives is there.
    DriveList,
    Disk(String),
}

impl StdHost {
    pub fn new(root: Option<PathBuf>, debug: bool) -> io::Result<Self> {
        Ok(StdHost {
            has_drives: root.is_none(),
            root: root.map(|root| directory_text(&root)).transpose()?,
            console: None,
            debug,
            started: Instant::now(),
        })
    }

    /// Everything but the drives comes from `directory`.
    pub fn sysroot(mut self, directory: &Path) -> io::Result<Self> {
        self.root = Some(directory_text(directory)?);
        Ok(self)
    }

    pub fn working_directory(&self) -> Vec<u8> {
        let directory = std::env::current_dir().ok();
        directory
            .filter(|_| self.has_drives)
            .and_then(|directory| to_guest(directory.to_str()?, None))
            .unwrap_or_else(|| b"/".to_vec())
    }

    /// What the user typed for the program, which may be a Windows path.
    pub fn program_path(&self, program: &OsStr) -> Vec<u8> {
        let program = program.to_string_lossy();
        if let Some(path) = to_guest(&program, None).filter(|_| self.has_drives) {
            return path;
        }
        program.replace('\\', "/").into_bytes()
    }

    pub fn environment(&self) -> Vec<Vec<u8>> {
        let variables = std::env::vars_os().map(|(name, value)| {
            let text = |text: OsString| text.to_string_lossy().into_owned();
            (text(name), text(value))
        });
        environment::from_windows(variables, self.has_drives)
    }

    /// The directory whose files' names in absolute links are the guest's own.
    fn link_root(&self) -> Option<&str> {
        self.root.as_deref().filter(|_| !self.has_drives)
    }

    fn place(&self, path: &[u8]) -> Result<Place, Errno> {
        let names = components(path);
        let drive = names.first().filter(|_| self.has_drives);
        let drive = drive.and_then(|name| drive_letter(name));
        let joined = match (drive, &self.root) {
            (Some(letter), _) => join(&drive_directory(letter), &names[1..]),
            (None, Some(root)) => join(root, &names),
            (None, None) if names.is_empty() => return Ok(Place::DriveList),
            (None, None) => return Err(Errno::ENOENT),
        };
        joined.map(Place::Disk).map_err(|error| match error {
            NameError::TooLong => Errno::ENAMETOOLONG,
            NameError::Invalid => Errno::EINVAL,
        })
    }
}

fn directory_text(directory: &Path) -> io::Result<String> {
    let directory = directory.canonicalize()?;
    let text = directory.to_str().map(str::to_string);
    text.ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "not Unicode"))
}

impl UserHost for StdHost {
    fn now_ns(&self, clock: ClockKind) -> u64 {
        clock_ns(clock, self.started)
    }

    fn random(&mut self, buffer: &mut [u8]) {
        fill_random(buffer);
    }

    fn standard_stream(&mut self, number: u32) -> Option<Box<dyn HostFile>> {
        let stream = StandardStream::new(number, &mut self.console)?;
        Some(Box::new(stream))
    }

    fn open(&mut self, path: &[u8], options: &OpenOptions) -> Result<Box<dyn HostFile>, Errno> {
        match self.place(path)? {
            Place::DriveList if options.write || options.create => Err(Errno::EISDIR),
            Place::DriveList => Ok(Box::new(DriveList)),
            Place::Disk(path) => {
                let file = DiskFile::open(&path, options, self.link_root())?;
                Ok(Box::new(file))
            }
        }
    }

    fn metadata(&mut self, path: &[u8], follow: bool) -> Result<Metadata, Errno> {
        match self.place(path)? {
            Place::DriveList => Ok(DriveList::metadata()),
            Place::Disk(path) => path_metadata(&path, follow, self.link_root()),
        }
    }

    fn read_link(&mut self, path: &[u8]) -> Result<Vec<u8>, Errno> {
        match self.place(path)? {
            Place::DriveList => Err(Errno::EINVAL),
            Place::Disk(path) => disk::read_link(&path, self.link_root()),
        }
    }

    fn wait(&mut self, requests: &[PollRequest], timeout_ns: Option<u64>) {
        let timeout = timeout_ns.map(Duration::from_nanos);
        stream::wait(requests, &mut self.console, timeout);
    }

    fn log(&mut self, message: &str) {
        if self.debug {
            eprintln!("uemulator: {message}");
        }
    }
}
