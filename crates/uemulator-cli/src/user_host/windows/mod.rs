//! Windows: the drives are `/c`, `/d` and so on, and names that Windows does not allow are escaped
//! (`windows_names`). Paths of a server (`\\server\share`) have no name in the guest.

mod directory;
mod disk;
mod errors;
mod stream;

use std::ffi::{OsStr, OsString};
use std::io;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};

use uemulator::{
    ClockKind, DirectoryEntry, Errno, FileAccess, FilesystemStatistics, HostFile, Metadata,
    OpenOptions, PollRequest, RenameMode, UserHost,
};

use super::windows_names::{NameError, components, drive_directory, drive_letter, join, to_guest};
use super::{clock_ns, environment, fill_random};
use disk::{DiskFile, DriveList, path_metadata};
use stream::{Console, StandardStream};

/// Windows has no name for it.
const CONTROLLING_TERMINAL: &[u8] = b"/dev/tty";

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

    /// There is none yet.
    pub fn without_network(self) -> Self {
        self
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

impl StdHost {
    /// The path for a call that changes something, which the list of drives cannot be.
    fn changeable(&self, path: &[u8]) -> Result<String, Errno> {
        match self.place(path)? {
            Place::DriveList => Err(Errno::EROFS),
            Place::Disk(path) => Ok(path),
        }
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
        Some(Box::new(stream.with_paths(self.has_drives)))
    }

    fn open(&mut self, path: &[u8], options: &OpenOptions) -> Result<Box<dyn HostFile>, Errno> {
        if path == CONTROLLING_TERMINAL {
            let terminal = StandardStream::new(stream::CONSOLE_NUMBER, &mut self.console);
            return Ok(Box::new(terminal.ok_or(Errno::ENXIO)?));
        }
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

    fn read_directory(&mut self, path: &[u8]) -> Result<Vec<DirectoryEntry>, Errno> {
        let mut entries = match self.place(path)? {
            Place::DriveList => return Ok(directory::drives()),
            Place::Disk(path) => directory::read_directory(&path, self.link_root())?,
        };
        if self.has_drives && components(path).is_empty() {
            // The sysroot's own directories of such names cannot be reached.
            entries.retain(|entry| drive_letter(&entry.name).is_none());
            entries.extend(directory::drives());
        }
        Ok(entries)
    }

    fn create_directory(&mut self, path: &[u8], _permissions: u16) -> Result<(), Errno> {
        match self.place(path)? {
            Place::DriveList => Err(Errno::EEXIST),
            Place::Disk(path) => directory::create_directory(&path),
        }
    }

    fn remove_directory(&mut self, path: &[u8]) -> Result<(), Errno> {
        directory::remove(&self.changeable(path)?, true, self.link_root())
    }

    fn remove_file(&mut self, path: &[u8]) -> Result<(), Errno> {
        directory::remove(&self.changeable(path)?, false, self.link_root())
    }

    fn rename(&mut self, from: &[u8], to: &[u8], mode: RenameMode) -> Result<(), Errno> {
        let (from, to) = (self.changeable(from)?, self.changeable(to)?);
        directory::rename(&from, &to, mode, self.link_root())
    }

    fn link(&mut self, from: &[u8], to: &[u8]) -> Result<(), Errno> {
        directory::link(&self.changeable(from)?, &self.changeable(to)?)
    }

    fn create_symlink(&mut self, target: &[u8], path: &[u8]) -> Result<(), Errno> {
        directory::create_symlink(target, &self.changeable(path)?)
    }

    fn set_permissions(&mut self, path: &[u8], permissions: u16) -> Result<(), Errno> {
        directory::set_permissions(&self.changeable(path)?, permissions, self.link_root())
    }

    fn set_owner(
        &mut self,
        path: &[u8],
        user: Option<u32>,
        group: Option<u32>,
    ) -> Result<(), Errno> {
        path_metadata(&self.changeable(path)?, false, self.link_root())?;
        directory::check_owner(user, group)
    }

    fn set_times(
        &mut self,
        path: &[u8],
        accessed: Option<i64>,
        modified: Option<i64>,
    ) -> Result<(), Errno> {
        let path = self.changeable(path)?;
        directory::set_times(&path, accessed, modified, self.link_root())
    }

    fn check_access(&mut self, path: &[u8], access: FileAccess) -> Result<(), Errno> {
        match self.place(path)? {
            Place::DriveList if access.write => Err(Errno::EROFS),
            Place::DriveList => Ok(()),
            Place::Disk(path) => directory::check_access(&path, access, self.link_root()),
        }
    }

    fn statistics(&mut self, path: &[u8]) -> Result<FilesystemStatistics, Errno> {
        match self.place(path)? {
            // Of no size.
            Place::DriveList => Ok(FilesystemStatistics::default()),
            Place::Disk(path) => directory::statistics(&path, self.link_root()),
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
