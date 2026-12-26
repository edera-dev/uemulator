//! Descriptors of the host with no position, or one that other programs share: the standard
//! streams, terminals and other devices.

use std::fs::File;
use std::io;
use std::mem::ManuallyDrop;
use std::os::fd::{AsRawFd, FromRawFd, RawFd};
use std::os::unix::fs::FileExt;
use std::sync::Arc;
use std::time::Duration;

use uemulator::{
    Errno, FileKind, FilesystemStatistics, HostFile, HostToken, Metadata, PollEvents, SeekOrigin,
    Terminal, TerminalChange, Termios, WindowSize,
};

use super::terminal::{self, SavedTerminals};
use super::unix::{Tree, convert_metadata, set_file_permissions};
use super::unix_errors::errno;
use super::unix_poll::poll;
use crate::user_files;

/// What a pipe that polls writable takes without blocking (PIPE_BUF on Linux; other systems
/// promise less, and have at least this much free).
const UNBLOCKED_WRITE: usize = 4096;

pub struct StreamFile {
    /// Not closed on drop if it is a standard stream.
    file: ManuallyDrop<File>,
    is_owned: bool,
    /// A regular file or a device that never makes anyone wait.
    never_blocks: bool,
    is_terminal: bool,
    tree: Arc<Tree>,
    saved: SavedTerminals,
}

impl StreamFile {
    /// The descriptor stays blocking, because other programs share it: every transfer asks first.
    pub fn standard(number: u32, tree: Arc<Tree>, saved: SavedTerminals) -> Self {
        // SAFETY: descriptors 0 to 2 stay open for the whole run and are not closed on drop.
        let file = unsafe { File::from_raw_fd(number as RawFd) };
        Self::with(file, false, tree, saved)
    }

    pub fn owned(file: File, tree: Arc<Tree>, saved: SavedTerminals) -> Self {
        Self::with(file, true, tree, saved)
    }

    fn with(file: File, is_owned: bool, tree: Arc<Tree>, saved: SavedTerminals) -> Self {
        let file = ManuallyDrop::new(file);
        let never_blocks = file
            .metadata()
            .is_ok_and(|metadata| convert_metadata(&metadata).kind == FileKind::Regular);
        StreamFile {
            never_blocks,
            is_terminal: terminal::is_terminal(file.as_raw_fd()),
            file,
            is_owned,
            tree,
            saved,
        }
    }

    fn descriptor(&self) -> RawFd {
        self.file.as_raw_fd()
    }

    fn ready(&self) -> PollEvents {
        if self.never_blocks {
            return PollEvents::IN | PollEvents::OUT;
        }
        let mut entry = [(self.descriptor(), PollEvents::IN | PollEvents::OUT)];
        poll(&mut entry, Some(Duration::ZERO));
        entry[0].1
    }

    fn check_ready(&self, events: PollEvents) -> Result<(), Errno> {
        let ended = PollEvents::HUP | PollEvents::ERR | PollEvents::NVAL;
        if self.ready().intersects(events | ended) {
            Ok(())
        } else {
            Err(Errno::EAGAIN)
        }
    }
}

impl Drop for StreamFile {
    fn drop(&mut self) {
        if self.is_owned {
            // SAFETY: nothing uses it after this.
            unsafe { ManuallyDrop::drop(&mut self.file) };
        }
    }
}

impl HostFile for StreamFile {
    fn read(&self, buffer: &mut [u8]) -> Result<usize, Errno> {
        self.check_ready(PollEvents::IN)?;
        io::Read::read(&mut &*self.file, buffer).map_err(errno)
    }

    fn write(&self, bytes: &[u8]) -> Result<usize, Errno> {
        self.check_ready(PollEvents::OUT)?;
        let limit = if self.never_blocks {
            bytes.len()
        } else {
            bytes.len().min(UNBLOCKED_WRITE)
        };
        io::Write::write(&mut &*self.file, &bytes[..limit]).map_err(errno)
    }

    fn metadata(&self) -> Result<Metadata, Errno> {
        Ok(convert_metadata(&self.file.metadata().map_err(errno)?))
    }

    fn poll(&self) -> PollEvents {
        self.ready()
    }

    fn token(&self) -> Option<HostToken> {
        Some(HostToken(self.descriptor() as u64))
    }

    fn read_at(&self, buffer: &mut [u8], offset: u64) -> Result<usize, Errno> {
        self.file.read_at(buffer, offset).map_err(errno)
    }

    fn write_at(&self, bytes: &[u8], offset: u64) -> Result<usize, Errno> {
        self.file.write_at(bytes, offset).map_err(errno)
    }

    fn set_size(&self, size: u64) -> Result<(), Errno> {
        self.file.set_len(size).map_err(errno)
    }

    fn sync(&self) -> Result<(), Errno> {
        self.file.sync_all().map_err(errno)
    }

    /// The position is shared with whoever started the emulator, as `(a; b) > file` needs.
    fn seek(&self, offset: i64, from: SeekOrigin) -> Result<u64, Errno> {
        user_files::seek(self.descriptor(), offset, from).map_err(errno)
    }

    /// Only for the standard streams: the others were opened by a path of the program's.
    fn path(&self) -> Option<Vec<u8>> {
        let path = user_files::path_of(&self.file)?;
        path.exists().then(|| self.tree.guest_path(&path))?
    }

    fn set_permissions(&self, permissions: u16) -> Result<(), Errno> {
        set_file_permissions(&self.file, permissions)
    }

    fn set_owner(&self, user: Option<u32>, group: Option<u32>) -> Result<(), Errno> {
        std::os::unix::fs::fchown(&*self.file, user, group).map_err(errno)
    }

    fn set_times(&self, accessed: Option<i64>, modified: Option<i64>) -> Result<(), Errno> {
        user_files::set_file_times(&self.file, accessed, modified).map_err(errno)
    }

    fn statistics(&self) -> Result<FilesystemStatistics, Errno> {
        user_files::file_statistics(&self.file).map_err(errno)
    }

    fn available(&self) -> Result<usize, Errno> {
        let mut count: libc::c_int = 0;
        // SAFETY: FIONREAD writes one int.
        let result = unsafe { libc::ioctl(self.descriptor(), libc::FIONREAD, &mut count) };
        if result != 0 {
            return Err(errno(io::Error::last_os_error()));
        }
        Ok(count as usize)
    }

    fn terminal(&self) -> Option<&dyn Terminal> {
        self.is_terminal.then_some(self as &dyn Terminal)
    }
}

impl Terminal for StreamFile {
    fn attributes(&self) -> Result<Termios, Errno> {
        terminal::attributes(self.descriptor())
    }

    fn set_attributes(&self, attributes: &Termios, when: TerminalChange) -> Result<(), Errno> {
        self.saved
            .set_attributes(self.descriptor(), attributes, when)
    }

    fn window_size(&self) -> Result<WindowSize, Errno> {
        terminal::window_size(self.descriptor())
    }

    fn set_window_size(&self, size: WindowSize) -> Result<(), Errno> {
        terminal::set_window_size(self.descriptor(), size)
    }

    fn flush(&self, input: bool, output: bool) -> Result<(), Errno> {
        terminal::flush(self.descriptor(), input, output)
    }

    fn pause_output(&self, pause: bool) -> Result<(), Errno> {
        terminal::pause_output(self.descriptor(), pause)
    }
}
