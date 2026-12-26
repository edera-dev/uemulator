//! Descriptors of the host with no position, or one that other programs share: the standard
//! streams, terminals and other devices.

use std::fs::File;
use std::io;
use std::mem::ManuallyDrop;
use std::os::fd::{AsRawFd, FromRawFd, RawFd};

use uemulator::{
    Errno, FileKind, HostFile, HostToken, Metadata, PollEvents, Terminal, TerminalChange, Termios,
    WindowSize,
};

use super::terminal::{self, SavedTerminals};
use super::unix::{convert_metadata, errno};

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
    saved: SavedTerminals,
}

impl StreamFile {
    /// The descriptor stays blocking, because other programs share it: every transfer asks first.
    pub fn standard(number: u32, saved: SavedTerminals) -> Self {
        // SAFETY: descriptors 0 to 2 stay open for the whole run and are not closed on drop.
        let file = unsafe { File::from_raw_fd(number as RawFd) };
        Self::with(file, false, saved)
    }

    pub fn owned(file: File, saved: SavedTerminals) -> Self {
        Self::with(file, true, saved)
    }

    fn with(file: File, is_owned: bool, saved: SavedTerminals) -> Self {
        let file = ManuallyDrop::new(file);
        let never_blocks = file
            .metadata()
            .is_ok_and(|metadata| convert_metadata(&metadata).kind == FileKind::Regular);
        StreamFile {
            never_blocks,
            is_terminal: terminal::is_terminal(file.as_raw_fd()),
            file,
            is_owned,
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
        let mut entry = libc::pollfd {
            fd: self.descriptor(),
            events: libc::POLLIN | libc::POLLOUT,
            revents: 0,
        };
        // SAFETY: one live `pollfd`.
        unsafe { libc::poll(&mut entry, 1, 0) };
        PollEvents(entry.revents as u16)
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
