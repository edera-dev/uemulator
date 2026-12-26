//! The program's descriptors 0 to 2: a console, a pipe or a file, none of which blocks here.

use std::fs::{File, OpenOptions as StdOpenOptions};
use std::os::windows::io::AsRawHandle;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use uemulator::{Errno, FileKind, HostFile, HostToken, Metadata, PollEvents, PollRequest};
use windows_sys::Win32::Foundation::{
    ERROR_BROKEN_PIPE, ERROR_HANDLE_EOF, GetLastError, HANDLE, INVALID_HANDLE_VALUE,
};
use windows_sys::Win32::Storage::FileSystem::{
    FILE_TYPE_DISK, FILE_TYPE_PIPE, GetFileType, ReadFile, WriteFile,
};
use windows_sys::Win32::System::Console::*;
use windows_sys::Win32::System::Pipes::PeekNamedPipe;
use windows_sys::Win32::System::Threading::WaitForSingleObject;
use windows_sys::Win32::UI::Input::KeyboardAndMouse::VK_MENU;

use super::disk::handle_metadata;
use super::errors::{check, last_errno};
use crate::user_host::console_text::{LineEditor, Utf8Decoder};

const STREAMS: [STD_HANDLE; 3] = [STD_INPUT_HANDLE, STD_OUTPUT_HANDLE, STD_ERROR_HANDLE];
/// Linux's device numbers of `/dev/pts/0` and `/dev/null`.
const TERMINAL_DEVICE: u64 = 0x8800;
const NULL_DEVICE: u64 = 0x103;
const TERMINAL_PERMISSIONS: u16 = 0o620;
const PIPE_PERMISSIONS: u16 = 0o600;
const NULL_PERMISSIONS: u16 = 0o666;
const INPUT_RECORDS: usize = 64;
/// UTF-16 units; the console refuses very long writes.
const CONSOLE_WRITE_UNITS: usize = 8192;
/// Nothing tells when a pipe has data, so it is looked at, less often the longer it is quiet.
const SHORTEST_PIPE_CHECK: Duration = Duration::from_millis(1);
const LONGEST_PIPE_CHECK: Duration = Duration::from_millis(16);

/// A handle of this process that stays open for the whole run.
#[derive(Clone, Copy)]
struct StandardHandle(HANDLE);

// SAFETY: a handle is a number; Windows lets every thread use it.
unsafe impl Send for StandardHandle {}
// SAFETY: as above.
unsafe impl Sync for StandardHandle {}

fn standard_handle(number: u32) -> Option<StandardHandle> {
    // SAFETY: takes a number and returns one.
    let handle = unsafe { GetStdHandle(*STREAMS.get(number as usize)?) };
    (!handle.is_null() && handle != INVALID_HANDLE_VALUE).then_some(StandardHandle(handle))
}

fn console_mode(handle: HANDLE) -> Option<CONSOLE_MODE> {
    let mut mode = 0;
    // SAFETY: fails for a handle that is no console's.
    (unsafe { GetConsoleMode(handle, &mut mode) } != 0).then_some(mode)
}

/// The console this process is attached to, as Linux's terminal.
pub struct Console {
    input: File,
    output: File,
    input_mode: CONSOLE_MODE,
    output_mode: CONSOLE_MODE,
    state: Mutex<ConsoleState>,
}

#[derive(Default)]
struct ConsoleState {
    /// The input mode is ours. Left alone until the program wants input.
    is_reading: bool,
    editor: LineEditor,
    /// The first half of a character beyond the basic plane.
    surrogate: Option<u16>,
    written: Utf8Decoder,
}

impl Console {
    pub fn open() -> Option<Self> {
        let open = |name| StdOpenOptions::new().read(true).write(true).open(name).ok();
        let (input, output) = (open("CONIN$")?, open("CONOUT$")?);
        let input_mode = console_mode(input.as_raw_handle())?;
        let output_mode = console_mode(output.as_raw_handle())?;
        let sequences = ENABLE_PROCESSED_OUTPUT | ENABLE_VIRTUAL_TERMINAL_PROCESSING;
        // Consoles before Windows 10 have no escape sequences; the text still comes out.
        // SAFETY: an open console handle.
        unsafe { SetConsoleMode(output.as_raw_handle(), output_mode | sequences) };
        Some(Console {
            input,
            output,
            input_mode,
            output_mode,
            state: Mutex::default(),
        })
    }

    /// Takes the keys that were pressed, and says whether there is something to read.
    fn is_ready(&self) -> bool {
        let mut state = self.state.lock().unwrap();
        self.collect_input(&mut state);
        state.editor.is_ready()
    }

    fn collect_input(&self, state: &mut ConsoleState) {
        let handle = self.input.as_raw_handle();
        if !state.is_reading {
            // Lines are edited here: a read in Windows' line mode blocks until there is one.
            let changed = ENABLE_LINE_INPUT | ENABLE_ECHO_INPUT;
            let mode = self.input_mode & !changed | ENABLE_PROCESSED_INPUT;
            // SAFETY: an open console handle.
            unsafe { SetConsoleMode(handle, mode) };
            state.is_reading = true;
        }
        loop {
            let mut waiting = 0;
            let mut records = [INPUT_RECORD::default(); INPUT_RECORDS];
            let mut count = 0;
            // SAFETY: the array has the length given. The read does not block, for there is input.
            let got = unsafe {
                PeekConsoleInputW(handle, records.as_mut_ptr(), 1, &mut waiting) != 0
                    && waiting > 0
                    && ReadConsoleInputW(
                        handle,
                        records.as_mut_ptr(),
                        records.len() as u32,
                        &mut count,
                    ) != 0
            };
            if !got {
                return;
            }
            for record in &records[..count as usize] {
                self.take_record(state, record);
            }
        }
    }

    fn take_record(&self, state: &mut ConsoleState, record: &INPUT_RECORD) {
        if record.EventType as u32 != KEY_EVENT {
            return;
        }
        // SAFETY: the type says which member is there, and every bit pattern is a `u16`.
        let (key, unit) = unsafe {
            let key = record.Event.KeyEvent;
            (key, key.uChar.UnicodeChar)
        };
        // Alt and a number on the keypad gives its character when Alt goes up.
        let is_typed = key.bKeyDown != 0 || key.wVirtualKeyCode == VK_MENU;
        if !is_typed || unit == 0 {
            return;
        }
        let units = state.surrogate.take().into_iter().chain([unit]);
        for character in char::decode_utf16(units) {
            match character {
                Ok(character) => {
                    for _ in 0..key.wRepeatCount.max(1) {
                        let echo = state.editor.type_character(character);
                        // Nobody to tell that the echo failed.
                        let _ = self.show(&echo);
                    }
                }
                // The first half; without the second it was nothing.
                Err(_) => state.surrogate = Some(unit).filter(|unit| unit & !0x3ff == 0xd800),
            }
        }
    }

    fn show(&self, text: &str) -> Result<(), Errno> {
        let units: Vec<u16> = text.encode_utf16().collect();
        let mut rest = units.as_slice();
        while !rest.is_empty() {
            let mut written = 0;
            // SAFETY: the pointer and the length are those of a live slice.
            check(unsafe {
                WriteConsoleW(
                    self.output.as_raw_handle(),
                    rest.as_ptr(),
                    rest.len().min(CONSOLE_WRITE_UNITS) as u32,
                    &mut written,
                    std::ptr::null(),
                )
            })?;
            if written == 0 {
                return Err(Errno::EIO);
            }
            rest = &rest[written as usize..];
        }
        Ok(())
    }

    fn write(&self, bytes: &[u8]) -> Result<usize, Errno> {
        let text = self.state.lock().unwrap().written.decode(bytes);
        self.show(&text)?;
        Ok(bytes.len())
    }

    fn read(&self, buffer: &mut [u8]) -> Result<usize, Errno> {
        let mut state = self.state.lock().unwrap();
        self.collect_input(&mut state);
        state.editor.read(buffer).ok_or(Errno::EAGAIN)
    }
}

impl Drop for Console {
    fn drop(&mut self) {
        // SAFETY: open console handles, and modes they had.
        unsafe {
            if self.state.get_mut().is_ok_and(|state| state.is_reading) {
                SetConsoleMode(self.input.as_raw_handle(), self.input_mode);
            }
            SetConsoleMode(self.output.as_raw_handle(), self.output_mode);
        }
    }
}

enum StreamKind {
    Console(Arc<Console>),
    Pipe,
    Disk,
    /// `NUL` and devices nobody can wait for.
    Other,
}

pub struct StandardStream {
    number: u32,
    handle: StandardHandle,
    kind: StreamKind,
}

impl StandardStream {
    /// `None` if this process was started without it.
    pub fn new(number: u32, console: &mut Option<Arc<Console>>) -> Option<Self> {
        let handle = standard_handle(number)?;
        // SAFETY: an open handle.
        let kind = match unsafe { GetFileType(handle.0) } {
            FILE_TYPE_PIPE => StreamKind::Pipe,
            FILE_TYPE_DISK => StreamKind::Disk,
            _ if console_mode(handle.0).is_some() => {
                if console.is_none() {
                    *console = Console::open().map(Arc::new);
                }
                StreamKind::Console(console.clone()?)
            }
            _ => StreamKind::Other,
        };
        Some(StandardStream {
            number,
            handle,
            kind,
        })
    }

    fn read_handle(&self, buffer: &mut [u8]) -> Result<usize, Errno> {
        let mut count = 0;
        // SAFETY: the buffer is writable for the length given.
        let result = unsafe {
            ReadFile(
                self.handle.0,
                buffer.as_mut_ptr(),
                u32::try_from(buffer.len()).unwrap_or(u32::MAX),
                &mut count,
                std::ptr::null_mut(),
            )
        };
        if result == 0 {
            // SAFETY: reads a variable of this thread.
            return match unsafe { GetLastError() } {
                ERROR_BROKEN_PIPE | ERROR_HANDLE_EOF => Ok(0),
                _ => Err(last_errno()),
            };
        }
        Ok(count as usize)
    }
}

enum PipeState {
    /// Holds this many bytes.
    Open(usize),
    Ended,
    /// The writing end, or a socket. Reading may block.
    Opaque,
}

fn peek_pipe(handle: HANDLE) -> PipeState {
    let mut available = 0;
    let none = std::ptr::null_mut();
    // SAFETY: only the count is asked for.
    let result =
        unsafe { PeekNamedPipe(handle, std::ptr::null_mut(), 0, none, &mut available, none) };
    // SAFETY: reads a variable of this thread.
    match (result, unsafe { GetLastError() }) {
        (0, ERROR_BROKEN_PIPE) => PipeState::Ended,
        (0, _) => PipeState::Opaque,
        _ => PipeState::Open(available as usize),
    }
}

impl HostFile for StandardStream {
    fn read(&self, buffer: &mut [u8]) -> Result<usize, Errno> {
        if buffer.is_empty() {
            return Ok(0);
        }
        match &self.kind {
            StreamKind::Console(console) => console.read(buffer),
            StreamKind::Pipe => match peek_pipe(self.handle.0) {
                PipeState::Ended => Ok(0),
                PipeState::Open(0) => Err(Errno::EAGAIN),
                PipeState::Open(available) => {
                    let length = buffer.len().min(available);
                    self.read_handle(&mut buffer[..length])
                }
                PipeState::Opaque => self.read_handle(buffer),
            },
            _ => self.read_handle(buffer),
        }
    }

    /// A full pipe makes this wait for its reader: Windows can only tell a process that made the
    /// pipe how much room there is.
    fn write(&self, bytes: &[u8]) -> Result<usize, Errno> {
        if let StreamKind::Console(console) = &self.kind {
            return console.write(bytes);
        }
        let mut count = 0;
        // SAFETY: the pointer and the length are those of a live slice.
        check(unsafe {
            WriteFile(
                self.handle.0,
                bytes.as_ptr(),
                u32::try_from(bytes.len()).unwrap_or(u32::MAX),
                &mut count,
                std::ptr::null_mut(),
            )
        })?;
        Ok(count as usize)
    }

    fn metadata(&self) -> Result<Metadata, Errno> {
        let device = |special_device, permissions| Metadata {
            kind: FileKind::CharacterDevice,
            permissions,
            special_device,
            links: 1,
            ..Default::default()
        };
        Ok(match self.kind {
            StreamKind::Console(_) => device(TERMINAL_DEVICE, TERMINAL_PERMISSIONS),
            StreamKind::Other => device(NULL_DEVICE, NULL_PERMISSIONS),
            StreamKind::Pipe => Metadata {
                kind: FileKind::Fifo,
                permissions: PIPE_PERMISSIONS,
                links: 1,
                ..Default::default()
            },
            StreamKind::Disk => return handle_metadata(self.handle.0),
        })
    }

    fn poll(&self) -> PollEvents {
        match &self.kind {
            StreamKind::Console(console) if console.is_ready() => PollEvents::IN | PollEvents::OUT,
            StreamKind::Console(_) => PollEvents::OUT,
            StreamKind::Pipe => match peek_pipe(self.handle.0) {
                PipeState::Ended => PollEvents::HUP,
                PipeState::Open(0) => PollEvents::OUT,
                _ => PollEvents::IN | PollEvents::OUT,
            },
            _ => PollEvents::IN | PollEvents::OUT,
        }
    }

    fn token(&self) -> Option<HostToken> {
        Some(HostToken(self.number as u64))
    }
}

/// `UserHost::wait` over standard streams.
pub fn wait(
    requests: &[PollRequest],
    console: &mut Option<Arc<Console>>,
    timeout: Option<Duration>,
) {
    let mut streams = Vec::new();
    for request in requests {
        let number = u32::try_from(request.token.0).unwrap_or(u32::MAX);
        if let Some(stream) = StandardStream::new(number, console) {
            let events = request.events | PollEvents::HUP | PollEvents::ERR;
            streams.push((stream, events));
        }
    }
    let has_pipe = streams
        .iter()
        .any(|(stream, _)| matches!(stream.kind, StreamKind::Pipe));
    let console = streams.iter().find_map(|(stream, _)| match &stream.kind {
        StreamKind::Console(console) => Some(console.clone()),
        _ => None,
    });
    let deadline = timeout.map(|timeout| Instant::now() + timeout);
    let mut check_after = SHORTEST_PIPE_CHECK;
    loop {
        if streams
            .iter()
            .any(|(stream, events)| stream.poll().intersects(*events))
        {
            return;
        }
        let mut rest = deadline.map(|deadline| deadline.saturating_duration_since(Instant::now()));
        if rest == Some(Duration::ZERO) {
            return;
        }
        if has_pipe {
            rest = Some(rest.map_or(check_after, |rest| rest.min(check_after)));
            check_after = (check_after * 2).min(LONGEST_PIPE_CHECK);
        }
        match (&console, rest) {
            (Some(console), rest) => {
                let milliseconds = rest.map_or(u32::MAX, |rest| {
                    rest.as_nanos()
                        .div_ceil(1_000_000)
                        .min(u32::MAX as u128 - 1) as u32
                });
                // Signaled as long as there are events, which `poll` above has taken all of.
                // SAFETY: an open handle.
                unsafe { WaitForSingleObject(console.input.as_raw_handle(), milliseconds) };
            }
            (None, Some(rest)) => std::thread::sleep(rest),
            // Nothing can ever happen; the kernel looks after its tasks and comes back.
            (None, None) => return,
        }
    }
}

#[cfg(test)]
mod tests {
    use std::io::Write;

    use super::*;

    fn pipe_stream(file: &impl AsRawHandle) -> StandardStream {
        StandardStream {
            number: 0,
            handle: StandardHandle(file.as_raw_handle()),
            kind: StreamKind::Pipe,
        }
    }

    #[test]
    fn an_empty_pipe_is_not_ready_and_does_not_block() {
        let (reader, mut writer) = std::io::pipe().unwrap();
        let stream = pipe_stream(&reader);
        let mut buffer = [0; 8];
        assert!(!stream.poll().intersects(PollEvents::IN));
        assert_eq!(stream.read(&mut buffer), Err(Errno::EAGAIN));
        writer.write_all(b"hello").unwrap();
        assert!(stream.poll().intersects(PollEvents::IN));
        assert_eq!(stream.read(&mut buffer), Ok(5));
        assert_eq!(&buffer[..5], b"hello");
        drop(writer);
        assert!(stream.poll().intersects(PollEvents::HUP));
        assert_eq!(stream.read(&mut buffer), Ok(0));
    }

    #[test]
    fn a_reader_that_is_gone_is_a_broken_pipe() {
        let (reader, writer) = std::io::pipe().unwrap();
        drop(reader);
        assert_eq!(pipe_stream(&writer).write(b"x"), Err(Errno::EPIPE));
    }

    #[test]
    fn waiting_for_nothing_takes_as_long_as_asked() {
        let started = Instant::now();
        let timeout = Duration::from_millis(20);
        wait(&[], &mut None, Some(timeout));
        assert!(started.elapsed() >= timeout);
    }
}
