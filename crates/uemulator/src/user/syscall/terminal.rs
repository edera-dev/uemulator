//! `ioctl`: terminals, and the few requests every descriptor has.

use super::{SyscallEnd, SyscallResult};
#[cfg(freestanding)]
use crate::prelude::*;
use crate::sync::Arc;
use crate::user::errno::Errno;
use crate::user::file::{
    FileObject, O_ACCMODE, O_APPEND, O_CLOEXEC, O_NOCTTY, O_NONBLOCK, O_PATH, OpenFile,
};
use crate::user::host::{Metadata, OpenOptions, PollEvents};
use crate::user::kernel::Kernel;
use crate::user::signal::{SIG_IGN, SIGTTIN, SIGTTOU, SignalInfo};
use crate::user::task::{Task, TaskId, Wait};
use crate::user::terminal::{Pty, PtyMaster, PtySlave, TerminalControl, ptmx_metadata};
use crate::user::termios::{
    CBAUD, CHARACTER_COUNT, ICANON, TOSTOP, Terminal, TerminalChange, Termios, VMIN, VTIME,
    WindowSize, coded_speed,
};

const TCGETS: u32 = 0x5401;
const TCSETS: u32 = 0x5402;
const TCSETSW: u32 = 0x5403;
const TCSETSF: u32 = 0x5404;
const TCSBRK: u32 = 0x5409;
const TCXONC: u32 = 0x540a;
const TCFLSH: u32 = 0x540b;
const TIOCSCTTY: u32 = 0x540e;
const TIOCGPGRP: u32 = 0x540f;
const TIOCSPGRP: u32 = 0x5410;
const TIOCOUTQ: u32 = 0x5411;
const TIOCGWINSZ: u32 = 0x5413;
const TIOCSWINSZ: u32 = 0x5414;
const FIONREAD: u32 = 0x541b;
const FIONBIO: u32 = 0x5421;
const TIOCNOTTY: u32 = 0x5422;
const TIOCGETD: u32 = 0x5424;
const TCSBRKP: u32 = 0x5425;
const TIOCGSID: u32 = 0x5429;
const TIOCGPTPEER: u32 = 0x5441;
const FIONCLEX: u32 = 0x5450;
const FIOCLEX: u32 = 0x5451;
const TCGETS2: u32 = 0x802c_542a;
const TCSETS2: u32 = 0x402c_542b;
const TCSETSW2: u32 = 0x402c_542c;
const TCSETSF2: u32 = 0x402c_542d;
const TIOCGPTN: u32 = 0x8004_5430;
const TIOCSPTLCK: u32 = 0x4004_5431;
const TIOCGPTLCK: u32 = 0x8004_5439;

/// `struct termios` as the kernel has it, without the two speeds that `termios2` ends with.
const TERMIOS_BYTES: usize = 36;
const TERMIOS2_BYTES: usize = 44;
const TERMIOS_CHARACTERS: usize = 17;
const NS_PER_DECISECOND: u64 = 100_000_000;

const PTMX: &[u8] = b"/dev/ptmx";
const DEVPTS_PTMX: &[u8] = b"/dev/pts/ptmx";
const PTS_PREFIX: &[u8] = b"/dev/pts/";
const CONTROLLING_TERMINAL: &[u8] = b"/dev/tty";

fn termios_bytes(attributes: &Termios) -> [u8; TERMIOS2_BYTES] {
    let mut bytes = [0; TERMIOS2_BYTES];
    let words = [
        (0, attributes.input),
        (4, attributes.output),
        (8, attributes.control),
        (12, attributes.local),
        (TERMIOS_BYTES, attributes.input_speed),
        (TERMIOS_BYTES + 4, attributes.output_speed),
    ];
    for (at, word) in words {
        bytes[at..at + 4].copy_from_slice(&word.to_le_bytes());
    }
    bytes[16] = attributes.line;
    bytes[TERMIOS_CHARACTERS..TERMIOS_BYTES].copy_from_slice(&attributes.characters);
    bytes
}

/// `has_speeds`: it is a `termios2`. Without, the speed is only in the CBAUD bits.
fn parse_termios(bytes: &[u8; TERMIOS2_BYTES], has_speeds: bool, old: &Termios) -> Termios {
    let word =
        |at: usize| u32::from_le_bytes([bytes[at], bytes[at + 1], bytes[at + 2], bytes[at + 3]]);
    let mut characters = [0; CHARACTER_COUNT];
    characters.copy_from_slice(&bytes[TERMIOS_CHARACTERS..TERMIOS_BYTES]);
    let control = word(8);
    let (mut input_speed, mut output_speed) = (old.input_speed, old.output_speed);
    if let Some(speed) = coded_speed(control & CBAUD) {
        (input_speed, output_speed) = (speed, speed);
    } else if has_speeds {
        (input_speed, output_speed) = (word(TERMIOS_BYTES), word(TERMIOS_BYTES + 4));
    }
    Termios {
        input: word(0),
        output: word(4),
        control,
        local: word(12),
        line: bytes[16],
        characters,
        input_speed,
        output_speed,
    }
}

fn pty_of(file: &OpenFile) -> Option<&Arc<Pty>> {
    let slave = file.object_as::<PtySlave>().map(|slave| &slave.0);
    slave.or_else(|| Some(&file.object_as::<PtyMaster>()?.0))
}

fn pts_number(path: &[u8]) -> Option<u32> {
    let digits = path.strip_prefix(PTS_PREFIX)?;
    let text = core::str::from_utf8(digits).ok()?;
    // Not "+1" or "01", which `parse` takes.
    text.parse()
        .ok()
        .filter(|number: &u32| number.to_string() == text)
}

impl Kernel {
    /// `open` of the terminals that are the kernel's own, by their absolute path: `None` if it is
    /// not one.
    pub(super) fn open_terminal(
        &mut self,
        task: &mut Task,
        path: &[u8],
        flags: u32,
    ) -> Option<SyscallResult> {
        if flags & O_PATH != 0 {
            return None;
        }
        let (object, name): (Box<dyn FileObject>, Vec<u8>) = match path {
            PTMX | DEVPTS_PTMX => {
                let owner = task.credentials.user.effective;
                (Box::new(self.terminals.open_master(owner)), PTMX.to_vec())
            }
            CONTROLLING_TERMINAL => match self.controlling_terminal(task) {
                Ok(object) => (object, CONTROLLING_TERMINAL.to_vec()),
                // Not every host or `--root` has the name.
                Err(errno) if errno != Errno::ENXIO => {
                    let opened = self.standard_terminal().and_then(|file| {
                        let mut files = task.files.lock().unwrap();
                        files.insert(file, flags & O_CLOEXEC != 0, 0)
                    });
                    return Some(opened.map(u64::from).map_err(SyscallEnd::from));
                }
                Err(errno) => return Some(Err(errno.into())),
            },
            _ => {
                let pty = self.terminals.pty(pts_number(path)?);
                let slave = match pty.ok_or(Errno::ENOENT).and_then(|pty| pty.open_slave()) {
                    Ok(slave) => slave,
                    Err(errno) => return Some(Err(errno.into())),
                };
                if flags & O_NOCTTY == 0 {
                    self.adopt_terminal(task, &slave.0);
                }
                (Box::new(slave), path.to_vec())
            }
        };
        Some(self.insert_terminal(task, object, &name, flags))
    }

    fn insert_terminal(
        &mut self,
        task: &Task,
        object: Box<dyn FileObject>,
        path: &[u8],
        flags: u32,
    ) -> SyscallResult {
        let file = OpenFile::new(object, path, flags & (O_ACCMODE | O_APPEND | O_NONBLOCK));
        let mut files = task.files.lock().unwrap();
        Ok(files.insert(file, flags & O_CLOEXEC != 0, 0)?.into())
    }

    /// `stat` of the same paths.
    pub fn terminal_metadata(&self, path: &[u8]) -> Option<Result<Metadata, Errno>> {
        if matches!(path, PTMX | DEVPTS_PTMX) {
            return Some(Ok(ptmx_metadata()));
        }
        let pty = self.terminals.pty(pts_number(path)?);
        Some(pty.map(|pty| pty.slave_metadata()).ok_or(Errno::ENOENT))
    }

    fn session(&self, task: &Task) -> TaskId {
        let process = self.processes.get(&task.process);
        process.map_or(0, |process| process.session)
    }

    fn controlling_terminal(&mut self, task: &Task) -> Result<Box<dyn FileObject>, Errno> {
        let session = self.session(task);
        if let Some(pty) = self.terminals.pty_of_session(session) {
            return Ok(Box::new(pty.open_slave()?));
        }
        if self.terminals.host.session != Some(session) {
            return Err(Errno::ENXIO);
        }
        let options = OpenOptions {
            read: true,
            write: true,
            ..Default::default()
        };
        Ok(Box::new(self.host.open(CONTROLLING_TERMINAL, &options)?))
    }

    /// A session leader without a controlling terminal gets the first one it opens, as on Linux.
    fn adopt_terminal(&mut self, task: &Task, pty: &Arc<Pty>) {
        let session = self.session(task);
        let has_terminal = self.terminals.host.session == Some(session)
            || self.terminals.pty_of_session(session).is_some();
        if session == task.process && !has_terminal && pty.control().session.is_none() {
            pty.set_control(self.new_control(task));
        }
    }

    fn new_control(&self, task: &Task) -> TerminalControl {
        let process = self.processes.get(&task.process);
        TerminalControl {
            session: Some(self.session(task)),
            foreground: process.map_or(0, |process| process.group),
        }
    }

    fn control_of(&self, file: &OpenFile) -> TerminalControl {
        pty_of(file).map_or(self.terminals.host, |pty| pty.control())
    }

    fn set_control_of(&mut self, file: &OpenFile, control: TerminalControl) {
        match pty_of(file) {
            Some(pty) => pty.set_control(control),
            None => self.terminals.host = control,
        }
    }

    /// Fails unless the terminal is the controlling one of the caller, or a master, whose owner
    /// may ask about the other side.
    fn check_control(&self, task: &Task, file: &OpenFile) -> Result<TerminalControl, Errno> {
        let control = self.control_of(file);
        let is_master = file.object_as::<PtyMaster>().is_some();
        if is_master || control.session == Some(self.session(task)) {
            Ok(control)
        } else {
            Err(Errno::ENOTTY)
        }
    }

    pub(super) fn sys_ioctl(
        &mut self,
        task: &mut Task,
        fd: u64,
        request: u64,
        argument: u64,
    ) -> SyscallResult {
        let file = self.file(task, fd)?;
        if file.flags() & O_PATH != 0 {
            return Err(Errno::EBADF.into());
        }
        let slave = file.object_as::<PtySlave>();
        if slave.is_some_and(PtySlave::has_hung_up) {
            return Err(Errno::EIO.into());
        }
        match request as u32 {
            FIOCLEX | FIONCLEX => {
                let mut files = task.files.lock().unwrap();
                files.descriptor_mut(fd as u32)?.close_on_exec = request as u32 == FIOCLEX;
                Ok(0)
            }
            FIONBIO => {
                let flag = if self.read_u32(task, argument)? != 0 {
                    O_NONBLOCK
                } else {
                    0
                };
                file.set_flags(file.flags() & !O_NONBLOCK | flag);
                Ok(0)
            }
            FIONREAD => {
                let count = if file.object.is_seekable() {
                    let size = file.object.metadata()?.size;
                    size.saturating_sub(file.position())
                } else {
                    file.object.available()? as u64
                };
                self.write(task, argument, &(count as u32).to_le_bytes())?;
                Ok(0)
            }
            request => {
                let terminal = file.object.terminal().ok_or(Errno::ENOTTY)?;
                self.terminal_ioctl(task, &file, terminal, request, argument)
            }
        }
    }

    fn terminal_ioctl(
        &mut self,
        task: &mut Task,
        file: &OpenFile,
        terminal: &dyn Terminal,
        request: u32,
        argument: u64,
    ) -> SyscallResult {
        match request {
            TCGETS | TCGETS2 => {
                let bytes = termios_bytes(&terminal.attributes()?);
                let size = if request == TCGETS {
                    TERMIOS_BYTES
                } else {
                    TERMIOS2_BYTES
                };
                self.write(task, argument, &bytes[..size])?;
            }
            TCSETS | TCSETSW | TCSETSF | TCSETS2 | TCSETSW2 | TCSETSF2 => {
                let has_speeds = matches!(request, TCSETS2 | TCSETSW2 | TCSETSF2);
                let when = match request {
                    TCSETS | TCSETS2 => TerminalChange::Now,
                    TCSETSW | TCSETSW2 => TerminalChange::AfterOutput,
                    _ => TerminalChange::AfterOutputDroppingInput,
                };
                let mut bytes = [0; TERMIOS2_BYTES];
                let size = if has_speeds {
                    TERMIOS2_BYTES
                } else {
                    TERMIOS_BYTES
                };
                self.read(task, argument, &mut bytes[..size])?;
                self.change_from_background(task, file)?;
                let old = terminal.attributes()?;
                terminal.set_attributes(&parse_termios(&bytes, has_speeds, &old), when)?;
            }
            TIOCGWINSZ => {
                let size = terminal.window_size()?;
                let mut bytes = [0; 8];
                let fields = [size.rows, size.columns, size.width, size.height];
                for (bytes, field) in bytes.as_chunks_mut::<2>().0.iter_mut().zip(fields) {
                    bytes.copy_from_slice(&field.to_le_bytes());
                }
                self.write(task, argument, &bytes)?;
            }
            TIOCSWINSZ => {
                let mut bytes = [0; 8];
                self.read(task, argument, &mut bytes)?;
                let field = |at: usize| u16::from_le_bytes([bytes[at], bytes[at + 1]]);
                terminal.set_window_size(WindowSize {
                    rows: field(0),
                    columns: field(2),
                    width: field(4),
                    height: field(6),
                })?;
            }
            // A break, or with an argument (`tcdrain`) waiting for output, which is out already.
            TCSBRK | TCSBRKP => {}
            TCXONC => match argument {
                0 => terminal.pause_output(true)?,
                1 => terminal.pause_output(false)?,
                // Asks the other side with VSTOP and VSTART; a pseudo-terminal has no line to.
                2 | 3 => {}
                _ => return Err(Errno::EINVAL.into()),
            },
            TCFLSH => match argument {
                0 => terminal.flush(true, false)?,
                1 => terminal.flush(false, true)?,
                2 => terminal.flush(true, true)?,
                _ => return Err(Errno::EINVAL.into()),
            },
            TIOCOUTQ => self.write(task, argument, &0u32.to_le_bytes())?,
            TIOCGETD => self.write(task, argument, &0u32.to_le_bytes())?,
            TIOCGPGRP => {
                let control = self.check_control(task, file)?;
                self.write(task, argument, &control.foreground.to_le_bytes())?;
            }
            TIOCGSID => {
                let session = self.check_control(task, file)?.session;
                let session = session.ok_or(Errno::ENOTTY)?;
                self.write(task, argument, &session.to_le_bytes())?;
            }
            TIOCSPGRP => {
                let control = self.check_control(task, file)?;
                self.change_from_background(task, file)?;
                let group = self.read_u32(task, argument)?;
                if group > i32::MAX as u32 {
                    return Err(Errno::EINVAL.into());
                }
                let mut members = self.processes.values();
                let member = members.find(|process| process.group == group);
                let member = member.ok_or(Errno::ESRCH)?;
                if Some(member.session) != control.session {
                    return Err(Errno::EPERM.into());
                }
                let control = TerminalControl {
                    foreground: group,
                    ..control
                };
                self.set_control_of(file, control);
            }
            TIOCSCTTY => {
                let session = self.session(task);
                let control = self.control_of(file);
                if session != task.process {
                    return Err(Errno::EPERM.into());
                }
                if control.session == Some(session) {
                    return Ok(0);
                }
                let has_other = self.terminals.host.session == Some(session)
                    || self.terminals.pty_of_session(session).is_some();
                let is_taken = control.session.is_some_and(|session| {
                    let mut processes = self.processes.values();
                    processes.any(|process| process.session == session)
                });
                if has_other || is_taken {
                    return Err(Errno::EPERM.into());
                }
                self.set_control_of(file, self.new_control(task));
            }
            TIOCNOTTY => {
                self.check_control(task, file)?;
                if self.session(task) == task.process {
                    self.set_control_of(file, TerminalControl::default());
                }
            }
            TIOCGPTN | TIOCSPTLCK | TIOCGPTLCK | TIOCGPTPEER => {
                let master = file.object_as::<PtyMaster>().ok_or(Errno::ENOTTY)?;
                match request {
                    TIOCGPTN => {
                        self.write(task, argument, &master.0.number().to_le_bytes())?;
                    }
                    TIOCSPTLCK => {
                        master.0.set_locked(self.read_u32(task, argument)? != 0);
                    }
                    TIOCGPTLCK => {
                        let locked = master.0.is_locked() as u32;
                        self.write(task, argument, &locked.to_le_bytes())?;
                    }
                    _ => {
                        let slave = master.0.open_slave()?;
                        let flags = argument as u32;
                        if flags & O_NOCTTY == 0 {
                            self.adopt_terminal(task, &slave.0);
                        }
                        let path = [PTS_PREFIX, slave.0.number().to_string().as_bytes()].concat();
                        let object = Box::new(slave);
                        return self.insert_terminal(task, object, &path, flags);
                    }
                }
            }
            _ => {
                let message = format!("ioctl {request:#x} is not implemented for terminals");
                self.host.log(&message);
                return Err(Errno::ENOTTY.into());
            }
        }
        Ok(0)
    }

    /// Whether the caller is in a background process group of its controlling terminal `file`.
    fn is_in_background(&self, task: &Task, file: &OpenFile) -> bool {
        if file.object_as::<PtyMaster>().is_some() {
            return false;
        }
        let control = self.control_of(file);
        let Some(process) = self.processes.get(&task.process) else {
            return false;
        };
        control.session == Some(process.session) && control.foreground != process.group
    }

    /// A background process that changes the terminal is stopped, unless it blocks or ignores
    /// SIGTTOU: then it may.
    fn change_from_background(&mut self, task: &Task, file: &OpenFile) -> Result<(), SyscallEnd> {
        if !self.is_in_background(task, file) || self.refuses_signal(task, SIGTTOU) {
            return Ok(());
        }
        self.stop_background(task, SIGTTOU)
    }

    /// The same for a read, which fails if the signal cannot stop it; and for a write with
    /// TOSTOP.
    pub(super) fn check_foreground(
        &mut self,
        task: &Task,
        file: &OpenFile,
        is_write: bool,
    ) -> Result<(), SyscallEnd> {
        let Some(terminal) = file.object.terminal() else {
            return Ok(());
        };
        if !self.is_in_background(task, file) {
            return Ok(());
        }
        if is_write {
            let stops = terminal.attributes()?.local & TOSTOP != 0;
            if !stops || self.refuses_signal(task, SIGTTOU) {
                return Ok(());
            }
            return self.stop_background(task, SIGTTOU);
        }
        if self.refuses_signal(task, SIGTTIN) {
            return Err(Errno::EIO.into());
        }
        self.stop_background(task, SIGTTIN)
    }

    fn refuses_signal(&self, task: &Task, signal: u8) -> bool {
        let action = task.signal_handlers.lock().unwrap().action(signal);
        task.blocked_signals.contains(signal) || action.handler == SIG_IGN
    }

    /// Signals the caller's process group, and has the call start over once it goes on.
    fn stop_background(&mut self, task: &Task, signal: u8) -> Result<(), SyscallEnd> {
        let group = self.processes.get(&task.process).map_or(0, |it| it.group);
        // Nobody would continue it.
        if self.is_group_orphaned(group) {
            return Err(Errno::EIO.into());
        }
        let _ = self.send_to_group(group, SignalInfo::kernel(signal));
        Err(SyscallEnd::Sleep(Wait::default()))
    }

    /// What a read that found nothing makes of VMIN 0 in raw mode: it returns 0 bytes, with VTIME
    /// after that long. EAGAIN otherwise. A nonblocking read does not wait for VMIN bytes.
    pub(super) fn read_raw_terminal(
        &mut self,
        task: &mut Task,
        file: &Arc<OpenFile>,
        buffer: &mut [u8],
    ) -> Result<Result<usize, Errno>, SyscallEnd> {
        if file.is_nonblocking() {
            return Ok(file
                .object_as::<PtySlave>()
                .map_or(Err(Errno::EAGAIN), |slave| slave.read_early(buffer)));
        }
        let terminal = file.object.terminal();
        let Some(attributes) = terminal.and_then(|terminal| terminal.attributes().ok()) else {
            return Ok(Err(Errno::EAGAIN));
        };
        if attributes.local & ICANON != 0 || attributes.characters[VMIN] != 0 {
            return Ok(Err(Errno::EAGAIN));
        }
        let time = attributes.characters[VTIME] as u64 * NS_PER_DECISECOND;
        let now = self.now_ns();
        let deadline = *task.sleep_deadline_ns.get_or_insert(now + time);
        if now >= deadline {
            return Ok(Ok(0));
        }
        Err(SyscallEnd::Sleep(Wait {
            files: vec![(file.clone(), PollEvents::IN)],
            deadline_ns: Some(deadline),
        }))
    }

    /// Sends what terminals had to say to process groups.
    pub fn send_terminal_signals(&mut self) {
        let signals = core::mem::take(&mut *self.terminals.signals.lock().unwrap());
        for (group, signal) in signals {
            // The group may be gone by now.
            let _ = self.send_to_group(group, SignalInfo::kernel(signal));
        }
    }
}
