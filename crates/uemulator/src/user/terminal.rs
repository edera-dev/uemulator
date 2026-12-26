//! Pseudo-terminals, with the line discipline of Linux's n_tty.c between their two sides.

use alloc::collections::VecDeque;
use core::any::Any;

use super::errno::Errno;
use super::file::FileObject;
use super::host::{FileKind, Metadata, PollEvents};
use super::task::TaskId;
use super::termios::*;
use super::wait_queue::{Changes, WaitQueue, Watcher};
#[cfg(freestanding)]
use crate::prelude::*;
use crate::sync::{Arc, Mutex, Weak};

/// The longest line that can be edited (N_TTY_BUF_SIZE less the end). More is dropped.
const MAX_LINE: usize = 4095;
/// How much input may wait for the program before the master side has to.
const MAX_INPUT: usize = 64 << 10;
const MAX_OUTPUT: usize = 64 << 10;
const TAB_STOP: usize = 8;
const BELL: u8 = 7;
const BACKSPACE: u8 = 8;
const DELETE: u8 = 0x7f;
/// `^A` is 1.
const CONTROL_OFFSET: u8 = 0x40;

const SIGHUP: u8 = 1;
const SIGINT: u8 = 2;
const SIGQUIT: u8 = 3;
const SIGCONT: u8 = 18;
const SIGTSTP: u8 = 20;
const SIGWINCH: u8 = 28;

const UNIX98_SLAVE_MAJOR: u64 = 136;
const PTMX_DEVICE: u64 = 5 << 8 | 2;
/// The device number of the devpts mount, which only has to be the same everywhere.
const DEVPTS_DEVICE: u64 = 24;
/// devpts numbers its files from here; 1 is the directory and 2 `ptmx`.
const FIRST_SLAVE_INODE: u64 = 3;
const PTMX_INODE: u64 = 2;
/// What every distribution mounts devpts with (`gid=5`).
const TTY_GROUP: u32 = 5;

/// Signals that terminals have for process groups. The kernel sends them, because a terminal
/// does not know processes.
pub(crate) type TerminalSignals = Arc<Mutex<Vec<(TaskId, u8)>>>;

/// Whose controlling terminal it is.
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct TerminalControl {
    pub session: Option<TaskId>,
    /// The foreground process group.
    pub foreground: TaskId,
}

struct State {
    attributes: Termios,
    window: WindowSize,
    /// What the program can read. In canonical mode that is up to the first of `line_ends`.
    input: VecDeque<u8>,
    /// How many bytes ever left `input`, and the count at which each finished line ends. A line
    /// ended by VEOF has nothing to show for it in `input`; at the start of a line that is the
    /// end of file.
    taken: u64,
    line_ends: VecDeque<u64>,
    /// The line being typed, in canonical mode.
    line: Vec<u8>,
    /// Where on the screen it began, to erase a tab.
    line_column: usize,
    /// What the master side can read.
    output: VecDeque<u8>,
    column: usize,
    /// VSTOP was typed, or `tcflow` called.
    is_stopped: bool,
    /// VLNEXT was typed: the next byte is only itself.
    is_literal_next: bool,
    is_locked: bool,
    slaves: usize,
    /// A master with no slave yet waits; one whose last slave closed has hung up.
    had_slave: bool,
    has_master: bool,
    control: TerminalControl,
}

pub(crate) struct Pty {
    number: u32,
    /// The user who opened the master.
    owner: u32,
    state: Mutex<State>,
    queue: WaitQueue,
    signals: TerminalSignals,
}

fn is_continuation(byte: u8) -> bool {
    byte & 0xc0 == 0x80
}

/// Shown as `^` and a letter under ECHOCTL.
fn is_control(byte: u8) -> bool {
    byte < b' ' && byte != b'\t' || byte == DELETE
}

fn is_word(byte: u8) -> bool {
    byte.is_ascii_alphanumeric() || byte == b'_'
}

impl State {
    fn has_input(&self, flag: u32) -> bool {
        self.attributes.input & flag != 0
    }

    fn has_local(&self, flag: u32) -> bool {
        self.attributes.local & flag != 0
    }

    fn is(&self, byte: u8, character: usize) -> bool {
        byte != DISABLED && self.attributes.characters[character] == byte
    }

    /// One byte to the screen, through the output flags.
    fn put(&mut self, byte: u8) {
        let flags = self.attributes.output;
        if flags & OPOST == 0 {
            self.output.push_back(byte);
            return;
        }
        match byte {
            b'\n' => {
                if flags & ONLCR != 0 {
                    self.output.push_back(b'\r');
                }
                if flags & (ONLCR | ONLRET) != 0 {
                    self.column = 0;
                }
                self.output.push_back(b'\n');
            }
            b'\r' if flags & ONOCR != 0 && self.column == 0 => {}
            b'\r' if flags & OCRNL != 0 => {
                self.output.push_back(b'\n');
                if flags & ONLRET != 0 {
                    self.column = 0;
                }
            }
            b'\r' => {
                self.column = 0;
                self.output.push_back(b'\r');
            }
            b'\t' => {
                let spaces = TAB_STOP - self.column % TAB_STOP;
                self.column += spaces;
                if flags & XTABS == XTABS {
                    self.output.extend(core::iter::repeat_n(b' ', spaces));
                } else {
                    self.output.push_back(b'\t');
                }
            }
            BACKSPACE => {
                self.column = self.column.saturating_sub(1);
                self.output.push_back(byte);
            }
            _ => {
                if byte >= b' ' && byte != DELETE && !is_continuation(byte) {
                    self.column += 1;
                }
                self.output.push_back(byte);
            }
        }
    }

    /// An echo. What does not fit is lost: input must not wait for the screen.
    fn echo(&mut self, byte: u8) {
        if self.output.len() >= MAX_OUTPUT {
            return;
        }
        if self.has_local(ECHOCTL) && is_control(byte) && byte != b'\n' {
            self.put(b'^');
            self.put(byte ^ CONTROL_OFFSET);
        } else {
            self.put(byte);
        }
    }

    /// Takes the last character off the screen.
    fn echo_erased(&mut self, erased: u8) {
        if !self.has_local(ECHO) {
            return;
        }
        if !self.has_local(ECHOE) {
            let erase = self.attributes.characters[VERASE];
            self.echo(erase);
            return;
        }
        let columns = if erased == b'\t' {
            let since_tab = self.line.iter().rev().take_while(|&&byte| byte != b'\t');
            let mut before = 0;
            for &byte in since_tab {
                before += if is_control(byte) {
                    2 * self.has_local(ECHOCTL) as usize
                } else {
                    !is_continuation(byte) as usize
                };
            }
            if !self.line.contains(&b'\t') {
                before += self.line_column;
            }
            for _ in 0..TAB_STOP - before % TAB_STOP {
                self.put(BACKSPACE);
            }
            return;
        } else if is_control(erased) {
            2 * self.has_local(ECHOCTL) as usize
        } else {
            1
        };
        for _ in 0..columns {
            self.put(BACKSPACE);
            self.put(b' ');
            self.put(BACKSPACE);
        }
    }

    fn erase_character(&mut self) {
        while let Some(byte) = self.line.pop() {
            if self.has_input(IUTF8) && is_continuation(byte) {
                continue;
            }
            self.echo_erased(byte);
            break;
        }
    }

    fn erase_word(&mut self) {
        let mut seen_word = false;
        while let Some(&byte) = self.line.last() {
            if is_word(byte) || self.has_input(IUTF8) && byte >= 0x80 {
                seen_word = true;
            } else if seen_word {
                break;
            }
            self.erase_character();
        }
    }

    fn kill_line(&mut self) {
        if self.has_local(ECHO) && self.has_local(ECHOE) && self.has_local(ECHOKE) {
            while !self.line.is_empty() {
                self.erase_character();
            }
            return;
        }
        self.line.clear();
        if self.has_local(ECHO) {
            let kill = self.attributes.characters[VKILL];
            self.echo(kill);
            if self.has_local(ECHOK) {
                self.put(b'\n');
            }
        }
    }

    fn finish_line(&mut self) {
        self.input.extend(self.line.drain(..));
        self.line_ends
            .push_back(self.taken + self.input.len() as u64);
    }

    /// Adds a byte that is only data.
    fn store(&mut self, byte: u8) {
        let is_canonical = self.has_local(ICANON);
        if is_canonical && self.line.len() >= MAX_LINE {
            if self.has_input(IMAXBEL) {
                self.put(BELL);
            }
            return;
        }
        if self.has_local(ECHO) {
            if is_canonical && self.line.is_empty() {
                self.line_column = self.column;
            }
            self.echo(byte);
        }
        if is_canonical {
            self.line.push(byte);
        } else {
            self.input.push_back(byte);
        }
    }

    /// One byte from the keyboard. Returns the signal it stands for.
    fn receive(&mut self, mut byte: u8) -> Option<u8> {
        if self.has_input(ISTRIP) {
            byte &= 0x7f;
        }
        if core::mem::take(&mut self.is_literal_next) {
            self.store(byte);
            return None;
        }
        if self.has_input(IXON) {
            if self.is(byte, VSTART) {
                self.is_stopped = false;
                return None;
            }
            if self.is(byte, VSTOP) {
                self.is_stopped = true;
                return None;
            }
        }
        if self.has_local(ISIG) {
            let keys = [(VINTR, SIGINT), (VQUIT, SIGQUIT), (VSUSP, SIGTSTP)];
            if let Some((_, signal)) = keys.into_iter().find(|&(key, _)| self.is(byte, key)) {
                if !self.has_local(NOFLSH) {
                    self.drop_input();
                    self.output.clear();
                }
                self.is_stopped = false;
                if self.has_local(ECHO) {
                    self.echo(byte);
                }
                return Some(signal);
            }
        }
        if self.is_stopped && self.has_input(IXON) && self.has_input(IXANY) {
            self.is_stopped = false;
        }
        match byte {
            b'\r' if self.has_input(IGNCR) => return None,
            b'\r' if self.has_input(ICRNL) => byte = b'\n',
            b'\n' if self.has_input(INLCR) => byte = b'\r',
            _ => {}
        }
        if !self.has_local(ICANON) {
            self.store(byte);
            return None;
        }
        let extended = self.has_local(IEXTEN);
        if self.is(byte, VERASE) {
            self.erase_character();
        } else if self.is(byte, VKILL) {
            self.kill_line();
        } else if extended && self.is(byte, VWERASE) {
            self.erase_word();
        } else if extended && self.is(byte, VLNEXT) {
            self.is_literal_next = true;
            if self.has_local(ECHO) && self.has_local(ECHOCTL) {
                self.put(b'^');
                self.put(BACKSPACE);
            }
        } else if extended && self.has_local(ECHO) && self.is(byte, VREPRINT) {
            self.echo(byte);
            self.put(b'\n');
            for byte in self.line.clone() {
                self.echo(byte);
            }
        } else if byte == b'\n' {
            if self.has_local(ECHO | ECHONL) {
                self.put(b'\n');
            }
            self.line.push(b'\n');
            self.finish_line();
        } else if self.is(byte, VEOF) {
            self.finish_line();
        } else if self.is(byte, VEOL) || extended && self.is(byte, VEOL2) {
            self.store(byte);
            self.finish_line();
        } else {
            self.store(byte);
        }
        None
    }

    fn drop_input(&mut self) {
        self.taken += self.input.len() as u64;
        self.input.clear();
        self.line_ends.clear();
        self.line.clear();
    }

    /// How many bytes a read could have now; `None`: it has to wait. 0 is the end of file.
    fn readable(&self) -> Option<usize> {
        if self.has_local(ICANON) {
            return self
                .line_ends
                .front()
                .map(|end| end.saturating_sub(self.taken) as usize);
        }
        // With VTIME the first byte ends the wait: no timer runs between bytes.
        let minimum = match self.attributes.characters[VTIME] {
            0 => self.attributes.characters[VMIN].max(1),
            _ => 1,
        };
        (self.input.len() >= minimum as usize).then_some(self.input.len())
    }

    fn set_attributes(&mut self, new: &Termios) {
        let was_canonical = self.has_local(ICANON);
        self.attributes = *new;
        match (was_canonical, self.has_local(ICANON)) {
            (true, false) => {
                self.input.extend(self.line.drain(..));
                self.line_ends.clear();
            }
            // What was typed without lines is one.
            (false, true) if !self.input.is_empty() => {
                self.line_ends
                    .push_back(self.taken + self.input.len() as u64);
            }
            _ => {}
        }
        if !self.has_input(IXON) {
            self.is_stopped = false;
        }
    }
}

impl Pty {
    pub fn number(&self) -> u32 {
        self.number
    }

    pub fn is_locked(&self) -> bool {
        self.state.lock().unwrap().is_locked
    }

    pub fn set_locked(&self, locked: bool) {
        self.state.lock().unwrap().is_locked = locked;
    }

    pub fn control(&self) -> TerminalControl {
        self.state.lock().unwrap().control
    }

    pub fn set_control(&self, control: TerminalControl) {
        self.state.lock().unwrap().control = control;
    }

    /// The program's side, `/dev/pts/N`.
    pub fn open_slave(self: &Arc<Self>) -> Result<PtySlave, Errno> {
        let mut state = self.state.lock().unwrap();
        if state.is_locked || !state.has_master {
            return Err(Errno::EIO);
        }
        state.slaves += 1;
        state.had_slave = true;
        Ok(PtySlave(self.clone()))
    }

    pub fn slave_metadata(&self) -> Metadata {
        let minor = u64::from(self.number);
        Metadata {
            kind: FileKind::CharacterDevice,
            permissions: 0o620,
            device: DEVPTS_DEVICE,
            inode: FIRST_SLAVE_INODE + minor,
            links: 1,
            user: self.owner,
            group: TTY_GROUP,
            // Linux's encoding: the minor's low byte, the major, the rest of the minor.
            special_device: minor & 0xff | UNIX98_SLAVE_MAJOR << 8 | (minor & !0xff) << 12,
            ..Default::default()
        }
    }

    fn signal_foreground(&self, state: &State, signal: u8) {
        if state.control.session.is_some() {
            let mut signals = self.signals.lock().unwrap();
            signals.push((state.control.foreground, signal));
        }
    }

    fn notify(&self) {
        self.queue.notify(PollEvents::IN | PollEvents::OUT);
    }
}

pub(crate) fn ptmx_metadata() -> Metadata {
    Metadata {
        kind: FileKind::CharacterDevice,
        permissions: 0o666,
        device: DEVPTS_DEVICE,
        inode: PTMX_INODE,
        links: 1,
        special_device: PTMX_DEVICE,
        ..Default::default()
    }
}

impl Terminal for Pty {
    fn attributes(&self) -> Result<Termios, Errno> {
        Ok(self.state.lock().unwrap().attributes)
    }

    fn set_attributes(&self, attributes: &Termios, when: TerminalChange) -> Result<(), Errno> {
        let mut state = self.state.lock().unwrap();
        if when == TerminalChange::AfterOutputDroppingInput {
            state.drop_input();
        }
        state.set_attributes(attributes);
        drop(state);
        self.notify();
        Ok(())
    }

    fn window_size(&self) -> Result<WindowSize, Errno> {
        Ok(self.state.lock().unwrap().window)
    }

    fn set_window_size(&self, size: WindowSize) -> Result<(), Errno> {
        let mut state = self.state.lock().unwrap();
        if state.window != size {
            state.window = size;
            self.signal_foreground(&state, SIGWINCH);
        }
        Ok(())
    }

    fn flush(&self, input: bool, output: bool) -> Result<(), Errno> {
        let mut state = self.state.lock().unwrap();
        if input {
            state.drop_input();
        }
        if output {
            state.output.clear();
        }
        drop(state);
        self.notify();
        Ok(())
    }

    fn pause_output(&self, pause: bool) -> Result<(), Errno> {
        self.state.lock().unwrap().is_stopped = pause;
        self.notify();
        Ok(())
    }
}

/// The terminal emulator's side, from `/dev/ptmx`.
pub(crate) struct PtyMaster(pub Arc<Pty>);

/// The program's side. Counted: the master hangs up when the last one closes.
pub(crate) struct PtySlave(pub Arc<Pty>);

fn take(queue: &mut VecDeque<u8>, buffer: &mut [u8]) -> usize {
    let count = queue.len().min(buffer.len());
    for (to, from) in buffer.iter_mut().zip(queue.drain(..count)) {
        *to = from;
    }
    count
}

impl FileObject for PtyMaster {
    fn read(&self, buffer: &mut [u8]) -> Result<usize, Errno> {
        let mut state = self.0.state.lock().unwrap();
        if state.output.is_empty() {
            return Err(if state.had_slave && state.slaves == 0 {
                Errno::EIO
            } else {
                Errno::EAGAIN
            });
        }
        let was_full = state.output.len() >= MAX_OUTPUT;
        let count = take(&mut state.output, buffer);
        drop(state);
        if was_full {
            self.0.queue.notify(PollEvents::OUT);
        }
        Ok(count)
    }

    fn write(&self, bytes: &[u8]) -> Result<usize, Errno> {
        let mut state = self.0.state.lock().unwrap();
        let mut count = 0;
        for &byte in bytes {
            if state.input.len() >= MAX_INPUT {
                break;
            }
            count += 1;
            if let Some(signal) = state.receive(byte) {
                self.0.signal_foreground(&state, signal);
            }
        }
        drop(state);
        if count == 0 && !bytes.is_empty() {
            return Err(Errno::EAGAIN);
        }
        self.0.notify();
        Ok(count)
    }

    fn metadata(&self) -> Result<Metadata, Errno> {
        Ok(ptmx_metadata())
    }

    fn poll(&self) -> PollEvents {
        let state = self.0.state.lock().unwrap();
        let mut events = PollEvents::default();
        if !state.output.is_empty() {
            events = events | PollEvents::IN;
        }
        if state.input.len() < MAX_INPUT {
            events = events | PollEvents::OUT;
        }
        if state.had_slave && state.slaves == 0 {
            events = events | PollEvents::HUP;
        }
        events
    }

    fn notifies(&self) -> bool {
        true
    }

    fn watch(&self, watcher: &Watcher) {
        self.0.queue.watch(watcher);
    }

    fn changes(&self) -> Option<Changes> {
        Some(self.0.queue.changes())
    }

    fn available(&self) -> Result<usize, Errno> {
        Ok(self.0.state.lock().unwrap().output.len())
    }

    fn terminal(&self) -> Option<&dyn Terminal> {
        Some(&*self.0)
    }

    fn as_any(&self) -> Option<&dyn Any> {
        Some(self)
    }
}

impl Drop for PtyMaster {
    fn drop(&mut self) {
        let mut state = self.0.state.lock().unwrap();
        state.has_master = false;
        self.0.signal_foreground(&state, SIGHUP);
        self.0.signal_foreground(&state, SIGCONT);
        if let Some(session) = state.control.session
            && session != state.control.foreground
        {
            let mut signals = self.0.signals.lock().unwrap();
            signals.extend([(session, SIGHUP), (session, SIGCONT)]);
        }
        // Nobody's controlling terminal any more.
        state.control = TerminalControl::default();
        drop(state);
        self.0.notify();
    }
}

impl PtySlave {
    /// The master is gone, and with it the terminal.
    pub fn has_hung_up(&self) -> bool {
        !self.0.state.lock().unwrap().has_master
    }

    /// Reads less than VMIN, as Linux does when the descriptor is nonblocking.
    pub fn read_early(&self, buffer: &mut [u8]) -> Result<usize, Errno> {
        let mut state = self.0.state.lock().unwrap();
        if state.has_local(ICANON) || state.input.is_empty() {
            return Err(Errno::EAGAIN);
        }
        let count = take(&mut state.input, buffer);
        state.taken += count as u64;
        Ok(count)
    }
}

impl FileObject for PtySlave {
    fn read(&self, buffer: &mut [u8]) -> Result<usize, Errno> {
        let mut state = self.0.state.lock().unwrap();
        if !state.has_master || buffer.is_empty() {
            return Ok(0);
        }
        let is_canonical = state.has_local(ICANON);
        let available = match state.readable() {
            Some(count) => count,
            // Less than VMIN is enough to fill a buffer that is smaller.
            None if !is_canonical && state.input.len() >= buffer.len() => buffer.len(),
            None => return Err(Errno::EAGAIN),
        };
        let was_full = state.input.len() >= MAX_INPUT;
        let limit = buffer.len().min(available);
        let count = take(&mut state.input, &mut buffer[..limit]);
        state.taken += count as u64;
        if is_canonical && state.line_ends.front() == Some(&state.taken) {
            state.line_ends.pop_front();
        }
        drop(state);
        if was_full {
            self.0.queue.notify(PollEvents::OUT);
        }
        Ok(count)
    }

    fn write(&self, bytes: &[u8]) -> Result<usize, Errno> {
        let mut state = self.0.state.lock().unwrap();
        if !state.has_master {
            return Err(Errno::EIO);
        }
        let mut count = 0;
        if !state.is_stopped {
            for &byte in bytes {
                if state.output.len() >= MAX_OUTPUT {
                    break;
                }
                state.put(byte);
                count += 1;
            }
        }
        drop(state);
        if count == 0 && !bytes.is_empty() {
            return Err(Errno::EAGAIN);
        }
        self.0.queue.notify(PollEvents::IN);
        Ok(count)
    }

    fn metadata(&self) -> Result<Metadata, Errno> {
        Ok(self.0.slave_metadata())
    }

    fn poll(&self) -> PollEvents {
        let state = self.0.state.lock().unwrap();
        if !state.has_master {
            return PollEvents::IN | PollEvents::OUT | PollEvents::ERR | PollEvents::HUP;
        }
        let mut events = PollEvents::default();
        if state.readable().is_some() {
            events = events | PollEvents::IN;
        }
        if state.output.len() < MAX_OUTPUT && !state.is_stopped {
            events = events | PollEvents::OUT;
        }
        events
    }

    fn notifies(&self) -> bool {
        true
    }

    fn watch(&self, watcher: &Watcher) {
        self.0.queue.watch(watcher);
    }

    fn changes(&self) -> Option<Changes> {
        Some(self.0.queue.changes())
    }

    fn available(&self) -> Result<usize, Errno> {
        Ok(self.0.state.lock().unwrap().readable().unwrap_or(0))
    }

    fn terminal(&self) -> Option<&dyn Terminal> {
        Some(&*self.0)
    }

    fn as_any(&self) -> Option<&dyn Any> {
        Some(self)
    }
}

impl Drop for PtySlave {
    fn drop(&mut self) {
        self.0.state.lock().unwrap().slaves -= 1;
        self.0.notify();
    }
}

/// Every terminal there is: the pseudo-terminals, and the host's, which may be the controlling
/// terminal of the first session.
#[derive(Default)]
pub(crate) struct Terminals {
    ptys: Vec<Weak<Pty>>,
    pub host: TerminalControl,
    pub signals: TerminalSignals,
}

impl Terminals {
    /// `open("/dev/ptmx")` by the user `owner`.
    pub fn open_master(&mut self, owner: u32) -> PtyMaster {
        let number = self
            .ptys
            .iter()
            .position(|pty| pty.strong_count() == 0)
            .unwrap_or(self.ptys.len());
        let pty = Arc::new(Pty {
            number: number as u32,
            owner,
            state: Mutex::new(State {
                attributes: Termios::default(),
                window: WindowSize::default(),
                input: VecDeque::new(),
                taken: 0,
                line_ends: VecDeque::new(),
                line: Vec::new(),
                line_column: 0,
                output: VecDeque::new(),
                column: 0,
                is_stopped: false,
                is_literal_next: false,
                is_locked: true,
                slaves: 0,
                had_slave: false,
                has_master: true,
                control: TerminalControl::default(),
            }),
            queue: WaitQueue::default(),
            signals: self.signals.clone(),
        });
        if number == self.ptys.len() {
            self.ptys.push(Arc::downgrade(&pty));
        } else {
            self.ptys[number] = Arc::downgrade(&pty);
        }
        PtyMaster(pty)
    }

    /// The ones a program can open as `/dev/pts/N`.
    pub fn open_ptys(&self) -> impl Iterator<Item = Arc<Pty>> + '_ {
        let ptys = self.ptys.iter().filter_map(Weak::upgrade);
        ptys.filter(|pty| pty.state.lock().unwrap().has_master)
    }

    pub fn pty(&self, number: u32) -> Option<Arc<Pty>> {
        self.open_ptys().find(|pty| pty.number == number)
    }

    /// The controlling terminal of a session, if it is a pseudo-terminal.
    pub fn pty_of_session(&self, session: TaskId) -> Option<Arc<Pty>> {
        self.open_ptys()
            .find(|pty| pty.control().session == Some(session))
    }
}
