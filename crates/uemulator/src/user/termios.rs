//! Terminal settings in Linux's terms, whatever the host's are: the flag values here are what a
//! program sees, and an embedder translates them flag by flag (BSD numbers them differently).

use super::errno::Errno;

// Input flags.
pub const IGNBRK: u32 = 0o1;
pub const BRKINT: u32 = 0o2;
pub const IGNPAR: u32 = 0o4;
pub const PARMRK: u32 = 0o10;
pub const INPCK: u32 = 0o20;
pub const ISTRIP: u32 = 0o40;
pub const INLCR: u32 = 0o100;
pub const IGNCR: u32 = 0o200;
pub const ICRNL: u32 = 0o400;
pub const IXON: u32 = 0o2000;
pub const IXANY: u32 = 0o4000;
pub const IXOFF: u32 = 0o10000;
pub const IMAXBEL: u32 = 0o20000;
pub const IUTF8: u32 = 0o40000;

// Output flags.
pub const OPOST: u32 = 0o1;
pub const ONLCR: u32 = 0o4;
pub const OCRNL: u32 = 0o10;
pub const ONOCR: u32 = 0o20;
pub const ONLRET: u32 = 0o40;
/// Both bits of the tab delay: tabs become spaces.
pub const XTABS: u32 = 0o14000;

// Control flags.
/// The bits that hold a code for the speed.
pub const CBAUD: u32 = 0o10017;
pub const B38400: u32 = 0o17;
/// The code that says the speed is only in `Termios::output_speed`.
pub const BOTHER: u32 = 0o10000;
pub const CSIZE: u32 = 0o60;
pub const CS5: u32 = 0;
pub const CS6: u32 = 0o20;
pub const CS7: u32 = 0o40;
pub const CS8: u32 = 0o60;
pub const CSTOPB: u32 = 0o100;
pub const CREAD: u32 = 0o200;
pub const PARENB: u32 = 0o400;
pub const PARODD: u32 = 0o1000;
pub const HUPCL: u32 = 0o2000;
pub const CLOCAL: u32 = 0o4000;
pub const CRTSCTS: u32 = 0o20000000000;

// Local flags.
pub const ISIG: u32 = 0o1;
pub const ICANON: u32 = 0o2;
pub const ECHO: u32 = 0o10;
pub const ECHOE: u32 = 0o20;
pub const ECHOK: u32 = 0o40;
pub const ECHONL: u32 = 0o100;
pub const NOFLSH: u32 = 0o200;
pub const TOSTOP: u32 = 0o400;
pub const ECHOCTL: u32 = 0o1000;
pub const ECHOPRT: u32 = 0o2000;
pub const ECHOKE: u32 = 0o4000;
pub const FLUSHO: u32 = 0o10000;
pub const PENDIN: u32 = 0o40000;
pub const IEXTEN: u32 = 0o100000;
pub const EXTPROC: u32 = 0o200000;

// Indices of `Termios::characters`.
pub const VINTR: usize = 0;
pub const VQUIT: usize = 1;
pub const VERASE: usize = 2;
pub const VKILL: usize = 3;
pub const VEOF: usize = 4;
pub const VTIME: usize = 5;
pub const VMIN: usize = 6;
pub const VSTART: usize = 8;
pub const VSTOP: usize = 9;
pub const VSUSP: usize = 10;
pub const VEOL: usize = 11;
pub const VREPRINT: usize = 12;
pub const VDISCARD: usize = 13;
pub const VWERASE: usize = 14;
pub const VLNEXT: usize = 15;
pub const VEOL2: usize = 16;

pub const CHARACTER_COUNT: usize = 19;
/// The value of a character that is switched off.
pub const DISABLED: u8 = 0;

/// Speeds by their codes: 0 to 15, then BOTHER plus 1 to 15.
const SPEEDS: [u32; 31] = [
    0, 50, 75, 110, 134, 150, 200, 300, 600, 1200, 1800, 2400, 4800, 9600, 19200, 38400, 57600,
    115200, 230400, 460800, 500000, 576000, 921600, 1000000, 1152000, 1500000, 2000000, 2500000,
    3000000, 3500000, 4000000,
];
const LOW_CODES: usize = 16;

/// The CBAUD bits for a speed.
pub fn speed_code(speed: u32) -> u32 {
    match SPEEDS.iter().position(|&known| known == speed) {
        Some(index) if index < LOW_CODES => index as u32,
        Some(index) => BOTHER | (index - LOW_CODES + 1) as u32,
        None => BOTHER,
    }
}

/// The speed that CBAUD bits stand for; `None` for BOTHER.
pub fn coded_speed(control: u32) -> Option<u32> {
    let low = (control & CBAUD & !BOTHER) as usize;
    match control & BOTHER {
        0 => Some(SPEEDS[low]),
        _ if low == 0 => None,
        _ => SPEEDS.get(low + LOW_CODES - 1).copied(),
    }
}

/// `struct termios2`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Termios {
    pub input: u32,
    pub output: u32,
    pub control: u32,
    pub local: u32,
    /// The line discipline, always 0 (N_TTY) here.
    pub line: u8,
    pub characters: [u8; CHARACTER_COUNT],
    /// Bits per second.
    pub input_speed: u32,
    pub output_speed: u32,
}

impl Default for Termios {
    /// What Linux gives a new terminal.
    fn default() -> Self {
        let mut characters = [DISABLED; CHARACTER_COUNT];
        for (index, value) in [
            (VINTR, 0x03),
            (VQUIT, 0x1c),
            (VERASE, 0x7f),
            (VKILL, 0x15),
            (VEOF, 0x04),
            (VMIN, 1),
            (VSTART, 0x11),
            (VSTOP, 0x13),
            (VSUSP, 0x1a),
            (VREPRINT, 0x12),
            (VDISCARD, 0x0f),
            (VWERASE, 0x17),
            (VLNEXT, 0x16),
        ] {
            characters[index] = value;
        }
        Termios {
            input: ICRNL | IXON,
            output: OPOST | ONLCR,
            control: B38400 | CS8 | CREAD,
            local: ISIG | ICANON | ECHO | ECHOE | ECHOK | ECHOCTL | ECHOKE | IEXTEN,
            line: 0,
            characters,
            input_speed: 38400,
            output_speed: 38400,
        }
    }
}

/// `struct winsize`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct WindowSize {
    pub rows: u16,
    pub columns: u16,
    /// Pixels, 0 if unknown.
    pub width: u16,
    pub height: u16,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TerminalChange {
    Now,
    /// Once what was written before is out.
    AfterOutput,
    /// The same, and drops input that was not read.
    AfterOutputDroppingInput,
}

/// A terminal's settings: the host's, or a pseudo-terminal of the kernel's.
pub trait Terminal {
    fn attributes(&self) -> Result<Termios, Errno>;
    fn set_attributes(&self, attributes: &Termios, when: TerminalChange) -> Result<(), Errno>;
    fn window_size(&self) -> Result<WindowSize, Errno>;
    fn set_window_size(&self, size: WindowSize) -> Result<(), Errno>;
    /// Drops what was received and not read, or written and not sent.
    fn flush(&self, input: bool, output: bool) -> Result<(), Errno>;
    /// Stops or resumes output (`tcflow`).
    fn pause_output(&self, _pause: bool) -> Result<(), Errno> {
        Err(Errno::EINVAL)
    }
}
