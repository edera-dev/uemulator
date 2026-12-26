//! The host's terminal for the program: its settings translated flag by flag, because BSD's have
//! other values, and put back when the program has ended.

use std::io;
use std::mem::{ManuallyDrop, MaybeUninit};
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd, RawFd};
use std::sync::{Arc, Mutex};

use uemulator::termios as linux;
use uemulator::{Errno, TerminalChange, Termios, WindowSize};

use super::unix_errors::errno;

/// A Linux flag and the host's for the same.
type Flags = &'static [(u32, libc::tcflag_t)];

const INPUT: Flags = &[
    (linux::IGNBRK, libc::IGNBRK),
    (linux::BRKINT, libc::BRKINT),
    (linux::IGNPAR, libc::IGNPAR),
    (linux::PARMRK, libc::PARMRK),
    (linux::INPCK, libc::INPCK),
    (linux::ISTRIP, libc::ISTRIP),
    (linux::INLCR, libc::INLCR),
    (linux::IGNCR, libc::IGNCR),
    (linux::ICRNL, libc::ICRNL),
    (linux::IXON, libc::IXON),
    (linux::IXANY, libc::IXANY),
    (linux::IXOFF, libc::IXOFF),
    (linux::IMAXBEL, libc::IMAXBEL),
    (linux::IUTF8, libc::IUTF8),
];

const OUTPUT: Flags = &[
    (linux::OPOST, libc::OPOST),
    (linux::ONLCR, libc::ONLCR),
    (linux::OCRNL, libc::OCRNL),
    (linux::ONOCR, libc::ONOCR),
    (linux::ONLRET, libc::ONLRET),
    (linux::XTABS, EXPAND_TABS),
];
#[cfg(target_os = "linux")]
const EXPAND_TABS: libc::tcflag_t = libc::XTABS;
/// OXTABS of <sys/termios.h>.
#[cfg(not(target_os = "linux"))]
const EXPAND_TABS: libc::tcflag_t = 0x4;

const CONTROL: Flags = &[
    (linux::CSTOPB, libc::CSTOPB),
    (linux::CREAD, libc::CREAD),
    (linux::PARENB, libc::PARENB),
    (linux::PARODD, libc::PARODD),
    (linux::HUPCL, libc::HUPCL),
    (linux::CLOCAL, libc::CLOCAL),
    (linux::CRTSCTS, libc::CRTSCTS),
];
/// Values of the CSIZE field.
const SIZES: Flags = &[
    (linux::CS5, libc::CS5),
    (linux::CS6, libc::CS6),
    (linux::CS7, libc::CS7),
    (linux::CS8, libc::CS8),
];

const LOCAL: Flags = &[
    (linux::ISIG, libc::ISIG),
    (linux::ICANON, libc::ICANON),
    (linux::ECHO, libc::ECHO),
    (linux::ECHOE, libc::ECHOE),
    (linux::ECHOK, libc::ECHOK),
    (linux::ECHONL, libc::ECHONL),
    (linux::NOFLSH, libc::NOFLSH),
    (linux::TOSTOP, libc::TOSTOP),
    (linux::ECHOCTL, libc::ECHOCTL),
    (linux::ECHOPRT, libc::ECHOPRT),
    (linux::ECHOKE, libc::ECHOKE),
    (linux::FLUSHO, libc::FLUSHO),
    (linux::PENDIN, libc::PENDIN),
    (linux::IEXTEN, libc::IEXTEN),
    (linux::EXTPROC, libc::EXTPROC),
];

const CHARACTERS: &[(usize, usize)] = &[
    (linux::VINTR, libc::VINTR),
    (linux::VQUIT, libc::VQUIT),
    (linux::VERASE, libc::VERASE),
    (linux::VKILL, libc::VKILL),
    (linux::VEOF, libc::VEOF),
    (linux::VSTART, libc::VSTART),
    (linux::VSTOP, libc::VSTOP),
    (linux::VSUSP, libc::VSUSP),
    (linux::VEOL, libc::VEOL),
    (linux::VREPRINT, libc::VREPRINT),
    (linux::VDISCARD, libc::VDISCARD),
    (linux::VWERASE, libc::VWERASE),
    (linux::VLNEXT, libc::VLNEXT),
    (linux::VEOL2, libc::VEOL2),
];
/// Numbers and not characters, so no value of theirs means "off".
const COUNTS: &[(usize, usize)] = &[(linux::VMIN, libc::VMIN), (linux::VTIME, libc::VTIME)];

/// _POSIX_VDISABLE.
#[cfg(target_os = "linux")]
const HOST_DISABLED: u8 = 0;
#[cfg(not(target_os = "linux"))]
const HOST_DISABLED: u8 = 0xff;

/// The host's speeds that are codes and not numbers (B9600 is 13 on Linux and 9600 on BSD).
#[cfg(target_os = "linux")]
fn host_speed(speed: u32) -> libc::speed_t {
    // libc has Linux's codes, which the CBAUD bits are.
    linux::speed_code(speed) as libc::speed_t
}
#[cfg(target_os = "linux")]
fn speed_from_host(speed: libc::speed_t) -> u32 {
    linux::coded_speed(speed as u32).unwrap_or(0)
}
#[cfg(not(target_os = "linux"))]
fn host_speed(speed: u32) -> libc::speed_t {
    speed as libc::speed_t
}
#[cfg(not(target_os = "linux"))]
fn speed_from_host(speed: libc::speed_t) -> u32 {
    speed as u32
}

fn to_linux(host: libc::tcflag_t, flags: Flags) -> u32 {
    flags
        .iter()
        .filter(|(_, flag)| host & flag == *flag)
        .fold(0, |all, (flag, _)| all | flag)
}

/// The flags in `flags` as `new` has them; the host's others stay as they are.
fn to_host(old: libc::tcflag_t, new: u32, flags: Flags) -> libc::tcflag_t {
    flags.iter().fold(old, |all, &(linux, host)| {
        if new & linux == linux {
            all | host
        } else {
            all & !host
        }
    })
}

fn from_host(host: &libc::termios) -> Termios {
    let mut characters = [linux::DISABLED; linux::CHARACTER_COUNT];
    for &(linux, index) in CHARACTERS {
        characters[linux] = match host.c_cc[index] {
            HOST_DISABLED => linux::DISABLED,
            value => value,
        };
    }
    for &(linux, index) in COUNTS {
        characters[linux] = host.c_cc[index];
    }
    // SAFETY: both only read the structure.
    let (input_speed, output_speed) = unsafe {
        (
            speed_from_host(libc::cfgetispeed(host)),
            speed_from_host(libc::cfgetospeed(host)),
        )
    };
    let size = SIZES
        .iter()
        .find(|(_, size)| host.c_cflag & libc::CSIZE == *size)
        .map_or(linux::CS8, |(size, _)| *size);
    Termios {
        input: to_linux(host.c_iflag, INPUT),
        output: to_linux(host.c_oflag, OUTPUT),
        control: to_linux(host.c_cflag, CONTROL) | size | linux::speed_code(output_speed),
        local: to_linux(host.c_lflag, LOCAL),
        line: 0,
        characters,
        input_speed,
        output_speed,
    }
}

fn apply(host: &mut libc::termios, new: &Termios) {
    host.c_iflag = to_host(host.c_iflag, new.input, INPUT);
    host.c_oflag = to_host(host.c_oflag, new.output, OUTPUT);
    host.c_cflag = to_host(host.c_cflag, new.control, CONTROL) & !libc::CSIZE;
    if let Some((_, size)) = SIZES
        .iter()
        .find(|(size, _)| new.control & linux::CSIZE == *size)
    {
        host.c_cflag |= size;
    }
    host.c_lflag = to_host(host.c_lflag, new.local, LOCAL);
    for &(linux, index) in CHARACTERS {
        host.c_cc[index] = match new.characters[linux] {
            linux::DISABLED => HOST_DISABLED,
            value => value,
        };
    }
    for &(linux, index) in COUNTS {
        host.c_cc[index] = new.characters[linux];
    }
    // SAFETY: only reads the structure.
    if new.output_speed != speed_from_host(unsafe { libc::cfgetospeed(host) }) {
        // SAFETY: both only change the structure, and refuse a speed they do not know.
        unsafe {
            libc::cfsetispeed(host, host_speed(new.input_speed));
            libc::cfsetospeed(host, host_speed(new.output_speed));
        }
    }
}

fn check(result: libc::c_int) -> Result<(), Errno> {
    if result == 0 {
        Ok(())
    } else {
        Err(errno(io::Error::last_os_error()))
    }
}

pub fn is_terminal(descriptor: RawFd) -> bool {
    // SAFETY: only asks about the descriptor.
    unsafe { libc::isatty(descriptor) == 1 }
}

fn host_attributes(descriptor: RawFd) -> Result<libc::termios, Errno> {
    let mut attributes = MaybeUninit::uninit();
    // SAFETY: `tcgetattr` fills the structure in when it succeeds.
    unsafe {
        check(libc::tcgetattr(descriptor, attributes.as_mut_ptr()))?;
        Ok(attributes.assume_init())
    }
}

pub fn attributes(descriptor: RawFd) -> Result<Termios, Errno> {
    host_attributes(descriptor).map(|host| from_host(&host))
}

struct Saved {
    device: libc::dev_t,
    descriptor: OwnedFd,
    attributes: libc::termios,
}

/// The settings terminals had before the program changed them, which they get back when the last
/// clone goes: the shell that comes after must not find the program's raw mode.
#[derive(Clone, Default)]
pub struct SavedTerminals(Arc<Mutex<Vec<Saved>>>);

impl SavedTerminals {
    fn save(&self, descriptor: RawFd) -> Result<(), Errno> {
        // SAFETY: the caller's descriptor is open and stays so; dropping the `File` is suppressed.
        let file = ManuallyDrop::new(unsafe { std::fs::File::from_raw_fd(descriptor) });
        let device = std::os::unix::fs::MetadataExt::rdev(&file.metadata().map_err(errno)?);
        let mut saved = self.0.lock().unwrap();
        if saved.iter().all(|saved| saved.device != device as _) {
            saved.push(Saved {
                device: device as _,
                descriptor: file.try_clone().map_err(errno)?.into(),
                attributes: host_attributes(descriptor)?,
            });
        }
        Ok(())
    }

    pub fn set_attributes(
        &self,
        descriptor: RawFd,
        new: &Termios,
        when: TerminalChange,
    ) -> Result<(), Errno> {
        self.save(descriptor)?;
        let mut host = host_attributes(descriptor)?;
        apply(&mut host, new);
        let when = match when {
            TerminalChange::Now => libc::TCSANOW,
            TerminalChange::AfterOutput => libc::TCSADRAIN,
            TerminalChange::AfterOutputDroppingInput => libc::TCSAFLUSH,
        };
        // SAFETY: `host` is a whole structure.
        check(unsafe { libc::tcsetattr(descriptor, when, &host) })
    }
}

impl Drop for Saved {
    fn drop(&mut self) {
        // The shell may have put us into the background, where changing the terminal stops us.
        // SAFETY: plain calls on structures that live here; the mask is put back.
        unsafe {
            let mut blocked = MaybeUninit::uninit();
            let mut before = MaybeUninit::uninit();
            libc::sigemptyset(blocked.as_mut_ptr());
            libc::sigaddset(blocked.as_mut_ptr(), libc::SIGTTOU);
            libc::pthread_sigmask(libc::SIG_BLOCK, blocked.as_ptr(), before.as_mut_ptr());
            libc::tcsetattr(
                self.descriptor.as_raw_fd(),
                libc::TCSADRAIN,
                &self.attributes,
            );
            libc::pthread_sigmask(libc::SIG_SETMASK, before.as_ptr(), std::ptr::null_mut());
        }
    }
}

pub fn window_size(descriptor: RawFd) -> Result<WindowSize, Errno> {
    let mut size = MaybeUninit::<libc::winsize>::uninit();
    // SAFETY: TIOCGWINSZ fills the structure in when it succeeds.
    let size = unsafe {
        check(libc::ioctl(descriptor, libc::TIOCGWINSZ, size.as_mut_ptr()))?;
        size.assume_init()
    };
    Ok(WindowSize {
        rows: size.ws_row,
        columns: size.ws_col,
        width: size.ws_xpixel,
        height: size.ws_ypixel,
    })
}

pub fn set_window_size(descriptor: RawFd, size: WindowSize) -> Result<(), Errno> {
    let size = libc::winsize {
        ws_row: size.rows,
        ws_col: size.columns,
        ws_xpixel: size.width,
        ws_ypixel: size.height,
    };
    // SAFETY: TIOCSWINSZ reads the structure.
    check(unsafe { libc::ioctl(descriptor, libc::TIOCSWINSZ, &size) })
}

pub fn flush(descriptor: RawFd, input: bool, output: bool) -> Result<(), Errno> {
    let queue = match (input, output) {
        (true, true) => libc::TCIOFLUSH,
        (true, false) => libc::TCIFLUSH,
        (false, true) => libc::TCOFLUSH,
        (false, false) => return Ok(()),
    };
    // SAFETY: takes no memory.
    check(unsafe { libc::tcflush(descriptor, queue) })
}

pub fn pause_output(descriptor: RawFd, pause: bool) -> Result<(), Errno> {
    let action = if pause { libc::TCOOFF } else { libc::TCOON };
    // SAFETY: takes no memory.
    check(unsafe { libc::tcflow(descriptor, action) })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn settings_survive_the_way_to_the_host_and_back() {
        // SAFETY: a `termios` is only numbers.
        let mut host: libc::termios = unsafe { std::mem::zeroed() };
        let mut raw = Termios {
            input: linux::IXON | linux::IUTF8,
            output: linux::XTABS,
            control: linux::CS7 | linux::CREAD | linux::speed_code(9600),
            local: linux::ECHOCTL,
            input_speed: 9600,
            output_speed: 9600,
            ..Default::default()
        };
        raw.characters[linux::VMIN] = 0;
        raw.characters[linux::VTIME] = 5;
        raw.characters[linux::VINTR] = linux::DISABLED;
        for settings in [Termios::default(), raw] {
            apply(&mut host, &settings);
            assert_eq!(from_host(&host), settings);
        }
    }
}
