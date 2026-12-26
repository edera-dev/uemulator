//! The host's signals, for the program: Ctrl-C, SIGTERM, a new window size. A handler only notes
//! the number and writes to a pipe that `StdHost::wait` polls.

use std::io;
use std::os::fd::RawFd;
use std::sync::atomic::{AtomicI32, AtomicU64, Ordering};

/// Caught here, with their numbers on Linux, which others do not share.
const FORWARDED: [(libc::c_int, u8); 10] = [
    (libc::SIGHUP, 1),
    (libc::SIGINT, 2),
    (libc::SIGQUIT, 3),
    (libc::SIGUSR1, 10),
    (libc::SIGUSR2, 12),
    (libc::SIGALRM, 14),
    (libc::SIGTERM, 15),
    (libc::SIGCONT, 18),
    (libc::SIGTSTP, 20),
    (libc::SIGWINCH, 28),
];
const SIGCONT_ON_LINUX: u8 = 18;
const NO_DESCRIPTOR: RawFd = -1;

/// Bit `n - 1` is Linux's signal `n`. A handler can reach nothing but a static.
static ARRIVED: AtomicU64 = AtomicU64::new(0);
static WAKE_PIPE: AtomicI32 = AtomicI32::new(NO_DESCRIPTOR);

fn bit(number: u8) -> u64 {
    1 << (number - 1)
}

fn errno_location() -> *mut libc::c_int {
    // SAFETY: both return the calling thread's `errno`.
    #[cfg(target_os = "linux")]
    unsafe {
        libc::__errno_location()
    }
    #[cfg(not(target_os = "linux"))]
    unsafe {
        libc::__error()
    }
}

/// Async-signal-safe: atomics, `write`, and `errno` as it was.
extern "C" fn note(signal: libc::c_int) {
    if let Some(&(_, number)) = FORWARDED.iter().find(|(host, _)| *host == signal) {
        ARRIVED.fetch_or(bit(number), Ordering::SeqCst);
    }
    let byte = 0u8;
    // SAFETY: `errno` belongs to the interrupted code, which must not see it change. The write
    // is one byte of a live local; a full pipe refuses it, and wakes `poll` all the same.
    unsafe {
        let errno = *errno_location();
        libc::write(
            WAKE_PIPE.load(Ordering::SeqCst),
            (&raw const byte).cast(),
            1,
        );
        *errno_location() = errno;
    }
}

fn check(result: libc::c_int) -> io::Result<()> {
    if result < 0 {
        return Err(io::Error::last_os_error());
    }
    Ok(())
}

/// Sets a disposition and returns the previous handler. Other system calls of the emulator are
/// restarted; `poll` never is, which is the one that has to end.
fn set_handler(signal: libc::c_int, handler: libc::sighandler_t) -> io::Result<libc::sighandler_t> {
    // SAFETY: zero is valid for every field, and both structures live through the call.
    unsafe {
        let mut action: libc::sigaction = std::mem::zeroed();
        action.sa_sigaction = handler;
        action.sa_flags = libc::SA_RESTART;
        libc::sigemptyset(&mut action.sa_mask);
        let mut previous: libc::sigaction = std::mem::zeroed();
        check(libc::sigaction(signal, &action, &mut previous))?;
        Ok(previous.sa_sigaction)
    }
}

fn noting_handler() -> libc::sighandler_t {
    note as extern "C" fn(libc::c_int) as libc::sighandler_t
}

pub struct HostSignals {
    wake_read: RawFd,
    /// What this process was started with ignored.
    pub ignored: u64,
}

impl HostSignals {
    /// Catches them from now on, for the rest of this process.
    pub fn install() -> io::Result<Self> {
        let mut ends = [NO_DESCRIPTOR; 2];
        // SAFETY: `ends` has room for the two descriptors, which are ours from then on.
        unsafe {
            check(libc::pipe(ends.as_mut_ptr()))?;
            for end in ends {
                check(libc::fcntl(end, libc::F_SETFL, libc::O_NONBLOCK))?;
                check(libc::fcntl(end, libc::F_SETFD, libc::FD_CLOEXEC))?;
            }
        }
        let [wake_read, wake_write] = ends;
        WAKE_PIPE.store(wake_write, Ordering::SeqCst);
        let mut ignored = 0;
        for (signal, number) in FORWARDED {
            if set_handler(signal, noting_handler())? == libc::SIG_IGN {
                ignored |= bit(number);
            }
        }
        Ok(HostSignals { wake_read, ignored })
    }

    /// Readable once a signal has arrived that `take` has not returned.
    pub fn wake_descriptor(&self) -> RawFd {
        self.wake_read
    }

    /// The lowest that has arrived.
    pub fn take(&self) -> Option<u8> {
        let arrived = ARRIVED.load(Ordering::SeqCst);
        if arrived == 0 {
            return None;
        }
        // Emptied before the bit goes, so one that arrives now leaves a byte behind.
        let mut bytes = [0u8; 64];
        // SAFETY: the buffer is writable for its length, and the pipe does not block.
        while unsafe { libc::read(self.wake_read, bytes.as_mut_ptr().cast(), bytes.len()) } > 0 {}
        let number = arrived.trailing_zeros() as u8 + 1;
        ARRIVED.fetch_and(!bit(number), Ordering::SeqCst);
        Some(number)
    }

    /// Stops this process as Linux's signal `number` would, until something continues it.
    pub fn stop(&self, number: u8) {
        let host = FORWARDED.iter().find(|&&(_, linux)| linux == number);
        // SIGTSTP for the terminal's, so that the shell says the right thing; it does nothing where
        // there is no shell that could continue us.
        let signal = host.map_or(libc::SIGSTOP, |&(host, _)| host);
        if signal != libc::SIGSTOP {
            let _ = set_handler(signal, libc::SIG_DFL);
        }
        // SAFETY: no pointers. It returns once the process runs again.
        unsafe { libc::raise(signal) };
        if signal != libc::SIGSTOP {
            let _ = set_handler(signal, noting_handler());
        }
        // The caller continues the program itself.
        ARRIVED.fetch_and(!bit(SIGCONT_ON_LINUX), Ordering::SeqCst);
    }
}
