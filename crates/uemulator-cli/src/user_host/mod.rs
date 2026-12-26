//! The host behind `uemulator run`: this process's files, clocks and terminal. What is the same
//! everywhere is here; each system has its own `StdHost`, for paths, files and waiting have
//! nothing in common between Unix and Windows (`docs/plans/52-user-mode.md`, "Hosts").

#[cfg(unix)]
mod signals;
#[cfg(unix)]
mod stream;
#[cfg(unix)]
mod terminal;
#[cfg(unix)]
mod unix;
#[cfg(windows)]
mod windows;

use std::time::{Instant, SystemTime, UNIX_EPOCH};

use uemulator::ClockKind;

#[cfg(unix)]
pub use unix::StdHost;
#[cfg(windows)]
pub use windows::StdHost;

fn clock_ns(clock: ClockKind, started: Instant) -> u64 {
    let elapsed = match clock {
        ClockKind::Realtime => SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default(),
        ClockKind::Monotonic => started.elapsed(),
    };
    elapsed.as_nanos() as u64
}

fn fill_random(buffer: &mut [u8]) {
    getrandom::fill(buffer).expect("the host has random numbers");
}
