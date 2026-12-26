//! Signals. TODO(signals): handlers, masks, delivery between processes; for now every signal ends
//! the program.

#[cfg(freestanding)]
use crate::prelude::*;

pub(crate) const SIGILL: u8 = 4;
pub(crate) const SIGTRAP: u8 = 5;
pub(crate) const SIGBUS: u8 = 7;
pub(crate) const SIGFPE: u8 = 8;
pub(crate) const SIGKILL: u8 = 9;
pub(crate) const SIGSEGV: u8 = 11;

/// Bit `n - 1` is signal `n`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct SignalSet(pub u64);

/// One signal's disposition, as `rt_sigaction` reads and writes it.
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct SignalAction {
    pub handler: u64,
    pub flags: u64,
    pub restorer: u64,
    pub mask: SignalSet,
}

pub(crate) const SIGNAL_COUNT: usize = 64;

#[derive(Clone)]
pub(crate) struct SignalHandlers {
    pub actions: Vec<SignalAction>,
}

impl Default for SignalHandlers {
    fn default() -> Self {
        SignalHandlers {
            actions: vec![SignalAction::default(); SIGNAL_COUNT],
        }
    }
}

/// A signal the running instruction caused.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct FaultSignal {
    pub number: u8,
    /// `si_code`.
    pub code: i32,
    /// `si_addr`.
    pub address: u64,
}
