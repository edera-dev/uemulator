//! `signalfd`: a descriptor that reads the signals its mask names. It reads the process that made
//! it, also from a child that inherited it, where Linux reads the reader's own.

use super::errno::Errno;
use super::file::FileObject;
use super::host::{FileKind, Metadata, PollEvents};
use super::signal::{PendingSignals, SI_TIMER, SIGBUS, SIGCHLD, SIGFPE, SIGILL, SIGSEGV, SIGTRAP};
use super::signal::{SignalInfo, SignalSet};
use super::task::Shared;
use crate::sync::Mutex;

/// `struct signalfd_siginfo`.
const RECORD_BYTES: usize = 128;

pub(crate) struct SignalFile {
    pub pending: Shared<PendingSignals>,
    pub mask: Mutex<SignalSet>,
}

impl SignalFile {
    pub fn set_mask(&self, mask: SignalSet) {
        *self.mask.lock().unwrap() = mask.without(SignalSet::UNBLOCKABLE);
    }
}

impl FileObject for SignalFile {
    fn read(&self, buffer: &mut [u8]) -> Result<usize, Errno> {
        if buffer.len() < RECORD_BYTES {
            return Err(Errno::EINVAL);
        }
        let mask = *self.mask.lock().unwrap();
        let mut pending = self.pending.lock().unwrap();
        let mut count = 0;
        for record in buffer.as_chunks_mut::<RECORD_BYTES>().0 {
            let Some(info) = pending.take(None, mask) else {
                break;
            };
            record.copy_from_slice(&convert(&info));
            count += RECORD_BYTES;
        }
        if count == 0 {
            return Err(Errno::EAGAIN);
        }
        Ok(count)
    }

    fn metadata(&self) -> Result<Metadata, Errno> {
        // An anonymous inode has no type; a regular file with its permissions is the closest.
        Ok(Metadata {
            kind: FileKind::Regular,
            permissions: 0o600,
            links: 1,
            ..Default::default()
        })
    }

    fn poll(&self) -> PollEvents {
        let mask = *self.mask.lock().unwrap();
        if self.pending.lock().unwrap().set(None).intersects(mask) {
            PollEvents::IN
        } else {
            PollEvents::default()
        }
    }

    fn signal_file(&self) -> Option<&SignalFile> {
        Some(self)
    }
}

/// The fields of a `siginfo_t` at `from` are at `to` here.
fn convert(info: &SignalInfo) -> [u8; RECORD_BYTES] {
    let number = info.number();
    let is_fault = matches!(number, SIGILL | SIGFPE | SIGSEGV | SIGBUS | SIGTRAP);
    // (from, to, bytes)
    let fields: &[(usize, usize, usize)] = if info.code() == SI_TIMER {
        &[(16, 24, 4), (20, 32, 4), (24, 44, 4), (24, 48, 8)]
    } else if number == SIGCHLD && info.code() > 0 {
        &[
            (16, 12, 4),
            (20, 16, 4),
            (24, 40, 4),
            (32, 56, 8),
            (40, 64, 8),
        ]
    } else if is_fault && info.code() > 0 {
        &[(16, 72, 8)]
    } else {
        &[(16, 12, 4), (20, 16, 4), (24, 44, 4), (24, 48, 8)]
    };
    let mut record = [0; RECORD_BYTES];
    // Number, errno and code.
    record[..12].copy_from_slice(&info.bytes[..12]);
    for &(from, to, bytes) in fields {
        record[to..to + bytes].copy_from_slice(&info.bytes[from..from + bytes]);
    }
    record
}
