//! What a PID file descriptor leads to: readable once the process has ended.

use core::sync::atomic::{AtomicBool, Ordering};

use super::errno::Errno;
use super::file::FileObject;
use super::host::{FileKind, Metadata, PollEvents};
use super::task::TaskId;
#[cfg(freestanding)]
use crate::prelude::*;
use crate::sync::Arc;

pub(crate) struct ProcessFile {
    pub process: TaskId,
    /// The process's own flag, since its id may be another's by the time somebody looks.
    pub has_ended: Arc<AtomicBool>,
}

impl FileObject for ProcessFile {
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
        if self.has_ended.load(Ordering::Relaxed) {
            PollEvents::IN
        } else {
            PollEvents::default()
        }
    }

    fn process(&self) -> Option<TaskId> {
        Some(self.process)
    }
}
