//! `flock` and `fcntl` locks between the program's processes. Programs outside do not see them.

use core::ops::Range;

use super::errno::Errno;
use super::file::{FileTable, OpenFile};
use super::kernel::Kernel;
use super::task::TaskId;
#[cfg(freestanding)]
use crate::prelude::*;
use crate::sync::{Arc, Mutex, Weak};

/// The two kinds do not see one another, as on Linux.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum LockFamily {
    Whole,
    Range,
}

/// Weak, so that a lock ends with whatever holds it, however that ends.
#[derive(Clone)]
pub(crate) enum LockOwner {
    /// A process, by its descriptor table: `fork` copies it, and threads share it.
    Process(Weak<Mutex<FileTable>>),
    Description(Weak<OpenFile>),
}

impl LockOwner {
    fn is_gone(&self) -> bool {
        match self {
            LockOwner::Process(files) => files.strong_count() == 0,
            LockOwner::Description(file) => file.strong_count() == 0,
        }
    }
}

impl PartialEq for LockOwner {
    fn eq(&self, other: &Self) -> bool {
        match (self, other) {
            (LockOwner::Process(one), LockOwner::Process(other)) => one.ptr_eq(other),
            (LockOwner::Description(one), LockOwner::Description(other)) => one.ptr_eq(other),
            _ => false,
        }
    }
}

#[derive(Clone)]
pub(crate) struct Lock {
    /// Device and inode.
    pub file: (u64, u64),
    pub family: LockFamily,
    pub owner: LockOwner,
    pub process: TaskId,
    pub exclusive: bool,
    /// The end of a lock to the end of the file is `END_OF_FILE`.
    pub range: Range<u64>,
}

pub(crate) const END_OF_FILE: u64 = i64::MAX as u64 + 1;

#[derive(Default)]
pub(crate) struct LockTable {
    locks: Vec<Lock>,
    waiting: Vec<TaskId>,
    /// Something was unlocked since the waiting ones looked.
    released: bool,
}

impl LockTable {
    fn is_same(one: &Lock, other: &Lock) -> bool {
        one.file == other.file && one.family == other.family && one.owner == other.owner
    }

    /// A lock that keeps `wanted` from being taken.
    pub fn conflict(&mut self, wanted: &Lock) -> Option<&Lock> {
        self.locks.retain(|lock| !lock.owner.is_gone());
        self.locks.iter().find(|lock| {
            lock.file == wanted.file
                && lock.family == wanted.family
                && lock.owner != wanted.owner
                && (lock.exclusive || wanted.exclusive)
                && lock.range.start < wanted.range.end
                && wanted.range.start < lock.range.end
        })
    }

    /// Takes `wanted`, which must not conflict, in place of what its owner has in that range.
    pub fn take(&mut self, wanted: Lock) {
        self.release(&wanted);
        self.locks.push(wanted);
    }

    /// Unlocks `gone.range` for its owner, which may split a lock in two.
    pub fn release(&mut self, gone: &Lock) {
        let mut kept = Vec::new();
        self.locks.retain(|lock| {
            let overlaps = lock.range.start < gone.range.end && gone.range.start < lock.range.end;
            if !Self::is_same(lock, gone) || !overlaps {
                return true;
            }
            for range in [
                lock.range.start..gone.range.start,
                gone.range.end..lock.range.end,
            ] {
                if range.start < range.end {
                    kept.push(Lock {
                        range,
                        ..lock.clone()
                    });
                }
            }
            false
        });
        self.locks.extend(kept);
        self.released = true;
    }

    fn holds(&self, owner: &LockOwner) -> bool {
        self.locks.iter().any(|lock| lock.owner == *owner)
    }
}

impl Kernel {
    /// Before a task sleeps for a lock.
    pub fn wait_for_lock(&mut self, task: TaskId) {
        // What was unlocked before does not concern it: it just looked.
        if self.locks.waiting.is_empty() {
            self.locks.released = false;
        }
        self.locks.waiting.push(task);
    }

    /// Lets the waiting tasks look again if a lock went away. Called after every turn, since a lock
    /// also ends with its owner.
    pub fn wake_lock_waiters(&mut self) {
        let locks = &mut self.locks;
        if locks.waiting.is_empty()
            || !(locks.released || locks.locks.iter().any(|lock| lock.owner.is_gone()))
        {
            return;
        }
        locks.released = false;
        for task in core::mem::take(&mut locks.waiting) {
            self.wake(task);
        }
    }

    /// Closing any descriptor of a file ends the process's `fcntl` locks on it.
    pub fn release_process_locks(&mut self, files: &Arc<Mutex<FileTable>>, closed: &OpenFile) {
        let owner = LockOwner::Process(Arc::downgrade(files));
        if !self.locks.holds(&owner) {
            return;
        }
        if let Ok(file) = lock_identity(closed) {
            self.locks.release(&Lock {
                file,
                family: LockFamily::Range,
                owner,
                process: 0,
                exclusive: false,
                range: 0..END_OF_FILE,
            });
        }
    }
}

pub(crate) fn lock_identity(file: &OpenFile) -> Result<(u64, u64), Errno> {
    let metadata = file.object.metadata()?;
    Ok((metadata.device, metadata.inode))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lock(owner: &LockOwner, exclusive: bool, range: Range<u64>) -> Lock {
        Lock {
            file: (1, 2),
            family: LockFamily::Range,
            owner: owner.clone(),
            process: 1,
            exclusive,
            range,
        }
    }

    #[test]
    fn unlocking_the_middle_of_a_range_leaves_both_ends_locked() {
        let tables = [Arc::new(Mutex::default()), Arc::new(Mutex::default())];
        let [one, other] =
            [0, 1].map(|index: usize| LockOwner::Process(Arc::downgrade(&tables[index])));
        let mut locks = LockTable::default();
        locks.take(lock(&one, true, 0..100));
        locks.release(&lock(&one, true, 40..60));
        let free =
            |locks: &mut LockTable, range| locks.conflict(&lock(&other, false, range)).is_none();
        assert!(free(&mut locks, 40..60));
        assert!(!free(&mut locks, 39..60));
        assert!(!free(&mut locks, 40..61));
        // Its own locks never stop the owner, and one made shared lets the other read.
        assert!(locks.conflict(&lock(&one, true, 0..100)).is_none());
        locks.take(lock(&one, false, 0..40));
        assert!(free(&mut locks, 0..60));
        assert!(locks.conflict(&lock(&other, true, 0..10)).is_some());
    }

    #[test]
    fn a_lock_ends_with_its_owner() {
        let table = Arc::new(Mutex::default());
        let other = Arc::new(Mutex::default());
        let mut locks = LockTable::default();
        locks.take(lock(
            &LockOwner::Process(Arc::downgrade(&table)),
            true,
            0..END_OF_FILE,
        ));
        let wanted = lock(&LockOwner::Process(Arc::downgrade(&other)), true, 5..6);
        assert!(locks.conflict(&wanted).is_some());
        drop(table);
        assert!(locks.conflict(&wanted).is_none());
    }
}
