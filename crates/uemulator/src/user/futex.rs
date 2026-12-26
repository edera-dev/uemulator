//! Who sleeps on which futex. One vCPU runs all tasks, so a look at a futex's word and what
//! follows from it cannot be interleaved with another task.

use alloc::collections::{BTreeMap, VecDeque};

use super::address_space::{Access, USER_END};
use super::errno::Errno;
use super::kernel::Kernel;
use super::memory::{Frame, PAGE_MASK};
use super::task::{Task, TaskId};
#[cfg(freestanding)]
use crate::prelude::*;

const WORD_BYTES: u64 = 4;
/// Bits of the word that the C library, for robust futexes, and the kernel agree on.
pub(crate) const FUTEX_WAITERS: u32 = 0x8000_0000;
pub(crate) const FUTEX_OWNER_DIED: u32 = 0x4000_0000;
pub(crate) const FUTEX_TID_MASK: u32 = 0x3fff_ffff;
pub(crate) const MATCH_ANY: u32 = u32::MAX;

/// Linux stops here too: the list is the program's, and it may be a ring.
const ROBUST_LIST_LIMIT: usize = 2048;
/// In the lowest bit of a robust list's pointers: the lock inherits priority.
const ROBUST_ENTRY_PI: u64 = 1;

/// What a futex is, whatever address it is mapped at.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum FutexKey {
    /// In memory that a fork copies, so the address space (by its top page table) and the address.
    Private(Frame, u64),
    /// In a shared mapping: the page and the offset in it.
    Shared(Frame, u64),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Waiter {
    pub task: TaskId,
    /// Woken by those whose bits meet these.
    pub bitset: u32,
    /// Waits in FUTEX_LOCK_PI: it is given the lock, not only woken.
    pub is_owner_next: bool,
}

/// Where a task is with a futex call that slept.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum FutexSleep {
    Queued(FutexKey),
    /// Taken off the queue by a wake-up: the call must report it when it runs again, or the
    /// wake-up is lost.
    Woken,
}

#[derive(Default)]
pub(crate) struct FutexTable {
    queues: BTreeMap<FutexKey, VecDeque<Waiter>>,
}

impl FutexTable {
    pub fn add(&mut self, key: FutexKey, waiter: Waiter) {
        self.queues.entry(key).or_default().push_back(waiter);
    }

    pub fn waiters(&self, key: FutexKey) -> impl Iterator<Item = &Waiter> {
        self.queues.get(&key).into_iter().flatten()
    }

    /// Takes the first waiter that `accept`s.
    fn take(&mut self, key: FutexKey, accept: impl Fn(&Waiter) -> bool) -> Option<Waiter> {
        let queue = self.queues.get_mut(&key)?;
        let index = queue.iter().position(accept)?;
        let waiter = queue.remove(index);
        if queue.is_empty() {
            self.queues.remove(&key);
        }
        waiter
    }
}

impl Kernel {
    /// `private` is FUTEX_PRIVATE_FLAG: the caller promises that no other process looks at it.
    pub fn futex_key(
        &mut self,
        task: &Task,
        address: u64,
        private: bool,
    ) -> Result<FutexKey, Errno> {
        if !address.is_multiple_of(WORD_BYTES) {
            return Err(Errno::EINVAL);
        }
        if address >= USER_END {
            return Err(Errno::EFAULT);
        }
        let mut space = task.address_space.lock().unwrap();
        if !private {
            let (_, area) = space.area_at(address).ok_or(Errno::EFAULT)?;
            if area.shared {
                let frame = space
                    .touch(&mut self.memory, address, Access::Read)
                    .map_err(|_| Errno::EFAULT)?;
                return Ok(FutexKey::Shared(frame, address & PAGE_MASK));
            }
        }
        Ok(FutexKey::Private(space.root, address))
    }

    /// Wakes up to `count` tasks and returns how many.
    pub fn wake_futex(&mut self, key: FutexKey, count: u32, bitset: u32) -> u32 {
        let mut woken = 0;
        while woken < count {
            let accept = |waiter: &Waiter| waiter.bitset & bitset != 0 && !waiter.is_owner_next;
            let Some(waiter) = self.futexes.take(key, accept) else {
                break;
            };
            self.wake_waiter(waiter.task);
            woken += 1;
        }
        woken
    }

    fn wake_waiter(&mut self, id: TaskId) {
        if let Some(task) = self.tasks.get_mut(&id) {
            task.futex = Some(FutexSleep::Woken);
            self.wake(id);
        }
    }

    /// Moves up to `count` tasks to the queue of another futex, still asleep.
    pub fn requeue_futex(&mut self, from: FutexKey, to: FutexKey, count: u32) -> u32 {
        let mut waiters = Vec::new();
        while (waiters.len() as u32) < count
            && let Some(waiter) = self.futexes.take(from, |waiter| !waiter.is_owner_next)
        {
            waiters.push(waiter);
        }
        for &waiter in &waiters {
            if let Some(task) = self.tasks.get_mut(&waiter.task) {
                task.futex = Some(FutexSleep::Queued(to));
                self.futexes.add(to, waiter);
            }
        }
        waiters.len() as u32
    }

    /// Gives a priority-inheritance lock to its next waiter, or nobody. `died` is
    /// FUTEX_OWNER_DIED if its owner is gone.
    pub fn pass_lock(
        &mut self,
        task: &Task,
        address: u64,
        key: FutexKey,
        died: u32,
    ) -> Result<(), Errno> {
        let next = self.futexes.waiters(key).find(|next| next.is_owner_next);
        let word = next.map_or(0, |next| next.task | FUTEX_WAITERS) | died;
        self.write(task, address, &word.to_le_bytes())?;
        if let Some(waiter) = self.futexes.take(key, |waiter| waiter.is_owner_next) {
            self.wake_waiter(waiter.task);
        }
        Ok(())
    }

    /// Forgets the sleep of a call that will not run again: it timed out, a signal ended it, or
    /// the task is gone.
    pub fn leave_futex(&mut self, task: &mut Task) {
        if let Some(FutexSleep::Queued(key)) = task.futex.take() {
            self.futexes.take(key, |waiter| waiter.task == task.id);
        }
    }

    /// Marks the locks that a dying task holds and wakes a waiter of each
    /// (`Documentation/locking/robust-futexes.rst`). Memory that cannot be read ends it quietly.
    pub fn release_robust_list(&mut self, task: &mut Task) {
        let head = core::mem::take(&mut task.robust_list);
        if head != 0 {
            let _ = self.walk_robust_list(task, head);
        }
    }

    fn walk_robust_list(&mut self, task: &Task, head: u64) -> Result<(), Errno> {
        let mut entry = self.read_u64(task, head)?;
        let offset = self.read_u64(task, head.wrapping_add(8))?;
        // The lock it was taking or releasing, which may be on the list or not.
        let pending = self.read_u64(task, head.wrapping_add(16))?;
        for _ in 0..ROBUST_LIST_LIMIT {
            let address = entry & !ROBUST_ENTRY_PI;
            if address == head {
                break;
            }
            // Read first: whoever is woken may free the entry.
            let next = self.read_u64(task, address);
            if address != pending & !ROBUST_ENTRY_PI {
                self.release_dead_lock(task, entry, offset)?;
            }
            entry = next?;
        }
        if pending & !ROBUST_ENTRY_PI != 0 {
            self.release_dead_lock(task, pending, offset)?;
        }
        Ok(())
    }

    fn release_dead_lock(&mut self, task: &Task, entry: u64, offset: u64) -> Result<(), Errno> {
        let address = (entry & !ROBUST_ENTRY_PI).wrapping_add(offset);
        let key = self.futex_key(task, address, false)?;
        let word = self.read_u32(task, address)?;
        if word & FUTEX_TID_MASK != task.id {
            return Ok(());
        }
        if entry & ROBUST_ENTRY_PI != 0 {
            return self.pass_lock(task, address, key, FUTEX_OWNER_DIED);
        }
        let word = (word & FUTEX_WAITERS) | FUTEX_OWNER_DIED;
        self.write(task, address, &word.to_le_bytes())?;
        if word & FUTEX_WAITERS != 0 {
            self.wake_futex(key, 1, MATCH_ANY);
        }
        Ok(())
    }
}
