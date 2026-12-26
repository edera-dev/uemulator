//! `futex` and the robust list.

use super::{SyscallEnd, SyscallResult};
#[cfg(freestanding)]
use crate::prelude::*;
use crate::user::errno::Errno;
use crate::user::futex::{
    FUTEX_OWNER_DIED, FUTEX_TID_MASK, FUTEX_WAITERS, FutexKey, FutexSleep, MATCH_ANY, Waiter,
};
use crate::user::host::ClockKind;
use crate::user::kernel::Kernel;
use crate::user::task::{Resumed, Task, Wait};

const FUTEX_WAIT: u32 = 0;
const FUTEX_WAKE: u32 = 1;
const FUTEX_REQUEUE: u32 = 3;
const FUTEX_CMP_REQUEUE: u32 = 4;
const FUTEX_WAKE_OP: u32 = 5;
const FUTEX_LOCK_PI: u32 = 6;
const FUTEX_UNLOCK_PI: u32 = 7;
const FUTEX_TRYLOCK_PI: u32 = 8;
const FUTEX_WAIT_BITSET: u32 = 9;
const FUTEX_WAKE_BITSET: u32 = 10;
const FUTEX_LOCK_PI2: u32 = 13;
const FUTEX_PRIVATE_FLAG: u32 = 128;
const FUTEX_CLOCK_REALTIME: u32 = 256;

/// `struct robust_list_head`.
const ROBUST_LIST_HEAD_BYTES: u64 = 24;

/// The operation of FUTEX_WAKE_OP on the second word: `OP << 28 | CMP << 24 | OPARG << 12 |
/// CMPARG`, both arguments signed 12-bit numbers.
struct WakeOperation {
    operation: u32,
    comparison: u32,
    argument: i32,
    compared_with: i32,
}

impl WakeOperation {
    /// In `operation`: the argument is a bit number.
    const ARGUMENT_SHIFT: u32 = 8;

    fn decode(encoded: u32) -> WakeOperation {
        let operation = encoded >> 28;
        let argument = (encoded << 8) as i32 >> 20;
        WakeOperation {
            operation: operation & !Self::ARGUMENT_SHIFT,
            comparison: (encoded >> 24) & 0xf,
            argument: if operation & Self::ARGUMENT_SHIFT != 0 {
                1i32.wrapping_shl(argument as u32)
            } else {
                argument
            },
            compared_with: (encoded << 20) as i32 >> 20,
        }
    }

    fn apply(&self, old: i32) -> Result<i32, Errno> {
        Ok(match self.operation {
            0 => self.argument,
            1 => old.wrapping_add(self.argument),
            2 => old | self.argument,
            3 => old & !self.argument,
            4 => old ^ self.argument,
            _ => return Err(Errno::ENOSYS),
        })
    }

    fn compare(&self, old: i32) -> Result<bool, Errno> {
        Ok(match self.comparison {
            0 => old == self.compared_with,
            1 => old != self.compared_with,
            2 => old < self.compared_with,
            3 => old <= self.compared_with,
            4 => old > self.compared_with,
            5 => old >= self.compared_with,
            _ => return Err(Errno::ENOSYS),
        })
    }
}

/// A count of tasks to wake: Linux looks at it after waking one.
fn wake_count(value: u32) -> u32 {
    (value as i32).max(1) as u32
}

fn requeue_count(value: u32) -> Result<u32, Errno> {
    if value as i32 >= 0 {
        Ok(value)
    } else {
        Err(Errno::EINVAL)
    }
}

impl Kernel {
    pub(super) fn sys_futex(&mut self, task: &mut Task, arguments: [u64; 6]) -> SyscallResult {
        let [
            address,
            operation,
            value,
            timeout,
            second_address,
            third_value,
        ] = arguments;
        let operation = operation as u32;
        let value = value as u32;
        // For the calls without a timeout this argument is a second count.
        let second_value = timeout as u32;
        let third_value = third_value as u32;
        let private = operation & FUTEX_PRIVATE_FLAG != 0;
        let command = operation & !(FUTEX_PRIVATE_FLAG | FUTEX_CLOCK_REALTIME);
        let clock = if operation & FUTEX_CLOCK_REALTIME != 0 {
            if !matches!(command, FUTEX_WAIT | FUTEX_WAIT_BITSET | FUTEX_LOCK_PI2) {
                return Err(Errno::ENOSYS.into());
            }
            ClockKind::Realtime
        } else {
            ClockKind::Monotonic
        };
        match command {
            FUTEX_WAIT => {
                self.wait_on_futex(task, address, private, value, MATCH_ANY, |kernel, task| {
                    kernel.futex_deadline(task, timeout, None)
                })
            }
            FUTEX_WAIT_BITSET => self.wait_on_futex(
                task,
                address,
                private,
                value,
                third_value,
                |kernel, task| kernel.futex_deadline(task, timeout, Some(clock)),
            ),
            FUTEX_WAKE | FUTEX_WAKE_BITSET => {
                let bitset = if command == FUTEX_WAKE {
                    MATCH_ANY
                } else {
                    third_value
                };
                if bitset == 0 {
                    return Err(Errno::EINVAL.into());
                }
                let key = self.futex_key(task, address, private)?;
                Ok(self.wake_futex(key, wake_count(value), bitset) as u64)
            }
            FUTEX_REQUEUE | FUTEX_CMP_REQUEUE => {
                let (wakes, moves) = (requeue_count(value)?, requeue_count(second_value)?);
                let from = self.futex_key(task, address, private)?;
                let to = self.futex_key(task, second_address, private)?;
                if command == FUTEX_CMP_REQUEUE && self.read_u32(task, address)? != third_value {
                    return Err(Errno::EAGAIN.into());
                }
                let woken = self.wake_futex(from, wakes, MATCH_ANY);
                Ok((woken + self.requeue_futex(from, to, moves)) as u64)
            }
            FUTEX_WAKE_OP => {
                let first = self.futex_key(task, address, private)?;
                let second = self.futex_key(task, second_address, private)?;
                let operation = WakeOperation::decode(third_value);
                let old = self.read_u32(task, second_address)? as i32;
                let new = operation.apply(old)?;
                self.write(task, second_address, &new.to_le_bytes())?;
                let matches = operation.compare(old)?;
                let mut woken = self.wake_futex(first, wake_count(value), MATCH_ANY);
                if matches {
                    woken += self.wake_futex(second, wake_count(second_value), MATCH_ANY);
                }
                Ok(woken as u64)
            }
            // The older one is on the real-time clock without saying so.
            FUTEX_LOCK_PI => self.lock_futex(task, address, private, timeout, ClockKind::Realtime),
            FUTEX_LOCK_PI2 => self.lock_futex(task, address, private, timeout, clock),
            FUTEX_TRYLOCK_PI => {
                let key = self.futex_key(task, address, private)?;
                if self.try_lock_futex(task, address, key)? {
                    Ok(0)
                } else {
                    Err(Errno::EAGAIN.into())
                }
            }
            FUTEX_UNLOCK_PI => {
                let word = self.read_u32(task, address)?;
                if word & FUTEX_TID_MASK != task.id {
                    return Err(Errno::EPERM.into());
                }
                let key = self.futex_key(task, address, private)?;
                self.pass_lock(task, address, key, 0)?;
                Ok(0)
            }
            // FUTEX_FD is gone from Linux, and glibc does without FUTEX_WAIT_REQUEUE_PI.
            _ => Err(Errno::ENOSYS.into()),
        }
    }

    /// `at` is a `struct timespec`, or 0 for no limit: a duration, or a point on `clock`.
    fn futex_deadline(
        &mut self,
        task: &Task,
        at: u64,
        clock: Option<ClockKind>,
    ) -> Result<Option<u64>, Errno> {
        if at == 0 {
            return Ok(None);
        }
        let time = self.read_timespec(task, at)?;
        let duration = clock.map_or(time, |clock| time.saturating_sub(self.host.now_ns(clock)));
        Ok(Some(self.now_ns().saturating_add(duration)))
    }

    /// The end of a call that slept; `None` if it has not slept yet.
    fn finish_futex_sleep(&mut self, task: &mut Task) -> Option<SyscallResult> {
        match task.futex? {
            FutexSleep::Woken => {
                task.futex = None;
                Some(Ok(0))
            }
            FutexSleep::Queued(_) if task.resumed == Some(Resumed::Deadline) => {
                self.leave_futex(task);
                Some(Err(Errno::ETIMEDOUT.into()))
            }
            FutexSleep::Queued(_) => Some(Err(SyscallEnd::Sleep(Wait {
                files: Vec::new(),
                deadline_ns: task.sleep_deadline_ns,
            }))),
        }
    }

    fn sleep_on_futex(
        &mut self,
        task: &mut Task,
        key: FutexKey,
        deadline_ns: Option<u64>,
        bitset: u32,
        is_owner_next: bool,
    ) -> SyscallResult {
        self.futexes.add(
            key,
            Waiter {
                task: task.id,
                bitset,
                is_owner_next,
            },
        );
        task.futex = Some(FutexSleep::Queued(key));
        task.sleep_deadline_ns = deadline_ns;
        Err(SyscallEnd::Sleep(Wait {
            files: Vec::new(),
            deadline_ns,
        }))
    }

    fn wait_on_futex(
        &mut self,
        task: &mut Task,
        address: u64,
        private: bool,
        value: u32,
        bitset: u32,
        deadline: impl FnOnce(&mut Self, &Task) -> Result<Option<u64>, Errno>,
    ) -> SyscallResult {
        if let Some(result) = self.finish_futex_sleep(task) {
            return result;
        }
        let deadline_ns = deadline(self, task)?;
        if bitset == 0 {
            return Err(Errno::EINVAL.into());
        }
        let key = self.futex_key(task, address, private)?;
        if self.read_u32(task, address)? != value {
            return Err(Errno::EAGAIN.into());
        }
        self.sleep_on_futex(task, key, deadline_ns, bitset, false)
    }

    /// Takes a priority-inheritance lock unless it has an owner, who then learns from the word
    /// that somebody waits only if the caller goes on to sleep.
    fn try_lock_futex(&mut self, task: &Task, address: u64, key: FutexKey) -> Result<bool, Errno> {
        let word = self.read_u32(task, address)?;
        let owner = word & FUTEX_TID_MASK;
        if owner == task.id {
            return Err(Errno::EDEADLK);
        }
        if owner != 0 {
            return if self.tasks.contains_key(&owner) {
                Ok(false)
            } else {
                Err(Errno::ESRCH)
            };
        }
        let mut taken = task.id | (word & FUTEX_OWNER_DIED);
        if self.futexes.waiters(key).next().is_some() {
            taken |= FUTEX_WAITERS;
        }
        self.write(task, address, &taken.to_le_bytes())?;
        Ok(true)
    }

    /// Priorities mean nothing to this scheduler, so what is left of the protocol is that the
    /// kernel hands the lock over.
    fn lock_futex(
        &mut self,
        task: &mut Task,
        address: u64,
        private: bool,
        timeout: u64,
        clock: ClockKind,
    ) -> SyscallResult {
        if let Some(result) = self.finish_futex_sleep(task) {
            return result;
        }
        let deadline_ns = self.futex_deadline(task, timeout, Some(clock))?;
        let key = self.futex_key(task, address, private)?;
        if self.try_lock_futex(task, address, key)? {
            return Ok(0);
        }
        let word = self.read_u32(task, address)? | FUTEX_WAITERS;
        self.write(task, address, &word.to_le_bytes())?;
        self.sleep_on_futex(task, key, deadline_ns, MATCH_ANY, true)
    }

    pub(super) fn sys_set_robust_list(
        &mut self,
        task: &mut Task,
        head: u64,
        size: u64,
    ) -> SyscallResult {
        if size != ROBUST_LIST_HEAD_BYTES {
            return Err(Errno::EINVAL.into());
        }
        task.robust_list = head;
        Ok(0)
    }

    pub(super) fn sys_get_robust_list(
        &mut self,
        task: &Task,
        id: u64,
        head: u64,
        size: u64,
    ) -> SyscallResult {
        let id = id as u32;
        let list = if id == 0 || id == task.id {
            task.robust_list
        } else {
            self.tasks.get(&id).ok_or(Errno::ESRCH)?.robust_list
        };
        self.write(task, size, &ROBUST_LIST_HEAD_BYTES.to_le_bytes())?;
        self.write(task, head, &list.to_le_bytes())?;
        Ok(0)
    }
}
