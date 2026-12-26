//! Who a process is: groups and sessions, users, capabilities, and `prctl`.

use super::SyscallResult;
#[cfg(freestanding)]
use crate::prelude::*;
use crate::user::credentials::{CAP_SETPCAP, IdChange, LAST_CAPABILITY};
use crate::user::errno::Errno;
use crate::user::kernel::Kernel;
use crate::user::signal::SIGNAL_COUNT;
use crate::user::task::{MAX_NAME, Process, Task, TaskId};

const MAX_GROUPS: u64 = 0x1_0000;

const CAPABILITY_VERSION_1: u32 = 0x1998_0330;
const CAPABILITY_VERSION_2: u32 = 0x2007_1026;
const CAPABILITY_VERSION_3: u32 = 0x2008_0522;
/// Effective, permitted and inheritable, 32 capabilities each.
const CAPABILITY_DATA_BYTES: usize = 12;

const PR_SET_PDEATHSIG: u32 = 1;
const PR_GET_PDEATHSIG: u32 = 2;
const PR_GET_DUMPABLE: u32 = 3;
const PR_SET_DUMPABLE: u32 = 4;
const PR_GET_KEEPCAPS: u32 = 7;
const PR_SET_KEEPCAPS: u32 = 8;
const PR_SET_NAME: u32 = 15;
const PR_GET_NAME: u32 = 16;
const PR_GET_SECCOMP: u32 = 21;
const PR_CAPBSET_READ: u32 = 23;
const PR_CAPBSET_DROP: u32 = 24;
const PR_GET_TSC: u32 = 25;
const PR_GET_SECUREBITS: u32 = 27;
const PR_SET_TIMERSLACK: u32 = 29;
const PR_GET_TIMERSLACK: u32 = 30;
const PR_SET_CHILD_SUBREAPER: u32 = 36;
const PR_GET_CHILD_SUBREAPER: u32 = 37;
const PR_SET_NO_NEW_PRIVS: u32 = 38;
const PR_GET_NO_NEW_PRIVS: u32 = 39;
const PR_CAP_AMBIENT: u32 = 47;
const PR_CAP_AMBIENT_IS_SET: u64 = 1;
const PR_CAP_AMBIENT_RAISE: u64 = 2;
const PR_CAP_AMBIENT_LOWER: u64 = 3;
const PR_CAP_AMBIENT_CLEAR_ALL: u64 = 4;
const PR_TSC_ENABLE: u32 = 1;
const SUID_DUMP_USER: u64 = 1;
/// Timers here are as exact as the host's.
const TIMER_SLACK_NS: u64 = 1;

/// The arguments of the `set*id` calls say "leave it" with -1.
fn changed(id: u64) -> Option<u32> {
    (id as u32 != u32::MAX).then_some(id as u32)
}

fn single(id: u64) -> Result<IdChange, Errno> {
    changed(id).map(IdChange::Set).ok_or(Errno::EINVAL)
}

/// Whose ids a `set*id` call changes.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum IdKind {
    User,
    Group,
}

impl Kernel {
    fn process_or_own(&self, task: &Task, id: u64) -> Result<(TaskId, &Process), Errno> {
        let id = if id as u32 == 0 {
            task.process
        } else {
            id as TaskId
        };
        let process = self.processes.get(&id).ok_or(Errno::ESRCH)?;
        Ok((id, process))
    }

    pub(super) fn sys_getpgid(&mut self, task: &Task, id: u64) -> SyscallResult {
        Ok(self.process_or_own(task, id)?.1.group as u64)
    }

    pub(super) fn sys_getsid(&mut self, task: &Task, id: u64) -> SyscallResult {
        Ok(self.process_or_own(task, id)?.1.session as u64)
    }

    pub(super) fn sys_setpgid(&mut self, task: &Task, id: u64, group: u64) -> SyscallResult {
        if (group as i32) < 0 {
            return Err(Errno::EINVAL.into());
        }
        let (id, process) = self.process_or_own(task, id)?;
        let (_, own) = self.process_or_own(task, 0)?;
        if id != task.process {
            if process.parent != task.process {
                return Err(Errno::ESRCH.into());
            }
            if process.session != own.session {
                return Err(Errno::EPERM.into());
            }
            if process.has_executed {
                return Err(Errno::EACCES.into());
            }
        }
        if process.session == id {
            return Err(Errno::EPERM.into());
        }
        let group = if group as u32 == 0 { id } else { group as u32 };
        let is_in_group =
            |other: &Process| other.group == group && other.session == process.session;
        if group != id && !self.processes.values().any(is_in_group) {
            return Err(Errno::EPERM.into());
        }
        if let Some(process) = self.processes.get_mut(&id) {
            process.group = group;
        }
        Ok(0)
    }

    pub(super) fn sys_setsid(&mut self, task: &Task) -> SyscallResult {
        let id = task.process;
        if self.processes.values().any(|process| process.group == id) {
            return Err(Errno::EPERM.into());
        }
        if let Some(process) = self.processes.get_mut(&id) {
            process.group = id;
            process.session = id;
        }
        Ok(id as u64)
    }

    fn change_ids(&mut self, task: &mut Task, kind: IdKind, change: IdChange) -> SyscallResult {
        match kind {
            IdKind::User => task.credentials.change_user(change)?,
            IdKind::Group => task.credentials.change_group(change)?,
        }
        if let Some(process) = self.processes.get_mut(&task.process) {
            process.user = task.credentials.user.real;
        }
        Ok(0)
    }

    pub(super) fn sys_setid(&mut self, task: &mut Task, kind: IdKind, id: u64) -> SyscallResult {
        self.change_ids(task, kind, single(id)?)
    }

    pub(super) fn sys_setreid(
        &mut self,
        task: &mut Task,
        kind: IdKind,
        real: u64,
        effective: u64,
    ) -> SyscallResult {
        let change = IdChange::RealEffective(changed(real), changed(effective));
        self.change_ids(task, kind, change)
    }

    pub(super) fn sys_setresid(
        &mut self,
        task: &mut Task,
        kind: IdKind,
        ids: [u64; 3],
    ) -> SyscallResult {
        self.change_ids(task, kind, IdChange::All(ids.map(changed)))
    }

    pub(super) fn sys_getresid(
        &mut self,
        task: &Task,
        kind: IdKind,
        places: [u64; 3],
    ) -> SyscallResult {
        let ids = match kind {
            IdKind::User => task.credentials.user,
            IdKind::Group => task.credentials.group,
        };
        for (at, id) in places.into_iter().zip([ids.real, ids.effective, ids.saved]) {
            self.write(task, at, &id.to_le_bytes())?;
        }
        Ok(0)
    }

    pub(super) fn sys_getgroups(&mut self, task: &Task, count: u64, at: u64) -> SyscallResult {
        let groups = &task.credentials.groups;
        let count = count as i32;
        if count != 0 {
            if usize::try_from(count).map_err(|_| Errno::EINVAL)? < groups.len() {
                return Err(Errno::EINVAL.into());
            }
            let bytes: Vec<u8> = groups
                .iter()
                .flat_map(|group| group.to_le_bytes())
                .collect();
            self.write(task, at, &bytes)?;
        }
        Ok(groups.len() as u64)
    }

    pub(super) fn sys_setgroups(&mut self, task: &mut Task, count: u64, at: u64) -> SyscallResult {
        if !task.credentials.may_set_groups() {
            return Err(Errno::EPERM.into());
        }
        let count = count as u32 as u64;
        if count > MAX_GROUPS {
            return Err(Errno::EINVAL.into());
        }
        let mut bytes = vec![0; count as usize * 4];
        self.read(task, at, &mut bytes)?;
        let groups = bytes.as_chunks::<4>().0.iter();
        task.credentials.groups = groups.map(|bytes| u32::from_le_bytes(*bytes)).collect();
        // Linux keeps them sorted, and `getgroups` shows it.
        task.credentials.groups.sort_unstable();
        Ok(0)
    }

    /// The number of `CAPABILITY_DATA_BYTES` structures for the version in the header at `at`,
    /// and the process it names.
    fn capability_header(&mut self, task: &Task, at: u64) -> Result<(usize, u32), Errno> {
        let version = self.read_u32(task, at)?;
        let process = self.read_u32(task, at.wrapping_add(4))?;
        match version {
            CAPABILITY_VERSION_1 => Ok((1, process)),
            CAPABILITY_VERSION_2 | CAPABILITY_VERSION_3 => Ok((2, process)),
            _ => {
                self.write(task, at, &CAPABILITY_VERSION_3.to_le_bytes())?;
                Err(Errno::EINVAL)
            }
        }
    }

    pub(super) fn sys_capget(&mut self, task: &Task, header: u64, data: u64) -> SyscallResult {
        let (count, id) = match self.capability_header(task, header) {
            // How a program asks which version there is.
            Err(Errno::EINVAL) if data == 0 => return Ok(0),
            other => other?,
        };
        let capabilities = if id == 0 || id == task.id {
            task.credentials.capabilities
        } else {
            let other = self.tasks.get(&id).ok_or(Errno::ESRCH)?;
            other.credentials.capabilities
        };
        if data == 0 {
            return Ok(0);
        }
        let mut bytes = Vec::new();
        for index in 0..count {
            for set in [
                capabilities.effective,
                capabilities.permitted,
                capabilities.inheritable,
            ] {
                bytes.extend_from_slice(&((set >> (32 * index)) as u32).to_le_bytes());
            }
        }
        self.write(task, data, &bytes)?;
        Ok(0)
    }

    pub(super) fn sys_capset(&mut self, task: &mut Task, header: u64, data: u64) -> SyscallResult {
        let (count, id) = self.capability_header(task, header)?;
        if id != 0 && id != task.id {
            return Err(Errno::EPERM.into());
        }
        let mut bytes = vec![0; count * CAPABILITY_DATA_BYTES];
        self.read(task, data, &mut bytes)?;
        let mut sets = [0u64; 3];
        for (index, word) in bytes.as_chunks::<4>().0.iter().enumerate() {
            sets[index % 3] |= (u32::from_le_bytes(*word) as u64) << (32 * (index / 3));
        }
        let [effective, permitted, inheritable] = sets;
        let old = task.credentials.capabilities;
        let mut may_inherit = old.inheritable | old.permitted;
        if task.credentials.is_capable(CAP_SETPCAP) {
            may_inherit |= old.bounding;
        }
        if permitted & !old.permitted != 0
            || effective & !permitted != 0
            || inheritable & !may_inherit != 0
        {
            return Err(Errno::EPERM.into());
        }
        let new = &mut task.credentials.capabilities;
        new.effective = effective;
        new.permitted = permitted;
        new.inheritable = inheritable;
        new.ambient &= permitted & inheritable;
        Ok(0)
    }

    pub(super) fn sys_prctl(&mut self, task: &mut Task, arguments: [u64; 6]) -> SyscallResult {
        let [option, argument, third, fourth, fifth, _] = arguments;
        let rest_is_zero = third == 0 && fourth == 0 && fifth == 0;
        let is_flag = argument <= 1;
        let flag = argument == 1;
        let invalid = Err(Errno::EINVAL.into());
        let process = self.processes.get_mut(&task.process).ok_or(Errno::ESRCH)?;
        match option as u32 {
            PR_SET_PDEATHSIG if argument <= SIGNAL_COUNT as u64 => {
                task.parent_death_signal = argument as u8;
            }
            PR_GET_PDEATHSIG => {
                let signal = task.parent_death_signal as u32;
                self.write(task, argument, &signal.to_le_bytes())?;
            }
            PR_GET_DUMPABLE => return Ok(process.is_dumpable as u64),
            PR_SET_DUMPABLE if is_flag => process.is_dumpable = argument == SUID_DUMP_USER,
            PR_GET_KEEPCAPS => return Ok(task.credentials.keep_capabilities as u64),
            PR_SET_KEEPCAPS if is_flag => task.credentials.keep_capabilities = flag,
            PR_SET_NAME => {
                let mut name = Vec::new();
                while name.len() < MAX_NAME {
                    let mut byte = [0];
                    let at = argument.wrapping_add(name.len() as u64);
                    self.read(task, at, &mut byte)?;
                    if byte[0] == 0 {
                        break;
                    }
                    name.push(byte[0]);
                }
                if task.id == task.process
                    && let Some(process) = self.processes.get_mut(&task.process)
                {
                    process.name = name.clone();
                }
                task.name = name;
            }
            PR_GET_NAME => {
                let mut name = task.name.clone();
                name.resize(MAX_NAME + 1, 0);
                self.write(task, argument, &name)?;
            }
            PR_GET_SECCOMP | PR_GET_SECUREBITS => return Ok(0),
            PR_CAPBSET_READ if argument <= LAST_CAPABILITY => {
                return Ok(task.credentials.capabilities.bounding >> argument & 1);
            }
            PR_CAPBSET_DROP if argument <= LAST_CAPABILITY => {
                if !task.credentials.is_capable(CAP_SETPCAP) {
                    return Err(Errno::EPERM.into());
                }
                task.credentials.capabilities.bounding &= !(1 << argument);
            }
            PR_GET_TSC => self.write(task, argument, &PR_TSC_ENABLE.to_le_bytes())?,
            // Slack is permission to be late, which nobody has to use.
            PR_SET_TIMERSLACK => {}
            PR_GET_TIMERSLACK => return Ok(TIMER_SLACK_NS),
            PR_SET_CHILD_SUBREAPER => process.child_subreaper = argument != 0,
            PR_GET_CHILD_SUBREAPER => {
                let value = process.child_subreaper as u32;
                self.write(task, argument, &value.to_le_bytes())?;
            }
            PR_SET_NO_NEW_PRIVS if flag && rest_is_zero => {
                task.credentials.no_new_privileges = true;
            }
            PR_GET_NO_NEW_PRIVS if argument == 0 && rest_is_zero => {
                return Ok(task.credentials.no_new_privileges as u64);
            }
            PR_CAP_AMBIENT if fourth == 0 && fifth == 0 => {
                return change_ambient(task, argument, third);
            }
            _ => return invalid,
        }
        Ok(0)
    }
}

fn change_ambient(task: &mut Task, operation: u64, capability: u64) -> SyscallResult {
    let capabilities = &mut task.credentials.capabilities;
    if operation == PR_CAP_AMBIENT_CLEAR_ALL && capability == 0 {
        capabilities.ambient = 0;
        return Ok(0);
    }
    if capability > LAST_CAPABILITY {
        return Err(Errno::EINVAL.into());
    }
    let bit = 1 << capability;
    match operation {
        PR_CAP_AMBIENT_IS_SET => return Ok((capabilities.ambient & bit != 0) as u64),
        PR_CAP_AMBIENT_LOWER => capabilities.ambient &= !bit,
        PR_CAP_AMBIENT_RAISE => {
            if capabilities.permitted & capabilities.inheritable & bit == 0 {
                return Err(Errno::EPERM.into());
            }
            capabilities.ambient |= bit;
        }
        _ => return Err(Errno::EINVAL.into()),
    }
    Ok(0)
}
