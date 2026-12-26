//! User, group and capability sets of a task.

use super::errno::Errno;
use super::host::Identity;
#[cfg(freestanding)]
use crate::prelude::*;

pub(crate) const ROOT: u32 = 0;
/// CAP_CHECKPOINT_RESTORE, the last one of Linux 6.12.
pub(crate) const LAST_CAPABILITY: u64 = 40;
const ALL_CAPABILITIES: u64 = (1 << (LAST_CAPABILITY + 1)) - 1;
const CAP_SETGID: u64 = 6;
const CAP_SETUID: u64 = 7;
pub(crate) const CAP_SETPCAP: u64 = 8;
const CAP_SYS_NICE: u64 = 23;
pub(crate) const CAP_SYS_ADMIN: u64 = 21;
pub(crate) const CAP_SYS_RESOURCE: u64 = 24;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Ids {
    pub real: u32,
    pub effective: u32,
    pub saved: u32,
    pub filesystem: u32,
}

impl Ids {
    fn all(id: u32) -> Ids {
        Ids {
            real: id,
            effective: id,
            saved: id,
            filesystem: id,
        }
    }

    fn holds(self, id: u32) -> bool {
        id == self.real || id == self.effective || id == self.saved
    }

    /// `setuid`: root changes all of them, anyone else the effective one.
    fn set(&mut self, id: u32, privileged: bool) -> Result<(), Errno> {
        if privileged {
            *self = Ids::all(id);
        } else if id == self.real || id == self.saved {
            self.effective = id;
            self.filesystem = id;
        } else {
            return Err(Errno::EPERM);
        }
        Ok(())
    }

    /// `setreuid`. `None` leaves one as it is.
    fn set_real_effective(
        &mut self,
        real: Option<u32>,
        effective: Option<u32>,
        privileged: bool,
    ) -> Result<(), Errno> {
        let old = *self;
        let may_be_real = |id| privileged || id == old.real || id == old.effective;
        if real.is_some_and(|id| !may_be_real(id))
            || effective.is_some_and(|id| !privileged && !old.holds(id))
        {
            return Err(Errno::EPERM);
        }
        self.real = real.unwrap_or(old.real);
        self.effective = effective.unwrap_or(old.effective);
        if real.is_some() || effective.is_some_and(|id| id != old.real) {
            self.saved = self.effective;
        }
        self.filesystem = self.effective;
        Ok(())
    }

    /// `setresuid`.
    fn set_all(&mut self, ids: [Option<u32>; 3], privileged: bool) -> Result<(), Errno> {
        let old = *self;
        if !privileged && ids.iter().flatten().any(|&id| !old.holds(id)) {
            return Err(Errno::EPERM);
        }
        let [real, effective, saved] = ids;
        self.real = real.unwrap_or(old.real);
        self.effective = effective.unwrap_or(old.effective);
        self.saved = saved.unwrap_or(old.saved);
        self.filesystem = self.effective;
        Ok(())
    }

    /// `setfsuid`: returns the old one and does not report failure.
    fn set_filesystem(&mut self, id: u32, privileged: bool) -> u32 {
        let old = self.filesystem;
        if id != u32::MAX && (privileged || self.holds(id) || id == old) {
            self.filesystem = id;
        }
        old
    }
}

/// Bit `n` is capability `n`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Capabilities {
    pub effective: u64,
    pub permitted: u64,
    pub inheritable: u64,
    pub bounding: u64,
    pub ambient: u64,
}

/// Each change is one variant of what the `set*id` calls do, so users and groups share the rules.
pub(crate) enum IdChange {
    Set(u32),
    RealEffective(Option<u32>, Option<u32>),
    All([Option<u32>; 3]),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Credentials {
    pub user: Ids,
    pub group: Ids,
    pub groups: Vec<u32>,
    pub capabilities: Capabilities,
    /// Keep the permitted capabilities when leaving root behind (`PR_SET_KEEPCAPS`).
    pub keep_capabilities: bool,
    pub no_new_privileges: bool,
}

impl Credentials {
    pub fn new(identity: Identity) -> Credentials {
        let own = if identity.user == ROOT {
            ALL_CAPABILITIES
        } else {
            0
        };
        Credentials {
            user: Ids::all(identity.user),
            group: Ids::all(identity.group),
            groups: identity.groups,
            capabilities: Capabilities {
                effective: own,
                permitted: own,
                inheritable: 0,
                bounding: ALL_CAPABILITIES,
                ambient: 0,
            },
            keep_capabilities: false,
            no_new_privileges: false,
        }
    }

    pub fn is_capable(&self, capability: u64) -> bool {
        self.capabilities.effective & (1 << capability) != 0
    }

    /// Whether a message (SCM_CREDENTIALS) may say it comes from these.
    pub fn may_claim(&self, user: u32, group: u32) -> bool {
        (self.user.holds(user) || self.is_capable(CAP_SETUID))
            && (self.group.holds(group) || self.is_capable(CAP_SETGID))
    }

    pub fn may_set_groups(&self) -> bool {
        self.is_capable(CAP_SETGID)
    }

    pub fn may_raise_priority(&self) -> bool {
        self.is_capable(CAP_SYS_NICE)
    }

    pub fn change_user(&mut self, change: IdChange) -> Result<(), Errno> {
        let old = self.user;
        let privileged = self.is_capable(CAP_SETUID);
        apply(&mut self.user, change, privileged)?;
        self.follow_user(old);
        Ok(())
    }

    pub fn change_group(&mut self, change: IdChange) -> Result<(), Errno> {
        let privileged = self.is_capable(CAP_SETGID);
        apply(&mut self.group, change, privileged)
    }

    pub fn change_filesystem_user(&mut self, id: u32) -> u32 {
        let privileged = self.is_capable(CAP_SETUID);
        self.user.set_filesystem(id, privileged)
    }

    pub fn change_filesystem_group(&mut self, id: u32) -> u32 {
        let privileged = self.is_capable(CAP_SETGID);
        self.group.set_filesystem(id, privileged)
    }

    /// capabilities(7), "Effect of user ID changes on capabilities".
    fn follow_user(&mut self, old: Ids) {
        let has_root = |ids: Ids| ids.holds(ROOT);
        if has_root(old) && !has_root(self.user) {
            if !self.keep_capabilities {
                self.capabilities.permitted = 0;
                self.capabilities.effective = 0;
            }
            self.capabilities.ambient = 0;
        }
        if old.effective == ROOT && self.user.effective != ROOT {
            self.capabilities.effective = 0;
        } else if old.effective != ROOT && self.user.effective == ROOT {
            self.capabilities.effective = self.capabilities.permitted;
        }
    }

    /// `execve` of a file without setuid bits or capabilities of its own.
    pub fn follow_exec(&mut self) {
        self.user.saved = self.user.effective;
        self.group.saved = self.group.effective;
        self.user.filesystem = self.user.effective;
        self.group.filesystem = self.group.effective;
        self.keep_capabilities = false;
        let capabilities = &mut self.capabilities;
        if self.user.effective == ROOT || self.user.real == ROOT {
            capabilities.permitted = capabilities.bounding | capabilities.inheritable;
            capabilities.effective = if self.user.effective == ROOT {
                capabilities.permitted
            } else {
                0
            };
        } else {
            capabilities.permitted = capabilities.ambient;
            capabilities.effective = capabilities.ambient;
        }
    }
}

fn apply(ids: &mut Ids, change: IdChange, privileged: bool) -> Result<(), Errno> {
    match change {
        IdChange::Set(id) => ids.set(id, privileged),
        IdChange::RealEffective(real, effective) => {
            ids.set_real_effective(real, effective, privileged)
        }
        IdChange::All(all) => ids.set_all(all, privileged),
    }
}
