//! Dictionary-attack protection (Part 1, "Dictionary Attack Protection"; Part 3,
//! `TPM2_DictionaryAttackLockReset` and `TPM2_DictionaryAttackParameters`).
//!
//! A wrong authorization value for a DA-protected entity (an object without `noDA`, an NV index
//! without `TPMA_NV_NO_DA`) counts one failure; at `max_tries` failures every DA-protected
//! entity answers `TPM_RC_LOCKOUT` to anything that uses its value, until a failure heals every
//! `recovery_seconds` or the lockout hierarchy resets the count. A wrong lockout authorization
//! shuts out the lockout hierarchy itself for `lockout_recovery_seconds` of TPM time, a TPM
//! Reset included (the time counts again from the reset), or until the next TPM Reset when that
//! is 0 (the reference implementation's `DAStartup`). Hierarchies other than lockout, PCRs and hash sequences are exempt, and
//! so is a policy session that does not use the value (no `PolicyAuthValue` or
//! `PolicyPassword`): it proves nothing about the value, so failing it guesses nothing.
//!
//! The parameters, the count and whether the lockout hierarchy is shut out persist in the store
//! (`LOCKOUT_KEY`), so a guest cannot end either lockout by rebooting. Healing runs on TPM time, which starts over at each TPM Reset (the
//! reference implementation keeps it in NV across resets; here time off does not heal). The
//! reference implementation also counts a failure when a TPM starts after a shutdown that was
//! not orderly; this one does not, since an emulator's power loss is not an attack.
#[cfg(freestanding)]
use crate::prelude::*;

use super::engine::{Response, Tpm, end_of};
use super::hierarchy::STORE_VERSION;
use super::spec::*;
use super::wire::{Reader, marshal};
use crate::snapshot::Snapshot;

const LOCKOUT_KEY: &[u8] = b"tpm/lockout";
const MS_PER_SECOND: u64 = 1000;
/// The defaults until `TPM2_DictionaryAttackParameters` changes them: 32 tries, one healed
/// every two hours, the lockout hierarchy shut out for a day after a wrong value.
const DEFAULT_MAX_TRIES: u32 = 32;
const DEFAULT_RECOVERY_SECONDS: u32 = 7200;
const DEFAULT_LOCKOUT_RECOVERY_SECONDS: u32 = 86400;

#[derive(Clone, Snapshot)]
pub(super) struct DictionaryAttack {
    pub max_tries: u32,
    /// 0 turns DA protection off: failures are not counted.
    pub recovery_seconds: u32,
    /// 0: a lockout that only a TPM Reset ends.
    pub lockout_recovery_seconds: u32,
    pub failed_tries: u32,
    /// TPM time the last failure healed (or the count started), for self-healing. Volatile.
    pub heal_from_ms: u64,
    /// TPM time the lockout authorization failed, while it is shut out. Whether it is shut out
    /// persists; after a TPM Reset the recovery time counts from the reset.
    pub lockout_failed_ms: Option<u64>,
}

impl DictionaryAttack {
    pub fn new() -> Self {
        DictionaryAttack {
            max_tries: DEFAULT_MAX_TRIES,
            recovery_seconds: DEFAULT_RECOVERY_SECONDS,
            lockout_recovery_seconds: DEFAULT_LOCKOUT_RECOVERY_SECONDS,
            failed_tries: 0,
            heal_from_ms: 0,
            lockout_failed_ms: None,
        }
    }

    fn encode(&self) -> Vec<u8> {
        marshal(|writer| {
            writer.u8(STORE_VERSION);
            writer.u32(self.max_tries);
            writer.u32(self.recovery_seconds);
            writer.u32(self.lockout_recovery_seconds);
            writer.u32(self.failed_tries);
            writer.u8(self.lockout_failed_ms.is_some() as u8);
        })
    }

    fn decode(bytes: &[u8]) -> Option<Self> {
        let mut reader = Reader::new(bytes);
        if reader.u8().ok()? != STORE_VERSION {
            return None;
        }
        let mut state = DictionaryAttack {
            max_tries: reader.u32().ok()?,
            recovery_seconds: reader.u32().ok()?,
            lockout_recovery_seconds: reader.u32().ok()?,
            failed_tries: reader.u32().ok()?,
            heal_from_ms: 0,
            lockout_failed_ms: None,
        };
        // Decoding is a TPM Reset: TPM time is 0 again. With no recovery time only the reset
        // could end the lockout, and it just did.
        if reader.u8().ok()? != 0 && state.lockout_recovery_seconds != 0 {
            state.lockout_failed_ms = Some(0);
        }
        (reader.remaining() == 0).then_some(state)
    }

    pub fn in_lockout(&self) -> bool {
        self.failed_tries >= self.max_tries
    }
}

impl Tpm {
    pub(super) fn load_dictionary_attack(&mut self) {
        self.dictionary_attack = self
            .store_get(LOCKOUT_KEY.to_vec())
            .as_deref()
            .and_then(DictionaryAttack::decode)
            .unwrap_or_else(DictionaryAttack::new);
    }

    /// Writes the persistent part. A store that fails keeps the count in memory only: still
    /// enforced until the next reset, which is the best a TPM without NV could do.
    fn save_dictionary_attack(&self) {
        let _ = self.store_set(LOCKOUT_KEY, &self.dictionary_attack.encode());
    }

    /// Runs before every command: heals failures whose time has come and ends a lockout of the
    /// lockout hierarchy that has run its course.
    pub(super) fn heal_dictionary_attack(&mut self) {
        let now = self.now_ms();
        let state = &mut self.dictionary_attack;
        if let Some(failed) = state.lockout_failed_ms
            && state.lockout_recovery_seconds != 0
            && now.saturating_sub(failed) >= state.lockout_recovery_seconds as u64 * MS_PER_SECOND
        {
            state.lockout_failed_ms = None;
            self.save_dictionary_attack();
        }
        let state = &mut self.dictionary_attack;
        if state.recovery_seconds == 0 || state.failed_tries == 0 {
            state.heal_from_ms = now;
            return;
        }
        let interval = state.recovery_seconds as u64 * MS_PER_SECOND;
        let before = state.failed_tries;
        while state.failed_tries > 0 && now.saturating_sub(state.heal_from_ms) >= interval {
            state.failed_tries -= 1;
            state.heal_from_ms += interval;
        }
        if state.failed_tries != before {
            self.save_dictionary_attack();
        }
    }

    /// Whether `handle`'s authorization value may not be used now (`TPM_RC_LOCKOUT`).
    pub(super) fn locked_out(&self, handle: u32, da_protected: bool) -> bool {
        if handle == RH_LOCKOUT {
            return self.dictionary_attack.lockout_failed_ms.is_some();
        }
        da_protected && self.dictionary_attack.in_lockout()
    }

    /// A wrong authorization value for `handle`, which `authorize` found DA-protected.
    pub(super) fn record_authorization_failure(&mut self, handle: u32) {
        let now = self.now_ms();
        let state = &mut self.dictionary_attack;
        if handle == RH_LOCKOUT {
            state.lockout_failed_ms = Some(now);
            self.save_dictionary_attack();
            return;
        }
        if state.recovery_seconds == 0 {
            return;
        }
        if state.failed_tries == 0 {
            state.heal_from_ms = now;
        }
        state.failed_tries = state.failed_tries.saturating_add(1);
        self.save_dictionary_attack();
    }

    pub(super) fn dictionary_attack_lock_reset(
        &mut self,
        parameters: &mut Reader,
    ) -> Result<Response, u32> {
        end_of(parameters)?;
        let mut state = self.dictionary_attack.clone();
        state.failed_tries = 0;
        self.store_set(LOCKOUT_KEY, &state.encode())?;
        self.dictionary_attack = state;
        Ok(Response::empty())
    }

    pub(super) fn dictionary_attack_parameters(
        &mut self,
        parameters: &mut Reader,
    ) -> Result<Response, u32> {
        let max_tries = parameters.u32()?;
        let recovery_seconds = parameters.u32()?;
        let lockout_recovery_seconds = parameters.u32()?;
        end_of(parameters)?;
        let mut state = self.dictionary_attack.clone();
        state.max_tries = max_tries;
        state.recovery_seconds = recovery_seconds;
        state.lockout_recovery_seconds = lockout_recovery_seconds;
        // The reference implementation keeps the count within the new limit.
        state.failed_tries = state.failed_tries.min(max_tries);
        self.store_set(LOCKOUT_KEY, &state.encode())?;
        self.dictionary_attack = state;
        Ok(Response::empty())
    }
}
