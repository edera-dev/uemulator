//! Authorization sessions (Part 1, "Authorizations and Acknowledgments", "Session-based
//! encryption" and "Policy"; Part 3, "Session Commands" and "Enhanced Authorization"): password,
//! HMAC and policy sessions, bound and salted ones, AES-CFB parameter encryption, and the policy
//! commands `PolicyPCR`, `PolicyAuthValue`, `PolicyPassword`, `PolicyCommandCode`, `PolicyOR`,
//! `PolicySecret`, `PolicyAuthorize`, `PolicyAuthorizeNV`, `PolicyGetDigest` and
//! `PolicyRestart`.
//!
//! Every command goes through `authorize` before it runs and `respond` after. The order of the
//! work matters and follows the reference implementation's `ExecCommand`: the command HMAC covers
//! the parameters as they arrived (encrypted), decryption happens after the check, the response
//! parameter is encrypted before the response HMAC is computed over it, and the response HMAC
//! uses the entity's authorization value as it is after the command, which is the new one after
//! `TPM2_HierarchyChangeAuth`.
//!
//! Audit sessions are not implemented; a session that asks for audit is refused. A session
//! present only for parameter encryption has its command HMAC ignored (its response HMAC is
//! computed): no authorization rests on it.
#[cfg(freestanding)]
use crate::prelude::*;

use super::engine::{CommandSpec, Response, Tpm, end_of};
use super::hash;
use super::object::{
    AES_BLOCK_BYTES, SymmetricDefinition, Unique, read_ecc_point_contents, trim_auth,
};
use super::spec::*;
use super::wire::{Reader, Truncated, Writer, marshal};
use crate::snapshot::Snapshot;
use uemulator_crypto::{aes, ecc};

const SE_HMAC: u8 = 0x00;
const SE_POLICY: u8 = 0x01;
const SE_TRIAL: u8 = 0x03;
/// The shortest nonce a caller may send (Part 1, "Nonce").
const MIN_NONCE_BYTES: usize = 16;
const LABEL_SESSION_KEY: &[u8] = b"ATH";
const LABEL_CFB: &[u8] = b"CFB";
/// The secret-sharing label, NUL included: RSA OAEP takes it as the label bytes, KDFe as its
/// label (which then adds its own terminator, so the NUL is dropped there).
const LABEL_SECRET: &[u8] = b"SECRET\0";
/// Sessions that may exist at once, loaded or saved, and how many may be loaded.
pub(super) const MAX_ACTIVE_SESSIONS: usize = 64;
pub(super) const MAX_LOADED_SESSIONS: usize = 8;
/// The low 24 bits of a session handle; both session types draw from one space.
const SESSION_INDEX_MASK: u32 = 0x00ff_ffff;
/// `TPML_DIGEST` for `TPM2_PolicyOR` holds two to eight branches.
const POLICY_OR_MIN_BRANCHES: usize = 2;
const POLICY_OR_MAX_BRANCHES: usize = 8;
const MS_PER_SECOND: u64 = 1000;

#[derive(Clone, Copy, PartialEq, Eq, Debug, Snapshot)]
#[snapshot(new)]
pub(super) enum SessionKind {
    Hmac,
    Policy,
    /// A policy session that only computes a digest and never authorizes anything.
    Trial,
}

#[derive(Snapshot)]
#[snapshot(new)]
pub(super) struct AuthSession {
    pub handle: u32,
    pub kind: SessionKind,
    /// `authHash`: every digest, HMAC and KDF of the session uses it.
    pub hash: u16,
    pub session_key: Vec<u8>,
    pub nonce_tpm: Vec<u8>,
    pub symmetric: SymmetricDefinition,
    /// `H(name || authValue)` of the entity the session is bound to (the reference
    /// implementation's `boundEntity`): a bound session authorizes that entity without its
    /// authorization value in the HMAC key, as long as neither has changed.
    pub bound: Option<Vec<u8>>,
    pub policy_digest: Vec<u8>,
    pub auth_value_needed: bool,
    pub password_needed: bool,
    /// The PCR update counter `TPM2_PolicyPCR` saw; a change before the session authorizes
    /// anything fails the authorization.
    pub pcr_counter: Option<u32>,
    /// `TPM2_PolicyCommandCode`: the only command the session may authorize.
    pub command_code: Option<u32>,
    /// `cpHashA` of `TPM2_PolicySecret`: the only command parameters it may authorize.
    pub cp_hash: Option<Vec<u8>>,
    /// TPM time (milliseconds since the TPM Reset) when the session started, which a
    /// `TPM2_PolicySecret` expiration with `nonceTPM` counts from.
    pub start_ms: u64,
    /// The policy stops authorizing after this TPM time (`TPM2_PolicySecret`'s expiration).
    pub timeout_ms: Option<u64>,
    /// The context sequence number while the session is saved (`TPM2_ContextSave`); a saved
    /// session keeps its handle but is not loaded.
    pub saved: Option<u64>,
}

impl AuthSession {
    fn reset_policy(&mut self) {
        let digest_bytes = hash::digest_len(self.hash).unwrap_or(0);
        self.policy_digest = vec![0; digest_bytes];
        self.auth_value_needed = false;
        self.password_needed = false;
        self.pcr_counter = None;
        self.command_code = None;
        self.cp_hash = None;
        self.timeout_ms = None;
    }

    /// The reference implementation's `PolicyContextUpdate` with a `policyRef`: the digest is
    /// extended with the command code and a name, then, in a second hash, with the reference.
    /// The second step happens even for an empty reference, which is why `PolicySecret` with no
    /// reference still hashes twice.
    fn extend_policy_with_reference(&mut self, code: u32, name: &[u8], reference: &[u8]) {
        self.extend_policy(&[&code.to_be_bytes(), name]);
        self.extend_policy(&[reference]);
    }

    fn zero_policy(&mut self) {
        self.policy_digest.iter_mut().for_each(|byte| *byte = 0);
    }

    fn extend_policy(&mut self, parts: &[&[u8]]) {
        let mut all: Vec<&[u8]> = vec![&self.policy_digest];
        all.extend_from_slice(parts);
        self.policy_digest = hash::digest(self.hash, &all).unwrap_or_default();
    }
}

/// One entry of a command's authorization area.
pub(super) struct CommandSession {
    pub handle: u32,
    pub nonce: Vec<u8>,
    pub attributes: u8,
    pub hmac: Vec<u8>,
}

impl CommandSession {
    pub fn read(reader: &mut Reader) -> Result<Self, Truncated> {
        Ok(CommandSession {
            handle: reader.u32()?,
            nonce: reader.sized()?.to_vec(),
            attributes: reader.u8()?,
            hmac: reader.sized()?.to_vec(),
        })
    }
}

/// What authorization, decryption and the response need to know about an entity.
pub(super) struct Entity {
    pub name: Vec<u8>,
    pub auth: Vec<u8>,
    pub policy: Vec<u8>,
    /// `TPMA_OBJECT_userWithAuth`: a password or HMAC may stand in for the user role.
    pub user_with_auth: bool,
    /// `TPMA_OBJECT_adminWithPolicy`: the ADMIN role needs a policy session.
    pub admin_with_policy: bool,
    /// Wrong values count towards dictionary-attack lockout (`lockout.rs`).
    pub da_protected: bool,
    /// A public-only object (`TPM2_LoadExternal` without a sensitive area) has no authorization
    /// value to give: the reference `IsAuthValueAvailable` refuses it, so a password, an HMAC or
    /// a policy that needs the value never authorizes it, while a policy session still can.
    pub public_only: bool,
}

impl Entity {
    /// Whether a password or HMAC session (the authorization value) may act in this role.
    fn value_allowed(&self, admin: bool) -> bool {
        if self.public_only {
            return false;
        }
        if admin {
            !self.admin_with_policy
        } else {
            self.user_with_auth
        }
    }
}

/// Commands whose first handle is authorized in the ADMIN role (Part 3 lists them per
/// command; of those this TPM implements, only `TPM2_ObjectChangeAuth`).
fn admin_role(code: u32) -> bool {
    code == CC_OBJECT_CHANGE_AUTH
}

/// What `authorize` found, for running the command and building its response.
pub(super) struct Authorization {
    sessions: Vec<CommandSession>,
    /// The parameter area, decrypted if a session asked for that.
    pub parameters: Vec<u8>,
    /// The authorization value each authorizing session used, in case the entity is gone by the
    /// time the response is built (a flushed sequence).
    auths: Vec<Vec<u8>>,
    encrypt: Option<usize>,
}

fn bind_tag(hash_alg: u16, entity: &Entity) -> Vec<u8> {
    hash::digest(hash_alg, &[&entity.name, &entity.auth]).unwrap_or_default()
}

impl Tpm {
    pub(super) fn session(&self, handle: u32) -> Option<&AuthSession> {
        self.sessions
            .iter()
            .find(|session| session.handle == handle)
    }

    pub(super) fn loaded_session(&self, handle: u32) -> Option<&AuthSession> {
        self.session(handle)
            .filter(|session| session.saved.is_none())
    }

    fn loaded_session_mut(&mut self, handle: u32) -> Option<&mut AuthSession> {
        self.sessions
            .iter_mut()
            .find(|session| session.handle == handle && session.saved.is_none())
    }

    pub(super) fn loaded_session_count(&self) -> usize {
        self.sessions
            .iter()
            .filter(|session| session.saved.is_none())
            .count()
    }

    pub(super) fn entity(&self, handle: u32) -> Option<Entity> {
        let simple = |auth: &[u8]| Entity {
            name: handle.to_be_bytes().to_vec(),
            auth: auth.to_vec(),
            policy: Vec::new(),
            user_with_auth: true,
            admin_with_policy: false,
            // Of the simple entities only the lockout hierarchy is protected (Part 1,
            // "Dictionary Attack Protection"); `locked_out` treats it on its own.
            da_protected: handle == RH_LOCKOUT,
            public_only: false,
        };
        match handle_type(handle) {
            HT_PCR => ((handle as usize) < super::engine::PCR_COUNT).then(|| simple(&[])),
            HT_PERMANENT => PERMANENT_HANDLES
                .contains(&handle)
                .then(|| simple(self.hierarchy_auth(handle))),
            HT_TRANSIENT | HT_PERSISTENT => {
                if let Some(sequence) = self.sequences.iter().find(|s| s.handle == handle) {
                    return Some(simple(&sequence.auth));
                }
                let object = self.object(handle)?;
                Some(Entity {
                    name: object.name.clone(),
                    auth: object.sensitive.auth.clone(),
                    policy: object.public.auth_policy.clone(),
                    user_with_auth: object.public.has(OBJECT_USER_WITH_AUTH),
                    admin_with_policy: object.public.has(OBJECT_ADMIN_WITH_POLICY),
                    da_protected: !object.public.has(OBJECT_NO_DA),
                    public_only: object.is_public_only(),
                })
            }
            HT_NV_INDEX => {
                let index = self.nv_index(handle)?;
                Some(Entity {
                    name: index.name(),
                    auth: index.auth.clone(),
                    policy: index.auth_policy.clone(),
                    user_with_auth: true,
                    admin_with_policy: false,
                    da_protected: !index.has(super::nv::NV_NO_DA),
                    public_only: false,
                })
            }
            HT_HMAC_SESSION | HT_POLICY_SESSION => self.session(handle).map(|_| simple(&[])),
            _ => None,
        }
    }

    pub(super) fn entity_name(&self, handle: u32) -> Vec<u8> {
        self.entity(handle)
            .map_or_else(|| handle.to_be_bytes().to_vec(), |entity| entity.name)
    }

    /// The HMAC key and CFB key material of a session: `sessionKey`, plus the entity's
    /// authorization value when the session authorizes it, is not bound to it (HMAC sessions)
    /// and, for a policy session, `TPM2_PolicyAuthValue` asked for it.
    fn session_secret(&self, session: &AuthSession, entity: Option<&Entity>) -> Vec<u8> {
        let mut key = session.session_key.clone();
        if let Some(entity) = entity {
            let include = match session.kind {
                SessionKind::Hmac => {
                    session.bound.as_ref() != Some(&bind_tag(session.hash, entity))
                }
                SessionKind::Policy | SessionKind::Trial => session.auth_value_needed,
            };
            if include {
                key.extend_from_slice(&entity.auth);
            }
        }
        key
    }

    /// Checks the authorization area against the command and its handles, and decrypts the
    /// first parameter if a session asks for that. `parameters` is the parameter area as sent.
    pub(super) fn authorize(
        &self,
        command: &CommandSpec,
        handles: &[u32],
        sessions: Vec<CommandSession>,
        parameters: &[u8],
        failed_entity: &mut Option<u32>,
    ) -> Result<Authorization, u32> {
        let authorized = command.authorized as usize;
        let mut decrypt = None;
        let mut encrypt = None;
        for (index, entry) in sessions.iter().enumerate() {
            let number = index as u32 + 1;
            let error = |code| session_error(code, number);
            if entry.handle == RS_PW {
                if !entry.nonce.is_empty() {
                    return Err(error(RC_SIZE));
                }
                if entry.attributes & (SESSION_DECRYPT | SESSION_ENCRYPT | SESSION_AUDIT) != 0 {
                    return Err(error(RC_ATTRIBUTES));
                }
                // A password session with nothing to authorize is not an audit or encryption
                // session; the reference implementation calls that a bad attribute value.
                if index >= authorized {
                    return Err(error(RC_VALUE));
                }
                continue;
            }
            let session = self
                .loaded_session(entry.handle)
                .ok_or(RC_REFERENCE_S0 + index as u32)?;
            let digest_bytes = hash::digest_len(session.hash).unwrap_or(0);
            if entry.nonce.len() < MIN_NONCE_BYTES || entry.nonce.len() > digest_bytes {
                return Err(error(RC_SIZE));
            }
            if entry.attributes & (SESSION_AUDIT | SESSION_AUDIT_EXCLUSIVE | SESSION_AUDIT_RESET)
                != 0
            {
                return Err(error(RC_ATTRIBUTES));
            }
            let crypt = entry.attributes & (SESSION_DECRYPT | SESSION_ENCRYPT);
            if index >= authorized && crypt == 0 {
                return Err(error(RC_ATTRIBUTES));
            }
            if crypt != 0 && session.symmetric.algorithm == hash::ALG_NULL {
                return Err(error(RC_SYMMETRIC));
            }
            if entry.attributes & SESSION_DECRYPT != 0 {
                if decrypt.is_some() || !command.decrypt || parameters.len() < 2 {
                    return Err(error(RC_ATTRIBUTES));
                }
                decrypt = Some(index);
            }
            if entry.attributes & SESSION_ENCRYPT != 0 {
                if encrypt.is_some() || !command.encrypt {
                    return Err(error(RC_ATTRIBUTES));
                }
                encrypt = Some(index);
            }
            if index < authorized && session.kind == SessionKind::Trial {
                return Err(error(RC_ATTRIBUTES));
            }
            if sessions[..index]
                .iter()
                .any(|earlier| earlier.handle == entry.handle)
            {
                return Err(error(RC_HANDLE));
            }
        }
        if sessions.len() < authorized {
            return Err(RC_AUTH_MISSING);
        }
        let names: Vec<Vec<u8>> = handles
            .iter()
            .map(|handle| self.entity_name(*handle))
            .collect();
        let cp_hash = |hash_alg: u16| {
            let mut parts: Vec<&[u8]> = Vec::new();
            let code = command.code.to_be_bytes();
            parts.push(&code);
            parts.extend(names.iter().map(Vec::as_slice));
            parts.push(parameters);
            hash::digest(hash_alg, &parts).unwrap_or_default()
        };
        // The first session's HMAC also covers the nonces of the sessions that decrypt and
        // encrypt, when those are other sessions (Part 1, "HMAC Computation").
        let extra_nonce = |chosen: Option<usize>| {
            chosen
                .filter(|index| *index != 0)
                .and_then(|index| self.loaded_session(sessions[index].handle))
                .map(|session| session.nonce_tpm.clone())
                .unwrap_or_default()
        };
        let (nonce_decrypt, nonce_encrypt) = (extra_nonce(decrypt), extra_nonce(encrypt));
        let mut auths = Vec::new();
        for (index, entry) in sessions.iter().enumerate() {
            let number = index as u32 + 1;
            let entity = if index < authorized {
                Some(
                    self.entity(handles[index])
                        .ok_or(handle_error(RC_HANDLE, number))?,
                )
            } else {
                None
            };
            let session = self.loaded_session(entry.handle);
            let admin = index == 0 && admin_role(command.code);
            if let Some(entity) = &entity {
                let policy = session.is_some_and(|session| session.kind != SessionKind::Hmac);
                if super::nv::nv_access_command(command.code) && index == 0 {
                    self.nv_access_check(command.code, handles[0], handles[1], policy)?;
                }
                auths.push(entity.auth.clone());
                // Only an authorization that uses the value is shut out by, and counts towards,
                // dictionary-attack lockout.
                let uses_value = session.is_none_or(|session| {
                    session.kind == SessionKind::Hmac
                        || session.auth_value_needed
                        || session.password_needed
                });
                if uses_value && self.locked_out(handles[index], entity.da_protected) {
                    return Err(RC_LOCKOUT);
                }
                let mut wrong_value = || {
                    if uses_value && entity.da_protected {
                        *failed_entity = Some(handles[index]);
                    }
                    session_error(RC_AUTH_FAIL, number)
                };
                let Some(session) = session else {
                    if !entity.value_allowed(admin) {
                        return Err(session_error(RC_AUTH_UNAVAILABLE, number));
                    }
                    if trim_auth(&entry.hmac) != entity.auth {
                        return Err(wrong_value());
                    }
                    continue;
                };
                if session.kind == SessionKind::Policy {
                    if entity.policy.is_empty() {
                        return Err(session_error(RC_AUTH_UNAVAILABLE, number));
                    }
                    if session.policy_digest != entity.policy {
                        return Err(session_error(RC_POLICY_FAIL, number));
                    }
                    if session
                        .command_code
                        .is_some_and(|code| code != command.code)
                    {
                        return Err(session_error(RC_POLICY_CC, number));
                    }
                    // Part 1, "ADMIN role": a policy for it must name the command.
                    if admin && session.command_code != Some(command.code) {
                        return Err(session_error(RC_POLICY_FAIL, number));
                    }
                    if session
                        .cp_hash
                        .as_ref()
                        .is_some_and(|expected| *expected != cp_hash(session.hash))
                    {
                        return Err(session_error(RC_POLICY_FAIL, number));
                    }
                    if session
                        .timeout_ms
                        .is_some_and(|timeout| self.now_ms() > timeout)
                    {
                        return Err(session_error(RC_EXPIRED, number));
                    }
                    if session
                        .pcr_counter
                        .is_some_and(|counter| counter != self.pcr_update_counter)
                    {
                        return Err(RC_PCR_CHANGED);
                    }
                    if (session.password_needed || session.auth_value_needed) && entity.public_only
                    {
                        return Err(session_error(RC_AUTH_UNAVAILABLE, number));
                    }
                    if session.password_needed {
                        if trim_auth(&entry.hmac) != entity.auth {
                            return Err(wrong_value());
                        }
                        continue;
                    }
                } else if !entity.value_allowed(admin) {
                    return Err(session_error(RC_AUTH_UNAVAILABLE, number));
                }
            }
            // Encryption-only sessions still authenticate the command. They have no
            // entity authorization to add, so their HMAC key is just the session key.
            let session = session.ok_or(RC_REFERENCE_S0 + index as u32)?;
            let key = self.session_secret(session, entity.as_ref());
            let expected = hash::hmac(
                session.hash,
                &key,
                &[
                    &cp_hash(session.hash),
                    &entry.nonce,
                    &session.nonce_tpm,
                    if index == 0 { &nonce_decrypt } else { &[] },
                    if index == 0 { &nonce_encrypt } else { &[] },
                    &[entry.attributes],
                ],
            )
            .unwrap_or_default();
            // A policy session with no key at all may leave the HMAC empty.
            let keyless_policy =
                session.kind == SessionKind::Policy && key.is_empty() && entry.hmac.is_empty();
            if entry.hmac != expected && !keyless_policy {
                let value_in_key = session.kind == SessionKind::Hmac || session.auth_value_needed;
                if value_in_key && entity.as_ref().is_some_and(|entity| entity.da_protected) {
                    *failed_entity = Some(handles[index]);
                }
                return Err(session_error(RC_AUTH_FAIL, number));
            }
        }
        let mut parameters = parameters.to_vec();
        if let Some(index) = decrypt {
            let entry = &sessions[index];
            let session = self.loaded_session(entry.handle).ok_or(RC_REFERENCE_S0)?;
            let entity = (index < authorized)
                .then(|| self.entity(handles[index]))
                .flatten();
            let key = self.session_secret(session, entity.as_ref());
            let size = u16::from_be_bytes([parameters[0], parameters[1]]) as usize;
            let data = parameters
                .get_mut(2..2 + size)
                .ok_or(parameter_error(RC_SIZE, 1))?;
            cfb(session, &key, &entry.nonce, &session.nonce_tpm, data, false);
        }
        Ok(Authorization {
            sessions,
            parameters,
            auths,
            encrypt,
        })
    }

    /// Finishes a successful command: new nonces, the response parameter encrypted if asked,
    /// the response HMACs, and the sessions updated or flushed. Returns the whole response.
    pub(super) fn respond(
        &mut self,
        tag: u16,
        command: &CommandSpec,
        handles: &[u32],
        authorization: Authorization,
        response: Response,
    ) -> Vec<u8> {
        let authorized = command.authorized as usize;
        let mut parameters = response.parameters.bytes;
        let mut new_nonces = Vec::new();
        for entry in &authorization.sessions {
            let nonce = match self.loaded_session(entry.handle) {
                Some(session) => {
                    let mut nonce = vec![0; hash::digest_len(session.hash).unwrap_or(0)];
                    self.random.fill(&mut nonce);
                    nonce
                }
                None => Vec::new(),
            };
            new_nonces.push(nonce);
        }
        // Entities as they are now, for the response HMAC and the encryption key.
        let entities: Vec<Option<Entity>> = (0..authorization.sessions.len())
            .map(|index| {
                (index < authorized).then(|| {
                    self.entity(handles[index]).unwrap_or_else(|| Entity {
                        name: Vec::new(),
                        auth: authorization.auths[index].clone(),
                        policy: Vec::new(),
                        user_with_auth: true,
                        admin_with_policy: false,
                        da_protected: false,
                        public_only: false,
                    })
                })
            })
            .collect();
        if let Some(index) = authorization.encrypt
            && parameters.len() >= 2
            && let Some(session) = self.loaded_session(authorization.sessions[index].handle)
        {
            let key = self.session_secret(session, entities[index].as_ref());
            let size = u16::from_be_bytes([parameters[0], parameters[1]]) as usize;
            if let Some(data) = parameters.get_mut(2..2 + size) {
                let caller_nonce = &authorization.sessions[index].nonce;
                cfb(session, &key, &new_nonces[index], caller_nonce, data, true);
            }
        }
        let mut writer = Writer::new();
        writer.u16(tag);
        writer.u32(0);
        writer.u32(RC_SUCCESS);
        for handle in &response.handles {
            writer.u32(*handle);
        }
        if tag == ST_SESSIONS {
            writer.u32(parameters.len() as u32);
            writer.bytes(&parameters);
            for (index, entry) in authorization.sessions.iter().enumerate() {
                let Some(session) = self.loaded_session(entry.handle) else {
                    // The password session.
                    writer.sized(&[]);
                    writer.u8(entry.attributes & SESSION_CONTINUE);
                    writer.sized(&[]);
                    continue;
                };
                let attributes = entry.attributes & !SESSION_AUDIT_RESET;
                let hmac = if session.password_needed && session.kind == SessionKind::Policy {
                    Vec::new()
                } else {
                    let rp_hash = hash::digest(
                        session.hash,
                        &[
                            &RC_SUCCESS.to_be_bytes(),
                            &command.code.to_be_bytes(),
                            &parameters,
                        ],
                    )
                    .unwrap_or_default();
                    let key = self.session_secret(session, entities[index].as_ref());
                    hash::hmac(
                        session.hash,
                        &key,
                        &[&rp_hash, &new_nonces[index], &entry.nonce, &[attributes]],
                    )
                    .unwrap_or_default()
                };
                writer.sized(&new_nonces[index]);
                writer.u8(attributes);
                writer.sized(&hmac);
            }
        } else {
            writer.bytes(&parameters);
        }
        let length = writer.bytes.len() as u32;
        writer.bytes[2..6].copy_from_slice(&length.to_be_bytes());
        for (index, entry) in authorization.sessions.iter().enumerate() {
            let continued = entry.attributes & SESSION_CONTINUE != 0;
            let Some(session) = self.loaded_session_mut(entry.handle) else {
                continue;
            };
            session.nonce_tpm = core::mem::take(&mut new_nonces[index]);
            // A policy session starts over once it has authorized something (Part 1,
            // "Policy Session Use").
            if index < authorized && session.kind == SessionKind::Policy {
                session.reset_policy();
            }
            if !continued {
                let handle = entry.handle;
                self.sessions.retain(|session| session.handle != handle);
            }
        }
        writer.bytes
    }

    pub(super) fn start_auth_session(
        &mut self,
        tpm_key: u32,
        bind: u32,
        parameters: &mut Reader,
    ) -> Result<Response, u32> {
        let nonce_caller = parameters.sized()?.to_vec();
        let encrypted_salt = parameters.sized()?.to_vec();
        let session_type = parameters.u8()?;
        let symmetric = SymmetricDefinition::read(parameters)?;
        let hash_alg = parameters.u16()?;
        end_of(parameters)?;
        let digest_bytes = hash::digest_len(hash_alg).ok_or(parameter_error(RC_HASH, 5))?;
        if nonce_caller.len() < MIN_NONCE_BYTES || nonce_caller.len() > digest_bytes {
            return Err(parameter_error(RC_SIZE, 1));
        }
        let kind = match session_type {
            SE_HMAC => SessionKind::Hmac,
            SE_POLICY => SessionKind::Policy,
            SE_TRIAL => SessionKind::Trial,
            _ => return Err(parameter_error(RC_VALUE, 3)),
        };
        if symmetric.algorithm != hash::ALG_NULL && !symmetric.is_aes_cfb() {
            return Err(parameter_error(RC_SYMMETRIC, 4));
        }
        let salt = if tpm_key == RH_NULL {
            if !encrypted_salt.is_empty() {
                return Err(parameter_error(RC_VALUE, 2));
            }
            Vec::new()
        } else {
            self.decrypt_salt(tpm_key, &encrypted_salt)?
        };
        let bind_entity = if bind == RH_NULL {
            None
        } else {
            Some(self.entity(bind).ok_or(handle_error(RC_HANDLE, 2))?)
        };
        if self.sessions.len() >= MAX_ACTIVE_SESSIONS {
            return Err(RC_SESSION_HANDLES);
        }
        if self.loaded_session_count() >= MAX_LOADED_SESSIONS {
            return Err(RC_SESSION_MEMORY);
        }
        let mut nonce_tpm = vec![0; digest_bytes];
        self.random.fill(&mut nonce_tpm);
        let bind_auth = bind_entity
            .as_ref()
            .map(|entity| entity.auth.clone())
            .unwrap_or_default();
        // Part 1, "Session Key Creation": an unbound, unsalted session has no key.
        let session_key = if bind_auth.is_empty() && salt.is_empty() {
            Vec::new()
        } else {
            let secret = [bind_auth.as_slice(), &salt].concat();
            hash::kdfa(
                hash_alg,
                &secret,
                LABEL_SESSION_KEY,
                &nonce_tpm,
                &nonce_caller,
                8 * digest_bytes as u32,
            )
            .unwrap_or_default()
        };
        let session_handle_type = match kind {
            SessionKind::Hmac => HT_HMAC_SESSION,
            SessionKind::Policy | SessionKind::Trial => HT_POLICY_SESSION,
        };
        let handle =
            (session_handle_type as u32) << HANDLE_TYPE_SHIFT | self.allocate_session_index();
        let mut session = AuthSession {
            handle,
            kind,
            hash: hash_alg,
            session_key,
            nonce_tpm: nonce_tpm.clone(),
            symmetric,
            bound: bind_entity
                .as_ref()
                .map(|entity| bind_tag(hash_alg, entity)),
            policy_digest: Vec::new(),
            auth_value_needed: false,
            password_needed: false,
            pcr_counter: None,
            command_code: None,
            cp_hash: None,
            start_ms: self.now_ms(),
            timeout_ms: None,
            saved: None,
        };
        session.reset_policy();
        self.sessions.push(session);
        let mut writer = Writer::new();
        writer.sized(&nonce_tpm);
        Ok(Response {
            handles: vec![handle],
            parameters: writer,
        })
    }

    /// A session index no live session uses, not reused right away (like transient handles).
    fn allocate_session_index(&mut self) -> u32 {
        loop {
            let index = self.next_session & SESSION_INDEX_MASK;
            self.next_session = self.next_session.wrapping_add(1);
            if !self
                .sessions
                .iter()
                .any(|session| session.handle & SESSION_INDEX_MASK == index)
            {
                return index;
            }
        }
    }

    /// The salt `tpmKey` protects (Part 1, "Secret Sharing"): RSA OAEP with label "SECRET", or
    /// ECDH with an ephemeral point and KDFe.
    fn decrypt_salt(&self, tpm_key: u32, encrypted: &[u8]) -> Result<Vec<u8>, u32> {
        let key = self.object(tpm_key).ok_or(handle_error(RC_HANDLE, 1))?;
        if !key.public.has(OBJECT_DECRYPT) {
            return Err(handle_error(RC_ATTRIBUTES, 1));
        }
        let name_alg = key.public.name_alg;
        let bad_salt = parameter_error(RC_VALUE, 2);
        match &key.sensitive.secret {
            super::object::Secret::Rsa(private) => {
                let algorithm = hash::hash_algorithm(name_alg).ok_or(bad_salt)?;
                private
                    .decrypt_oaep(algorithm, LABEL_SECRET, encrypted)
                    .map_err(|_| bad_salt)
            }
            super::object::Secret::Ecc(private) => {
                let mut reader = Reader::new(encrypted);
                // The ephemeral x goes into the KDF exactly as sent.
                let raw_x = Reader::new(encrypted)
                    .sized()
                    .map_err(|_| bad_salt)?
                    .to_vec();
                let point = read_ecc_point_contents(&mut reader, 2)?;
                if reader.remaining() != 0 {
                    return Err(bad_salt);
                }
                let shared = ecc::p256_ecdh(private, &point).map_err(|_| bad_salt)?;
                let Unique::Ecc { x: static_x, .. } = &key.public.unique else {
                    return Err(bad_salt);
                };
                let digest_bits = 8 * hash::digest_len(name_alg).unwrap_or(0) as u32;
                let label = &LABEL_SECRET[..LABEL_SECRET.len() - 1];
                hash::kdfe(name_alg, &shared, label, &raw_x, static_x, digest_bits).ok_or(bad_salt)
            }
            super::object::Secret::Data(_) | super::object::Secret::PublicOnly => {
                Err(handle_error(RC_KEY, 1))
            }
        }
    }

    fn policy_session(&mut self, handle: u32) -> Result<&mut AuthSession, u32> {
        self.policy_session_at(handle, 1)
    }

    /// The policy session in handle position `number`.
    fn policy_session_at(&mut self, handle: u32, number: u32) -> Result<&mut AuthSession, u32> {
        let session = self
            .loaded_session_mut(handle)
            .ok_or(handle_error(RC_HANDLE, number))?;
        if session.kind == SessionKind::Hmac {
            return Err(handle_error(RC_TYPE, number));
        }
        Ok(session)
    }

    pub(super) fn policy_pcr(
        &mut self,
        handle: u32,
        parameters: &mut Reader,
    ) -> Result<Response, u32> {
        let pcr_digest = parameters.sized()?.to_vec();
        let selection = self.read_pcr_selection(parameters, 2)?;
        end_of(parameters)?;
        let counter = self.pcr_update_counter;
        let hash_alg = self.policy_session(handle)?.hash;
        let digest_bytes = hash::digest_len(hash_alg).unwrap_or(0);
        if !pcr_digest.is_empty() && pcr_digest.len() != digest_bytes {
            return Err(parameter_error(RC_SIZE, 1));
        }
        let current = self.pcr_digest(hash_alg, &selection);
        let selection_bytes = marshal(|writer| Self::write_pcr_selection(writer, &selection));
        let session = self.policy_session(handle)?;
        let digest = if session.kind == SessionKind::Trial {
            if pcr_digest.is_empty() {
                current
            } else {
                pcr_digest
            }
        } else {
            if !pcr_digest.is_empty() && pcr_digest != current {
                return Err(parameter_error(RC_VALUE, 1));
            }
            if session
                .pcr_counter
                .is_some_and(|recorded| recorded != counter)
            {
                return Err(RC_PCR_CHANGED);
            }
            session.pcr_counter = Some(counter);
            current
        };
        session.extend_policy(&[&CC_POLICY_PCR.to_be_bytes(), &selection_bytes, &digest]);
        Ok(Response::empty())
    }

    pub(super) fn policy_auth_value(
        &mut self,
        handle: u32,
        parameters: &mut Reader,
        password: bool,
    ) -> Result<Response, u32> {
        end_of(parameters)?;
        let session = self.policy_session(handle)?;
        // TPM2_PolicyPassword extends with TPM2_PolicyAuthValue's code: the two policies are
        // the same, only how the value is presented differs.
        session.extend_policy(&[&CC_POLICY_AUTH_VALUE.to_be_bytes()]);
        session.auth_value_needed = !password;
        session.password_needed = password;
        Ok(Response::empty())
    }

    pub(super) fn policy_get_digest(
        &mut self,
        handle: u32,
        parameters: &mut Reader,
    ) -> Result<Response, u32> {
        end_of(parameters)?;
        let session = self.policy_session(handle)?;
        let mut writer = Writer::new();
        writer.sized(&session.policy_digest);
        Ok(Response::with(writer))
    }

    pub(super) fn policy_restart(
        &mut self,
        handle: u32,
        parameters: &mut Reader,
    ) -> Result<Response, u32> {
        end_of(parameters)?;
        self.policy_session(handle)?.reset_policy();
        Ok(Response::empty())
    }

    /// `TPM2_PolicyCommandCode`: the session may authorize only `code`. A command the TPM does
    /// not implement is `TPM_RC_POLICY_CC`, as no session could ever authorize it.
    pub(super) fn policy_command_code(
        &mut self,
        handle: u32,
        parameters: &mut Reader,
    ) -> Result<Response, u32> {
        let code = parameters.u32()?;
        end_of(parameters)?;
        if !super::engine::commands()
            .iter()
            .any(|command| command.code == code)
        {
            return Err(parameter_error(RC_POLICY_CC, 1));
        }
        let session = self.policy_session(handle)?;
        if session.command_code.is_some_and(|earlier| earlier != code) {
            return Err(parameter_error(RC_VALUE, 1));
        }
        session.command_code = Some(code);
        session.extend_policy(&[&CC_POLICY_COMMAND_CODE.to_be_bytes(), &code.to_be_bytes()]);
        Ok(Response::empty())
    }

    /// `TPM2_PolicyOR`: the digest so far must be one of the branches (a trial session takes
    /// it on trust), and becomes `H(0...0 || TPM_CC_PolicyOR || digests)`, so every branch
    /// arrives at the same value.
    pub(super) fn policy_or(
        &mut self,
        handle: u32,
        parameters: &mut Reader,
    ) -> Result<Response, u32> {
        let count = parameters.u32()? as usize;
        if !(POLICY_OR_MIN_BRANCHES..=POLICY_OR_MAX_BRANCHES).contains(&count) {
            return Err(parameter_error(RC_SIZE, 1));
        }
        let mut branches = Vec::with_capacity(count);
        for _ in 0..count {
            let digest = parameters.sized()?;
            if digest.len() > hash::MAX_DIGEST_BYTES {
                return Err(parameter_error(RC_SIZE, 1));
            }
            branches.push(digest.to_vec());
        }
        end_of(parameters)?;
        let session = self.policy_session(handle)?;
        if session.kind != SessionKind::Trial && !branches.contains(&session.policy_digest) {
            return Err(parameter_error(RC_VALUE, 1));
        }
        session.zero_policy();
        let concatenated = branches.concat();
        session.extend_policy(&[&CC_POLICY_OR.to_be_bytes(), &concatenated]);
        Ok(Response::empty())
    }

    /// `TPM2_PolicySecret`: the authorization of `auth_handle` (checked before this runs, like
    /// any command's) goes into the policy as `H(H(... || TPM_CC_PolicySecret || name) ||
    /// policyRef)`. Only the null ticket comes back, since `TPM2_PolicyTicket` is not
    /// implemented and nothing could use another.
    pub(super) fn policy_secret(
        &mut self,
        auth_handle: u32,
        session_handle: u32,
        parameters: &mut Reader,
    ) -> Result<Response, u32> {
        let nonce_tpm = parameters.sized()?.to_vec();
        let cp_hash = parameters.sized()?.to_vec();
        let policy_ref = parameters.sized()?.to_vec();
        let expiration = parameters.u32()? as i32;
        end_of(parameters)?;
        let name = self.entity_name(auth_handle);
        let now = self.now_ms();
        let session = self.policy_session_at(session_handle, 2)?;
        let digest_bytes = hash::digest_len(session.hash).unwrap_or(0);
        if policy_ref.len() > digest_bytes {
            return Err(parameter_error(RC_SIZE, 3));
        }
        let mut timeout = None;
        if session.kind != SessionKind::Trial {
            if !nonce_tpm.is_empty() && nonce_tpm != session.nonce_tpm {
                return Err(parameter_error(RC_NONCE, 1));
            }
            if expiration != 0 {
                // The reference implementation's `ComputeAuthTimeout`: with nonceTPM the
                // expiration counts from the session's start, without it it is absolute TPM
                // time. Both are in seconds.
                let base = if nonce_tpm.is_empty() {
                    0
                } else {
                    session.start_ms
                };
                let deadline =
                    base.saturating_add(expiration.unsigned_abs() as u64 * MS_PER_SECOND);
                if deadline < now {
                    return Err(parameter_error(RC_EXPIRED, 4));
                }
                timeout = Some(deadline);
            }
            if !cp_hash.is_empty() {
                if cp_hash.len() != digest_bytes {
                    return Err(parameter_error(RC_SIZE, 2));
                }
                if session
                    .cp_hash
                    .as_ref()
                    .is_some_and(|earlier| *earlier != cp_hash)
                {
                    return Err(RC_CPHASH);
                }
                session.cp_hash = Some(cp_hash);
            }
            if let Some(deadline) = timeout {
                session.timeout_ms = Some(session.timeout_ms.map_or(deadline, |t| t.min(deadline)));
            }
        }
        session.extend_policy_with_reference(CC_POLICY_SECRET, &name, &policy_ref);
        let mut writer = Writer::new();
        writer.sized(&[]);
        writer.u16(ST_AUTH_SECRET);
        writer.u32(RH_NULL);
        writer.sized(&[]);
        Ok(Response::with(writer))
    }

    /// `TPM2_PolicyAuthorize`: a policy the holder of `keySign` approved replaces the digest so
    /// far. The approval is a `TPMT_TK_VERIFIED` from `TPM2_VerifySignature` over
    /// `aHash = H_keyNameAlg(approvedPolicy || policyRef)`, checked by recomputing its HMAC
    /// (`verified_ticket`); a null ticket (a key in the null hierarchy) never matches.
    pub(super) fn policy_authorize(
        &mut self,
        handle: u32,
        parameters: &mut Reader,
    ) -> Result<Response, u32> {
        let approved = parameters.sized()?.to_vec();
        let policy_ref = parameters.sized()?.to_vec();
        let key_sign = parameters.sized()?.to_vec();
        let ticket_tag = parameters.u16()?;
        let ticket_hierarchy = parameters.u32()?;
        let ticket_digest = parameters.sized()?.to_vec();
        end_of(parameters)?;
        let key_name_alg = (key_sign.len() >= 2)
            .then(|| u16::from_be_bytes([key_sign[0], key_sign[1]]))
            .ok_or(parameter_error(RC_SIZE, 3))?;
        let key_digest_bytes = hash::digest_len(key_name_alg).ok_or(parameter_error(RC_HASH, 3))?;
        if key_sign.len() != 2 + key_digest_bytes {
            return Err(parameter_error(RC_SIZE, 3));
        }
        let trial = self.policy_session(handle)?.kind == SessionKind::Trial;
        if !trial {
            if ticket_tag != ST_VERIFIED {
                return Err(parameter_error(RC_TAG, 4));
            }
            let session = self.policy_session(handle)?;
            if approved != session.policy_digest {
                return Err(parameter_error(RC_VALUE, 1));
            }
            let approval =
                hash::digest(key_name_alg, &[&approved, &policy_ref]).unwrap_or_default();
            let valid = matches!(ticket_hierarchy, RH_OWNER | RH_ENDORSEMENT | RH_PLATFORM)
                && ticket_digest == self.verified_ticket(ticket_hierarchy, &approval, &key_sign);
            if !valid {
                return Err(parameter_error(RC_VALUE, 4));
            }
        }
        let session = self.policy_session(handle)?;
        session.zero_policy();
        session.extend_policy_with_reference(CC_POLICY_AUTHORIZE, &key_sign, &policy_ref);
        Ok(Response::empty())
    }

    /// `TPM2_PolicyAuthorizeNV`: like `PolicyAuthorize`, but the approved policy is the
    /// `TPMT_HA` an NV index holds, so whoever may write the index approves policies. The
    /// authorization to read the index was checked before this runs. The new digest is
    /// `H(0...0 || TPM_CC_PolicyAuthorizeNV || nvIndexName)`, with no second hash.
    pub(super) fn policy_authorize_nv(
        &mut self,
        index_handle: u32,
        session_handle: u32,
        parameters: &mut Reader,
    ) -> Result<Response, u32> {
        end_of(parameters)?;
        let index = self
            .nv_index(index_handle)
            .ok_or(handle_error(RC_HANDLE, 2))?;
        let index_name = index.name();
        let written = index.is_written();
        let stored = index.data.clone();
        let session = self.policy_session_at(session_handle, 3)?;
        if session.kind != SessionKind::Trial {
            if !written {
                return Err(RC_NV_UNINITIALIZED);
            }
            let digest_bytes = session.policy_digest.len();
            let mut reader = Reader::new(&stored);
            let algorithm = reader.u16().map_err(|_| RC_VALUE)?;
            if algorithm != session.hash {
                return Err(RC_HASH);
            }
            let approved = reader.take(digest_bytes).map_err(|_| RC_VALUE)?;
            if approved != session.policy_digest {
                return Err(RC_VALUE);
            }
        }
        session.zero_policy();
        session.extend_policy(&[&CC_POLICY_AUTHORIZE_NV.to_be_bytes(), &index_name]);
        Ok(Response::empty())
    }
}

/// AES-CFB over a parameter (Part 1, "Session-based encryption"): key and IV from
/// `KDFa(authHash, key, "CFB", nonceNewer, nonceOlder)`.
fn cfb(
    session: &AuthSession,
    key: &[u8],
    nonce_newer: &[u8],
    nonce_older: &[u8],
    data: &mut [u8],
    encrypt: bool,
) {
    let key_bytes = session.symmetric.key_bytes();
    let bits = 8 * (key_bytes + AES_BLOCK_BYTES) as u32;
    let Some(material) = hash::kdfa(session.hash, key, LABEL_CFB, nonce_newer, nonce_older, bits)
    else {
        return;
    };
    let (aes_key, iv) = material.split_at(key_bytes);
    let Ok(iv) = <[u8; AES_BLOCK_BYTES]>::try_from(iv) else {
        return;
    };
    // The session's symmetric definition was checked to be AES-CFB when it started.
    let _ = if encrypt {
        aes::cfb_encrypt(aes_key, &iv, data)
    } else {
        aes::cfb_decrypt(aes_key, &iv, data)
    };
}
