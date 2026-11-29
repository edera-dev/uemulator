//! NV indices (Part 1, "NV Memory"; Part 3, "Non-volatile Storage"): ordinary, counter,
//! bit-field and extend indices, defined by the owner or the platform, kept in the machine's
//! key-value store. Ordinary ones are read and written whole or in pieces; the others change
//! only through `TPM2_NV_Increment`, `TPM2_NV_SetBits` and `TPM2_NV_Extend`. PIN indices and the
//! lock commands are not implemented: PIN types are refused, and the lock attributes
//! (`WRITEDEFINE`, `WRITE_STCLEAR`, `READ_STCLEAR`, `GLOBALLOCK`) are accepted and never acted
//! on, so an index is never locked.
#[cfg(freestanding)]
use crate::prelude::*;

use super::engine::{Response, Tpm, end_of};
use super::hash;
use super::hierarchy::{STORE_VERSION, nv_key};
use super::object::trim_auth;
use super::spec::*;
use super::wire::{Reader, Truncated, Writer, marshal};
use crate::snapshot::Snapshot;

pub(super) const NV_PPWRITE: u32 = 1 << 0;
pub(super) const NV_OWNERWRITE: u32 = 1 << 1;
pub(super) const NV_AUTHWRITE: u32 = 1 << 2;
pub(super) const NV_POLICYWRITE: u32 = 1 << 3;
const NV_TYPE_SHIFT: u32 = 4;
const NV_TYPE_MASK: u32 = 0xf << NV_TYPE_SHIFT;
/// `TPM_NT`: the index types, in `TPMA_NV` bits 4..=7.
pub(super) const NT_ORDINARY: u32 = 0;
pub(super) const NT_COUNTER: u32 = 1;
pub(super) const NT_BITS: u32 = 2;
pub(super) const NT_EXTEND: u32 = 4;
/// Counter and bit-field indices hold one big-endian u64.
const COUNTER_BYTES: usize = 8;
const NV_POLICY_DELETE: u32 = 1 << 10;
const NV_WRITELOCKED: u32 = 1 << 11;
const NV_WRITEALL: u32 = 1 << 12;
pub(super) const NV_PPREAD: u32 = 1 << 16;
pub(super) const NV_OWNERREAD: u32 = 1 << 17;
pub(super) const NV_AUTHREAD: u32 = 1 << 18;
pub(super) const NV_POLICYREAD: u32 = 1 << 19;
pub(super) const NV_CLEAR_STCLEAR: u32 = 1 << 27;
const NV_READLOCKED: u32 = 1 << 28;
const NV_WRITTEN: u32 = 1 << 29;
/// Wrong values for the index do not count towards dictionary-attack lockout.
pub(super) const NV_NO_DA: u32 = 1 << 25;
const NV_PLATFORMCREATE: u32 = 1 << 30;
/// Bits 8, 9 and 20..=24 are reserved.
const NV_RESERVED: u32 = 0b11 << 8 | 0b1_1111 << 20;
const NV_WRITE_AUTHORIZATIONS: u32 = NV_PPWRITE | NV_OWNERWRITE | NV_AUTHWRITE | NV_POLICYWRITE;
const NV_READ_AUTHORIZATIONS: u32 = NV_PPREAD | NV_OWNERREAD | NV_AUTHREAD | NV_POLICYREAD;

/// `MAX_NV_INDEX_SIZE`: the largest index.
pub(super) const MAX_NV_INDEX_BYTES: usize = 2048;
/// `MAX_NV_BUFFER_SIZE`: the most one `TPM2_NV_Read` or `TPM2_NV_Write` moves.
pub(super) const MAX_NV_BUFFER_BYTES: usize = 1024;
/// How many indices may exist at once, and how much they may hold together.
pub(super) const MAX_NV_INDICES: usize = 64;
pub(super) const NV_MEMORY_BYTES: usize = 64 * 1024;

#[derive(Snapshot)]
#[snapshot(new)]
pub(super) struct NvIndex {
    pub handle: u32,
    pub name_alg: u16,
    pub attributes: u32,
    pub auth_policy: Vec<u8>,
    pub auth: Vec<u8>,
    /// `dataSize` bytes; meaningful once `TPMA_NV_WRITTEN` is set.
    pub data: Vec<u8>,
}

impl NvIndex {
    /// `TPMS_NV_PUBLIC`.
    fn write_public(&self, writer: &mut Writer) {
        writer.u32(self.handle);
        writer.u16(self.name_alg);
        writer.u32(self.attributes);
        writer.sized(&self.auth_policy);
        writer.u16(self.data.len() as u16);
    }

    fn public_bytes(&self) -> Vec<u8> {
        marshal(|writer| self.write_public(writer))
    }

    /// `nameAlg || H(TPMS_NV_PUBLIC)`. It changes when the index is first written, since
    /// `TPMA_NV_WRITTEN` is part of what is hashed.
    pub fn name(&self) -> Vec<u8> {
        let mut name = self.name_alg.to_be_bytes().to_vec();
        name.extend(hash::digest(self.name_alg, &[&self.public_bytes()]).unwrap_or_default());
        name
    }

    pub fn has(&self, attribute: u32) -> bool {
        self.attributes & attribute != 0
    }

    pub fn index_type(&self) -> u32 {
        (self.attributes & NV_TYPE_MASK) >> NV_TYPE_SHIFT
    }

    fn counter_value(&self) -> u64 {
        u64::from_be_bytes(self.data[..COUNTER_BYTES].try_into().unwrap_or_default())
    }

    pub fn is_written(&self) -> bool {
        self.has(NV_WRITTEN)
    }

    pub fn platform_created(&self) -> bool {
        self.has(NV_PLATFORMCREATE)
    }

    pub fn encode(&self) -> Vec<u8> {
        marshal(|writer| {
            writer.u8(STORE_VERSION);
            writer.sized(&self.public_bytes());
            writer.sized(&self.auth);
            writer.sized(&self.data);
        })
    }

    pub fn decode(bytes: &[u8]) -> Option<Self> {
        let mut reader = Reader::new(bytes);
        if reader.u8().ok()? != STORE_VERSION {
            return None;
        }
        let mut public = Reader::new(reader.sized().ok()?);
        let (handle, name_alg, attributes, auth_policy, data_size) =
            read_public(&mut public).ok()?;
        let auth = reader.sized().ok()?.to_vec();
        let data = reader.sized().ok()?.to_vec();
        let consistent = public.remaining() == 0
            && reader.remaining() == 0
            && data.len() == data_size as usize
            && (NV_INDEX_FIRST..=NV_INDEX_LAST).contains(&handle);
        consistent.then_some(NvIndex {
            handle,
            name_alg,
            attributes,
            auth_policy,
            auth,
            data,
        })
    }
}

fn read_public(reader: &mut Reader) -> Result<(u32, u16, u32, Vec<u8>, u16), Truncated> {
    Ok((
        reader.u32()?,
        reader.u16()?,
        reader.u32()?,
        reader.sized()?.to_vec(),
        reader.u16()?,
    ))
}

/// Commands whose first handle authorizes access to the NV index in the second, and so go
/// through `nv_access_check`.
pub(super) fn nv_access_command(code: u32) -> bool {
    is_nv_read(code)
        || matches!(
            code,
            CC_NV_WRITE | CC_NV_INCREMENT | CC_NV_SET_BITS | CC_NV_EXTEND
        )
}

/// The store key of the highest value any counter index has had (Part 1, "NV Counter Index"):
/// a new counter starts above it, so deleting and redefining a counter never rolls it back.
const COUNTER_MAX_KEY: &[u8] = b"tpm/nv-counter-max";

fn is_nv_read(code: u32) -> bool {
    matches!(code, CC_NV_READ | CC_POLICY_AUTHORIZE_NV)
}

impl Tpm {
    pub(super) fn nv_index(&self, handle: u32) -> Option<&NvIndex> {
        self.nv.iter().find(|index| index.handle == handle)
    }

    fn save_nv_index(&self, handle: u32) -> Result<(), u32> {
        let index = self.nv_index(handle).ok_or(RC_NV_UNAVAILABLE)?;
        self.store_set(nv_key(handle).as_bytes(), &index.encode())
    }

    pub(super) fn remove_nv_index(&mut self, handle: u32) -> Result<(), u32> {
        self.remember_counter(handle)?;
        self.store_delete(nv_key(handle).as_bytes())?;
        self.nv.retain(|index| index.handle != handle);
        Ok(())
    }

    /// `TPMA_NV_CLEAR_STCLEAR` indices read as unwritten after every TPM Reset, and an extend
    /// index starts again from zeros.
    pub(super) fn nv_startup(&mut self) {
        for index in &mut self.nv {
            if index.has(NV_CLEAR_STCLEAR) {
                index.attributes &= !NV_WRITTEN;
                if index.index_type() == NT_EXTEND {
                    index.data.iter_mut().for_each(|byte| *byte = 0);
                }
            }
        }
    }

    pub(super) fn load_nv_counter_max(&mut self) {
        self.max_nv_counter = self
            .store_get(COUNTER_MAX_KEY.to_vec())
            .and_then(|bytes| bytes.try_into().ok())
            .map_or(0, u64::from_be_bytes);
    }

    /// Before a counter index goes, its value raises the floor every later counter starts from.
    fn remember_counter(&mut self, handle: u32) -> Result<(), u32> {
        let Some(index) = self.nv_index(handle) else {
            return Ok(());
        };
        if index.index_type() != NT_COUNTER || !index.is_written() {
            return Ok(());
        }
        let value = index.counter_value();
        if value > self.max_nv_counter {
            self.store_set(COUNTER_MAX_KEY, &value.to_be_bytes())?;
            self.max_nv_counter = value;
        }
        Ok(())
    }

    pub(super) fn nv_define_space(
        &mut self,
        auth_handle: u32,
        parameters: &mut Reader,
    ) -> Result<Response, u32> {
        let auth = trim_auth(parameters.sized()?);
        let public_bytes = parameters.sized()?;
        end_of(parameters)?;
        let mut public = Reader::new(public_bytes);
        let (handle, name_alg, attributes, auth_policy, data_size) =
            read_public(&mut public).map_err(|_| parameter_error(RC_SIZE, 2))?;
        if public.remaining() != 0 {
            return Err(parameter_error(RC_SIZE, 2));
        }
        if !matches!(auth_handle, RH_OWNER | RH_PLATFORM) {
            return Err(handle_error(RC_VALUE, 1));
        }
        let digest_bytes = hash::digest_len(name_alg).ok_or(parameter_error(RC_HASH, 2))?;
        if auth.len() > digest_bytes {
            return Err(parameter_error(RC_SIZE, 1));
        }
        if !(NV_INDEX_FIRST..=NV_INDEX_LAST).contains(&handle) {
            return Err(parameter_error(RC_VALUE, 2));
        }
        if !auth_policy.is_empty() && auth_policy.len() != digest_bytes {
            return Err(parameter_error(RC_SIZE, 2));
        }
        let attribute_error = parameter_error(RC_ATTRIBUTES, 2);
        let index_type = (attributes & NV_TYPE_MASK) >> NV_TYPE_SHIFT;
        if !matches!(index_type, NT_ORDINARY | NT_COUNTER | NT_BITS | NT_EXTEND)
            // A counter must never go back, which clearing it at reset would do.
            || (index_type == NT_COUNTER && attributes & NV_CLEAR_STCLEAR != 0)
            || attributes & (NV_RESERVED | NV_WRITELOCKED | NV_READLOCKED | NV_WRITTEN) != 0
            || attributes & NV_WRITE_AUTHORIZATIONS == 0
            || attributes & NV_READ_AUTHORIZATIONS == 0
            || (attributes & NV_PLATFORMCREATE != 0) != (auth_handle == RH_PLATFORM)
            // Only TPM2_NV_UndefineSpaceSpecial removes these, and it is not implemented.
            || attributes & NV_POLICY_DELETE != 0
        {
            return Err(attribute_error);
        }
        let size_required = match index_type {
            NT_COUNTER | NT_BITS => Some(COUNTER_BYTES),
            NT_EXTEND => Some(digest_bytes),
            _ => None,
        };
        if data_size as usize > MAX_NV_INDEX_BYTES
            || size_required.is_some_and(|required| required != data_size as usize)
        {
            return Err(parameter_error(RC_SIZE, 2));
        }
        if self.nv_index(handle).is_some() {
            return Err(RC_NV_DEFINED);
        }
        let used: usize = self.nv.iter().map(|index| index.data.len()).sum();
        if self.nv.len() == MAX_NV_INDICES || used + data_size as usize > NV_MEMORY_BYTES {
            return Err(RC_NV_SPACE);
        }
        self.nv.push(NvIndex {
            handle,
            name_alg,
            attributes,
            auth_policy,
            auth,
            data: vec![0; data_size as usize],
        });
        if let Err(code) = self.save_nv_index(handle) {
            self.nv.retain(|index| index.handle != handle);
            return Err(code);
        }
        Ok(Response::empty())
    }

    pub(super) fn nv_undefine_space(
        &mut self,
        auth_handle: u32,
        handle: u32,
        parameters: &mut Reader,
    ) -> Result<Response, u32> {
        end_of(parameters)?;
        let index = self.nv_index(handle).ok_or(handle_error(RC_HANDLE, 2))?;
        if !matches!(auth_handle, RH_OWNER | RH_PLATFORM) {
            return Err(handle_error(RC_VALUE, 1));
        }
        if index.platform_created() && auth_handle != RH_PLATFORM {
            return Err(RC_NV_AUTHORIZATION);
        }
        self.remove_nv_index(handle)?;
        Ok(Response::empty())
    }

    pub(super) fn nv_read_public(
        &mut self,
        handle: u32,
        parameters: &mut Reader,
    ) -> Result<Response, u32> {
        end_of(parameters)?;
        let index = self.nv_index(handle).ok_or(handle_error(RC_HANDLE, 1))?;
        let mut writer = Writer::new();
        writer.sized(&index.public_bytes());
        writer.sized(&index.name());
        Ok(Response::with(writer))
    }

    /// Which authorization an NV command may use (Part 3, "NV_Read" and "NV_Write": the
    /// reference implementation's `NvReadAccessChecks` and `NvWriteAccessChecks`). Called from
    /// authorization, which knows whether the session is a policy session.
    pub(super) fn nv_access_check(
        &self,
        code: u32,
        auth_handle: u32,
        index_handle: u32,
        policy: bool,
    ) -> Result<(), u32> {
        let Some(index) = self.nv_index(index_handle) else {
            return Ok(());
        };
        let (owner, platform, auth, policy_bit) = if is_nv_read(code) {
            (NV_OWNERREAD, NV_PPREAD, NV_AUTHREAD, NV_POLICYREAD)
        } else {
            (NV_OWNERWRITE, NV_PPWRITE, NV_AUTHWRITE, NV_POLICYWRITE)
        };
        let needed = match auth_handle {
            RH_OWNER => owner,
            RH_PLATFORM => platform,
            handle if handle == index_handle && policy => policy_bit,
            handle if handle == index_handle => auth,
            _ => return Err(RC_NV_AUTHORIZATION),
        };
        if !index.has(needed) {
            return Err(RC_NV_AUTHORIZATION);
        }
        Ok(())
    }

    pub(super) fn nv_read(
        &mut self,
        handle: u32,
        parameters: &mut Reader,
    ) -> Result<Response, u32> {
        let size = parameters.u16()? as usize;
        let offset = parameters.u16()? as usize;
        end_of(parameters)?;
        let index = self.nv_index(handle).ok_or(handle_error(RC_HANDLE, 2))?;
        if !index.has(NV_WRITTEN) {
            return Err(RC_NV_UNINITIALIZED);
        }
        if size > MAX_NV_BUFFER_BYTES {
            return Err(parameter_error(RC_VALUE, 1));
        }
        if offset + size > index.data.len() {
            return Err(RC_NV_RANGE);
        }
        let mut writer = Writer::new();
        writer.sized(&index.data[offset..offset + size]);
        Ok(Response::with(writer))
    }

    pub(super) fn nv_write(
        &mut self,
        handle: u32,
        parameters: &mut Reader,
    ) -> Result<Response, u32> {
        let data = parameters.sized()?.to_vec();
        let offset = parameters.u16()? as usize;
        end_of(parameters)?;
        let index = self
            .nv
            .iter_mut()
            .find(|index| index.handle == handle)
            .ok_or(handle_error(RC_HANDLE, 2))?;
        if index.index_type() != NT_ORDINARY {
            return Err(handle_error(RC_ATTRIBUTES, 2));
        }
        if data.len() > MAX_NV_BUFFER_BYTES {
            return Err(parameter_error(RC_SIZE, 1));
        }
        let end = offset + data.len();
        if end > index.data.len()
            || (index.has(NV_WRITEALL) && (offset != 0 || data.len() != index.data.len()))
        {
            return Err(RC_NV_RANGE);
        }
        let previous = (index.data.clone(), index.attributes);
        index.data[offset..end].copy_from_slice(&data);
        index.attributes |= NV_WRITTEN;
        if let Err(code) = self.save_nv_index(handle) {
            if let Some(index) = self.nv.iter_mut().find(|index| index.handle == handle) {
                (index.data, index.attributes) = previous;
            }
            return Err(code);
        }
        Ok(Response::empty())
    }

    /// Replaces an index's contents and marks it written, persistently; on a store failure the
    /// index is left as it was.
    fn update_nv_data(&mut self, handle: u32, data: Vec<u8>) -> Result<(), u32> {
        let index = self
            .nv
            .iter_mut()
            .find(|index| index.handle == handle)
            .ok_or(handle_error(RC_HANDLE, 2))?;
        let previous = (core::mem::replace(&mut index.data, data), index.attributes);
        index.attributes |= NV_WRITTEN;
        if let Err(code) = self.save_nv_index(handle) {
            if let Some(index) = self.nv.iter_mut().find(|index| index.handle == handle) {
                (index.data, index.attributes) = previous;
            }
            return Err(code);
        }
        Ok(())
    }

    /// The index `handle` names, if it is of `index_type`.
    fn typed_nv_index(&self, handle: u32, index_type: u32) -> Result<&NvIndex, u32> {
        let index = self.nv_index(handle).ok_or(handle_error(RC_HANDLE, 2))?;
        if index.index_type() != index_type {
            return Err(handle_error(RC_ATTRIBUTES, 2));
        }
        Ok(index)
    }

    /// `TPM2_NV_Increment`. An unwritten counter starts from the highest value any counter has
    /// had, so it cannot repeat a value an earlier one gave out.
    pub(super) fn nv_increment(
        &mut self,
        handle: u32,
        parameters: &mut Reader,
    ) -> Result<Response, u32> {
        end_of(parameters)?;
        let index = self.typed_nv_index(handle, NT_COUNTER)?;
        let current = if index.is_written() {
            index.counter_value()
        } else {
            self.max_nv_counter
        };
        let next = current.checked_add(1).ok_or(RC_NV_RANGE)?;
        self.update_nv_data(handle, next.to_be_bytes().to_vec())?;
        Ok(Response::empty())
    }

    /// `TPM2_NV_SetBits`: ORs bits into a bit field, which starts at zero.
    pub(super) fn nv_set_bits(
        &mut self,
        handle: u32,
        parameters: &mut Reader,
    ) -> Result<Response, u32> {
        let bits = parameters.u64()?;
        end_of(parameters)?;
        let index = self.typed_nv_index(handle, NT_BITS)?;
        let current = if index.is_written() {
            index.counter_value()
        } else {
            0
        };
        self.update_nv_data(handle, (current | bits).to_be_bytes().to_vec())?;
        Ok(Response::empty())
    }

    /// `TPM2_NV_Extend`: the index becomes `H_nameAlg(index || data)`, like a PCR, starting
    /// from zeros.
    pub(super) fn nv_extend(
        &mut self,
        handle: u32,
        parameters: &mut Reader,
    ) -> Result<Response, u32> {
        let data = parameters.sized()?;
        end_of(parameters)?;
        if data.len() > MAX_NV_BUFFER_BYTES {
            return Err(parameter_error(RC_SIZE, 1));
        }
        let index = self.typed_nv_index(handle, NT_EXTEND)?;
        let extended = hash::digest(index.name_alg, &[&index.data, data]).unwrap_or_default();
        self.update_nv_data(handle, extended)?;
        Ok(Response::empty())
    }
}
