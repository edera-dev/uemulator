//! Counter, bit-field and extend NV indices (`TPM2_NV_Increment`, `TPM2_NV_SetBits`,
//! `TPM2_NV_Extend`), through the test TSS in `key_tests.rs`.
use super::key_tests::*;
use super::nv::{
    NT_BITS, NT_COUNTER, NT_EXTEND, NV_AUTHREAD, NV_AUTHWRITE, NV_CLEAR_STCLEAR, NV_OWNERREAD,
    NV_OWNERWRITE,
};
use super::spec::*;
use super::wire::{Reader, marshal};

const NV_TYPE_SHIFT: u32 = 4;
const ACCESS: u32 = NV_OWNERWRITE | NV_OWNERREAD | NV_AUTHREAD | NV_AUTHWRITE;
const COUNTER_BYTES: u16 = 8;

fn owner_call(client: &mut Client, code: u32, parameters: &[u8]) -> Result<Reply, u32> {
    client.call(
        code,
        &[RH_OWNER, NV_INDEX],
        &mut [Auth::Password(&[])],
        parameters,
        0,
    )
}

fn increment(client: &mut Client) -> Result<Reply, u32> {
    owner_call(client, CC_NV_INCREMENT, &[])
}

fn read_u64(client: &mut Client) -> Result<u64, u32> {
    let bytes = nv_read(client, RH_OWNER, &[], COUNTER_BYTES, 0)?;
    Ok(u64::from_be_bytes(bytes.try_into().unwrap()))
}

fn undefine(client: &mut Client) {
    client
        .call(
            CC_NV_UNDEFINE_SPACE,
            &[RH_OWNER, NV_INDEX],
            &mut [Auth::Password(&[])],
            &[],
            0,
        )
        .unwrap();
}

#[test]
fn a_counter_only_counts_up_and_never_restarts_lower() {
    let store = store();
    let mut client = Client::new(store.clone());
    let counter = NT_COUNTER << NV_TYPE_SHIFT | ACCESS;
    assert_eq!(
        define_nv(&mut client, counter, &[], 4).err(),
        Some(parameter_error(RC_SIZE, 2))
    );
    assert_eq!(
        define_nv(&mut client, counter | NV_CLEAR_STCLEAR, &[], COUNTER_BYTES).err(),
        Some(parameter_error(RC_ATTRIBUTES, 2))
    );
    define_nv(&mut client, counter, &[], COUNTER_BYTES).unwrap();
    assert_eq!(read_u64(&mut client).err(), Some(RC_NV_UNINITIALIZED));
    increment(&mut client).unwrap();
    increment(&mut client).unwrap();
    assert_eq!(read_u64(&mut client).unwrap(), 2);
    assert_eq!(
        nv_write(&mut client, RH_OWNER, &[], &[0; 8], 0).err(),
        Some(handle_error(RC_ATTRIBUTES, 2))
    );
    let reply = client
        .call(CC_GET_CAPABILITY, &[], &mut [], &capability_query(), 0)
        .unwrap();
    assert_eq!(property(&reply.parameters, PT_NV_COUNTERS), Some(1));

    // The value is kept across a TPM Reset.
    let mut client = Client::new(store.clone());
    increment(&mut client).unwrap();
    assert_eq!(read_u64(&mut client).unwrap(), 3);
    // A counter defined after this one went starts above everything it gave out, even after
    // another reset.
    undefine(&mut client);
    let mut client = Client::new(store);
    define_nv(&mut client, counter, &[], COUNTER_BYTES).unwrap();
    increment(&mut client).unwrap();
    assert_eq!(read_u64(&mut client).unwrap(), 4);
}

/// `TPM2_GetCapability(TPM_CAP_TPM_PROPERTIES)` for the variable properties.
fn capability_query() -> Vec<u8> {
    const CAP_TPM_PROPERTIES: u32 = 6;
    const PT_VAR: u32 = 0x200;
    const ALL: u32 = 64;
    marshal(|writer| {
        writer.u32(CAP_TPM_PROPERTIES);
        writer.u32(PT_VAR);
        writer.u32(ALL);
    })
}

const PT_NV_COUNTERS: u32 = 0x20a;

fn property(parameters: &[u8], wanted: u32) -> Option<u32> {
    let mut reader = Reader::new(parameters);
    reader.u8().unwrap();
    reader.u32().unwrap();
    let count = reader.u32().unwrap();
    (0..count)
        .map(|_| (reader.u32().unwrap(), reader.u32().unwrap()))
        .find(|(property, _)| *property == wanted)
        .map(|(_, value)| value)
}

#[test]
fn a_bit_field_collects_bits() {
    let mut client = Client::new(store());
    define_nv(
        &mut client,
        NT_BITS << NV_TYPE_SHIFT | ACCESS,
        &[],
        COUNTER_BYTES,
    )
    .unwrap();
    owner_call(&mut client, CC_NV_SET_BITS, &1u64.to_be_bytes()).unwrap();
    owner_call(&mut client, CC_NV_SET_BITS, &0x100u64.to_be_bytes()).unwrap();
    assert_eq!(read_u64(&mut client).unwrap(), 0x101);
    // Only the type's own command changes it.
    assert_eq!(
        increment(&mut client).err(),
        Some(handle_error(RC_ATTRIBUTES, 2))
    );
}

#[test]
fn an_extend_index_chains_like_a_pcr_and_clears_at_reset_when_asked() {
    let store = store();
    let mut client = Client::new(store.clone());
    let extend = NT_EXTEND << NV_TYPE_SHIFT | ACCESS | NV_CLEAR_STCLEAR;
    assert_eq!(
        define_nv(&mut client, extend, &[], 20).err(),
        Some(parameter_error(RC_SIZE, 2))
    );
    define_nv(&mut client, extend, &[], DIGEST_BYTES as u16).unwrap();
    let extend_with = |client: &mut Client, data: &[u8]| {
        owner_call(client, CC_NV_EXTEND, &marshal(|writer| writer.sized(data)))
    };
    extend_with(&mut client, b"first").unwrap();
    extend_with(&mut client, b"second").unwrap();
    let expected = sha256(&[&sha256(&[&[0; DIGEST_BYTES], b"first"]), b"second"]);
    let read = |client: &mut Client| nv_read(client, RH_OWNER, &[], DIGEST_BYTES as u16, 0);
    assert_eq!(read(&mut client).unwrap(), expected);
    assert_eq!(
        nv_write(&mut client, RH_OWNER, &[], &[0; DIGEST_BYTES], 0).err(),
        Some(handle_error(RC_ATTRIBUTES, 2))
    );

    let mut client = Client::new(store);
    assert_eq!(read(&mut client).err(), Some(RC_NV_UNINITIALIZED));
    extend_with(&mut client, b"first").unwrap();
    assert_eq!(
        read(&mut client).unwrap(),
        sha256(&[&[0; DIGEST_BYTES], b"first"])
    );
}
