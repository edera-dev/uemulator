//! Dictionary-attack lockout (`lockout.rs`), through the test TSS in `key_tests.rs`.
use super::key_tests::*;
use super::spec::*;
use super::wire::{Reader, marshal};

const SECOND: u64 = 1_000_000_000;
/// A sealed object that DA protects: no `noDA`.
const PROTECTED_ATTRIBUTES: u32 = OBJECT_FIXED_TPM | OBJECT_FIXED_PARENT | OBJECT_USER_WITH_AUTH;
const PT_LOCKOUT_COUNTER: u32 = 0x20e;
const PT_PERMANENT: u32 = 0x200;
const PERMANENT_IN_LOCKOUT: u32 = 1 << 9;

fn sealed(client: &mut Client, attributes: u32) -> u32 {
    let (parent, _) = client.create_primary(RH_OWNER, &ecc_storage_template());
    let template = sealed_template(attributes, &[]);
    let (private, public) = seal(client, parent, b"pw", b"data", &template);
    load(client, parent, &private, &public).unwrap()
}

fn unseal(client: &mut Client, item: u32, password: &[u8]) -> Result<Vec<u8>, u32> {
    unsealed(client.call(CC_UNSEAL, &[item], &mut [Auth::Password(password)], &[], 0))
}

fn parameters(client: &mut Client, lockout_auth: &[u8], tries: u32, recovery: u32, lockout: u32) {
    let parameters = marshal(|writer| {
        writer.u32(tries);
        writer.u32(recovery);
        writer.u32(lockout);
    });
    client
        .call(
            CC_DICTIONARY_ATTACK_PARAMETERS,
            &[RH_LOCKOUT],
            &mut [Auth::Password(lockout_auth)],
            &parameters,
            0,
        )
        .unwrap();
}

fn lock_reset(client: &mut Client, lockout_auth: &[u8]) -> Result<Reply, u32> {
    client.call(
        CC_DICTIONARY_ATTACK_LOCK_RESET,
        &[RH_LOCKOUT],
        &mut [Auth::Password(lockout_auth)],
        &[],
        0,
    )
}

fn property(client: &mut Client, wanted: u32) -> u32 {
    const CAP_TPM_PROPERTIES: u32 = 6;
    let query = marshal(|writer| {
        writer.u32(CAP_TPM_PROPERTIES);
        writer.u32(wanted);
        writer.u32(1);
    });
    let reply = client
        .call(CC_GET_CAPABILITY, &[], &mut [], &query, 0)
        .unwrap();
    let mut reader = Reader::new(&reply.parameters);
    reader.take(1 + 4 + 4).unwrap();
    assert_eq!(reader.u32().unwrap(), wanted);
    reader.u32().unwrap()
}

#[test]
fn wrong_values_lock_out_protected_objects_until_they_heal_or_are_reset() {
    let store = store();
    let mut client = Client::new(store.clone());
    parameters(&mut client, &[], 3, 10, 20);
    let item = sealed(&mut client, PROTECTED_ATTRIBUTES);
    let exempt = sealed(&mut client, PROTECTED_ATTRIBUTES | OBJECT_NO_DA);
    for _ in 0..3 {
        assert_eq!(
            unseal(&mut client, item, b"guess").err(),
            Some(session_error(RC_AUTH_FAIL, 1))
        );
    }
    assert_eq!(property(&mut client, PT_LOCKOUT_COUNTER), 3);
    assert_ne!(
        property(&mut client, PT_PERMANENT) & PERMANENT_IN_LOCKOUT,
        0
    );
    // Now even the right value is refused, while noDA objects go on working.
    assert_eq!(unseal(&mut client, item, b"pw").err(), Some(RC_LOCKOUT));
    assert_eq!(unseal(&mut client, exempt, b"pw").unwrap(), b"data");
    // Wrong values for an exempt object count for nothing.
    assert!(unseal(&mut client, exempt, b"guess").is_err());

    // The count survives a TPM Reset.
    let mut client = Client::new(store.clone());
    let item = sealed(&mut client, PROTECTED_ATTRIBUTES);
    assert_eq!(unseal(&mut client, item, b"pw").err(), Some(RC_LOCKOUT));
    // One failure heals per recovery interval.
    client.now_ns = 10 * SECOND;
    assert_eq!(unseal(&mut client, item, b"pw").unwrap(), b"data");
    assert_eq!(property(&mut client, PT_LOCKOUT_COUNTER), 2);
    assert_eq!(
        unseal(&mut client, item, b"guess").err(),
        Some(session_error(RC_AUTH_FAIL, 1))
    );
    assert_eq!(unseal(&mut client, item, b"pw").err(), Some(RC_LOCKOUT));
    // The lockout hierarchy clears the count at once.
    lock_reset(&mut client, &[]).unwrap();
    assert_eq!(property(&mut client, PT_LOCKOUT_COUNTER), 0);
    assert_eq!(unseal(&mut client, item, b"pw").unwrap(), b"data");
}

#[test]
fn hmac_failures_count_and_policies_without_the_value_do_not() {
    let mut client = Client::new(store());
    parameters(&mut client, &[], 2, 100, 100);
    let item = sealed(&mut client, PROTECTED_ATTRIBUTES);
    let mut session = client.start_session(RH_NULL, SE_HMAC, SESSION_CONTINUE);
    session.entity_auth = b"wrong".to_vec();
    let reply = client.call(
        CC_UNSEAL,
        &[item],
        &mut [Auth::Session(&mut session)],
        &[],
        0,
    );
    assert_eq!(reply.err(), Some(session_error(RC_AUTH_FAIL, 1)));
    assert_eq!(property(&mut client, PT_LOCKOUT_COUNTER), 1);

    // A policy session whose policy has no PolicyAuthValue uses no value; its failure is the
    // policy's, not a guess.
    let policy_item = {
        let (parent, _) = client.create_primary(RH_OWNER, &ecc_storage_template());
        let policy = sha256(&[
            &[0; DIGEST_BYTES],
            &CC_POLICY_COMMAND_CODE.to_be_bytes(),
            &CC_UNSEAL.to_be_bytes(),
        ]);
        let template = sealed_template(OBJECT_FIXED_TPM | OBJECT_FIXED_PARENT, &policy);
        let (private, public) = seal(&mut client, parent, b"pw", b"data", &template);
        load(&mut client, parent, &private, &public).unwrap()
    };
    let mut policy = client.start_session(RH_NULL, SE_POLICY, SESSION_CONTINUE);
    let reply = client.call(
        CC_UNSEAL,
        &[policy_item],
        &mut [Auth::Session(&mut policy)],
        &[],
        0,
    );
    assert_eq!(reply.err(), Some(session_error(RC_POLICY_FAIL, 1)));
    assert_eq!(property(&mut client, PT_LOCKOUT_COUNTER), 1);

    // With recovery 0, DA protection is off: nothing counts.
    parameters(&mut client, &[], 2, 0, 100);
    for _ in 0..4 {
        assert!(unseal(&mut client, item, b"guess").is_err());
    }
    assert_eq!(unseal(&mut client, item, b"pw").unwrap(), b"data");
}

#[test]
fn a_wrong_lockout_value_shuts_the_lockout_hierarchy_out_for_a_while() {
    let store = store();
    let mut client = Client::new(store.clone());
    client
        .call(
            CC_HIERARCHY_CHANGE_AUTH,
            &[RH_LOCKOUT],
            &mut [Auth::Password(&[])],
            &marshal(|writer| writer.sized(b"lk")),
            0,
        )
        .unwrap();
    parameters(&mut client, b"lk", 3, 10, 20);
    assert_eq!(
        lock_reset(&mut client, b"no").err(),
        Some(session_error(RC_AUTH_FAIL, 1))
    );
    assert_eq!(lock_reset(&mut client, b"lk").err(), Some(RC_LOCKOUT));
    client.now_ns = 19 * SECOND;
    assert_eq!(lock_reset(&mut client, b"lk").err(), Some(RC_LOCKOUT));
    client.now_ns = 20 * SECOND;
    lock_reset(&mut client, b"lk").unwrap();
    // Shutting out the lockout hierarchy never touched the count of object failures.
    assert_eq!(property(&mut client, PT_LOCKOUT_COUNTER), 0);

    // A reboot does not end it: the recovery time counts again from the reset.
    assert!(lock_reset(&mut client, b"no").is_err());
    let mut client = Client::new(store.clone());
    assert_eq!(lock_reset(&mut client, b"lk").err(), Some(RC_LOCKOUT));
    client.now_ns = 20 * SECOND;
    lock_reset(&mut client, b"lk").unwrap();

    // With no recovery time, only a reset ends it.
    parameters(&mut client, b"lk", 3, 10, 0);
    assert!(lock_reset(&mut client, b"no").is_err());
    client.now_ns = 1000 * SECOND;
    assert_eq!(lock_reset(&mut client, b"lk").err(), Some(RC_LOCKOUT));
    let mut client = Client::new(store);
    lock_reset(&mut client, b"lk").unwrap();
}
