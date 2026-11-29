//! The policy commands beyond PCR and authorization values: `PolicySecret`, `PolicyOR`,
//! `PolicyCommandCode`, `PolicyAuthorize` (with `LoadExternal` and `VerifySignature`, which
//! make its tickets) and `PolicyAuthorizeNV`, through the test TSS in `key_tests.rs`.
//!
//! Digests the TCG publishes are checked as such (the EK policy); the rest are spelled out with
//! the formula next to them and were checked against an independent SHA-256.
use super::hash::ALG_NULL;
use super::key_tests::*;
use super::spec::*;
use super::wire::{Reader, marshal};
use uemulator_crypto::ecc;
use uemulator_crypto::rsa::RsaPrivateKey;
use uemulator_crypto::sha::HashAlgorithm;

/// `PolicySecret(TPM_RH_ENDORSEMENT)` with SHA-256: the default EK's `authPolicy` (TCG EK
/// Credential Profile, "PolicyA").
const EK_POLICY: &str = "837197674484b3f81a90cc8d46a5d724fd52d76e06520b64f2a1da1b331469aa";
/// `H(0^32 || TPM_CC_PolicyAuthValue)`.
const AUTH_VALUE_POLICY: &str = "8fcd2169ab92694e0c633f1ab772842b8241bbc20288981fc7ac1eddc1fddb0e";
/// `H(0^32 || TPM_CC_PolicyOR || AUTH_VALUE_POLICY || EK_POLICY)`.
const AUTH_VALUE_OR_EK_POLICY: &str =
    "c8cf7c888787e6fd7ecee7e4fdecb40b6d1ee0970802188bd4be259b2bf77f1c";
/// `H(0^32 || TPM_CC_PolicyCommandCode || TPM_CC_Unseal)`.
const UNSEAL_ONLY_POLICY: &str = "e613137076524bde487533865884e9732ebee3aacb095d94a6de492ec06c46fa";
const SECOND: u64 = 1_000_000_000;

fn hex(text: &str) -> Vec<u8> {
    (0..text.len())
        .step_by(2)
        .map(|index| u8::from_str_radix(&text[index..index + 2], 16).unwrap())
        .collect()
}

fn policy_secret_parameters(nonce_tpm: &[u8], cp_hash: &[u8], expiration: i32) -> Vec<u8> {
    marshal(|writer| {
        writer.sized(nonce_tpm);
        writer.sized(cp_hash);
        writer.sized(&[]);
        writer.u32(expiration as u32);
    })
}

fn policy_secret(
    client: &mut Client,
    auth_handle: u32,
    password: &[u8],
    session: u32,
    parameters: &[u8],
) -> Result<Reply, u32> {
    client.call(
        CC_POLICY_SECRET,
        &[auth_handle, session],
        &mut [Auth::Password(password)],
        parameters,
        0,
    )
}

fn policy_auth_value(client: &mut Client, session: u32) {
    client
        .call(CC_POLICY_AUTH_VALUE, &[session], &mut [], &[], 0)
        .unwrap();
}

fn policy_or(client: &mut Client, session: u32, branches: &[&[u8]]) -> Result<Reply, u32> {
    let parameters = marshal(|writer| {
        writer.u32(branches.len() as u32);
        for branch in branches {
            writer.sized(branch);
        }
    });
    client.call(CC_POLICY_OR, &[session], &mut [], &parameters, 0)
}

fn policy_command_code(client: &mut Client, session: u32, code: u32) -> Result<Reply, u32> {
    client.call(
        CC_POLICY_COMMAND_CODE,
        &[session],
        &mut [],
        &code.to_be_bytes(),
        0,
    )
}

/// A sealed object under a new ECC primary whose policy is `policy` and whose value is `auth`.
fn sealed_item(client: &mut Client, policy: &[u8], auth: &[u8]) -> u32 {
    let (parent, _) = client.create_primary(RH_OWNER, &ecc_storage_template());
    let template = sealed_template(SEALED_ATTRIBUTES, policy);
    let (private, public) = seal(client, parent, auth, b"secret", &template);
    load(client, parent, &private, &public).unwrap()
}

fn unseal_with(client: &mut Client, item: u32, session: &mut Session) -> Result<Vec<u8>, u32> {
    unsealed(client.call(CC_UNSEAL, &[item], &mut [Auth::Session(session)], &[], 0))
}

fn change_endorsement_auth(client: &mut Client, value: &[u8]) {
    client
        .call(
            CC_HIERARCHY_CHANGE_AUTH,
            &[RH_ENDORSEMENT],
            &mut [Auth::Password(&[])],
            &marshal(|writer| writer.sized(value)),
            0,
        )
        .unwrap();
}

#[test]
fn policy_secret_with_the_endorsement_hierarchy_gives_the_ek_policy() {
    let mut client = Client::new(store());
    change_endorsement_auth(&mut client, b"eh");
    let trial = client.start_session(RH_NULL, SE_TRIAL, SESSION_CONTINUE);
    let reply = policy_secret(
        &mut client,
        RH_ENDORSEMENT,
        b"eh",
        trial.handle,
        &policy_secret_parameters(&[], &[], 0),
    )
    .unwrap();
    // An empty timeout and the null TPMT_TK_AUTH.
    let mut reader = Reader::new(&reply.parameters);
    assert!(reader.sized().unwrap().is_empty());
    assert_eq!(reader.u16().unwrap(), ST_AUTH_SECRET);
    assert_eq!(reader.u32().unwrap(), RH_NULL);
    assert!(reader.sized().unwrap().is_empty());
    assert_eq!(client.policy_digest(trial.handle), hex(EK_POLICY));

    // The endorsement authorization is checked like any command's, trial session or not.
    let refused = policy_secret(
        &mut client,
        RH_ENDORSEMENT,
        b"no",
        trial.handle,
        &policy_secret_parameters(&[], &[], 0),
    );
    assert_eq!(refused.err(), Some(session_error(RC_AUTH_FAIL, 1)));

    let item = sealed_item(&mut client, &hex(EK_POLICY), &[]);
    let mut session = client.start_session(RH_NULL, SE_POLICY, SESSION_CONTINUE);
    let wrong_nonce = policy_secret(
        &mut client,
        RH_ENDORSEMENT,
        b"eh",
        session.handle,
        &policy_secret_parameters(&[9; DIGEST_BYTES], &[], 0),
    );
    assert_eq!(wrong_nonce.err(), Some(parameter_error(RC_NONCE, 1)));
    let nonce = session.nonce_tpm.clone();
    policy_secret(
        &mut client,
        RH_ENDORSEMENT,
        b"eh",
        session.handle,
        &policy_secret_parameters(&nonce, &[], 0),
    )
    .unwrap();
    assert_eq!(
        unseal_with(&mut client, item, &mut session).unwrap(),
        b"secret"
    );
}

#[test]
fn a_public_only_object_has_no_authorization_value_for_policy_secret() {
    let mut client = Client::new(store());
    let mut random = counting_random();
    let signer = RsaPrivateKey::generate(2048, 0, &mut random).unwrap();
    let public = rsa_signing_public(&signer.public.modulus);
    let (key, _) = load_external(&mut client, &public, RH_OWNER).unwrap();
    let trial = client.start_session(RH_NULL, SE_TRIAL, SESSION_CONTINUE);
    // The public area is readable by anyone, so an empty password must not stand in for the
    // real key's authorization value.
    let refused = policy_secret(
        &mut client,
        key,
        b"",
        trial.handle,
        &policy_secret_parameters(&[], &[], 0),
    );
    assert_eq!(refused.err(), Some(session_error(RC_AUTH_UNAVAILABLE, 1)));
    assert_eq!(client.policy_digest(trial.handle), vec![0; DIGEST_BYTES]);
}

#[test]
fn policy_secret_binds_the_command_parameters_and_expires() {
    let mut client = Client::new(store());
    let item = sealed_item(&mut client, &hex(EK_POLICY), &[]);
    let unseal_cp_hash = sha256(&[&CC_UNSEAL.to_be_bytes(), &client.name(item)]);
    let other_cp_hash = sha256(&[&CC_UNSEAL.to_be_bytes(), &client.name(RH_OWNER)]);

    let mut session = client.start_session(RH_NULL, SE_POLICY, SESSION_CONTINUE);
    let parameters = policy_secret_parameters(&[], &other_cp_hash, 0);
    policy_secret(
        &mut client,
        RH_ENDORSEMENT,
        &[],
        session.handle,
        &parameters,
    )
    .unwrap();
    // The digest matches, but the session is for other parameters.
    assert_eq!(
        unseal_with(&mut client, item, &mut session).err(),
        Some(session_error(RC_POLICY_FAIL, 1))
    );
    // A second cpHash that disagrees with the first is refused.
    client
        .call(CC_POLICY_RESTART, &[session.handle], &mut [], &[], 0)
        .unwrap();
    let parameters = policy_secret_parameters(&[], &unseal_cp_hash, 0);
    policy_secret(
        &mut client,
        RH_ENDORSEMENT,
        &[],
        session.handle,
        &parameters,
    )
    .unwrap();
    let parameters = policy_secret_parameters(&[], &other_cp_hash, 0);
    assert_eq!(
        policy_secret(
            &mut client,
            RH_ENDORSEMENT,
            &[],
            session.handle,
            &parameters
        )
        .err(),
        Some(RC_CPHASH)
    );
    assert_eq!(
        unseal_with(&mut client, item, &mut session).unwrap(),
        b"secret"
    );

    // An expiration counted from the session's start (nonceTPM given): fine within it, expired
    // after it.
    let mut session = client.start_session(RH_NULL, SE_POLICY, SESSION_CONTINUE);
    let nonce = session.nonce_tpm.clone();
    let parameters = policy_secret_parameters(&nonce, &[], 10);
    policy_secret(
        &mut client,
        RH_ENDORSEMENT,
        &[],
        session.handle,
        &parameters,
    )
    .unwrap();
    client.now_ns += 5 * SECOND;
    assert_eq!(
        unseal_with(&mut client, item, &mut session).unwrap(),
        b"secret"
    );
    let nonce = session.nonce_tpm.clone();
    let parameters = policy_secret_parameters(&nonce, &[], 10);
    policy_secret(
        &mut client,
        RH_ENDORSEMENT,
        &[],
        session.handle,
        &parameters,
    )
    .unwrap();
    client.now_ns += 6 * SECOND;
    assert_eq!(
        unseal_with(&mut client, item, &mut session).err(),
        Some(session_error(RC_EXPIRED, 1))
    );
    // Once past, PolicySecret itself refuses that expiration.
    let nonce = session.nonce_tpm.clone();
    let parameters = policy_secret_parameters(&nonce, &[], 10);
    assert_eq!(
        policy_secret(
            &mut client,
            RH_ENDORSEMENT,
            &[],
            session.handle,
            &parameters
        )
        .err(),
        Some(parameter_error(RC_EXPIRED, 4))
    );
}

#[test]
fn policy_or_accepts_any_branch_and_gives_one_digest() {
    let mut client = Client::new(store());
    let (auth_value, ek) = (hex(AUTH_VALUE_POLICY), hex(EK_POLICY));
    let trial = client.start_session(RH_NULL, SE_TRIAL, SESSION_CONTINUE);
    policy_or(&mut client, trial.handle, &[&auth_value, &ek]).unwrap();
    assert_eq!(
        client.policy_digest(trial.handle),
        hex(AUTH_VALUE_OR_EK_POLICY)
    );
    assert_eq!(
        policy_or(&mut client, trial.handle, &[&auth_value]).err(),
        Some(parameter_error(RC_SIZE, 1))
    );

    let item = sealed_item(&mut client, &hex(AUTH_VALUE_OR_EK_POLICY), b"pin");
    // Through the PIN branch.
    let mut session = client.start_session(RH_NULL, SE_POLICY, SESSION_CONTINUE);
    policy_auth_value(&mut client, session.handle);
    policy_or(&mut client, session.handle, &[&auth_value, &ek]).unwrap();
    session.entity_auth = b"pin".to_vec();
    assert_eq!(
        unseal_with(&mut client, item, &mut session).unwrap(),
        b"secret"
    );
    // Through the endorsement branch, which needs no PIN.
    let mut session = client.start_session(RH_NULL, SE_POLICY, SESSION_CONTINUE);
    let parameters = policy_secret_parameters(&[], &[], 0);
    policy_secret(
        &mut client,
        RH_ENDORSEMENT,
        &[],
        session.handle,
        &parameters,
    )
    .unwrap();
    policy_or(&mut client, session.handle, &[&auth_value, &ek]).unwrap();
    assert_eq!(
        unseal_with(&mut client, item, &mut session).unwrap(),
        b"secret"
    );
    // A digest in neither branch is refused.
    policy_command_code(&mut client, session.handle, CC_UNSEAL).unwrap();
    assert_eq!(
        policy_or(&mut client, session.handle, &[&auth_value, &ek]).err(),
        Some(parameter_error(RC_VALUE, 1))
    );
}

#[test]
fn policy_command_code_limits_the_session_to_one_command() {
    use super::nv::{NV_POLICYREAD, NV_POLICYWRITE};
    let mut client = Client::new(store());
    let trial = client.start_session(RH_NULL, SE_TRIAL, SESSION_CONTINUE);
    policy_command_code(&mut client, trial.handle, CC_UNSEAL).unwrap();
    assert_eq!(client.policy_digest(trial.handle), hex(UNSEAL_ONLY_POLICY));
    assert_eq!(
        policy_command_code(&mut client, trial.handle, CC_NV_READ).err(),
        Some(parameter_error(RC_VALUE, 1))
    );
    assert_eq!(
        policy_command_code(&mut client, trial.handle, 0x1ff).err(),
        Some(parameter_error(RC_POLICY_CC, 1))
    );

    // An index readable and writable by policy, whose policy allows NV_Read only.
    let read_only = sha256(&[
        &[0; DIGEST_BYTES],
        &CC_POLICY_COMMAND_CODE.to_be_bytes(),
        &CC_NV_READ.to_be_bytes(),
    ]);
    let parameters = marshal(|writer| {
        writer.sized(&[]);
        writer.sized_with(|writer| {
            writer.u32(NV_INDEX);
            writer.u16(super::hash::ALG_SHA256);
            writer.u32(NV_POLICYREAD | NV_POLICYWRITE | super::nv::NV_OWNERWRITE);
            writer.sized(&read_only);
            writer.u16(4);
        });
    });
    client
        .call(
            CC_NV_DEFINE_SPACE,
            &[RH_OWNER],
            &mut [Auth::Password(&[])],
            &parameters,
            0,
        )
        .unwrap();
    nv_write(&mut client, RH_OWNER, &[], b"abcd", 0).unwrap();
    let mut session = client.start_session(RH_NULL, SE_POLICY, SESSION_CONTINUE);
    policy_command_code(&mut client, session.handle, CC_NV_READ).unwrap();
    let write = marshal(|writer| {
        writer.sized(b"wxyz");
        writer.u16(0);
    });
    let refused = client.call(
        CC_NV_WRITE,
        &[NV_INDEX, NV_INDEX],
        &mut [Auth::Session(&mut session)],
        &write,
        0,
    );
    assert_eq!(refused.err(), Some(session_error(RC_POLICY_CC, 1)));
    let read = marshal(|writer| {
        writer.u16(4);
        writer.u16(0);
    });
    let reply = client
        .call(
            CC_NV_READ,
            &[NV_INDEX, NV_INDEX],
            &mut [Auth::Session(&mut session)],
            &read,
            0,
        )
        .unwrap();
    assert_eq!(Reader::new(&reply.parameters).sized().unwrap(), b"abcd");
}

/// A signing key's public area as systemd-measure's RSA key or a P-256 ECDSA key looks to
/// `TPM2_LoadExternal`.
fn rsa_signing_public(modulus: &[u8]) -> Vec<u8> {
    marshal(|writer| {
        writer.u16(ALG_RSA);
        writer.u16(super::hash::ALG_SHA256);
        writer.u32(OBJECT_SIGN | OBJECT_USER_WITH_AUTH | OBJECT_NO_DA);
        writer.sized(&[]);
        writer.u16(ALG_NULL);
        writer.u16(ALG_RSASSA);
        writer.u16(super::hash::ALG_SHA256);
        writer.u16(2048);
        writer.u32(0);
        writer.sized(modulus);
    })
}

fn ecc_signing_public(point: &ecc::EccPoint) -> Vec<u8> {
    marshal(|writer| {
        writer.u16(ALG_ECC);
        writer.u16(super::hash::ALG_SHA256);
        writer.u32(OBJECT_SIGN | OBJECT_USER_WITH_AUTH | OBJECT_NO_DA);
        writer.sized(&[]);
        writer.u16(ALG_NULL);
        writer.u16(ALG_ECDSA);
        writer.u16(super::hash::ALG_SHA256);
        writer.u16(ECC_NIST_P256);
        writer.u16(ALG_NULL);
        writer.sized(&point.x);
        writer.sized(&point.y);
    })
}

fn load_external(
    client: &mut Client,
    public: &[u8],
    hierarchy: u32,
) -> Result<(u32, Vec<u8>), u32> {
    let parameters = marshal(|writer| {
        writer.sized(&[]);
        writer.sized(public);
        writer.u32(hierarchy);
    });
    let reply = client.call(CC_LOAD_EXTERNAL, &[], &mut [], &parameters, 1)?;
    let name = Reader::new(&reply.parameters).sized().unwrap().to_vec();
    Ok((reply.handles[0], name))
}

/// `TPMT_TK_VERIFIED` as tag, hierarchy and digest.
fn verify_signature(
    client: &mut Client,
    key: u32,
    digest: &[u8],
    signature: &[u8],
) -> Result<(u16, u32, Vec<u8>), u32> {
    let parameters = marshal(|writer| {
        writer.sized(digest);
        writer.bytes(signature);
    });
    let reply = client.call(CC_VERIFY_SIGNATURE, &[key], &mut [], &parameters, 0)?;
    let mut reader = Reader::new(&reply.parameters);
    Ok((
        reader.u16().unwrap(),
        reader.u32().unwrap(),
        reader.sized().unwrap().to_vec(),
    ))
}

fn policy_authorize(
    client: &mut Client,
    session: u32,
    approved: &[u8],
    reference: &[u8],
    key_name: &[u8],
    ticket: &(u16, u32, Vec<u8>),
) -> Result<Reply, u32> {
    let parameters = marshal(|writer| {
        writer.sized(approved);
        writer.sized(reference);
        writer.sized(key_name);
        writer.u16(ticket.0);
        writer.u32(ticket.1);
        writer.sized(&ticket.2);
    });
    client.call(CC_POLICY_AUTHORIZE, &[session], &mut [], &parameters, 0)
}

fn counting_random() -> impl FnMut(&mut [u8]) {
    let mut state = 0x1234_5678_9abc_def0u64;
    move |bytes: &mut [u8]| {
        for byte in bytes {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            *byte = (state >> 56) as u8;
        }
    }
}

#[test]
fn policy_authorize_takes_a_policy_signed_by_an_external_key() {
    let mut client = Client::new(store());
    client.extend(PCR_SECURE_BOOT, &[0x42; DIGEST_BYTES]);
    let mut random = counting_random();
    let signer = RsaPrivateKey::generate(2048, 0, &mut random).unwrap();
    let public = rsa_signing_public(&signer.public.modulus);
    let (key, name) = load_external(&mut client, &public, RH_OWNER).unwrap();
    assert_eq!(name, [&[0x00, 0x0b][..], &sha256(&[&public])].concat());

    // What systemd's signed PCR policy does: the signer approves a PolicyPCR digest, the
    // object's own policy names only the signer.
    let reference = b"pcrlock";
    let authorized_policy = sha256(&[
        &sha256(&[
            &[0; DIGEST_BYTES],
            &CC_POLICY_AUTHORIZE.to_be_bytes(),
            &name,
        ]),
        reference,
    ]);
    let trial = client.start_session(RH_NULL, SE_TRIAL, SESSION_CONTINUE);
    let null_ticket = (ST_VERIFIED, RH_NULL, Vec::new());
    policy_authorize(
        &mut client,
        trial.handle,
        &[],
        reference,
        &name,
        &null_ticket,
    )
    .unwrap();
    assert_eq!(client.policy_digest(trial.handle), authorized_policy);

    let item = sealed_item(&mut client, &authorized_policy, &[]);
    let pcr = client.read_pcr(PCR_SECURE_BOOT);
    let approved = sha256(&[
        &[0; DIGEST_BYTES],
        &CC_POLICY_PCR.to_be_bytes(),
        &pcr_selection(PCR_SECURE_BOOT),
        &sha256(&[&pcr]),
    ]);
    let approval = sha256(&[&approved, reference]);
    let signature = signer
        .sign_pkcs1v15(HashAlgorithm::Sha256, &approval)
        .unwrap();
    let rsassa = |signature: &[u8]| {
        marshal(|writer| {
            writer.u16(ALG_RSASSA);
            writer.u16(super::hash::ALG_SHA256);
            writer.sized(signature);
        })
    };
    let ticket = verify_signature(&mut client, key, &approval, &rsassa(&signature)).unwrap();
    assert_eq!((ticket.0, ticket.1), (ST_VERIFIED, RH_OWNER));
    let mut forged = signature.clone();
    forged[100] ^= 1;
    assert_eq!(
        verify_signature(&mut client, key, &approval, &rsassa(&forged)).err(),
        Some(parameter_error(RC_SIGNATURE, 2))
    );

    let mut session = client.start_session(RH_NULL, SE_POLICY, SESSION_CONTINUE);
    client.policy_pcr(session.handle, PCR_SECURE_BOOT).unwrap();
    let mut tampered = ticket.clone();
    tampered.2[0] ^= 1;
    assert_eq!(
        policy_authorize(
            &mut client,
            session.handle,
            &approved,
            reference,
            &name,
            &tampered
        )
        .err(),
        Some(parameter_error(RC_VALUE, 4))
    );
    assert_eq!(
        policy_authorize(
            &mut client,
            session.handle,
            &approved,
            b"other",
            &name,
            &ticket
        )
        .err(),
        Some(parameter_error(RC_VALUE, 4))
    );
    policy_authorize(
        &mut client,
        session.handle,
        &approved,
        reference,
        &name,
        &ticket,
    )
    .unwrap();
    assert_eq!(
        unseal_with(&mut client, item, &mut session).unwrap(),
        b"secret"
    );

    // After the PCR moves, the approved policy is no longer what the session holds.
    client.extend(PCR_SECURE_BOOT, &[0x43; DIGEST_BYTES]);
    client.policy_pcr(session.handle, PCR_SECURE_BOOT).unwrap();
    assert_eq!(
        policy_authorize(
            &mut client,
            session.handle,
            &approved,
            reference,
            &name,
            &ticket
        )
        .err(),
        Some(parameter_error(RC_VALUE, 1))
    );

    // The same key in the null hierarchy only gets the null ticket, which approves nothing.
    let (null_key, null_name) = load_external(&mut client, &public, RH_NULL).unwrap();
    assert_eq!(null_name, name);
    let ticket = verify_signature(&mut client, null_key, &approval, &rsassa(&signature)).unwrap();
    assert_eq!(ticket, (ST_VERIFIED, RH_NULL, Vec::new()));
}

#[test]
fn an_ecdsa_key_verifies_and_a_public_key_survives_a_context_round_trip() {
    let mut client = Client::new(store());
    let mut private = [0u8; 32];
    private[31] = 0x17;
    private[0] = 0x3c;
    let point = ecc::p256_public_key(&private).unwrap();
    let public = ecc_signing_public(&point);
    let (key, name) = load_external(&mut client, &public, RH_ENDORSEMENT).unwrap();
    let digest = sha256(&[b"approved policy"]);
    let mut nonce = [0u8; 32];
    nonce[31] = 0x99;
    let (r, s) = ecc::p256_ecdsa_sign(&private, &digest, &nonce).unwrap();
    let signature = marshal(|writer| {
        writer.u16(ALG_ECDSA);
        writer.u16(super::hash::ALG_SHA256);
        writer.sized(&r);
        writer.sized(&s);
    });
    let ticket = verify_signature(&mut client, key, &digest, &signature).unwrap();
    assert_eq!((ticket.0, ticket.1), (ST_VERIFIED, RH_ENDORSEMENT));
    assert_eq!(
        verify_signature(&mut client, key, &sha256(&[b"other"]), &signature).err(),
        Some(parameter_error(RC_SIGNATURE, 2))
    );

    // Linux's resource manager saves and reloads it around every command.
    let context = client
        .call(CC_CONTEXT_SAVE, &[key], &mut [], &[], 0)
        .unwrap();
    client.flush(key);
    let reloaded = client
        .call(CC_CONTEXT_LOAD, &[], &mut [], &context.parameters, 1)
        .unwrap()
        .handles[0];
    assert_eq!(client.name(reloaded), name);
    assert_eq!(
        verify_signature(&mut client, reloaded, &digest, &signature).unwrap(),
        ticket
    );
    // A public key cannot be made persistent, nor be anyone's parent.
    let refused = client.call(
        CC_EVICT_CONTROL,
        &[RH_OWNER, reloaded],
        &mut [Auth::Password(&[])],
        &SRK_HANDLE.to_be_bytes(),
        0,
    );
    assert_eq!(refused.err(), Some(handle_error(RC_ATTRIBUTES, 2)));
    // A private part is not taken.
    let parameters = marshal(|writer| {
        writer.sized(&[1, 2, 3]);
        writer.sized(&public);
        writer.u32(RH_NULL);
    });
    assert_eq!(
        client
            .call(CC_LOAD_EXTERNAL, &[], &mut [], &parameters, 1)
            .err(),
        Some(parameter_error(RC_VALUE, 1))
    );
}

#[test]
fn policy_authorize_nv_takes_the_policy_an_index_holds() {
    use super::nv::{NV_AUTHREAD, NV_AUTHWRITE, NV_OWNERREAD, NV_OWNERWRITE};
    let mut client = Client::new(store());
    let attributes = NV_OWNERWRITE | NV_OWNERREAD | NV_AUTHREAD | NV_AUTHWRITE;
    define_nv(&mut client, attributes, &[], 2 + DIGEST_BYTES as u16).unwrap();
    let held = |digest: &[u8]| [&super::hash::ALG_SHA256.to_be_bytes()[..], digest].concat();
    nv_write(
        &mut client,
        RH_OWNER,
        &[],
        &held(&hex(AUTH_VALUE_POLICY)),
        0,
    )
    .unwrap();
    let index_name = client.name(NV_INDEX);
    let policy = sha256(&[
        &[0; DIGEST_BYTES],
        &CC_POLICY_AUTHORIZE_NV.to_be_bytes(),
        &index_name,
    ]);
    let trial = client.start_session(RH_NULL, SE_TRIAL, SESSION_CONTINUE);
    client
        .call(
            CC_POLICY_AUTHORIZE_NV,
            &[RH_OWNER, NV_INDEX, trial.handle],
            &mut [Auth::Password(&[])],
            &[],
            0,
        )
        .unwrap();
    assert_eq!(client.policy_digest(trial.handle), policy);

    let item = sealed_item(&mut client, &policy, b"pin");
    let mut session = client.start_session(RH_NULL, SE_POLICY, SESSION_CONTINUE);
    policy_auth_value(&mut client, session.handle);
    let authorize_nv = |client: &mut Client, session: u32| {
        client.call(
            CC_POLICY_AUTHORIZE_NV,
            &[RH_OWNER, NV_INDEX, session],
            &mut [Auth::Password(&[])],
            &[],
            0,
        )
    };
    authorize_nv(&mut client, session.handle).unwrap();
    session.entity_auth = b"pin".to_vec();
    assert_eq!(
        unseal_with(&mut client, item, &mut session).unwrap(),
        b"secret"
    );

    // Whoever writes the index changes what is approved; the name stays the same once written.
    nv_write(
        &mut client,
        RH_OWNER,
        &[],
        &held(&hex(UNSEAL_ONLY_POLICY)),
        0,
    )
    .unwrap();
    assert_eq!(client.name(NV_INDEX), index_name);
    policy_auth_value(&mut client, session.handle);
    assert_eq!(
        authorize_nv(&mut client, session.handle).err(),
        Some(RC_VALUE)
    );
    client
        .call(CC_POLICY_RESTART, &[session.handle], &mut [], &[], 0)
        .unwrap();
    policy_command_code(&mut client, session.handle, CC_UNSEAL).unwrap();
    authorize_nv(&mut client, session.handle).unwrap();
    session.entity_auth = Vec::new();
    assert_eq!(
        unseal_with(&mut client, item, &mut session).unwrap(),
        b"secret"
    );
}
