//! `TPM2_CreateLoaded` and `TPM2_ObjectChangeAuth`, through the test TSS in `key_tests.rs`.
use super::key_tests::*;
use super::spec::*;
use super::wire::{Reader, marshal};

/// What `TPM2_CreateLoaded` answers: the handle, `outPrivate`, `outPublic` and the name.
type Created = (u32, Vec<u8>, Vec<u8>, Vec<u8>);

fn create_loaded(
    client: &mut Client,
    parent: u32,
    parent_auth: &[u8],
    auth: &[u8],
    data: &[u8],
    template: &[u8],
) -> Result<Created, u32> {
    let parameters = marshal(|writer| {
        writer.sized_with(|writer| {
            writer.sized(auth);
            writer.sized(data);
        });
        writer.sized(template);
    });
    let reply = client.call(
        CC_CREATE_LOADED,
        &[parent],
        &mut [Auth::Password(parent_auth)],
        &parameters,
        1,
    )?;
    let mut reader = Reader::new(&reply.parameters);
    let private = reader.sized().unwrap().to_vec();
    let public = reader.sized().unwrap().to_vec();
    let name = reader.sized().unwrap().to_vec();
    assert_eq!(reader.remaining(), 0);
    Ok((reply.handles[0], private, public, name))
}

fn unseal(client: &mut Client, handle: u32, password: &[u8]) -> Result<Vec<u8>, u32> {
    unsealed(client.call(
        CC_UNSEAL,
        &[handle],
        &mut [Auth::Password(password)],
        &[],
        0,
    ))
}

#[test]
fn create_loaded_makes_primaries_and_loaded_children() {
    let mut client = Client::new(store());
    let (primary, _) = client.create_primary(RH_OWNER, &ecc_storage_template());
    let (again, private, _, name) = create_loaded(
        &mut client,
        RH_OWNER,
        &[],
        &[],
        &[],
        &ecc_storage_template(),
    )
    .unwrap();
    // The same template under the same seed is the same key, and a primary has no private area.
    assert!(private.is_empty());
    assert_eq!(name, client.name(primary));
    assert_ne!(again, primary);

    let template = sealed_template(SEALED_ATTRIBUTES | OBJECT_USER_WITH_AUTH, &[]);
    let (item, private, public, name) =
        create_loaded(&mut client, primary, &[], b"pw", b"payload", &template).unwrap();
    assert_eq!(client.name(item), name);
    assert_eq!(unseal(&mut client, item, b"pw").unwrap(), b"payload");
    // What came back loads again under the same parent.
    let reloaded = load(&mut client, primary, &private, &public).unwrap();
    assert_eq!(client.name(reloaded), name);
    // A sealed object is no parent.
    assert_eq!(
        create_loaded(&mut client, item, b"pw", &[], b"x", &template).err(),
        Some(handle_error(RC_TYPE, 1))
    );
}

fn object_change_auth(
    client: &mut Client,
    object: u32,
    parent: u32,
    auth: Auth,
    new_auth: &[u8],
) -> Result<Vec<u8>, u32> {
    let reply = client.call(
        CC_OBJECT_CHANGE_AUTH,
        &[object, parent],
        &mut [auth],
        &marshal(|writer| writer.sized(new_auth)),
        0,
    )?;
    Ok(Reader::new(&reply.parameters).sized().unwrap().to_vec())
}

#[test]
fn object_change_auth_gives_a_private_area_with_the_new_value() {
    let mut client = Client::new(store());
    let (parent, _) = client.create_primary(RH_OWNER, &ecc_storage_template());
    let template = sealed_template(SEALED_ATTRIBUTES | OBJECT_USER_WITH_AUTH, &[]);
    let (private, public) = seal(&mut client, parent, b"old", b"data", &template);
    let item = load(&mut client, parent, &private, &public).unwrap();
    assert_eq!(
        object_change_auth(&mut client, item, parent, Auth::Password(b"bad"), b"new").err(),
        Some(session_error(RC_AUTH_FAIL, 1))
    );
    let changed =
        object_change_auth(&mut client, item, parent, Auth::Password(b"old"), b"new").unwrap();
    let renewed = load(&mut client, parent, &changed, &public).unwrap();
    assert_eq!(unseal(&mut client, renewed, b"new").unwrap(), b"data");
    assert!(unseal(&mut client, renewed, b"old").is_err());
    // The loaded object is unchanged.
    assert_eq!(unseal(&mut client, item, b"old").unwrap(), b"data");

    // Another parent is not the object's parent.
    let (other, _) = client.create_primary(RH_ENDORSEMENT, &ecc_storage_template());
    assert_eq!(
        object_change_auth(&mut client, item, other, Auth::Password(b"old"), b"x").err(),
        Some(handle_error(RC_TYPE, 2))
    );
}

#[test]
fn object_change_auth_with_admin_with_policy_needs_a_policy_naming_the_command() {
    let mut client = Client::new(store());
    let command_only = sha256(&[
        &[0; DIGEST_BYTES],
        &CC_POLICY_COMMAND_CODE.to_be_bytes(),
        &CC_OBJECT_CHANGE_AUTH.to_be_bytes(),
    ]);
    let admin_policy = sha256(&[&command_only, &CC_POLICY_AUTH_VALUE.to_be_bytes()]);
    let (parent, _) = client.create_primary(RH_OWNER, &ecc_storage_template());
    let attributes = SEALED_ATTRIBUTES | OBJECT_USER_WITH_AUTH | OBJECT_ADMIN_WITH_POLICY;
    let template = sealed_template(attributes, &admin_policy);
    let (private, public) = seal(&mut client, parent, b"old", b"data", &template);
    let item = load(&mut client, parent, &private, &public).unwrap();
    // The user role still takes the password; the ADMIN role does not.
    assert_eq!(unseal(&mut client, item, b"old").unwrap(), b"data");
    assert_eq!(
        object_change_auth(&mut client, item, parent, Auth::Password(b"old"), b"new").err(),
        Some(session_error(RC_AUTH_UNAVAILABLE, 1))
    );

    let mut session = client.start_session(RH_NULL, SE_POLICY, SESSION_CONTINUE);
    client
        .call(
            CC_POLICY_COMMAND_CODE,
            &[session.handle],
            &mut [],
            &CC_OBJECT_CHANGE_AUTH.to_be_bytes(),
            0,
        )
        .unwrap();
    client
        .call(CC_POLICY_AUTH_VALUE, &[session.handle], &mut [], &[], 0)
        .unwrap();
    assert_eq!(client.policy_digest(session.handle), admin_policy);
    session.entity_auth = b"old".to_vec();
    let changed = object_change_auth(
        &mut client,
        item,
        parent,
        Auth::Session(&mut session),
        b"new",
    )
    .unwrap();
    let renewed = load(&mut client, parent, &changed, &public).unwrap();
    assert_eq!(unseal(&mut client, renewed, b"new").unwrap(), b"data");
}
