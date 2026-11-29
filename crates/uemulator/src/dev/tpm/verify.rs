//! Public keys from outside and the signatures they check (Part 3, "TPM2_LoadExternal" and
//! "TPM2_VerifySignature"): what `TPM2_PolicyAuthorize` needs, since its approval is a ticket
//! `TPM2_VerifySignature` makes. systemd's signed PCR policies load the signer's key with
//! `TPM2_LoadExternal` in the owner hierarchy, verify the signature over the approved policy and
//! hand the ticket to `TPM2_PolicyAuthorize`.
//!
//! Only public keys load: a private part is refused. Signatures are RSASSA-PKCS1-v1_5 (RSA of
//! 1024 to 4096 bits) and ECDSA on P-256; RSA-PSS is refused as an unknown scheme.
#[cfg(freestanding)]
use crate::prelude::*;

use super::engine::{Response, Tpm, end_of};
use super::hash;
use super::object::{Object, Parameters, Public, Sensitive, Unique};
use super::spec::*;
use super::wire::{Reader, Writer};
use uemulator_crypto::ecc;
use uemulator_crypto::rsa::RsaPublicKey;

/// The RSA sizes a public key may have: verifying needs only the public operation, which the
/// crypto crate does for any of them.
const EXTERNAL_RSA_KEY_BITS: [u16; 4] = [1024, 2048, 3072, 4096];
const DEFAULT_RSA_EXPONENT: u32 = 65537;
const P256_BYTES: usize = ecc::P256_COORDINATE_BYTES;

/// The checks `TPM2_LoadExternal` makes of a public area with no private part: a key this TPM
/// can use (RSA or P-256), a scheme it knows, attributes that make sense together.
fn check_external_public(public: &Public, number: u32) -> Result<(), u32> {
    let error = |code| parameter_error(code, number);
    if public.attributes & !OBJECT_DEFINED_BITS != 0 {
        return Err(error(RC_RESERVED_BITS));
    }
    let digest_bytes = hash::digest_len(public.name_alg).ok_or(error(RC_HASH))?;
    if !public.auth_policy.is_empty() && public.auth_policy.len() != digest_bytes {
        return Err(error(RC_SIZE));
    }
    let restricted = public.has(OBJECT_RESTRICTED);
    let (sign, decrypt) = (public.has(OBJECT_SIGN), public.has(OBJECT_DECRYPT));
    if restricted && sign == decrypt {
        return Err(error(RC_ATTRIBUTES));
    }
    let symmetric = public.parameters.symmetric();
    let storage = restricted && decrypt;
    if (storage && !symmetric.is_aes_cfb()) || (!storage && symmetric.algorithm != hash::ALG_NULL) {
        return Err(error(RC_SYMMETRIC));
    }
    let hashed = |scheme_hash: u16| hash::digest_len(scheme_hash).is_some();
    match (&public.parameters, &public.unique) {
        (
            Parameters::Rsa {
                scheme,
                key_bits,
                exponent,
                ..
            },
            Unique::Rsa(modulus),
        ) => {
            if !EXTERNAL_RSA_KEY_BITS.contains(key_bits) || modulus.len() * 8 != *key_bits as usize
            {
                return Err(error(RC_KEY_SIZE));
            }
            let valid_scheme = match scheme.scheme {
                hash::ALG_NULL | ALG_RSAES => true,
                ALG_RSASSA => sign && hashed(scheme.hash),
                ALG_OAEP => decrypt && hashed(scheme.hash),
                _ => false,
            };
            if !valid_scheme {
                return Err(error(RC_SCHEME));
            }
            rsa_key(modulus, *exponent).ok_or(error(RC_KEY))?;
        }
        (
            Parameters::Ecc {
                scheme, curve, kdf, ..
            },
            Unique::Ecc { .. },
        ) => {
            if *curve != ECC_NIST_P256 {
                return Err(error(RC_CURVE));
            }
            let valid_scheme = match scheme.scheme {
                hash::ALG_NULL => true,
                ALG_ECDSA => sign && hashed(scheme.hash),
                ALG_ECDH => decrypt && hashed(scheme.hash),
                _ => false,
            };
            if !valid_scheme || kdf.scheme != hash::ALG_NULL {
                return Err(error(RC_SCHEME));
            }
            let point = public.ecc_point().ok_or(error(RC_ECC_POINT))?;
            if !ecc::p256_is_on_curve(&point) {
                return Err(error(RC_ECC_POINT));
            }
        }
        _ => return Err(error(RC_TYPE)),
    }
    Ok(())
}

fn rsa_key(modulus: &[u8], exponent: u32) -> Option<RsaPublicKey> {
    let exponent = if exponent == 0 {
        DEFAULT_RSA_EXPONENT
    } else {
        exponent
    };
    RsaPublicKey::new(modulus, &exponent.to_be_bytes()).ok()
}

/// A `TPMT_SIGNATURE` of the kinds this TPM can check.
enum Signature<'a> {
    Rsassa { hash: u16, signature: &'a [u8] },
    Ecdsa { hash: u16, r: &'a [u8], s: &'a [u8] },
}

fn read_signature<'a>(parameters: &mut Reader<'a>, number: u32) -> Result<Signature<'a>, u32> {
    let algorithm = parameters.u16()?;
    Ok(match algorithm {
        ALG_RSASSA => Signature::Rsassa {
            hash: parameters.u16()?,
            signature: parameters.sized()?,
        },
        ALG_ECDSA => Signature::Ecdsa {
            hash: parameters.u16()?,
            r: parameters.sized()?,
            s: parameters.sized()?,
        },
        _ => return Err(parameter_error(RC_SCHEME, number)),
    })
}

/// A P-256 scalar given without its leading zeros.
fn scalar(bytes: &[u8]) -> Option<[u8; P256_BYTES]> {
    if bytes.len() > P256_BYTES {
        return None;
    }
    let mut padded = [0u8; P256_BYTES];
    padded[P256_BYTES - bytes.len()..].copy_from_slice(bytes);
    Some(padded)
}

impl Tpm {
    /// `TPMT_TK_VERIFIED.digest`: `HMAC(proof, TPM_ST_VERIFIED || digest || keyName)` under the
    /// context hash, so only this TPM, and only while the hierarchy's proof stands, makes one
    /// that `TPM2_PolicyAuthorize` accepts.
    pub(super) fn verified_ticket(
        &self,
        hierarchy: u32,
        digest: &[u8],
        key_name: &[u8],
    ) -> Vec<u8> {
        hash::hmac(
            hash::ALG_SHA256,
            self.proof(hierarchy),
            &[&ST_VERIFIED.to_be_bytes(), digest, key_name],
        )
        .unwrap_or_default()
    }

    pub(super) fn load_external(&mut self, parameters: &mut Reader) -> Result<Response, u32> {
        let private = parameters.sized()?;
        let public = Public::read_sized(parameters, 2)?;
        let hierarchy = parameters.u32()?;
        end_of(parameters)?;
        if !private.is_empty() {
            return Err(parameter_error(RC_VALUE, 1));
        }
        if !matches!(hierarchy, RH_OWNER | RH_ENDORSEMENT | RH_PLATFORM | RH_NULL) {
            return Err(parameter_error(RC_VALUE, 3));
        }
        check_external_public(&public, 2)?;
        self.check_transient_room()?;
        let handle = self.allocate_transient();
        let object = Object::new(
            handle,
            hierarchy,
            public,
            Sensitive::public_only(),
            &hierarchy.to_be_bytes(),
        );
        let mut writer = Writer::new();
        writer.sized(&object.name);
        self.objects.push(object);
        Ok(Response {
            handles: vec![handle],
            parameters: writer,
        })
    }

    pub(super) fn verify_signature(
        &mut self,
        handle: u32,
        parameters: &mut Reader,
    ) -> Result<Response, u32> {
        let digest = parameters.sized()?;
        let signature = read_signature(parameters, 2)?;
        end_of(parameters)?;
        let object = self.object(handle).ok_or(handle_error(RC_HANDLE, 1))?;
        let public = &object.public;
        if !public.has(OBJECT_SIGN) {
            return Err(handle_error(RC_ATTRIBUTES, 1));
        }
        if digest.len() > hash::MAX_DIGEST_BYTES {
            return Err(parameter_error(RC_SIZE, 1));
        }
        let key_scheme = match &public.parameters {
            Parameters::Rsa { scheme, .. } | Parameters::Ecc { scheme, .. } => *scheme,
            _ => return Err(handle_error(RC_TYPE, 1)),
        };
        let (algorithm, signature_hash) = match &signature {
            Signature::Rsassa { hash, .. } => (ALG_RSASSA, *hash),
            Signature::Ecdsa { hash, .. } => (ALG_ECDSA, *hash),
        };
        let scheme_error = parameter_error(RC_SCHEME, 2);
        if key_scheme.scheme != hash::ALG_NULL
            && (key_scheme.scheme != algorithm || key_scheme.hash != signature_hash)
        {
            return Err(scheme_error);
        }
        let bad = parameter_error(RC_SIGNATURE, 2);
        let valid = match (&signature, &public.unique, &public.parameters) {
            (
                Signature::Rsassa { hash, signature },
                Unique::Rsa(modulus),
                Parameters::Rsa { exponent, .. },
            ) => {
                let algorithm = hash::hash_algorithm(*hash).ok_or(scheme_error)?;
                let key = rsa_key(modulus, *exponent).ok_or(bad)?;
                key.verify_pkcs1v15(algorithm, digest, signature).is_ok()
            }
            (Signature::Ecdsa { hash, r, s }, Unique::Ecc { .. }, _) => {
                hash::digest_len(*hash).ok_or(scheme_error)?;
                let point = public.ecc_point().ok_or(bad)?;
                let (r, s) = (scalar(r).ok_or(bad)?, scalar(s).ok_or(bad)?);
                ecc::p256_ecdsa_verify(&point, digest, &r, &s)
            }
            _ => return Err(scheme_error),
        };
        if !valid {
            return Err(bad);
        }
        // A key in the null hierarchy gets the null ticket (the reference implementation's
        // `TPM2_VerifySignature`): it proves nothing past the next TPM Reset.
        let hierarchy = object.hierarchy;
        let ticket = if hierarchy == RH_NULL {
            Vec::new()
        } else {
            self.verified_ticket(hierarchy, digest, &object.name)
        };
        let mut writer = Writer::new();
        writer.u16(ST_VERIFIED);
        writer.u32(hierarchy);
        writer.sized(&ticket);
        Ok(Response::with(writer))
    }
}
