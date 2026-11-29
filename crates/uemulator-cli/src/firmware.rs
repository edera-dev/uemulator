//! The UEFI firmware image `build.rs` compiled from `crates/uemulator-firmware`, and the
//! variables the CLI seeds into a machine's nvram so it boots something specific.

use uemulator::{KeyValueError, KeyValueStore};

/// The flat image `MachineConfig::uefi_firmware` takes.
pub const IMAGE: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/uemulator-firmware.bin"));

/// `8be4df61-93ca-11d2-aa0d-00e098032b8c`, the vendor of the variables the boot manager reads.
const GLOBAL_VARIABLE_GUID: &str = "8be4df61-93ca-11d2-aa0d-00e098032b8c";
const ATTRIBUTES_NV_BS_RT: u32 = 0x07;
const LOAD_OPTION_ACTIVE: u32 = 1;
const DESCRIPTION: &str = "uemulator";
const MEDIA_DEVICE_PATH: u8 = 4;
const FILE_PATH_SUBTYPE: u8 = 4;
const END_DEVICE_PATH: [u8; 4] = [0x7f, 0xff, 4, 0];
const NODE_HEADER_BYTES: usize = 4;
/// `EFI_OS_INDICATIONS_BOOT_TO_FW_UI`: the firmware opens its boot menu on the next start and
/// clears the bit.
const OS_INDICATIONS_BOOT_TO_FW_UI: u64 = 1 << 0;

/// The firmware's key for a variable (`var/<guid>/<name>`, `docs/plans/19-uefi-firmware.md`).
fn variable_key(name: &str) -> Vec<u8> {
    format!("var/{GLOBAL_VARIABLE_GUID}/{name}").into_bytes()
}

fn variable_value(data: &[u8]) -> Vec<u8> {
    let mut value = ATTRIBUTES_NV_BS_RT.to_le_bytes().to_vec();
    value.extend_from_slice(data);
    value
}

fn utf16_nul(text: &str) -> Vec<u8> {
    text.encode_utf16()
        .chain(std::iter::once(0))
        .flat_map(|unit| unit.to_le_bytes())
        .collect()
}

/// An `EFI_LOAD_OPTION` that runs `loader` (a path on the first file system that has it, such as
/// `\EFI\BOOT\BOOTX64.EFI`) with `options` as its load options.
pub fn load_option(loader: &str, options: &str) -> Vec<u8> {
    let name = utf16_nul(loader);
    let mut path = vec![MEDIA_DEVICE_PATH, FILE_PATH_SUBTYPE];
    path.extend_from_slice(&((NODE_HEADER_BYTES + name.len()) as u16).to_le_bytes());
    path.extend_from_slice(&name);
    path.extend_from_slice(&END_DEVICE_PATH);
    let mut option = LOAD_OPTION_ACTIVE.to_le_bytes().to_vec();
    option.extend_from_slice(&(path.len() as u16).to_le_bytes());
    option.extend_from_slice(&utf16_nul(DESCRIPTION));
    option.extend_from_slice(&path);
    if !options.is_empty() {
        option.extend_from_slice(&utf16_nul(options));
    }
    option
}

/// Makes `Boot0000` run `loader` with `options` and puts it first in `BootOrder`, keeping the
/// other entries.
pub fn set_boot_entry(
    store: &mut dyn KeyValueStore,
    loader: &str,
    options: &str,
) -> Result<(), KeyValueError> {
    store.set(
        &variable_key("Boot0000"),
        &variable_value(&load_option(loader, options)),
    )?;
    let order_key = variable_key("BootOrder");
    let mut order = vec![0u8, 0];
    if let Some(existing) = store.get(&order_key) {
        for pair in existing.get(4..).unwrap_or(&[]).as_chunks::<2>().0 {
            if *pair != [0, 0] {
                order.extend_from_slice(pair);
            }
        }
    }
    store.set(&order_key, &variable_value(&order))
}

/// Data of a variable as stored: the value after its attributes.
fn variable_data(store: &mut dyn KeyValueStore, name: &str) -> Option<Vec<u8>> {
    store
        .get(&variable_key(name))
        .and_then(|value| value.get(4..).map(<[u8]>::to_vec))
}

/// `d719b2cb-3d3a-4596-a3bc-dad00e67656f`, `EFI_IMAGE_SECURITY_DATABASE_GUID`: the vendor of db,
/// dbx, dbt and dbr.
const IMAGE_SECURITY_DATABASE_GUID: &str = "d719b2cb-3d3a-4596-a3bc-dad00e67656f";
/// The variables Secure Boot's keys live in, with their vendors.
const SECURE_BOOT_VARIABLES: [(&str, &str); 6] = [
    (GLOBAL_VARIABLE_GUID, "PK"),
    (GLOBAL_VARIABLE_GUID, "KEK"),
    (IMAGE_SECURITY_DATABASE_GUID, "db"),
    (IMAGE_SECURITY_DATABASE_GUID, "dbx"),
    (IMAGE_SECURITY_DATABASE_GUID, "dbt"),
    (IMAGE_SECURITY_DATABASE_GUID, "dbr"),
];
// The firmware's own keys in the store (`crates/uemulator-firmware/src/variable_store.rs`,
// whose `the_keys_the_host_writes_are_these` pins the same bytes). Nothing shares code with
// the firmware, so a typo here makes a reset silently do nothing: the tests below boot the
// real firmware over a store prepared by these functions.
/// A secure variable's last write time, beside it.
const TIMESTAMP_PREFIX: &str = "vartime/";
/// Set once the guest changed a key; `VendorKeys` reads 0 while it is there.
const KEYS_CHANGED_KEY: &[u8] = b"secure-boot/keys-changed";
/// Set once the firmware enrolled its defaults; while it is there a missing PK is setup mode.
const ENROLLED_KEY: &[u8] = b"secure-boot/enrolled";
/// `secure-boot/default/<name>`: signature lists the firmware enrolls in place of its built-in
/// ones the next time it enrolls.
const STAGED_PREFIX: &str = "secure-boot/default/";

/// `EFI_CERT_X509_GUID`, the type of a signature list of DER certificates.
const CERT_X509_GUID: &str = "a5c059a1-94e4-4aa7-87b5-ab155c2bf072";
/// `SignatureOwner` of the certificates the CLI enrolls: the same made-up GUID as the firmware's
/// own PK.
const UEMULATOR_OWNER_GUID: &str = "f4157d1f-df64-482e-a25d-10b2385fb735";
const GUID_BYTES: usize = 16;
/// `EFI_SIGNATURE_LIST`'s header: type, list size, header size, signature size.
const SIGNATURE_LIST_HEADER_BYTES: usize = GUID_BYTES + 12;
/// `EFI_VARIABLE_AUTHENTICATION_2`: an `EFI_TIME`, then `WIN_CERTIFICATE_UEFI_GUID` whose
/// `wCertificateType` (at this offset in the file) is `WIN_CERT_TYPE_EFI_GUID`.
const AUTHENTICATION_CERTIFICATE_TYPE_OFFSET: usize = 16 + 6;
const WIN_CERT_TYPE_EFI_GUID: u16 = 0x0ef1;
const DER_SEQUENCE: u8 = 0x30;

/// A GUID's bytes as UEFI stores them: the first three fields little-endian.
fn guid_bytes(text: &str) -> [u8; GUID_BYTES] {
    let hex: Vec<u8> = text
        .split('-')
        .flat_map(|group| {
            (0..group.len())
                .step_by(2)
                .map(move |at| u8::from_str_radix(&group[at..at + 2], 16).unwrap())
        })
        .collect();
    let mut bytes = [0u8; GUID_BYTES];
    bytes.copy_from_slice(&hex);
    bytes[..4].reverse();
    bytes[4..6].reverse();
    bytes[6..8].reverse();
    bytes
}

fn vendor_key(prefix: &str, guid: &str, name: &str) -> Vec<u8> {
    format!("{prefix}{guid}/{name}").into_bytes()
}

fn staged_key(name: &str) -> Vec<u8> {
    format!("{STAGED_PREFIX}{name}").into_bytes()
}

/// One signature list per certificate, as the firmware's defaults are laid out.
fn x509_lists(certificates: &[Vec<u8>]) -> Vec<u8> {
    let mut out = Vec::new();
    for certificate in certificates {
        let signature_size = GUID_BYTES + certificate.len();
        out.extend_from_slice(&guid_bytes(CERT_X509_GUID));
        out.extend_from_slice(
            &((SIGNATURE_LIST_HEADER_BYTES + signature_size) as u32).to_le_bytes(),
        );
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&(signature_size as u32).to_le_bytes());
        out.extend_from_slice(&guid_bytes(UEMULATOR_OWNER_GUID));
        out.extend_from_slice(certificate);
    }
    out
}

/// The (type, data) of every signature in `lists`, or `None` if they are not well-formed
/// `EFI_SIGNATURE_LIST`s.
fn signatures(lists: &[u8]) -> Option<Vec<([u8; GUID_BYTES], &[u8])>> {
    let u32_at = |bytes: &[u8], at: usize| -> Option<usize> {
        Some(u32::from_le_bytes(bytes.get(at..at + 4)?.try_into().ok()?) as usize)
    };
    let mut found = Vec::new();
    let mut rest = lists;
    while !rest.is_empty() {
        let kind: [u8; GUID_BYTES] = rest.get(..GUID_BYTES)?.try_into().ok()?;
        let list_size = u32_at(rest, GUID_BYTES)?;
        let header_size = u32_at(rest, GUID_BYTES + 4)?;
        let signature_size = u32_at(rest, GUID_BYTES + 8)?;
        let list = rest.get(..list_size)?;
        let body = list.get(SIGNATURE_LIST_HEADER_BYTES.checked_add(header_size)?..)?;
        if signature_size <= GUID_BYTES || body.is_empty() || body.len() % signature_size != 0 {
            return None;
        }
        found.extend(
            body.chunks(signature_size)
                .map(|signature| (kind, &signature[GUID_BYTES..])),
        );
        rest = &rest[list_size..];
    }
    Some(found)
}

/// Whether `bytes` is exactly one DER element (a certificate is one SEQUENCE).
fn is_der_element(bytes: &[u8]) -> bool {
    const LONG_FORM: u8 = 0x80;
    let Some(&first_length) = bytes.get(1) else {
        return false;
    };
    let (length, header) = if first_length & LONG_FORM == 0 {
        (first_length as usize, 2)
    } else {
        let count = (first_length & !LONG_FORM) as usize;
        if count == 0 || count > 4 {
            return false;
        }
        let Some(digits) = bytes.get(2..2 + count) else {
            return false;
        };
        let length = digits
            .iter()
            .fold(0usize, |length, digit| length << 8 | *digit as usize);
        (length, 2 + count)
    };
    bytes[0] == DER_SEQUENCE && header + length == bytes.len()
}

/// The DER certificates in a PEM file's `CERTIFICATE` blocks.
fn pem_certificates(text: &str) -> Result<Vec<Vec<u8>>, String> {
    use base64::Engine;
    const BEGIN: &str = "-----BEGIN CERTIFICATE-----";
    const END: &str = "-----END CERTIFICATE-----";
    let mut certificates = Vec::new();
    let mut rest = text;
    while let Some(start) = rest.find(BEGIN) {
        let body = &rest[start + BEGIN.len()..];
        let end = body
            .find(END)
            .ok_or("a CERTIFICATE block has no END line")?;
        let encoded: String = body[..end].split_whitespace().collect();
        let der = base64::engine::general_purpose::STANDARD
            .decode(encoded)
            .map_err(|e| format!("a CERTIFICATE block is not base64: {e}"))?;
        if !is_der_element(&der) {
            return Err("a CERTIFICATE block is not a DER certificate".into());
        }
        certificates.push(der);
        rest = &body[end + END.len()..];
    }
    Ok(certificates)
}

/// The signature lists a key file stands for: an X.509 certificate (DER, or PEM with one or more
/// `CERTIFICATE` blocks) becomes one list per certificate; an `EFI_SIGNATURE_LIST` file (`.esl`,
/// as `cert-to-efi-sig-list` or `sbctl` make them) is taken as it is.
pub fn signature_lists(file: &[u8]) -> Result<Vec<u8>, String> {
    if let Ok(text) = std::str::from_utf8(file)
        && text.contains("-----BEGIN")
    {
        let certificates = pem_certificates(text)?;
        if certificates.is_empty() {
            return Err("a PEM file without a CERTIFICATE block (a private key?)".into());
        }
        return Ok(x509_lists(&certificates));
    }
    if file.first() == Some(&DER_SEQUENCE) && is_der_element(file) {
        return Ok(x509_lists(&[file.to_vec()]));
    }
    if signatures(file).is_some() {
        return Ok(file.to_vec());
    }
    let certificate_type = file
        .get(AUTHENTICATION_CERTIFICATE_TYPE_OFFSET..AUTHENTICATION_CERTIFICATE_TYPE_OFFSET + 2)
        .map(|bytes| u16::from_le_bytes([bytes[0], bytes[1]]));
    if certificate_type == Some(WIN_CERT_TYPE_EFI_GUID) {
        return Err(
            "this is a signed variable update (.auth), which the guest applies itself \
                    (sbctl, efi-updatevar); give the certificate (DER or PEM) or its signature \
                    list (.esl)"
                .into(),
        );
    }
    Err("neither an X.509 certificate (DER or PEM) nor an EFI signature list".into())
}

/// A PK is one X.509 certificate (UEFI 2.9 32.3.1), as the firmware checks.
fn check_platform_key(lists: &[u8]) -> Result<(), String> {
    match signatures(lists).as_deref() {
        Some([(kind, data)]) if *kind == guid_bytes(CERT_X509_GUID) && is_der_element(data) => {
            Ok(())
        }
        _ => Err("a PK is exactly one X.509 certificate".into()),
    }
}

/// Keys to enroll in place of the firmware's built-in ones, as signature lists. `None` leaves
/// the built-in one.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct CustomKeys {
    pub pk: Option<Vec<u8>>,
    pub kek: Option<Vec<u8>>,
    pub db: Option<Vec<u8>>,
    pub dbx: Option<Vec<u8>>,
}

impl CustomKeys {
    /// Reads each file (`signature_lists`); several files for one variable are concatenated.
    pub fn read(
        pk: Option<&std::path::Path>,
        kek: &[std::path::PathBuf],
        db: &[std::path::PathBuf],
        dbx: &[std::path::PathBuf],
    ) -> Result<Self, String> {
        let read_one = |path: &std::path::Path| -> Result<Vec<u8>, String> {
            let bytes = std::fs::read(path).map_err(|e| format!("read {}: {e}", path.display()))?;
            signature_lists(&bytes).map_err(|e| format!("{}: {e}", path.display()))
        };
        let read_all = |paths: &[std::path::PathBuf]| -> Result<Option<Vec<u8>>, String> {
            if paths.is_empty() {
                return Ok(None);
            }
            let mut lists = Vec::new();
            for path in paths {
                lists.extend(read_one(path)?);
            }
            Ok(Some(lists))
        };
        let pk = match pk {
            Some(path) => {
                let lists = read_one(path)?;
                check_platform_key(&lists).map_err(|e| format!("{}: {e}", path.display()))?;
                Some(lists)
            }
            None => None,
        };
        Ok(Self {
            pk,
            kek: read_all(kek)?,
            db: read_all(db)?,
            dbx: read_all(dbx)?,
        })
    }
}

/// A change to the Secure Boot keys in a machine's nvram (`docs/plans/26-tpm-secure-boot.md`).
/// Each removes the enrolled keys first: PK, KEK, db, dbx, dbt and dbr, their timestamps and
/// the guest's changes to them. Nothing else in the store is touched (the TPM's `tpm/` state,
/// boot entries, shim's MOK variables).
#[derive(Clone, Debug, PartialEq)]
pub enum SecureBootChange {
    /// The next boot with Secure Boot enrolls the built-in keys, as on a new machine.
    Reset,
    /// No keys, and none enrolled at the next boot: the guest enrolls its own.
    SetupMode,
    /// The next boot with Secure Boot enrolls these, and the built-in keys for the rest.
    Custom(CustomKeys),
}

impl SecureBootChange {
    /// What the next boot does, for the command to say.
    pub fn describe(&self) -> &'static str {
        match self {
            SecureBootChange::Reset => {
                "secure boot keys removed; the next boot with --secure-boot enrolls the built-in ones"
            }
            SecureBootChange::SetupMode => {
                "secure boot keys removed; the machine stays in setup mode until the guest \
                 enrolls a PK (sbctl enroll-keys)"
            }
            SecureBootChange::Custom(_) => {
                "secure boot keys replaced; the next boot with --secure-boot enrolls the given \
                 ones, and the built-in ones for the rest"
            }
        }
    }

    pub fn apply(&self, store: &mut dyn KeyValueStore) -> Result<(), KeyValueError> {
        for (guid, name) in SECURE_BOOT_VARIABLES {
            store.delete(&vendor_key("var/", guid, name))?;
            store.delete(&vendor_key(TIMESTAMP_PREFIX, guid, name))?;
        }
        store.delete(KEYS_CHANGED_KEY)?;
        store.delete(ENROLLED_KEY)?;
        for name in ["PK", "KEK", "db", "dbx"] {
            store.delete(&staged_key(name))?;
        }
        match self {
            SecureBootChange::Reset => Ok(()),
            SecureBootChange::SetupMode => store.set(ENROLLED_KEY, &[1]),
            SecureBootChange::Custom(keys) => {
                for (name, lists) in [
                    ("PK", &keys.pk),
                    ("KEK", &keys.kek),
                    ("db", &keys.db),
                    ("dbx", &keys.dbx),
                ] {
                    if let Some(lists) = lists {
                        store.set(&staged_key(name), lists)?;
                    }
                }
                Ok(())
            }
        }
    }
}

/// What to write into a machine's nvram before it boots through the UEFI firmware.
#[derive(Default)]
pub struct NvramSetup<'a> {
    /// A loader path and its load options for `Boot0000`, first in `BootOrder`.
    pub boot_entry: Option<(&'a str, &'a str)>,
    /// Open the boot menu once, through `OsIndications`, as `systemctl reboot --firmware-setup`
    /// does from inside the guest.
    pub boot_menu: bool,
    /// The `Timeout` variable: seconds the firmware counts down before the default boot.
    pub boot_timeout: Option<u16>,
    /// A change to the Secure Boot keys, before anything else.
    pub secure_boot: Option<SecureBootChange>,
}

impl NvramSetup<'_> {
    pub fn apply(&self, store: &mut dyn KeyValueStore) -> Result<(), KeyValueError> {
        if let Some(change) = &self.secure_boot {
            change.apply(store)?;
        }
        if let Some((loader, options)) = self.boot_entry {
            set_boot_entry(store, loader, options)?;
        }
        if self.boot_menu {
            let indications = variable_data(store, "OsIndications")
                .and_then(|data| Some(u64::from_le_bytes(data.get(..8)?.try_into().ok()?)))
                .unwrap_or(0);
            store.set(
                &variable_key("OsIndications"),
                &variable_value(&(indications | OS_INDICATIONS_BOOT_TO_FW_UI).to_le_bytes()),
            )?;
        }
        if let Some(seconds) = self.boot_timeout {
            store.set(
                &variable_key("Timeout"),
                &variable_value(&seconds.to_le_bytes()),
            )?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use uemulator::MemoryKeyValueStore;

    #[test]
    fn the_image_has_the_header_the_library_checks() {
        assert_eq!(&IMAGE[..8], b"UEMUFW64");
        assert!(IMAGE.len() > 4096);
    }

    #[test]
    fn a_load_option_lays_out_as_the_specification_says() {
        let option = load_option("\\EFI\\BOOT\\BOOTX64.EFI", "a b");
        assert_eq!(u32::from_le_bytes(option[..4].try_into().unwrap()), 1);
        let path_length = u16::from_le_bytes(option[4..6].try_into().unwrap()) as usize;
        let description = utf16_nul("uemulator");
        assert_eq!(&option[6..6 + description.len()], description.as_slice());
        let path = &option[6 + description.len()..][..path_length];
        assert_eq!(&path[..2], &[4, 4]);
        assert_eq!(&path[path.len() - 4..], &END_DEVICE_PATH);
        assert_eq!(
            &option[6 + description.len() + path_length..],
            utf16_nul("a b").as_slice()
        );
    }

    #[test]
    fn the_boot_entry_goes_first_and_the_others_stay() {
        let mut store = MemoryKeyValueStore::new();
        store
            .set(&variable_key("BootOrder"), &variable_value(&[1, 0, 2, 0]))
            .unwrap();
        set_boot_entry(&mut store, "\\x.efi", "").unwrap();
        let order = store.get(&variable_key("BootOrder")).unwrap();
        assert_eq!(&order[4..], &[0, 0, 1, 0, 2, 0]);
        // Setting it again does not duplicate it.
        set_boot_entry(&mut store, "\\y.efi", "").unwrap();
        assert_eq!(
            &store.get(&variable_key("BootOrder")).unwrap()[4..],
            &[0, 0, 1, 0, 2, 0]
        );
        assert!(store.get(&variable_key("Boot0000")).is_some());
    }

    use uemulator::{EmulatedMachine, ExitReason, MachineConfig};

    const DOS_HEADER_BYTES: usize = 0x40;
    const OPTIONAL_HEADER_BYTES: usize = 0xf0;
    const HEADERS_BYTES: usize = 0x200;
    const CODE_RVA: usize = 0x1000;
    const IMAGE_BYTES: usize = 0x2000;
    const SUBSYSTEM_EFI_APPLICATION: u16 = 10;
    /// Written with `hack/asm.sh`. An EFI application that echoes its load options to the 16550,
    /// then asks the `LINUX_EFI_INITRD_MEDIA_GUID` `LoadFile2` for the initramfs size and echoes
    /// the low two bytes of it, then halts with interrupts off.
    const ECHO_LOAD_OPTIONS_AND_INITRD_SIZE: [u8; 160] = [
        0x48, 0x83, 0xec, 0x48, 0x48, 0x8b, 0x5a, 0x60, 0x48, 0x8d, 0x15, 0x71, 0x00, 0x00, 0x00,
        0x4c, 0x8d, 0x44, 0x24, 0x20, 0xff, 0x93, 0x98, 0x00, 0x00, 0x00, 0x48, 0x8b, 0x44, 0x24,
        0x20, 0x8b, 0x48, 0x30, 0x48, 0x8b, 0x70, 0x38, 0x66, 0xba, 0xf8, 0x03, 0xfc, 0x85, 0xc9,
        0x74, 0x06, 0xac, 0xee, 0xff, 0xc9, 0xeb, 0xf6, 0x48, 0x8d, 0x0d, 0x54, 0x00, 0x00, 0x00,
        0x31, 0xd2, 0x4c, 0x8d, 0x44, 0x24, 0x20, 0xff, 0x93, 0x40, 0x01, 0x00, 0x00, 0x48, 0x8b,
        0x4c, 0x24, 0x20, 0x48, 0x8b, 0x01, 0x31, 0xd2, 0x45, 0x31, 0xc0, 0x4c, 0x8d, 0x4c, 0x24,
        0x28, 0x48, 0xc7, 0x44, 0x24, 0x28, 0x00, 0x00, 0x00, 0x00, 0x48, 0xc7, 0x44, 0x24, 0x20,
        0x00, 0x00, 0x00, 0x00, 0xff, 0xd0, 0x48, 0x8b, 0x44, 0x24, 0x28, 0x66, 0xba, 0xf8, 0x03,
        0xee, 0x48, 0xc1, 0xe8, 0x08, 0xee, 0xfa, 0xf4, 0xa1, 0x31, 0x1b, 0x5b, 0x62, 0x95, 0xd2,
        0x11, 0x8e, 0x3f, 0x00, 0xa0, 0xc9, 0x69, 0x72, 0x3b, 0xc1, 0xc0, 0x06, 0x40, 0xb3, 0xfc,
        0x3e, 0x40, 0x99, 0x6d, 0x4a, 0x6c, 0x87, 0x24, 0xe0, 0x6d,
    ];

    fn put(bytes: &mut [u8], at: usize, value: &[u8]) {
        bytes[at..at + value.len()].copy_from_slice(value);
    }

    /// A one-section PE32+ x86-64 EFI application whose entry point is `code`, which is all the
    /// firmware's loader needs of a Linux EFI-stub kernel.
    fn efi_application(code: &[u8]) -> Vec<u8> {
        let mut image = vec![0u8; HEADERS_BYTES + 0x200];
        let coff = DOS_HEADER_BYTES + 4;
        let optional = coff + 20;
        let section = optional + OPTIONAL_HEADER_BYTES;
        put(&mut image, 0, b"MZ");
        put(&mut image, 0x3c, &(DOS_HEADER_BYTES as u32).to_le_bytes());
        put(&mut image, DOS_HEADER_BYTES, b"PE\0\0");
        put(&mut image, coff, &0x8664u16.to_le_bytes());
        put(&mut image, coff + 2, &1u16.to_le_bytes());
        put(
            &mut image,
            coff + 16,
            &(OPTIONAL_HEADER_BYTES as u16).to_le_bytes(),
        );
        put(&mut image, optional, &0x20bu16.to_le_bytes());
        put(&mut image, optional + 16, &(CODE_RVA as u32).to_le_bytes());
        put(&mut image, optional + 32, &0x1000u32.to_le_bytes());
        put(&mut image, optional + 36, &0x200u32.to_le_bytes());
        put(
            &mut image,
            optional + 56,
            &(IMAGE_BYTES as u32).to_le_bytes(),
        );
        put(
            &mut image,
            optional + 60,
            &(HEADERS_BYTES as u32).to_le_bytes(),
        );
        put(
            &mut image,
            optional + 68,
            &SUBSYSTEM_EFI_APPLICATION.to_le_bytes(),
        );
        put(&mut image, optional + 108, &16u32.to_le_bytes());
        put(&mut image, section + 8, &(code.len() as u32).to_le_bytes());
        put(&mut image, section + 12, &(CODE_RVA as u32).to_le_bytes());
        put(&mut image, section + 16, &0x200u32.to_le_bytes());
        put(
            &mut image,
            section + 20,
            &(HEADERS_BYTES as u32).to_le_bytes(),
        );
        image[HEADERS_BYTES..HEADERS_BYTES + code.len()].copy_from_slice(code);
        image
    }

    fn utf16_bytes(text: &str) -> Vec<u8> {
        utf16_nul(text)
    }

    #[test]
    fn the_firmware_boots_the_kernel_it_is_given_with_its_command_line_and_initramfs() {
        const INITRD_BYTES: usize = 0x1234;
        let cmdline = "console=hvc0 uefi-test";
        let mut machine = EmulatedMachine::new(
            MachineConfig::new()
                .uefi_firmware(IMAGE)
                .kernel(efi_application(&ECHO_LOAD_OPTIONS_AND_INITRD_SIZE))
                .initrd(vec![0x49; INITRD_BYTES])
                .cmdline(cmdline)
                .memory_mib(64)
                .reboot(false),
        )
        .expect("config is valid");
        let output = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
        let sink = output.clone();
        machine
            .console()
            .on_output(move |bytes| sink.lock().unwrap().extend_from_slice(bytes));
        let stop = machine.stop_handle();
        let watchdog = std::thread::spawn(move || {
            std::thread::sleep(std::time::Duration::from_secs(60));
            stop.stop();
        });
        machine.start().expect("machine starts");
        let exit = machine.wait();
        drop(watchdog);
        let output = output.lock().unwrap().clone();
        let mut expected = utf16_bytes(cmdline);
        expected.extend_from_slice(&(INITRD_BYTES as u16).to_le_bytes());
        assert!(
            output
                .windows(expected.len())
                .any(|window| window == expected),
            "load options and initramfs size not echoed: {:?}",
            String::from_utf8_lossy(&output)
        );
        assert_eq!(exit, ExitReason::Shutdown);
    }

    /// Runs `cfg` to its end (at most a minute) and returns why it ended and its console output.
    fn run_capturing(cfg: MachineConfig) -> (ExitReason, Vec<u8>) {
        let mut machine = EmulatedMachine::new(cfg).expect("config is valid");
        let output = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
        let sink = output.clone();
        machine
            .console()
            .on_output(move |bytes| sink.lock().unwrap().extend_from_slice(bytes));
        let stop = machine.stop_handle();
        let watchdog = std::thread::spawn(move || {
            std::thread::sleep(std::time::Duration::from_secs(60));
            stop.stop();
        });
        machine.start().expect("machine starts");
        let exit = machine.wait();
        drop(watchdog);
        let output = output.lock().unwrap().clone();
        (exit, output)
    }

    /// Written with `hack/asm.sh`. A Multiboot2 EFI amd64 entry point: checks the magic in eax,
    /// then walks the boot information at rbx and writes the command line tag's string and each
    /// module's string to the 16550, each followed by `|`, then halts with interrupts off.
    const ECHO_MULTIBOOT2_STRINGS: [u8; 72] = [
        0x3d, 0x89, 0x62, 0xd7, 0x36, 0x75, 0x3f, 0x48, 0x8d, 0x73, 0x08, 0x8b, 0x0e, 0x85, 0xc9,
        0x74, 0x35, 0x48, 0x8d, 0x7e, 0x08, 0x83, 0xf9, 0x01, 0x74, 0x09, 0x48, 0x8d, 0x7e, 0x10,
        0x83, 0xf9, 0x03, 0x75, 0x13, 0x66, 0xba, 0xf8, 0x03, 0x8a, 0x07, 0x84, 0xc0, 0x74, 0x06,
        0xee, 0x48, 0xff, 0xc7, 0xeb, 0xf4, 0xb0, 0x7c, 0xee, 0x8b, 0x4e, 0x04, 0x48, 0x01, 0xce,
        0x48, 0x83, 0xc6, 0x07, 0x48, 0x83, 0xe6, 0xf8, 0xeb, 0xc5, 0xfa, 0xf4,
    ];
    /// Where the test image is linked, as Xen is: 2 MiB, so the firmware has to relocate it.
    const MULTIBOOT2_LINK_ADDRESS: u32 = 0x20_0000;
    const MULTIBOOT2_HEADER_OFFSET: usize = 0x60;
    const MULTIBOOT2_CODE_OFFSET: usize = 0x100;
    const MULTIBOOT2_HEADER_MAGIC: u32 = 0xe852_50d6;

    /// An ELF32 shaped like Xen's `xen`: one PT_LOAD at `MULTIBOOT2_LINK_ADDRESS` with a
    /// Multiboot2 header asking for basic memory and the map, a relocatable placement (2 MiB
    /// aligned, highest), boot services kept and the EFI amd64 entry at `code`.
    fn multiboot2_hypervisor(code: &[u8]) -> Vec<u8> {
        let entry = MULTIBOOT2_LINK_ADDRESS + MULTIBOOT2_CODE_OFFSET as u32;
        let tags: [(u16, u16, Vec<u32>); 5] = [
            (1, 0, vec![4, 6]),
            (
                10,
                1,
                vec![MULTIBOOT2_LINK_ADDRESS, 0xffff_ffff, 0x20_0000, 2],
            ),
            (7, 1, vec![]),
            (9, 1, vec![entry]),
            (0, 0, vec![]),
        ];
        let mut header = vec![0u8; 16];
        for (kind, flags, words) in tags {
            header.extend_from_slice(&kind.to_le_bytes());
            header.extend_from_slice(&flags.to_le_bytes());
            header.extend_from_slice(&(8 + 4 * words.len() as u32).to_le_bytes());
            for word in words {
                header.extend_from_slice(&word.to_le_bytes());
            }
            header.resize(header.len().next_multiple_of(8), 0);
        }
        let length = header.len() as u32;
        put(&mut header, 0, &MULTIBOOT2_HEADER_MAGIC.to_le_bytes());
        put(&mut header, 8, &length.to_le_bytes());
        let checksum = 0u32
            .wrapping_sub(MULTIBOOT2_HEADER_MAGIC)
            .wrapping_sub(length);
        put(&mut header, 12, &checksum.to_le_bytes());

        let file_bytes = MULTIBOOT2_CODE_OFFSET + code.len();
        let mut image = vec![0u8; file_bytes];
        put(&mut image, 0, b"\x7fELF\x01\x01\x01");
        put(&mut image, 0x10, &2u16.to_le_bytes());
        put(&mut image, 0x12, &3u16.to_le_bytes());
        put(&mut image, 0x18, &entry.to_le_bytes());
        put(&mut image, 0x1c, &0x34u32.to_le_bytes());
        put(&mut image, 0x2a, &32u16.to_le_bytes());
        put(&mut image, 0x2c, &1u16.to_le_bytes());
        let segment = [
            1,
            0,
            MULTIBOOT2_LINK_ADDRESS,
            MULTIBOOT2_LINK_ADDRESS,
            file_bytes as u32,
            0x1_0000,
            7,
            0x20_0000,
        ];
        for (index, word) in segment.iter().enumerate() {
            put(&mut image, 0x34 + index * 4, &word.to_le_bytes());
        }
        put(&mut image, MULTIBOOT2_HEADER_OFFSET, &header);
        put(&mut image, MULTIBOOT2_CODE_OFFSET, code);
        image
    }

    #[test]
    fn the_firmware_enters_a_multiboot2_hypervisor_with_the_kernel_as_a_module() {
        let (exit, output) = run_capturing(
            MachineConfig::new()
                .uefi_firmware(IMAGE)
                .hypervisor(multiboot2_hypervisor(&ECHO_MULTIBOOT2_STRINGS))
                .hypervisor_cmdline("console=com1 hv-test")
                // dom0 needs no EFI stub: the hypervisor loads it.
                .kernel(vec![0x4b; 0x3000])
                .initrd(vec![0x49; 0x1000])
                .cmdline("console=hvc0 dom0-test")
                .memory_mib(64)
                .reboot(false),
        );
        let output = String::from_utf8_lossy(&output);
        // Xen drops the first word of each unless the loader is GRUB 2, so the firmware puts
        // the file names there, as GRUB 1 did.
        assert!(
            output
                .contains("xen.gz console=com1 hv-test|vmlinuz console=hvc0 dom0-test|initramfs|"),
            "boot information strings not echoed: {output:?}"
        );
        assert_eq!(exit, ExitReason::Shutdown);
    }

    /// Written with `hack/asm.sh`. An EFI application that finds the `LoadFile2` under
    /// `XEN_EFI_RAMDISK_MEDIA_GUID`'s device path with `LocateDevicePath` and echoes the low two
    /// bytes of the size it reports, then halts with interrupts off.
    const ECHO_XEN_RAMDISK_SIZE: [u8; 169] = [
        0x48, 0x83, 0xec, 0x48, 0x48, 0x8b, 0x5a, 0x60, 0x48, 0x8d, 0x05, 0x82, 0x00, 0x00, 0x00,
        0x48, 0x89, 0x44, 0x24, 0x30, 0x48, 0x8d, 0x0d, 0x66, 0x00, 0x00, 0x00, 0x48, 0x8d, 0x54,
        0x24, 0x30, 0x4c, 0x8d, 0x44, 0x24, 0x38, 0xff, 0x93, 0xb8, 0x00, 0x00, 0x00, 0x48, 0x85,
        0xc0, 0x75, 0x4f, 0x48, 0x8b, 0x4c, 0x24, 0x38, 0x48, 0x8d, 0x15, 0x45, 0x00, 0x00, 0x00,
        0x4c, 0x8d, 0x44, 0x24, 0x20, 0xff, 0x93, 0x98, 0x00, 0x00, 0x00, 0x48, 0x8b, 0x4c, 0x24,
        0x20, 0x48, 0x8b, 0x54, 0x24, 0x30, 0x45, 0x31, 0xc0, 0x4c, 0x8d, 0x4c, 0x24, 0x28, 0x48,
        0xc7, 0x44, 0x24, 0x28, 0x00, 0x00, 0x00, 0x00, 0x48, 0xc7, 0x44, 0x24, 0x20, 0x00, 0x00,
        0x00, 0x00, 0x48, 0x8b, 0x01, 0xff, 0xd0, 0x48, 0x8b, 0x44, 0x24, 0x28, 0x66, 0xba, 0xf8,
        0x03, 0xee, 0x48, 0xc1, 0xe8, 0x08, 0xee, 0xfa, 0xf4, 0xc1, 0xc0, 0x06, 0x40, 0xb3, 0xfc,
        0x3e, 0x40, 0x99, 0x6d, 0x4a, 0x6c, 0x87, 0x24, 0xe0, 0x6d, 0x04, 0x03, 0x14, 0x00, 0x01,
        0xfd, 0xb1, 0x5d, 0xcb, 0xc3, 0x12, 0x48, 0xb2, 0xba, 0x87, 0x91, 0xe5, 0x2d, 0x4a, 0x89,
        0x7f, 0xff, 0x04, 0x00,
    ];

    #[test]
    fn xen_efi_finds_each_payload_under_its_own_media_loader() {
        // Three loaders are published (configuration, kernel, ramdisk) with different sizes; the
        // one under the ramdisk's device path must answer with the ramdisk's.
        const RAMDISK_BYTES: usize = 0x2345;
        let (exit, output) = run_capturing(
            MachineConfig::new()
                .uefi_firmware(IMAGE)
                .hypervisor(efi_application(&ECHO_XEN_RAMDISK_SIZE))
                .kernel(vec![0x4b; 0x3000])
                .initrd(vec![0x49; RAMDISK_BYTES])
                .memory_mib(64)
                .reboot(false),
        );
        let expected = (RAMDISK_BYTES as u16).to_le_bytes();
        assert!(
            output.windows(2).any(|window| window == expected),
            "ramdisk size not echoed: {:?}",
            String::from_utf8_lossy(&output)
        );
        assert_eq!(exit, ExitReason::Shutdown);
    }

    #[test]
    fn the_boot_menu_request_keeps_the_other_indications() {
        let mut store = MemoryKeyValueStore::new();
        let file_capsule_delivery = 1u64 << 2;
        store
            .set(
                &variable_key("OsIndications"),
                &variable_value(&file_capsule_delivery.to_le_bytes()),
            )
            .unwrap();
        let setup = NvramSetup {
            boot_menu: true,
            boot_timeout: Some(5),
            ..NvramSetup::default()
        };
        setup.apply(&mut store).unwrap();
        assert_eq!(
            variable_data(&mut store, "OsIndications").unwrap(),
            (file_capsule_delivery | OS_INDICATIONS_BOOT_TO_FW_UI).to_le_bytes()
        );
        assert_eq!(
            variable_data(&mut store, "Timeout").unwrap(),
            5u16.to_le_bytes()
        );
        assert_eq!(
            store.get(&variable_key("Timeout")).unwrap()[..4],
            ATTRIBUTES_NV_BS_RT.to_le_bytes()
        );
    }

    const UEMULATOR_PK: &[u8] =
        include_bytes!("../../uemulator-firmware/secure-boot/uemulator-pk.der");
    const MICROSOFT_KEK: &[u8] =
        include_bytes!("../../uemulator-firmware/secure-boot/microsoft-kek-ca-2011.der");
    const TEST_PK: &[u8] = include_bytes!("../../uemulator-firmware/testdata/enroll-pk.der");
    const TEST_KEK_LIST: &[u8] = include_bytes!("../../uemulator-firmware/testdata/enroll-kek.esl");
    const TEST_PK_AUTH: &[u8] = include_bytes!("../../uemulator-firmware/testdata/enroll-pk.auth");
    const GLOBAL: &str = GLOBAL_VARIABLE_GUID;
    const DATABASE: &str = IMAGE_SECURITY_DATABASE_GUID;

    fn pem(der: &[u8]) -> String {
        use base64::Engine;
        let encoded = base64::engine::general_purpose::STANDARD.encode(der);
        let lines: Vec<&str> = encoded
            .as_bytes()
            .chunks(64)
            .map(|line| std::str::from_utf8(line).unwrap())
            .collect();
        format!(
            "-----BEGIN CERTIFICATE-----\n{}\n-----END CERTIFICATE-----\n",
            lines.join("\n")
        )
    }

    #[test]
    fn guids_are_stored_mixed_endian() {
        assert_eq!(
            guid_bytes(CERT_X509_GUID),
            [
                0xa1, 0x59, 0xc0, 0xa5, 0xe4, 0x94, 0xa7, 0x4a, 0x87, 0xb5, 0xab, 0x15, 0x5c, 0x2b,
                0xf0, 0x72
            ]
        );
    }

    #[test]
    fn a_der_certificate_becomes_one_x509_list() {
        let lists = signature_lists(UEMULATOR_PK).unwrap();
        assert_eq!(
            signatures(&lists).unwrap(),
            [(guid_bytes(CERT_X509_GUID), UEMULATOR_PK)]
        );
        assert_eq!(
            &lists[SIGNATURE_LIST_HEADER_BYTES..][..GUID_BYTES],
            guid_bytes(UEMULATOR_OWNER_GUID)
        );
        check_platform_key(&lists).unwrap();
    }

    #[test]
    fn a_pem_file_may_hold_several_certificates() {
        let text = format!("{}junk between\n{}", pem(UEMULATOR_PK), pem(MICROSOFT_KEK));
        let lists = signature_lists(text.as_bytes()).unwrap();
        let found = signatures(&lists).unwrap();
        assert_eq!(found.len(), 2);
        assert_eq!(found[0].1, UEMULATOR_PK);
        assert_eq!(found[1].1, MICROSOFT_KEK);
        assert!(check_platform_key(&lists).is_err(), "two are no PK");
        let key = "-----BEGIN PRIVATE KEY-----\nMIIB\n-----END PRIVATE KEY-----\n";
        assert!(signature_lists(key.as_bytes()).is_err());
    }

    #[test]
    fn a_signature_list_is_taken_as_it_is() {
        assert_eq!(signature_lists(TEST_KEK_LIST).unwrap(), TEST_KEK_LIST);
        assert!(check_platform_key(TEST_KEK_LIST).is_ok(), "one certificate");
        assert!(signature_lists(&TEST_KEK_LIST[..40]).is_err());
    }

    #[test]
    fn a_signed_update_is_refused_with_what_to_give_instead() {
        let error = signature_lists(TEST_PK_AUTH).unwrap_err();
        assert!(error.contains(".auth"), "{error}");
        assert!(signature_lists(b"hello").is_err());
        // A DER certificate cut short is not one.
        assert!(signature_lists(&UEMULATOR_PK[..100]).is_err());
    }

    #[test]
    fn custom_keys_read_their_files_and_check_the_pk() {
        let dir = crate::test_support::TempDir::new("firmware-custom-keys");
        let pk = dir.path().join("pk.der");
        let kek = dir.path().join("kek.pem");
        let kek_list = dir.path().join("kek.esl");
        std::fs::write(&pk, TEST_PK).unwrap();
        std::fs::write(&kek, pem(MICROSOFT_KEK)).unwrap();
        std::fs::write(&kek_list, TEST_KEK_LIST).unwrap();
        let keys = CustomKeys::read(Some(&pk), &[kek.clone(), kek_list.clone()], &[], &[]).unwrap();
        assert_eq!(keys.pk, Some(signature_lists(TEST_PK).unwrap()));
        let mut expected_kek = signature_lists(MICROSOFT_KEK).unwrap();
        expected_kek.extend_from_slice(TEST_KEK_LIST);
        assert_eq!(keys.kek, Some(expected_kek));
        assert_eq!((keys.db, keys.dbx), (None, None));
        let two = dir.path().join("two.pem");
        std::fs::write(&two, pem(TEST_PK) + &pem(TEST_PK)).unwrap();
        let error = CustomKeys::read(Some(&two), &[], &[], &[]).unwrap_err();
        assert!(error.contains("exactly one"), "{error}");
        let missing = dir.path().join("missing.der");
        assert!(CustomKeys::read(None, &[], &[missing], &[]).is_err());
    }

    /// A store as a machine with Secure Boot, a TPM and a guest's own variables leaves it.
    fn used_store() -> MemoryKeyValueStore {
        let mut store = MemoryKeyValueStore::new();
        for (guid, name) in SECURE_BOOT_VARIABLES {
            store.set(&vendor_key("var/", guid, name), b"keys").unwrap();
            store
                .set(&vendor_key(TIMESTAMP_PREFIX, guid, name), &[0; 16])
                .unwrap();
        }
        store.set(KEYS_CHANGED_KEY, &[1]).unwrap();
        store.set(ENROLLED_KEY, &[1]).unwrap();
        store.set(&staged_key("db"), b"old staged db").unwrap();
        store.set(b"tpm/state", b"seeds").unwrap();
        store.set(b"tpm/nv/01800001", b"index").unwrap();
        set_boot_entry(&mut store, "\\EFI\\BOOT\\BOOTX64.EFI", "").unwrap();
        store
            .set(b"var/605dab50-e046-4300-abb6-3dd810dd8b23/MokList", b"shim")
            .unwrap();
        store
    }

    fn survivors() -> Vec<Vec<u8>> {
        vec![
            b"tpm/nv/01800001".to_vec(),
            b"tpm/state".to_vec(),
            b"var/605dab50-e046-4300-abb6-3dd810dd8b23/MokList".to_vec(),
            variable_key("Boot0000"),
            variable_key("BootOrder"),
        ]
    }

    fn sorted(mut keys: Vec<Vec<u8>>) -> Vec<Vec<u8>> {
        keys.sort();
        keys
    }

    #[test]
    fn a_reset_removes_the_keys_and_nothing_else() {
        let mut store = used_store();
        SecureBootChange::Reset.apply(&mut store).unwrap();
        assert_eq!(store.list(b""), sorted(survivors()));
        assert!(store.get(&vendor_key("var/", DATABASE, "dbx")).is_none());
        assert!(store.get(&vendor_key("var/", GLOBAL, "PK")).is_none());
    }

    #[test]
    fn setup_mode_removes_the_keys_and_marks_the_store_enrolled() {
        let mut store = used_store();
        SecureBootChange::SetupMode.apply(&mut store).unwrap();
        let mut expected = survivors();
        expected.push(ENROLLED_KEY.to_vec());
        assert_eq!(store.list(b""), sorted(expected));
    }

    #[test]
    fn custom_keys_are_staged_for_the_next_enrollment() {
        let mut store = used_store();
        let keys = CustomKeys {
            pk: Some(signature_lists(TEST_PK).unwrap()),
            db: Some(b"lists".to_vec()),
            ..CustomKeys::default()
        };
        SecureBootChange::Custom(keys.clone())
            .apply(&mut store)
            .unwrap();
        let mut expected = survivors();
        expected.push(staged_key("PK"));
        expected.push(staged_key("db"));
        assert_eq!(store.list(b""), sorted(expected));
        assert_eq!(store.get(&staged_key("PK")), keys.pk);
        assert_eq!(store.get(&staged_key("db")).unwrap(), b"lists");
    }

    /// A store the test can look into after the machine that owned it is gone.
    #[derive(Clone, Default)]
    struct SharedStore(std::sync::Arc<std::sync::Mutex<MemoryKeyValueStore>>);

    impl KeyValueStore for SharedStore {
        fn get(&mut self, key: &[u8]) -> Option<Vec<u8>> {
            self.0.lock().unwrap().get(key)
        }
        fn set(&mut self, key: &[u8], value: &[u8]) -> Result<(), KeyValueError> {
            self.0.lock().unwrap().set(key, value)
        }
        fn delete(&mut self, key: &[u8]) -> Result<(), KeyValueError> {
            self.0.lock().unwrap().delete(key)
        }
        fn list(&mut self, prefix: &[u8]) -> Vec<Vec<u8>> {
            self.0.lock().unwrap().list(prefix)
        }
    }

    const KERNEL_REFUSED: &str = "sign the kernel with a key in db";

    /// Boots the firmware with Secure Boot over `store` and a kernel that halts when it runs:
    /// true if it ran, false if Secure Boot refused it.
    fn secure_boot_runs_the_kernel(store: &SharedStore) -> bool {
        let mut machine = EmulatedMachine::new(
            MachineConfig::new()
                .uefi_firmware(IMAGE)
                .kernel(efi_application(&ECHO_LOAD_OPTIONS_AND_INITRD_SIZE))
                .initrd(vec![0x49; 0x10])
                .memory_mib(64)
                .reboot(false)
                .secure_boot(true)
                .key_value_store(store.clone()),
        )
        .expect("config is valid");
        let output = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
        let sink = output.clone();
        machine
            .console()
            .on_output(move |bytes| sink.lock().unwrap().extend_from_slice(bytes));
        let stop = machine.stop_handle();
        let seen = output.clone();
        let ended = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let watching = ended.clone();
        // A refused kernel ends the run once the firmware finds nothing else to boot; the stop is
        // for a firmware that waits instead, so the test fails rather than hangs.
        let watchdog = std::thread::spawn(move || {
            for _ in 0..600 {
                std::thread::sleep(std::time::Duration::from_millis(100));
                if watching.load(std::sync::atomic::Ordering::Relaxed)
                    || String::from_utf8_lossy(&seen.lock().unwrap()).contains(KERNEL_REFUSED)
                {
                    break;
                }
            }
            stop.stop();
        });
        machine.start().expect("machine starts");
        let exit = machine.wait();
        ended.store(true, std::sync::atomic::Ordering::Relaxed);
        watchdog.join().unwrap();
        let output = String::from_utf8_lossy(&output.lock().unwrap()).into_owned();
        match exit {
            ExitReason::Shutdown => !output.contains(KERNEL_REFUSED),
            _ => {
                assert!(output.contains(KERNEL_REFUSED), "{exit:?}: {output}");
                false
            }
        }
    }

    fn stored(store: &SharedStore, guid: &str, name: &str) -> Option<Vec<u8>> {
        store
            .clone()
            .get(&vendor_key("var/", guid, name))
            .map(|value| value[4..].to_vec())
    }

    /// The CLI's changes as the real firmware reads them: setup mode boots anything and keeps
    /// the store empty of keys, a reset brings the built-in keys back, custom keys are what gets
    /// enrolled.
    #[test]
    fn the_firmware_follows_each_change() {
        let store = SharedStore::default();
        SecureBootChange::SetupMode
            .apply(&mut store.clone())
            .unwrap();
        assert!(
            secure_boot_runs_the_kernel(&store),
            "setup mode enforces nothing"
        );
        assert_eq!(stored(&store, GLOBAL, "PK"), None);
        assert_eq!(stored(&store, GLOBAL, "KEK"), None);

        SecureBootChange::Reset.apply(&mut store.clone()).unwrap();
        assert!(
            !secure_boot_runs_the_kernel(&store),
            "the built-in db refuses it"
        );
        assert_eq!(
            stored(&store, GLOBAL, "PK"),
            // The firmware's own PK carries the CLI's owner GUID, so the lists are identical.
            Some(signature_lists(UEMULATOR_PK).unwrap())
        );
        assert!(store.clone().get(ENROLLED_KEY).is_some());

        let keys = CustomKeys {
            pk: Some(signature_lists(TEST_PK).unwrap()),
            kek: Some(TEST_KEK_LIST.to_vec()),
            ..CustomKeys::default()
        };
        SecureBootChange::Custom(keys.clone())
            .apply(&mut store.clone())
            .unwrap();
        assert!(!secure_boot_runs_the_kernel(&store));
        assert_eq!(stored(&store, GLOBAL, "PK"), keys.pk);
        assert_eq!(stored(&store, GLOBAL, "KEK"), keys.kek);
        assert!(
            stored(&store, DATABASE, "db").is_some_and(|db| db.len() > 4000),
            "the built-in db fills in"
        );
    }

    #[test]
    fn an_empty_setup_writes_nothing() {
        let mut store = MemoryKeyValueStore::new();
        NvramSetup::default().apply(&mut store).unwrap();
        assert!(store.list(b"").is_empty());
    }
}
