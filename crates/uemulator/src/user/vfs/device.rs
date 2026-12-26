//! `/dev`: the devices every program expects, which not every host has. Names that are not here are
//! the host's.

#[cfg(freestanding)]
use crate::prelude::*;
use crate::sync::Mutex;
use crate::user::errno::Errno;
use crate::user::file::FileObject;
use crate::user::host::{FileKind, Metadata, SeekOrigin};
use crate::user::kernel::Kernel;
use uemulator_crypto::sha::{SHA256_DIGEST_BYTES, sha256};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Device {
    /// `/dev` itself.
    Directory,
    Null,
    Zero,
    Full,
    Random,
    Urandom,
    /// The terminal of the session.
    Terminal,
    Descriptors,
    Stdin,
    Stdout,
    Stderr,
}

const NAMES: [(&[u8], Device); 10] = [
    (b"null", Device::Null),
    (b"zero", Device::Zero),
    (b"full", Device::Full),
    (b"random", Device::Random),
    (b"urandom", Device::Urandom),
    (b"tty", Device::Terminal),
    (b"fd", Device::Descriptors),
    (b"stdin", Device::Stdin),
    (b"stdout", Device::Stdout),
    (b"stderr", Device::Stderr),
];

const MEMORY_MAJOR: u64 = 1;
/// Consoles and serial lines, `/dev/tty` and friends, and the pseudo-terminals.
const TERMINAL_MAJORS: [u64; 2] = [4, 5];
const PSEUDO_TERMINAL_MAJORS: core::ops::RangeInclusive<u64> = 136..=143;

/// Linux's encoding, for the small numbers used here.
const fn device_number(major: u64, minor: u64) -> u64 {
    major << 8 | minor
}

pub(crate) fn is_terminal(metadata: &Metadata) -> bool {
    let major = metadata.special_device >> 8 & 0xfff;
    metadata.kind == FileKind::CharacterDevice
        && (TERMINAL_MAJORS.contains(&major) || PSEUDO_TERMINAL_MAJORS.contains(&major))
}

impl Device {
    /// By what follows `/dev` in the path.
    pub fn by_path(rest: &[u8]) -> Option<Device> {
        let Some(name) = rest.strip_prefix(b"/") else {
            return Some(Device::Directory);
        };
        NAMES
            .iter()
            .find(|(known, _)| *known == name)
            .map(|&(_, device)| device)
    }

    pub fn link(self) -> Option<&'static [u8]> {
        Some(match self {
            Device::Descriptors => b"/proc/self/fd",
            Device::Stdin => b"/proc/self/fd/0",
            Device::Stdout => b"/proc/self/fd/1",
            Device::Stderr => b"/proc/self/fd/2",
            _ => return None,
        })
    }

    fn number(self) -> u64 {
        match self {
            Device::Null => device_number(MEMORY_MAJOR, 3),
            Device::Zero => device_number(MEMORY_MAJOR, 5),
            Device::Full => device_number(MEMORY_MAJOR, 7),
            Device::Random => device_number(MEMORY_MAJOR, 8),
            Device::Urandom => device_number(MEMORY_MAJOR, 9),
            Device::Terminal => device_number(TERMINAL_MAJORS[1], 0),
            _ => 0,
        }
    }

    fn kind(self) -> FileKind {
        match self {
            Device::Directory => FileKind::Directory,
            _ if self.link().is_some() => FileKind::Symlink,
            _ => FileKind::CharacterDevice,
        }
    }
}

pub(crate) fn names() -> impl Iterator<Item = (Vec<u8>, FileKind)> {
    NAMES
        .iter()
        .map(|(name, device)| (name.to_vec(), device.kind()))
}

pub(crate) fn metadata(device: Device) -> Metadata {
    let kind = device.kind();
    Metadata {
        kind,
        permissions: match kind {
            FileKind::Directory => 0o755,
            FileKind::Symlink => 0o777,
            _ => 0o666,
        },
        links: if kind == FileKind::Directory { 2 } else { 1 },
        special_device: device.number(),
        size: device.link().map_or(0, |link| link.len() as u64),
        ..Default::default()
    }
}

struct OpenDevice {
    device: Device,
    metadata: Metadata,
    random: Option<Mutex<RandomStream>>,
}

/// SHA-256 of a secret and a counter: a file cannot reach the host to ask for more.
struct RandomStream {
    key: [u8; SHA256_DIGEST_BYTES],
    counter: u64,
}

impl RandomStream {
    fn fill(&mut self, buffer: &mut [u8]) {
        for piece in buffer.chunks_mut(SHA256_DIGEST_BYTES) {
            let mut block = [0; SHA256_DIGEST_BYTES + 8];
            block[..SHA256_DIGEST_BYTES].copy_from_slice(&self.key);
            block[SHA256_DIGEST_BYTES..].copy_from_slice(&self.counter.to_le_bytes());
            piece.copy_from_slice(&sha256(&block)[..piece.len()]);
            self.counter += 1;
        }
    }
}

impl Kernel {
    pub fn open_device(
        &mut self,
        device: Device,
        metadata: Metadata,
    ) -> Result<Box<dyn FileObject>, Errno> {
        let random = matches!(device, Device::Random | Device::Urandom).then(|| {
            let mut key = [0; SHA256_DIGEST_BYTES];
            self.host.random(&mut key);
            Mutex::new(RandomStream { key, counter: 0 })
        });
        Ok(Box::new(OpenDevice {
            device,
            metadata,
            random,
        }))
    }
}

impl FileObject for OpenDevice {
    fn read(&self, buffer: &mut [u8]) -> Result<usize, Errno> {
        if self.device == Device::Null {
            return Ok(0);
        }
        match &self.random {
            Some(random) => random.lock().unwrap().fill(buffer),
            None => buffer.fill(0),
        }
        Ok(buffer.len())
    }
    fn write(&self, bytes: &[u8]) -> Result<usize, Errno> {
        if self.device == Device::Full {
            return Err(Errno::ENOSPC);
        }
        Ok(bytes.len())
    }
    fn read_at(&self, buffer: &mut [u8], _offset: u64) -> Result<usize, Errno> {
        self.read(buffer)
    }
    fn write_at(&self, bytes: &[u8], _offset: u64) -> Result<usize, Errno> {
        self.write(bytes)
    }
    /// They accept every position and have none.
    fn seek(&self, _offset: i64, _from: SeekOrigin) -> Result<u64, Errno> {
        Ok(0)
    }
    fn metadata(&self) -> Result<Metadata, Errno> {
        Ok(self.metadata)
    }
}
