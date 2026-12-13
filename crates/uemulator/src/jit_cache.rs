//! The embedder's side of the persistent translation cache (`MachineConfig::jit_cache`,
//! `docs/plans/40-jit-persistence.md`): where the cache lives between runs, and the handle to save
//! it and read its counters. The cache itself is `jit/persist.rs`; builds without a native JIT
//! keep the API and do nothing with it.

#[cfg(freestanding)]
use crate::prelude::*;
use crate::sync::{Arc, Mutex};

/// The cache size `quick create` gives a machine, in MiB. An Alpine boot to its shell records
/// about 57 MB of blocks and a Debian installer to its first dialog about 95 (plan 40).
pub const DEFAULT_JIT_CACHE_MIB: usize = 128;

/// Where a machine's persistent translation cache is kept between runs. The library calls
/// `load` once, when the machine is made, and `save` with the whole image at the end of a run,
/// before a suspend, and when the host asks (`JitCacheHandle::save`): never per block.
pub trait JitCacheStore: Send {
    /// The image the last `save` wrote, if any. Anything this build cannot use (another version,
    /// another host, a damaged file) is ignored, so a store may return whatever it has.
    fn load(&mut self) -> Option<Vec<u8>>;
    /// Replaces the stored image. Returns whether it was written; a failure leaves the cache in
    /// memory as it was, to be tried again at the next save.
    fn save(&mut self, image: &[u8]) -> bool;
}

/// An image kept in memory, shared between clones: a host that stores the bytes its own way
/// (the web page in the browser's storage) gives the library one clone and reads `image` from
/// another.
#[derive(Clone, Default)]
pub struct MemoryJitCacheStore {
    image: Arc<Mutex<Option<Vec<u8>>>>,
}

impl MemoryJitCacheStore {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn with_image(image: Vec<u8>) -> Self {
        MemoryJitCacheStore {
            image: Arc::new(Mutex::new(Some(image))),
        }
    }

    /// The image the library saved last, if any.
    pub fn image(&self) -> Option<Vec<u8>> {
        self.image.lock().unwrap().clone()
    }
}

impl JitCacheStore for MemoryJitCacheStore {
    fn load(&mut self) -> Option<Vec<u8>> {
        self.image()
    }

    fn save(&mut self, image: &[u8]) -> bool {
        *self.image.lock().unwrap() = Some(image.to_vec());
        true
    }
}

/// The cache in a file, read whole and replaced atomically (written beside it, then renamed), so
/// a crash leaves the old image or the new one.
#[cfg(not(freestanding))]
pub struct FileJitCacheStore {
    path: std::path::PathBuf,
}

#[cfg(not(freestanding))]
impl FileJitCacheStore {
    pub fn new(path: impl Into<std::path::PathBuf>) -> Self {
        FileJitCacheStore { path: path.into() }
    }
}

#[cfg(not(freestanding))]
impl JitCacheStore for FileJitCacheStore {
    fn load(&mut self) -> Option<Vec<u8>> {
        std::fs::read(&self.path).ok()
    }

    fn save(&mut self, image: &[u8]) -> bool {
        let mut staging = self.path.clone().into_os_string();
        staging.push(".tmp");
        let staging = std::path::PathBuf::from(staging);
        std::fs::write(&staging, image).is_ok() && std::fs::rename(&staging, &self.path).is_ok()
    }
}

/// Counters of the persistent cache, for measurements and tests.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct JitCacheStats {
    /// Entries read from the store when the machine was made.
    pub loaded: u64,
    /// Translations served from an entry read from the store.
    pub hits: u64,
    /// Translations served from an entry made earlier in this run: code that came back after its
    /// page was written, at the same physical address or another.
    pub reuses: u64,
    /// Translations compiled.
    pub misses: u64,
    /// Entries made in this run.
    pub recorded: u64,
    /// Compiled blocks not recorded: the size cap was reached, or the block could not be
    /// relocated.
    pub not_recorded: u64,
    /// Entries in the last save, and its size in bytes.
    pub saved_entries: u64,
    pub saved_bytes: u64,
    /// The store held an image this build could not use, which was ignored.
    pub ignored_file: bool,
}

/// The native backends keep code (`jit/persist.rs`), the WebAssembly one which code was hot
/// (`jit/wasm_persist.rs`).
#[cfg(all(
    feature = "jit",
    any(
        target_arch = "aarch64",
        target_arch = "x86_64",
        target_arch = "wasm32"
    )
))]
pub(crate) use crate::jit::PersistentCache;

/// Builds without a JIT have nothing to persist.
#[cfg(not(all(
    feature = "jit",
    any(
        target_arch = "aarch64",
        target_arch = "x86_64",
        target_arch = "wasm32"
    )
)))]
pub(crate) struct PersistentCache;

#[cfg(not(all(
    feature = "jit",
    any(
        target_arch = "aarch64",
        target_arch = "x86_64",
        target_arch = "wasm32"
    )
)))]
impl PersistentCache {
    pub(crate) fn new(_store: Box<dyn JitCacheStore>, _max_bytes: usize) -> PersistentCache {
        PersistentCache
    }
    pub(crate) fn save(&self) -> bool {
        true
    }
    pub(crate) fn stats(&self) -> JitCacheStats {
        JitCacheStats::default()
    }
}

/// A machine's persistent cache (`EmulatedMachine::jit_cache`), usable from any thread.
#[derive(Clone)]
pub struct JitCacheHandle {
    pub(crate) cache: Arc<PersistentCache>,
}

impl JitCacheHandle {
    /// Writes the cache to its store now, if it changed; returns whether the store took it.
    /// Translation waits while the image is put together.
    pub fn save(&self) -> bool {
        self.cache.save()
    }

    pub fn stats(&self) -> JitCacheStats {
        self.cache.stats()
    }
}
