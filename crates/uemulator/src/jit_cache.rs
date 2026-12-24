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
/// a crash leaves the old image or the new one. Several machines, in one process or more, may
/// have the same file: the last to save wins.
#[cfg(not(freestanding))]
pub struct FileJitCacheStore {
    path: std::path::PathBuf,
}

/// A save takes seconds: an image still under its temporary name after this long is what a
/// process that died left.
#[cfg(not(freestanding))]
const ABANDONED_AFTER: std::time::Duration = std::time::Duration::from_secs(10 * 60);

#[cfg(not(freestanding))]
impl FileJitCacheStore {
    pub fn new(path: impl Into<std::path::PathBuf>) -> Self {
        FileJitCacheStore { path: path.into() }
    }

    /// `path` with an ending no other store uses, whichever process it is in. Under one name for
    /// all, one store truncates and renames the image another is writing. (The process id would
    /// not do: containers that share a directory have the same ones.)
    fn temporary(&self) -> std::path::PathBuf {
        use std::hash::BuildHasher;
        let random = std::collections::hash_map::RandomState::new().hash_one(0);
        let mut temporary = self.path.clone().into_os_string();
        temporary.push(format!(".tmp-{random:016x}"));
        temporary.into()
    }

    /// Deletes what crashed saves left, each as large as the cache.
    fn remove_abandoned(&self) {
        let Some(name) = self.path.file_name() else {
            return;
        };
        let mut prefix = name.to_os_string();
        prefix.push(".tmp");
        let directory = match self.path.parent() {
            Some(parent) if !parent.as_os_str().is_empty() => parent,
            _ => std::path::Path::new("."),
        };
        let Ok(entries) = std::fs::read_dir(directory) else {
            return;
        };
        for entry in entries.flatten() {
            let ours = entry
                .file_name()
                .as_encoded_bytes()
                .starts_with(prefix.as_encoded_bytes());
            let abandoned = || {
                let age = entry.metadata().ok()?.modified().ok()?.elapsed().ok()?;
                Some(age > ABANDONED_AFTER)
            };
            if ours && abandoned() == Some(true) {
                let _ = std::fs::remove_file(entry.path());
            }
        }
    }
}

#[cfg(not(freestanding))]
impl JitCacheStore for FileJitCacheStore {
    fn load(&mut self) -> Option<Vec<u8>> {
        std::fs::read(&self.path).ok()
    }

    fn save(&mut self, image: &[u8]) -> bool {
        self.remove_abandoned();
        let temporary = self.temporary();
        let saved = std::fs::write(&temporary, image)
            .and_then(|()| std::fs::rename(&temporary, &self.path))
            .is_ok();
        if !saved {
            let _ = std::fs::remove_file(&temporary);
        }
        saved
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

#[cfg(all(test, not(target_family = "wasm")))]
mod tests {
    use super::*;

    fn directory(name: &str) -> std::path::PathBuf {
        let directory =
            std::env::temp_dir().join(format!("uemulator-jit-cache-{}-{name}", std::process::id()));
        let _ = std::fs::remove_dir_all(&directory);
        std::fs::create_dir(&directory).unwrap();
        directory
    }

    /// Two machines on one cache file, as two processes with the same `--jit-cache` are.
    #[test]
    fn two_stores_on_one_file_do_not_write_into_each_others_image() {
        const ROUNDS: usize = 200;
        const IMAGE_BYTES: usize = 1 << 20;
        let directory = directory("shared");
        let path = directory.join("jit-cache.bin");
        let failed: usize = std::thread::scope(|scope| {
            let writers = [1u8, 2].map(|fill| {
                let mut store = FileJitCacheStore::new(&path);
                scope.spawn(move || {
                    let image = vec![fill; IMAGE_BYTES + fill as usize];
                    let mut failed = 0;
                    for _ in 0..ROUNDS {
                        failed += usize::from(!store.save(&image));
                        let loaded = store.load().unwrap_or_default();
                        let whole = loaded.len() > IMAGE_BYTES
                            && loaded.len() == IMAGE_BYTES + loaded[0] as usize
                            && loaded.iter().all(|&byte| byte == loaded[0]);
                        failed += usize::from(!whole);
                    }
                    failed
                })
            });
            writers.map(|writer| writer.join().unwrap()).iter().sum()
        });
        assert_eq!(failed, 0);
        assert_eq!(std::fs::read_dir(&directory).unwrap().count(), 1);
        std::fs::remove_dir_all(&directory).unwrap();
    }

    /// A process killed while saving leaves its image behind, up to the size of the cache.
    #[test]
    fn a_save_clears_what_a_crashed_one_left_and_nothing_else() {
        let directory = directory("crashed");
        let path = directory.join("jit-cache.bin");
        let age = |name: &str, age: std::time::Duration| {
            let file = std::fs::File::create(directory.join(name)).unwrap();
            file.set_modified(std::time::SystemTime::now() - age)
                .unwrap();
        };
        let day = std::time::Duration::from_secs(24 * 60 * 60);
        age("jit-cache.bin.tmp", day);
        age("jit-cache.bin.tmp-0123456789abcdef", day);
        age("jit-cache.bin.tmp-being-written", std::time::Duration::ZERO);
        age("other.bin.tmp", day);
        assert!(FileJitCacheStore::new(&path).save(b"image"));
        let mut left: Vec<String> = std::fs::read_dir(&directory)
            .unwrap()
            .map(|entry| entry.unwrap().file_name().into_string().unwrap())
            .collect();
        left.sort();
        assert_eq!(
            left,
            [
                "jit-cache.bin",
                "jit-cache.bin.tmp-being-written",
                "other.bin.tmp"
            ]
        );
        std::fs::remove_dir_all(&directory).unwrap();
    }
}
