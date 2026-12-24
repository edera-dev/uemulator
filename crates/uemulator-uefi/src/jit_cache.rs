//! The persistent JIT cache (`jit_cache_size=`, `docs/plans/40-jit-persistence.md`) in a file on
//! the volume the application was loaded from. The library keeps the image in memory
//! (`MemoryJitCacheStore`): its own saves happen on whichever processor runs the vCPU, and the
//! firmware's file protocol may only be called from this one. So the file is read once before the
//! machine is made and written once after it ends, here.
//!
//! Nothing about the file may stop a boot: a missing one is a cold start, a damaged one or one
//! from another build is ignored by the library, and a volume that refuses the write (read-only
//! media, a full ESP) costs only the next boot's warmth.

use alloc::string::String;
use alloc::vec::Vec;

use uemulator::MemoryJitCacheStore;

/// The firmware's file system, or a test's.
pub trait Volume {
    fn read(&mut self, path: &str) -> Result<Vec<u8>, String>;
    /// Creates the file or replaces its whole contents.
    fn write(&mut self, path: &str, bytes: &[u8]) -> Result<(), String>;
}

pub struct JitCacheFile {
    path: String,
    /// What the file held, to skip the write when the run changed nothing.
    loaded: Option<Vec<u8>>,
    store: MemoryJitCacheStore,
    max_bytes: usize,
}

const BYTES_PER_MIB: usize = 1 << 20;

impl JitCacheFile {
    /// `None` when the cache is off (`size_mib` 0).
    pub fn open(volume: &mut dyn Volume, path: &str, size_mib: usize) -> Option<JitCacheFile> {
        if size_mib == 0 {
            return None;
        }
        let loaded = volume.read(path).ok();
        let store = match &loaded {
            Some(image) => MemoryJitCacheStore::with_image(image.clone()),
            None => MemoryJitCacheStore::new(),
        };
        Some(JitCacheFile {
            path: path.into(),
            loaded,
            store,
            max_bytes: size_mib.saturating_mul(BYTES_PER_MIB),
        })
    }

    /// For `MachineConfig::jit_cache`.
    pub fn store(&self) -> (MemoryJitCacheStore, usize) {
        (self.store.clone(), self.max_bytes)
    }

    /// Writes what the library saved, if it differs from the file. `Ok(true)` when written.
    pub fn write_back(&self, volume: &mut dyn Volume) -> Result<bool, String> {
        match self.store.image() {
            Some(image) if Some(&image) != self.loaded.as_ref() => {
                volume.write(&self.path, &image)?;
                Ok(true)
            }
            _ => Ok(false),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::collections::BTreeMap;
    use alloc::string::ToString;
    use uemulator::JitCacheStore;

    const PATH: &str = "\\uemulator-jit.cache";

    #[derive(Default)]
    struct Fake {
        files: BTreeMap<String, Vec<u8>>,
        read_only: bool,
    }

    impl Volume for Fake {
        fn read(&mut self, path: &str) -> Result<Vec<u8>, String> {
            self.files
                .get(path)
                .cloned()
                .ok_or_else(|| "not found".to_string())
        }
        fn write(&mut self, path: &str, bytes: &[u8]) -> Result<(), String> {
            if self.read_only {
                return Err("write protected".into());
            }
            self.files.insert(path.into(), bytes.to_vec());
            Ok(())
        }
    }

    /// What the library does with the store during a run: reads it once, writes a new image.
    fn run_saving(file: &JitCacheFile, image: Option<&[u8]>) -> Option<Vec<u8>> {
        let (mut store, _) = file.store();
        let seen = store.load();
        if let Some(image) = image {
            assert!(store.save(image));
        }
        seen
    }

    #[test]
    fn size_zero_keeps_no_cache_and_touches_no_file() {
        let mut volume = Fake::default();
        assert!(JitCacheFile::open(&mut volume, PATH, 0).is_none());
        assert!(volume.files.is_empty());
    }

    #[test]
    fn a_missing_file_is_a_cold_start_and_the_next_boot_gets_what_this_one_saved() {
        let mut volume = Fake::default();
        let first = JitCacheFile::open(&mut volume, PATH, 64).unwrap();
        assert_eq!(first.store().1, 64 << 20);
        let boundless = JitCacheFile::open(&mut volume, PATH, usize::MAX).unwrap();
        assert_eq!(boundless.store().1, usize::MAX);
        assert_eq!(run_saving(&first, Some(b"image one")), None);
        assert_eq!(first.write_back(&mut volume), Ok(true));
        let second = JitCacheFile::open(&mut volume, PATH, 64).unwrap();
        assert_eq!(
            run_saving(&second, None).as_deref(),
            Some(&b"image one"[..])
        );
        // Nothing new: no write.
        assert_eq!(second.write_back(&mut volume), Ok(false));
    }

    #[test]
    fn a_damaged_file_reaches_the_library_which_ignores_it() {
        let mut volume = Fake::default();
        volume.files.insert(PATH.into(), b"garbage".to_vec());
        let file = JitCacheFile::open(&mut volume, PATH, 64).unwrap();
        assert_eq!(
            run_saving(&file, Some(b"fresh")).as_deref(),
            Some(&b"garbage"[..])
        );
        assert_eq!(file.write_back(&mut volume), Ok(true));
        assert_eq!(volume.files[PATH], b"fresh");
    }

    #[test]
    fn a_read_only_volume_only_loses_the_write() {
        let mut volume = Fake {
            read_only: true,
            ..Fake::default()
        };
        let file = JitCacheFile::open(&mut volume, PATH, 64).unwrap();
        run_saving(&file, Some(b"image"));
        assert_eq!(file.write_back(&mut volume), Err("write protected".into()));
        assert!(volume.files.is_empty());
    }
}
