//! The WebAssembly backend's persistent cache (`docs/plans/40-jit-persistence.md`, "WebAssembly"):
//! which code was hot enough to compile, kept between runs, so a warm boot compiles it the first
//! time it runs instead of interpreting it `COMPILE_THRESHOLD` times first.
//!
//! It keeps no code. The engine compiles a block's module either way (a page cannot store a
//! compiled `WebAssembly.Module`), and generating the module is a small part of a boot; the
//! interpreted warm-up runs of every block that later compiles are a larger one. So an entry is
//! only a hint: the hash of the code's page offset and first `KEY_BYTES` guest bytes. A false
//! match (a hash collision, or code that starts the same and then differs) makes a block compile
//! early from the bytes that are really there, never run anything else, so the file needs no
//! build or host fingerprint and survives rebuilds.

#[cfg(freestanding)]
use crate::prelude::*;
use alloc::collections::BTreeMap;

use crate::jit_cache::{JitCacheStats, JitCacheStore};
use crate::sync::Mutex;

const MAGIC: [u8; 8] = *b"UEMJITH\0";
/// Bumped whenever the layout or the key changes.
const FORMAT_VERSION: u32 = 1;
const HEADER_BYTES: usize = 8 + 4 + 4 + 8 + 8;
/// A hash and the run that last used it.
const ENTRY_BYTES: usize = 8 + 4;
/// Guest bytes a key covers, from the block's first instruction (fewer at the end of its page).
/// Long enough that blocks seldom share a key, short enough to hash on every first miss.
pub(crate) const KEY_BYTES: usize = 64;

fn hash_bytes(seed: u64, bytes: &[u8]) -> u64 {
    const MULTIPLIER: u64 = 0x517c_c1b7_2722_0a95;
    let mut hash = seed;
    let (chunks, remainder) = bytes.as_chunks::<8>();
    for chunk in chunks {
        let word = u64::from_le_bytes(*chunk);
        hash = (hash.rotate_left(5) ^ word).wrapping_mul(MULTIPLIER);
    }
    let mut tail = [0u8; 8];
    tail[..remainder.len()].copy_from_slice(remainder);
    hash = (hash.rotate_left(5) ^ u64::from_le_bytes(tail) ^ bytes.len() as u64)
        .wrapping_mul(MULTIPLIER);
    hash ^= hash >> 33;
    hash = hash.wrapping_mul(0xff51_afd7_ed55_8ccd);
    hash ^ (hash >> 33)
}

/// The key of the code whose first instruction is at `page_offset` and starts with `bytes`.
pub(crate) fn key(page_offset: u16, bytes: &[u8]) -> u64 {
    hash_bytes(u64::from(page_offset), bytes)
}

struct Inner {
    store: Box<dyn JitCacheStore>,
    max_bytes: usize,
    run: u32,
    entries: BTreeMap<u64, Entry>,
    /// How many of them this run used or made. Only these count against `max_bytes`: the next
    /// save drops the others first.
    used: usize,
    dirty: bool,
    recording: bool,
    stats: JitCacheStats,
}

#[derive(Clone, Copy)]
struct Entry {
    last_used: u32,
    /// Read from the store, not recorded in this run: a hit on it counts as a hit, not a reuse.
    loaded: bool,
}

pub(crate) struct PersistentCache {
    inner: Mutex<Inner>,
}

impl PersistentCache {
    pub(crate) fn new(mut store: Box<dyn JitCacheStore>, max_bytes: usize) -> PersistentCache {
        let image = store.load().filter(|image| !image.is_empty());
        let mut stats = JitCacheStats::default();
        let (run, entries) = match image.as_deref().map(parse) {
            Some(Some(parsed)) => parsed,
            Some(None) => {
                stats.ignored_file = true;
                (0, BTreeMap::new())
            }
            None => (0, BTreeMap::new()),
        };
        stats.loaded = entries.len() as u64;
        let entries = entries
            .into_iter()
            .map(|(key, last_used)| {
                let entry = Entry {
                    last_used,
                    loaded: true,
                };
                (key, entry)
            })
            .collect();
        PersistentCache {
            inner: Mutex::new(Inner {
                store,
                max_bytes,
                run: run.wrapping_add(1),
                entries,
                used: 0,
                dirty: false,
                recording: true,
                stats,
            }),
        }
    }

    fn lock(&self) -> crate::sync::MutexGuard<'_, Inner> {
        #[cfg(not(freestanding))]
        return self
            .inner
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        #[cfg(freestanding)]
        match self.inner.lock() {
            Ok(guard) => guard,
        }
    }

    /// Whether code with this key was compiled before: in an earlier run (a hit), or in this one
    /// at another address or before its page was written (a reuse).
    pub(crate) fn known(&self, key: u64) -> bool {
        let mut inner = self.lock();
        let run = inner.run;
        let Some(entry) = inner.entries.get_mut(&key) else {
            return false;
        };
        let touched = entry.last_used != run;
        entry.last_used = run;
        let loaded = entry.loaded;
        inner.used += usize::from(touched);
        inner.dirty |= touched;
        if loaded {
            inner.stats.hits += 1;
        } else {
            inner.stats.reuses += 1;
        }
        true
    }

    /// A block was compiled from code with this key.
    pub(crate) fn record(&self, key: u64) {
        let mut inner = self.lock();
        inner.stats.misses += 1;
        if !inner.recording || inner.entries.contains_key(&key) {
            return;
        }
        if (inner.used + 1) * ENTRY_BYTES + HEADER_BYTES > inner.max_bytes {
            inner.stats.not_recorded += 1;
            return;
        }
        let last_used = inner.run;
        let entry = Entry {
            last_used,
            loaded: false,
        };
        inner.entries.insert(key, entry);
        inner.used += 1;
        inner.stats.recorded += 1;
        inner.dirty = true;
    }

    pub(crate) fn stop_recording(&self) {
        self.lock().recording = false;
    }

    pub(crate) fn stats(&self) -> JitCacheStats {
        self.lock().stats
    }

    /// Writes the entries to the store if anything changed: those used or made in this run
    /// first, then the newest, up to `max_bytes`.
    pub(crate) fn save(&self) -> bool {
        let mut inner = self.lock();
        if !inner.dirty {
            return true;
        }
        let mut order: Vec<(u64, u32)> = inner
            .entries
            .iter()
            .map(|(&key, entry)| (key, entry.last_used))
            .collect();
        order.sort_by_key(|&(_, run)| core::cmp::Reverse(run));
        let room = inner.max_bytes.saturating_sub(HEADER_BYTES) / ENTRY_BYTES;
        order.truncate(room);
        let mut payload = Vec::with_capacity(order.len() * ENTRY_BYTES);
        for (key, run) in &order {
            payload.extend_from_slice(&key.to_le_bytes());
            payload.extend_from_slice(&run.to_le_bytes());
        }
        let mut image = Vec::with_capacity(HEADER_BYTES + payload.len());
        image.extend_from_slice(&MAGIC);
        image.extend_from_slice(&FORMAT_VERSION.to_le_bytes());
        image.extend_from_slice(&inner.run.to_le_bytes());
        image.extend_from_slice(&(order.len() as u64).to_le_bytes());
        image.extend_from_slice(&hash_bytes(0, &payload).to_le_bytes());
        image.extend_from_slice(&payload);
        let saved = inner.store.save(&image);
        if saved {
            inner.dirty = false;
            inner.stats.saved_entries = order.len() as u64;
            inner.stats.saved_bytes = image.len() as u64;
        }
        saved
    }
}

fn parse(image: &[u8]) -> Option<(u32, BTreeMap<u64, u32>)> {
    let header = image.get(..HEADER_BYTES)?;
    if header[..8] != MAGIC || u32::from_le_bytes(header[8..12].try_into().ok()?) != FORMAT_VERSION
    {
        return None;
    }
    let run = u32::from_le_bytes(header[12..16].try_into().ok()?);
    let count = usize::try_from(u64::from_le_bytes(header[16..24].try_into().ok()?)).ok()?;
    let checksum = u64::from_le_bytes(header[24..32].try_into().ok()?);
    let payload = &image[HEADER_BYTES..];
    if Some(payload.len()) != count.checked_mul(ENTRY_BYTES) || hash_bytes(0, payload) != checksum {
        return None;
    }
    let entries = payload
        .as_chunks::<ENTRY_BYTES>()
        .0
        .iter()
        .map(|entry| {
            (
                u64::from_le_bytes(entry[..8].try_into().unwrap()),
                u32::from_le_bytes(entry[8..].try_into().unwrap()),
            )
        })
        .collect();
    Some((run, entries))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::jit_cache::MemoryJitCacheStore;

    fn cache(store: &MemoryJitCacheStore, max_bytes: usize) -> PersistentCache {
        PersistentCache::new(Box::new(store.clone()), max_bytes)
    }

    #[test]
    fn keys_recorded_in_one_run_are_known_in_the_next() {
        let store = MemoryJitCacheStore::new();
        let first = cache(&store, 1 << 20);
        assert!(!first.known(key(0x10, b"code")));
        first.record(key(0x10, b"code"));
        assert!(first.save());
        let second = cache(&store, 1 << 20);
        assert_eq!(second.stats().loaded, 1);
        assert!(second.known(key(0x10, b"code")));
        assert!(
            !second.known(key(0x11, b"code")),
            "the page offset is in the key"
        );
        assert!(!second.known(key(0x10, b"other")));
        assert_eq!(second.stats().hits, 1);
    }

    #[test]
    fn a_damaged_truncated_or_foreign_image_is_ignored() {
        let store = MemoryJitCacheStore::new();
        let first = cache(&store, 1 << 20);
        first.record(1);
        first.record(2);
        first.save();
        let good = store.image().unwrap();
        let mut flipped = good.clone();
        *flipped.last_mut().unwrap() ^= 1;
        let mut images = vec![b"garbage".to_vec(), flipped];
        images.extend((0..good.len()).map(|len| good[..len].to_vec()));
        for (case, image) in images.into_iter().enumerate() {
            let cache = cache(&MemoryJitCacheStore::with_image(image.clone()), 1 << 20);
            assert_eq!(cache.stats().loaded, 0, "case {case}");
            assert_eq!(cache.stats().ignored_file, !image.is_empty(), "case {case}");
        }
    }

    #[test]
    fn the_size_cap_keeps_the_newest_entries() {
        let store = MemoryJitCacheStore::new();
        let room = 3;
        let first = cache(&store, HEADER_BYTES + room * ENTRY_BYTES);
        for k in 0..5 {
            first.record(k);
        }
        assert_eq!(first.stats().recorded, 3);
        assert_eq!(first.stats().not_recorded, 2);
        first.save();
        let second = cache(&store, HEADER_BYTES + room * ENTRY_BYTES);
        assert!(second.known(0));
        second.record(7);
        second.save();
        let third = cache(&store, HEADER_BYTES + room * ENTRY_BYTES);
        assert_eq!(third.stats().loaded, 3);
    }

    #[test]
    fn nothing_is_recorded_after_stop_recording() {
        let store = MemoryJitCacheStore::new();
        let cache = cache(&store, 1 << 20);
        cache.stop_recording();
        cache.record(9);
        assert_eq!(cache.stats().recorded, 0);
    }

    /// Hints of code that is gone (another kernel, an updated system) make room for new ones.
    #[test]
    fn a_full_cache_still_learns_and_forgets_what_is_not_used() {
        let store = MemoryJitCacheStore::new();
        let room = 3;
        let max_bytes = HEADER_BYTES + room * ENTRY_BYTES;
        let first = cache(&store, max_bytes);
        (0..3).for_each(|key| first.record(key));
        first.save();
        let second = cache(&store, max_bytes);
        assert!(second.known(1));
        (10..13).for_each(|key| second.record(key));
        assert_eq!(second.stats().recorded, 2);
        assert_eq!(second.stats().not_recorded, 1, "one run makes no more");
        assert!(second.save());
        let third = cache(&store, max_bytes);
        assert_eq!(third.stats().loaded, 3);
        for (key, kept) in [(0, false), (1, true), (2, false), (10, true), (11, true)] {
            assert_eq!(third.known(key), kept, "{key}");
        }
    }
}
