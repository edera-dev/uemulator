//! The persistent translation cache: the file format and its failure modes on their own, and whole
//! machines run cold, then warm against the interpreter.

use super::*;
use crate::jit_cache::MemoryJitCacheStore;
use crate::machine::{ExitReason, HostMmuMode, JitMode, MachineConfig, SmpMode};
use crate::testkit::{MachineRun, fake_bzimage, run_machine};
use std::time::Duration;

/// The fake kernel is entered without a stack; the programs set one up at 5 MiB.
const LIMIT: Duration = Duration::from_secs(30);
const CACHE_BYTES: usize = 16 << 20;

// mov esp, STACK; mov dx, 0x3f8; mov ecx, 300; xor eax, eax
// l: add eax, ecx; imul eax, eax, 3; call f; dec ecx; jnz l
// out dx, al; shr eax, 8; out dx, al; shr eax, 8; out dx, al; mov al, 0xfe; out 0x64, al; hlt
// f: xor eax, 0x55; ret
const LOOP: [u8; 48] = [
    0xbc, 0x00, 0x00, 0x50, 0x00, 0x66, 0xba, 0xf8, 0x03, 0xb9, 0x2c, 0x01, 0x00, 0x00, 0x31, 0xc0,
    0x01, 0xc8, 0x6b, 0xc0, 0x03, 0xe8, 0x12, 0x00, 0x00, 0x00, 0xff, 0xc9, 0x75, 0xf2, 0xee, 0xc1,
    0xe8, 0x08, 0xee, 0xc1, 0xe8, 0x08, 0xee, 0xb0, 0xfe, 0xe6, 0x64, 0xf4, 0x83, 0xf0, 0x55, 0xc3,
];
/// The loop count's immediate in `LOOP` (`mov ecx, 300`).
const LOOP_COUNT_OFFSET: usize = 10;

// mov esp, STACK; mov dx, 0x3f8; lea rbx, [rip + t]; call rbx; out dx, al
// mov byte [rbx + 1], 'B'; call rbx; out dx, al; mov al, 0xfe; out 0x64, al; hlt
// (aligned to 64) t: mov al, 'A'; ret
const SELF_MODIFYING: [u8; 72] = [
    0xbc, 0x00, 0x00, 0x50, 0x00, 0x66, 0xba, 0xf8, 0x03, 0x48, 0x8d, 0x1d, 0x35, 0x00, 0x00, 0x00,
    0xff, 0xd3, 0xee, 0xc6, 0x43, 0x01, 0x42, 0xff, 0xd3, 0xee, 0xb0, 0xfe, 0xe6, 0x64, 0xf4, 0x66,
    0x2e, 0x0f, 0x1f, 0x84, 0x00, 0x00, 0x00, 0x00, 0x00, 0x66, 0x2e, 0x0f, 0x1f, 0x84, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x66, 0x2e, 0x0f, 0x1f, 0x84, 0x00, 0x00, 0x00, 0x00, 0x00, 0x0f, 0x1f, 0x84,
    0x00, 0x00, 0x00, 0x00, 0x00, 0xb0, 0x41, 0xc3,
];

fn jit_available() -> bool {
    crate::jit::probe()
}

fn run(
    code: &[u8],
    store: &MemoryJitCacheStore,
    configure: impl FnOnce(MachineConfig) -> MachineConfig,
) -> MachineRun {
    let store = store.clone();
    run_machine(fake_bzimage(code), JitMode::On, LIMIT, move |config| {
        // Blocks of the direct tier are not kept, whatever the other tests run on.
        let config = config.host_mmu(HostMmuMode::Off);
        configure(config.jit_cache(store, CACHE_BYTES))
    })
}

fn interpreted(code: &[u8]) -> MachineRun {
    run_machine(fake_bzimage(code), JitMode::Off, LIMIT, |config| config)
}

fn stats(run: &MachineRun) -> JitCacheStats {
    run.jit_cache.expect("the machine has a cache")
}

#[test]
fn a_warm_run_compiles_nothing_and_matches_the_interpreter() {
    if !jit_available() {
        return;
    }
    let expected = interpreted(&LOOP);
    assert_eq!(expected.exit, ExitReason::Reset);
    let store = MemoryJitCacheStore::new();
    let cold = run(&LOOP, &store, |config| config);
    assert_eq!(cold.console_output, expected.console_output);
    let cold_stats = stats(&cold);
    assert_eq!((cold_stats.loaded, cold_stats.hits), (0, 0));
    assert!(cold_stats.recorded > 0 && cold_stats.misses == cold_stats.recorded);
    assert_eq!(cold_stats.saved_entries, cold_stats.recorded);

    let warm = run(&LOOP, &store, |config| config);
    assert_eq!(warm.console_output, expected.console_output);
    assert_eq!(warm.exit, ExitReason::Reset);
    let warm_stats = stats(&warm);
    assert_eq!(warm_stats.loaded, cold_stats.recorded);
    assert_eq!(warm_stats.misses, 0, "{warm_stats:?}");
    assert_eq!(warm_stats.recorded, 0);
    assert_eq!(warm_stats.hits, cold_stats.misses);
}

#[test]
fn changed_guest_bytes_at_the_same_address_miss_and_run_the_new_code() {
    if !jit_available() {
        return;
    }
    let store = MemoryJitCacheStore::new();
    run(&LOOP, &store, |config| config);
    let mut changed = LOOP;
    changed[LOOP_COUNT_OFFSET] = 0x2d;
    let expected = interpreted(&changed);
    assert_ne!(expected.console_output, interpreted(&LOOP).console_output);
    let warm = run(&changed, &store, |config| config);
    assert_eq!(warm.console_output, expected.console_output);
    let warm_stats = stats(&warm);
    assert!(warm_stats.misses >= 1, "{warm_stats:?}");
    assert!(warm_stats.hits >= 1, "the unchanged blocks still hit");
}

#[test]
fn code_the_guest_rewrites_is_invalidated_whether_it_came_from_the_cache_or_not() {
    if !jit_available() {
        return;
    }
    let expected = interpreted(&SELF_MODIFYING);
    assert_eq!(expected.console_output, b"AB");
    let store = MemoryJitCacheStore::new();
    let cold = run(&SELF_MODIFYING, &store, |config| config);
    assert_eq!(cold.console_output, b"AB");
    let warm = run(&SELF_MODIFYING, &store, |config| config);
    assert_eq!(warm.console_output, b"AB");
    let warm_stats = stats(&warm);
    assert!(
        warm_stats.hits > 0 && warm_stats.misses == 0,
        "{warm_stats:?}"
    );
}

#[test]
fn blocks_are_found_by_content_wherever_the_code_is_loaded() {
    if !jit_available() {
        return;
    }
    // The same code one page further on: other physical addresses, same page offsets.
    let mut moved = vec![0x90u8; 0];
    moved.extend_from_slice(&[0xe9, 0xfb, 0x0f, 0x00, 0x00]); // jmp $+0x1000
    moved.resize(0x1000, 0xcc);
    moved.extend_from_slice(&LOOP);
    let store = MemoryJitCacheStore::new();
    let cold = run(&LOOP, &store, |config| config);
    let warm = run(&moved, &store, |config| config);
    assert_eq!(warm.console_output, cold.console_output);
    let warm_stats = stats(&warm);
    assert!(warm_stats.hits > 0, "{warm_stats:?}");
}

#[test]
fn a_damaged_or_foreign_image_is_ignored() {
    if !jit_available() {
        return;
    }
    let store = MemoryJitCacheStore::new();
    let expected = run(&LOOP, &store, |config| config);
    let image = store.image().unwrap();
    let mut damaged = Vec::new();
    damaged.push(Vec::new());
    damaged.push(image[..image.len() / 2].to_vec());
    damaged.push(image[..HEADER_BYTES].to_vec());
    let mut flipped = image.clone();
    *flipped.last_mut().unwrap() ^= 1;
    damaged.push(flipped);
    let mut other_version = image.clone();
    other_version[8] ^= 0xff;
    damaged.push(other_version);
    let mut other_build = image.clone();
    other_build[16] ^= 1;
    damaged.push(other_build);
    let mut longer = image.clone();
    longer.push(0);
    damaged.push(longer);
    damaged.push(vec![0xab; 4096]);
    for (case, bytes) in damaged.into_iter().enumerate() {
        let store = MemoryJitCacheStore::with_image(bytes);
        let warm = run(&LOOP, &store, |config| config);
        assert_eq!(warm.console_output, expected.console_output, "case {case}");
        let warm_stats = stats(&warm);
        assert_eq!((warm_stats.loaded, warm_stats.hits), (0, 0), "case {case}");
        assert_eq!(warm_stats.ignored_file, case != 0, "case {case}");
        // The next save replaces it with a good image.
        let next = run(&LOOP, &store, |config| config);
        assert!(stats(&next).hits > 0, "case {case}");
    }
}

#[test]
fn every_truncation_of_an_image_parses_as_nothing_or_fails_cleanly() {
    if !jit_available() {
        return;
    }
    let store = MemoryJitCacheStore::new();
    run(&LOOP, &store, |config| config);
    let image = store.image().unwrap();
    assert!(parse(&image).is_some());
    for length in 0..image.len() {
        assert!(parse(&image[..length]).is_none(), "length {length}");
    }
    // A record that lies about its offsets is refused even under a matching checksum.
    let (_, entries) = parse(&image).unwrap();
    let record = &entries[0].record;
    let mut bytes = Vec::new();
    record.encode(entries[0].hash, &mut bytes).unwrap();
    assert!(Record::decode(&bytes).is_some());
    let code_length_offset = 8 + 1 + 1 + 2 + 2 + 2;
    let mut lying = bytes.clone();
    lying[code_length_offset..code_length_offset + 4].copy_from_slice(&1u32.to_le_bytes());
    assert!(Record::decode(&lying).is_none());
    for cut in 0..bytes.len() {
        assert!(Record::decode(&bytes[..cut]).is_none());
    }
}

#[test]
fn the_vcpu_count_is_part_of_the_key_through_the_memory_ordering() {
    if !jit_available() {
        return;
    }
    let store = MemoryJitCacheStore::new();
    let threaded = |config: MachineConfig| {
        config
            .cpus(2)
            .smp(SmpMode::Threads)
            .clock(crate::machine::ClockMode::Realtime)
    };
    let cold = run(&LOOP, &store, threaded);
    let warm_threads = run(&LOOP, &store, threaded);
    assert_eq!(warm_threads.console_output, cold.console_output);
    assert!(stats(&warm_threads).hits > 0);
    if cfg!(target_arch = "aarch64") {
        // One vCPU compiles without ordering, so none of the ordered blocks fit.
        let single = run(&LOOP, &store, |config| config);
        assert_eq!(single.console_output, cold.console_output);
        assert_eq!(stats(&single).hits, 0, "{:?}", stats(&single));
    }
}

#[test]
fn a_verify_run_with_a_warm_cache_agrees_with_the_interpreter() {
    if !jit_available() {
        return;
    }
    let store = MemoryJitCacheStore::new();
    let verify = |config: MachineConfig| config.verify_jit(true);
    let cold = run(&LOOP, &store, verify);
    assert_eq!(cold.exit, ExitReason::Reset);
    let warm = run(&LOOP, &store, verify);
    assert_eq!(warm.exit, ExitReason::Reset, "lockstep found a divergence");
    assert_eq!(warm.console_output, cold.console_output);
    assert!(stats(&warm).hits > 0);
}

fn record_for(guest: &[u8], code_bytes: usize) -> Record {
    Record {
        flags: FLAG_CHAINING,
        page_offset: 0,
        guest: guest.to_vec(),
        insn_count: 1,
        placement: 0,
        code: vec![0xd5; code_bytes],
        body_offset: 0,
        inlined: 1,
        flag_records_skipped: 0,
        links: Vec::new(),
        relocs: Vec::new(),
    }
}

fn cache(store: &MemoryJitCacheStore, max_bytes: usize) -> PersistentCache {
    PersistentCache::new(Box::new(store.clone()), max_bytes)
}

fn find(cache: &PersistentCache, guest: &[u8]) -> bool {
    let insn = [Insn::default()];
    cache
        .lookup(
            &BlockKey {
                flags: FLAG_CHAINING,
                page_offset: 0,
                guest,
            },
            &mut |_| 0x10_0000,
            &[],
            &insn,
            &|_| None,
        )
        .is_some()
}

#[test]
fn a_save_keeps_what_the_last_run_used_and_drops_the_oldest_at_the_cap() {
    const CODE: usize = 1000;
    let entry_bytes = ENTRY_PREFIX_BYTES + record_for(&[0], CODE).encoded_len();
    let cap = HEADER_BYTES + 3 * entry_bytes;
    let store = MemoryJitCacheStore::new();
    let first = cache(&store, cap);
    for guest in [[1u8], [2], [3]] {
        first.record(Some(record_for(&guest, CODE)));
    }
    // A fourth does not fit what one run may make.
    first.record(Some(record_for(&[4], CODE)));
    assert_eq!(first.stats().recorded, 3);
    assert_eq!(first.stats().not_recorded, 1);
    assert!(first.save());
    assert!(store.image().unwrap().len() <= cap);

    // The next run uses 1 and makes 5: 2 and 3 are older, and only one of them still fits.
    let second = cache(&store, cap);
    assert_eq!(second.stats().loaded, 3);
    assert!(find(&second, &[1]));
    assert!(!find(&second, &[9]));
    second.record(Some(record_for(&[5], CODE)));
    assert!(second.save());
    assert!(store.image().unwrap().len() <= cap);

    let third = cache(&store, cap);
    assert_eq!(third.stats().loaded, 3);
    assert!(find(&third, &[1]));
    assert!(find(&third, &[5]));
    assert!(find(&third, &[2]) != find(&third, &[3]));
}

#[test]
fn a_cache_that_did_nothing_does_not_write_and_a_failing_store_keeps_it() {
    struct Refusing(usize);
    impl JitCacheStore for Refusing {
        fn load(&mut self) -> Option<Vec<u8>> {
            None
        }
        fn save(&mut self, _image: &[u8]) -> bool {
            self.0 += 1;
            false
        }
    }
    let cache = PersistentCache::new(Box::new(Refusing(0)), CACHE_BYTES);
    assert!(cache.save(), "nothing to write");
    cache.record(Some(record_for(&[1], 10)));
    assert!(!cache.save());
    assert!(!cache.save(), "still dirty");
    assert!(find(&cache, &[1]), "made in this run, found again");
    assert_eq!(cache.stats().reuses, 1);
}

#[test]
fn records_round_trip_through_the_image() {
    let store = MemoryJitCacheStore::new();
    let first = cache(&store, CACHE_BYTES);
    let mut record = record_for(&[0x90, 0xc3], 64);
    record.links.push(StoredLink {
        code_offset: 4,
        target_rip: 0x123,
        flags_unstored: None,
        word_offset: Some(16),
        entry: LinkEntry::Checked,
    });
    record.links.push(StoredLink {
        code_offset: 8,
        target_rip: 0,
        flags_unstored: Some(12),
        word_offset: None,
        entry: LinkEntry::Loop(12),
    });
    record.relocs.push(StoredReloc {
        offset: 32,
        encoding: RelocEncoding::Abs64,
        target: StoredTarget::Insn(0),
    });
    let expected = Record {
        flags: record.flags,
        page_offset: record.page_offset,
        guest: record.guest.clone(),
        insn_count: record.insn_count,
        placement: record.placement,
        code: record.code.clone(),
        body_offset: record.body_offset,
        inlined: record.inlined,
        flag_records_skipped: record.flag_records_skipped,
        links: record.links.clone(),
        relocs: record.relocs.clone(),
    };
    first.record(Some(record));
    assert!(first.save());
    let (run, entries) = parse(&store.image().unwrap()).unwrap();
    assert_eq!(run, 1);
    assert_eq!(entries.len(), 1);
    assert_eq!(entries[0].record, expected);
}
