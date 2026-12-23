# Persistent JIT translation cache

**Status:** done on the native backends (aarch64, x86-64): the CLI (`quick` machines by default, `advanced boot --jit-cache`), the UEFI app and the Apple app's native engine. On WebAssembly a different cache, of which code was hot rather than of code (`jit/wasm_persist.rs`), on `hack/wasm/boot.mjs --jit-cache`, the page (`?jit-cache=MIB`, off by default) and the Apple app's WebKit engine; measured, it saves nothing either (below). On this host (Apple M-series, aarch64) it saves little: native translation is cheap, so a warm Alpine boot is 5% faster and an installer boot, bound by waiting, shows no difference. The record of what it would take to get more is under "Open".

## Why

Every boot translates the same kernel and userspace again: about 55,000 blocks to the Alpine demo's shell, 64,000 to the Xen demo's. QEMU's fork (`38-qemu-fork-lessons.md`, deferred item on persistence) found most of a boot's code is new each time when blocks are keyed by physical address, since the kernel, its modules and userspace land at other physical pages. So the cache here is keyed by content.

## Design

### What a block depends on

A compiled block (`jit/native.rs` `compile_block`) is a pure function of:

- the decoded instructions, so the guest bytes they came from, and each instruction's offset in its page (rips are `PAGE_BASE` plus an offset, `06-jit.md`), and the block's end;
- the generator switches: ordered memory (threaded vCPUs), chaining, the exclusive-loop test knob and, on aarch64, whether the code runs with a shadow stack (`FLAG_*` in `jit/persist.rs`);
- the host's features (`emit_x64.rs`'s popcnt/crc32/AVX probes, aarch64's LSE, RCpc, AFP, CSSC and the like, `fingerprint` in `jit/persist.rs`) and this build. A generator that tests a new feature has to add it there, or a file moved to another host runs instructions it lacks;
- addresses: where the code is placed, the segment's stubs (exit, chain, the load/store slow paths, helper trampolines), Rust helper functions on x86-64, `OPMASK_EXPANSION` rows, the `Insn` pointers `helper_exec` gets, and link words for chaining.

Machine state (CPL, CR0/CR4, EFER, the SVM guest flag) is checked by the generated code at run time, never baked in at translation. What is baked in is the block's code tag (`06-jit.md`, "Code tags"): the shadow stack is a flag of the key, and blocks with any other tag bit (32-bit code, unmasked floating-point exceptions) are not kept. So nothing about Xen or nesting needs to be in the key: a block translated while the CPU ran a nested guest (Xen's PVH dom0 runs under the emulator's SVM) is the same code run outside it.

The key is (flags, page offset, guest bytes), hashed for an index and compared byte for byte on a hit. Host features and the build are the file's fingerprint (`build.rs` hashes the library's sources into `UEMULATOR_BUILD_ID`). Blocks that cross a page are not kept either. Physical addresses are not in the key, so the same code at another physical page hits, and a block made earlier in the run is found again after its page was written and reloaded elsewhere ("reuses" below).

### Relocations

The assemblers record every absolute address they emit (`jit/reloc.rs`): `Branch26` (aarch64 `b`/`bl` to a stub), `Rel32` (x86-64 `jmp`/`call` to a stub) and `Abs64` (a literal pool word on aarch64, a `movabs` on x86-64). A target is an address or an instruction index (the `Insn` pointers, which change every translation). Addresses are stored as indices into `arch::relocation_symbols(&Addrs)`, the segment's stubs plus the static tables and, on x86-64, the Rust helpers, so a record is independent of where the code buffer and the binary are mapped (ASLR, the CLI against the Apple app) and of which of the five segments it goes into. Link words are stored as their target rips with the entry they land on (`LinkEntry`; an offset for a loop's second copy) and re-resolved at load, as at translation. x86-64 pads to alignments from the absolute address, so a record is placed at the same address modulo 64 (`PLACEMENT_ALIGN`).

The test build checks this on every translation in the whole test corpus (`check_relocations` in `jit/native.rs`): the block is compiled again for the next segment and compared with its relocated record, so an absolute address emitted without a relocation fails the test that made it, on whichever backend. Removing one recorded relocation (the helper's `Insn` pointer) failed a test that way.

### Lifecycle

- `MachineConfig::jit_cache(store, max_bytes)` with a `JitCacheStore` (`load` once, `save` an image): `FileJitCacheStore` (written beside and renamed) or `MemoryJitCacheStore`. `EmulatedMachine::jit_cache()` gives a `JitCacheHandle` (`save`, `stats`). An interpreter machine leaves the cache out.
- `PersistentCache::new` reads and parses the whole file before anything runs (a 55 MB file parses in about 10 ms). `install` looks a block up before compiling it, under the code cache lock, and copies and relocates the record into the code buffer; otherwise it compiles and records it. One cache serves every vCPU and every reboot of the machine.
- Saved at the end of `Vcpu::run`, before a suspend's snapshot, and when the host asks; never per block (a 55 MB save takes about 40 ms). A save writes this run's used and new entries first, then older ones newest run first, up to `max_bytes`; recording stops at `max_bytes` too.
- A file that is truncated, damaged, from another format version, build or host counts as empty (`stats.ignored_file`) and is replaced at the next save.
- Loaded blocks are ordinary blocks: a write to their page drops them like any other (`code_written`), so self-modifying code and the guest reusing a page work as before.

### Hosts

- CLI: `quick create`/`edit` `--disable-jit-persist[=BOOL]` and `--jit-cache-size MIB` (machine.toml `disable_jit_persist`, `jit_cache_size`; absent: on, 128 MiB), both also on `quick boot` for one run; the file is `jit-cache.bin` in the machine's directory. `advanced boot --jit-cache FILE [--jit-cache-size MIB]` opts in. They combine with `--hypervisor`, `--gdb`/`--gdb-wait`, `--suspend-to`, `--resume-from` (a file or a checkpoint) and `--checkpoint-*`. `--disable-jit` or size 0 keeps none. `--debug` logs the counters at the end of the run.
- Apple app (`28-apple.md`): `ua_config.jit_cache_path`/`jit_cache_mib`; a JIT Cache setting in Settings and New Machine, the same machine.toml keys. On iOS (interpreter) the setting does nothing; the WebKit engine keeps its own cache (the WebAssembly one, below) in `jit-cache-wasm.bin` under the same setting, passed as `jitCache: { mib, url }` in the worker's start message (`apple/WebEngine/engine.js`, the loopback server's `replace=1`, as the NVRAM).
- Web page (`13-web.md`): a JIT cache menu under Advanced (Off, 1, 8 MiB; `?jit-cache=MIB`, any size, 0 off), off by default because it measured no faster. One image for the page in IndexedDB (`uemulator-jit-cache`), loaded by `main.js` and passed in the worker's start message; the worker hands each save back as a `jit-cache` message. `uw_set_jit_cache(image, len, mib)` and the `host_jit_cache_save` import are the C ABI; the machine saves at the end of a run, before a suspend and every 30 s while it runs, since a page is usually closed rather than shut down.
- `hack/wasm/boot.mjs --jit-cache FILE [--jit-cache-size MIB]`.
- UEFI app (`12-uefi.md`): `jit_cache_size=MIB` (default 0, off) and `jit_cache=\path`; the file is read before the machine is made and written after it ends, on the boot processor.
- GDB stub (`30-gdb-stub.md`): a debugger memory write drops the blocks it covers and stops recording for the run.
- Snapshots (`29-snapshots.md`): never in a snapshot; flushed before a suspend; a resumed machine starts warm from its store.

### Default size

An Alpine boot to its shell records about 57 MB and each later boot adds about 12 MB of blocks that differ only by KASLR (below), which the cap evicts first since they are never used again; a Debian installer run to its first dialog (30 s) records about 95 MB. 128 MiB holds one large boot with room for the next run's misses; a machine that boots several kernels or a desktop can take more with `--jit-cache-size`.

## Measured

Native CLI on an Apple M-series host (aarch64 JIT), release build, wall seconds to a console marker, medians of five interleaved runs (none: no cache; cold: an empty cache file, so the cost of recording; warm: a copy of the file one earlier boot wrote):

| boot | none | cold | warm | warm hits / compiled / reuses |
|---|---|---|---|---|
| Alpine 3.24.3 web demo (`target/web/demo`) to its shell banner, 256 MiB, UEFI firmware | 1.07 | 1.08 | 1.02 | 53,280 / 9,800 / 1,151 |
| Debian netboot installer (the `debian` machine's artifacts) to its first dialog, 1 GiB, UEFI firmware, run on to 30 s | 4.51 | 4.74 | 4.76 | 86,934 / 13,970 / 1,872 |

The Debian runs spread from 3.6 to 5.3 s within each column: the time to the dialog is mostly the installer waiting (udev, probing), and the difference is lost in that. The Alpine demo boot is compute-bound, and there the warm boot is 5% faster; recording costs nothing measurable (cold against none). Translating a block costs about 1 to 2 microseconds more than copying and relocating its record (the Alpine demo's 53,000 hits saved 0.05 s), so on this host translation is a few percent of a boot.

Xen (the pinned Edera image the web demo uses, `hack/web/demo-xen.ref`, PVH dom0, IOMMU): cold 18.7 s, warm 22.7 and 18.1 s to the dom0 shell banner, with 72,555 of 72,674 translations hits: the boot is bound by Xen's own waiting, not translation. It is correct under Xen: the dom0 runs nested under the emulator's SVM with warm blocks and reaches its shell. Every run here also passed through the warm path of the UEFI firmware and the kernel's early code.

The hit rate is about 84% because of KASLR: the kernel's text is relocated to a random base each boot, so every block holding an absolute kernel address (about 10,000 of them) has different bytes each time. With `nokaslr` a warm Alpine boot had 68,600 hits and 97 compiled (99.9%). Xen's PVH dom0 is not randomized, hence its 99.8%.

The UEFI app under `qemu-system-aarch64 -accel hvf` (`12-uefi.md`): the second boot of the demo loaded 53,364 blocks and took 50,780 hits.

### WebAssembly

A V8 CPU profile (`node --cpu-prof hack/wasm/boot.mjs ... --no-compile-worker`) of the Alpine demo booting to its shell banner on the wasm build: 7.8 s of the emulator thread, of which compiling blocks (`Jit::compile_on_miss`) was 1.07 s, and 0.77 s of that was V8 compiling and instantiating the generated modules (`host_jit_compile`). Generating them (decode, `emit_wasm`, encoding) was about 0.3 s, 4% of the boot. A page cannot keep a compiled `WebAssembly.Module` (structured-clone of modules into IndexedDB was removed from browsers, and V8's own code cache only serves modules streamed from a URL), so V8's part cannot be persisted, and keeping the generated bytes would save at most the 0.3 s, for a format that embeds linear-memory addresses that are not stable between runs. With the compile worker (the default on V8) V8's compile is off the emulator thread already.

What a warm run can skip instead is the warm-up: a block compiles only after its first instruction ran `COMPILE_THRESHOLD` times in the interpreter (10 with the compile worker, 40 without). So the wasm cache is a set of hints, `jit/wasm_persist.rs`: a 64-bit hash of a block's page offset and first 64 guest bytes, 12 bytes an entry with its last run, for every block compiled (at the size cap the hints the current run has not used make room, as on native); on the first miss at an address (`Jit::is_hot`) a known key makes the block hot at once. A false match only compiles a block early from the bytes really there, so the file needs no build fingerprint. A debugger write stops recording, as on native.

Measured with `hack/wasm/boot.mjs`, medians of five interleaved runs (three for Debian), seconds of `uw_run`; `compile` is what the emulator thread spent instantiating modules:

| boot | no cache | cold (recording) | warm | warm cache |
|---|---|---|---|---|
| Alpine demo to its shell banner, compile worker | 2.80 (217 ms compile, 7,785 modules) | 2.73 | 2.82 (205 ms, 6,839 modules) | 17,264 hits of 21,374 loaded, 29,775 blocks compiled (cold: 28,567) |
| Alpine demo, `--no-compile-worker` | 4.01 (492 ms) | 3.82 | 3.81 (483 ms) | 11,496 hits of 14,143 |
| Debian netboot installer to its first dialog, 1 GiB, direct boot, compile worker | 13.35 (454 ms) | 14.11 | 14.25 (429 ms) | 37,443 hits of 44,434, 60,483 compiled (cold: 57,231) |

Runs spread by 0.3 to 1 s, so nothing here is a difference: compiling hot code earlier saves interpreted warm-up runs worth tens of milliseconds and compiles a few percent more blocks (code that got hot once is not always hot again). The page (Chromium, the Alpine demo with `?jit-cache=8`, then reloaded) recorded 24,727 entries (290 KB in IndexedDB) and took 20,283 hits after the reload; its timing was not measured (the preview pane ran in the background). The page keeps it off by default, which is what these numbers support; `?jit-cache=MIB` or the menu turns it on.

## Checked

- `jit/persist/tests.rs`: a warm run compiles nothing and matches the interpreter; changed guest bytes at the same address miss and run the new code; a guest that rewrites a loaded block runs the new code; the same code one page away hits; damaged, foreign, other-version and every truncation of an image are ignored; a vCPU ordering flag (threads) keys separately; a `verify_jit` run with a warm cache does not diverge; eviction at the cap; a store that refuses to save; record encode/decode.
- `cpu/smp_tests.rs`: threaded vCPUs rewriting code under each other record a cache and reuse it warm, with no stale version run.
- `gdb/machine_tests.rs`: a debugger write over a warm block; `machine/suspend/tests.rs`: a suspend saves the cache and a resume is warm (also onto an empty and a garbage store).
- `check_relocations` over the whole library test corpus on aarch64 (18,041 tests) and x86-64 under Rosetta.
- CLI (`args.rs`, `run.rs`, `main.rs`): flags parse, machine.toml round trip and defaults, which file a run uses.
- `jit/wasm_persist.rs` (keys across runs, damaged and truncated images, the cap, no recording after a debugger write) and `jit/wasm.rs` `code_hot_in_an_earlier_run_compiles_at_once`, on `wasm32-wasip1`; the wasm JIT corpus.
- By hand: the boots above, Xen, the UEFI app (warm, read-only volume, a damaged file), the page's IndexedDB round trip.
- `--verify` on the Alpine demo with a warm cache reached the shell with no divergence. Verify compiles without chaining, so its blocks key apart from a normal run's (a first verify run over a normal warm file had no hits); the second verify run took 51,220 hits.

## Open

- KASLR: the ~15% of a boot's blocks with absolute kernel addresses miss every time. Keying them with the address bytes masked and patching them at load needs to know which immediates are kernel addresses; not attempted.
- Translation is cheap on this host, so the gain is small; it would be larger on a slower host (the UEFI app on small arm64 boards, x86-64 under Rosetta) or with more costly optimizations.
- Blocks that cross a page are not kept.
- Lookups hold the code cache lock while copying a record; fine at boot rates, not measured with many vCPUs translating at once.
