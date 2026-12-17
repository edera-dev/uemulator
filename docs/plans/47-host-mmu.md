# A guest address space backed by the host MMU

**Status:** designed, not built (2026-12-17). The constraints below decide what is possible on which host; phase 0 measures before any code.

Let a guest load or store be one host load or store at a host address the host MMU translates, instead of the soft-TLB probe in front of every access. This is the other structural lever from round 15 of `20-jit-perf.md`, beside `46-jit-regions.md`. The rows it is for are the memory-bound ones in `45-qemu-tcg-bench.md`.

## Why

Before every guest access, generated code runs `ubfx` (slot), `add`, `ldp` (tag and addend), a compare and branch, then the access through the addend. The TLB entry's load is a dependent load ahead of the guest's own (`06-jit.md`, "Code generation").
- Round 15 put 48% of gzip's block time in the probe. Most of that is waiting on the entry load, not the instruction count.
- Plan 45's gzip, sequential-read and hash rows are bound by it.
- The pointer chase is now 1.35x of the host's own chase (2.30 s against 1.70 s). What remains there is TLB misses and their refill, not the probe on hits.

## Constraints

What makes this hard in a system emulator, each something the soft TLB handles today:

1. **Host page size.**
   - Apple silicon hosts use 16 KiB pages and guest pages are 4 KiB. The host MMU can map a guest page only as part of an aligned 16 KiB group of four guest pages that are contiguous in guest-physical memory and have the same rights.
   - Linux's kernel direct map (2 MiB and 1 GiB leaves) and transparent huge pages qualify. Ordinary user pages, allocated one 4 KiB frame at a time, almost never do.
   - On 4 KiB hosts (x86-64 Linux, most arm64 Linux servers) every guest page qualifies.
   - **So on the Mac the benchmarks ran on, only large-page memory can ever take this path.**
2. **Fault recovery.**
   - An access to a host address that is not mapped must become the soft-TLB slow path or a guest #PF.
   - On a hosted target that needs a SIGSEGV/SIGBUS handler, or a Mach exception port per thread on macOS, plus a side table from host code addresses to guest instructions. That is how the handler resumes at the instruction's slow path.
   - A signal handler is process-wide state. The library holds no global mutable state and installs nothing on its own, so the embedder (the CLI) has to opt in through `MachineConfig`, and the library offers the handler body.
   - WebAssembly, iOS (no `mprotect` of the JIT's choosing) and UEFI have no such mechanism and keep the soft TLB.
3. **The dirty log and self-modifying code.**
   - Every RAM write must reach `ram::DirtyLog` (snapshots and checkpoints) and `Cpu::page_has_code` (block invalidation).
   - A host-mapped page can only be writable while it has no code and is already marked dirty. The first write traps, records both, and unprotects. That is a hypervisor's write-protect dirty tracking, with the fault cost of constraint 2.
4. **Invalidation.**
   - CR3 writes, INVLPG, INVPCID, PCIDs, CR0.WP/CR4 changes and SVM world switches all change what an address means.
   - The guest's canonical space (two 128 TiB halves) does not fit in a host's 128 TiB user address space. And Linux writes CR3 at every context switch.
   - So a per-address-space shadow needs several cached shadows (ASID-like), each a reserved range, emptied with whole-range `mmap(MAP_FIXED)` on a flush.
5. **Privilege, A/D and MMIO.**
   - User and supervisor see different mappings (and SMAP/SMEP), so a shadow is per privilege.
   - A page is mapped only once the walker has set Accessed (and Dirty, for writable).
   - MMIO is never mapped, so it always takes the slow path.
6. **Threads and nested paging.** RAM and page tables are shared between vCPUs, and a remap reaches another vCPU only through its TLB shootdown. Under SVM's nested paging two translations stack.

## A cheaper step first: the soft TLB in L1

Before any of that, try the probe's latency itself:
- A `TlbEntry` is 32 bytes (`tag_r`, `addend`, `tag_w`, `tag_x`), and the two halves of 4096 entries are 256 KiB.
- That is twice an M-series P-core's 128 KiB L1D, so a hit in a working set of a few hundred pages is often an L2 hit.
- A 16-byte entry (tags packed as page numbers in one word, the addend in the other) halves it, with the exec tag in a side array that the inline probes never read (round 7's note on code and data sharing a slot points the same way).
- Phase 0 measures gzip with 1024 entries per half (64 KiB, the same density) to bound this before changing the layout.

## Design

### Phase 0: measure

- **Probe vs. access:** round 15's sample-to-instruction mapping, on gzip and the sequential-read row: split the probe's samples between the entry load and the guest access.
- **Large-page share:** how much of each row's data lives in 2 MiB and 1 GiB leaves. Count walks ending at level 1 or 2 against level 0 (a `jit-stats` counter beside `46-jit-regions.md`'s).
- **4 KiB-host gain:** on a 4 KiB host (x86-64 Linux under the x86-64 backend), the same rows, to bound what full coverage would give.

### Phase 1: the kernel direct map, loads only

Linux maps all RAM at `PAGE_OFFSET` with global large leaves, and the mapping does not change at CR3 writes. There `host = ram_base + (linear - PAGE_OFFSET)` already holds with no new host mapping, so this needs neither a signal handler nor `mmap` (constraints 2 and 4 do not arise).
- A per-vCPU window (`base`, `size`) plus a bitmap of validated 2 MiB granules: 64 bytes per GiB, always in L1. The walker validates a granule when it resolves a large supervisor leaf there with `linear - PAGE_OFFSET == physical`, and only if:
  - the leaf is **global**, since only global entries survive a CR3 write; otherwise the bitmap would have to clear at every CR3 write;
  - the whole granule is **RAM**, with no MMIO, ROM or hole in it, so a load through it can never need a device;
  - **no SVM guest is running**, since nested paging adds a second translation.
- `ram_base + physical` must be the host address for every RAM granule, including RAM placed above the PCI hole; check that against `ram::` before relying on it for guests larger than the benchmark's 1 GiB.
- INVLPG inside the window or any flush that drops globals clears the bitmap, as `large_pages` is cleared today. Linux flushes after `set_memory_*`, `DEBUG_PAGEALLOC` and `memfd_secret` change direct-map entries.
- A supervisor load in 64-bit mode checks the window range and the granule bit, then loads from `ram_base`. Anything else takes the soft TLB, so the fallback is the existing code.
- Stores keep the soft TLB (constraint 3).

Phase 1 speeds up kernel code that reads through the direct map (page-cache copies, `copy_to_user`'s source). Phase 0 says how much of a row that is. User-space data does not change.

### Phase 2: user memory on 4 KiB hosts

A shadow per (address space, privilege) in a reserved host range, filled on fault (constraint 2), write-protected for dirty and code tracking (constraint 3), and kept in a small set keyed by CR3 (constraint 4). Only where the embedder installs the handler and the host page is 4 KiB. On 16 KiB hosts only THP-backed groups qualify, which phase 0 sizes.

## Tests

- A differential case per path (window hit, granule invalidated by INVLPG, a load straddling the window's end, a user access to a direct-map address) on each backend.
- `cpu/dirty_tests.rs` stays green (stores are untouched in phase 1).
- `--verify` over a Debian boot and the plan-45 rows.
- Snapshot and resume, which must not carry the bitmap (it is a cache: `#[snapshot(skip)]`).
