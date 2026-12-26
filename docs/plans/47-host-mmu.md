# A guest address space backed by the host MMU

**Status:** phase 0 measured on an x86-64 host (2026-12-18, "Phase 0 results" below). It found the kernel's direct map under 1% of most rows' loads, so phase 1 is not being built. The cheaper step, a 16-byte TLB entry, is built ("The 16-byte TLB entry"). Phase 2 is designed for 4 KiB hosts ("Phase 2 on 4 KiB hosts") and not built. The constraints below decide what is possible on which host.

Let a guest load or store be one host load or store at a host address the host MMU translates, instead of the soft-TLB probe in front of every access. This is the other structural lever from round 15 of `20-jit-perf.md`, beside `46-jit-regions.md`. The rows it is for are the memory-bound ones in `45-qemu-tcg-bench.md`.

## Why

Before a guest access, generated code runs `ubfx` (slot), `add`, `ldp` (tag and addend), a compare and branch, then the access through the addend. (On aarch64 accesses near each other now share one probe, and the measurements below are from before that: `06-jit.md`, "Held translations and probe groups".) The TLB entry's load is a dependent load ahead of the guest's own (`06-jit.md`, "Code generation").
- Round 15 put 48% of gzip's block time in the probe. Most of that is waiting on the entry load, not the instruction count.
- Plan 45's gzip, sequential-read and hash rows are bound by it.
- The pointer chase is now 1.35x of the host's own chase (2.30 s against 1.70 s). What remains there is TLB misses and their refill, not the probe on hits.

## Constraints

What makes this hard in a system emulator, each something the soft TLB handles today:

1. **Host page size.**
   - Apple silicon hosts use 16 KiB pages and guest pages are 4 KiB. The host MMU can map a guest page only as part of an aligned 16 KiB group of four guest pages that are contiguous in guest-physical memory and have the same rights.
   - Linux's kernel direct map (2 MiB and 1 GiB leaves) and transparent huge pages qualify. Ordinary user pages, allocated one 4 KiB frame at a time, almost never do.
   - On 4 KiB hosts (x86-64 Linux, most arm64 Linux servers) every guest page qualifies.
   - **So on the Mac the benchmarks ran on, only large-page memory can ever take this path.** (Unless the process has 4 KiB pages, which macOS 26 allows with an entitlement: `52-user-mode.md`, "The macOS entitlement".)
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

## Phase 0 results (2026-12-18, x86-64)

Measured on a 4-core Intel Xeon (Sapphire Rapids, 2.1 GHz, 48 KiB L1D per core) under KVM, with the x86-64 backend at c2aa7db, the plan-45 guest and command line, uemulator only. Every row takes 2.4 to 3.2 times as long here as on the M3 Max of plan 45, so compare shares, not seconds. The VM has no hardware performance counters.

### Probe against access

`perf record -e cpu-clock` over one row, from its `BEGIN` line to its `END` line. At `END` the process is stopped and the JIT's code buffer is read out of `/proc/PID/mem`. Every sample is then mapped onto the disassembled host instruction and classed by what that instruction does in `emit_x64::tlb_probe`. A timer sample lands on the instruction after the one the core is waiting on, as round 15 found on the M3. So a sample on the addend load (`mov rdi, [rsi+8]`) is the wait for the tag compare before it, and a sample on the instruction after the guest access is the wait for the access.

| Share of samples in generated code | gzip -6 compress | sequential reads |
|---|---:|---:|
| Samples in generated code, of all | 92.5% | 91.3% |
| Probe: slot index, tag compare, branch | 19.6% | 16.4% |
| Probe: waiting on the tag load | 8.3% | 0.6% |
| Waiting on the guest access (which waits on the addend load) | 22.5% | 16.8% |
| The access instruction itself | 1.2% | 1.6% |
| The rest of the block | 48.0% | 64.4% |

- On gzip the probe's own instructions and the wait for its entry take 28% of block time, and the guest access another 24%: about half, as round 15 measured on aarch64 (48%).
- The hottest gzip instruction is a `movzbl` from the window, and most of its samples are the access's own latency. Removing the probe would not remove that.
- Sequential reads wait little on the tag (the same entry 512 times in a row). Most of the rest of that block is guest registers loaded from and stored to `Cpu`, which the x86-64 backend does not pin.

### Where the data lives

A build that counts, in the inline probe, every load and store by the region of its address (`la >> 48`), and in `Cpu::translate` every TLB fill by privilege and leaf size. The process is signalled at the row's `BEGIN` and `END` lines and prints its counters at each, so the counts are the row's alone. Booted with `nokaslr`, so the regions sit at their defaults. This guest runs with 5-level paging (the CPU model offers LA57): the direct map is at `0xff11_0000_0000_0000`, vmalloc (and with it every kernel stack) at `0xffa0_0000_0000_0000`, vmemmap at `0xffd4_0000_0000_0000`, and the kernel image at the top.

Only accesses made by inline probes are counted, not those of the interpreter, `rep_bulk` or the vector helpers, so the memcpy row is left out and the SHA-256 row's count is small. These counts also vary between runs of the same row by up to 2x (gzip decompress counted 123M loads in one run and 240M in another; why was not looked into), so read the shares, which stayed within a point or two.

| Row | Loads (M) | user | direct map | vmalloc | vmemmap | kernel image | Stores (M) | of them direct map | Fills: supervisor 4 KiB | supervisor large | user 4 KiB | user large |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| gzip compress | 1255 | 99.0% | 0.4% | 0.4% | 0.0% | 0.2% | 325 | 0.6% | 122k | 112k | 11k | 0 |
| gzip decompress | 123 | 94.3% | 2.3% | 2.6% | 0.3% | 0.5% | 28 | 3.3% | 32k | 57k | 47k | 0 |
| openssl sha256 | 42 | 76.4% | 8.3% | 12.1% | 1.5% | 1.6% | 10 | 6.7% | 77k | 37k | 10k | 0 |
| openssl aes-256-cbc (*) | 341 | 78.8% | 10.3% | 9.4% | 0.4% | 1.1% | 88 | 11.4% | | | | |
| shell fork+exec | 335 | 19.8% | 26.0% | 41.5% | 7.9% | 4.8% | 173 | 15.4% | 361k | 859k | 353k | 0 |
| shell builtins | 1940 | 99.1% | 0.4% | 0.3% | 0.0% | 0.2% | 934 | 0.3% | 61k | 24k | 0 | 0 |
| shell text | 3618 | 98.2% | 0.8% | 0.7% | 0.0% | 0.3% | 1814 | 0.5% | 215k | 149k | 1272k | 0 |
| CPU integer | 833 | 99.0% | 0.4% | 0.4% | 0.0% | 0.2% | 396 | 0.3% | 24k | 24k | 20k | 31k |
| sequential reads | 809 | 99.5% | 0.2% | 0.1% | 0.1% | 0.1% | 2 | 24.3% | 11k | 42k | 1k | 1606k |
| pointer chase (*) | 30 | 80.6% | 7.0% | 7.1% | 2.6% | 2.6% | 7 | 11.4% | 0 | 26k | 491k | 15386k |

(*) These two timed out in the signalled runs, which shared the host with a test suite. Their numbers come from full boots minus a `bench.only=none` boot, which is noisier: the baseline itself varies by tens of millions of accesses between boots.

- **The direct map is a quarter of fork+exec's loads and a tenth of the openssl rows'** (their pipe copies), and under 1% of gzip's, the shell's, the integer row's and the sequential reads'. Where the kernel is busy, its own stacks in vmalloc are the larger kernel share.
- **So phase 1 as designed can speed up fork+exec by a few percent at most.** On gzip the probe costs about 1 ns per access (28% of 92.5% of its 6.3 s, over 1.58G probed accesses). fork+exec makes 87M direct-map loads, so removing their probe entirely would save about 0.09 s of its 5.1 s. Every other row gets nothing from phase 1, and each kernel load outside the direct map would pay the window check.
- **User large leaves are the transparent huge pages** of the 64 MiB buffers. The soft TLB holds them as 4 KiB entries and reaches only 16 MiB, so the sequential row refills once per 4 KiB page per pass (1.6M fills). The pointer chase refills on nearly every load: 15.4M fills for 20M chase steps. Each refill is cheap (from the large-page cache, round 3 of plan 45), but in a `perf` profile of the chase row `translate`, `fill_tlb`, `walk`, `mem_read` and the load helper together take 15% of the row. Another 57% is the host's `memmove` inside `phys_read`: the slow path's copy of the chase load itself, which misses DRAM wherever it is done.

### What full coverage could give

If every guest access in a row were one host access, the probe's own share would go: 28% of block time on gzip and 17% on the sequential reads, as the first table puts it. The access's latency stays. That bounds phase 2 on a 4 KiB host, and phase 2 is the only phase that reaches user memory, where these rows' accesses are. Phase 1 saves the same per access, but on direct-map accesses only: about 2% of fork+exec.

So phase 1 is not worth its three generators' worth of window checks and its invalidation rules for these rows, and is not being built. What the measurements point at instead:
- the soft TLB's reach over transparent huge pages (the sequential reads, the pointer chase), which the 16-byte entry makes cheaper to extend;
- phase 2, for everything else, on 4 KiB hosts.

### A 1024-entry TLB

The cheaper step's bound: 1024 entries per half (32 KiB a half, the footprint a 16-byte entry would give 2048 entries). Three interleaved rounds against main:

| Row | main | 1024 entries |
|---|---:|---:|
| gzip compress | 6.57 s | 6.31 s |
| gzip decompress | 1.95 s | 1.89 s |
| shell fork+exec | 5.17 s | 5.32 s |
| shell builtins | 10.74 s | 10.85 s |
| CPU integer | 4.42 s | 4.62 s |
| sequential reads | 2.66 s | 2.71 s |
| pointer chase | 3.25 s | 3.21 s |

Round-to-round spread on this VM is 5 to 10%, so only the losses are telling: the integer row, fork+exec and the shell lose to conflict misses with a quarter of the entries. Density alone does not buy much on a 48 KiB L1D, where neither layout's hot entries stay resident beside gzip's own data. Halving the entry without losing entries is the variant worth building.

## The 16-byte TLB entry (built, 2026-12-18)

`TlbEntry` is now `[tag, addend]`, 16 bytes. A slot has a data entry, an exec entry and a displaced one, the data entry a later fill pushed out (`06-jit.md`, "Displaced TLB entries"). Each privilege's half of `Cpu::tlb` is the 4096 data entries, the 4096 exec entries and the 4096 displaced ones, so a slot's others are a fixed `TLB_EXEC_OFFSET` (64 KiB) and `TLB_DISPLACED_OFFSET` past its data entry and both halves keep one stride for `tlb_active_base`. The inline load and store probes read only the data entries: 64 KiB per privilege, where the old interleaved layout spread every probe over 128 KiB. Only the chain stub, the cross-page link check and the return landing read the exec entries.

The data tag is the page with the rights in its low bits: none for read and write, `TLB_TAG_READ_ONLY`, or `TLB_TAG_SHADOW_STACK` (a shadow-stack page, which ordinary reads may use). So:
- **A store** compares the tag with the page of its last byte, exactly as before.
- **A load** compares `(tag ^ last_byte) >> 12` with zero. On x86-64 that is `xor r8, [entry]; shr r8, 12; jnz`, and on aarch64 `eor`, `and`, `cbnz`, whose mask can take in the low address bits that must be zero, so one comparison checks the alignment too. Each replaces the `and` and compare of the old exact match, so a load probe is no longer than before and still leaves NZCV alone on aarch64. The x86-64 slot index is also one shift shorter: `(la >> 8) & 0xfff0`.
- **An empty tag** has every rights bit set and the top slot bit flipped (`TlbEntry::empty`). Since a load ignores the low bits, an empty tag must differ above them from every address that can probe its slot: the slot's own pages, and the next slot's, where an access straddling a page ends. A constant cannot do that. The first version flipped the lowest slot bit, which is the next slot for an even one: a straddling load from an empty even slot then hit and read the host at `la + 0`. `diff_memory`'s every-page-offset cases caught it, and `an_empty_entry_misses_every_address_of_its_slot` now covers it directly.
- **A fill writes the data and the exec entry** from the walk that missed, whatever the access was. The slot can hold another page in its displaced entry, and after the two change places in its data entry, so the per-slot bitmaps (`tlb_global`, `tlb_large`, `tlb_needs_ac`) stand for every page in the slot and err towards dropping more. A shadow-stack fill keeps the exec entry only when it is the same translation. Revoking stores (code on the page, the dirty log armed) sets `TLB_TAG_READ_ONLY` and keeps the read.

Seven interleaved rounds against main on the same x86-64 host (medians; the 16-byte build was faster in the given number of the seven pairs):

| Row | main | 16-byte entry | Faster in |
|---|---:|---:|---:|
| boot (direct) | 2.08 s | 2.01 s | 6 of 7 |
| gzip compress | 6.45 s | 6.32 s | 6 of 7 |
| gzip decompress | 1.87 s | 1.92 s | 4 of 7 |
| shell builtins | 10.82 s | 10.34 s | 5 of 7 |
| sequential reads | 2.70 s | 2.70 s | 3 of 7 |

A later five-round run, on the same VM when it was about 15% slower overall: aes-256-cbc 5.45 s against 5.11 s (faster in 4 of 5), fork+exec 6.05 against 5.86 (3 of 5), the pointer chase 3.92 against 3.91 (4 of 5), and the integer row 5.11 against 5.36 (faster in 3 of 5 pairs, but a slower median).

So 2 to 4% on the rows that probe most, and within this VM's 5 to 10% round-to-round noise on the rest. A 48 KiB L1D holds neither layout's working set beside gzip's own data. The cores this was meant for, with a 128 KiB L1D (the M-series P-cores), hold all of one half's data entries, which this host cannot show.

The smaller entry also makes 8192 entries per half cost the data footprint 4096 used to (128 KiB), reaching 32 MiB instead of 16. In five rounds it was slower than 4096 on gzip (7.86 s against 6.68 s) and the integer row, and no faster on the pointer chase, which still misses on most loads over 64 MiB. So the table stays at 4096 entries.

## Phase 2 on 4 KiB hosts: a design (2026-12-18, not built)

Phase 0 bounds what phase 2 can give: the probe and the wait for its entry are 28% of gzip's block time and 17% of the sequential reads'. These rows' accesses are user accesses, which only phase 2 reaches. What follows is the design for x86-64 and arm64 Linux hosts with 4 KiB pages, worked out against this codebase; nothing of it is built. Each point names what forces it.

**The arena: one window into a guest address space, not all of it.**
- Linux puts a process's mappings in two clusters below 2^47, even under LA57 unless the process asks for higher addresses:
  - low: a non-PIE binary at 0x400000 and its brk heap;
  - high: PIE binaries near 2/3 of the user space (0x5555_5555_0000), and mmap and the stack below 0x7fff_ffff_f000.
- A shadow of the whole lower half is 128 TiB, the host's entire user space on a 4-level host. Folding addresses (`la & mask`) is not possible: an alias that maps the same host page would hit without faulting.
- So an arena is two windows, each `PROT_NONE`, `MAP_NORESERVE` reservations:
  - `[0, 1 TiB)`, at `arena + la`;
  - `[64 TiB, 128 TiB)`, at `arena + 1 TiB + (la - 64 TiB)`;
  - 65 TiB in all. The inline access checks which window `la` is in (a subtract, a compare and a branch per window) and falls back to the soft-TLB probe outside both.
- Only one such arena fits in a 47-bit host space beside the emulator itself. A 5-level host (57-bit user space, opted into with high mmap hints) fits many.

**Which address space the arena holds.**
- One arena per vCPU means one guest address space at a time. A CR3 write that switches to another address space must empty it: `mmap(MAP_FIXED | MAP_NORESERVE, PROT_NONE)` over the ranges it populated (kept as a list, since replacing a whole 65 TiB reservation costs in proportion to the page tables behind it).
- Pipelines (gzip | md5sum, the openssl rows) switch at every pipe buffer, and fork+exec at every process. So the arena should follow an address space only once it has run long enough to win: for example after so many soft-TLB misses in one CR3, and back to the soft TLB for a CR3 that keeps switching. Phase 0's rows split cleanly: gzip compress, the shell builtins, the integer row and the memory rows are one process for seconds.
- With threads (`docs/plans/22-smp-threads.md`) each vCPU needs its own arena, so on a 4-level host phase 2 is limited to one or two vCPUs, or to smaller windows.

**Backing RAM with a file.**
- `GuestRam` is a private heap allocation (`ram.rs`, `alloc_zeroed`). Mapping a guest page into an arena needs a second mapping of the same memory, so RAM must be `MAP_SHARED` from a `memfd`. The arena maps it at `phys` offsets, one page per fault.
- That is a change to how RAM is allocated, so it goes behind the same opt-in as the handler below. The snapshot code reads RAM through `GuestRam` and does not care.

**Fault recovery.**
- An arena page is mapped only after the guest walk for it set Accessed (and Dirty for a writable mapping), as a TLB fill does now. Until then the host access faults.
- The library offers the handler body: `EmulatedMachine::handle_host_fault(siginfo, ucontext) -> bool`. The embedder opts in through `MachineConfig`, installs its own `sigaction` handler (on an alternate stack) and calls it on the machine it keeps a reference to; `false` means the fault is not the machine's. The library installs nothing and keeps no global state: it finds the vCPU by the faulting PC, which must be inside one of its code segments.
- Every arena access in generated code is recorded in a side table, by code offset, like a relocation (`jit/reloc.rs`), with its resume point: the slow path its soft-TLB miss already has (`Slow` in `emit_x64.rs`, the same in `emit.rs`). The handler only moves the PC there and returns. The slow path runs in normal context, so it may walk, fault into the guest, call `mmap` to fill the arena page, and take locks; the handler does none of that.
- The persistent JIT cache must store the side table with the block, relocated like the code.

**The dirty log and translated code.**
- A page is mapped read-only until a store faults on it. The store's slow path then marks the dirty log, checks `page_has_code` and maps the page writable if neither forbids it: the soft TLB's write-tag rule (constraint 3).
- `Cpu::mark_code` and arming the dirty log must make pages read-only again in every arena that maps them. That needs a reverse map from a physical page to the arena pages mapping it, kept by the fill path. Arming the dirty log for a checkpoint costs one `mprotect` per mapped range.

**Privilege and invalidation.**
- Only CPL 3 accesses to user pages (U set at every level) go through the arena, so SMAP, SMEP and supervisor-only pages never arise. Protection keys: an arena page is mapped only for key 0, or while PKRU allows its key; `set_pkru` empties the arena as it flushes the TLB.
- INVLPG unmaps the page. INVPCID, CR4.PGE and CR0.PG changes empty the arena. SVM: no arena while a guest runs (nested paging, constraint 6).
- A remap reaches another vCPU only through its shootdown IPI, as for the soft TLB.

**What a fault costs, and so where it can lose.**
- A SIGSEGV round trip and an `mmap` are a few microseconds each on Linux, a thousand soft-TLB misses' worth.
- So phase 2 pays only on address spaces that touch each page many times: gzip's window and hash tables, the shell's heap, the memory rows. fork+exec and anything else that touches a page a few times before the process exits can only lose, which is another reason to switch per address space on measured misses.
- 16 KiB hosts (Apple silicon) qualify only for transparent-huge-page-backed groups (constraint 1), and WebAssembly, iOS and UEFI not at all.

**First prototype.**
- x86-64 Linux, loads only, one vCPU, behind the `MachineConfig` opt-in, on gzip compress. It needs the memfd RAM, the arena with its two windows, the side table and the handler. Stores, the dirty log and code tracking come only if loads alone measure a win: gzip's loads are 79% of its probed accesses.

## Tests

- A differential case per path (window hit, granule invalidated by INVLPG, a load straddling the window's end, a user access to a direct-map address) on each backend.
- `cpu/dirty_tests.rs` stays green (stores are untouched in phase 1).
- `--verify` over a Debian boot and the plan-45 rows.
- Snapshot and resume, which must not carry the bitmap (it is a cache: `#[snapshot(skip)]`).
