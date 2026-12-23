# JIT performance: direct chaining, more inline integer ops, native SIMD

**Status:** implemented as far as the Status paragraph, the Results section and rounds 2 to 8b below say; the task lists are the plan as written. Each round's "what is left" list is as of that round; later rounds closed some of them, noted where they are. The rounds describe the code as it was then: how the aarch64 backend works now (registers, instruction count, flag records, probes, returns) is in `06-jit.md`, and the work after round 17 is `49-jit-one-to-one.md`.

> **For agentic workers:** execute task by task; steps use checkbox syntax. The interpreter is the oracle for every JIT change (`testkit::assert_jit_matches_interpreter`).

**Goal:** make the initramfs unpack (and everything else a daily-driven guest does) several times faster than today's ~21 s host time for the 252 MB Fedora netboot initramfs on an Apple Silicon host.

**Architecture:** three independent projects, each measured before and after with the same workload. (1) Direct block chaining in the style of QEMU's `goto_tb`. (2) Inline lowering for the integer instructions that still go through `helper_exec`. (3) Fast paths for the SIMD instructions the kernel's CRC32 and copy loops use on the Zen 4 CPU model.

**Tech Stack:** Rust, the in-tree aarch64 and x86_64 assemblers (`jit/a64.rs`, `jit/x64.rs`), `jit/native.rs` (block cache, shared by both backends).

## Baseline (2026-10-28, aarch64 host, `sample` 8 s window at t=6 s)

Boot: `uemulator advanced boot --kernel ~/.uemulator/machines/test/artifacts/vmlinuz --initramfs .../initrd.img --console serial`, wall time to the kernel's `Freeing initrd memory` line: 21.1 s; `Run /init` at 22.2 s. Busy-thread split: ~45% generated code, ~10% `pclmulqdq`, ~8% EVEX/AVX-512 helpers, ~13% interpreter core (`shift_rotate`, `flags::compute`, `load_operand`, `write_gpr`), ~1.5% MMU. A tight ~1000-sample cluster in the prologue region is the chain stub (inferred from its address and size, not disassembled).

`hack/perf/unpack.sh` (Task 0) reproduces the wall-time measurement; record each project's result in the table at the end of this file.

**Status (2026-10-28):** project 1 done on both backends; project 2 done for the instructions the histogram ranked highest, the tail is left; project 3 done as S1 plus two cheap fixes. The step lists below are the plan as written; the Results section at the end says what was built, in what order and why, and what is left.

## Global Constraints

- The library never touches stdio, never panics on guest behavior, holds no global mutable state.
- Interpreter first: a new uop or fast path gets the interpreter-oracle test before the lowering.
- Advertise a CPUID bit only together with the tests for the instructions behind it (nothing here changes CPUID).
- No magic constants: name offsets, encodings, sizes as `const`s.
- Before every commit: `./hack/autofix.sh`, then `cargo clippy --release --all-targets` prints zero warnings. Never commit with warnings.
- Tests: `cargo test --release --workspace`; x86_64 backend under Rosetta: `cargo test --release -p uemulator --target x86_64-apple-darwin`.
- After touching `jit/`: boot to the shell prompt with `--verify` and stop (do not type into it).
- `--verify` runs with chaining off (`Jit::new(false)`), so it does not exercise direct links; the differential tests and a normal boot are what cover them.

## Review Focus

- A linked block whose destination page is invalidated by the very store that runs in the source block: must not enter the stale destination (flag check at the linked entry).
- Destination invalidated, then the same `(rip, phys)` translated again: the old source site must be relinked to the new block, not left pointing at stale code or dropped forever.
- `Jit::reset` (buffer full) with live links: every site, pending entry and incoming list is discarded together.
- A block whose last instruction straddles a page, and a branch to the first byte of the next page: never directly linked.
- `next_event` reached exactly on a linked transition: the chain must stop, with no instruction lost or counted twice (`prepaid_icount`).

---

## Project 1: direct chaining

Design: a block's exit to a static same-page target has a patchable 4-byte (aarch64) or 5-byte (x86_64) slot placed immediately before the existing `mov rip; b chain` sequence. It starts as a nop, so execution falls into the existing stub path. Once the destination exists the slot becomes `b dest.link_entry`. Each block has two entries: `link_entry` (start of the block: the `icount >= next_event` and `block_exit_requested` checks the chain stub does, then falls into the body) and `code_addr` (the body, for the run loop and the stub, which have already done those checks). A taken `jcc` and the fall-through each get their own slot. Cross-page and indirect exits keep the stub. Same-page is sufficient for skipping the TLB probe: the source was entered through a validated mapping and the destination shares its page.

### Task 0: reproducible measurement

**Files:**
- Create: `hack/perf/unpack.sh`

**Interfaces:**
- Produces: `hack/perf/unpack.sh` prints `unpack <seconds>` (wall seconds from process start to the `Freeing initrd memory` line) using the `test` machine's artifacts, or the paths in `$KERNEL` and `$INITRAMFS`.

- [ ] **Step 1: Write the script** (boot with `advanced boot --console serial`, poll the output file every 0.25 s, kill the emulator at the line, print elapsed).
- [ ] **Step 2: Run it three times and write the median into the results table below as `baseline`.**
- [ ] **Step 3: Commit** `Perf: hack/perf/unpack.sh times the initramfs unpack`.

### Task 1: link bookkeeping in `native.rs` (arch-independent)

**Files:**
- Modify: `crates/uemulator/src/jit/native.rs`
- Test: same file, `mod tests`

**Interfaces:**
- Consumes: `arch::compile_block(...)` which after Task 2/3 returns `CompiledBlock`.
- Produces:
  - `pub(crate) struct LinkSite { pub code_offset: u32, pub target_rip: u64 }` (offset of the patch slot inside the compiled block's bytes; the block's own page decides `target_phys`).
  - `pub(crate) struct CompiledBlock { pub code: Vec<u8>, pub inlined: u32, pub body_offset: u32, pub links: Vec<LinkSite> }`.
  - `Block { link_addr: u64, .. }` (`code_addr` stays the body).
  - `Jit::link_pending(&mut self, key: (u64, u64))`, `Jit::unlink_into_pending(&mut self, index: u32)`, `JitStats::linked: u64` (sites patched, cumulative) and `JitStats::unlinked: u64`.
  - Arch hooks in `arch_a64.rs` and `arch_x64.rs`: `pub(crate) fn link_bytes(site_addr: u64, dest_addr: u64) -> Option<Vec<u8>>` (None when out of branch range) and `pub(crate) fn unlink_bytes() -> Vec<u8>` (the nop).

- [ ] **Step 1: Failing tests** (in `native.rs` tests, using `new_jit`/`translate_at_code_base` helpers): `a_loop_block_links_to_itself_once_translated` asserts `stats().linked == 1` after translating a `dec ecx; jnz loop` block; `invalidating_the_destination_unlinks_and_a_retranslation_relinks` asserts `linked`/`unlinked` counts across invalidate then retranslate; `reset_discards_links_and_pending_entries` asserts all three tables are empty afterwards (add `#[cfg(test)] fn link_state_len(&self) -> (usize, usize)` returning `(incoming sites, pending sites)`).
- [ ] **Step 2: Run, expect compile failure / FAIL.**
- [ ] **Step 3: Implement.** `Jit` gains `incoming: HashMap<u32, Vec<LinkedSite>>` (`LinkedSite { block: u32, code_offset: usize, key: (u64,u64) }`, offset is into `exec_mem`) and `pending: HashMap<(u64, u64), Vec<LinkedSite>>`. In `translate`, after `write_bytes`: for each `LinkSite`, only if `target_rip >> 12 == rip >> 12` and the block does not cross a page, compute `key = (target_rip, (phys_addr & !PAGE_MASK) | (target_rip & PAGE_MASK))`; if `block_map` has it, patch and record in `incoming`, else push to `pending`. After inserting the new block, take `pending.remove(&(rip, phys_addr))` and patch each to the new block's `link_addr`. In `invalidate_page`, for each dropped block take `incoming.remove(&index)`, write `unlink_bytes()` to each site and push the site into `pending` under its key. `reset` clears both maps.
- [ ] **Step 4: Run the new tests, expect PASS (with Task 2 or 3 in place for the compiler half; until then the arch `compile_block` returns an empty `links`, which keeps the tests of this task at "linked == 0" and the bookkeeping tests use a hand-built `CompiledBlock` through a `#[cfg(test)]` hook).**
- [ ] **Step 5: Commit** `JIT: block link bookkeeping (pending sites, incoming sites, unlink on invalidation)`.

### Task 2: aarch64 emission

**Files:**
- Modify: `crates/uemulator/src/jit/emit.rs` (`Gen::chain_exit`, `Gen::chain_to`, `Gen::jcc`, block prologue), `crates/uemulator/src/jit/arch_a64.rs` (`compile_block`, `link_bytes`, `unlink_bytes`)

**Interfaces:**
- Consumes: Task 1's `CompiledBlock`, `LinkSite`.
- Produces: blocks that begin with the link-entry checks, then the body; `Gen::links: Vec<LinkSite>`; `Gen::link_slot(target_rip: u64)` emitting the nop and recording the site.

- [ ] **Step 1: Failing tests** in `native.rs`: `a_linked_loop_does_not_go_through_the_chain_stub` (run a `dec ecx; jnz` loop of 1000 iterations twice; the second run has `linked >= 1`; assert the guest result matches and that `Cpu::icount` equals the interpreter's); `a_linked_chain_stops_at_the_event_deadline` (copy of `a_chain_stops_at_the_event_deadline_and_resumes_without_losing_instructions` after warm-up so links are patched); `a_store_into_the_linked_destination_page_exits_before_the_stale_block` (variant of `a_chain_does_not_enter_a_block_whose_page_was_invalidated` where source and destination share a page and the source's own store rewrites the destination).
- [ ] **Step 2: Run, expect FAIL.**
- [ ] **Step 3: Implement.** Block layout: `link_entry:` ldr icount, ldr next_event, cmp, `b.cs miss`; ldrb block_exit_requested, `cbnz miss`; `body:`. Out of line at the end of the block: `miss:` (sub icount,1; str icount; store the block's own rip to `Cpu::rip`; `mov x0, 1<<EXIT_COUNT_SHIFT; b exit_ok`; the same sequence as the stub's miss path). `link_slot` emits `nop` (4 bytes, 4-aligned). In `jcc` the pay and the condition branch stay first (host flags are live), then each outcome emits `link_slot(target); mov x1, rip; b chain`. `link_bytes` encodes `b` with the imm26 range check; `unlink_bytes` is `nop`. `CompiledBlock::body_offset` is the offset of `body:`; `Jit::translate` sets `code_addr = base + body_offset`, `link_addr = base`.
- [ ] **Step 4: Run the Task 2 tests plus the whole `jit::` suite, expect PASS.**
- [ ] **Step 5: Run `cargo test --release --workspace`, then boot to the shell with `--verify` and stop.**
- [ ] **Step 6: Commit** `JIT: aarch64 direct chaining for same-page static exits`.

### Task 3: x86_64 emission

**Files:**
- Modify: `crates/uemulator/src/jit/emit_x64.rs` (`chain_exit`, `chain_to`, jcc, block start), `crates/uemulator/src/jit/arch_x64.rs`

**Interfaces:**
- Consumes/Produces: as Task 2. `link_slot` is the 5-byte nop `0F 1F 44 00 00`; `link_bytes` is `E9 rel32`.

- [ ] **Step 1: Port the three Task 2 tests (they are arch-independent; they live in `native.rs` and run on both) and run them under `--target x86_64-apple-darwin`, expect FAIL.**
- [ ] **Step 2: Implement like Task 2 using `x64::Asm` primitives.**
- [ ] **Step 3: Run `cargo test --release -p uemulator --target x86_64-apple-darwin`, expect PASS.**
- [ ] **Step 4: Commit** `JIT: x86_64 direct chaining for same-page static exits`.

### Task 4: measure and document

- [ ] **Step 1: `hack/perf/unpack.sh` three times; sample again; record in the results table.**
- [ ] **Step 2: Update `docs/plans/06-jit.md` (chaining paragraph) and `docs/plans/10-milestones.md`; commit** `Plans: direct chaining`.

---

## Project 2: inline the remaining hot integer instructions

Candidates, from the profile (`shift_rotate`, `flags::compute`, `load_operand`, `write_gpr`, `exec`): rotates (`rol`/`ror`), `adc`/`sbb`, `bt`/`bts`/`btr`/`btc` with register or immediate, `xchg r,r`, `bswap`, `movbe`, `tzcnt`/`lzcnt`/`popcnt`/`bsf`/`bsr`, `cmpxchg` (non-lock), 8/16-bit forms of the existing ALU set. Order is decided by data, not guesswork.

### Task 5: count which instructions reach `helper_exec`

**Files:**
- Modify: `crates/uemulator/src/jit/helpers.rs` (`helper_exec_pair`), `crates/uemulator/src/jit/native.rs` (`JitStats`)
- Test: `native.rs` tests

**Interfaces:**
- Produces: `#[cfg(feature = "jit_profile")]`-free, always-on cost kept near zero: `Jit::helper_histogram(&self) -> Vec<(u16 /*op*/, u64 /*count*/)>` backed by a `[u64; 512]` in `Cpu` incremented in `helper_exec_pair` only when `Cpu::count_helpers` is set; CLI `--jit-stats` prints the top 25 on exit.

- [ ] **Step 1: Failing test** `helper_histogram_counts_non_inlined_ops`: run `adc eax, ebx` three times under the JIT with counting on, expect the `adc` opcode to have count 3.
- [ ] **Step 2: Implement, run, expect PASS.**
- [x] **Step 3: Boot the unpack with `--debug --timeout 19` (the histogram is part of the `--debug` exit dump, not a new flag or API); the top rows are in the table below.**

#### Measured (after direct chaining; first 19 s of the Fedora netboot boot, `--debug --timeout 19`): 329M instructions through the interpreter

| count | instruction |
|------:|-------------|
| 218M | `66 C1 /5 ib` shr r/m16, imm8 (LZMA probability update) |
| 22.7M | `F2 0F38 F7` shrx; 18.8M `0F38 F5` bzhi; 12.1M `66 0F38 F7` shlx; 1.3M shlx r32 |
| 18.1M | `19 /r` sbb r/m32, r32; 2.7M `83 /3` sbb r/m64, imm8 |
| 10.9M | EVEX `66 0F3A 44` vpclmulqdq; 5.6M EVEX `66 0F3A 25` vpternlogq |
| 1.6M / 1.1M | `F3 0F BC` tzcnt / `F3 0F BD` lzcnt |
| ~1M each | pushf (9C), leave (C9), cmpxchg (0F B1), cli (FA), sti (FB), bt/bts/btr (0F BA /4../6, 0F A3/AB/B3), bzhi/bextr variants |

Order of lowering follows from this: **16-bit (and 8-bit) shifts** first (two thirds of all helper calls), then **BMI1/2 shifts and bzhi/bextr/andn/blsr** (vex GPR ops), then **adc/sbb**, then tzcnt/lzcnt/bsf/bsr, then the rest; the SIMD ones belong to Project 3.

### Task 6..N: one lowering per instruction family, in descending count

For each family chosen from Task 5, in this order of steps:

- [ ] **Step 1: Add diff cases in the matching `jit/diff_*.rs` (`diff_alu.rs` for adc/sbb/rotates/bswap, `diff_flags.rs` for flag-producing forms) covering every operand size, register and memory forms, and flag-in/flag-out combinations, using `assert_jit_matches_interpreter`.**
- [ ] **Step 2: Run, expect PASS (still through the helper) so the oracle is known good; then add the lowering in `emit.rs` (`try_inline`) and `emit_x64.rs`, with the flag model of the existing ops (`LazyFlagsOp`, `Gen::live`).**
- [ ] **Step 3: Run the diff tests on both hosts (`--target x86_64-apple-darwin`), `--verify` boot to the prompt, then `hack/perf/unpack.sh`; keep the lowering only if the unpack time or the helper count improves.**
- [ ] **Step 4: Commit** `JIT: inline <family> on aarch64 and x86_64`.

---

## Project 3: SIMD on the hot path

Guests on the Zen 4 model run `crc32` with `pclmulqdq`/`vpclmulqdq` and copy with EVEX loads/stores, so these go through `Cpu::exec` -> `sse_ext`/`evex` generic decode every instruction. Stages, cheapest first, each gated on the unpack time:

### Task S1: dedicated helper for `pclmulqdq`

**Files:**
- Modify: `crates/uemulator/src/jit/helpers.rs`, `crates/uemulator/src/jit/emit.rs`, `crates/uemulator/src/jit/emit_x64.rs`, `crates/uemulator/src/cpu/sse_ext.rs` (extract the multiply into `fn clmul64(a: u64, b: u64) -> u128`, hardware `PMULL` on aarch64 behind `target_feature`, a portable shift-xor loop otherwise)
- Test: `crates/uemulator/src/cpu/sse_ext.rs` tests, `jit/diff_misc.rs`

**Interfaces:**
- Produces: `fn clmul64(a: u64, b: u64) -> u128`; `extern "C" fn helper_pclmulqdq(cpu: *mut Cpu, dst_xmm: u64, src: u64, imm_and_form: u64) -> u64` (status like other helpers; `src` is an xmm index or a guest address when the memory form flag in `imm_and_form` is set); `Addrs::pclmulqdq`.

- [ ] **Step 1: Failing tests:** `clmul64_matches_the_shift_xor_definition` (random pairs, edge cases 0, 1, u64::MAX, bit 63 times bit 63); a diff test per `imm` selector (0x00, 0x01, 0x10, 0x11), register and memory source, plus a faulting memory source (page fault delivered with the right rip).
- [ ] **Step 2: Implement, run, expect PASS; then measure with `hack/perf/unpack.sh`.**
- [ ] **Step 3: Commit** `JIT: dedicated pclmulqdq helper`.

### Task S2: VEX/EVEX 128-512 bit moves, logic and ternary logic without the generic engine

The kernel's `crc32_pclmul` and `memcpy`-style loops are made of `vmovdqu(8|16|32|64)`, `vpxor(d|q)`, `vpternlogd/q`, `vpclmulqdq` on ymm/zmm. Add `helper_vector_fast(cpu, insn_ptr, rip)` handling exactly these opcodes on the register file layout `Cpu` uses (`cpu/xsave.rs` documents it), selected at translate time so other EVEX instructions keep the generic path.

- [ ] **Step 1: Failing diff tests per instruction in `jit/diff_misc.rs` (all widths, mask register and zeroing variants for the EVEX forms, memory operands crossing a page, `{k}` merge masking).**
- [ ] **Step 2: Implement, PASS, measure.**
- [ ] **Step 3: Commit** `JIT: fast path for common AVX-512 moves, logic and vpclmulqdq`.

### Task S3: inline NEON lowering (aarch64 host) for the same set

Only if S1+S2 leave SIMD above ~10% of the busy samples. Inline `ldp q`/`stp q` of the xmm/ymm/zmm lanes in `Cpu`, `eor`, `bsl`/`bif` for ternary logic, `pmull`/`pmull2`. x86_64 host keeps the helper. The tasks mirror S2 with the diff tests unchanged.

- [ ] **Step 1: Re-sample; write the SIMD share in the results table; proceed only if above threshold.**
- [ ] **Step 2: Lower each instruction with its diff test already green; PASS; measure; commit per instruction family.**

### Task S4: decide on hiding features

Only if the unpack is still well over 2x slower than the target after S1-S3: write the options and numbers into this file and ask before changing CPUID (it conflicts with the Zen 4 model contract in `docs/plans/03-cpu.md`).

---

## Results

`hack/perf/unpack.sh`, median of three on an aarch64 host with another emulator job running alongside (so absolute numbers are noisy; the runs within one row agree to 0.1 s).

| step | unpack seconds | commit |
|------|---------------:|--------|
| baseline | 22.1 | |
| direct chaining (aarch64) | 18.8 | 5c669ca |
| shl/shr/sar of 8- and 16-bit operands | 16.8 | 0c4fac1 |
| pclmulqdq on the host's carry-less multiply | 15.7 | 78025cb |
| dead lazy-flag records | 15.5 | b3b972a |
| shlx/shrx/sarx, bzhi, andn, blsr group | 15.05 | 6d3c054 |
| adc/sbb | 14.87 | b4febc2 |
| unmasked EVEX commit by lane | 14.73 | 032a018 |

Total: 22.1 s -> 14.7 s, about 1.5x. The x86_64 backend has every lowering except adc/sbb into memory (checked under Rosetta; not timed).

## What changed from the plan, and what is left

- Project 2 was reordered by the `--debug` histogram, not by the plan's guesses: 16-bit shifts (two thirds of all interpreter calls at the start), then BMI, then adc/sbb. Left in the interpreter: mul (`f7 /4`, 9M calls in 19 s), leave (4M), tzcnt/lzcnt/bsf/bsr, bt*, cmpxchg, pushf, cli/sti, shld, pshufd/pxor/movdqa and the other legacy SSE integer ops, and `vpclmulqdq`/`vpternlogq` (17M calls). Later rounds lowered mul, the bit scans and shld/shrd by immediate (round 2), pshufd (round 4) and the legacy SSE integer ALU and moves; leave, bt*, cmpxchg and pushf are still in the interpreter (round 8's list).
- Project 3 stopped at S1 plus two cheap fixes. The SIMD helpers were 25% of the emulator thread's time because `pclmulqdq` was a 64-iteration bit loop; with the hardware multiply and the lane copy they are a few percent, which does not pay for a dedicated vector fast path (S2) or NEON lowering (S3). S4 (hiding CPUID bits) was not needed and was not done.
- Measured but not built: dropping the link entry's two checks would save about 3% (they could stay only on exits that follow a store); keeping `icount` in a host register across blocks removes a store-to-load chain per block.
- What bounds the rest: guest registers live in `Cpu` memory, so every instruction loads and stores them, and every block pays an `icount` read-modify-write, a link-entry check and a TLB probe per access. Roughly two thirds of the host instructions in a hot block were that bookkeeping. Getting to the next factor means pinning hot guest registers in host registers across blocks (with spills at helper calls and exits) and `icount` in a register: a redesign of the emitters, not another lowering. Round 8b pins rax..rdi on aarch64; `icount` and the other registers stay in `Cpu`.
- Seen on the way: the CLI's terminal-size polling thread wakes about every millisecond (an `ioctl` each time); it is off the emulator thread, so it does not slow the guest, but it burns a core fraction (the CLI's poll is `TERM_SIZE_POLL_INTERVAL`, 200 ms, in `run.rs`, so the millisecond wakeups were something else; not looked into). A workspace `cargo build --release` failed in `uemulator-web` on a macOS host; fixed by e91d999 (`build.rs` passes the wasm-ld link arguments only for wasm32).

## Round 2: the installer's userspace (Debian netboot)

The Fedora initramfs of round 1 is gone from `~/.uemulator`, and its unpack was already nearly all JIT. Round 2 measures the Debian netboot kernel and initrd (`linux`, `initrd.gz` from `quick create --install debian`, copied somewhere stable) from process start to the installer's first curses box (the `lqqqqqqq` of its frame on the serial console), CPU seconds and wall seconds agreeing to 0.01 s because the emulator thread never idles. `--debug --timeout 8` gave 121M instructions through the interpreter at the start, almost all of them glibc's AVX-512 string loops (`kmovd`, `vpcmpeqb` into a mask, `bsf`, `vmovdqu64`, `vptestmb`, `mul`).

| step | boot to installer, s | interpreter calls in 8 s |
|------|---------------------:|-------------------------:|
| round 1 | 11.3 | 121M |
| bsf/bsr/tzcnt/lzcnt, one-operand mul/imul, shld/shrd by immediate | (not timed alone) | |
| AVX-512 moves, ALU, byte compares into opmasks, kmov | 6.6 | 41M |
| write masks and `vpcmpub`/`vpcmpb` predicates | 5.1 | 27M |
| carry-in and condition at a block start from the previous record | 5.0 | |

What the lowerings rest on:

- Flag records. `bsf`/`bsr` record `SzpCfOf` of the source with CF clear (the undefined flags are what QEMU leaves, and the interpreter now leaves the same so it stays the oracle); `tzcnt`/`lzcnt` record the count with CF for a zero source. `mul`/`imul` record CF = OF from the high half.
- AVX-512. Vectors are processed a 128-bit lane at a time through `v0`/`v1` (`xmm0`/`xmm1`), loaded from and stored to `Cpu` per lane; `helpers::vector_lane_offset` maps zmm0-31 to the split register file. One gate per block (CR4.OSXSAVE, XCR0, CR0.TS) sends the first instruction to the interpreter to raise #UD/#NM. A write mask becomes a vector mask through `OPMASK_EXPANSION` and is applied with `bsl` / `pand`-`pandn`-`por`; a masked load reads the whole vector inside the TLB-vouched page (it cannot fault). Masked stores to memory, broadcasts and wider compares stay in the interpreter.
- Diff tests of anything with a memory operand must warm the TLB first (`diff_evex::WARM_TLB`): the first access of a block always runs in the interpreter, and an idempotent instruction run twice hides a fast path that is never taken.
- `rebuild_flags_from_sub` (both backends) and `carry_from_lazy_record` (aarch64): `helper_cond` plus `flags::compute` were a fifth of the emulator thread's samples; a conditional branch that starts a block is the second of two on one compare. The operands are shifted to the top of 64 bits, so SF/ZF/CF/OF come out right and the parity condition keeps the helper on x86-64.

What is left, from a `sample` of the emulator thread at the installer (a third of it outside generated code: page walks in `translate`, `Jit::lookup`, the interpreter for `rep stos`, `cmpxchg`, `pushf`, `cli`, `div`, `bt*`, VEX `vmovdqu`, `kortest`, `vpbroadcastb`): more than half of the samples inside generated code are the shared chain stub (`arch_a64::chain_stub`), the lookup every `ret`, indirect branch and cross-page jump pays: a budget check, a TLB probe of the target page, a jump-cache probe and a validity byte, four dependent loads in different cache lines. The jump cache's size does not matter (14, 16 and 18 bits all give 5.0 s). Two ways to shrink it, neither tried: link cross-page direct jumps and calls with an inline TLB check instead of the stub (same-page ones are linked already), and an inline cache of the last target at each `ret`. Pinning guest registers across blocks (round 1's conclusion) is still the structural item; it was not attempted because every emitter assumes the register file lives in `Cpu`. (Round 8b built cross-page links on both native backends and pinning on aarch64; the `ret` inline cache is still not tried.)

## Round 3: Xen with a PV and a PVH dom0 (2026-11-01)

Workload: the web demo's Xen machine (Edera's Xen 4.22.1-pre `xen.gz` pinned in `hack/web/demo-xen.ref`, Alpine 3.24.3's virt kernel as dom0, the demo initramfs, 512 MiB, 1 vCPU, `dom0_mem=384M,max:384M`), from process start to the dom0 shell's banner, natively (`advanced boot --hypervisor`) and under Node on the WebAssembly build (`hack/wasm/boot.mjs`): `hack/perf/xen.sh pv|pv-iommu|pvh-iommu [native|wasm]`. `pvh-iommu` is `dom0=pvh-auto` with the IOMMU; there is no PVH configuration without it (Xen falls back to PV). `pv`/`pv-iommu` force `dom0=pv`. `xen.efi` was not measured: the pinned image only ships `xen.gz`. Guest time is the host's wall clock, so time-bound phases (calibration loops, the RTC) cost wall time whatever the emulator's speed. The host (M3 Max) had two other emulators at 100% and a load average of 6 to 9 throughout, so only interleaved medians mean anything.

| configuration | before | after |
|---|---:|---:|
| PV, native | 5.64 | 5.65 (5.25 -> 5.12 in quieter interleaved runs) |
| PV + IOMMU, native | 5.77 | 5.59 |
| PVH + IOMMU, native | 4.31 | 3.47 (4.04 -> 3.29 in a quieter run) |
| PV, Node | 23.66 | 20.57 |
| PV + IOMMU, Node | 23.70 | 20.41 |
| PVH + IOMMU, Node | 16.68 | 14.12 |

Seconds, median of three interleaved runs. With and without the IOMMU the boots take the same time: the demo's dom0 has no DMA-heavy device, and interrupt remapping is a handful of table reads per interrupt.

Where the time was (`sample` natively, `node --cpu-prof` on the web build, `--debug`'s interpreter histogram and its new #VMEXIT histogram):

- **A PVH dom0 takes 100k #VMEXITs, nearly all one loop.** Linux's `quick_pit_calibrate` reads PIT channel 2, which Xen does not emulate for a PVH dom0, so every read returns 0xff and `pit_expect_msb` runs its whole 50000 iterations of two port reads, each an IOIO exit. Natively that was 0.52 s at 5.3 us an exit, under Node 1.2 s. Everything else is a few hundred exits (cpuid, a dozen `vmmcall`s, MSRs): nested SVM is not exit-bound here.
- **VMRUN and #VMEXIT flushed the whole soft TLB.** Every exit then refilled Xen's working set, and the guest redid a two-dimensional walk (up to 24 table reads) for every page it touched again. They now swap TLBs instead, keyed by the guest's ASID, nested CR3 and paging registers and honouring TLB_CONTROL and INVLPGA (`docs/plans/03-cpu.md`, SVM): the calibration loop's exit costs 1.7 us natively (0.17 s for the loop) and the loop 0.54 s under Node.
- **Nested walks.** `translate` plus `nested_translate` were 18% of the native dom0 kernel phase. `NestedLeafCache` keeps resolved nested leaves (Xen maps a dom0 with 1 GiB and 2 MiB pages) for as long as the guest's TLB lives; about 4% of the dom0 kernel phase natively, more under Node.
- **Xen waited a second for the RTC.** It reads the CMOS clock by waiting up to a second for update-in-progress to rise, and the RTC never raised it. It now does for the last 244 us of each second (`docs/plans/07-devices.md`); the wait is now until the next second of the machine's clock (0.7 s natively, about 0.4 s under Node, where Xen gets there later).
- **134M `rol r64, imm8` through the interpreter under Node in a PV boot.** Linux's PV start-up runs a hash loop that ends its block with `rol rbx, 25; jmp`; the WebAssembly backend only lowered rotates whose flags a later instruction of the block overwrote. Rotates are now always inline, with CF/OF merged by `helper_set_rotate_flags` when they may be read: the PV dom0's start-up phase went from 10.4 s to 7.5 s under Node, and interpreter calls in the boot from 165M to 25M.

`--verify` (JIT in lockstep with the interpreter) boots both the PVH dom0 behind the IOMMU and the PV dom0 to the shell with no divergence (133 s and 237 s), and `hack/kvm/run.sh` passes (KVM inside the guest on the emulator's SVM, which relies on TLB_CONTROL and ASIDs).

Found on the way: the soft TLB of a nested guest took its write and exec tags from the guest's page tables alone, so after a read cached a page, a store went through without the nested page fault a read-only nested mapping (Xen's log-dirty mode, read-only p2m types) must raise and without setting the nested Dirty bit, and a fetch ignored nested NX. Fixed (`NestedRights`) with tests.

What is left, in order of size:

- **Xen inflating the dom0 kernel: 1.0 s natively, 2.0 s under Node** (the "Building a P[V|VH] Dom0" phase; Xen's gunzip in the JIT). Handing Xen the ELF inside the bzImage instead (`--kernel vmlinux`, which Xen accepts as is) takes the phase to 0.08 s: PVH 3.25 -> 2.35 s and PV 5.0 -> 4.2 s natively, PVH 13.9 -> 12.5 s and PV 21.4 -> 17.7 s under Node. Doing that in the library (inflate a gzip payload with `boot/inflate.rs` when booting a hypervisor) changes what the firmware hands Xen compared with GRUB, needs ~26 MiB more RAM for the boot module, and its cost under WebAssembly is unmeasured, so it is not done; if it is, make it an option the demo turns on.
- **The dom0 kernel itself under Node: 8.9 s of a PVH boot** against 6.2 s for the same kernel without Xen. General JIT speed (round 1 and 2's register pinning conclusion) and the WebAssembly backend's gaps: `mul r64`, `shrd`, 64-bit `imul` with live flags and `cmpxchg` still go through the interpreter (about 10M calls in a boot; round 5 lowered all but `cmpxchg` on wasm), and `Cpu::step_block` itself is 16% of the samples under Node (cold steps and lookups).
- **The RTC wait** (0.4 to 0.7 s): it is up to a second on hardware too; only the phase of the machine's clock decides it.
- **A PV dom0's start-up: 1.8 s natively, 7.5 s under Node** (from Xen's hand-over to dom0's first console line), and natively 45% of it is the rotate flag merge: `helper_set_rotate_flags` and the `flags::compute` it calls for SF/ZF/PF/AF, once per iteration of the `rol rbx, 25; jmp` hash loop (134M times). The same helper serves the WebAssembly backend now. Making the merge cheap (computing the kept flags inline when the previous flag writer is in the same block, or a lazy record that keeps the previous one and overrides CF/OF) is the next step for PV. The x86-64 backend did not lower rotates at all then, so an x86-64 host sent those 134M through the interpreter; it now lowers rol/ror at 32/64 bits the same way, through the same helper (not measured: no x86-64 host; Rosetta would not be representative).
- Native PV start-up measured about 0.05 to 0.1 s (3 to 5%) slower after the nested-leaf-cache commit, in interleaved runs on the loaded host (1.78 s before, 1.80 to 1.91 s after; the nested-rights commit alone is 1.77 to 1.80 s). A PV dom0 never enters SVM, so the cache's code does not run; inlining the walker's no-nested-paging path did not change it, and what is left (the `Cpu` layout shifting with the new `Svm` field) was not pursued. The PV boot is still 0.1 s faster overall natively (the RTC).
- **The wasm block cache flushes once in a PV boot** (76k blocks against `MAX_BLOCKS` = 65536); raising it costs engine memory per instance (the boot peaks at 1.8 GB RSS under Node already). Round 5 raised it to 2^17 with cold-page eviction (`jit/wasm.rs`).
- The IOMMU: per-access cost is now within 2 ns of no IOMMU (`docs/plans/16-iommu.md`); the device lock around every DMA was left alone (nothing here measures it, and the threading rules make it the riskiest part).

## Round 4: SHA extensions for measured boot (2026-11-04)

Workload: with `--tpm` the UEFI firmware measures the kernel and initramfs it boots, hashing them with SHA-256 in guest code (`uemulator-crypto`'s SHA-extensions loop: per 64-byte block 32 sha256rnds2, 12 sha256msg1 on memory, 12 sha256msg2, 16 pshufd, 12 palignr, 4 pshufb). Debian 13's netboot kernel and initrd (51 MB together) with `advanced boot --console serial --append rdinit=/bin/sh`, with and without `--tpm`, timed to "Linux version" (the end of the firmware) and to "as init process", on an M5 Max at a load average of 9 to 18 from other sessions, so only interleaved runs compare.

| session | build | no `--tpm`: Linux version / init | `--tpm`: Linux version / init | `--tpm` overhead to Linux version |
|---|---|---:|---:|---:|
| A, 3 runs | before (SHA through `helper_exec`) | 0.51 / 2.86 | 2.03 / 4.39 | 1.52 |
| A | SHA, pshufd, palignr compiled | 0.51 / 2.89 | 1.06 / 3.53 | 0.55 |
| B, 4 runs | before | 0.54 / 3.02 | 2.05 / 4.55 | 1.51 |
| B | plus pshufb | 0.55 / 2.95 | 1.05 / 3.48 | 0.50 |

Seconds, medians of the interleaved runs of one session. On an idle host the overhead before was 1.4 s.

Before, `sample` put 95% of the hashing in the interpreter (`Cpu::exec`, `exec_two_byte`, `sse_ext`, `decode_op`, `mem_read`, `helper_exec_pair`) and 3% in `sha256_two_rounds` itself: the SHA instructions were never the cost, reaching them was. `helpers::whole_vector` now classifies the SHA extensions plus pshufd, palignr and pshufb (the instructions the loop interleaves with them); the generators load the source (register, or aligned memory through the TLB probe, with `vector_alu`'s interpreter fallback for a misaligned operand, a miss or a failing SSE gate) and either emit a host instruction that computes the same thing (aarch64: `tbl`, `ext`, `sha256su0`, `sha256su1`; x86-64: pshufd) or call `helper_whole_vector`, which applies the interpreter's own function. `jit/diff_whole_vector.rs` runs every form, every immediate, the faults and both hash loops against the interpreter on all three backends.

What is left, in order of size:

- **sha256rnds2 in the helper**: the largest single item of the remaining hashing (`helper_whole_vector` about 20% of it), 4 ns a call for 26M calls. On aarch64 a pair `sha256rnds2 X, Y; pshufd xmm0, xmm0, 0x0e; sha256rnds2 Y, X` is four rounds, which `sha256h`/`sha256h2` compute in one go after a lane shuffle into ABCD/EFGH; fusing the pair in the generator is the next step if measured boot matters more.
- **x86-64 hosts** call the helper for palignr and pshufb (SSSE3) and the SHA extensions (SHA-NI) because the host may lack them; a runtime check (`is_x86_feature_detected!`, as `carry_less_multiply` does) could emit them directly. Not measured: no x86-64 host here.
- **The web build** goes through the helper for every one of these forms; its `--tpm` boot under Node was not timed.
- pblendw (once per block) still goes through `helper_exec`.

## Round 5: the KDE live ISO on the WebAssembly build (2026-11-04)

Workload: `debian-live-13.7.0-amd64-kde.iso` (3.9 GB) under Node 26 on the web build (`hack/wasm/boot.mjs`), 2047 MiB, one vCPU, through UEFI. Two ways in: the ISO's own kernel and initrd booted directly with the ISO as the CD (`--kernel vmlinuz --initrd initrd.img --cdrom ISO --cmdline "boot=live components"`, which gives a console log to time stages with `--mark`), and the real path through GRUB (`--keys` types `c`, then `linux`, `initrd` and `boot` at GRUB's command line once `--keys-after` sees the menu). Times are wall seconds from process start, interleaved pairs on a host with a load of 7 to 10 (other emulators running); single runs spread by about 3 s at 90 s.

Where the time was, at HEAD: the kernel reached systemd in 77 s and SDDM started at 941 s. Natively (the aarch64 JIT) the same boot reached journald in 16 s against 154 s, for the same work (17.5G against 19.3G guest instructions by then): the WebAssembly build ran at 186M guest instructions a second against 1.1G. The userspace part (`live-config`, `ldconfig`, `console-setup`: shell scripts and short-lived processes from a squashfs) is most of the boot.

| step | to journald | to `network.target` (just before SDDM) |
|---|---:|---:|
| HEAD | 153.8 | |
| imul r64 with flags, mul r64, shlx/shrx/sarx, bzhi, 16-bit shifts, movzx from ah, bit scans, shld/shrd, bswap | 146.2 | |
| a cache of 2^17 blocks that recycles invalidated blocks and evicts cold pages instead of flushing | 133.9 | |
| blocks run on past conditional branches | 89.4 (from 125.8 in the same pair) | |
| self-loops as wasm loops | 85.9 (87.0) | |
| deferred flag records | no change (85.3 against 85.0) | 471.5 |
| vector moves | | 440.0 |
| SSE/AVX-512 integer instructions on wasm SIMD, kmovd/kmovq | | 389.3 (438.9) |

End to end, HEAD against all of the above in one interleaved pair (before mulx, which came last): SDDM started at 875.8 s and 409.4 s (2.1 times faster); `Run /init` at 23.8 and 13.2 s, systemd at 94.4 and 47.7 s. Through GRUB (the page's way), `Run /init` at 39.3 and 23.1 s, the GRUB menu at 10.9 and 7.2 s.

What each step rests on, beyond `docs/plans/13-web.md`:

- The interpreter histogram (`--debug`) of the kernel phase was zstd's BMI2 loops: 437M instructions through `helper_exec` in the first 60 s, `imul r64` with live flags (106M), shrx/shlx (142M), bzhi (41M), 16-bit shifts (67M). The aarch64 backend had all of them; the wasm one now does too, except that the high half of a 64-bit product is four 32-bit multiplications.
- The cache: `resets: 6` in 145 s at 2^16 blocks, 447k translations for a working set of about 160k blocks. Recycling dead blocks alone freed 17k (the blocks were alive, not stale); 2^17 with cold-page eviction and 2^18 with neither both stopped the flushes (133.9 and 128.5 s to journald). 2^17 is what is kept: V8 holds about 10 KB per block (Node's RSS 2.7, 3.2 and 3.8 GB at 2^16, 2^17 and 2^18 blocks, with 2 GB of guest RAM), and evicted code only gives its memory back at V8's next GC.
- Block size: with blocks ending at every jcc, the boot's blocks averaged 4.5 instructions, and a block boundary is an indirect tail call into another module instance after a linked exit's checks. Running on past a jcc took them to 10.3 and to 16 guest instructions per block entry, the largest single step.
- A register-only loop runs as fast under wasm as natively (0.38 against 0.36 ns per guest instruction, `jit::diff_tests`-style harness loop of 100M instructions); a loop with a load and a store per seven instructions ran at 1.25 against 0.58. Deferring the flag records took them to 0.29 and 0.86, faster than native for the first, but the boot did not move: its block time is spread over thousands of blocks (50% of it in 2,700 of them), most of them in Liftoff, not in steady loops.
- V8's tier-up: `--wasm-tiering-budget=1000` boots 15% faster (75 against 88 s to journald), `--no-liftoff` is slower (90 s: TurboFan compile time). A page cannot set flags. Liftoff spills every local at each if/else (every memory access has one), so it reloads `cpu` from its frame for every guest register access; what would help is fewer control-flow merges per block or getting warm blocks to TurboFan sooner, neither tried.
- What is left in the interpreter by 400 s (576M instructions, from 964M): adcx (90M), adox (81M) and mulx (78M, inline since), the masked vmovdqu8 loads of glibc's string tails (63M), vpbroadcastb from a general register (16M), div (16M), cmpxchg (12M). Round 8 made the masked loads and vpbroadcastb inline on wasm too.
- The userspace phase sent another 964M instructions through the interpreter in its first 400 s: glibc's AVX-512 string and copy functions (vmovdqu64 loads and stores, kmovd, vpcmpub/vpcmpeqb/vptestmb into opmasks, vpxorq, vpminub) and, later, bignum code (adcx, adox, mulx; most likely host key generation). The moves need only i64 loads and stores; the compares use wasm's fixed-width SIMD, which `Jit::new` probes for.

## Round 6: strategies from a review of every backend (2026-11-21)

A review of all three backends (ranked list of 20 items with code evidence) picked the cheap ones; four were built, each its own commit, on an M-series host at a load of 6 to 10 from other sessions. Boots are wall seconds to a console line, medians of interleaved runs (5 native, 5 or 3 under Node 26). `jit::bench` (`cargo test --release -p uemulator --lib jit::bench -- --ignored --nocapture --test-threads=1`, plus `--target x86_64-apple-darwin` and `--target wasm32-wasip1`) is new: guest loops timed in 4096-instruction slices after a check against the interpreter.

| step | Debian installer | Alpine demo | Xen PV | Xen PVH |
|---|---:|---:|---:|---:|
| base (5246fc8) | 8.07 | 1.64 | 5.43 | 3.64 |
| native blocks run on past a jcc (2192ec4) | 7.80 | 1.58 | 5.26 | 3.59 |
| isb only after another handle wrote code (4bd77fa) | 7.79 | 1.55 | 5.32 | 3.60 |
| memory string instructions do not end a block (29f6eb3) | 7.58 | 1.55 | 5.11 | 3.47 |

The isb step fires as meant (592 barriers in the first 600k block-map lookups of a Debian boot, one per lookup before) but has no effect on wall time measurable here; the review's 2.4% came from samples on the instruction after the `isb`. Native aarch64; Debian netboot to the installer's first frame, the web demo's Alpine to its shell banner, `hack/perf/xen.sh pv` and `pvh-iommu`. Under Node (the wasm backend also gets the cold-block change, 440458f): Alpine 4.59 -> 4.13 s, Xen PVH 8.73 -> 7.83 s, Xen PV 13.26 -> 12.31 s.

Microbenchmarks, ns per loop iteration, base -> final: `rep stosb` of 64 bytes 28.7 -> 19.0 (aarch64), 39.8 -> 26.0 (x86-64 under Rosetta), 42.6 -> 24.4 (wasm); a loop of three not-taken jcc 4.86 -> 4.22 (aarch64), 5.01 -> 4.37 (x86-64). Register, load/store, call/ret and indirect loops are unchanged within noise (Rosetta's spread is up to 20%).

What was found and not built:

- The run loop's exec `translate` was 10% of the Debian boot's busy samples and the page walker 17% with the data-side misses. Neither a 4096-entry TLB nor keeping kernel-half entries across CR3 writes (an experiment standing in for honouring global pages) made a difference visible in two interleaved runs each, so capacity and CR3 flushes look unlikely but are not ruled out; what the misses are is not known yet. Data and code share one TLB entry per slot: `jit::bench`'s `tlb-alias` loop (a jump table 4 MiB from its code) runs at 40 ns an iteration against 4.4 without the alias, every data access evicting the code page's exec tag.
- Per-site indirect branches into the chain stub, cross-page links, pinning guest registers across blocks, lock-prefixed RMW on LSE, VEX moves and compares, a cheaper run-loop round trip (the device lock twice per trip in single-thread mode), and the wasm TLB-miss paths as side exits (Liftoff merges) remain from the review's list. VEX moves and compares were built in round 8, cross-page links and pinning (aarch64) in round 8b.

## Round 7: the soft TLB (2026-11-21)

Round 6 left the page walks unexplained. Counting the misses of a Debian boot (12 s, a probe not kept) said what they were: 8.1M, of which 5.1M conflict misses (the slot held another page; 1.36M of them on instruction fetch, 0.79M of those by a page more than 64 MiB away) and 2.9M refills after the 24.5k flushes, every CR3 write being one. A 4096-entry TLB cut the conflicts to 0.9M, which round 6 could not see because each flush then cleared 256 KiB. So, in one commit (6169460): a flush empties only the slots filled since the last one (`Cpu::tlb_filled`), the TLB has 4096 entries per half, and CR3 writes keep global pages (`TLB_FLAG_GLOBAL`, `flush_tlb_non_global`; 04). 8192 entries were no better than 4096.

Native aarch64, wall seconds, medians of 5 interleaved runs at a load of 4 to 7 (main is 17b3a29): Debian installer 7.19 -> 6.94 (1.036x), Alpine demo 1.51 -> 1.43 (1.056x), Xen PV 4.97 -> 4.90 (1.014x), Xen PVH 3.36 -> 3.24 (1.037x). Earlier A/B runs at a load near 17 put the steps apart: flushing only filled slots alone changed nothing, 4096 entries took Debian from 7.49 to 7.31, global pages on top to 7.13 and Alpine from 1.56 to 1.45. Under Node (3 runs): Alpine 4.20 -> 4.02 (1.045x), Xen PVH 7.73 -> 7.47 (1.035x), Xen PV 12.07 -> 12.06. Why a PV dom0 gains least was not looked into.

Left: code and data still share a slot (`jit::bench`'s `tlb-alias`, now a page 1 GiB above the code mapped in by a 2 MiB entry: 39.6 ns an iteration against 5.8 for the same loop without the alias); a separate exec TLB for the run loop's lookups would end that without touching the inline probes, which read only `tag_r` and `tag_w`. PCIDs are not kept apart, so a CR3 write drops every non-global entry whatever its no-flush bit says.

## Round 8: AVX, AVX2 and the rest of the AVX-512 string forms inline (2026-11-25)

Round 5 found glibc's AVX-512 string functions and bignum code at the top of what a desktop userspace sends through the interpreter under wasm. Measured again on this branch's base (c5f2add), natively (aarch64) with `--debug`'s histogram:

- Debian 13 netboot to the installer (25 s): 29.6M instructions through the interpreter, of them vpbroadcastb from a general register 1.6M, VEX vmovdqu loads 1.2M and stores 1.1M, kortestd 1.0M, VEX vpcmpeqb 0.5M.
- Fedora 44 KDE live (`boot/x86_64/loader/linux` and `initrd` from the ISO, the ISO as a read-only virtio disk, `root=live:CDLABEL=Fedora-KDE-Live-44 rd.live.image`, 4 GiB), the first 240 s, to the login prompt: 455M. `leave` 115M; the legacy SSE integer forms psrldq imm 45M, movq m64, xmm 43M, psrlq imm 31M, pshuflw 11M, movlpd/movhpd 8M, punpckhqdq 7M; EVEX vpbroadcastb r32 22M; cmpxchg 19M; then the AVX tail: VEX vmovdqu 4M, kmov k, r 2.7M, kortest 1.4M, masked EVEX stores 0.9M. The same boot under Node (2047 MiB) gave the same list (445M by the login prompt). Neither boot runs adcx/adox: round 5's bignum load was key generation in the Debian live image, which this one does not do.

So the AVX family was about 35M of the 455M, and the two biggest SIMD items were legacy SSE: those were done too.

What is now inline on all three backends (`helpers::evex_form`, `vex_form`, `vector_shift`, `is_movq_store`):

- VEX.128/256 vmovdqu/vmovdqa/vmovups/vmovaps/vmovupd/vmovapd, vpand/vpandn/vpor/vpxor, vpminub/vpmaxub, vpadd*/vpsub*, vpcmpeqb/w/d (into a vector) and vpmovmskb, on the EVEX lane machinery with no mask. They have their own gate, `Cpu::vex_gate` (CR4.OSXSAVE, XCR0 SSE and AVX, CR0.TS), checked once per block like the others (`vex_gated`); a passed AVX-512 check covers it, the SSE gate does not (it checks CR0.EM and CR4.OSFXSR, which VEX ignores).
- EVEX vpbroadcastb/w/d/q from a general register with merge or zero masking (aarch64 `dup`; x86-64 a multiply by 0x0101... and `punpcklqdq`, SSE2 only; wasm `splat`), and kmov between opmask and general registers at 8, 16, 32 and 64 bits.
- On wasm, EVEX write masks: `push_write_mask` turns a lane's opmask bits into a vector (splat, a swizzle for bytes, AND with each element's bit, compare) for `v128.bitselect`, so masked loads, register moves and arithmetic no longer leave the block. Masked loads read the whole vector inside the TLB-vouched page, as natively; masked stores to memory stay in the interpreter everywhere (fault suppression on the elements a mask drops).
- Legacy psrlq/psllq/psrldq/pslldq by an immediate (aarch64 `ushr`/`shl`/`ext` against zero, x86-64 the guest's own SSE2 instruction, wasm i64x2 shifts and `i8x16.shuffle` against zero; counts of 0 and past the width are decided at translation) and movq xmm/m64, xmm.

`jit/diff_vex.rs` runs every form against the interpreter over `diff_evex`'s register fillings (masks of none, all and random bits, bits above the element count), page-end and unmapped operands, misaligned aligned moves (32 bytes for VEX.256), each gate failure, every order of a legacy, a VEX, an EVEX and an opmask instruction in one block under each state that fails some of them, and the encodings the interpreter raises #UD for; `the_lowered_forms_run_without_the_interpreter` counts what reaches the interpreter after a TLB warm-up, so a fast path that is never taken fails (checked by adding a masked store to its list).

`jit::bench` has four glibc-shaped loops over 4 KiB (ns per iteration, base -> this branch, a load of 6 to 30 from other sessions):

| loop | aarch64 | x86-64 (Rosetta) | wasm (Node 26) |
|---|---:|---:|---:|
| avx2-strlen (vpcmpeqb, vpmovmskb) | 30428 -> 639 | 20911 -> 471 | 42347 -> 394 |
| avx2-memcpy (vmovdqu load and store) | 51735 -> 450 | 26552 -> 381 | 56700 -> 490 |
| evex-strlen (vpcmpeqb k, kmovq) | 257 -> 245 | 368 -> 317 | 331 -> 300 |
| evex-memchr (vpbroadcastb, kmovq k, r, masked vmovdqu8 tail) | 435 -> 250 | 525 -> 308 | 844 -> 302 |

A VEX instruction in the interpreter cost 250 ns or more: `exec_vex_vector` copies the whole vector register file for its snapshot and runs each 128-bit lane through the legacy kernel.

Boots (native aarch64, interleaved, medians):

- Debian installer, 7 pairs at a load of 5 to 10: 6.45 -> 6.07 s (1.06x).
- Fedora KDE live, the emulator's CPU seconds when `Permit User Sessions` finishes (wall time to the login prompt is not usable: some boots wait minutes in plymouth or a 2-minute firewalld job, guest timeouts on the wall clock): 3 interleaved pairs, base against this branch, 157.5/143.0, 120.7/114.1 and 110.0/106.1 s as the load fell from 21 to 6 (medians 120.7 and 114.1, 1.06x; the pairs say 1.04 to 1.10x). Instructions through the interpreter in the first 240 s: 455M -> 304M.
- Fedora KDE live under Node (wasm), to `Permit User Sessions`: 282.1 and 260.4 s for the base against 263.5 and 243.0 s (two interleaved pairs at a load of 4 to 6, the order swapped between them; 1.07x on the means, and the guest's own waits are in these).

Left, in order of size (Fedora, natively, after this round): `leave` (115M; not a vector instruction, but the largest single item, and cheap to lower), cmpxchg (19M), pshuflw (11M), movzx r32, r/m8 (12M, a form the generators refuse), bt (9M), div (9M), punpckhqdq (7M), movlpd/movhpd (8M), kortest (1.4M; it writes ZF and CF and clears the other arithmetic flags, which needs an eflags store the lazy-flag model has no inline path for, and the register-pinning work touches the same state), masked EVEX stores (0.9M; a per-element store with fault suppression), adcx/adox (not in these boots). `Cpu::dump` panicked with `ram::out_of_range` on the wasm build with 3072 MiB of RAM (2047 MiB worked): its kernel-log scan viewed all of low RAM as one slice, and a wasm32 slice is at most 2 GiB. The scan now walks RAM in views of at most `ram::MAX_VIEW_BYTES`.

## Round 8b: pinned registers (2026-11-25)

Two items left from round 6: guest registers in host registers across blocks, and direct links between pages. Design in `docs/plans/06-jit.md` ("Pinned guest registers", "Cross-page links"); main is c5f2add.

- **aarch64: rax..rdi live in x8..x15** for as long as generated code runs, through chained and linked blocks. `load_gpr`/`store_gpr` become moves (Apple cores rename those away) and byte/word writes a `bfi` into the host register, so the store-to-load chain through `Cpu::gpr` on every instruction is gone for those eight. Every way out of generated code stores them and every helper stub and memory thunk reloads them after Rust ran. r8..r15, lazy flags and `icount` stay in `Cpu`: one free register is left (x17; x16 is the call target, x18 is reserved on Apple, x19..x28 have roles), and `icount` in a register would touch the chain stub, link entries and every helper's prepayment. Enforced by the assembler (`Writes`, `Asm::reserve`, `Stub`), so a lowering from another branch that uses x8..x15 as scratch or calls Rust directly fails every test that compiles it.
- **x86-64 and WebAssembly pin nothing.** x86-64: every register has a role and ALU instructions take the `Cpu` slot as an operand; not measurable here anyway (Rosetta). WebAssembly: blocks are separate modules, and locals within a block were measured to make no difference (`13-web.md`).
- **Cross-page direct links on both native backends**: an exit to a fixed address in another page probes the exec TLB for the target page and takes its link slot when the host page matches the one the link was made for (a 64-bit word written once), so remapping or flushing the target page sends it back through the chain stub. Linked at translation when the translating vCPU's exec TLB has the target page, otherwise when a block is next found or made at the target's virtual address. The WebAssembly backend keeps same-page link cells.

Native aarch64 (M-series), wall seconds to a console line, medians of interleaved runs of three builds (main, pinning alone at 6db3a55, both). The host had other emulators and builds running throughout: load average 8 to 31, single runs spread up to 3x, so only the medians and only differences above a few percent mean anything.

| workload | main | pinned | pinned + cross-page |
|---|---|---|---|
| Debian netboot installer, first frame (`--firmware none`, 6 runs, load 8-12) | 6.59 | 5.60 (1.18x) | 5.49 (1.20x) |
| Same, an earlier set (5 runs, load 12-31) | 7.05 | 6.55 | 6.31 |
| Alpine 3.14 virt kernel + netboot initramfs to "Mounting boot media" (7 runs, load 14-19) | 1.63 | 1.37 (1.19x) | 1.40 |

`jit::bench`, main against both changes, medians of 7 interleaved runs at load 16 to 22, ns per loop iteration: register 2.06 -> 1.15 (1.79x), branchy 4.20 -> 3.22 (1.31x), load-store 1099 -> 1038 (1.06x), far-jump (new: `jmp` to another page and `jnz` back) 3.61 -> 2.55 (1.42x), call-ret, far-call, indirect and tlb-alias within 2% either way, rep-stos 18.9 -> 19.7 (0.96x: `rep stos` runs in the interpreter, and every `helper_exec` now stores and reloads eight registers around it). A first set with pinning alone (5 runs, load 16-18) had register 1.64x, branchy 1.32x, load-store 1.04x.

Cross-page links show up in the far-jump loop but not measurably in the boots: what they replace is the stub's jump-cache probe and validity byte, while the TLB probe stays, and returns and indirect branches (most of the stub's traffic in round 2's profile) still take the stub. Not measured: the WebAssembly build (unchanged), Xen (the demo artifacts were not on this host; round 3 counted 134M `helper_set_rotate_flags` calls in a PV boot, each of which now stores and reloads the pinned registers, so a Xen PV boot is where a regression would show first), and how many cross-page exits stay unlinked because their target was neither in the TLB at translation nor reached through the run loop afterwards (a target the chain stub keeps finding in the jump cache never comes back to be linked).

`--verify` (lockstep JIT against interpreter, unchained, so the pinning and not the links) ran the Alpine kernel above for 600 s through the initramfs to its emergency shell without a divergence. Under Rosetta (x86-64 backend) the suite passes alone; in mixed runs on the loaded host the `machine::suspend` tests time out on main and on the branch alike, and two `jit::diff_hazards` cases failed once each in about ten mixed runs of the branch (none in seven of main, none in six runs of the module alone). Those snippets have no cross-page exit, so their x86-64 code is the same as main's; it looks like the Rosetta translation-cache staleness `mod.rs` describes, but that was not proven.

## Round 9: the interpreter fallbacks, measured and lowered on every backend (2026-11-27)

Goal: send as few guest instructions through `helper_exec` as possible, on all three backends. `--debug`'s histogram now also keys LOCK, a ModRM memory operand and a 67 prefix (register and memory forms of one opcode are lowered apart) and prints the share: `instructions through the interpreter: N (M per million retired)`. Native aarch64 numbers, base 8881609, on a host at a load of 4 to 9 from other sessions:

| workload | fallbacks before | after | per million retired, before / after |
|---|---:|---:|---:|
| Debian 13 netboot to the installer, 1 vCPU, 40 s | 25.4M | 5.9M | 3369 / 778 |
| Same, 4 vCPUs, 30 s (vCPU 0) | 27.1M | 3.0M | 7176 / 1167 |
| Debian live 13.7 KDE to sddm, 1 vCPU, 300 s | 649M | 80M | 6547 / 807 |
| Same, 4 vCPUs, 300 s (vCPU 0) | 161M | 28M | 6790 / 976 |
| WebAssembly build (Node 26), Debian netboot to the installer | 15.2M | 3.2M | 2989 / 626 |

What was at the top before, and is now inline on aarch64, x86-64 and WebAssembly (`jit/diff_coverage.rs` holds a differential case and a "reaches no interpreter" check for every form, both run on all three):

- movzx/movsx from ah..bh (128M in the KDE boot; the native generators refused the form), adcx/adox (176M) and mulx (81M; only wasm had it), movd/movq between xmm and general registers (41M), div/idiv (19M), cmpxchg (16M), bt/bts/btr/btc, pause, rdtsc/rdtscp, pushf, sti, leave, xchg, xadd, bswap, kortest/ktest, cmpxchg16b, rdpkru, mov r/m,sreg, cld/std, vzeroupper, and the swapgs/clac/stac/cli group on wasm.
- Instructions that read or replace single flags (adcx/adox chains, bt*, pushf, cmpxchg16b) resolve the lazy record into `Cpu::eflags` once (`helper_materialize_flags`, skipped while `lazy_op` is already `Eflags`) and then work on its bits; a bignum chain of adcx and adox pays for that once.
- LOCK forms and xchg with memory: on aarch64 with threads an exclusive load/store loop (`ldaxr`/`stlxr`, `ldaxp`/`stlxp` for cmpxchg16b), on x86-64 the host's own locked instruction, and plain loads and stores where one vCPU runs at a time (one vCPU, time-sharing, the web build). A misaligned operand goes to the interpreter: it cannot be exclusive on the host and is a split lock, which raises #DB under DEBUGCTL.BLD as Linux sets it. `cpu::smp_tests` fail when the exclusive loop is replaced with a plain load and store (checked).
- SSE: `helpers::whole_vector` now also classifies the SSE2 integer family `vector_alu` leaves, pshuflw/pshufhw, pblendw and movhlps/movlhps, which all three backends send through `helper_whole_vector` (no decode, no dispatch); `helpers::partial_move` covers movss/movsd/movlps/movlpd/movhps/movhpd and movq xmm, xmm/m64.
- Instructions an SVM guest's host may intercept (pause, rdtsc, pushf) go to the interpreter while `Svm::guest` is set. rdtsc prepays `icount` like the helper path, so the virtual clock reads the same. sti ends its block with an exit to the run loop, not a chain, so a pending interrupt is taken once the shadow passes.
- Register forms with a 67 prefix (compilers pad with it: 2M `addr32 inc` in the KDE boot) are lowered like those without.

Found on the way: with threads (`ordered_memory`) the aarch64 TLB probe sent every access that was not naturally aligned to the interpreter, because `ldar`/`stlr` need alignment; that included 16- to 64-byte vector loads and stores, which are plain `ldr q`/`stp` with a barrier and take any alignment. glibc's string functions load unaligned vectors all the time: 14M fallbacks in 30 s of a 4-vCPU Debian boot. The check now only applies up to 8 bytes, and the partial moves use plain accesses with barriers too.

Wall time (interleaved, medians): Debian installer to its first frame natively 4.38 -> 4.09 s (5 pairs, 1.07x); the WebAssembly build 11.5 -> 11.4 s (2 pairs, the same). The KDE boots are guest-timeout-bound: in the same 300 s the 4-vCPU boot's vCPU 0 retired 28.3G instructions after against 23.7G before (1.2x). A `--verify` lockstep run of the Debian installer (1200 s, to the installer's screen) and of the Alpine netboot (to its init exiting, as on the base build) found no divergence.

What is left, in order of size (the KDE boot after, natively):

- rep stos/movs (17M): since round 10 inline up to 512 bytes within a page; longer ones stay in the interpreter's bulk path (`Cpu::rep_bulk`), which is faster for them.
- EVEX vpcmpeqd and vptestmd into an opmask (12M): only the byte forms are inline; the dword ones need the element mask gathered per backend (`EvexKind` grows a variant every generator must handle). VEX vpcmpgtb (3M) needs a signed compare in `VectorOp`.
- Scalar SSE floating point (cvtsi2sd, comisd, addsd/mulsd/subsd, andpd: about 15M): exact MXCSR flags and #XM delivery; `31-host-fpu.md` has the host-FPU plan.
- syscall/sysret and iretq (about 5M): privilege and segment changes; they end blocks anyway.
- lock bt* with a register offset: rare, left to the interpreter (LOCK on byte and word operands is inline since round 10).
- jrcxz (0.4M; since lowered on every backend, with popcnt, `rol/ror r/m16, 8`, shld/shrd by CL and bextr, and crc32, on WebAssembly since round 10), masked EVEX stores and broadcasts from memory, VEX/EVEX shifts by an immediate (vpsrld, under 1M each).

## Round 10: the rest of the non-vector gaps (2026-12-13)

Inline now on all three backends (`jit/diff_coverage.rs` has a differential case and a "reaches no interpreter" check for each, and the hardware corpus runs on all three):

- LOCK forms and xchg/xadd/cmpxchg with memory at byte and word size (`helpers::rmw_operand_size`): the `b`/`h` LSE atomics or `ldxrb`/`ldxrh` loops on aarch64, the host's byte and word locked instructions on x86-64. `cpu/smp_tests.rs` `byte_and_word_counters_shared_through_locked_instructions_lose_no_update` fails when either aarch64 form is made non-atomic (checked).
- No `dmb ish` after the acquire-release LSE atomics on aarch64 (the QEMU fork's F-794/F-797 herd7 result; `caspal` keeps its barrier). `cpu/smp_tests.rs` `locked_instructions_order_an_earlier_store_before_a_later_load` is a store-buffering canary: it catches a relaxed atomic in about one run in three, and an Apple core never showed the outcome with every barrier dropped.
- 16-bit popcnt, rol/ror by imm/1/cl at 8 and 16 bits, and crc32 on WebAssembly (slicing-by-4 tables; i64 arithmetic with a wrap per byte was slower than the interpreter's loop).
- Forward `rep movs`/`rep stos` with 64-bit addressing, all or nothing: when all rcx elements fit in the destination (and source) page and in `helpers::INLINE_REP_MAX_BYTES` (512), else the whole instruction goes to `Cpu::rep_bulk` as before, so the interpreter's slices fall where they did. aarch64 and WebAssembly loop 8 bytes a step (element by element for a copy less than 8 bytes below its destination), x86-64 runs the host's own string instruction. The cap comes from the 4 KiB benches: an element loop took 1.1 us a page against `rep_bulk`'s 67 ns, 8-byte steps 160 ns, and under Rosetta the host `rep movsb` 1.1 us against 0.12.
- Found on the way: the WebAssembly inc/dec memory RMW computed the carry it keeps from the fused flags after its load had overwritten their operands.

`jit::bench`, medians of three interleaved runs against the base (7492bd7, which had none of this or the earlier rounds' popcnt, crc32 and LSE work), ns per iteration:

| bench | aarch64 base / new | x86-64 (Rosetta) | WebAssembly (Node) |
|---|---|---|---|
| crc32 (4 crc32 r64) | 73.4 / 4.6 | 98.4 / 9.3 | 99.7 / 31.5 |
| lock-narrow (lock inc byte, lock xadd word, lock or byte) | 78.7 / 4.0 | 100.3 / 24.1 | 103.6 / 10.8 |
| lock-ordered (lock xadd dword, lock inc qword, threads' ordering) | 6.8 / 3.5 | 22.0 / 22.5 | 11.1 / 10.4 |
| popcnt-word (2 popcnt r16) | 37.4 / 5.1 | 45.7 / 11.6 | 42.3 / 7.8 |
| rotate-narrow (2 word, 2 byte rotates) | 81.1 / 13.8 | 118.8 / 48.3 | 105.3 / 20.5 |
| rep-movs (64 bytes) | 23.7 / 5.4 | 34.4 / 20.4 | 31.1 / 6.5 |
| rep-stos (64 bytes) | 21.2 / 5.0 | 28.7 / 19.8 | 26.6 / 4.9 |
| rep-movs-4k | 77.5 / 77.1 | 122.5 / 123.5 | 100.3 / 103.4 |
| rep-stos-4k | 67.4 / 66.5 | 113.5 / 110.0 | 82.8 / 83.7 |

lock-ordered on aarch64 is the exclusive loop with its `dmb` against one LSE atomic without one, both changes at once; x86-64 and WebAssembly run it as before. The x86-64 rep-4k and WebAssembly crc32 numbers are after the cap and the slicing (first measured at 1127 ns and 113.6 ns).

Wall time: the installed Alpine disk with 4 vCPUs, UEFI to the login prompt, 7.29 -> 6.75 s (3 interleaved pairs, medians, 1.08x). A `--verify` lockstep run of the Alpine netboot kernel and initramfs to its init exiting (no boot media) found no divergence.

## Round 11: the persistent translation cache (2026-12-13)

`40-jit-persistence.md`: blocks kept between runs, keyed by their guest bytes and relocated on load. Native CLI on aarch64, wall seconds to a console marker, medians of five interleaved runs:

| boot | no cache | cold (recording) | warm | hit rate |
|---|---|---|---|---|
| Alpine web demo to its shell banner | 1.07 | 1.08 | 1.02 | 84% (99.9% with `nokaslr`) |
| Debian netboot installer to its first dialog | 4.51 | 4.74 | 4.76 | 85% (runs spread 3.6 to 5.3 s) |

Xen's demo: 99.8% hits and no gain (bound by Xen's waiting). Recording costs nothing measurable; a warm hit saves 1 to 2 us over compiling, so translation is a few percent of a native boot here, and what is left of a warm boot is running the code. On the WebAssembly build our generation is 4% of a boot and V8's compile, which a page cannot persist, 10%; what a warm run can skip there is the interpreted warm-up before a block compiles, so its cache keeps which code got hot (`jit/wasm_persist.rs`). `hack/wasm/boot.mjs`, medians of interleaved runs:

| boot (wasm) | no cache | cold | warm | hits |
|---|---|---|---|---|
| Alpine demo, compile worker | 2.80 | 2.73 | 2.82 | 17,264 of 21,374 loaded |
| Alpine demo, no compile worker | 4.01 | 3.82 | 3.81 | 11,496 of 14,143 |
| Debian installer to its first dialog | 13.35 | 14.11 | 14.25 | 37,443 of 44,434 |

No difference beyond the runs' spread, so the page keeps it off by default (`?jit-cache=MIB` turns it on).

## Round 12: Windows 11's page zeroing and 16-bit cmov (2026-12-16)

Booting the Windows 11 ISO to Setup sent 233M instructions through the interpreter in 65 s: `movntdq` 168M (Windows zeroes pages with it), `cmova r16` 35M, `movntdqa` 7.2M, other 16-bit cmovs 4M. `movntdq` and `movntdqa` are now aligned vector stores and loads in `helpers::vector_move`, and 16-bit `cmovcc` is lowered on all three backends (in 32-bit code too). Measurements, the phases of the boot and what is left (CR8 moves, straddling blocks, the installed system's SVM question) are in `44-windows-11.md`, "Boot time".

## Round 13: Windows 11's first boot: MMX, exact zeros, CR8, eviction (2026-12-16)

The first boot of an installed Windows 11 went through the interpreter for CR8 moves, MMX and legacy float arithmetic with a zero result, and threw the whole code buffer away every 14 s. MMX moves, lane arithmetic, `punpckl*` and `pshufw` are compiled on all three backends; zero results that are exact by construction pass the float value checks; a CR8 move no longer ends its block; a full buffer evicts its oldest segment instead of flushing. Interpreter instructions went from 4508 to 2683 per million retired. Eviction ties the flush on time (a fifth fewer compiles, worth about 4% by the profile) at 480 and 960 MiB, and a generational split did no better; the buffer's size is what moves the boot (960 MiB, about 40 s sooner). Measurements and what is left are in `44-windows-11.md`, "Fallbacks and the code buffer, second round".

## Round 14: aarch64 block code, flags and the TLB probe (2026-12-16)

Measured on an Alpine benchmark rather than a boot: the 3.14 virt kernel and netboot initramfs (`--firmware none`, 1024 MiB) to the emergency shell, then six commands timed from the host: a 300k-iteration shell loop, `gzip -6` of 48 MiB of zeros, `md5sum` and `sha1sum` of 24 MB of random data, `gzip -1` and `gunzip` of that, a file-system walk, and an awk loop of 1.5M iterations. A `sample` profile of the awk loop put 73% of the vCPU thread in generated code, 18% in `flags::compute` and another 6% in the two helpers calling it; counting showed busybox's `bt` + `jb`/`jae` behind most of it (195M condition evaluations from an `Eflags` record, 165M materializations).

- **The flag stubs compute in aarch64** (27a07aa). `cond` and `materialize_flags` evaluate add, sub, logic, inc, dec, `SzpCfOf` and `Eflags` records at every size in the prologue with integer ops and a nibble parity table; adc, sbb and anything unknown still go to Rust. `the_flag_stubs_match_compute_for_every_record` runs both against `flags::compute` on every op, size, boundary operand pair and condition.
- **One `ldp` for the TLB tag and addend** (3da3e41). `TlbEntry` is `{tag_r, addend, tag_w, tag_x}`, so a read probe loads tag and addend together and a write probe the addend and tag; the separate addend load after every hit is gone. Memory operands read a pinned base or index register in place instead of copying it first.
- **Register-only flag records are deferred** (869af37, fixed in cf8dcf2). The record of an ALU instruction whose operands are pinned registers or a constant stays in the generator (`Gen::pending_flags`) and is stored only when something can read it: a call out, a write to a register it names, a reader, a block exit, or the start of any out-of-line path, which carries the record as it was where it branched. Most are replaced by the next ALU instruction first. Only instructions `keeps_pending_flags` lists run with one pending.
- **Those instructions run on the pinned registers** (46e7bdd): `adds x8, x8, x14` instead of copying both operands through x0 and x1 and back. Not measurable on its own (within noise); it is what the deferral makes possible.
- **`bt` leaves its flags live** (5d87b5c). The bit tests materialize the flags and replace CF; the host NZCV now gets the result as a `subs` would leave it, so a following `jb`, `jae`, `jz` and so on test it in place (parity still goes through the stub). Moved to `diff_flags`' full matrix. awk 0.94x, the condition stub left the profile.

Wall seconds, medians of three interleaved runs of the first and last builds, load average 8 to 38:

| workload | before | after |
|---|---|---|
| shell loop | 3.23 | 2.55 (1.27x) |
| gzip -6 of zeros | 0.99 | 0.90 (1.10x) |
| md5sum + sha1sum | 1.66 | 1.56 (1.06x) |
| gzip -1 + gunzip | 3.17 | 2.90 (1.09x) |
| awk loop | 6.20 | 4.97 (1.25x) |
| total | 15.33 | 12.93 (1.19x) |

QEMU 11.1's TCG (`-accel tcg,thread=single -cpu max`, same kernel and commands, one run in the middle of the round) took 23.36 s in total, awk 10.99 s: 1.5x slower than this JIT before the round and 1.8x after it.

Tried and dropped, each measured interleaved against the build before it:

- A `br` per call site instead of the chain stub's shared one (the stub returning the target): no difference. The stub's cost is its dependent loads, not prediction.
- The cross-page link check inline at every exit, as return landings already do: shell loop 1.2x slower, awk unchanged. Busybox's blocks mostly end in a `jcc` with both sides on other pages, and the extra ten instructions twice per block cost more than a `bl`/`ret` to one hot stub.
- Materializing inline from live host flags (no stub call) before `bt`: awk within 1%. Most of its materializations are of a record left by the previous block, where nothing is live.

After the round the awk loop's generated-code time is 75% in blocks, 9% in the materialize stub (those block-start `bt`s), 9% in the cross-page check and 7% in the chain stub. Each further step of the kind above is worth a few percent. What would be worth more is structural: `icount` in a register (every block entry loads it and `next_event`, every exit stores it), r8..r15 pinned (needs the slow-path roles of x22..x28 moved to frame slots), and fewer TLB probes, which are still about nine instructions per memory access (a load and a store to the same address probe twice; a write-half hit could serve both).

`--verify` on the Alpine kernel found one bug in the deferral (a `pop` pair whose TLB miss fallback never stored a record its inline path flushed: cf8dcf2, with a test). Rerun with the fix, it booted through the initramfs to the emergency shell without a divergence. The x86-64 backend's tests under Rosetta (15,873) and the WebAssembly corpus (1,194) pass with the reordered `TlbEntry`; they share no generated code with this round otherwise.

## Round 15: what block code spends its time on (2026-12-16)

Same benchmark as round 14. A `sample` profile mapped onto the code pages it hit (dumped from the running process with lldb), each host instruction classed by what it does. awk loop: prologue stubs 25%, TLB probes 23%, loads and stores of r8..r15 in `Cpu` 7%, `icount` 6%, flag records 5%, the exit-request byte 1.4%. `gzip -1` + `gunzip`: TLB probes 48% (much of it the wait on the guest access, attributed to the probe's instructions), `icount` 8%, flag records 8%, r8..r15 under 1%.

- **The entry checks are not worth a register.** A build without the `block_exit_requested` load and branch at every linked entry measured 12.50 s in total against 12.54 s (noise), and `icount` is 6 to 8%, so the round 14 idea of keeping it in a register and folding the exit request into `next_event` is not worth what it costs every stub.
- **r12..r15 are pinned** in x22, x23, x27 and x28 (`emit::PINNED_RUNS`), whose slow-path roles moved to frame slots. Compilers keep loop variables in the callee-saved registers; awk's hot blocks touch r12, r13 and r15 most. awk 4.84 s to 4.63 s (1.04x, medians of three interleaved), everything else unchanged. r8..r11 stay in `Cpu`: no host register is left.

Tried and dropped:

- **One probe for a read-modify-write**: the load probes the write tag and keeps the host address in x7 for the store, which falls back to its slow path when the load took its own (a zeroed x7). Every test passed; the benchmark did not move (awk 4.68 s against 4.69 s, the rest equal). The probe's share of the profile is latency, not instruction count: the samples land on the instruction after each guest load, which waits on `ubfx`, `add`, `ldp` of the TLB entry and only then the load itself, and a second, independent probe runs alongside that chain on an M3 for nothing. The hot gzip instruction it was aimed at turned out to be a `dec dword [rsp+0x14]`, which the inc/dec lowering emits anyway.
- **Reusing a probe's addend within a block**, bounded before building it: in the dumped hot pages, probes whose base register an earlier probe of the same block used, unchanged since, carry 31% of gzip's probe-and-access samples and 9% of awk's. Reuse would shorten their chain by the TLB load but not the guest load, so a few percent on gzip and nothing on awk.

What is left is not in the instructions of a block. On awk-like code about 30% is block transitions (chain stub 7%, cross-page check 9%, flag materializations at block entry 9%, `icount` 6%), which only compiling larger regions than a page-bounded block removes; on gzip-like code it is the soft TLB's dependent load before every guest access, which only a host-MMU-backed guest address space removes.

## Round 16: what still ran out of line on the plan 45 rows, on an x86-64 host (2026-12-18)

The plan 45 guest and harness (`hack/perf/tcg`), on an x86-64 Linux VM (4 cores of a Xeon at 2.3 GHz with AVX-512 and SHA-NI, no hardware performance counters). Each row was booted with `--debug` for its interpreter fallbacks by opcode and profiled with `perf record` attached between its `BEGIN` and `END` lines, with the JIT's code region dumped mid-row so the hot generated code could be disassembled. Times are host wall seconds for the row alone (uemulator only), medians of interleaved rounds against main.

`helper_exec` was no longer where the time went. Every row interpreted about 0.85M instructions, the same as booting to the benchmark (`clac` with AC translations cached, `iretq`, `syscall`/`sysret`, `invlpg`, `swapgs` with a TLB, XSAVES/XRSTORS, `rdfsbase`), each costing about 150 to 300 ns. Only shell-text had more: 11M x87 instructions from musl's float parsing, 1.45M `addsd xmm, m64` and 0.48M `cvttsd2si`. The out-of-line cost was in dedicated helpers the histogram cannot see, and in long inline sequences:

| row | where its time went | share |
|---|---|---:|
| openssl sha256 | `helper_whole_vector` (SHA-NI) and the interpreter's `pshufb` behind it | 52% |
| openssl aes-256-cbc | `flags::compute` + `helper_cond`: CF for AES-NI's `dec` loop counter, ZF after `dec dword [mem]` | 31% |
| cpu-int, aes-128-ctr, chacha20 | the same, plus `helper_set_rotate_flags` | 10-11% |
| cpu-fp | generated code: about 20 vector instructions per scalar op proving the host-exact domain, and `movsd` loads through general registers into `Cpu` (a failed store forward on the next read) | most |
| memset, memcpy | one host copy per guest page in `rep_bulk` | about 30% |
| fork+exec | kernel `rep movs`/`stos` element by element (`string_iterations`, `mem_write`) | 6% |

What was built, in four PRs. Each has differential cases against the interpreter and a mutation check showing they fail without it:

- **x86-64: the whole-vector forms as host instructions** (#55). SHA-NI, `pshufb`, `palignr`, `pshufd`, `pshuflw`/`pshufhw`, `pblendw`, `movhlps`/`movlhps` and the SSE2 integer forms are each a host instruction with the guest's own encoding. Where the host has the extension, the generator runs that instruction on copies taken through the vector cache. aarch64 already ran all of these except `sha256rnds2` and SHA-1.
- **x86-64: more flag questions inline** (#66).
  - CF from a logic, inc, dec or `SzpCfOf` record.
  - ZF/SF from any record but `Eflags`.
  - A rotate's CF/OF merged inline after a logic, `SzpCfOf` or `Eflags` record, on aarch64 too.
  - `not` and `bswap` count as leaving the flags alone, so MD5's `rol; not; or` drops its merge on every backend.
- **x86-64: the host's MXCSR flags instead of the float domain** (#61).
  - Under the default rounding without DAZ or FTZ, the host's add/sub/mul/div/sqrt/min/max and conversions to integer are the guest's, bit for bit.
  - A `stmxcsr` afterwards keeps the result when every host flag is one the guest already has set and masked. Otherwise the instruction falls into the old domain-checked path, which decides as before.
  - `movss`/`movsd`/`movq` loads and register merges now go through the vector cache.
- **Kernel `rep` strings and `clac`** (#62), on every backend:
  - `rep_bulk` copies across guest-physically contiguous pages, up to the 32 KiB slice.
  - It no longer steps aside for bus-lock detect alone. Linux enables `DEBUGCTL.BLD`, and a `rep` string resumed with RF after a #PF ran its whole slice one element at a time under `step_debug`.
  - `forget_ac_translations` visits only the words of `tlb_needs_ac` in use.

| row | main | after | PR |
|---|---:|---:|---|
| openssl sha256 | 3.43 | 1.28 | #55 |
| openssl aes-256-cbc | 3.70 | 2.00 | #66 |
| openssl aes-128-ctr | 2.07 | 1.84 | #66 |
| cpu-int | 3.40 | 2.77 | #66 |
| cpu-fp | 2.71 | 1.76 | #61 |
| vec-sse2 | 3.74 | 3.23 | #61 |
| memset 64 MiB x 320 | 2.54 | 1.45 | #62 |
| memcpy 64 MiB x 320 | 5.96 | 4.54 | #62 |
| fork+exec x 1500 | 4.25 | 3.94 | #62 |

All four together (the PR branches cherry-picked onto main in that order, which they do cleanly), every row, medians of 3 interleaved rounds. This run shared the VM with one single-threaded test job, so the memory rows gained less than in #62's own run:

| row | main | all four |
|---|---:|---:|
| gzip -6 compress | 4.63 | 4.75 |
| gzip decompress | 1.50 | 1.45 |
| openssl sha256 | 3.35 | 1.13 |
| openssl sha512 | 1.29 | 1.28 |
| openssl aes-256-cbc | 3.74 | 2.09 |
| openssl aes-128-ctr | 2.04 | 1.86 |
| openssl chacha20 | 1.29 | 1.28 |
| openssl rsa2048 sign | 5.53 | 5.36 |
| shell: fork+exec | 4.33 | 3.93 |
| shell: builtins | 7.85 | 7.95 |
| shell: text | 13.42 | 12.95 |
| CPU integer | 3.30 | 2.95 |
| CPU floating point | 2.70 | 1.77 |
| memory: memcpy | 6.01 | 4.90 |
| memory: memset | 3.42 | 2.86 |
| memory: sequential reads | 3.12 | 3.15 |
| memory: pointer chase | 4.28 | 4.61 |
| vector SSE2 | 3.78 | 3.25 |
| vector AVX2 + FMA | 1.26 | 1.30 |
| vector AVX-512 | 1.00 | 0.98 |

The gzip-compress, builtins, sequential-read, pointer-chase and AVX2 differences are inside those rows' spread between rounds (pointer chase: main 3.99 to 4.63, all four 4.17 to 4.66).

Things learned on the way:

- **Most of the memset and memcpy rows is the host's memory bandwidth.** A `perf` profile blamed `fill_tlb` for 72% of memset, on the 32-byte store of the new entry. That store was waiting for the preceding 4 KiB host memset to drain. The host's own memset of the same buffer takes 1.41 s; the row now takes 1.45 s.
- **shell-text's page-walk load varies between boots.** Counting `Cpu::walk` calls with a uprobe gave between 1.8M and 5.8M on the same build. The row's time varies by over a second with it.
- **Flags left in the host's MXCSR are not state anyone reads.** Rust assumes the default control and never looks at the flags, so the generated code may leave them set and clear them on a refusal. A stale flag costs one detour through the checked path.

What is left, by measured cost:

- **x87 in shell-text: about 3% of the row** (interpreter dispatch plus 80-bit arithmetic for musl's float parsing). Lowering it needs an x87 stack model in the generators, or at least dedicated helpers per form.
- **EVEX `vfmadd213ps` with a memory operand: about 6% of vec-avx512.** It still reaches the interpreter, once per kernel call.
- **The remaining flag helpers.** `flags::compute` and `helper_cond` are still 2-3% of the shell rows: conditions after add/sub records other than the inline ones.
- **The kernel paths, each a few hundred thousand per row.** `iretq`, `syscall`/`sysret`, `invlpg`, XSAVES/XRSTORS and `rdfsbase` still go through `helper_exec`. Together they are under 1% of any row here.
- `sha256rnds2` on aarch64: done in round 17.
- **The inline rotate merge on WebAssembly.**

Everything else on these rows is block transitions and the soft-TLB probe, which plans 46 and 47 address.

Testing notes for this host:

- The aarch64 backend's tests run under qemu-user. Build with `--target aarch64-unknown-linux-gnu`, `CARGO_TARGET_AARCH64_UNKNOWN_LINUX_GNU_LINKER=aarch64-linux-gnu-gcc` and `CARGO_TARGET_AARCH64_UNKNOWN_LINUX_GNU_RUNNER="qemu-aarch64 -L /usr/aarch64-linux-gnu -cpu max"`. This is slow, but it executes the generated aarch64 code.
- The WebAssembly corpus does not complete in one Node 22 process here, on main too: the heap runs out in `jit::diff_alu`, and Node sometimes segfaults at exit after the last test passed. Running it in batches of exact test names, and judging each test by its own `... ok` line, works around both.

## Round 17: the instruction count, scalar float, SHA-256 and the kernel paths, on aarch64 (2026-12-21)

Host: M5 Max, quiet (load 2.5 to 5 after the first minutes). `hack/perf/tcg/ab.py`, five interleaved rounds, main at 8a82ccd against 2efb7d0. Ranges are 5 to 19% on most rows; memset (42%) and boot (30%) spread wider in the new build.

| Row | main | new | |
|---|---:|---:|---:|
| cpu-fp | 1.23 s | 0.52 s | 2.35x |
| openssl-sha256 | 1.42 s | 0.62 s | 2.30x |
| mem-read | 1.40 s | 0.65 s | 2.14x |
| shell-fork-exec | 0.74 s | 0.66 s | 1.12x |
| mem-memset | 0.49 s | 0.44 s | 1.10x |
| gzip-compress | 2.14 s | 2.22 s | 0.96x |
| the other 15 | | | 0.97x to 1.08x |

Only the first three are well outside the spread between rounds; the kernel paths and memset have cycle counts behind them (below and plan 23, round 5).

What changed:

- **`Cpu::icount` lives in x29 while aarch64 block code runs.** In memory it was a load, add and store in every block, one dependency chain the M5 forwards late: mem-read ran at about 7.6 cycles per iteration against 3.4 outside the emulator. mem-read was no regression: c2aa7db was as slow. A sampling profiler that stops a thread in block code finds no callers any more. x86-64 has no register to spare.
- **Scalar float on aarch64 checks each value once** and handles a clear precision flag inline (plan 39).
- **`sha256rnds2` uses the host's four-round instructions**, computing the next pair's result ahead when the block goes on to it (plan 39).
- **`syscall`, `sysret`, `iretq`, `sti`, `mov cr3`, `invlpg` and CR8 stay in generated code** (plan 23, round 5).
- **The chain stubs enter blocks that straddle a page**, after checking the second page's mapping: run-loop entries on shell-builtins fell from 5.1M to 2.1M, its time by little.
- **`rep stos` fills a page at a time on Apple silicon.** The multi-page fills of PR 62 cost 12% more cycles there (14 rounds); other hosts keep them.

Looked at and not done:

- One exit check instead of two at block entries (plan 46): the upper bound was 1.6% fewer host instructions on shell-builtins and 2.5% on cpu-int.
- x87 does not bound shell-text: a third cheaper helper calls took 1.5% off its instructions.
- A link-entry miss at the deadline gives back its pre-charge, so the run loop runs one more block before it services the event.

`jit/diff_fuzz.rs` came out of the same round: random programs with control flow, faults and code changes, JIT against interpreter (plan 08).
