# JIT regions larger than one block

**Status:** phases 0 and 1 built (2026-12-18). Phase 0's counters (`jit-stats`) said forward exits within a page are the share worth taking; phase 1 takes them, keeping at each join what every way in agrees on. It cuts block exits by 11–44% on the integer rows; on WebAssembly shell-builtins runs 28% faster, on x86-64 the rows are about even, and on aarch64 the exits fall as much but no gain is shown. Phase 2 is not built: on the native backends a loop back to a block's start is already a direct self-link, and the WebAssembly backend already loops inside the function. Phase 3 is not worth building on the plan-45 rows (see its section).

Compile more than one block into one unit of host code, so that the transitions between them become plain branches. This is one of the two structural levers left after round 15 of `20-jit-perf.md`; the other is `47-host-mmu.md`. The benchmark rows it is for are in `45-qemu-tcg-bench.md`.

## Why

Round 15 profiled the hot pages of an awk loop and found about 30% of block time in block transitions:

| Transition cost | Share of awk block time | What pays it |
|---|---:|---|
| Chain stub | 7% | indirect jumps, returns that miss the return stack, unlinked exits |
| Cross-page check | 9% | every linked exit to another page (`Gen::fixed_exit`, `arch_a64::cross_page_check`) |
| Flag materialization at block entry | 9% | the first flag reader of a block entered with the flags in the lazy record |
| `icount` | 6% | the store at every exit and linked entry |

Nothing inside a block's instructions is left to remove on that kind of code; round 15 tried two probe changes and both measured as noise. The shell rows of plan 45 (busybox `ash`, `awk`, `sed`) are that kind of code: 1.75x and 2.2x ahead of QEMU, with no fallbacks left to lower.

## What a block is today

- `jit/blocks.rs` `decode_block`: up to `MAX_INSNS` (48) instructions, never past the end of the page (except one straddling first instruction), ending at `helpers::ends_block`.
- A conditional branch does not end it: decoding goes on along the not-taken path and the taken path is a side exit (round 6).
- Keyed by the physical address of its first instruction and its code tag (`06-jit.md`); runs at every virtual address its page is mapped at. Every `rip` it uses is `PAGE_BASE` plus a translation-time offset (`06-jit.md`, "Position independence").
- Same-page exits are linked directly. Cross-page exits are linked behind an exec-TLB check. Indirect exits go through the chain stub; near `ret` through the return rings (aarch64).
- Self-modifying code invalidates by physical page (`Cpu::page_has_code`). A block lists the pages its bytes came from (`Decoded::pages`, two for a straddler).
- The persistent cache finds a block by its exact guest bytes (`40-jit-persistence.md`).

## Design

A **region** is a single-entry tree of block bodies, compiled as one host function with internal labels. It has the same key, position independence and side exits as a block. The generators gain one concept: an instruction can be a **join**, the target of an internal branch. At a join the generator's tracked state (host flags live or not, `Gen::live`; whatever is cached about registers) becomes the meet of its predecessors. The first version simply drops it: flags back to the lazy record in `Cpu`, which is what a block entry assumes today.

What changes per phase:

### Phase 0: count before building

Add a counter per transition kind (same-page link, cross-page link, chain stub hit and miss, return-stack hit, exit to the run loop), compiled in only with a `jit-stats` cfg so release code is untouched. Print it with `--debug`. Run it over every plan-45 row and the boot.

Phase 1 is worth building only if same-page links plus their flag materializations are a real share on the shell rows; phase 3 only if cross-page links are.

#### What phase 0 measured

`cargo build --release -p uemulator-cli --features jit-stats` compiles the counters (`jit/transitions.rs`; build.rs turns the feature into `cfg(jit_stats)` on hosts with a backend, and puts it in the persistent cache's build id). Each block exit increments a counter for its kind in `Cpu::jit_transitions`, linked or not; the exits that reach the chain stub, the stub's hits and misses, the return stack's hits (aarch64), the run loop's block entries, the `jcc`s that evaluate the lazy record and the materializations are counted too. `--debug` prints them after the instruction histogram. All three backends count the same kinds. Without the feature the generators emit nothing and `Cpu` has no counter field.

Every plan-45 row and the boot on the x86-64 backend (Intel Xeon at 2.1 GHz, 4 cores, Linux; the command line of plan 45's "What was measured", one run each). As in plan 45 the `bench.only=none` run (boot, the info lines, making the corpus) is subtracted from every row but `boot`. Percentages are of all block exits; "own start" is a `jmp` or taken `jcc` to the first instruction of the block it ends (a loop the block already is), "back" one to any other earlier offset in the page.

| Row | Retired (G) | Exits (M) | Insns per exit | fwd jmp | fwd jcc taken | own start | back | fall through | cross page | call | indirect | to chain stub |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline (none) | 11.71 | 1574 | 7.4 | 4% | 40% | 7% | 30% | 0% | 1% | 6% | 11% | 12% |
| boot, direct kernel | 1.35 | 140 | 9.6 | 11% | 29% | 17% | 21% | 1% | 9% | 5% | 6% | 8% |
| gzip compress | 5.77 | 823 | 7.0 | 3% | 47% | 8% | 37% | 0% | 0% | 3% | 3% | 3% |
| gzip decompress | 2.56 | 213 | 12.0 | 15% | 49% | 1% | 26% | 6% | 1% | 1% | 2% | 3% |
| openssl sha256 | 1.94 | 76 | 25.5 | 4% | 17% | 11% | 15% | 25% | 3% | 10% | 15% | 16% |
| openssl sha512 | 2.12 | 61 | 34.5 | 2% | 5% | 4% | 2% | 60% | 18% | 3% | 5% | 18% |
| openssl aes-256-cbc | 3.25 | 213 | 15.3 | 1% | 9% | 51% | 13% | 12% | 2% | 4% | 8% | 10% |
| openssl aes-128-ctr | 3.53 | 103 | 34.3 | 2% | 19% | 5% | 9% | 39% | 5% | 6% | 15% | 22% |
| openssl chacha20 | 1.94 | 56 | 34.6 | 2% | 16% | 5% | 10% | 42% | 5% | 6% | 14% | 21% |
| openssl rsa2048 sign | 3.44 | 354 | 9.7 | 5% | 25% | 26% | 10% | 1% | 3% | 12% | 18% | 18% |
| shell fork+exec | 1.98 | 151 | 13.2 | 5% | 24% | 10% | 15% | 1% | 5% | 20% | 21% | 22% |
| shell builtins | 8.02 | 1289 | 6.2 | 5% | 36% | 10% | 23% | 0% | 2% | 9% | 14% | 15% |
| shell text | 14.52 | 2136 | 6.8 | 6% | 41% | 6% | 13% | 0% | 5% | 9% | 20% | 21% |
| CPU integer | 3.85 | 612 | 6.3 | 0% | 12% | 33% | 15% | 0% | 0% | 6% | 32% | 33% |
| CPU floating point | 1.69 | 70 | 23.9 | 0% | 1% | 37% | 32% | 28% | 0% | 1% | 1% | 1% |
| memcpy | 2.87 | 3 | (850) | 6% | 23% | 3% | 15% | 1% | 5% | 22% | 24% | 27% |
| memset | 2.86 | 2 | (1185) | 8% | 21% | 4% | 19% | 1% | 5% | 20% | 22% | 22% |
| sequential reads | 4.20 | 807 | 5.2 | 0% | 0% | 100% | 0% | 0% | 0% | 0% | 0% | 0% |
| pointer chase | 0.30 | 25 | 11.9 | 0% | 3% | 91% | 1% | 0% | 1% | 3% | 3% | 3% |
| vector SSE2 | 5.56 | 494 | 11.3 | 0% | 0% | 25% | 25% | 0% | 0% | 25% | 25% | 25% |
| vector AVX2 + FMA | 1.06 | 124 | 8.5 | 0% | 0% | 99% | 0% | 0% | 0% | 0% | 0% | 0% |
| vector AVX-512 | 0.53 | 61 | 8.6 | 0% | 0% | 100% | 0% | 0% | 0% | 0% | 0% | 0% |

The counts depend on the guest and on where blocks end, not on the host, so they hold for the aarch64 and WebAssembly backends too (block formation is shared; the backends differ only in which instructions end a block through the interpreter, a few per million here). memcpy and memset retire one instruction per `rep` element, so their per-exit figure is not comparable.

What it says:
- **Cross-page exits are rare.** At most 5% of exits on every row but sha512 (18%, its unrolled rounds cross pages by falling through) and the boot (9%). Phase 3's per-crossing saving cannot be large on these rows; it is not built. Round 15's 9% for the aarch64 cross-page check on awk is a high cost per crossing (a `bl` to a shared stub and an exec-TLB probe), not many crossings.
- **Same-page forward exits are the largest group on the integer rows.** Taken forward `jcc`s are 24–49% of exits on gzip, the shell rows, rsa and fork+exec, and forward `jmp`s up to 15% more. Each is a side exit today: icount, a link jump, and a successor that starts with the flags in the lazy record. That is phase 1's target.
- **Loops back to the block's own start** are 91–100% of the memory and vector rows, half of aes-256-cbc and a third of the integer and floating-point rows. On the native backends such a jump is already linked to the block itself, and the link entry's checks are the deadline and exit-request check a back edge needs anyway, so phase 2 saves those rows little natively; on WebAssembly `Gen::back_edge` already closes them inside the function. Backward jumps to other offsets (13–37% on gzip, the shell rows and cpu-fp) are loops whose head is not where the block started.
- **Indirect exits** (ret, jumps and calls through registers) are 11–32% and nearly all reach the chain stub on x86-64, which has no return stack; perf put the stub at 8% of shell-builtins' samples there. That is the "inline cache per indirect site" item below, not regions.

### Phase 1: one page, forward edges

`decode_block` follows:
- an unconditional direct `jmp` (`e9`, `eb`) whose target is later in the same page and not yet decoded;
- the taken side of a forward `jcc` in the same page, once the fall-through side reaches it (an if-then-else diamond).

Both stay within `MAX_INSNS`, one page and one `PAGE_BASE`. So:
- the SMC page set is unchanged;
- the persistent cache record is still the bytes of one page range;
- interrupt latency is still bounded by `MAX_INSNS` straight-line instructions.

What it removes: the linked entry checks (`icount`, the exit-request and deadline loads) and the flag materialization at the joined block's entry. Generator work: internal labels and the join rule, on all three backends (the WebAssembly one already keeps link cells within a page and can treat a join as a `block`/`br` target).

#### As built

The region is still a list of instructions in increasing address order (`Decoded::insns`), so every generator still walks it in order and every edge inside it goes forward. `decode_block` goes on past a block end in two cases:
- a forward `jmp` in the page: decoding continues at its target, and the jmp needs no code. When the instruction after the jmp is the target of an earlier branch (the else arm of an if-then-else), decoding continues there instead and the jmp becomes a branch forward.
- any other block end (`ret`, an indirect jump, a call, an instruction the interpreter runs, or a jmp it cannot follow): decoding goes on at the nearest target of an earlier forward branch still ahead in the page, skipping whatever lies between. That is the code after an early return, or the far side of a `jcc` around an unconditional jump. Without this second rule, taken forward `jcc` exits only halved on shell-builtins (36% to 19% of its exits); with it they fell to 4%.

`blocks::RegionPlan` derives the graph from the instructions and their offsets alone, so the generators and the persistent cache (which keys a block by the bytes from its first instruction to `end_rip`, gaps included) see the same thing. A direct branch whose target is a later instruction of the list is internal; a **join** is an instruction some branch reaches other than by falling through. A `jcc` to the very next instruction stays an ordinary side exit, and the decoder does not follow a `jmp` to the next instruction unless an earlier branch also goes there.

The generators:
- **Join rule.** A join keeps what every way in agrees on (`JoinState::meet` in each generator): live host flags (of the same kind on aarch64), the deferred flag record (aarch64 and x86-64) or the fused flag locals and deferred record (WebAssembly), the gates (`sse_gated` and the like), and the vector cache's slots that all hold the same lane. What they disagree on is dropped: the record is stored on each way in, the flags are no longer live.
  - Dropping everything, the rule this plan started with, made the `branchy` loop of `jit::bench` 23% slower on x86-64. Its join's fall-through had live flags before regions too, and with them gone the `inc` after the join rebuilt CF through `helper_cond` on the hot path. With the meet it runs at least as fast as before (7.9 against 8.3 ns per iteration, medians of 7).
  - Keeping a deferred record or fused locals is sound because each is a formula over registers or locals that, on every way in, still hold the values it was made from: an instruction that changes one stores or replaces the record first.
  - A branch stub touches neither the host flags (only `lea`, moves, and on aarch64 non-flag-setting arithmetic) nor the vector registers.
  - A branch whose own instruction called out (a `jcc` evaluating its condition in `helper_cond` or the condition stub) brings an empty vector cache: the call clobbered the cache's registers, and `after_instruction` empties the cache only for the fall-through. `diff_regions::a_branch_whose_condition_called_out_brings_no_cached_vector_register` fails without that.
- **Fall-through addresses.** Each instruction's fall-through and a call's return address are its own end (`blocks::next_rip`), no longer the next entry of the list.
- **`icount`.** Exits, prepayments and fault exits already count by list index, so they keep doing that. A branch that jumps over `s` list positions subtracts `s` from `icount` on its way to the join. `icount` is then short by `s` until the next payment, and `Cpu::now_ns` adds the unpaid instructions before subtracting the slice base, so it never goes below the base. The predecessors may arrive with different `prepaid_insns`: the join takes the largest, and each predecessor pays up to it. Blocks compiled without chaining (the verifier's) also add `s` to `Cpu::region_skipped`, so `last_block_insns` is what really retired.
- **Native backends.** A branch into the region jumps to an out-of-line stub that does the accounting, then jumps to the join's label.
- **WebAssembly.** Every (join, branch) pair gets a `block` opened at the region's start. They close in address order, and each branch's accounting runs at its landing in front of the join.

#### What it measured

Block exits on x86-64, counted with `jit-stats` before and after (same rows, `bench.only=none` subtracted as above):

| Row | Exits before (M) | After (M) | Change | Instructions per exit after |
|---|---:|---:|---:|---:|
| boot, direct kernel | 140 | 97 | −31% | 13.8 |
| gzip compress | 823 | 733 | −11% | 7.9 |
| gzip decompress | 213 | 120 | −44% | 21.5 |
| openssl sha256 | 76 | 62 | −18% | 31.1 |
| openssl aes-256-cbc | 213 | 194 | −9% | 16.7 |
| openssl chacha20 | 56 | 46 | −18% | 42.1 |
| openssl rsa2048 sign | 354 | 261 | −26% | 13.2 |
| shell fork+exec | 151 | 117 | −23% | 17.1 |
| shell builtins | 1289 | 805 | −38% | 10.0 |
| shell text | 2136 | 1299 | −39% | 11.2 |
| CPU integer | 612 | 543 | −11% | 7.1 |
| baseline (none) | 1574 | 1273 | −19% | 9.2 |

The memory and vector rows do not change: their exits are loops back to the block's start. Forward `jmp` exits disappear, and taken forward `jcc` exits fall from 24–49% of exits to 1–18% on the integer rows (shell-builtins 36% to 4%). The ones left go further than the region reaches: past `MAX_INSNS` or past the page. Every row's checksum is the same as before.

Wall time on the same host, before and after.

**WebAssembly**, where a block transition is an indirect tail call into another module plus a linked exit's checks: `hack/wasm/boot.mjs` with the release `uemulator_web.wasm` of each build under Node 24. Rows are timed between their `BEGIN` and `END` lines (`--mark`), three interleaved runs; the boot is to `BENCH init`, five.

| Row | Before | After | Change |
|---|---:|---:|---:|
| boot, direct kernel | 11.62 s | 10.49 s | −10% |
| gzip decompress | 9.37 s | 8.10 s | −14% |
| shell builtins | 47.81 s | 34.59 s | −28% |
| CPU integer | 12.16 s (one run) | 12.58 s | about even |

**x86-64**, `hack/perf/tcg/run.py`'s rows, medians of three interleaved runs (seconds):

| Row | Before | After |
|---|---:|---:|
| shell fork+exec | 5.76 | 5.50 |
| shell builtins | 12.08 | 11.76 |
| openssl rsa2048 sign | 7.29 | 6.99 |
| openssl aes-256-cbc | 5.26 | 5.05 |
| openssl sha256 | 5.32 | 5.19 |
| gzip compress | 6.96 | 6.88 |
| gzip decompress | 2.11 | 2.23 |
| openssl chacha20 | 1.98 | 2.09 |
| CPU integer | 5.03 | 5.32 |

This host's run-to-run spread is 5–10% (memset ranged from 1.8 to 3.7 s on one build), so on x86-64 regions are about even: the shell and openssl rows lean faster, cpu-int and chacha20 slower, none clearly. The reason is the backend as it was measured, on main: it kept every guest register in `Cpu` and deferred no flag records, so its block bodies were long next to a transition, and even a 38% cut in exits bought a few percent at most. Regions now sit on the pinned registers and deferred records of #59 and #60, which shorten those bodies; the x86-64 rows were not timed again on top of them. The aarch64 backend, where round 15 put transitions at about 30% of awk's block time and pins most guest registers, should land between the two. It was not timed here: this container is x86-64, and its tests ran under qemu-user. The next section has it.

**aarch64** (an M5 Max, 2026-12-21): the merge of the regions against its first parent. Exits are `jit-stats` counts, one run each, `bench.only=none` subtracted:

| Row | Exits before (M) | After (M) | Change |
|---|---:|---:|---:|
| baseline (none) | 1573 | 1239 | −21% |
| shell fork+exec | 145 | 114 | −22% |
| shell builtins | 1286 | 803 | −38% |
| gzip compress | 820 | 731 | −11% |
| gzip decompress | 214 | 120 | −44% |
| CPU integer | 601 | 543 | −10% |

So they form as on x86-64. They buy little there: host instructions of the whole row went from 81.9 G to 80.1 G on shell-builtins (−2%), 19.6 to 19.4 on gzip-decompress and 41.3 to 41.5 on cpu-int. Cycles leaned faster (shell-builtins 17.3 G to 15.6, cpu-int 7.6 to 7.2, gzip-decompress 4.8 to 4.7), but these are medians of four runs on a busy host and every pair of ranges overlaps, so no gain is shown. Two things in the counts say why it is small:
- Shell-builtins saved about 3.6 host instructions per exit removed. A linked same-page exit is already short here, and a branch into the region still pays for its accounting stub.
- The flag materializations did not move (29.5 M on shell-builtins before and after). The ones left are not at the joins regions made.

### Phase 2: loops inside a page

A backward direct branch to the region's own head (or an earlier join) becomes an internal branch behind the same deadline and exit-request check a linked entry makes today. That keeps interrupt latency per iteration as it is now. `icount` is paid per iteration on the back edge, not per block. Most hot loops in compiled code are single-page.

**Not built, because it would save almost nothing.**
- Back to the block's own start. These are most loop iterations: 91–100% of exits on the memory and vector rows, a third of the integer rows. The native backends already link such an exit straight to the block's link entry. That entry makes exactly the deadline and exit-request check a back edge needs, and the exit pays `icount` as a back edge would. An internal back edge would save one direct jump. The state a back edge could carry is not kept either: the loop head is also the region's entry, where nothing is known, so the meet at the head is empty. The WebAssembly backend already closes these loops inside the function (`Gen::back_edge`), because there a transition is a tail call into another module.
- Back to an earlier join. With regions, 13–42% of exits on gzip, the shell rows and cpu-fp still go backward to an offset that is not the block's start. These are loops whose head is inside another block. After the first iteration, the head's own block runs the loop and links to itself, so in steady state these are the same self-links as above.
- What would make loops faster is keeping state across the back edge: a loop body entered with live flags or cached vector registers. That needs loop peeling (a first iteration compiled from the entry state, then the loop from the back edge's), so it is a larger change than this phase. Count first how often a loop body's first flag reader or vector load misses at the head.

**But the checks themselves cost something on a tight loop.** The sequential-reads row is one five-instruction block that loops to itself (`mov rdx, [rax]; add rax, 8; add rsi, rdx; cmp rax, rcx; jne`). After guest registers were pinned on x86-64 (#59), the self-link is most of what is left besides the TLB probe. Throwaway builds on #59's branch, sequential reads, medians of five interleaved runs on the x86-64 host above (QEMU 3.06 s, native 0.66 s):

| Build | Sequential reads |
|---|---:|
| main | 2.98 s |
| #59 (guest rax, rcx, rdx and rsp pinned) | 2.78 s |
| #59, the back edge makes the link entry's checks on the `icount` it just computed and jumps to the body: no reload of `icount`, no second jump | 2.60 s |
| #59, a self-link skips the checks (incorrect: no deadline, no exit request) | 2.30 s |
| as above, and the back edge does not update `icount` either (incorrect) | 2.07 s |

So on such a loop the deadline and exit-request checks cost about 17% and the `icount` update about 9% more, and doing the checks inline on the back edge recovers only a quarter of the first. What would recover most of it, as the next step:
- One check instead of two: make an exit request also pull `next_event` down to zero, so the deadline compare covers both and the exit-request byte is no longer read at link entries, the chain stub or back edges (the inline poll after a store stays). Nine places set `block_exit_requested`, some from other vCPU threads (`vcpus.rs`, `smp.rs`), and an early `next_event` makes the run loop tick devices early, so each needs a look.
- `icount` in a host register across a loop whose body makes no call, stored at every exit; with #59 the x86-64 backend has none to spare, aarch64 may.

**On aarch64** (M5 Max, 2026-12-21):
- `icount` in a register is built, for all block code and not only loops (`emit::ICOUNT`, `06-jit.md`). Sequential reads went from 1.50 s to 0.79 s, far more than the instructions it removes: the count's load and store were a dependency chain through memory from one iteration to the next.
- One check instead of two is **not built**: its upper bound is too small. A build that simply does not read the exit-request byte at link entries and in the chain stub (incorrect) ran 1.6% fewer host instructions on shell-builtins, 2.5% on cpu-int and 7% on sequential reads. Median cycles fell 3%, 3% and 12%, with overlapping ranges over five runs on a busy host. In a native copy of the loop, dropping the byte alone changed nothing (0.732 against 0.732 ns an iteration, with `icount` in a register). A real version would add work wherever `block_exit_requested` is set and tick the devices early.

### Phase 3: more than one page

**Not worth building on the plan-45 rows.** Phase 0 counted cross-page exits at 0–6% of exits on every row but sha512 (18%, falling through from one page of unrolled rounds into the next) and the boot (9%). After phase 1 the share is 0–8% outside those two (sha512 20%, the boot 13%, of fewer exits). Each crossing costs a link with an exec-TLB check (`cross_page_check`), so even removing all of them could save a few percent of sha512's transition time and less elsewhere. Revisit it for a workload whose hot loop spans a page boundary: the counters show that as cross-page jumps and jcc exits in the millions per second.

A region continues through a direct branch into another page. Three things change:
- **Validation once per entry.** The entry checks that every extra page is mapped where it was when the region was built: the exec-TLB probe `cross_page_check` makes today, once per page, at region entry instead of at every crossing.
  - Inside a region the mapping cannot change without leaving it: CR3 writes, INVLPG and INVPCID end blocks, and another vCPU's remap reaches this one as an IPI, taken at a back-edge or exit check.
  - A loop spanning two pages then pays the check once per entry, not per iteration.
- **`PAGE_BASE`.** The second page's virtual base is `PAGE_BASE` plus the branch's displacement, a translation-time constant, so `Gen::rip_to` already expresses it as an offset past 4096. No second register.
- **SMC and persistence.** The region is registered under every page it read (`Decoded::pages` already supports a list), and its persistent record holds the bytes of each.

## What it does not touch

- The chain stub's indirect-branch share: an inline cache per indirect site is a separate change.
- The soft TLB probe: `47-host-mmu.md`.

## Tests

Every phase:
- new differential cases (diamonds, loops with an interrupt pending at the back edge, a region over two pages with the second remapped or written between runs) through `testkit::assert_jit_matches_interpreter` on each backend;
- the WebAssembly corpus;
- `--verify` over a Debian boot and the plan-45 shell rows;
- `machine/suspend/tests.rs`, and a persistent-cache round trip with `check_relocations`.

Results go in plan 45 as a new round.
