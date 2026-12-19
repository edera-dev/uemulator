# JIT regions larger than one block

**Status:** phase 0 built and measured (2026-12-18): the counters are in (`jit-stats`), and their numbers below say phases 1 and 2 are worth building and phase 3 is not, on the plan-45 rows. Phases 1 and 2 are designed, not built.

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
- Keyed by the physical address of its first instruction; runs at every virtual address its page is mapped at. Every `rip` it uses is `PAGE_BASE` plus a translation-time offset (`06-jit.md`, "Position independence").
- Same-page exits are linked directly. Cross-page exits are linked behind an exec-TLB check. Indirect exits go through the chain stub; near `ret` through the return stack (aarch64).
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

### Phase 2: loops inside a page

A backward direct branch to the region's own head (or an earlier join) becomes an internal branch behind the same deadline and exit-request check a linked entry makes today. That keeps interrupt latency per iteration as it is now. `icount` is paid per iteration on the back edge, not per block. Most hot loops in compiled code are single-page.

### Phase 3: more than one page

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
