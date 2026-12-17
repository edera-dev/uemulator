# JIT regions larger than one block

**Status:** designed, not built (2026-12-17). Phase 0 (counting transitions) comes first; nothing below is in the code yet.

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
