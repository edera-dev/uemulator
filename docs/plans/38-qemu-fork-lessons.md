# Lessons from the QEMU TCG fork (`qemu-workspace`)

**Status:** triage complete; six changes ported (below), the rest already here, measured and deferred, or not applicable, each with its reason.

`../ext/qemu-workspace` is a QEMU fork whose TCG boots Linux and Windows quickly on aarch64 hosts (Apple M3/M5, Snapdragon X2). It has 109 change plans (`plan/changes/CH-*.md`) and about 800 numbered findings (`docs/findings/FINDINGS.md`, "F-NNN" below). It is read-only reference like `../ext/qemu-uplink` (`09-qemu-map.md`): study the results, write the code fresh.

Where its numbers come from matters. The first half of the findings is mostly qemu-system: Windows XP and 11 boots, Linux macros. The second half is mostly user mode: Geekbench under qemu-user and its Windows-on-Arm modules. Gains of 2 to 4% measured in user mode do not carry over to a soft-TLB system emulator as they are. Ratios below are time with the change over time without it, so lower is faster.

## Ported

| Lesson | Fork evidence | Here |
|---|---|---|
| Guest loads as RCpc `ldapr`, not RCsc `ldar`, when ordering is on | CH-01, F-140, F-197: `ldapr` + `stlr` give every x86-TSO order (the one they drop, store then load, TSO drops too). `ldar` costs about 9x `ldapr` in load streams on Oryon and the same on Apple cores. | `Gen::load_acquire`, `a64::ldapr`, `emit::host_has_rcpc` (the target feature on Apple builds, the OS's answer on hosted Linux, `ldar` on freestanding builds without the feature). Locked instructions, fences and a failed cmpxchg keep their own `dmb ish`, so nothing relied on `ldar`'s store-to-load order. No wall-time change is expected on Apple hosts; the win is on other aarch64 hosts. |
| A read-modify-write of a missing page faults as a write (W=1) | F-040, F-090: QEMU reported the read, so the guest took 2.00 faults per first-touched page (the zero page, then copy-on-write) against hardware's 1.00 | `Cpu::is_memory_read_modify_write` and `Cpu::write_intent_fault`: `load_operand` asks the translation again as a write when the read faulted, and the JIT load helpers (`helpers::load_fault`, shared by all three backends) do the same after decoding the instruction at `cpu.rip`. Only on the fault path, so nothing is slower. cmp, test, bt and x87 sources stay reads: marking x87 reads as writes broke XP's logon in the fork. Test: `read_modify_writes_of_a_missing_page_fault_as_writes`. |
| A failed locked cmpxchg is ordered after earlier stores | F-298, CH-109: a compare that fails writes nothing, so on Arm it is no barrier, and the read may pass an earlier store still in the store buffer | `Gen::memory_rmw`: on the failure path under `ordered_memory`, `dmb ish` and the compare again with `ldar`; a match now retries the exchange. Plain vector, pair and partial stores (`dmb ish` + `str`) are what the exclusive load could pass; `stlr` stores it could not. Successful compares are unchanged. Test: `a_failed_locked_cmpxchg_compares_again_after_a_full_barrier`. |
| A return stack for near calls and rets | CH-67, CH-84: Windows 11 boot 0.870 on Oryon, 0.915 on the M5, XP install 0.904; Linux macros unchanged (F-366) | A ring of (return rip, landing) per JIT handle (`native::ReturnStack`, the trampoline's fifth argument), reset wherever the jump cache is. `call` (`e8` with a nonzero offset, `ff /2`) pushes after its stack and shadow-stack pushes (`Gen::push_return`); `ret` pops and jumps to the landing when the popped rip is the entry's (`Gen::return_exit`). The landing (`Gen::return_landing`) is code in the calling block: an exec-TLB check, inline, that the return page maps to the host page found at translation, then a link slot to the continuation, whose link entry makes the exit checks; else the chain stub. No epochs: the TLB check covers remaps, CR3 and privilege. Empty entries lead to the chain stub, so a made-up return address never reaches a non-code address (the fork's `push 0; ret` crash). Kept on the user's call for Windows guests, though it does not pay on Linux here (interleaved, against the same build without it): `jit::bench` call-ret 3.99 against 3.88 ns per iteration (4.19 with the TLB check through `bl cross_page_check`), far-call 5.05 against 5.29; the Alpine demo boot 1.21 against 1.19 s with one vCPU (7 runs each), 1.24 against 1.24 with four. The chain stub already finds Linux's returns in the jump cache; the fork's gain came from a 41-instruction probe and calls into C. Measure with a Windows guest. Tests: `a_return_lands_through_the_return_stack_without_the_jump_cache`, `a_flush_by_another_handle_resets_the_return_stack`, `returns_across_flushes_in_the_middle_of_a_recursion` (`native.rs`), the remap tests in `diff_memory.rs`, and `three_hundred_nested_calls_return_in_order`, `returns_to_made_up_addresses_fault_like_the_interpreter`, `a_call_whose_return_address_is_on_the_next_page` (`diff_flow.rs`). |
| Exit checks only on edges that can close a cycle | CH-62, CH-103: system macros 0.947-0.985, Windows 11 0.983 | A direct link within the block's page to an offset past the block's start (`LinkSite::unchecked`, aarch64 and x86-64) jumps to the target's body, past the `next_event` and `block_exit_requested` checks of its link entry. Offsets only grow along such edges, so any cycle (and any run longer than a page's worth of blocks) still crosses a checked one: a backward or self link, a cross-page link, the chain stub or a return landing. Cross-page links stay checked even forward, since a guest can alias one frame at every page and chain forward through them for as long as it likes. Code staleness: a store to a code page unlinks every slot into its blocks and a helper that asks for an exit ends its own block, but a direct `call` (the one block-ending store) now checks `block_exit_requested` after its push, since on aarch64 nothing runs an `isb` between the unlink and this core fetching the slot again. Without that check call-ret ran 3.66 against 3.84 ns; with it 3.84 against 3.83, so on these benches it is neutral, and kept for the fork's whole-boot numbers. Tests: `only_links_that_can_close_a_cycle_check_the_deadline` (forward chain, loop, call and return landing), `a_call_whose_push_rewrites_its_linked_target_runs_the_new_bytes`; `--verify` boots Alpine to its prompt. |
| `xor r, r` zeroes without reading the register | F-735, F-736: `eor x, x, x` waits for the old value on Apple and Oryon cores | `Gen::alu` emits `ands a, xzr, xzr` (zero and Z in one instruction). Test: `narrow_xor_with_itself_keeps_the_rest_of_the_register_and_feeds_a_branch`. |

Measured on an Apple M-series host (load 5), wall seconds from start to the Alpine demo's shell banner, interleaved medians, base against the ordering and fault changes above (before the return stack and the `xor` idiom): 4 vCPUs (ordering on) 1.25 against 1.26 (5 runs each), 1 vCPU 1.20 against 1.19 (3 runs). No change, as the fork's F-197 predicts for Apple cores. Tests: the full native library suite, the WebAssembly `jit::` corpus, and the new fault test on the x86-64 (Rosetta) and WebAssembly backends.

## Already here

| Fork change | uemulator |
|---|---|
| Inline jump-cache probe instead of a helper call (CH-05: Lua 1.3-1.56x) | the chain stub (`06-jit.md`, "Chaining") |
| Shared probe stub for cross-page jumps (CH-46, CH-68 refuted per-site slots) | cross-page direct links behind an exec-TLB check, better than the fork's shared probe |
| Slow paths out of line through shared thunks (CH-26, CH-57: 23% fewer translations) | `emit_slows`, the memory thunks |
| Block structs and metadata out of the code stream (CH-34: L1I refills -38%) | `x-tblayout` in `06-jit.md` |
| Global pages kept across CR3 writes, flush only filled slots (CH-30, CH-55) | round 7 of `20-jit-perf.md` |
| Fast bulk `rep movs`/`stos` (F-230: Linux boot 1.86x, the largest single boot item) | `Cpu::rep_bulk` (forward only, see below) |
| CR0.TS/MP/EM, IOPL out of the block key, checked once per block (CH-24, CH-27) | blocks are keyed by physical address alone; the SSE/VEX/EVEX gates are checked once per block at first use |
| Guest registers in host registers (CH-02, CH-45) | rax..rdi pinned in x8..x15 on aarch64 |
| Host NZCV read directly by flag consumers inside a block (CH-95 phase 1a) | static `cc_op` tracking and `Gen::live` |
| Lazy inc/dec carry (CH-04 d: Text Processing 1.09x) | inc/dec carry CF through `lazy_src` |
| Inline atomics (CH-46 step 4: 2.3-5x per atomic) | exclusive loops; LSE single-instruction atomics are deferred below |
| Inline rdtsc, pause as a hint (CH-21, CH-23, F-034: pause leaving the loop was 75% of a Linux boot's loop entries) | rdtsc and pause are inline; with threads `pause_hint` spins and yields now and then, with one vCPU it is nothing, and only time-sharing hands over |
| Lock-free translation (CH-93) | translation decodes outside the cache lock and registers the block under it (`06-jit.md`, "Several vCPUs") |
| Position-independent blocks (QEMU's `CF_PCREL`) | `06-jit.md`, "Position independence" |
| Growing the soft TLB (CH-11) | fixed at 4096 per half; 8192 measured no better on boots (round 7) |
| Host crypto instructions for SHA (CH-33, CH-70 part) | `sha256su0`/`sha256su1` for sha256msg1/2 on aarch64 |

A `dmb ishst` (store order only) before vector stores in place of `dmb ish` was tried and reverted: it is a release only if every earlier load orders itself, and loads made outside generated code (`Cpu::rep_bulk`, the interpreter's wide reads through `helper_exec`) were not audited for that; it measured no faster here either.

## Measured here and deferred

- **sti ending its block only when an interrupt is pending** (F-188: Windows 11 had 215M main-loop exits from sti, -3.7% boot). Counted in an Alpine boot here: 141k shadowed steps (the instruction after an sti that set IF runs alone in the interpreter) out of 2.1M run-loop entries over 1.2G instructions. A Linux boot sees too few for a gain worth a check that must stay right for iPXE's `sti; nop; nop; cli` and for IPIs arriving through the attention word. Revisit with a Windows guest.
- **Ordering only once a second vCPU runs** (F-486, F-795: forcing ordering costs about 10% single-core on the M5 in user mode). Not safe in system mode here: a threaded machine (more than one vCPU) runs its devices on a device thread that reads and writes virtio rings while the boot vCPU runs, and Linux's x86 virtio relies on TSO (`smp_wmb` is a compiler barrier). That is the fork's F-003. One-vCPU machines already run without ordering because their devices run on the vCPU's thread.

## Deferred, with the reason

Ranked by what the fork measured in system mode, the mode that matches this emulator.

1. **Scalar and packed SSE floating point on the host FPU inline** (CH-10, CH-13: nbody about 4.5x; F-065: softfloat lanes 150x slower than native). `jit::bench` shows the gap: fma 53.6 ns, convert 21.2 ns and packed FP 7.8 ns per instruction against 0.2 to 0.6 for integer and vector integer loops. With FEAT_AFP (FPCR.AH, FIZ) NEON is bit-exact with x86; compare FPCR before writing it (25-34 cycles per write), and keep the emulator's own FP code from running under the guest's FPCR (F-640). `31-host-fpu.md` is the plan for the interpreter side. Its first JIT step is done: `helper_exec` sends the register forms straight to the host-lane shortcut, about 20% off the float loops on every backend; the inline lowering stays deferred.
2. **Vectors in host registers across instructions** (CH-15, CH-16, CH-17, CH-39: nbody 1.4-1.9x from dead env stores, xmm pinning 1.05-1.09). Lane-by-lane through `Cpu::xmm` is what every vector lowering does here. Only d8-d15 are callee-saved on aarch64, so every helper call would spill.
3. **Lean indirect lookup** (CH-98: 21 instructions and 4 dependent loads cut to 2 loads, +1.5-1.7%; F-595: the probe hits 99.94-99.99%, only the hit path matters). The chain stub has about six dependent loads (TLB tag, addend, `ram_base`, jump-cache key, physical address, code pointer, validity table, validity byte). A slot holding its code pointer and a poisoned key on invalidation would drop the validity byte.
4. **PCLMULQDQ as PMULL, CRC32 as CRC32C** (CH-70: CLMUL fold 13x, CRC-32C 81-97x in user mode). Done: `crypto::carry_less_multiply` already was `pmull` (or `pclmulqdq`), and `crypto::crc32c` is now `crc32c*` on aarch64 and SSE4.2 `crc32` on x86-64 hosts, the table elsewhere. `jit::bench::crc32_loop` (four `crc32 r64, r64`): 87.0 to 73.2 ns per iteration. The rest is `helper_exec` and `Cpu::exec`'s dispatch, about 18 ns an instruction; a shortcut like the float one, or inline `crc32cx`, would be the next step.
5. **Backward `rep movs`/`stos` in bulk** (CH-63: XP install 0.911). `Cpu::rep_bulk` takes forward copies only. Overlap rule: limit each round to (src - dst) / size elements.
6. **Inline 16-byte-crossing check replaced by the alignment fault** (CH-52, CH-86: 2-6% in system mode). Here an ordered access that is not naturally aligned takes the slow path (`tlb_probe_tagged`), which is a branch per access like the fork's. With FEAT_LSE2, `ldapr`/`stlr` only fault when crossing 16 bytes, so the test could be relaxed to that; catching SIGBUS instead needs a signal handler the library does not have.
7. **LSE single-instruction atomics** (CH-46: 2.3-5x per atomic) and dropping the barrier after them (CH-109). F-300 and F-797: real workloads did not move. A failing `casal` writes nothing and is no release: it needs the write-permission check first and a barrier plus retry on failure.
8. **Halt polling, nanosecond timers on macOS** (CH-42, CH-43: pipe ping-pong 1.4-2.7x, IPIs to halted vCPUs 5-44x faster). Latency, not throughput; a check of `cpu/vcpus.rs`'s wake path against these is the next step.
9. **One W^X toggle per translation** (CH-09: 49 cycles per `pthread_jit_write_protect_np` flip, 90-97% of them redundant). `ExecMem::write_bytes` flips twice per call, and a block takes several calls (body, link patches); batching them per `translate` needs a scoped writer. Count the flips in a boot before doing it.
10. **PREFETCH as `prfm`** (F-743). The hint group compiles to nothing here, which is cheaper than a wrong prefetch; Linux uses prefetch little.
11. **`stp`/`ldp` for push/pop pairs** (F-716). Every stack access is its own TLB probe here; pairing needs both to land in one page, checked once.
12. **A persistent translation cache** (CH-89: warm start-ups 0.25-0.66) and **CRC-checked code pages** (CH-78: data next to code 17 µs to 13 ns per store). System boots spend 11-19% in translation (F-324); 93% of a boot's code is new each time (F-358), so a disk cache would help repeated boots of the same image.

## Not applicable

Tiering by entry counters (CH-61, CH-87: counters in hot code cost 17-21%), an SSA optimizing tier (CH-104: kill criterion met), bigger regions (CH-41, CH-101: lose on L1I and iTLB), fall-through links and stub threading (CH-74, CH-75), BTI landing pads (CH-73), the QEMU unwind-based I/O bookkeeping (CH-20, CH-54), Hyper-V enlightenments (CH-29), Apple's hardware TSO mode (CH-08: no API outside Rosetta), and the ARM64EC native-call work (CH-91, CH-92, CH-94).

## Hazards checked against this emulator

- **Failed locked cmpxchg is no barrier on Arm** (F-298, CH-109). The barrier after a locked instruction does not order its read after earlier stores; a vector store (`dmb ish` + `str`) before a failed compare could still be in flight. Fixed above.
- **Grouping barriers across loads** (F-485: MP and IRIW failures; seqlock readers). Every ordered load here carries its own acquire or `dmb ishld`.
- **Device threads and TSO** (F-003): see "Ordering only once a second vCPU runs" above.
- **RMW fault type** (F-040): fixed above.
- **Never continue a block that invalidated itself** (F-175): `block_exit_requested` after a store to a code page ends the block (`06-jit.md`).
- **Hardware litmus runs prove little on Apple cores** (F-049, F-051: the M5 never shows MP or LB reordering even natively). The threaded tests here (`22-smp-threads.md`) catch ordering bugs only on aarch64 hosts that reorder; a model (herd7) is the evidence for a mapping change.

## Method notes worth keeping

- A loaded host moves wall time by more than most of these changes: interleave builds and compare medians (`hack/perf/guest/ab.py`), and prefer counts (exits, fallbacks, faults) where they answer the question.
- Code placement alone moved the fork's results 6-9% on Oryon (F-394).
- Apple E-cores pay for every extra host instruction about 2.5x what P-cores do (F-795); instruction count is the metric there.
- Many gains only show together (F-149: SIMD alone 1.01x, removing it from the full set 2-3x).
