# Testing

**Status:** partially implemented. Unit, instruction and differential tests exist as described; the cached-kernel boot tests (`tests/boot.rs`) do not, and tests build tiny guests with `testkit::FakeKernel` instead ([CLAUDE.md](../../CLAUDE.md), "Tests").

## Unit tests (`cargo test --release`)

- `boot/tests.rs`: parse bzImage headers built by `testkit::FakeKernel` (no cached kernel) and assert the numbers in 02.
- Decoder: byte sequences → expected `Insn` (length, operand shape) incl. prefixes, REX, RIP-relative, 0F 18–1F nops, ENDBR64.
- Flags (`cpu/flags.rs`): the lazy evaluation vs reference formulas for every `LazyFlagsOp` × width × edge values (0, 1, max, min, signed overflow).
- Devices: 16550 register protocol (probe sequence the 8250 driver uses), PIT counting against the clock, PIC priority/EOI.
- aarch64 encoder: instruction bytes vs known encodings.

## Instruction tests

Hand-assembled byte snippets (kept as `const &[u8]` with the assembly in a comment), run on a tiny machine (identity paging, flat 64-bit) that halts via `hlt`; assert registers/flags/memory. Cover every implemented opcode with edge cases (divide errors, shift counts 0/≥width, partial-register writes, cmov with false condition zero-extending, rep with RCX=0, string direction flag, misaligned and page-crossing accesses, faults mid-instruction restoring state).

Optional oracle: build `../ext/qemu-uplink` out of tree (never write inside it) and compare final state on the same snippets via `qemu-system-x86_64 -accel tcg -s`/semihost-less trace. Not required.

## Differential harness (JIT vs interpreter)

`testkit::run_both`/`assert_jit_matches_interpreter`, which pass trivially on a host without a JIT. For each snippet (`jit/diff_*.rs`) and a fixed-seed random corpus (`jit/diff_random.rs`: straight-line programs from instruction templates over seeded registers and memory): run it in the interpreter and JIT from identical starting states and compare GPRs, rflags (materialized), vector and x87 state, instruction count, all of RAM, and the stop reason (exception vector/error code/CR2). The same corpus runs on the WebAssembly backend under Node (CLAUDE.md). Also run chained-TB loops and SMC (write to code page between runs) in both modes.

`jit/diff_fuzz.rs` is the random corpus for control flow. Its programs have forward and backward branches, calls, indirect jumps, self-modifying stores and rep strings, over a window of pages that are unmapped, read-only, discontiguous or shared with another address, so regions, joins, links and faults halfway through a block meet in ways no hand-written case tries. Its configurations (`CONFIGS`: 64-bit and 32-bit code, supervisor and user, SMAP, shadow stacks, vectors, floats, device pages and so on) are only ever added to, at the end, so a configuration and a seed name the same program from one version to the next. The `shapes` ones (`diff_fuzz/shapes.rs`) are made of idioms that lean on what the generators keep from one instruction to the next: pending flags, held translations, probe groups, stack runs, loops of blocks, accesses across a page, stores into the code just ahead. `segments` gives 32-bit code FS and GS with limits, and `system` (`diff_fuzz/system.rs`) an IDT, interrupts between blocks and pages remapped under the TLB. `memory` (`diff_fuzz/memory.rs`) aims rsp and two pointers at pages that share a soft-TLB slot or touch, and changes a page's rights, frame, EFLAGS.AC or code between the accesses through them. `guest` (`diff_fuzz/guest.rs`) runs the program as an SVM guest whose nested pages are missing, read-only or no-execute, its page table and code among them, so any access may end in a #VMEXIT; the harness mends the page and enters again. With `system` the exits also come from the middle of an event's delivery, and the event is injected again. `transparent` makes only the JIT's machine such a guest: it must end up where the plain interpreter does, which shows bugs in what both engines share. `far_transfers` adds the 32-bit forms of `iret`, `lret` and far `call` and `jmp` in 64-bit code to `system`. `rare_forms` favors encodings the other mixes almost never make; `forms_never_generated` (ignored) lists the forms of the hardware corpus that a backend lowers and no configuration generates. One machine per engine runs many programs in turn, so translations, TLB entries and links left by one program are there for the next. Where the JIT's RAM starts in a host page changes from batch to batch, because generated code that tests a host address for a guest's alignment is right at some placements only. The JIT runs a round first, the interpreter then retires as many instructions, and the state is compared; faults are part of the state and the round goes on past them. A failing program, or one that makes either engine panic, is reduced before it is printed (in WebAssembly a panic ends the run). A program that writes to the harness's own pages is dropped, and so is a difference after a page-table entry changed without the `invlpg` that belongs to it, when either translation may be used; `hunt` prints how many were (`given_up`, `stale_translations`), and more than a tiny share of them hides bugs. The normal suite runs a few fixed seeds of each configuration. After a change to a generator, run it for longer, with several processes on different seeds: The `repeats` ones start the program over several times a round, at either privilege level, from a mapping it changes, with nothing flushed or rewritten in between: a table of where jumps led (`wasm::JumpTargets`, the return rings) is emptied whenever code is written, so in the others an entry seldom lives long enough to go stale, and they miss a table that ignores `invlpg` or the privilege level. The `ordinary_floats` ones draw operands and an MXCSR for which the JITs compute floats in line, with a few values near the ends of the range, and many more fused multiply-adds, AES and `pclmulqdq`: on WebAssembly 68 % of their float arithmetic runs in line against 50 % in the plain `floats` one (on aarch64 it is 88 % and 87 %).

```
UEMULATOR_FUZZ_SECONDS=600 UEMULATOR_FUZZ_SEED=1 cargo test --release -p uemulator --lib -- \
  --ignored --nocapture diff_fuzz::hunt
```

`UEMULATOR_FUZZ_SEED` is the starting seed in millions and `UEMULATOR_FUZZ_CONFIG` picks one configuration by index. `UEMULATOR_FUZZ_OFFSET` skips that many programs, to go straight to a reported seed. It compares the two engines, so outside `transparent` it cannot see a bug in code both share (`Cpu::rep_bulk`, the page walk), nor one that needs a second vCPU or a mode change.

`diff_fuzz::native::hunt` (`diff_fuzz/native.rs`, x86-64 hosts, by hand) looks at the interpreter alone: single random instructions against the host's own CPU, or Rosetta. It prints the differences by opcode and judges nothing, since undefined flags differ between vendors.

`cpu/random_tests.rs` looks for panics only: random instructions on random registers, tables and modes, and in `cpu/svm.rs` random VMCB fields. After a change to the interpreter run it for longer, with overflow checks to catch address arithmetic that wraps:

```
RUSTFLAGS="-C overflow-checks=on" UEMULATOR_RANDOM_CASES=150000 UEMULATOR_RANDOM_SEED=2 \
  cargo test --release -p uemulator --lib -- random_instructions random_vmcbs
```

## Hardware corpus

`cpu/hwcorpus/`: 11,726 snippets and compiled C programs whose expected state was recorded on a real x86 CPU (`hack/hwcorpus/`), each replayed on the interpreter and the JIT. See 37.

## Boot tests (`tests/boot.rs`, `#[ignore]` unless cached assets exist or `UEMULATOR_BOOT=1`)

Use the same download cache as the example. Collect console output, stop at a match or timeout:

1. M1: output contains `Linux version 6.12`.
2. M2: no initrd → `Kernel panic - not syncing: VFS: Unable to mount root fs` then `ExitReason::Reset` (via `panic=-1`).
3. M3: with initrd → installer init/userspace output (e.g. `Debian GNU/Linux installer` / `Run /init as init process`).
4. M4: same as M2 with JIT on; differential suite green; wall-clock budget recorded.

Both `JitMode::Off` and `On` run in CI-equivalent local runs. Record MIPS (icount / wall) in test output to track perf.

## Debug aids (behind `log` hook, off by default)

Opcode coverage report (#UD sites), last-N-instruction trace ring dumped on triple fault, `cc_op` histogram, TB stats (translated, flushed, chained).

Done differently: `--debug` (`MachineConfig::debug`) dumps on exit the CPU state, the last instruction addresses (`Cpu::trace`), a histogram of the instructions that went through the interpreter from JIT blocks (`Cpu::helper_histogram`, what is left to lower), one of a guest hypervisor's #VMEXITs, and the guest's kernel log scanned from RAM. Not done: a #UD-site report, a `cc_op` histogram and reporting of the JIT's block counts (`JitStats`: translated, flushes, links), which only tests read.
