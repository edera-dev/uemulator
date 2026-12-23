# One lowering for three JIT backends

**Status:** in progress (2026-12-18). The parity census is built (`jit/parity_tests.rs`, `hack/jit/parity.sh`), the x86-64 backend's pinned registers, deferred flag records and flags stub are built, and the shared lowering layer has its first family (`jit/lower.rs`, the ALU forms); the rest of the layer and the remaining x86-64 parity work below are designed, not built.

The aarch64 (`jit/emit.rs`), x86-64 (`jit/emit_x64.rs`) and WebAssembly (`jit/emit_wasm.rs`) generators are three hand-written translators of the same decoded instructions, about 9,000 lines each. Each lowering is written three times (rorx, VEX vpshufb, the bare string forms and the dead rotate flags of round 3 in `45-qemu-tcg-bench.md` were), and what each backend lowers drifts: a form is inline on one and goes to `helper_exec` on another. A little is shared already: `jit/helpers.rs` decides flag liveness (`flag_record_needed`, `flags_dead_after`), which string forms are inline (`inline_long_string`, `inline_rep_string`) and what ends a block, and `jit/vector.rs`'s lane engine turns a vector instruction into a `VectorOp` that each backend implements.

This plan:
1. measures the drift (done: the census below);
2. moves the decisions of the scalar integer core into shared code, the way the lane engine does for vectors, so that a lowering is decided once and each backend only supplies primitives;
3. closes the gaps the census shows;
4. brings the x86-64 backend up to what aarch64 got in rounds 14 and 15 of `20-jit-perf.md`: pinned guest registers, deferred flag records, lazy flags evaluated in a stub.

## The census

`jit::parity_tests` replays every case of the hardware corpus (`cpu/hwcorpus/`, 11,726 snippets and compiled programs, `37-hardware-corpus.md`) twice: on the interpreter one instruction at a time, counting each instruction form it executes, and on the JIT with `Cpu::helper_histogram` on, counting each form the block code sent to `helper_exec`. A form is an `Insn::histogram_key`: opcode, group selector, prefixes, VEX/EVEX, operand size, register or memory operand (the `--debug` histogram's key). Per backend and form that gives executions and interpretations:

- **inline**: never interpreted;
- **interpreter**: interpreted every time it ran;
- **partial**: some of the time. That is an inline lowering's own fallback: a page crossing, a misaligned operand, a TLB miss to MMIO, an operand value the lowering refuses (a zero divisor, a float the host would round differently, `31-host-fpu.md`). A repeated string instruction counts one execution per iteration but one interpretation per call, so any interpretation of one shows as partial.

Each test (one per corpus category) writes `<backend>/<category>.tsv`; `hack/jit/parity.py` adds them up and prints the tables below. A backend can only run its own generator, so:

```
hack/jit/parity.sh DIR          # the host's native backend and wasm32 (needs Node 24: Node 22
                                # keeps every compiled block alive and runs out of memory)
```

and the third from another host into the same `DIR`. On an x86-64 Linux host the aarch64 census also runs under qemu-user, about five minutes:

```
apt-get install gcc-aarch64-linux-gnu libc6-dev-arm64-cross qemu-user
rustup target add aarch64-unknown-linux-gnu
CARGO_TARGET_AARCH64_UNKNOWN_LINUX_GNU_LINKER=aarch64-linux-gnu-gcc \
CARGO_TARGET_AARCH64_UNKNOWN_LINUX_GNU_RUNNER="qemu-aarch64 -L /usr/aarch64-linux-gnu" \
UEMULATOR_JIT_PARITY=DIR cargo test --release --target aarch64-unknown-linux-gnu -p uemulator \
  --lib -- --ignored jit::parity_tests::
```

qemu's `max` CPU has every extension the generator asks about (LSE, RCPC, SHA2, CRC32), so this is the census of an Apple-class host. The x86-64 census depends on the host's vector extensions; the header line of each file says which (`UEMULATOR_TEST_HOST_VECTOR`, `emit_x64::HostVectorFeatures`).

What the census does not see: forms the corpus does not contain (system instructions, most of the kernel's privileged paths), and work done out of line without `helper_exec` (`helper_whole_vector`, the flag helpers, `Cpu::rep_bulk`, the float lane code), which costs less than a fallback but is not inline either.

### Results (2026-12-18, main at c2aa7db)

x86-64: a 4-core Intel Xeon VM (AVX-512, VAES, VPCLMULQDQ, SHA), every vector lowering on. aarch64: qemu-user on the same host. wasm32: Node 24.11.

| backend | forms | inline | partial | interpreter | executions interpreted |
|---|---:|---:|---:|---:|---:|
| aarch64 | 2719 | 1251 | 391 | 1077 | 0.70% |
| x86-64 | 2719 | 1242 | 391 | 1086 | 0.70% |
| wasm32 | 2719 | 1212 | 382 | 1125 | 1.04% |

57 forms are treated differently by at least one backend. Grouped:

| forms | aarch64 | x86-64 | wasm32 | what |
|---|---|---|---|---|
| adc and sbb at 8 and 16 bits, every operand form (28) | inline | inline | interpreter | the WebAssembly generator lowers adc/sbb at 32 and 64 bits only (`06-jit.md`) |
| bare cmps and scas at every size (8) | inline | interpreter | inline | x86-64 lowers bare movs, stos and lods but not the compares (`Gen::long_string`) |
| `xchg r8, r8` (1) | inline | interpreter | inline | x86-64's xchg lowering takes 16 to 64 bits only |
| scalar FMA, `vfmadd*sd`/`ss` register and memory forms (9) | partial | partial | interpreter | WebAssembly has no fused multiply-add that rounds once |
| AES-NI, VAES, PCLMULQDQ, VPCLMULQDQ (11) | inline | inline | interpreter | WebAssembly has no AES or carry-less multiply instruction; each goes through the whole interpreter instead of a helper |

1077 forms go to the interpreter on every backend; the most executed in the corpus are the scalar FMA memory forms, `mul r/m8`, VEX `vmovd`/`vmovq` between general and vector registers, `mulss`/`mulsd` with a memory operand, `vroundsd`, x87 arithmetic and `vextracti128`. Those are coverage, not drift: project 4's burn-down of the plan-45 rows decides which matter. (It did: the 8- and 16-bit multiplies are lowered since, `vmovd`/`vmovq` already were, x87 got a short path in the helper, and none of the others shows on any row or in a Debian boot; see 06-jit.md, "What the exec helper does before the interpreter".)

## The shared lowering layer

Today each generator's `try_inline` is one long `match` on the opcode that both decides (is this form lowered here, which operands, register or memory, what flag record, is the record live) and emits. The decisions are the same on every backend and are where the drift comes from; the emission is what differs.

The layer moves the decisions into `jit/lower.rs`, compiled for every JIT host:

- `lower::lowering(&Insn) -> Option<Lowering>` is the only place a migrated family is recognized: opcode, prefixes, LOCK, operand size, the `66`/`67` rules (`plain`, `wide`, `word` in each `try_inline` today), operand roles. `Lowering` is a small backend-neutral description, for the first family `Alu { op, size, dst, src }` with operands `Reg { reg, high }`, `Mem` or `Imm`. Flag liveness (`helpers::flag_record_needed`) stays where it is and is handed in with the instruction.
- `trait Lower` is what a generator implements: one method per lowering kind, built from its existing primitives (load and store of a guest register, the TLB probe and its slow path, an ALU operation with its flag record, a helper call, exits). Its `accepts(&Lowering)` is where a backend declines a form it cannot or does not yet lower, with the reason next to it, so a gap is one visible line and shows in the census.
- Each `try_inline` starts with `if let Some(l) = lower::lowering(&insn) { ... }` and the migrated family's arms leave its `match`.

That is the lane engine's shape (`vector::legacy_form` and friends produce a `VectorOp`, each backend maps it to host instructions), applied to scalar code. A full micro-op IR (`05-ir-interp.md`) is not the goal: each backend keeps its own instruction selection, which is where aarch64's shifted narrow operations, x86-64's memory operands and WebAssembly's locals pay off.

It must not cost generated-code quality. Every migration step compares the code emitted for the whole corpus before and after (it must be byte for byte the same unless the step says why not) and the plan-45 rows. The census records it: each test also writes the byte count and an FNV-1a hash of every translation it caused, with relocations and cross-page link words (host addresses, which move from run to run) hashed as zeros (`jit::code_digest`), and `hack/jit/parity.py --code DIR` prints them for diffing two censuses. A WebAssembly block names decoded instructions and link cells by their linear-memory addresses, which move whenever the binary's static data changes, so there only the byte counts compare across builds.

Order: the ALU family first (add, or, adc, sbb, and, sub, xor, cmp, test in every operand form), then inc/dec, neg/not, mov and movzx/movsx, lea, shifts and rotates, imul, setcc/cmovcc, push/pop, then the forms behind the gaps above.

### Built so far

- `jit/lower.rs` with `Lowering::Alu` (the `00`-`3d`, `80`/`81`/`83`, `84`/`85` and `a8`/`a9` forms without LOCK), the shared `Dst`/`Src` operands, `named_register` and the ModRM operand helpers, the `ALU_*` numbering and `Shape` (the LOCK/`67` rule). Each generator matches `_ if Lowering::of(&insn).is_some()` where its three ALU arms were and implements `Lower` with its existing `Gen::alu`; the WebAssembly one declines 8- and 16-bit adc/sbb in `accepts`.
- The census code digest, unchanged by the move on x86-64 for every corpus category and with the same byte counts on wasm32.

Gaps closed since the census above (`hack/jit/parity.sh` shows each form inline on every backend now):
- adc and sbb at 8 and 16 bits on WebAssembly (28 forms): its `Gen::alu` already masked the result to the operand size and recorded the carry-in, so the refusal in `accepts` was all that kept them out.
- bare cmps and scas on x86-64 (8 forms), in `Gen::long_string`: both operands are read before rsi/rdi move, and the compare runs last so the host flags serve a following jcc.
- `xchg r8, r8` on x86-64, ah..bh included.

After them the census (same corpus and hosts as above) has x86-64 equal to aarch64, 1251 forms inline, and wasm32 at 1240. The 20 forms still treated differently are scalar FMA and AES-NI/PCLMULQDQ on WebAssembly, which has no instruction for either; they could call a helper instead of the whole interpreter.

To add a lowering now: if its family is in `lower.rs`, describe the form there and every backend gets it through its `Lower` method, or declines it in `accepts` with the reason; otherwise add a `Lowering` variant, its recognition and a `Lower` method, implement it on each backend you can, and decline it on the rest. Either way give it a differential case, and the census shows any backend that still interprets it.

## x86-64 block code against aarch64's

On this host the x86-64 backend is what runs, and it trails aarch64 where rounds 14 and 15 changed aarch64: it keeps every guest register in `Cpu::gpr`, stores every live flag record as three stores, and evaluates lazy flags in Rust (`helper_cond`, except a `Sub` record, which `rebuild_flags_from_sub` redoes inline). Run with plan 45's harness on this x86-64 container (`hack/perf/tcg/run.py`, 3 interleaved rounds against QEMU 8.2's TCG), gzip compress and the shell's builtin loop are even (5.49 s against 5.43 s, and 9.70 s against 9.27 s), where plan 45's aarch64 rounds have uemulator 1.4x and 1.75x ahead on them.

A `perf` profile (software clock, no hardware counters in this VM) of those rows, each sample mapped onto the dumped code buffer and classed by what the host instruction does:

| | shell builtins | gzip compress | cpu-int |
|---|---:|---:|---:|
| block code, of all samples | 86% | 86% | 83% |
| guest register loads and stores (`Cpu::gpr`) | 23% | 30% | 26% |
| TLB probe | 26% | 24% | 23% |
| chain stub and other prologue stubs | 10% | 6% | 10% |
| lazy flag records | 7.5% | 8% | 8% |
| `icount` and the exit checks | 4.4% | 3.9% | 4.1% |
| ALU work, moves and the rest | 29% | 28% | 29% |

Samples land on the instruction after a stalled one, so a guest load's miss shows up on whatever follows it (often a register load); the register share is an upper bound. Weighted by those samples, guest rax, rdx, rcx and rsp are about 60% of the guest register accesses in hot blocks.

So, in order:
1. **Pin rax, rcx, rdx and rsp in r12-r15**, which needs the slow-path parking registers moved to frame slots (as aarch64 moved x22..x28's roles), and a shared stub that spills and reloads them around helpers that see guest registers.
2. **Defer flag records** whose operands sit in pinned registers, as `Gen::pending_flags` on aarch64.
3. **Evaluate lazy flags in a stub** in the prologue instead of `helper_cond` (3% of samples on the builtins row).

The results go in this plan as they land.

### Pinned registers (built)

Guest rax, rcx, rdx and rsp live in r12-r15 (`emit_x64::PINNED`, `06-jit.md` "Pinned guest registers"). The slow paths' parking registers moved to frame slots; helpers that see guest registers are called through `arch_x64::pinned_call`, which stores and reloads the four; the trampoline loads them and `exit_ok` stores them.

Plan-45 rows on this container, main against the change, medians of 5 interleaved rounds (host seconds; run-to-run spread was 5-18% on most rows, so only the larger differences mean anything):

| row | main | pinned | |
|---|---:|---:|---:|
| boot (direct kernel) | 1.92 | 1.86 | 1.04x |
| gzip compress | 5.57 | 5.15 | 1.08x |
| gzip decompress | 1.81 | 1.63 | 1.11x |
| openssl sha512 | 1.56 | 1.48 | 1.05x |
| openssl aes-256-cbc | 4.46 | 4.21 | 1.06x |
| openssl aes-128-ctr | 2.44 | 2.28 | 1.07x |
| openssl rsa2048 sign | 6.38 | 5.94 | 1.07x |
| shell builtins | 9.80 | 8.37 | 1.17x |
| shell text | 15.89 | 15.10 | 1.05x |
| CPU integer | 4.08 | 3.82 | 1.07x |
| vector SSE2 | 4.43 | 4.19 | 1.06x |
| memory, vector AVX2/AVX-512, fork+exec, cpu-fp | | | within 1% |

The same profile as above, on the pinned build: guest register loads and stores went from 23% to 10% of the shell row's block-code samples; most of what is left is the skid of guest loads (a sample lands on the instruction after a stalled one).

### Deferred flag records (built)

A register-only ALU instruction whose destination and source are pinned registers or constants keeps its lazy flag record in the generator (`emit_x64::PendingFlags`), as aarch64's `Gen::pending_flags` does: it is stored only when something can read it (a call out, a write to a register it names, a reader of the record, a block exit, or the start of an out-of-line path, which carries the record as it was where it branched off), and a later flag writer usually replaces it first. A cmp's record names both operands and is worked out again when stored; a test's only when both operands are one register; a writer whose source is its own destination only for a logic operation. Only instructions `keeps_pending_flags` lists run with one pending.

With four pinned registers few records qualify. The profile's lazy-flag-record share went from 8.2% to 7.3% on the shell row and from 8.6% to 7.7% on aes-256-cbc. Wall time, pinned against pinned and deferred, medians of 7 interleaved rounds of five rows on this container (spread 10-20%, one shell round at 25 s): aes-256-cbc 4.51 to 4.01 s, gzip compress 5.48 to 5.37 s, gzip decompress 1.75 to 1.71 s, shell builtins 8.98 to 9.21 s, cpu-int 3.91 to 4.02 s. Only the aes row's difference is clearly larger than the noise.

A record is deferred only when a later flag writer of the block replaces it before anything stores it on the block's likely path (`emit_x64::record_replaced_later`): a deferred record that gets stored anyway costs the same three stores, and a cmp's more, since its difference is worked out again. That rule came from a regression the coordinator's bisection found: mem-read's loop is one block, `mov rdx, [rax]; add rax, 8; add rsi, rdx; cmp rax, rcx; jne` back to its head, and blocks run on past a conditional branch, so the hot path is the jne's side exit. Deferring the cmp moved its store onto that side exit with the recomputation in front, which cost about a cycle per iteration: 2.37 s pinned against 2.73 s deferred, medians of 6 interleaved rounds on an idle container. A backward conditional branch now counts as storing the record. With the rule the loop's code is the same as the pinned build's, and mem-read was 2.58 s against 2.62 s (8 rounds, ranges overlapping); aes-256-cbc kept its gain (3.55 s pinned, 3.17 s deferred) and shell builtins went from 7.04 to 6.83 s.

### The flags stub (built)

Counting `helper_cond` calls by record kind over the shell builtins, shell text and cpu-int rows (after deferral; a `Sub` record was already rebuilt inline): about 360M calls, 118M from `Eflags` records (after bt and the interpreter), 106M `Logic`, 102M `Dec`, 29M `Add`, 13M `SzpCfOf` and 1M `Inc`. `arch_x64::flags_stub` now puts the record's flags into the host's for all of those but `SzpCfOf`, adc and sbb, and the condition is a host jcc or setcc after it, as on aarch64 (round 14 of `20-jit-perf.md`):
- sub, add and logic records are redone at 64 bits on operands shifted up by 64 - 8 × size (`cmp`, `add` of the operand recovered from the result, `test`), which leaves CF, ZF, SF and OF those of the narrow operation;
- inc and dec the same way, then `stc`/`clc` put back the carry-in their record holds, since the add or sub replaced CF;
- an `Eflags` record is loaded with `popfq`, masked to the arithmetic flags so DF, TF and AC stay clear; that one also gets PF right, the others not, so parity conditions still call Rust.

It returns rcx = 1, or 0 for a record it does not handle, which the caller tests with `jrcxz` (flag-free, the only branch that is) on the way to `helper_cond`. `the_flags_stub_matches_the_interpreter_for_every_record` runs it against `Cpu::condition_holds` for every record kind, size, boundary operand pair and condition.

On the shell builtins and cpu-int rows `helper_cond` and `flags::compute` went from 4.5% of all samples to 0.7%.
