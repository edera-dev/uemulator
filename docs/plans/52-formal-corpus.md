# The hardware corpus as an oracle for a formal model

**Status:** in progress.

Plan 37's corpus was built to find emulator bugs. This plan makes it exact and broad enough that a formal model of x86-64 in Lean can be checked against it: for every step a program can take in user mode, what the silicon did, with nothing left to the reader of the Rust code.

What a formal model needs that a regression corpus does not:

- **One instruction at a time.** A model is a step function, so a case should be one transition: state, bytes, state. A compiled program checked only at its end says little about which step is wrong.
- **Whole input spaces where they are small, dense grids where they are not.** An 8-bit add has 2^17 inputs; all of them can be recorded.
- **Decoding as a function.** From bytes to an instruction length, or to #UD or #GP, for arbitrary bytes and prefixes and not only for encodings somebody formed properly.
- **What is touched, not only what changes.** The bytes an instruction reads and writes, and which fault wins when several apply.
- **Undefined behaviour named as such.** A result the manuals leave open must be recorded, marked, and never mistaken for architecture.
- **The memory model.** What several processors may observe.
- **A format that can be read without the emulator.** Written down, exported, and read by a Lean program.

## Rules

- Every expectation comes from the host CPU. Nothing is computed by a model and nothing is edited by hand.
- A committed expectation is compared with the emulator unless the manuals of both vendors leave it open or the vendors differ; then the data still holds what the host did, and says that it is not compared and why.
- Provenance (vendor, family, model, stepping, microcode, CPUID features) goes with the data.
- Recording the same thing twice gives the same bytes. A case whose outcome varies between runs is dropped or recorded as varying, never kept by luck.
- An emulator bug the data finds is fixed, with the case as its test. One that cannot be fixed is listed in `known_failures.txt` with its reason.

## Parts

### Transitions: single-step traces

### Tables: exhaustive and grid inputs

### Decoding

### Segmentation and 16-bit code

### Footprints, alignment checks and fault priority

### Memory ordering and self-modifying code

**Litmus tests** (`hack/hwcorpus/litmus*`, `data/litmus.txt`, `hwcorpus/litmus.rs`): 487 programs of two to four processors, each with every outcome the manuals allow, whether the host showed it, and the outcomes that are ruled out.

- *The tests* (`litmus_tests.py`): every program of two processors with two dword accesses each to two places (`2x2/`, all the two-processor cycles and coherence shapes at once); SB, MP, LB, S, R and 2+2W with mfence, a locked instruction, xchg, sfence, lfence and cpuid on either side; WRC, RWC, WWC, ISA2, W+RWC, IRIW and the three-processor SB, LB and 2+2W; store forwarding of every overlap, from another size and gathered from two stores; mixed sizes in a line and across lines; non-temporal stores (movnti, movntdq, maskmovdqu, movdiri, movdir64b) and clflush, clflushopt, clwb and prefetchw; rep stos and movs; whether loads and stores of 2 to 64 bytes tear at every kind of alignment, and locked instructions across lines and pages.
- *The model* (`litmus_tso.py`): an operational x86-TSO, explored exhaustively: a FIFO store buffer per processor with forwarding byte by byte, extended with non-temporal stores that only overlap, sfence and stronger fences order, string stores whose elements are in any order, and accesses that are several where the manual promises no atomicity. The promise differs by vendor: Intel's includes a misaligned access of up to 8 bytes within a cache line (SDM vol. 3, 9.1.1), AMD's only one within a naturally aligned quadword (APM vol. 2, 7.3.2), and only AMD's covers 16 aligned bytes for every instruction. It is written to be read, as a sketch for the Lean one. Where the manuals only say "may be several accesses", the model takes one per naturally aligned quadword, and bytes for maskmovdqu. No manual names a unit, so in the 29 tests with such an access wider than 8 bytes (`unit-unspecified` in the file) an outcome also passes if, whichever byte is looked at of each value, a listed one agrees with it. Both allowances were added after the emulator tore vectors at elements (`vmovups zmm` is 16 dwords in the interpreter): it is allowed, but the host never did it.
- *The format*, text: per `test`, its `memory` (bytes per instance, then name@offset:size), non-zero `init`, each processor's operations beside their assembly (`P0 W4 x 1 | mov ...`), its machine `code` (r15 is the instance's memory, results in r8-r13, rsi, rdi), what is `observe`d, the size of the largest `runs`, and per `outcome` a verdict (`sequential`: also under sequential consistency with whole accesses; `allowed`: by both vendors; `sdm` or `apm`: by one), the order of magnitude of its count (`-`: never seen) and the values in the order of the `observe` lines, in hexadecimal, `*1` being the byte 1 all over. A `forbidden` outcome is one a machine with no ordering at all could show and the architecture rules out; none was ever seen, or the recording would have stopped. Of a test with more than 24 only their number is kept.
- *Not deterministic.* This file is the exception to the rule above: how often an outcome comes up changes from run to run. Recording merges into the file: seen stays seen and the largest magnitude is kept, so a second recording changes only what it adds. An unseen allowed outcome is a fact about this host in this many runs, nothing more.
- *Recording*: `python3 hack/hwcorpus/litmus.py [--instances 1e8] [--only REGEX]`, `--show` prints counts and writes nothing, `--model` recomputes the verdicts alone. The committed run has 5e5 instances of each test, on 4 virtual processors, and 4096 of those that split a lock: the hypervisor throttles bus locks to a third of a millisecond each (the process is not killed).

The file lists 654 outcomes beyond sequential consistency with whole accesses (48 of them by one manual only); the host showed 140, none of the 48:

- Every TSO relaxation: store buffering, past sfence, lfence and the line flushes too, and never past mfence, a locked instruction or cpuid; n6, n7 and forwarding from every overlap. Non-temporal stores pass later stores, and sfence stops that. No forbidden outcome.
- A load wider than the processor's own store does see its bytes together with old bytes from the cache (`halves2` to `halves16`: each of two processors stores half and loads the whole, and both miss the other's half). A model whose loads wait for a partly overlapping store to drain is too strong.
- No access within a cache line ever tore, whatever its size up to 64 bytes and its alignment, though neither vendor promises it past 16; ones across lines and pages do, and so do two such stores, which leave halves of each.
- No string instruction showed its last element before its first, with elements going up or down.

`litmus.rs` runs the same machine code, driver included (`litmus_driver.S`), on threaded vCPUs, interpreter and JIT, and fails on an outcome the APM does not allow. It has only been run on an x86 host, where it is a weak check of the emulator's barriers: the host's own ordering hides a missing one, and with `Cpu::full_barrier` made empty every test still passed, at 30000 instances of the store-buffering ones too. Unfenced store buffering shows itself there in the JIT some 10 times in 30000 instances and in the interpreter not at all, so the 128 instances of the ordinary run cannot be relied on to notice a missing fence, nor a rare tear. What it does check there is atomicity and that the programs run. It is meant to be run for longer on aarch64: `UEMULATOR_LITMUS_INSTANCES=100000 cargo test --release -p uemulator --lib litmus::more -- --ignored --nocapture`. `cpu/smp_litmus.rs` stays: it aims at the emulator's own ways of making an access.

**Self-modifying code** (`smc_categories.py`, category `smc`): 1114 cases of the ordinary format, in ring 3, 64-bit and 32-bit.

- 69 kinds of store in 64-bit code and 61 in 32-bit code (every width, read-modify-writes, strings, push and pop, SSE, AVX, AVX-512 masked, compressed and scattered, MMX and x87) into the instruction that follows, at distances of 0, 1 and more instructions, and into a function between two calls of it; loops that rewrite what is above them; one byte that changes the length of an instruction and so the decoding of the rest; instructions patched on either side of a page boundary; functions copied into a buffer, run and copied over.
- The same stores through a second linear address of the page (`runner.c` maps the code twice for override 60, `OVERRIDE_CODE_ALIAS`), followed by cpuid, which the SDM requires there (vol. 3, 9.1.3), as after non-temporal stores; and data stored through one address and loaded through the other, which needs nothing.
- Bytes that decode two ways: entered past a prefix, inside immediates, at every offset, and a jump into itself.
- 240 random programs, a function that rewrites itself and is rewritten by its caller. `python3 hack/hwcorpus/hunt.py smc --seed 7 --repeats 50` makes 5000 others.

Left out: code whose result rests on an undefined flag (one patch of `hidden_patched` made a `rol` by 20, whose OF is undefined, and got another byte); a string instruction that overwrites itself while it runs, whose outcome depends on when the processor fetches it again; stores through an alias without a serializing instruction, for the same reason; cross-modifying code, whose protocol `smp_tests.rs` checks on the emulator; persistence (what clwb and sfence are for), which no program can observe; memory types other than write-back.

### Undefined, vendor-specific and host-only behaviour

### Format, export and the Lean reader

## Not reachable

The recorder is a user process, so ring 0 (paging structures, control registers, interrupt delivery, SVM and VMX) cannot be recorded here: the recording host has no KVM device, no loadable modules and no `/dev/mem`.

## Bugs found and fixed

- An aligned 16-byte EVEX store (`vmovdqa64 [m], xmm`) was made an element at a time in the interpreter, which the JIT falls back to for forms it does not compile, so another vCPU could see half of it; both manuals promise one access (SDM vol. 3, 9.1.1; APM vol. 2, 7.3.2) and the host never tore it. A long litmus run found it (3 times in 60000), `smp_litmus.rs` shows it every time. `Cpu::store_vector` now writes a whole lane at once.
- Self-modifying code: none found, in the 1114 cases and 8 `hunt.py smc` runs with other seeds, on both engines.
