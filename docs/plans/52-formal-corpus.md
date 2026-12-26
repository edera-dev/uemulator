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

`hack/hwcorpus/footprint.py` finds what each instruction form touches, and `priority.py` which of several faults it reports. Both run one instruction at a time through `footprint.c`, a ring-3 recorder whose window of eight pages can each be made absent, read-only or read-write with `mprotect`, and write the format documented at `write_file` in `footprint_host.py`: a **form** (code bytes and starting state) has results, each a **sweep** (page layout, state, the positions tried) and the outcomes at its positions, run-length encoded. An outcome is the vector, error code, where RIP and CR2 point, and everything that had changed when the fault was taken; identical sweeps, outcomes and whole profiles are stored once. `read_file` reads it back, and

```
python3 hack/hwcorpus/footprint.py                      # records data/footprint.bin
python3 hack/hwcorpus/priority.py                       # records data/priority.bin
python3 hack/hwcorpus/footprint.py --only REGEX --print --out F
python3 hack/hwcorpus/footprint.py --table crates/uemulator/src/cpu/hwcorpus/data/footprint.bin
```

The last prints the table a model wants, one line per form: bytes accessed, bytes written (both relative to the operand's address), the alignment it needs with RFLAGS.AC clear and set, how many mask bits select an element, and whether it faults with none selected.

**Footprints** (`footprint.bin`, 15,567 forms): every legacy, VEX and EVEX form with a memory operand from the surveyed opcode space, in 64-bit code and a 32-bit subset, plus what addresses memory implicitly: pushes, pops, near and far calls and returns, `enter`, string instructions with and without `rep`, forwards and backwards, with a zero count, bit strings, shifts by zero, failing `cmpxchg`, `cmov` with a false condition, `xsave` images. The operand slides across a page boundary with the page above or below absent, then read-only, so the first and last byte read and written show as the positions that fault; it slides through 64 misalignments with AC clear and set; and a masked form runs with every single mask bit and with none.

What a model should know that the operand size does not say:

- A read-modify-write form needs write permission even when it changes nothing: a failing `cmpxchg`, `bts` of a set bit, a shift or rotate by 0. `cmov` reads its operand whatever the condition. `rep` with a zero count and an EVEX or `vmaskmov` form with no element selected touch nothing.
- Fault suppression is per element for EVEX forms whose element *k* feeds result element *k*, scalars and broadcasts included. Permutes, shuffles, packs, `vpmaddwd`, `vpmaddubsw`, `vmovddup` and the `vextract*` stores access the whole operand whatever the mask.
- `enter` probes the new top of the stack for writing although it stores nothing there. `movsxd r16, m` reads two bytes. `vmovddup ymm` reads all 32.
- `cmps` with both operands absent reports the one at `rdi`.

**Alignment checks**: Linux sets CR0.AM, so ring 3 gets #AC by setting RFLAGS.AC. Measured on this processor: a general-purpose, x87 or scalar operand is checked at its size; a ten-byte real or BCD at 8; `fnstenv`, `fldenv`, `fnsave` and `frstor` at 4 (2 with a 66 prefix); `maskmovq` and `maskmovdqu` at 8; packed operands of 16 bytes and more, masked EVEX scalars, `vmaskmov`, compress, expand, gathers, scatters and the 8-byte forms of `vcvtph2ps` and `vcvtps2ph` never. Operands that must be aligned raise #GP, not #AC. A non-canonical address comes before #AC, and #AC before a page fault. The emulator implements this in the interpreter alone: with AC set, at CPL 3 and with CR0.AM, every instruction goes through `step_debug`, as under a debugger, so generated code tests nothing it did not test before.

**Fault priority** (`priority.bin`, 655 forms): each instruction with its operand at 19 addresses (writable, read-only, absent, straddling either way, non-canonical, at the end of the lower half, each aligned and not), under every combination of AC and TF, in groups: `accesses` (loads, stores, read-modify-writes, locked, aligned vectors, divides by zero, images with reserved bits, through DS and SS), `undefined` (#UD forms at bad addresses), `pairs` (both operands of `movs`, `cmps`, `push m`, `pop m`, `call m` at every pair of addresses), `floating_point` (an unmasked SIMD exception against a faulting operand, and exceptions of several elements under all 64 sets of masks) and `x87_pending` (a pending #MF against #UD, #PF, #GP, #AC).

**Hosts**: both files were recorded on intel-6-207-2 (`provenance.json`), and no emulator change rests on anything else. A second recording on intel-6-85-7, compared outcome by outcome and not kept, gave the same answer at every position of every form that processor has: all of `priority.bin` but the two `movdir64b` forms, and all of `footprint.bin` but the 60 forms of BF16, AVX-VNNI, `movdiri` and `movdir64b` it lacks. So what is measured here and not in a manual (the order of `cmps`, the alignment exemptions, CR2 of a masked store) is common to two Intel generations; AMD has not been asked.

**Replay**: `cpu/hwcorpus/footprint.rs` and `priority.rs` run every form on the interpreter and the JIT in ring 3 with the same page protections and compare vector, error code, RIP, CR2 and all state. The footprint tests take the first and last position of every run, plus the powers of two with AC set; the ignored test `hwcorpus::footprint::every_position` takes all of them, or those of `UEMULATOR_FOOTPRINT_FILE`.

**Recorded but not compared**, each with its reason in the file: CR2 within the long x87, `fxsave` and `xsave` images; misaligned `fxsave` and `xsave` images with AC set (#AC or #GP is up to the processor); which init-state components `xrstor` reads; FOP, FIP and FDP in images (AMD stores them only with a pending exception); #AC exemption of packed operands (AMD's manual lists #AC for them; not measured on AMD); CR2 of a masked store with an element across the boundary (Intel reports the last byte of the operand); faults and order of `maskmovq` and `maskmovdqu`; the read order of `iret` and `retf` frames; registers `popa` had loaded; condition codes after an unmasked #IA from `fcom`; #SS against #GP when an address is non-canonical through SS and misaligned besides.

**Left out**: privileged instructions and #AC outside ring 3; 16-bit code; segment-limit faults (the segmentation part has those); alignment checks of masked narrowing stores with no element selected; and the half-precision and Intel-only forms the emulated processor does not have.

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

All of this part comes from one Intel processor, family 6 model 207 ("Which processor" below). Nothing here was measured on an AMD processor. What the manuals say is written down from memory, in `undefined_table.py`, which marks the rows it is not sure of.

**Undefined flags and results.** `hack/hwcorpus/undefined.json` has a row per mnemonic, operand size and condition on the count: what the SDM and the APM leave defined, unchanged or undefined, and for each undefined flag, C code or result the rule this processor follows, as a formula over the instruction's inputs. A rule is written only if it held for every sample, on operands with extra weight on the edges; every undefined item found had one, so none depends on anything but the instruction's own inputs and the old flags.

    python3 hack/hwcorpus/undefined.py check      # the table against the masks of the sweep and the other categories
    python3 hack/hwcorpus/undefined.py measure    # rewrite undefined.json from this host
    python3 hack/hwcorpus/undefined.py verify --seed 2 --samples 20000   # the rules, on fresh operands

`check` lists every place where a mask differs from the table, and fails on one that `undefined.py` does not explain. The other categories did not compare the CF of `sar` with a count of the size or more, which both manuals define; the `undefined` category does. The other way round, they compare the ZF of `bt` and its family, which the APM may call undefined, and a few flags of `shld` and `shrd` with a 16-bit operand and a count above 16.

The `undefined` category (1,145 cases) runs each row through the emulator and compares what is defined under exactly that condition. What is not compared is labelled in the case: the flags mask, override 40 (a general register) with 41 (its undefined bits), or 42 (a bit per general register that another processor may answer differently). The recorded state is always the host's.

**Approximations.** `approx.py` measures `rcpps`, `rsqrtps`, `vrcp14`, `vrsqrt14` and the eight x87 transcendental instructions against exact integer arithmetic (`approx_exact.py`). `approx.json` has the result: all 2^32 single precision inputs of the first four, 2^26 doubles of `vrcp14pd` and `vrsqrt14pd`, and random and edge operands of the x87 ones in every rounding mode. On this host `rcpps` is a function of the top 11 fraction bits and `rsqrtps` of the top 10 and the exponent's parity, the exponent only scales the result, the scalar forms agree, no flag is raised, and all four are monotonic; so the two 12-bit ones are tables a model can hold.

`data/approx.bin` (9,539 records, a format of its own described in `approx.rs`) has inputs with what the host answered. The replay does not ask the emulator for the host's bits. It asks for the exact special cases, the exception flags, C2, the sign, and a value close enough: for the reciprocals within the documented bound (1.5 x 2^-12 and 2^-14) of the exact quotient or root, in integers; for the x87 ones at most 1 ulp from the host's answer rounding to nearest and 2 otherwise, which is as far apart as two results within the documented bounds can be (1 ulp and 1.5; 1.35 for `fyl2x` and `fyl2xp1` with y other than 1 rounding to nearest, no bound for them otherwise, where this host reaches a little over 1.5) when ours is correctly rounded. `approx.py verify` holds the host itself to the documented bounds against the exact value. The `approx_forms` category (244 cases) has every form of the four reciprocals with masks, broadcasts, merges, memory and MXCSR's DAZ and FTZ, on inputs whose result is exact.

**x87 pointers, state images, selectors.** The `undefined_state` category (371 cases) reads FIP, FCS, FOP, FDP and FDS from eight kinds of image after 30 kinds of instruction, in 64-bit and 32-bit code, with MXCSR_MASK, the components XINUSE reports, `lar`, `lsl`, `verr` and `verw` on Linux's selectors and the FS and GS bases. This host writes FCS and FDS as zero and updates FOP and FDP only at an unmasked exception (CPUID 7 EBX bits 13 and 6); a processor with neither bit, which is what the emulator models, updates them at every instruction that is not a control one. So those are compared only where both kinds agree.

**What the emulated processor does not have.** `hack/hwcorpus/host_only/` holds 1,240 AVX512-FP16 cases, one for each encoding (`fp16.bin`), 154 of AMX with all tiles before and after (`amx.bin`, in a format `host_only.py` describes), and 22 of TSX, `serialize`, `cldemote` and the load tracking hints (`misc.bin`). The emulator answers them with #UD, which `opcode_map` checks, so they have no Rust tests.

    python3 hack/hwcorpus/host_only.py check      # run them again and compare
    python3 hack/hwcorpus/host_only.py record --seed 7 --scale 20 --output DIRECTORY

A transaction may abort for no reason of the program's, so those cases retry until one commits, or until one aborts with the program's own code; how often is not recorded. `ldtilecfg` accepts a `start_row` past the rows and a width that is no multiple of 4, and the tile instructions after it are then #UD.

**Making more.** `gen.py undefined undefined_state approx_forms` and `approx.py record` write the committed files again, byte for byte. `hunt.py undefined --seed N --repeats N` and `approx.py verify --seed N --samples N` make and check fresh ones.

**Not recorded.** `rdtsc`, `rdrand`, `rdpid` and the like, which are not functions of the case; `sgdt`, `sidt` and `smsw`, which Linux emulates under UMIP; `enqcmd` and `pconfig`, which need a device or ring 0; aborts of transactions by conflict or capacity; and the FP16 estimates (`vrcpph`, `vrsqrtph`) as anything but this host's answers.

### Format, export and the Lean reader

**The format** is [spec/hardware-corpus-format.md](../spec/hardware-corpus-format.md): HWC1 and the opcode maps, the starting state from the seed draw by draw, and the environment a case ran in. The other parts' formats have a section each there.

**The reader and the model** are the Lean package in `lean/` (its README has the details). `hack/hwcorpus/lean.sh` builds it, compares its counts with Python's and runs the model on every case, in about a minute. The reader checks each record against its own seed: the scratch it derives, with the recorded changes laid over it, must have the hash the recorder took of the real memory. All 44,360 cases do, so the derivation, the runs and the hashes are right for a reader written from the spec alone.

The model covers the general-register instructions in 64-bit and 32-bit user code: the ALU group, shifts and rotates, multiplies and divides, bit tests and scans, BMI and ADX, moves, extensions and exchanges, the stack, branches, string instructions, all addressing forms, and page, protection, stack, divide and invalid-opcode faults with their error codes and CR2. It stops a case at the first instruction it does not have.

| category | cases | passed | failed | unspecified | not modelled | too long |
|---|---|---|---|---|---|---|
| alu, shifts, muldiv, bmi, flow, strings, addressing | 4946 | 4946 | 0 | 0 | 0 | 0 |
| bits | 564 | 552 | 0 | 12 | 0 | 0 |
| moves | 829 | 809 | 0 | 0 | 20 | 0 |
| faults | 1193 | 504 | 0 | 1 | 684 | 4 |
| system | 1069 | 150 | 0 | 0 | 919 | 0 |
| sweep64 | 13160 | 8919 | 0 | 12 | 4229 | 0 |
| sweep32 | 6536 | 4376 | 0 | 12 | 2148 | 0 |
| sweep_vex, sweep_vex32 | 3104 | 78 | 0 | 0 | 3026 | 0 |
| programs (10,000 instructions at most) | 1395 | 409 | 0 | 0 | 620 | 366 |
| the vector, x87 and state categories | 11564 | 0 | 0 | 0 | 11564 | 0 |
| all | 44360 | 20743 | 0 | 37 | 23210 | 370 |

With `--fuel 300000`, which takes four minutes, 684 of the compiled programs run to their end and match, 651 reach an instruction the model does not have (nearly all of them vector ones), and 60 are longer still.

A flag the manuals leave undefined is `none` in the model, not a value. 24 of the 37 unspecified cases are in the sweeps and 12 in `bits`, all scans of zero, whose destination the SDM long left undefined; the last is a call to a non-canonical address. Corrupting one byte of a record (a register, RFLAGS, MXCSR, rip, a memory run, a hash, the seed) made exactly that case fail or contradict its seed, each time.

The first complete run had 19 failures, none of them a wrong expectation. Two were bugs of the model: a page fault in a repeated `cmps` or `scas` gives back the flags from before the instruction, and `int3` is a trap. The third is the processor's: **`call rax` to a non-canonical address raises #GP with rsp unchanged and the return address already written below it**, though the SDM's pseudocode has the check before the push (`faults/canonical_target_1`). AMD's processors complete the call and fault on the fetch. The model calls the case unspecified.

The theorems (`lean/X86/Proofs`) say what the formulas the corpus confirmed mean at every input: the flags of an addition are those of a ripple-carry adder, subtraction is addition of the complement, add and adc make a wide addition, and after a compare each condition is the signed or unsigned comparison it is named for, at every width. `step_add_rax_rcx` takes one instruction from its bytes to the next state, for every state. No `sorry`; the bit-vector ones rest on `Lean.ofReduceBool` through `bv_decide`.

**What the corpus gets wrong or leaves out**, found by using it. Correcting any of these changes committed bytes, so they are listed here and not fixed:

- *Undefined flags that are compared.* `sweep64/lock_*` and `sweep32/lock_*`: LLVM disassembles `lock` as an instruction of its own, so `UNDEFINED_FLAGS` never finds the instruction behind it, and 29 cases compare AF after a locked `and`, `or` or `xor`, or the undefined flags of `bts`, `btr` and `btc`. `bmi/mulx_adx_row_*`: 20 cases compare AF after an `xor`. A model that says "undefined" there must not be marked wrong.
- *One case for a whole group.* For the same reason every locked instruction of an opcode is one form, `lock`, to the sweep, which made one case where there are seven (`lock add`, `or`, `adc`, ... with an immediate): 54 forms are missing in 64-bit code and 35 in 32-bit code. The x87 forms that share a mnemonic (`fild` of 2 and 8 bytes) lose some in the same way.
- *A missing immediate.* The sweep takes an instruction's length from LLVM, or from where the probe halted. For a memory operand of the undocumented shl (/6) and test (/1), and for `lock` with an immediate, it has neither, and appends no immediate: the closing `hlt` becomes it. 15 such cases of sweep64 end in the zeros after the code (`sal6_0`, `test1_0`, `lock_14`, ...), and most were dropped for the page fault that follows.
- *No push or pop in sweep32.* Its esp is random, so every push, pop, pusha, popa, pushf and enter faulted and was dropped: 195 forms. `faults` and `system` have a few.
- *Defined flags that are masked.* The sweeps leave out CF and OF after every shift and rotate, also for the counts that define them (zero, which changes none; one for OF; less than the width for CF): about 800 CF and 775 OF results. All flags are left out after a #DE, which leaves them alone. The model compares these with the recorded RFLAGS and they all agree; `shifts` has the masks right.
- *Writes that are not recorded*: in the stack mapping outside its window, and in the code mapping outside the blob.
- *FS.* Its base is the recorder's thread pointer and is not in the file. A case that sets it first is the only kind possible.
- `gen.py flow` no longer gives the committed file: a later change renames a test called `loop`, and the ten cases of that name with it. The records are the same.

The recorder relied on a C compiler's order of evaluation for two of its draws; it no longer does, and the pinned hash and the re-recorded `alu` and `crypto` are the same.

**Coverage.** `hack/hwcorpus/coverage.py` asks this host for every encoding `opcode_space.py` enumerates and looks for each in the code the cases reach. A form is an opcode with its mandatory prefix, W, length, broadcast, register or memory operand and, in a group, ModRM.reg.

| space | mode | forms | covered | none | 1 case | 2-9 | 10 or more |
|---|---|---|---|---|---|---|---|
| legacy | 64-bit | 11292 | 10326 | 966 | 6994 | 3009 | 323 |
| legacy | 32-bit | 5945 | 5193 | 752 | 4161 | 970 | 62 |
| VEX | 64-bit | 2405 | 2371 | 34 | 1460 | 848 | 63 |
| VEX | 32-bit | 2403 | 738 | 1665 | 720 | 8 | 10 |
| EVEX | 64-bit | 6241 | 4905 | 1336 | 3913 | 977 | 15 |
| EVEX | 32-bit | 6241 | 669 | 5572 | 647 | 12 | 10 |

A case is one input. More than half of the covered forms have one, and that is the honest size of the evidence for them: enough to say that the decoder and the operation are the right ones, not that every flag or corner is. The tables and traces of the other parts are where the depth is.

Why the rest have none:

| reason | legacy 64-bit | legacy 32-bit | VEX 64-bit | VEX 32-bit | EVEX 64-bit | EVEX 32-bit |
|---|---|---|---|---|---|---|
| Intel only | 80 | 87 | 2 | 0 | 1276 | 1276 |
| another length or operand has a case | 0 | 0 | 0 | 1633 | 0 | 4230 |
| approximation | 24 | 12 | 32 | 32 | 60 | 60 |
| control flow | 164 | 89 | 0 | 0 | 0 | 0 |
| no reason: a gap | 95 | 255 | 0 | 0 | 0 | 6 |
| not a function of the state | 275 | 140 | 0 | 0 | 0 | 0 |
| only in programs | 1 | 0 | 0 | 0 | 0 | 0 |
| state image | 51 | 19 | 0 | 0 | 0 | 0 |
| vendors differ | 276 | 150 | 0 | 0 | 0 | 0 |

"Intel only" is AVX512-FP16, AMX and the rest of what a Zen 5 has not. "Not a function of the state" is `rdtsc` and `cpuid`, but also what depends on the recorder's kernel. "Control flow" is counted by its prefixes: the plain jumps, calls and returns are in `flow` and `system`. The gaps are the sweep's defects above, and `vpalignr` with W1 in 32-bit code, which LLVM does not name.

The survey itself leaves out `syscall`, `sysenter`, the hypercalls, the 67 and segment prefixes, repeated or misordered prefixes, REX beside VEX, C5 in place of C4, and AMD's own instructions, which this host lacks (SSE4a, `clzero`, `monitorx`, `rdpru`).

Flags that no case compares, for at least one covered form of each mnemonic:

| flag | mode | mnemonics | which |
|---|---|---|---|
| CF | 64-bit | 10 | bsf bsr div idiv sal6 sar shl shld shr shrd |
| CF | 32-bit | 12 | aad aam bsf bsr div idiv sal6 sar shl shld shr shrd |
| PF | 64-bit | 18 | andn bextr blsi blsmsk blsr bsf bsr bt btc btr bts bzhi div idiv imul lzcnt mul tzcnt |
| PF | 32-bit | 20 | aaa aas andn bextr blsi blsmsk blsr bsf bsr bt btc btr bts bzhi div idiv imul lzcnt mul tzcnt |
| AF | 64-bit | 29 | and andn bextr blsi blsmsk blsr bsf bsr bt btc btr bts bzhi div idiv imul lzcnt mul or sal6 sar shl shld shr shrd test test1 tzcnt xor |
| AF | 32-bit | 31 | aad aam and andn bextr blsi blsmsk blsr bsf bsr bt btc btr bts bzhi div idiv imul lzcnt mul or sal6 sar shl shld shr shrd test test1 tzcnt xor |
| ZF | 64-bit | 4 | div idiv imul mul |
| ZF | 32-bit | 6 | aaa aas div idiv imul mul |
| SF | 64-bit | 13 | bextr bsf bsr bt btc btr bts div idiv imul lzcnt mul tzcnt |
| SF | 32-bit | 15 | aaa aas bextr bsf bsr bt btc btr bts div idiv imul lzcnt mul tzcnt |
| OF | 64-bit | 20 | bsf bsr bt btc btr bts div idiv lzcnt rcl rcr rol ror sal6 sar shl shld shr shrd tzcnt |
| OF | 32-bit | 26 | aaa aad aam aas bsf bsr bt btc btr bts daa das div idiv lzcnt rcl rcr rol ror sal6 sar shl shld shr shrd tzcnt |

Most are undefined by the manuals. CF and OF of the shifts and rotates (and of `shld` and `shrd`) are not: they are the sweeps' masks, and `shifts` compares them for the forms it has.

## Which processor

`hack/hwcorpus/provenance.json`, written by `provenance.py`, describes each recording host (family, model, stepping, microcode as the hypervisor shows it, and the CPUID leaves a result can depend on) and says which one recorded each data file. A cloud machine can resume on other hardware between two commands, as this one did, so `write_corpus` notes the host for each file and refuses to overwrite another host's recording: an instruction this host lacks would be recorded as #UD.

The second host calls itself family 6 model 85 (Cascade Lake), but executes SHA, GFNI, VBMI and others that its CPUID does not show, so the hypervisor describes it as less than it is. Probe for a feature; do not trust CPUID.

`python3 hack/hwcorpus/crosshost.py` replays the recorded cases on the host it runs on. On the second host 47,148 of 47,234 cases gave the same record to the last bit, the flags the manuals leave undefined included. The other 86 use AVX-VNNI, BF16, movdiri or movdir64b, which it lacks. So nothing recorded so far is known to depend on which of these two Intel processors ran it; AMD remains unmeasured.

## Not reachable

The recorder is a user process, so ring 0 (paging structures, control registers, interrupt delivery, SVM and VMX) cannot be recorded here: the recording host has no KVM device, no loadable modules and no `/dev/mem`.

## Bugs found and fixed

- The x87 transcendental instructions were computed in the host's double precision: up to 11 bits short, no flags, no C2 for operands of 2^63 and more, wrong results for some infinities, zeros and denormals, and a result that depended on the host's libm. They are now in software (`cpu/x87_float/transcendental.rs`), within the documented bounds in every rounding mode.
- `fnstenv`, `fnsave`, `fxsave` and the xsave family did not hold the last x87 instruction's pointers and opcode, and gdb showed zeros. The emulator now keeps them the way AMD's processors do.
- `vrcp14` and `vrsqrt14` took denormal operands for zeros and flushed denormal results whatever MXCSR said; only DAZ and FTZ make them do that.
- `emms` left TOP where it was; it clears it, like the other MMX instructions.
- A load of a denormal single or double with the denormal exception unmasked did not push the value. The recording host pushes it and then has the exception pending.
- An aligned 16-byte EVEX store (`vmovdqa64 [m], xmm`) was made an element at a time in the interpreter, which the JIT falls back to for forms it does not compile, so another vCPU could see half of it; both manuals promise one access (SDM vol. 3, 9.1.1; APM vol. 2, 7.3.2) and the host never tore it. A long litmus run found it (3 times in 60000), `smp_litmus.rs` shows it every time. `Cpu::store_vector` now writes a whole lane at once.
- Self-modifying code: none found, in the 1114 cases and 8 `hunt.py smc` runs with other seeds, on both engines.

From the footprints, alignment checks and fault priority:

- #AC did not exist.
- A masked EVEX scalar or broadcast faulted on an element its mask had switched off; mask bits past the vector length counted as selecting a broadcast.
- `vpermilps`/`vpermilpd` with a variable control, `vpmaddwd` and `vpmaddubsw` skipped masked elements of their memory operand, and `vextract*` those of its destination: none suppresses faults. `vmovddup ymm` did not read the upper half of its lanes.
- `vmaskmov` stores wrote the elements before the one that faulted.
- CR2 of an EVEX store or of `cmps` was not the hardware's.
- `enter` did not check that the new top of the stack is writable; `movsxd r16, m16` read four bytes; `bound` read the upper bound of an index already below the lower one; `movdir64b` checked the destination before reading the source; `xsave` probed the whole image rather than the requested components; `fxrstor` could commit part of one.
- `fld`/`fstp` of an 80-bit real and `fbld`/`fbstp` had the wrong partial store and CR2 across a page boundary.
- A pending x87 exception was not raised by MMX instructions, on either engine, and won over #UD for undefined x87 encodings.
