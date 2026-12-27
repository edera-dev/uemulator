# The hardware corpus as an oracle for a formal model

**Status:** implemented for user mode, and what the Lean model does not have yet is listed under "Format, export and the Lean reader". Nothing was measured on an AMD processor.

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

`data/traces.bin` holds one-instruction transitions out of running code, recorded with the trap flag: `trace.c` runs a case of an existing category natively with RFLAGS.TF set, gets a #DB after every instruction, and writes down what changed. A signal handler takes the trap and returns, so TF really is set in the guest, as in the emulator's replay, and what a debugger's single step hides (ptrace edits the flags of `popf` and `pushf`) is recorded.

**What a transition has.** The changes to rip, the 16 general registers, RFLAGS (the image the #DB pushes, TF and RF included), MXCSR, the x87 control, status and tag words and its eight registers by physical number, zmm0-31, k0-7, the six segment selectors, and memory; for a fault also the vector, the error code and CR2. Not there: FIP, FDP and FOP, and the FS and GS bases, which no traced case changes.

**Memory comes from the hardware.** All memory a case can reach is write-protected but for the eight pages written last. A store to another page faults, its page is opened and the instruction starts over; after the step the open pages are compared with a copy. No instruction is decoded for it. So a record lists the bytes a step *changed*; a store of the value that was there is not visible (footprints, below, are about that). `traces.py --check --compare-everything` compares all 4 MiB instead and gets the same file. Runs less than four unchanged bytes apart are one run.

**A step starts with TF set.** The state before a step is the state after the one before, with TF set again if the instruction cleared it. Nothing else is touched in between.

**What is up to the processor** is marked on the step: the RFLAGS and FSW bits the manuals leave undefined after this instruction, for shifts and rotates with the count that was in `cl`, or a flag that says the whole result is. The recorded value is still what this host did, and the next step starts from it. The replay puts the emulator into the hardware's state after each step, so every step is a check of its own and an undefined flag cannot reach a later one.

**What is kept.** Tracing all of `programs` is tens of millions of steps, nearly all of them the same few loops. `traces.py` runs every case of the program and snippet categories up to a cap and keeps, per instruction form (mnemonic and operand shapes, as `add r32, dword ptr [r64 + scale*r64 + n]`), the first steps and then those with an outcome the form has not had: the flags read and written, the exceptions raised, a branch taken or not, a string instruction going on or stopping. What lies between two kept steps is one record marked *skip*, the sum of those steps. Cases that are one instruction long are left out: their own file has that transition already, as do the sweeps. The file has 2,633 traces with 22,487 transitions (4,384 with something undefined) and 4,856 skips, of 546 mnemonics in 2,087 forms, in 1.46 MB.

Two categories were made for this, and also run at full speed like every other: `stepping` (195 cases, what TF does: the shadow of `mov ss` and `pop ss`, `popf` and `iret` setting and clearing TF, `pushf`, every string instruction with every count from 0 and both ways to stop, far returns between 64-bit and 32-bit code, faults), of which every step is kept, and `programs32` (145 cases, the kernels compiled for 32-bit code with SSE2, AVX2, x87 arithmetic, and at -O0).

**What the hardware showed.** Three things a step function has to know, all in the data:

- A repeated string instruction traps after every iteration, with rip still on it and RF set in the image, until the last iteration, which leaves RF clear. Between the iterations of `repe`/`repne` `cmps` and `scas` the image has the flags from *before the instruction*, not the last comparison's. The SDM says so of a fault there and says nothing of a trap, so those flags are marked as up to the processor; the emulator shows the comparison's. Only a debugger can tell, as another iteration follows.
- The trap of a load of ss comes one instruction late, so that step is two instructions.
- A scatter that faults after storing some elements delivers the pending trap in place of the fault. Closed pages make that common here, and it says nothing about the instruction, so the recorder lets it go on from the mask it left and records it as one step.

**Not recorded.** `syscall`: what follows it is the kernel's. Two loads of ss in a row, where only the first is sure to hold off the trap. The transcendentals and approximations the other categories leave out. A step's order of accesses, and stores that change nothing.

**The format** is in the [spec](../spec/hardware-corpus-format.md), under "Single-step traces".

**The replay** (`cpu/hwcorpus/trace.rs`) runs each step on the interpreter with TF set, where the emulator's #DB has to come when the hardware's did, and on the JIT with TF clear in blocks of one instruction (`Cpu::test_block_insns`). Not on the JIT: `pushf`, `popf`, `iret`, loads of ss and repeated string instructions, which TF changes. A whole trace also has to end in the state its case ended in at full speed, a check of the recorder alone.

The Lean model runs them too (`lean/HwCorpus/TraceReplay.lean`, below).

    python3 hack/hwcorpus/traces.py                          # record the committed file
    python3 hack/hwcorpus/traces.py --check                  # and compare instead of writing
    python3 hack/hwcorpus/traces.py --full programs --cases 0:64 --cap 100000   # every step

`--full` keeps whole traces of any category under `target/hwcorpus/traces/` and replays them, and `--seed N` starts the same code from other registers, flags and memory. A case whose trace stops at an instruction this CPU does not have is skipped and counted.

**Which CPU.** `traces.bin`, `stepping.bin` and `programs32.bin` were recorded on family 6 model 207 stepping 2. Recording `traces.bin` again on model 85 stepping 7 gave the same bytes, both with and without `--compare-everything`: neither the undefined flags nor the choice of steps differ between the two.

**What was replayed beyond the committed file.** Every step of all these categories up to 10,000 a case, recorded on the first CPU: 12,065 traces, 9,233,417 steps on the interpreter and 9,216,706 on the JIT. The same code from fresh states (`--seed`, up to 3,000 or 4,000 steps a case), on the second: 11,739 traces, 4,251,708 steps and 4,238,294. No step differed.

### Tables: exhaustive and grid inputs

`data/tables.txt` and `data/tables.bin` (in `crates/uemulator/src/cpu/hwcorpus/`) hold one instruction each over many inputs: all of them where the space is small, a cross product of chosen values where it is not. 903 tables: 53 with 2^32 inputs each and 850 with 98,940,888 together. Every input's result went into a hash; 717 tables also keep every result, so most of them can be used without an x86 host.

The format is in `docs/spec/hardware-corpus-format.md`, "Tables"; `tables.rs` and `lean/HwCorpus/Tables.lean` are two readers of it.

**What is covered.** Integers: every pair of 8-bit operands for the two-operand ALU operations, with the carry and the other flags set and clear; `cmpxchg`, `mul`, `imul` over the same; `div` and `idiv` over all 2^24 inputs, #DE among them; every 16-bit pair for `add`, `adc`, `sub`, `sbb`, `mul` and `imul`; shifts and rotates by every count of every 8-bit and 16-bit value; every 16-bit value for the one-operand and bit-scan instructions; `setcc` and `cmovcc` over all 64 flag patterns; the decimal adjustments in 32-bit code; and grids of boundary values, runs of ones and masks at 16, 32 and 64 bits for the rest, BMI, ADX and `crc32` included. Vector integers: every pair of bytes, every pair of words for multiplies and saturating arithmetic, and grids for wider elements, dot products and variable shifts; `pclmulqdq` over a grid, and the AES instructions over all values of two bytes that meet in MixColumns. Floating point, in single and double precision: 62 operands squared (zeros, denormals, halfway cases, NaNs whose payloads tell them apart) for the arithmetic, all 32 compare predicates, `vrange` and `vscalef`; triples for every FMA form; several hundred values for square roots, roundings and conversions; under every rounding mode with and without FTZ and DAZ, and with exceptions unmasked. All 2^32 single-precision operands for the packed square root, conversions, `vgetexp`, `vgetmant`, `vrndscale` and `vreduce`, and all 2^32 integers for the conversions from them. All 65,536 halves. The x87 over 80-bit operands with the encodings only the 8087 produced, under every precision and rounding control.

**Hosts.** Both files were recorded entirely on host A (Intel family 6 model 207 stepping 2), before the recording machine changed; the `host` line says so, and nothing recorded elsewhere is in them. `--check` on host B, which reports model 85 stepping 7, gave the same hashes for 901 of the 903 tables and the same bits, undefined ones included, wherever the results are kept. 16 of those need an extension host B does not report (GFNI, VBMI2, IFMA, BITALG, VPOPCNTDQ): it runs them all the same, so its CPUID is masked and it is no Cascade Lake. `fp/dpbf16ps` and `every/cvtneps2bf16` need AVX512-BF16, which host B does not have, and rest on host A alone. A missing instruction cannot become a result: the recorder stops at any #UD, and it does not overwrite the files of another host.

**What is left out.** Approximations (`rcp`, `rsqrt`, transcendentals). `fprem` and `fprem1` whose exponents differ by 64 or more are recorded (`x87/fprem_partial`) and not compared: each processor chooses how far a partial reduction goes. 16-bit `shld` and `shrd` by more than 16, whose result is undefined. AVX512-FP16, which the modelled processor does not have.

**Commands.** `tables.py` records everything (the 2^32 tables take about half an hour, and are cached under `target/`); `--check` records again without the cache and compares with the committed files, table by table, skipping the instructions this host does not have; `--print TABLE --at N --count K` prints rows from the host, which is how to chase a hash mismatch from another model; `--diff TABLE --block B` prints the rows where the emulator differs; `--hunt SEED --scale K` adds random values to every list and replays the result. `tables_spec.py` says what is recorded. The tests in `hwcorpus/tables.rs` replay all of a table up to 2^18 inputs and a sample of the blocks of a larger one, on both engines; `UEMULATOR_TABLES_INPUTS=N` replays up to N per table instead.

### Compiled programs

`compiled64` (618 cases) and `compiled32` (382) are programs as compilers make them, in ring 3: the 64-bit ones include x32 code, the 32-bit ones code for processors from the i386 to AVX-512. They are HWC1 files like every other category, recorded on the second host (intel-6-85-7).

- *The kernels* are in `hack/hwcorpus/programs/compiled/`, 187 in C and 9 in Rust, all written for this: integer and 128-bit arithmetic, big numbers, hashes, ciphers, compression, parsing and formatting, strings, sorting and searching, state machines, calls of every shape, atomics, floating point with the x87 and SSE, half precision, loops over every element type for the vectorizers, and intrinsics up to AVX-512. `runtime.c` is the library part the compilers call.
- *The random programs* come from `compiled_random.py`, in the manner of Csmith: typed expressions over scalars, arrays, structures, bit-fields and vectors, with loops, switches and calls, and without undefined behaviour. A seed is a program.
- *The builds* are the 102 and 64 lines of `compiled_builds.py`: gcc 13, clang 18 and rustc, -O0 to -O3, -Os and -Oz, processors, vector widths, features on and off, code models, string and thunk strategies, sanitizers that trap, `-ftrapv`, register clearing, calling conventions.

A program returns a hash and leaves results in memory that may not depend on the build, so all builds of one must agree on the hardware. That is the check that the programs are defined: `compiled.py agree` compares all builds of every kernel (55,466 runs) and finds none that differs. Floating point is held to it only where the build computes in the precision of the type; an x87 build is not. What did differ was a compiler's: clang 18 vectorizes `k_aes_soft` wrongly under `-fsanitize=undefined`, and `-mspeculative-load-hardening` breaks a kernel that switches stacks (both listed in `compiled.py`), and gcc 13 `-O3` changes a random program (seed 5000136) that is clean under its own sanitizers.

`compiled.py select` chooses what is committed. It builds everything, runs every candidate with a breakpoint on each block (`compiled_trace.c`) to see which code executes, and takes the cases with the most that is new per byte: instruction forms first, then ways to address memory, pairs of consecutive instructions, kernels by compiler and builds. `programs/compiled/selection.txt` has the choice, and `gen.py compiled64 compiled32` records it, the same bytes each time given the same compilers. The code of another compiler version is other code.

| | candidates | chosen | forms | consecutive pairs |
|---|---|---|---|---|
| 64-bit | 42,884 in 219 images | 618, 2.5 MB | 3066 of 3127 | 25,800 of 57,040 |
| 32-bit | 31,640 in 181 images | 382, 1.6 MB | 2510 of 2616 | 21,313 of 58,679 |

Two later hosts, one with fewer features and one with more, were used for hunting, and the last (intel-6-167-1) gave all 1000 committed records again to the bit.

A build that needs what the processor lacks is left out after trying one of its instructions, not by CPUID. That is AVX-VNNI, BF16 and FP16 here; the kernels for them are ready.

    python3 hack/hwcorpus/compiled.py hunt --seed N --programs 40 --batches 10 --test BINARY
    python3 hack/hwcorpus/compiled.py hunt --kernels --seed N --batches 10 --test BINARY

make and check fresh ones. So far 246,491 such cases, 110,863 of them runs of random programs, went through the interpreter and the x86-64 JIT without a difference but C1, below. One disagreement between builds was undefined behaviour in the generator, since fixed; the others all had one or a few unusual builds against the rest (a scheduler, unrolling or hardening option), which points at the compiler, and the emulator did what the processor did with each.

**Left out.** Results that approximate (`rcpps`, `rsqrtps`, x87 transcendentals), so no `-mrecip`. C1 of the x87 status word is not compared in these two categories: the manuals say `fcomi`, `fcomip`, `fucomi` and `fucomip` clear it, and this processor leaves it as it was, which the emulator does not follow. System calls, threads and self-modifying code, which other parts have.

### Decoding

2,582,944 byte strings, each with how long an instruction it is and what became of it, in 64-, 32- and 16-bit code: `data/decode_random.bin` (580,000 strings) and `data/decode_forms.bin` (2,002,944), 1.65 MB together. The strings are not in the files: `hack/hwcorpus/decode_probe.c` and `cpu/hwcorpus/decode_strings.rs` make the same ones from a family, a mode, a seed and an index, and each section carries a hash of a sample of them.

| Family | Strings per mode | What |
| --- | --- | --- |
| `uniform` | 60,000 / 30,000 / 30,000 | 16 random bytes |
| `prefixed` | 200,000 / 100,000 / 100,000 | random prefixes, REX anywhere, then a random opcode of any map; 20,000 more per mode with a readable, non-executable page after the string |
| `opcodes` | 262,144 | every opcode of the one-byte, 0F, 0F 38 and 0F 3A maps x ModRM.reg x a register or memory operand x 16 kinds of prefix (LOCK, REX, 66 with F0, F2 with F3 and others) |
| `prefix_order` | 65,536 | any three of 15 prefixes in any order, REX before a legacy prefix included, on 16 instructions that tell them apart, VEX and EVEX ones among them |
| `addressing` | 131,072 | every ModRM and SIB byte under 16 opcodes with and without immediates, 67, REX and segment prefixes |
| `length_limit` | 131,072 | 8 to 15 of one prefix, then every opcode of the first two maps with four lengths of operand: both sides of 15 bytes |
| `evex_bits` | 12,288 | 16 instructions with each payload byte replaced by every value |
| `vex_forms` | 65,536 | every opcode of map 0F as two-byte VEX and the same as three-byte, with R, L, pp and four values of vvvv |

How a length is measured: the string's first byte is put at the end of a page whose successor is not there, then one byte more each time until the CPU no longer faults fetching. A fetch fault is a #PF with the instruction-fetch bit, CR2 at the page boundary and RIP at the start; anything else is the outcome of an instruction of that many bytes, single-stepped with registers that point at nothing. So a row also says that every shorter piece of the string faults on its next byte, and that this fault comes before the #UD of what is already there: that holds even for LOCK, for a REX, 66, F2 or F3 before VEX, and for reserved EVEX bits. On this CPU the #GP(0) of a sixteenth byte does not fetch it. It looks like the #GP(0) of a 15-byte instruction, and the two are told apart by measuring again with a redundant prefix taken out.

The outcomes are #UD, too long, completed, branched, #PF, #GP(0), #GP(selector), #SS, #DE, a trap from `int3` or `into`, another vector, and not run (`syscall`, `sysenter`, `int 0x80` and the hypercalls, whose length is known from the bytes that fault). Branch targets, CR2 and vectors are kept as one byte, `(value * 0x9E3779B97F4A7C15) >> 56`. Two more outcomes are #UD and too long for bytes that are no instruction even without their prefixes (`unassigned`): how many bytes such an opcode takes is in no manual, so the length is the recorder's and only the #UD is compared. So are the lengths in AVX512-FP16's maps.

Marks say which rows bind the modelled CPU: `host-only` (AMX, TSX, FP16 and the rest of `sweep.py`'s list: #UD there), `vendor` (not compared: 66 on a near branch in 64-bit code, where Intel ignores it and AMD takes a 16-bit displacement; hint nops; AMD's own instructions; `lock mov cr0`; `sysret` outside 64-bit code) and `length-only` (only the length is compared: instructions Linux emulates under UMIP, and faults of instructions that touch several places in an order no manual gives: far returns, `iret`, `maskmovq`, `maskmovdqu`, the xsave family; `vmaskmov`, a string instruction under a repeat prefix, which traps after one iteration, and `monitor` and `mwait` where they complete).

File format, little endian. `HWD1`, u16 length and text of the provenance, u32 number of sections. A section is u8 family (the table's order), u8 mode (0, 1, 2 for 64, 32, 16), u8 1 if the next page is mapped non-executable, u8 0, u64 seed, u32 count, u64 FNV-1a of every `max(1, count / 1024)`th string; the packed outcomes, a byte each, `outcome << 4 | length`; the packed details, a byte for each outcome that has one, in order; u32 length and the runs of marks, LEB128 of `run << 2 | mark`. Packed is u8 coding, u32 length and the bytes as they are (0) or (byte, LEB128 count) pairs (1). `decode.py --print FAMILY` writes the same as text, a string a line.

    python3 hack/hwcorpus/decode.py                      records the two files again
    python3 hack/hwcorpus/decode.py --check              records them and compares
    python3 hack/hwcorpus/decode.py --hunt prefixed --mode 16 --seed 7 --count 1000000 [--no-execute]

`cpu/hwcorpus/decoding.rs` replays every string on the decoder (its length, and that every shorter piece is truncated) and the interpreter (outcome, detail, and the fetch fault one byte short), and one in eleven on the JIT. A hunt replays all of its strings on both.

Both files are from one host, family 6 model 207, and which bytes are #UD is that CPU's answer: `decode.py` does not record over them on another CPU, and `--check` there lists what that CPU does differently. On family 6 model 85 (Cascade Lake) 1,270 of the 2,582,944 strings differ:

- 1,193 are instructions it does not have: AVX512-FP16, BF16, AVX-VNNI, `movdiri`, `movdir64b`, `enqcmd`, `ptwrite`, `xresldtrk`, and undefined neighbours of `enqcmd`'s opcode.
- 52 are `sldt`, `str` and `smsw` with 66 and REX.W, which the two hosts' kernels treat differently under UMIP (only their length is compared).
- 25 are `mwait` at CPL 3, which completes there (and so does `monitor`) and is #UD on the first host. The emulator raises #UD, as the manuals describe it.
- Nothing else: no length, and no CR2 or branch target, not even where the manuals leave the order of accesses open.

One difference the outcomes do not show: model 85 fetches the sixteenth byte of an instruction that is too long, so that a page fault there comes before the #GP(0), and model 207 does not. The emulator does as model 207.

It also found the order of `cmps` (below, with the footprints): the page fault of [rdi] comes before even the segment limit of [rsi].

Left out: the length of a #UD is what this CPU fetched, and no manual says when an unassigned opcode's bytes end, so a model may stop earlier. The strings run at CPL 3 with memory unmapped, so an instruction's effect is not here, only that it exists. Real mode and virtual-8086 mode cannot be entered. 16-bit code runs from an LDT segment.

### Segmentation and 16-bit code

**What it is.** Two categories of ordinary `HWC1` cases, replayed on both engines. `segments` (2837 cases, `hack/hwcorpus/segments.py`) starts in a 16-, 32- or 64-bit code segment with an LDT of the case's own:

- `limit_*`, `wrap_*`: the last byte inside and the first outside for accesses of 1 to 64 bytes and for 45 instructions whose operand is not one plain access, in byte- and page-granular, 16-bit, expand-down and based segments, through every segment register, by override and by default; offsets that wrap at 64 KiB and 4 GiB; linear addresses that wrap at 4 GiB; 64-bit code, which ignores all but the fs and gs bases; flat 32-bit code with one segment that is not flat, which the aarch64 and WebAssembly JITs compile (everything else here is interpreted on every backend, except 64-bit code).
- `load_*`, `type_check*`, `rights_*`: `mov`, `pop` and `lds`/`les`/`lss`/`lfs`/`lgs` of every segment register, and `lar`, `lsl`, `verr`, `verw`, from 14 kinds of LDT descriptor (each type present and absent), the null selectors, GDT selectors of both rings, system and empty entries, and indexes past both tables, with what a failed load leaves; reads and writes through each type; `arpl`.
- `transfer_*`: far `jmp`, `call`, `retf`, `retf n` and `iret` at every operand size between 16-, 32- and 64-bit code and to every selector that is refused, and with a stack that ends in the middle.
- `base_*`: fs and gs bases across selector loads and `wrfsbase`. `stack_*`, `flags_popf`: every push, pop, `pusha`, `enter`, `leave`, `call` and `ret` around both ends of 16-bit stacks (SP wraps, the high half of ESP stays) and 32-bit ones. `branch_*`: targets cut to 16 bits or past the CS limit, code that runs into the end of its segment. `string_*`: SI, DI and CX wraps, limits in the middle of a rep, overrides.

`code16` (2797 cases, `hack/hwcorpus/code16.py`) is the sweep of plan 37 in a 16-bit code segment: integer encodings under no prefix, 66 and lock (at most 16 cases of a mnemonic), with 16- and with 32-bit addresses and segment overrides, one in three of the x87, MMX, SSE, VEX and EVEX opcodes, every 16-bit ModRM form, all with segments whose bases differ, so that a wrong segment shows.

**Format.** Overrides 20 to 29 hold the starting state: 20 is cs, ss, ds and es, 21 is fs and gs, 22 to 29 are the eight descriptors of the LDT, as they are in memory. A case with override 20 is segmented: its `rip`, before and after, is the offset in CS, and its record ends with cs, ss, ds, es, fs, gs (16 bits each) and the fs and gs bases (64 bits each), after CR2 if there is one. `segments.h` is the recorder's half (it reads the LDT back and compares it with what the case asked for), `segment_state.rs` the emulator's. Limits and types are not in a record: a case shows them by using the segment.

**Regenerating.** `python3 hack/hwcorpus/gen.py segments code16` gives the committed bytes; `hunt.py segments --seed N` records all 11279 cases there are of the first with other operands, and `hunt.py code16 --seed N --repeats N` every encoding of the second.

**Hosts.** `segments.bin` and `code16.bin` were both recorded on family 6 model 207 stepping 2. The same cases run again on a host that calls itself family 6 model 85 stepping 7 gave the same bytes for all 2837 of `segments`, the uncompared ones included, and for 2794 of the 2797 of `code16`. The other three (`movdiri_0`, `vcvtne2ps2bf16_0`, `vpdpbusds_0`) are #UD there because it lacks the instruction; the committed data is the first host's. The generator draws other operands on the second, because the forms it finds missing shift the random sequence; `segments` comes out byte for byte the same. A third processor, which reports the same model as the second but also lacks SHA, GFNI, VAES, VPCLMULQDQ, VBMI, VBMI2, IFMA, BITALG and VPOPCNTDQ, agreed on all of `segments` and on the 2766 cases of `code16` it can run.

**Recorded but not compared** (55 cases of `segments`, 7 of `code16`; the source starts with `# not compared:` and the reason): a faulting `popa` has loaded the registers before the fault; a far call that faults has pushed CS; a 32-bit push or pop of a selector touches only its low word, which shows only at the end of a segment; a far call from compatibility into 64-bit code pushes without the base of SS; `enter` checks the final stack pointer, which only the SDM says; `enter` with a 32-bit operand on a 16-bit stack borrows from the high half of ESP when SP wraps; `maskmovq` and `maskmovdqu` check bytes the mask leaves out; `fstp` and `fbstp` of ten bytes store eight before the fault on the last two. In `code16`, `shld` and `shrd` by more than the operand's width. None of these is known to hold on a processor that is not Intel's.

**Left out.**

- The accessed bit: Linux sets it in every descriptor it installs, so no load has one to set. Linux also refuses present conforming segments, L=1, DPL below 3 and system descriptors in an LDT.
- Which null selector (0 to 3) a data segment register holds at the end: the return from the fault that ends the case zeroes it. The load cases read the selector back themselves, and 1 to 3 do come back as loaded.
- RSP bits 63:32 in 16- and 32-bit code are zero at the start: an interrupt would lose them, or with a 16-bit stack leave what espfix64 put there.
- Accesses across the 4 GiB end of a 4 GiB segment, which the SDM leaves to the implementation, and far pointers with a 64-bit offset, which AMD does not have.
- `push` of a segment register writes 16 bits of a 32-bit slot here and all of it on AMD. The stack is zero before, so the data does not tell.
- Transfers between rings, call gates and task switches: they need descriptors Linux does not install. Virtual-8086 and real mode need another recorder.
- In `code16`, page faults, for the reason in plan 37.
- In `code16`, `bswap` without 66: its result is undefined with a 16-bit operand. AVX512-FP16, which the emulated processor does not have.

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

### Random sequences

`cpu/hwcorpus/sequences.rs`, category `sequences`: 2,636 cases, 1.94 MB, about 13 s of CPU on both engines; and `sequences_x87`, 35 cases more. 1,500 are random programs of up to 396 instructions (100 on average; 5 to 200 before the calls and loops around them), 1,114 mnemonics among them. The rest are short cases for what hunting with such programs found. A case of one instruction says nothing about how instructions work together: flags kept for later or dropped as dead, the JIT's register and vector register caches, merges into part of a register, constant folding, linked blocks, and the state at a fault in the middle of a block. `jit/diff_fuzz.rs` compares the JIT with the interpreter; here the hardware is the oracle for both, so a mistake the two share shows too.

A program mixes integer, SSE, AVX, AVX-512, mask, MMX, x87, BMI and string instructions with loads and stores of all sizes inside a small window, branches in both directions (backward ones are counted), calls and returns, jump tables, `ldmxcsr`, `fldcw`, `cld`, `std`, `vzeroupper`, and faults on purpose: unmapped and page-crossing accesses, non-canonical addresses, `ud2`, #DE, unmasked #XM and #MF. It runs in 64-bit code at CPL 3 (and, in the emulator, CPL 0) or in 32-bit code. Ten profiles weigh this differently: `mixed`, `flags`, `aliasing`, `vectors`, `compiled` (what compilers emit and the JIT lowers itself), `widths`, `x87`, `hot` (loops that run often enough for linked blocks and regions), `calls`, `constants`.

The instructions are not a list: `sequences_forms.py` asks the host about every encoding of `opcode_space.py` (which registers a field takes, how much memory it uses, which flags it changes), 10,137 forms in 64-bit code and 8,653 in 32-bit code.

    python3 hack/hwcorpus/gen.py sequences                                   the committed file again
    python3 hack/hwcorpus/sequences.py hunt --count 100000 --seed 7 [--profile x87] [--mode 32]
    python3 hack/hwcorpus/sequences.py minimise x87:64:5913176099be8166      the shortest that still differs
    python3 hack/hwcorpus/sequences.py show x87:64:5913176099be8166          its instructions

A program is its name, `PROFILE:MODE:SEED`, which stays the same program only until the generator changes. `gen.py` makes 30,000 programs (`POOL`) and keeps the 1,500 (`SELECTED`) that add most instructions, operand shapes and pairs of neighbours for their bytes; both numbers can be raised. The format is HWC1. `minimise` takes out instructions and shortens what is left, records each attempt on the host, and keeps it while the emulator still differs in the same way.

**What is not compared.** `sequences_program.py` follows the undefined flags and x87 condition codes along every path of a program. An instruction that would read one is not generated, and those undefined where the program stopped are left out of the comparison. The x87 transcendental and the approximation instructions are not in the pool, because their last bits are the processor's. Programs that end in one of these are dropped, with the reason counted:

- a page fault under an EVEX or `vmaskmov` mask: CR2 may be the last byte of an access that crosses pages, not the first that is missing;
- a page fault in an MMX store and #XM in an MMX conversion: the recording host has already put the x87 unit in MMX state;
- a page fault in an x87 store: of the 10 bytes of `fbstp` across a page's end it has written some;
- `fcomi` and its kind with an unmasked exception, which set EFLAGS on this processor; the manuals describe only the masked case;
- #UD the generator did not put there, page faults above 4 GiB, accesses around the end of a 4 GiB segment, and in ring 0 page faults where the emulator's test machine has memory.

1,614,342 sequences were replayed on both engines while this was written, most of them to find the bugs below, on emulators that had only some fixed. With everything fixed, 139,016 fresh ones gave no difference.

Two processors recorded ("Which processor" below). `sequences.bin` is from `intel-6-85-7`, which runs SHA, GFNI, VAES, VPCLMULQDQ, VBMI, VBMI2, IFMA, BITALG and VPOPCNTDQ. `sequences_x87.bin` is from `intel-6-85-7-number2`, which does not. Of the sequences replayed 191,608 ran on the second of these 129,058 on `intel-6-167-1` and 29,791 on `intel-6-207-2`, these two without a difference; the rest on the first. The pool is what a host can run, so `gen.py sequences` makes another file on another processor, and `write_corpus` refuses to put it in place of this one. On the first processor it wrote the same bytes each time. Neither has AVX-VNNI, BF16, `movdiri`, `movdir64b`, `serialize` or FP16, which no program here uses. Also left out: system instructions, segment registers, self-modifying code, atomicity, and time.

### Integer forms

`data/integer.bin`, replayed by `hwcorpus/integer.rs`: the general-register instruction set, a form at a time, in ring 3, 64-bit and 32-bit code. 28,100 forms and 285,529 rows in 3,992,841 bytes, in a format of its own (`docs/spec/hardware-corpus-format.md`, "Integer forms"): the starting state is computed, and a row holds what changed. That is what makes it dense where HWC1 has a program per case.

| Groups | |
|---|---|
| `alu`, `alu_boundaries`, `unary`, `register_numbers` | the eight arithmetic instructions, test, inc, dec, neg and not in every encoding and operand size; all pairs of the boundary values; every pair of registers, ah to bh beside spl to dil among them |
| `shifts`, `double_shifts` | every count from 0 past the width, by 1, by cl and by an immediate |
| `bit_tests`, `bit_scans`, `checksum`, `bmi` | bit offsets that reach far outside a memory operand on both sides; zero sources; bextr and bzhi controls past the width |
| `multiply`, `divide`, `decimal`, `carries`, `chain` | quotients on both sides of the largest that fits, and zero divisors; daa, das, aaa and aas over al, CF and AF, aam and aad with every base, salc; adcx and adox apart, and with mulx in chains |
| `conditions`, `flags` | cmov, setcc and jcc for every condition with all 32 values of the five flags they read; pushf, popf, sahf, lahf |
| `addresses`, `lea`, `loads`, `translate` | every base, index, scale and displacement size, the encodings without a base or index, rip-relative, 16-bit addresses. All of them in 64-bit code with 64-bit addresses, every second with 32-bit ones; a load through every second and fourth |
| `moves`, `absolute_moves`, `exchange`, `exchange_wide` | movzx, movsx, movsxd, movbe, bswap; cmpxchg to cmpxchg16b both ways, misaligned too |
| `stack` | push rsp, pop rsp, pop to an address that uses rsp, enter with nesting levels from 0 to past 31, and stacks at the edge of what is mapped |
| `strings` | with and without rep, repe and repne, both directions, overlaps by less than an element, a count of 0, a 67 prefix, faults part of the way through |
| `lock`, `lock_refused`, `traps`, `no_operation` | LOCK on what takes it and on what does not; the instructions whose result is an exception, privileged ones included |
| `control_flow` | near jumps, calls and returns of every form, loops and jcxz with a 67 prefix, targets that cannot be executed |

`python3 hack/hwcorpus/integer.py record` makes the file, `check` records it again and compares the bytes, `compare` runs the committed forms on another host, `hunt --seed N --scale N --test BINARY` records fresh inputs and replays them, `show` counts. The second host in `provenance.json` recorded it; the other three gave the same 285,529 rows, undefined flags and results included.

Hunted with it: 40 seeds at twice the size, 23.7 million rows, each on the interpreter and the x86-64 JIT. A first round of them found `movsxd` and `bound` (below), which random operands reached and the committed seed did not; instructions with a ModRM memory operand, but for the divisions and bit scans, now have a row where it ends with the last mapped byte. Not caught here, but by `jit/diff_fuzz.rs`: the order of the inline `cmps`, because the two operands of the 64-bit rows that fault are at the same address.

Recorded, but not compared, because the manuals leave it open or the vendors differ (the mask in each row says so):

- the undefined flags and results of the shifts, bit scans, multiplications, divisions and decimal instructions;
- the upper halves of rcx, rsi and rdi after a repeated string instruction with a 67 prefix in 64-bit code that has nothing to do or faults on its first element: this processor clears them, the emulator leaves them alone;
- which registers a `popa` has loaded when a later one faults.

Left out:

- near jumps, calls and returns to non-canonical addresses: this processor faults at the instruction, AMD's and the emulator at the target;
- near branches with a 66 prefix in 64-bit code, which the vendors decode differently;
- 32-bit stack accesses across the end of 4 GiB, where a fault is the processor's choice (SDM vol. 3 6.3);
- movdiri: the generator has it, the recording host does not (the hunt had it, on the first). Recorded on one that does, it needs a file of its own;
- far transfers and segment loads, which are another part's.

### Undefined, vendor-specific and host-only behaviour

All of this part comes from one Intel processor, family 6 model 207 ("Which processor" below). Nothing here was measured on an AMD processor. What the manuals say is written down from memory, in `undefined_table.py`, which marks the rows it is not sure of.

**Undefined flags and results.** `hack/hwcorpus/undefined.json` has a row per mnemonic, operand size and condition on the count: what the SDM and the APM leave defined, unchanged or undefined, and for each undefined flag, C code or result the rule this processor follows, as a formula over the instruction's inputs. A rule is written only if it held for every sample, on operands with extra weight on the edges; every undefined item found had one, so none depends on anything but the instruction's own inputs and the old flags.

    python3 hack/hwcorpus/undefined.py check      # the table against the masks of the sweep and the other categories
    python3 hack/hwcorpus/undefined.py measure    # rewrite undefined.json from this host
    python3 hack/hwcorpus/undefined.py verify --seed 2 --samples 20000   # the rules, on fresh operands

`check` lists every place where a mask differs from the table, and fails on one that `undefined.py` does not explain. The other categories did not compare the CF of `sar` with a count of the size or more, which both manuals define; the `undefined` category does. The other way round, they compare the ZF of `bt` and its family, which the APM may call undefined, and a few flags of `shld` and `shrd` with a 16-bit operand and a count above 16.

The `undefined` category (1,145 cases) runs each row through the emulator and compares what is defined under exactly that condition. What is not compared is labelled in the case: the flags mask, override 40 (a general register) with 41 (its undefined bits), or 42 (a bit per general register that another processor may answer differently). The recorded state is always the host's.

**`fcomi` and C1.** `fcomi`, `fcomip`, `fucomi` and `fucomip` leave C1 of the x87 status word as it was, on `intel-6-207-2` and `intel-6-85-7` alike, where `fcom`, `fucom` and `ftst` clear it. The manuals, as remembered in `undefined_table.py`, have it cleared, and the emulator clears it. It models an AMD processor and none was measured, so it stays as it is, and `compiled64` and `compiled32` do not compare C1.

**Approximations.** `approx.py` measures `rcpps`, `rsqrtps`, `vrcp14`, `vrsqrt14` and the eight x87 transcendental instructions against exact integer arithmetic (`approx_exact.py`). `approx.json` has the result: all 2^32 single precision inputs of the first four, 2^26 doubles of `vrcp14pd` and `vrsqrt14pd`, and random and edge operands of the x87 ones in every rounding mode. On this host `rcpps` is a function of the top 11 fraction bits and `rsqrtps` of the top 10 and the exponent's parity, the exponent only scales the result, the scalar forms agree, no flag is raised, and all four are monotonic; so the two 12-bit ones are tables a model can hold.

`data/approx.bin` (9,539 records, a format of its own described in `approx.rs`) has inputs with what the host answered. The replay does not ask the emulator for the host's bits. It asks for the exact special cases, the exception flags, C2, the sign, and a value close enough: for the reciprocals within the documented bound (1.5 x 2^-12 and 2^-14) of the exact quotient or root, in integers; for the x87 ones at most 1 ulp from the host's answer rounding to nearest and 2 otherwise, which is as far apart as two results within the documented bounds can be (1 ulp and 1.5; 1.35 for `fyl2x` and `fyl2xp1` with y other than 1 rounding to nearest, no bound for them otherwise, where this host reaches a little over 1.5) when ours is correctly rounded. `approx.py verify` holds the host itself to the documented bounds against the exact value. The `approx_forms` category (244 cases) has every form of the four reciprocals with masks, broadcasts, merges, memory and MXCSR's DAZ and FTZ, on inputs whose result is exact.

**x87 pointers, state images, selectors.** The `undefined_state` category (371 cases) reads FIP, FCS, FOP, FDP and FDS from eight kinds of image after 30 kinds of instruction, in 64-bit and 32-bit code, with MXCSR_MASK, the components XINUSE reports, `lar`, `lsl`, `verr` and `verw` on Linux's selectors and the FS and GS bases. This host writes FCS and FDS as zero and updates FOP and FDP only at an unmasked exception (CPUID 7 EBX bits 13 and 6); a processor with neither bit, which is what the emulator models, updates them at every instruction that is not a control one. So those are compared only where both kinds agree.

**What the emulated processor does not have.** `hack/hwcorpus/host_only/` holds 1,240 AVX512-FP16 cases, one for each encoding (`fp16.bin`), 154 of AMX with all tiles before and after (`amx.bin`, in a format `host_only.py` describes), and 22 of TSX, `serialize`, `cldemote` and the load tracking hints (`misc.bin`). The emulator answers them with #UD, which `opcode_map` checks, so they have no Rust tests.

    python3 hack/hwcorpus/host_only.py check      # run them again and compare
    python3 hack/hwcorpus/host_only.py record --seed 7 --scale 20 --output DIRECTORY

A transaction may abort for no reason of the program's, so those cases retry until one commits, or until one aborts with the program's own code; how often is not recorded. `ldtilecfg` accepts a `start_row` past the rows and a width that is no multiple of 4, and the tile instructions after it are then #UD.

**Making more.** `gen.py undefined undefined_state approx_forms` and `approx.py record` write the committed files again, byte for byte. `hunt.py undefined --seed N --repeats N` and `approx.py verify --seed N --samples N` make and check fresh ones.

**Not recorded.** `rdtsc`, `rdrand`, `rdpid` and the like, which are not functions of the case; `sgdt`, `sidt` and `smsw`, which Linux emulates under UMIP; `enqcmd` and `pconfig`, which need a device or ring 0; aborts of transactions by conflict or capacity; and the FP16 estimates (`vrcpph`, `vrsqrtph`) as anything but this host's answers.

### Floating point

Recorded on the second host (`intel-6-85-7` in `provenance.json`).

**Tables** (`float_tables.py`, `float_operations.py`, `float_x87.py`; format HWO1). A table is one operation: a set of operands, the result and the flags for each in every mode, and the instruction forms that all computed exactly that on the processor. So a form is not trusted to be another encoding of the same function; the recorder runs each over the whole table and stops if one differs. That the 132, 213 and 231 forms of a fused operation are one function of a, b and c, NaN choice included, is such a measurement.

| file | tables | forms | operand tuples × modes | with exceptions unmasked | bytes |
|---|---|---|---|---|---|
| `float_arithmetic` | 44 | 559 | 832,176 | 10,740 | 1,329,032 |
| `float_conversions` | 124 | 1,012 | 451,490 | 24,880 | 508,364 |
| `float_functions` | 158 | 1,040 | 256,218 | 21,720 | 504,993 |
| `float_x87` | 74 | 100 | 224,066 | | 743,438 |

- *Operations.* Add, sub, mul, div, min, max, sqrt, the four fused ones and the two alternating ones; `addsub`, `hadd`, `hsub`, `dpps` and `dppd`; every packed and scalar conversion between singles, doubles, halves and signed and unsigned integers of 32 and 64 bits; all 32 compare predicates, `comis` and `ucomis`; `round`, `rndscale`, `reduce`, `getexp`, `getmant` and `range` (all 16 immediates), `scalef`, `fpclass`, `fixupimm`. For the x87: arithmetic in every operand order and with memory operands, compares, `fprem`, `fprem1`, `fscale`, `fsqrt`, `frndint`, `fxtract`, `fxam`, `ftst`, every load and store, `fbld`, `fbstp` and the constants.
- *Forms.* Legacy, VEX and EVEX, scalar and each width, register and memory, the four embedded roundings and `{sae}`.
- *Operands.* The product of a list of points with itself (zeros, denormals, both ends of the normals, one and its neighbours, halves, infinities, NaNs told apart by sign and payload), then tuples made for where their result lands: at the overflow and underflow limits, on a tie, after a cancellation, in the sticky bits only. The x87 lists have pseudo-denormals, unnormals, pseudo-infinities and pseudo-NaNs.
- *Modes.* The four roundings with DAZ and FTZ each off and on, or for the x87 the four roundings in three precisions. An operation that does not round has fewer.
- *Unmasked.* Vectors whose lanes are cases of the table, with some of the exceptions unmasked: whether it faulted, and which flags are set. The recorder checked that the destination is untouched after every fault and holds the table's results otherwise.

**Register stacks** (`float_images.py`, format HWX1, 15,480 cases, 402,609 bytes). 129 x87 instructions on random stacks with random masks: an `fnsave` image before and after, and the memory operand. This has the unmasked responses (what is written, popped and pending), stack overflow and underflow, the tag word, and the transcendental instructions on an empty ST(0), whose answer is exact.

**Scaled results** (`float_wrapped.bin`, same script and format, 1,790 cases, 57,872 bytes). What `fadd`, `fsub`, `fmul`, `fdiv`, `fdivr` (to ST(0), to ST(3) and popping) and `fscale` leave when an overflow or underflow is unmasked: the result times 2^∓24576, its rounding and C1, in each of the 12 precision and rounding modes for both exceptions, and past the reach of one scaling (infinity or zero, `fscale` only). `fst` and `fstp` to m32 and m64 in each rounding mode, where memory, the register and TOP stay as they were. `fsqrt` can raise neither; its rows say so. `float_x87` has every exception masked, and `float_images` meets these by chance only. Recorded on another processor than the other float files (`intel-6-207-2`), which gives `float_images.bin` again byte for byte.

**Sequences** (`float_sequences.py`, HWC1, 620 cases). Chains of up to 15 SSE, AVX and AVX-512 or 23 x87 instructions, whose flags pile up and are stored on the way, and eight ways to leave an unmasked x87 exception pending, each followed by 41 instructions that wait for it or do not.

The tests replay all of it on the interpreter and the JIT. The first two forms of a table run in every mode and the rest in a quarter of them, in turn; a hunt runs all.

    python3 hack/hwcorpus/float_tables.py check        # record again and compare
    python3 hack/hwcorpus/float_images.py check
    python3 hack/hwcorpus/float_images.py check --file float_wrapped
    python3 hack/hwcorpus/float_tables.py hunt --seed 7 --scale 4 [--only 'fmadd|div'] [--file float_x87]
    python3 hack/hwcorpus/float_images.py hunt --seed 7 --count 20000
    python3 hack/hwcorpus/hunt.py float_sequences --seed 7 --repeats 5

`hunt` with seeds 2 to 5 (scale 1; 5,000 cases an instruction for the register stacks; 1,000 each of the chains, times two) replayed 1,353,232,490 table results and 5,160,000 stacks, both engines counted, and 16,000 sequences on each, with no difference left. Seed 1 found the `fscale` by zero.

**Not compared.** The recorded words have all of these; the files say which bits to compare.

- C0, C2 and C3 after x87 instructions that leave them undefined, and after `fprem` and `fprem1` of a NaN or an invalid operand.
- What a comparison leaves in C0, C2, C3 or EFLAGS after an unmasked invalid or denormal exception. The SDM has them unset; this processor sets them to unordered, or after a denormal to the answer.
- C1 after `fcomi` and its relatives, which the SDM clears and this processor leaves alone, and after `ffree`, where it is undefined.

**Not recorded.** BF16 and FP16, which this host lacks. The transcendentals and reciprocal estimates, which `approx.bin` has. `fbld` of digits above nine, which the manuals leave undefined. Masked and broadcast forms, which the sweeps have. #XM in 32-bit code.

### Format, export and the Lean reader

**The format** is [spec/hardware-corpus-format.md](../spec/hardware-corpus-format.md): HWC1 and the opcode maps, the starting state from the seed draw by draw, and the environment a case ran in. The other parts' formats have a section each there.

**The reader and the model** are the Lean package in `lean/` (its README has the details). `hack/hwcorpus/lean.sh` builds it, compares its counts with Python's and runs the model on every case, on every trace, form and stack, and on a sample of each table; with `--full`, which runs the tables, the floating-point operations and the footprints whole, it took 14 minutes on four cores that were not idle. The reader checks each record against its own seed: the scratch it derives, with the recorded changes laid over it, must have the hash the recorder took of the real memory. All 58,077 cases do, so the derivation, the runs and the hashes are right for a reader written from the spec alone.

The model covers the general-register instructions in 64-bit, 32-bit and 16-bit user code: the ALU group, shifts and rotates, multiplies and divides, bit tests and scans, BMI and ADX, moves, extensions and exchanges, the stack, branches, string instructions, all addressing forms, the BCD adjustments, and page, protection, stack, divide and invalid-opcode faults with their error codes and CR2. It also has the integer, logic, shuffle, blend and move instructions on xmm and ymm registers, SSE2 to SSE4.2 and AVX2, in both encodings, with what each does to the bits above its result and which operands must be aligned. Floating point is IEEE 754 on bit patterns, written from the standard and the SDM and not on Lean's `Float`: binary16, 32 and 64, every rounding mode, DAZ and FTZ, the NaN rules, the MXCSR flags and #XM, for the scalar and packed arithmetic, compares and conversions of SSE to AVX2, FMA3 and F16C. It has the EVEX forms of all of these: write masks, zeroing, broadcasts, embedded rounding and sae, compressed displacements, the 32 registers and the opmask instructions, with gathers and scatters that fault half-way; and MMX, AES, SHA, GFNI, carry-less multiplication and the string compares of SSE4.2. The approximations (`rcp`, `rsqrt`, `vrcp14` and the like) are left out, as they are the processor's own. The x87 has its 80-bit format with the encodings only the 8087 made, rounding and precision control, the stack with its tags, overflow and underflow, pending exceptions and #MF, every load, store, comparison and operation, the environment and register images, and `fxsave`, `xsave`, `xsavec`, `xsaveopt` and their restores. Of the transcendentals it has the stack, the exceptions and the results the manuals give, and leaves the others open. It has segments: bases, limits, expand-down, types, the loads of every segment register from the GDT and an LDT with their faults, 16-bit and 32-bit stacks, far jumps, calls and returns and `iret` between 16-, 32- and 64-bit code of ring 3, `lar`, `lsl`, `verr`, `verw`, `arpl` and the fs and gs bases, but no gates and no other ring. It writes and runs code through the second mapping of the `smc` cases. It stops a case at the first instruction it does not have.

All of it in one `lean.sh --full`, in which nothing failed (a run is a case, a step, a row, a position or a vector; the paragraphs below say which):

| data | runs | passed | failed | unspecified | not modelled |
|---|---|---|---|---|---|
| cases (HWC1), and 899 longer than 10,000 instructions | 58,077 | 54,362 | 0 | 335 | 2,481 |
| traces | 22,487 | 22,449 | 0 | 18 | 20 |
| vector forms | 116,108 | 113,164 | 0 | 0 | 2,944 |
| integer forms | 285,529 | 282,822 | 0 | 2,536 | 171 |
| footprints, every position | 13,255,649 | 12,700,877 | 0 | 286,556 | 268,216 |
| fault priorities, every position | 63,864 | 57,752 | 0 | 994 | 5,118 |
| x87 stacks | 17,270 | 17,270 | 0 | 0 | 0 |
| floating-point operations | 12,144,576 | 12,141,376 | 0 | 3,200 | 0 |

The operation tables, the transcendentals and the opcode maps count in units of their own, below.

**What the model does not have.** In the recordings: moves to and from control and debug registers, port I/O, `cli`, `clts`, `wbinvd`, `wrmsr` and the rest of 0F 00 and 0F 01 but `verr`, `verw` and `xgetbv` (`sidt`, `smsw`, `sldt` and the like); `int n`, `salc`, `ud1`, XOP and the TSX part of group 11; `cpuid`; 0F C7 but `cmpxchg8b`, `cmpxchg16b` and `xsavec`; `movdiri` and `movdir64b`; BF16 and AVX-VNNI; the reciprocal approximations (`rcp`, `rsqrt`, `vrcp14`, `vrsqrt14`); `popf` that sets TF and `pushf` under it. Outside them: FP16 and AMX, `syscall`, gates, other rings, paging structures and debug traps, CR0.AM clear, and more than one processor, so nothing of the memory ordering part. The model leaves open, and does not guess, the results of the x87 transcendentals and of partial `fprem` steps, undefined flags, and what an instruction has done that faults half-way in an order no manual gives.

| category | cases | passed | failed | unspecified | not modelled | too long |
|---|---|---|---|---|---|---|
| alu, shifts, muldiv, bmi, flow, strings, addressing | 4946 | 4946 | 0 | 0 | 0 | 0 |
| bits | 564 | 552 | 0 | 12 | 0 | 0 |
| moves | 829 | 829 | 0 | 0 | 0 | 0 |
| faults | 1193 | 1169 | 0 | 3 | 17 | 4 |
| system | 1069 | 890 | 0 | 0 | 177 | 2 |
| sse_int, sse_fp, avx, lanes, crypto | 3011 | 3011 | 0 | 0 | 0 | 0 |
| avx512 | 1390 | 1378 | 0 | 0 | 12 | 0 |
| mmx | 302 | 302 | 0 | 0 | 0 | 0 |
| smc | 1114 | 929 | 0 | 0 | 185 | 0 |
| stepping | 195 | 181 | 0 | 0 | 14 | 0 |
| undefined | 1145 | 1127 | 0 | 18 | 0 | 0 |
| sweep64 | 13256 | 12311 | 0 | 15 | 930 | 0 |
| sweep32 | 7017 | 6538 | 0 | 8 | 471 | 0 |
| sweep_vex, sweep_vex32 | 3104 | 3084 | 0 | 0 | 20 | 0 |
| sweep_evex, sweep_evex32 | 5556 | 5526 | 0 | 0 | 30 | 0 |
| programs, programs32 (10,000 instructions at most) | 1540 | 770 | 0 | 1 | 0 | 769 |
| compiled64, compiled32 (the same) | 1000 | 921 | 0 | 8 | 0 | 71 |
| x87 | 882 | 825 | 0 | 57 | 0 | 0 |
| state | 424 | 417 | 0 | 7 | 0 | 0 |
| undefined_state | 371 | 352 | 0 | 6 | 13 | 0 |
| approx_forms | 244 | 0 | 0 | 0 | 244 | 0 |
| segments | 2837 | 2780 | 0 | 45 | 0 | 12 |
| code16 | 2797 | 2484 | 0 | 10 | 296 | 7 |
| sequences | 2636 | 2410 | 0 | 120 | 72 | 34 |
| sequences_x87 | 35 | 35 | 0 | 0 | 0 | 0 |
| float_sequences | 620 | 595 | 0 | 25 | 0 | 0 |
| all | 58077 | 54362 | 0 | 335 | 2481 | 899 |

With `--fuel 300000` 2399 of the 2540 compiled programs run to their end and match, 130 are longer still, nine scan a zero and two use `cmpxchg8b` or `cmpxchg16b`, which the model did not have then; that run takes twenty minutes.

**The tables** are the stronger evidence for each operation. The model reproduces 901 of the 903, 849 of them over every input: 105 million executions with no difference but for 168 the model leaves open, scans of zero (`lean.sh --full`). The other 52, of 2^32 inputs and more, were replayed on some blocks each. Not run are two of `bf16` conversions, which the model does not have. In the default mode `lean.sh` takes a sample of each table and leaves out 139 whose results were not kept and whose blocks are large.

**The traces** say where an instruction of a longer case goes wrong, which its end does not. `hwcorpus traces` runs the model on each of the 22,487 steps, from the processor's state before it, and compares the whole state after it: 22,449 pass, none fail, 18 are scans of zero and `fbld` of bytes that are no digits, and 20 are instructions the model does not have. For the 167 traces that reach the end of a `stepping` case without `pushf`, adding up the records gives the state the case ended in at full speed. Changing one field of a record (a register, rip, a flag, MXCSR, an opmask, a vector, a byte of memory, a vector or error code, CR2, the x87 words, tags and a register, the fingerprint) made the run fail each time. It does not notice a change to a step the model does not run, nor to RFLAGS bit 1, which is always set.

**The vector forms**: 113,164 pass and none fail; the 2,944 of `vector_added.bin` are read, and are instructions the model does not have. They found one error in a model that passed everything else: `emms` also moves the top of the x87 stack to register 0, which no ordinary case shows, as each starts with the top there. Flipping the low bit of each byte of `vector_found.bin` in turn made the run fail for every byte of a result.

**The integer forms**: all 285,529 rows of `integer.bin` are read, their starting states derived from the format's description, and 282,822 pass, none fail. 2,536 are open: double shifts past the width (1,725), rows the corpus does not compare (a repeated string instruction with a 67 prefix and nothing to do), scans of zero, `bswap` of 16 bits and `enter` that faults part way. 171 are what the model does not have, the port and ring 0 instructions and `popf` of TF. They found nothing wrong with it, and brought `cmpxchg8b` and `cmpxchg16b`: of the two only the second has to be aligned, both write back what they read when the compare fails, and change ZF alone. With one bit flipped in the records of 400 forms 396 of them fail, and the other four bits are flags the manuals leave undefined.

**The footprints and fault priorities**: `hwcorpus footprints` runs each form at the first and last position of each run of equal outcomes and, with AC set, at the powers of two between them, as the emulator's test does, or with `--full` at all 13,255,649; and once more for the bytes it writes. It compares the vector, error code, CR2, rip and everything that had changed. Of the 874,141 runs of `footprint.bin` in the first way 823,447 pass and none fail; 36,690 are open, 34,858 of them not compared for a reason the file gives, and 14,004 are instructions the model does not have. Of the 63,864 positions of `priority.bin`, all of them, 57,752 pass and none fail, 994 are open and 5,118 are not modelled.

Alignment checks came with them: AC is a flag of the model, and its ring 3 has CR0.AM set, as Linux has it. Every access goes through one of two functions, which check the segment, then the alignment, then the pages, so the order of the three is in one place each. The recordings corrected this in a model that passed everything before: REX.W beats a 66 prefix for the size of an x87 environment; a faulting store of `vcvtps2ph` leaves the flags of the conversion in MXCSR; a gather that faults clears its registers above the vector and not above the shorter result; `arpl` reads its operand and writes it only to change it; `iret` finds a bad cs before it reads rsp and ss. `fstp` and `fbstp` of ten bytes store eight and then two, so one that faults in the second part is open, like a `pusha`.

Deliberate breaks, and how many positions of `priority.bin` and runs of `footprint.bin` fail: the alignment checked after the pages, 5,185 and 0; a ten-byte operand checked at 2, 104 and 96; `cmps` reading [rsi] first, 1,028 and 0; `vcvtps2ph` without the flags, 0 and 24; a `cmov` that reads nothing if its condition is false, 0 and 4,162; masked scalars checked, 0 and 651. The second numbers are of the legacy, VEX and implicit forms, the last of the EVEX ones.

**The opcode maps**: the decoder says #UD exactly where the processor did, in all six, for the 460,912 encodings it decides. The others are opcodes it does not know, defined or not, which it calls not modelled and never #UD; 2,444 encodings the maps do not compare.

**The x87.** What the manuals leave open is marked in the state: bits of the status word (C1 after `fcomi`, the exceptions a transcendental may find), registers with a transcendental's result, and the pointers where a recording has none. The replay compares every other bit, also where a case's mask ignores C0, C2 and C3: these processors leave them as they were, a measured choice that the model names (`State.processor`), as it names the CPUID bits that say what FCS, FDS, FOP and FDP are. An instruction that shows an open bit ends the case as unspecified; so do `fbld` of bytes that are no digits and an `xrstor` of the x87 that faults on MXCSR. `hwcorpus transcendentals` compares what is certain of the 6,947 x87 records of `approx.bin`: 6,601 agree, with the whole result in 2,438 of them, none disagrees, and 346 have an exception that is not masked and may or may not be found.

It took the compiled programs to find one error: a significand that rounding carries to 2^64 lost its integer bit. All 882 `x87` cases passed with it, and the full tables of the x87 were not run until later. With the error put back the `x87` cases still pass and 5 of the 37 full tables fail.

Other deliberate breaks, and what fails of the 882 `x87` cases, 424 `state` cases and the 37 tables (some blocks of the large ones): precision control ignored, 108 cases and 9 tables; a pop that leaves its register in use, 236 and 17 cases; C1 clear after a stack overflow, 8 and 2 cases; FOP and FDP not kept at an unmasked exception either, 33 `undefined_state` cases; the state image without its SSE bit, 40 `state` cases; the smaller significand of two NaNs, tininess before rounding and pseudo-denormals taken for normal numbers, no case but 7, 6 and 13 tables.

**Segments.** 45 cases of `segments` are unspecified. In 35 the model stops, 28 of them because an instruction faults after a part of it may have taken effect: a near call out of its segment (19), whose return address the processor has written, a far call, and `enter`. Four more are `popa` and `fbld`, and three are far calls into 64-bit code with a based ss. The other 10 are among the 55 the corpus records and does not compare, and the model differs; it agrees with the rest of those or stops. The traces of `stepping` show the shadow of a load of ss, which the model names (`Insn.holdsTraps`). `cmps` reports a fault of [rdi] before one of [rsi], as the priority recordings have it.

Deliberate breaks, and how many of the 2,837 `segments` cases fail: a limit one byte too large, 284; a page-granular limit without its low twelve bits, 45, and 27 of `undefined_state`; #GP instead of #SS at the end of the stack, 109; the DPL of a data segment not checked, 56; expand-down segments taken for ordinary ones, 101; a 16-bit stack that writes all of rsp, 83; near branches not checked against the limit, 51; a null selector that keeps the base, 11; the present bit of code segments not checked, 26.

**The random sequences** failed 142 of 2,671 cases at first, all errors of the model, in rules that a case for each instruction does not reach. An x87 instruction stopped by an unmasked #IA, #D or #Z reports no rounding and no C1 but that of a stack fault, and an unmasked compare leaves C0, C2 and C3 open; a load of an empty register onto a full stack reports the underflow; a result that is out of range even after the wrap by 2^24576 is infinity or zero whatever the rounding control says. A masked broadcast reads only the parts of its operand that an element takes, a masked `vextract` to memory needs all of its operand writable, and `cvtpi2ps` from memory does not wait for a pending x87 exception. Of the 120 unspecified cases 80 are `fbld` of bytes that are no digits and 40 an `enter` that faults part way.

They notice what nothing did before. With the wrap left out for an unmasked underflow 5 of the 35 `sequences_x87` cases fail, and for an overflow 6; with rounding reported by a stopped instruction 8 `sequences` cases do.

**The register stacks and the float sequences**: `hwcorpus stacks` runs the instruction of each of the 17,270 cases of `float_images.bin` and `float_wrapped.bin` and compares the words, the registers and memory; all pass. Of the 620 `float_sequences` cases 595 pass, none fails and 25 stop where a status bit the manuals leave open is stored. They found one error: an `fst` or `fstp` to memory that an unmasked overflow or underflow stops was said to have rounded, and had 38 of the sequences fail. Deliberate breaks, and how many stacks, then how many of the 655 `float_sequences` and `sequences_x87` cases fail: that error put back, 356 and 38; no wrap for an unmasked underflow, 629 and 45; a wrap by 2^16384, 1,311 and 90; a store that pops though it is stopped, 358 and 39.

**The floating-point operations**: `hwcorpus operations` decodes the loop of each form in the four HWO1 files and runs it on whole vectors of the operand set, comparing every result and every vector's flags, and the cases with exceptions unmasked with the destination a fault leaves alone. `lean.sh` runs the first form of a table under every control word and the others under an eighth of them, 2.6 million vectors; `--full` runs all 12,144,576. None fails. Open are only the partial steps of `fprem` and `fprem1`, whose remainder is up to the processor.

They found three errors in a model that passed everything else. `dpps` and `dppd` add the products to shuffles of themselves, so of several NaNs each element keeps the one its own order puts first, and not all the same. `fprem` and `fprem1` by an infinity return a pseudo-denormal as the normal number it is. `vreduce` cannot raise an underflow, so FTZ flushes its result with that exception unmasked too. Deliberate breaks, and how many vectors fail of the tables they are about, in the default mode: one sum for every element of `dpps`, 1,095; `vreduce` flushing only with underflow masked, 60; the pseudo-denormal kept, 16; tininess judged before rounding, 83 of SSE to AVX-512 and 172 of the x87; the second NaN of an FMA before the first, 2,075.

**What no record shows of the x87.** That FOP and FDP change only at an unmasked exception was measured, but the cases compare them only where every processor agrees: with the rule taken out nothing fails.

A flag the manuals leave undefined is `none` in the model, not a value. Of the 335 unspecified cases 198 are the x87's, 80 of them in `sequences` and 25 in `float_sequences`, and 43 the segments'; 40 are `enter`, 35 are scans of zero, whose destination the SDM long left undefined, 15 double shifts past the width and one a `bswap` of 16 bits; two are a `pusha` that faults part way, and one is a call to a non-canonical address. Corrupting one byte of a record (a register, RFLAGS, MXCSR, rip, a memory run, a hash, the seed) made exactly that case fail or contradict its seed, each time. So did breaking the model: with masked elements zeroed instead of kept 208 of the 1390 `avx512` cases fail, with zeroing taken for merging 207, and without embedded rounding 47; an MMX model that leaves the tags alone fails 196 of the 302 `mmx` cases.

What the EVEX cases and the tables corrected in the model: a gather or scatter that faults keeps the elements it has done and their cleared mask bits, and clears the upper mask bits even if it did none; an aligned move whose mask is empty does not check its alignment; `vreduce` reports only that its difference is inexact; `vscalef` reports a denormal first operand also when the second is infinite; `vrange` applies its sign control to a NaN result too; `cvtpi2ps` with a memory operand leaves the x87 tags alone.

The first complete run had 19 failures, none of them a wrong expectation. Two were bugs of the model: a page fault in a repeated `cmps` or `scas` gives back the flags from before the instruction, and `int3` is a trap. The third is the processor's: **`call rax` to a non-canonical address raises #GP with rsp unchanged and the return address already written below it**, though the SDM's pseudocode has the check before the push (`faults/canonical_target_1`). AMD's processors complete the call and fault on the fetch. The model calls the case unspecified. The BCD and vector instructions had one: 32-bit `vzeroupper` and `vzeroall` leave registers 8 to 15 alone.

The theorems (`lean/X86/Proofs`) say what the formulas the corpus confirmed mean at every input: the flags of an addition are those of a ripple-carry adder, subtraction is addition of the complement, add and adc make a wide addition, and after a compare each condition is the signed or unsigned comparison it is named for, at every width. `step_add_rax_rcx` takes one instruction from its bytes to the next state, for every state. No instruction it runs is longer than 15 bytes; one of the general registers, flags and memory leaves the vector, mask and x87 state alone; a store writes the bytes of its value and no others; floating-point sums and products commute unless both operands are NaNs. No `sorry`; the README lists the theorems that rest on `Lean.ofReduceBool`, all of them through `bv_decide`.

**What using the corpus found wrong with it**, and is now fixed. Of the 44,360 cases 1,168 in the sweeps and 20 in `bmi` changed their mask and nothing else, 120 in the sweeps that recorded the wrong thing were dropped, the rest are byte for byte the same, and 698 new ones bring them to 44,938. The replacements come from a second pass of the sweep with a seed of its own, so that the first pass draws what it always did.

- *Undefined flags that were compared.* LLVM disassembles `lock` as an instruction of its own, so the sweeps did not know what was locked, and 29 cases compared AF after a locked `and`, `or` or `xor`, or the undefined flags of `bts`, `btr` and `btc`. `bmi/mulx_adx_row_*` compared AF after an `xor` in 20.
- *One case for a whole group.* For the same reason every locked instruction of an opcode was one form, where there are up to seven. Each is a form now, `lock_add`, `lock_or` and so on. `fild` and `fistp`, whose sizes share a mnemonic, have a case for each.
- *A missing immediate.* The sweeps lost the immediate of a memory operand of the undocumented shl (/6) and test (/1), of `lock` with an immediate, and of `vpalignr` with W1, which LLVM does not name.
- *No push or pop in sweep32.* Its esp was random, so that every push, pop, pusha, popa, pushf and enter faulted and was dropped.
- *Defined flags that were masked.* The sweeps left out CF and OF after every shift and rotate. The masks now follow the count: zero changes no flag, one defines OF, and CF is defined up to the width (always for `sar` and the rotates). Ten `shld` and nine `shrd` by more than the width, whose result is undefined, were drawn again.
- `gen.py flow` gives the committed names again.

**A vendor difference** it brought up: a 32-bit push of a selector writes only 16 bits on the recorder and leaves the two bytes above them (SDM vol. 2, PUSH, allows either), in 30 cases. The emulator writes the zero-extended selector, all 32 bits. The sweep pushes selectors onto zeros, where the two agree, so the difference is not in the committed data.

Still so:

- All flags are left out after a #DE, which leaves them alone. The model compares them and they agree.
- Writes in the stack mapping outside its window, and in the code mapping outside the blob, are not recorded.
- The FS base is the recorder's thread pointer and is not in the file. A case that sets it first is the only kind possible.
- **The sweeps depend on the recording host**: which forms exist decides what the random stream is drawn for, so on the second processor ("Which processor" above) `gen.py sweep64` draws other cases. All the new and corrected cases were recorded on the first, before the machine changed, and the second gives the same record for each that it can run.

The recorder relied on a C compiler's order of evaluation for two of its draws; it no longer does, and the pinned hash and the re-recorded `alu` and `crypto` are the same.

**Coverage.** `hack/hwcorpus/coverage.py` asks this host for every encoding `opcode_space.py` enumerates and looks for each in the code the cases reach. A form is an opcode with its mandatory prefix, W, length, broadcast, register or memory operand and, in a group, ModRM.reg. The tables were made on the first processor from the finished corpus. The vector forms count with all their cases. The integer forms, tables, footprints and floating-point operations, which are not cases, are not in them, and neither are `segments` and `code16`, whose 16-bit code the survey has no space for.

| space | mode | forms | covered | none | 1 case | 2-9 | 10 or more |
|---|---|---|---|---|---|---|---|
| legacy | 64-bit | 11292 | 10441 | 851 | 5554 | 2674 | 2213 |
| legacy | 32-bit | 5945 | 5452 | 493 | 2514 | 1778 | 1160 |
| VEX | 64-bit | 2405 | 2383 | 22 | 295 | 470 | 1618 |
| VEX | 32-bit | 2403 | 2106 | 297 | 279 | 1719 | 108 |
| EVEX | 64-bit | 6241 | 4949 | 1292 | 953 | 1191 | 2805 |
| EVEX | 32-bit | 6241 | 3919 | 2322 | 731 | 3123 | 65 |

A case is one input. In 64-bit legacy code about half of the covered forms have one: enough to say that the decoder and the operation are the right ones, not that every flag or corner is. The integer forms, tables and traces are where the depth is.

Why the rest have none:

| reason | legacy 64-bit | legacy 32-bit | VEX 64-bit | VEX 32-bit | EVEX 64-bit | EVEX 32-bit |
|---|---|---|---|---|---|---|
| Intel only | 80 | 87 | 2 | 0 | 1276 | 1276 |
| another length or operand has a case | 0 | 0 | 0 | 213 | 0 | 935 |
| approximation | 16 | 12 | 20 | 32 | 16 | 60 |
| control flow | 163 | 86 | 0 | 0 | 0 | 0 |
| not a function of the state | 267 | 139 | 0 | 0 | 0 | 0 |
| only in programs | 1 | 0 | 0 | 52 | 0 | 51 |
| state image | 49 | 19 | 0 | 0 | 0 | 0 |
| vendors differ | 275 | 150 | 0 | 0 | 0 | 0 |

"Intel only" is AVX512-FP16, AMX and the rest of what a Zen 5 has not. "Not a function of the state" is `rdtsc` and `cpuid`, but also what depends on the recorder's kernel. "Control flow" is counted by its prefixes: the plain jumps, calls and returns are in `flow` and `system`.

The survey itself leaves out `syscall`, `sysenter`, the hypercalls, the 67 and segment prefixes, repeated or misordered prefixes, REX beside VEX, C5 in place of C4, and AMD's own instructions, which this host lacks (SSE4a, `clzero`, `monitorx`, `rdpru`).

Flags that no case compares, for at least one covered form of each mnemonic:

| flag | mode | mnemonics | which |
|---|---|---|---|
| CF | 64-bit | 7 | bsf bsr div idiv sal6 shl shr |
| CF | 32-bit | 9 | aad aam bsf bsr div idiv sal6 shl shr |
| PF | 64-bit | 19 | andn bextr blsi blsmsk blsr bsf bsr bt btc btr bts bzhi div idiv imul lock lzcnt mul tzcnt |
| PF | 32-bit | 21 | aaa aas andn bextr blsi blsmsk blsr bsf bsr bt btc btr bts bzhi div idiv imul lock lzcnt mul tzcnt |
| AF | 64-bit | 30 | and andn bextr blsi blsmsk blsr bsf bsr bt btc btr bts bzhi div idiv imul lock lzcnt mul or sal6 sar shl shld shr shrd test test1 tzcnt xor |
| AF | 32-bit | 32 | aad aam and andn bextr blsi blsmsk blsr bsf bsr bt btc btr bts bzhi div idiv imul lock lzcnt mul or sal6 sar shl shld shr shrd test test1 tzcnt xor |
| ZF | 64-bit | 4 | div idiv imul mul |
| ZF | 32-bit | 6 | aaa aas div idiv imul mul |
| SF | 64-bit | 14 | bextr bsf bsr bt btc btr bts div idiv imul lock lzcnt mul tzcnt |
| SF | 32-bit | 16 | aaa aas bextr bsf bsr bt btc btr bts div idiv imul lock lzcnt mul tzcnt |
| OF | 64-bit | 21 | bsf bsr bt btc btr bts div idiv lock lzcnt rcl rcr rol ror sal6 sar shl shld shr shrd tzcnt |
| OF | 32-bit | 27 | aaa aad aam aas bsf bsr bt btc btr bts daa das div idiv lock lzcnt rcl rcr rol ror sal6 sar shl shld shr shrd tzcnt |

Most are undefined by the manuals, or are for the counts the form's few cases have. `lock` stands for the locked instructions that share an opcode.

### Vector forms

Integer, logic, permute, shuffle, mask, crypto and memory-moving instructions of MMX, SSE, VEX and EVEX, in 64-bit and 32-bit code: every encoding the survey finds on the host and a Zen 5 has too, with many operands each instead of one. Floating-point arithmetic, conversions and comparisons are not here, BF16 excepted; what only moves, selects or combines the bits of floating-point numbers is.

A case is one instruction and one starting state. The files are in a format of their own ([spec](../spec/hardware-corpus-format.md#vector-forms-vector_bin)): a row has the instruction, a seed and the results of consecutive seeds, only what changed, which comes to 35 bytes a case. The replay compares everything: all 32 vector registers (so zeroed upper parts in VEX and EVEX, and kept ones in legacy SSE), masks, general registers, the six flags, MXCSR, the x87 state and two pages of memory.

| file | rows | cases | mnemonics | bytes |
|---|---|---|---|---|
| `vector_legacy.bin` | 7,267 | 14,534 | 181 | 366,256 |
| `vector_vex.bin` | 10,605 | 21,210 | 268 | 664,113 |
| `vector_evex.bin` | 22,347 | 44,694 | 313 | 1,596,799 |
| `vector_immediates.bin` | 24,064 | 24,064 | 130 | 948,368 |
| `vector_hidden.bin` | 5,609 | 8,658 | 45 | 384,336 |
| `vector_added.bin` | 1,472 | 2,944 | 8 | 108,462 |
| `vector_found.bin` | 2 | 4 | 2 | 125 |

- *Operands.* Registers are random, 8 to 31 included, with each pair of operands equal in some rows; every vector length; masks k1 to k7 merging and zeroing, with sparse, single-bit, full and empty contents; broadcasts; memory through every ModRM and SIB shape, aligned, misaligned and across a page boundary, with 8-bit (compressed) and 32-bit displacements. A misaligned legacy operand is recorded as its #GP.
- *Values.* The starting state is made for lanes: edges of bytes, words and doublewords, shift counts around and past the width, few distinct values so that lanes compare equal, sparse bytes, text with terminators, all zeros and ones.
- *Immediates.* `vector_immediates.bin` has all 256 for each operation that has one (shuffles, blends, `palignr`, `vpternlog`, carry-less multiply, `gf2p8affine`, `pcmpXstrX`, `dbpsadbw`, shifts, rotates, inserts, extracts, `vpcmp`), the legacy, VEX and EVEX forms taking turns.
- *Gathers and scatters* have signed indices, a quarter of them repeated, so elements overlap and scatters write the same bytes twice; in 32-bit code quadword indices also have random upper halves.
- *MXCSR* is random in half of the cases, since none of these instructions may look at it.

All of it but `vector_added.bin` was recorded on `intel-6-85-7`. That processor's CPUID does not report SHA, GFNI, VAES, VPCLMULQDQ, VBMI, VBMI2, IFMA, BITALG or VPOPCNTDQ, but it executes them; their forms are chosen by running them, like all others, and are apart in `vector_hidden.bin`. A later host with the same model number (`intel-6-85-7-number2`) raises #UD for them, so that file cannot be made again there.

`vector_added.bin` was recorded on `intel-6-167-1` and has what `intel-6-85-7` lacks: AVX-VNNI (the VEX forms of `vpdpbusd` and its kin), BF16 (`vdpbf16ps`, `vcvtneps2bf16`, `vcvtne2ps2bf16`) and `movdir64b`, with four times the rows per form.

    python3 hack/hwcorpus/vector.py record [--hidden | --added]
    python3 hack/hwcorpus/vector.py check [--hidden | --added]    # record again and compare
    python3 hack/hwcorpus/vector.py hunt --seeds 1-20 [--rows N] [--states N] [--immediates] [--hidden | --added] [--only REGEX]

Besides the committed cases, 11.4 million fresh ones (all six spaces, all 256 immediates of every form, and the hidden features) were recorded and replayed on the interpreter and the x86-64 JIT. They found one bug, the W bit of `vpcmpestri` and `vpcmpestrm` below. Another 341,760 of the forms in `vector_added.bin`, on `intel-6-207-2`, found none. Recording the files again gave the same bytes, on `intel-6-85-7-number2` too for all but the hidden one and on `intel-6-167-1` for all of them (`vector_added.bin` came out the same on `intel-6-207-2`), and 200 changed bytes in the expectations of `vector_evex.bin` gave 200 failed cases. The aarch64 and WebAssembly JITs were not run on this host.

By `coverage.py`, 2,774 of the 4,938 EVEX forms in 64-bit code now have 10 cases or more, and in 32-bit code 2,754 have 2 to 9; most of the rest is floating-point arithmetic. The tables under "Coverage" are from before.

**Not recorded.** `vp2intersect`, which neither of the two hosts has: it joins `vector_added.bin` by itself if that is recorded on one that has it. Page faults in the middle of a gather or scatter, rip-relative operands, and segment and address-size prefixes, which belong to other parts. Encodings LLVM does not name.

## Which processor

`hack/hwcorpus/provenance.json`, written by `provenance.py`, describes each recording host (family, model, stepping, microcode as the hypervisor shows it, and the CPUID leaves a result can depend on) and says which one recorded each data file. A cloud machine can resume on other hardware between two commands, as this one did, so `write_corpus` notes the host for each file and refuses to overwrite another host's recording: an instruction this host lacks would be recorded as #UD.

The second host calls itself family 6 model 85 (Cascade Lake), but executes SHA, GFNI, VBMI and others that its CPUID does not show, so the hypervisor describes it as less than it is. Probe for a feature; do not trust CPUID.

After a restart a third host had the same family, model, stepping and CPUID, and none of those nine features: they are #UD on it. Nothing but executing them tells the two apart, so `provenance.py` runs one instruction of each feature a hypervisor may hide and calls a host with a known signature and other answers by another name, `intel-6-85-7-number2`.

`python3 hack/hwcorpus/crosshost.py` replays the recorded cases on the host it runs on. On the second host 47,148 of 47,234 cases gave the same record to the last bit, the flags the manuals leave undefined included. The other 86 use AVX-VNNI, BF16, movdiri or movdir64b, which it lacks. AMD remains unmeasured.

On the third host, over a corpus that had grown to 48,152 cases, 738 need an instruction it lacks, 47,409 gave the same record, and 5 did not: `state/xrstor_24`, `xrstor_36`, `xrstor_32_0`, `xrstor_32_32` and `xrstor_32_36`. In these `xrstor` raises #GP(0) for reserved bits in the image's MXCSR, which their `xsave` did not write. All three hosts agree on the fault, but **the third has loaded (or initialized) the x87 state by then, and the first two have not**. So the x87 state after an `xrstor` that faults on MXCSR is up to the processor, and a model has to leave it open. The five records are the first host's, and the emulator, which checks before it changes anything, agrees with them. It is the only result known to differ between the three.

A fourth host calls itself family 6 model 167 (Rocket Lake) and executes FP16, BF16 and AVX-VNNI, which no Rocket Lake has. All 53,786 cases, `segments` and `code16` with them, gave the first host's record there. It may well be the same kind of processor as the first under another name, so this says that the recordings are repeatable more than that they are general.

## Not reachable

The recorder is a user process, so ring 0 (paging structures, control registers, interrupt delivery, SVM and VMX) cannot be recorded here: the recording host has no KVM device, no loadable modules and no `/dev/mem`.

## Bugs found and fixed

- **Segment checks** (`segments`). Outside 64-bit mode an x87, MMX, SSE, AVX or AVX-512 operand, and those of `crc32`, `movbe`, `pextrw`, `bound`, `les` and its kin and far `jmp`/`call` through memory, were checked against the segment for their first byte only and never for permission to write. A 10-byte store that faulted on a later byte had stored the earlier ones, across a page too. `enter` with a 32-bit operand on a 16-bit stack zeroed the high half of EBP. `loop` past the CS limit had already decremented ECX when it faulted.
- **16-bit code** (`segments`, `code16`). `movnti` stored 16 bits; it has no 16-bit form. An EVEX instruction with a 16-bit address used its 8-bit displacement unscaled.
- `vgetmant` of a negative denormal with a sign control that makes negatives invalid raised DE beside IE (the tables).
- `vscalef` of a quiet NaN by an infinite count returned the NaN; the SDM's table of special cases, and the hardware, give +infinity or +0 (the tables).
- The x87 transcendental instructions were computed in the host's double precision: up to 11 bits short, no flags, no C2 for operands of 2^63 and more, wrong results for some infinities, zeros and denormals, and a result that depended on the host's libm. They are now in software (`cpu/x87_float/transcendental.rs`), within the documented bounds in every rounding mode.
- `fnstenv`, `fnsave`, `fxsave` and the xsave family did not hold the last x87 instruction's pointers and opcode, and gdb showed zeros. The emulator now keeps them the way AMD's processors do.
- `vrcp14` and `vrsqrt14` took denormal operands for zeros and flushed denormal results whatever MXCSR said; only DAZ and FTZ make them do that.
- After an unmasked overflow or underflow in `fst` and `fstp` to memory it raised precision and set C1, though nothing was rounded (the register stacks).
- `fprem` and `fprem1` never raised an unmasked underflow, and gave back a pseudo-denormal dividend instead of the normal number it is. `fscale` by a zero raised an unmasked underflow for a denormal.
- `fld`, `fxtract`, `fsincos` and `fptan` with ST(0) empty and the stack full set C1 for the overflow; the underflow wins.
- `dpps` and `dppd` ran the additions after an unmasked exception in the multiplications and reported their flags too. The three steps are separate, across both halves of a 256-bit register (the tables with exceptions unmasked).
- `vreduceps` and `vreducepd` with FTZ and underflow unmasked did not flush a denormal result; they cannot raise underflow, so they flush (the tables).
- `emms` left TOP where it was; it clears it, like the other MMX instructions.
- A load of a denormal single or double with the denormal exception unmasked did not push the value. The recording host pushes it and then has the exception pending.
- An aligned 16-byte EVEX store (`vmovdqa64 [m], xmm`) was made an element at a time in the interpreter, which the JIT falls back to for forms it does not compile, so another vCPU could see half of it; both manuals promise one access (SDM vol. 3, 9.1.1; APM vol. 2, 7.3.2) and the host never tore it. A long litmus run found it (3 times in 60000), `smp_litmus.rs` shows it every time. `Cpu::store_vector` now writes a whole lane at once.
- Compiled programs: none found, in the 1000 cases and 246,491 fresh ones, on both engines.
- Self-modifying code: none found, in the 1114 cases and 8 `hunt.py smc` runs with other seeds, on both engines.
- `vpcmpestri` and `vpcmpestrm` with VEX.W set took the string lengths from rax and rdx in 32-bit code too, so a negative length in eax counted as a long one. W has no meaning there.

From the decoding part (`cpu/hwcorpus/decoding.rs`):

- `mov` to and from control and debug registers read a SIB byte and displacement when ModRM.mod was not 3. The CPU ignores mod.
- `mov` with DR8 to DR15 was #GP outside ring 0. It is #UD at any CPL.
- A disp8 under EVEX was not scaled by the operand size with 16-bit addressing.
- A VEX or EVEX gather or scatter with 16-bit addressing, which has no SIB byte, ran. It is #UD.
- VEX or EVEX behind a 66, F2, F3, LOCK or REX was #UD at once. Fetching the rest of the instruction, and the limit of 15 bytes, come first.
- In 64-bit code an ES, CS, SS or DS prefix after an FS or GS one cancelled it. The four are ignored there.
- An opmask register above k7 in ModRM.reg (VEX.R, EVEX.R and R') or in vvvv ran as another register, and so did EVEX.R' with a general register. All are #UD.
- `blsr`'s group with an undefined digit, groups 4, 5, 6 and 7, `rstorssp`, `clrssbsy`, `wrss` and the undefined x87 memory forms looked at the operand's segment or memory before the #UD.

From the random sequences (`cpu/hwcorpus/sequences.rs`), in the interpreter and the JIT alike:

- `dppd` whose immediate selects only the lanes it does not have raised no exceptions from its sum.
- An x87 instruction stopped by an unmasked #IA, #D or #Z reported the rounding (PE, UE, OE, C1) of the result it did not compute.
- `fscale` with an unmasked overflow or underflow too large to bring back into range by moving the exponent followed the rounding mode. It gives infinity or zero in every one.
- `fld st(i)`, `fxtract`, `fptan` and `fsincos` of an empty register with a full stack said overflow (C1 set) where hardware says underflow.
- Found here and by the footprints or integer parts alike, and listed there: `enter` with a 66 prefix, `enter` at the new top of the stack, #MF from MMX instructions, EVEX fault suppression, `vmaskmov` stores, CR2 of split stores and `vmovddup ymm`.

From the integer forms (`hwcorpus/integer.rs`):

- A 66-prefixed `enter` in 64-bit code wrote all of rbp; like `leave`, it writes bp.
- An operand that begins in the last page of the lower half and ends past it raised the page fault of its first byte. Leaving the canonical range comes first: #GP(0), or #SS(0) through the stack.

From the footprints, alignment checks and fault priority:

- #AC did not exist.
- A masked EVEX scalar or broadcast faulted on an element its mask had switched off; mask bits past the vector length counted as selecting a broadcast.
- `vpermilps`/`vpermilpd` with a variable control, `vpmaddwd` and `vpmaddubsw` skipped masked elements of their memory operand, and `vextract*` those of its destination: none suppresses faults. `vmovddup ymm` did not read the upper half of its lanes.
- `vmaskmov` stores wrote the elements before the one that faulted.
- CR2 of an EVEX store or of `cmps` was not the hardware's.
- `enter` did not check that the new top of the stack is writable; `movsxd r16, m16` read four bytes; `bound` read the upper bound of an index already below the lower one; `movdir64b` checked the destination before reading the source; `xsave` probed the whole image rather than the requested components; `fxrstor` could commit part of one.
- `fld`/`fstp` of an 80-bit real and `fbld`/`fbstp` had the wrong partial store and CR2 across a page boundary.
- A pending x87 exception was not raised by MMX instructions, on either engine, and won over #UD for undefined x87 encodings. `cvtpi2ps` and `cvtpi2pd` from memory are the two MMX forms that rightly do not raise it.
