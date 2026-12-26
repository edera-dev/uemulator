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

**Replay**: `cpu/hwcorpus/footprint.rs` and `priority.rs` run every form on the interpreter and the JIT in ring 3 with the same page protections and compare vector, error code, RIP, CR2 and all state. The footprint tests take the first and last position of every run, plus the powers of two with AC set; the ignored test `hwcorpus::footprint::every_position` takes all of them, or those of `UEMULATOR_FOOTPRINT_FILE`.

**Recorded but not compared**, each with its reason in the file: CR2 within the long x87, `fxsave` and `xsave` images; misaligned `fxsave` and `xsave` images with AC set (#AC or #GP is up to the processor); which init-state components `xrstor` reads; FOP, FIP and FDP in images (AMD stores them only with a pending exception); #AC exemption of packed operands (AMD's manual lists #AC for them; not measured on AMD); CR2 of a masked store with an element across the boundary (Intel reports the last byte of the operand); faults and order of `maskmovq` and `maskmovdqu`; the read order of `iret` and `retf` frames; registers `popa` had loaded; condition codes after an unmasked #IA from `fcom`; #SS against #GP when an address is non-canonical through SS and misaligned besides.

**Left out**: privileged instructions and #AC outside ring 3; 16-bit code; segment-limit faults (the segmentation part has those); alignment checks of masked narrowing stores with no element selected; and the half-precision and Intel-only forms the emulated processor does not have.

### Memory ordering and self-modifying code

### Undefined, vendor-specific and host-only behaviour

### Format, export and the Lean reader

## Not reachable

The recorder is a user process, so ring 0 (paging structures, control registers, interrupt delivery, SVM and VMX) cannot be recorded here: the recording host has no KVM device, no loadable modules and no `/dev/mem`.

## Bugs found and fixed


From the footprints, alignment checks and fault priority:

- #AC did not exist.
- A masked EVEX scalar or broadcast faulted on an element its mask had switched off; mask bits past the vector length counted as selecting a broadcast.
- `vpermilps`/`vpermilpd` with a variable control, `vpmaddwd` and `vpmaddubsw` skipped masked elements of their memory operand, and `vextract*` those of its destination: none suppresses faults. `vmovddup ymm` did not read the upper half of its lanes.
- `vmaskmov` stores wrote the elements before the one that faulted.
- CR2 of an EVEX store or of `cmps` was not the hardware's.
- `enter` did not check that the new top of the stack is writable; `movsxd r16, m16` read four bytes; `bound` read the upper bound of an index already below the lower one; `movdir64b` checked the destination before reading the source; `xsave` probed the whole image rather than the requested components; `fxrstor` could commit part of one.
- `fld`/`fstp` of an 80-bit real and `fbld`/`fbstp` had the wrong partial store and CR2 across a page boundary.
- A pending x87 exception was not raised by MMX instructions, on either engine, and won over #UD for undefined x87 encodings.
