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

**What it is.** Two categories of ordinary `HWC1` cases, replayed on both engines. `segments` (2837 cases, `hack/hwcorpus/segments.py`) starts in a 16-, 32- or 64-bit code segment with an LDT of the case's own:

- `limit_*`, `wrap_*`: the last byte inside and the first outside for accesses of 1 to 64 bytes and for 45 instructions whose operand is not one plain access, in byte- and page-granular, 16-bit, expand-down and based segments, through every segment register, by override and by default; offsets that wrap at 64 KiB and 4 GiB; linear addresses that wrap at 4 GiB; 64-bit code, which ignores all but the fs and gs bases; flat 32-bit code with one segment that is not flat, which the aarch64 and WebAssembly JITs compile (everything else here is interpreted on every backend, except 64-bit code).
- `load_*`, `type_check*`, `rights_*`: `mov`, `pop` and `lds`/`les`/`lss`/`lfs`/`lgs` of every segment register, and `lar`, `lsl`, `verr`, `verw`, from 14 kinds of LDT descriptor (each type present and absent), the null selectors, GDT selectors of both rings, system and empty entries, and indexes past both tables, with what a failed load leaves; reads and writes through each type; `arpl`.
- `transfer_*`: far `jmp`, `call`, `retf`, `retf n` and `iret` at every operand size between 16-, 32- and 64-bit code and to every selector that is refused, and with a stack that ends in the middle.
- `base_*`: fs and gs bases across selector loads and `wrfsbase`. `stack_*`, `flags_popf`: every push, pop, `pusha`, `enter`, `leave`, `call` and `ret` around both ends of 16-bit stacks (SP wraps, the high half of ESP stays) and 32-bit ones. `branch_*`: targets cut to 16 bits or past the CS limit, code that runs into the end of its segment. `string_*`: SI, DI and CX wraps, limits in the middle of a rep, overrides.

`code16` (2797 cases, `hack/hwcorpus/code16.py`) is the sweep of plan 37 in a 16-bit code segment: integer encodings under no prefix, 66 and lock (at most 16 cases of a mnemonic), with 16- and with 32-bit addresses and segment overrides, one in three of the x87, MMX, SSE, VEX and EVEX opcodes, every 16-bit ModRM form, all with segments whose bases differ, so that a wrong segment shows.

**Format.** Overrides 20 to 29 hold the starting state: 20 is cs, ss, ds and es, 21 is fs and gs, 22 to 29 are the eight descriptors of the LDT, as they are in memory. A case with override 20 is segmented: its `rip`, before and after, is the offset in CS, and its record ends with cs, ss, ds, es, fs, gs (16 bits each) and the fs and gs bases (64 bits each), after CR2 if there is one. `segments.h` is the recorder's half (it reads the LDT back and compares it with what the case asked for), `segment_state.rs` the emulator's. Limits and types are not in a record: a case shows them by using the segment.

**Regenerating.** `python3 hack/hwcorpus/gen.py segments code16` gives the committed bytes; `hunt.py segments --seed N` records all 11279 cases there are of the first with other operands, and `hunt.py code16 --seed N --repeats N` every encoding of the second.

**Hosts.** `segments.bin` and `code16.bin` were both recorded on family 6 model 207 stepping 2. The same cases run again on a host that calls itself family 6 model 85 stepping 7 gave the same bytes for all 2837 of `segments`, the uncompared ones included, and for 2794 of the 2797 of `code16`. The other three (`movdiri_0`, `vcvtne2ps2bf16_0`, `vpdpbusds_0`) are #UD there because it lacks the instruction; the committed data is the first host's.

**Recorded but not compared** (55 cases of `segments`; the source starts with `# not compared:` and the reason): a faulting `popa` has loaded the registers before the fault; a far call that faults has pushed CS; a 32-bit push or pop of a selector touches only its low word, which shows only at the end of a segment; a far call from compatibility into 64-bit code pushes without the base of SS; `enter` checks the final stack pointer, which only the SDM says; `enter` with a 32-bit operand on a 16-bit stack borrows from the high half of ESP when SP wraps; `maskmovq` and `maskmovdqu` check bytes the mask leaves out; `fstp` and `fbstp` of ten bytes store eight before the fault on the last two. None of these is known to hold on a processor that is not Intel's.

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

### Memory ordering and self-modifying code

### Undefined, vendor-specific and host-only behaviour

### Format, export and the Lean reader

## Not reachable

The recorder is a user process, so ring 0 (paging structures, control registers, interrupt delivery, SVM and VMX) cannot be recorded here: the recording host has no KVM device, no loadable modules and no `/dev/mem`.

## Bugs found and fixed

- **Segment checks** (`segments`). Outside 64-bit mode an x87, MMX, SSE, AVX or AVX-512 operand, and those of `crc32`, `movbe`, `pextrw`, `bound`, `les` and its kin and far `jmp`/`call` through memory, were checked against the segment for their first byte only and never for permission to write. A 10-byte store that faulted on a later byte had stored the earlier ones, across a page too. `enter` with a 32-bit operand on a 16-bit stack zeroed the high half of EBP. `loop` past the CS limit had already decremented ECX when it faulted.
- **16-bit code** (`segments`, `code16`). `movnti` stored 16 bits; it has no 16-bit form. An EVEX instruction with a 16-bit address used its 8-bit displacement unscaled.
