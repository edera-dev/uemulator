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

**The format.** Little-endian. A *varint* has seven bits in each byte, lowest first, and bit 7 set in all but the last. A *signed* varint is `2n` for n and `2n - 1` for -n. The file is `HWT1`; u8 and that many category names (u8 length, bytes); u32 number of traces; then per trace: u8 category, u32 case number in `data/<category>.bin`, u64 the first eight bytes of the SHA-256 of what the case starts from (its blob, u32 entry, u64 seed, u8 number of overrides, and those), u8 how it ended (0 not at an end, 1 before the final `hlt`, 2 with a fault), u32 number of records, u32 their length in bytes, and the records. The state before the first record is the case's (`derive_state` in `runner.c`), with TF and IF set, rip at `0x1000200` + entry, selectors 0x33 for cs (0x23 in 32-bit code), 0x2b for ss, and 0 for the rest (0x2b for ds and es in 32-bit code). A record changes that state:

| part | present if bit of the first byte | content |
|---|---|---|
| | 0 (0x01) | no content: this is a *skip* of several steps, not a transition |
| rip | always | signed varint, added to rip |
| general registers | 1 (0x02) | varint mask of the changed ones, then per register a signed varint, added to it |
| RFLAGS | 2 (0x04) | varint, exclusive-ored |
| memory | 3 (0x08) | varint number of runs, each a varint address, varint length and the bytes |
| extended state | 4 (0x10) | u8 of parts, then those present, in this order: MXCSR (bit 0: varint, exclusive-ored); k registers (bit 1: u8 mask, a varint value each); zmm (bit 2: varint mask, then for each a u8 mask of its 8-byte lanes and those); x87 (bit 3: u16 control word, u16 status word, u8 abridged tag word, u8 mask of physical registers and 10 bytes each); selectors (bit 4: u8 mask in the order es, cs, ss, ds, fs, gs and a u16 each) |
| undefined | 5 (0x20) | varint: RFLAGS bits 0-15, FSW bits from bit 16, bit 31 for the whole result |
| fault | 6 (0x40) | u8 vector, varint error code, and for a page fault varint CR2 |

After applying a record, set TF. The instruction's bytes are in memory at rip.

**The replay** (`cpu/hwcorpus/trace.rs`) runs each step on the interpreter with TF set, where the emulator's #DB has to come when the hardware's did, and on the JIT with TF clear in blocks of one instruction (`Cpu::test_block_insns`). Not on the JIT: `pushf`, `popf`, `iret`, loads of ss and repeated string instructions, which TF changes. A whole trace also has to end in the state its case ended in at full speed, a check of the recorder alone.

    python3 hack/hwcorpus/traces.py                          # record the committed file
    python3 hack/hwcorpus/traces.py --check                  # and compare instead of writing
    python3 hack/hwcorpus/traces.py --full programs --cases 0:64 --cap 100000   # every step

`--full` keeps whole traces of any category under `target/hwcorpus/traces/` and replays them, and `--seed N` starts the same code from other registers, flags and memory. A case whose trace stops at an instruction this CPU does not have is skipped and counted.

**Which CPU.** `traces.bin`, `stepping.bin` and `programs32.bin` were recorded on family 6 model 207 stepping 2. Recording `traces.bin` again on model 85 stepping 7 gave the same bytes, both with and without `--compare-everything`: neither the undefined flags nor the choice of steps differ between the two.

HUNTLINE

### Tables: exhaustive and grid inputs

### Decoding

### Segmentation and 16-bit code

### Footprints, alignment checks and fault priority

### Memory ordering and self-modifying code

### Undefined, vendor-specific and host-only behaviour

### Format, export and the Lean reader

## Not reachable

The recorder is a user process, so ring 0 (paging structures, control registers, interrupt delivery, SVM and VMX) cannot be recorded here: the recording host has no KVM device, no loadable modules and no `/dev/mem`.

## Bugs found and fixed
