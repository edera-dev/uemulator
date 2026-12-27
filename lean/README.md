# The hardware corpus in Lean

Two libraries and a program, on plain Lean 4 (`lean-toolchain`), no Mathlib:

- `HwCorpus` reads the recorded corpus (`docs/spec/hardware-corpus-format.md`) without the emulator: `Rng` and `Derive` make the starting state from a seed, `Format` parses the files, `Integrity` checks every record against its own seed; `Tables` parses the operation tables and `TableReplay` runs the model over them; `Traces` and `TraceReplay` do the same for the single-step traces, `Vectors` and `VectorReplay` for the vector forms, `Integers` and `IntegerReplay` for the integer forms, `Footprints` and `FootprintReplay` for the footprints and fault priorities, `Stacks` and `StackReplay` for the x87 register stacks, `Operations` and `OperationReplay` for the floating-point operations, `Approx` for the x87 transcendentals, and `OpcodeMap` for the opcode maps.
- `X86` is a small executable model of the general-register instructions, the x87 and the vector instructions of MMX, SSE to AVX2, FMA3, F16C, AES, SHA, GFNI, pclmulqdq and AVX-512, floating point included, with the instructions that save and restore their state, with segments and far transfers, in 64-bit, 32-bit and 16-bit user code. `Alu`, `Vector` and `Float` have the arithmetic as functions of bit vectors, `FloatVector` the elements of a floating-point instruction, `Extended` the arithmetic of the 80-bit format, `State` the registers, flags, faults and memory accesses, `Insn` and `Decode` the encodings, `Operands` reading and writing operands, `Segments` descriptors, selectors and far transfers, `X87` and `SavedState` what an x87 or state-saving instruction does, `Step` one instruction. It is written from the SDM and the APM; the corpus judges it.
- `X86/Proofs` has theorems about the model, for all inputs.

`hwcorpus`, the program, runs the model on every recorded case and compares everything the processor left behind.

    hack/hwcorpus/lean.sh                       # from the repository: build, compare the readers, check
    lake build                                  # here: the libraries, with their proofs, and the program
    .lake/build/bin/hwcorpus counts ../crates/uemulator/src/cpu/hwcorpus/data
    .lake/build/bin/hwcorpus check ../crates/uemulator/src/cpu/hwcorpus/data [--fuel N] [--show N] [CATEGORY...]
    .lake/build/bin/hwcorpus tables ../crates/uemulator/src/cpu/hwcorpus/data [--full] [--executions N] [--show N] [PREFIX...]
    .lake/build/bin/hwcorpus traces ../crates/uemulator/src/cpu/hwcorpus/data [--show N] [CATEGORY...]
    .lake/build/bin/hwcorpus vectors ../crates/uemulator/src/cpu/hwcorpus/data [--show N] [FILE...]
    .lake/build/bin/hwcorpus integers ../crates/uemulator/src/cpu/hwcorpus/data [--show N] [GROUP...]
    .lake/build/bin/hwcorpus footprints ../crates/uemulator/src/cpu/hwcorpus/data/footprint.bin [--full] [--show N] [GROUP...]
    .lake/build/bin/hwcorpus stacks ../crates/uemulator/src/cpu/hwcorpus/data [--show N] [GROUP...]
    .lake/build/bin/hwcorpus operations ../crates/uemulator/src/cpu/hwcorpus/data [--full] [--show N] [PREFIX...]
    .lake/build/bin/hwcorpus transcendentals ../crates/uemulator/src/cpu/hwcorpus/data [--show N]
    .lake/build/bin/hwcorpus opcodes ../crates/uemulator/src/cpu/hwcorpus/data [--show N]

`lean.sh --full` replays whole tables instead of a sample. `check` exits with 1 if a case fails or a record contradicts its seed. A case is one of:

- **passed**: the same end (exception, error code, CR2, rip), general and vector registers, flags and memory, and no change to state the model does not have.
- **failed**: some difference, listed.
- **unspecified**: the run came to something the manuals leave open, such as an undefined flag read by a conditional jump. Nothing is compared.
- **not modelled**: an instruction outside the subset. The run stops there and nothing is compared.
- **too long**: more than `--fuel` instructions (10000 unless given), which only the compiled programs need.
- **inconsistent** counts records whose memory hash does not follow from the seed and the recorded changes, whatever the model says of the case.

`tables` decodes each table's instruction once and executes it for each set of inputs. Where the results were kept it compares every output, at 2048 executions spread over the table, and checks that the results have the recorded hashes; where they were not, a whole block has to have the recorded hash. `--full` runs every input of the tables that have fewer than 2^32, and blocks of the others.

`traces` runs one instruction for every recorded step, always from the processor's state before it and never from the model's, and compares all of the state after it but for the bits the trace marks as undefined. A trace that ends where its case did is also compared with the case's own end (*whole*), which was recorded at full speed: that checks the recorder and no model.

`vectors` runs one instruction from each starting state of the vector forms, with drawn MXCSR and x87 stacks among them, and compares the same state as `traces`.

`integers` runs one instruction of each row of the integer forms to the `hlt` behind it or to its exception, and compares the registers, the flags and all of memory.

`footprints` runs an instruction with its operand at the addresses of `footprint.bin` or `priority.bin`, among pages that are absent or read-only, and compares the fault and what had changed by then.

`stacks` runs one x87 instruction on each register stack of `float_images.bin` and `float_wrapped.bin`, and compares the control, status and tag words, the registers, the operand in memory, and the flags where the instruction sets them.

`operations` runs each form of the floating-point tables on whole vectors of their operands, the first form of a table under every control word and the others under an eighth of them, or with `--full` under all, and compares each result and the flags of each vector. The cases with exceptions unmasked compare the destination of a faulting instruction too.

`transcendentals` runs fsin and the others on the operands of `approx.bin` and compares what the model says is certain.

`opcodes` gives the decoder every encoding of the opcode maps: it must say #UD where the processor did and nowhere else.

A case that starts with segments of its own (`segments`, `code16`) runs with those, and others with what Linux loads. A case whose source starts with `# not compared:` is recorded and has no expectation: it counts as passed if the model agrees and as unspecified, with the reason, if not.

## Undefined flags

A status flag is an `Option Bool`: `none` is a flag the manuals leave undefined, not a guess and not the value one processor happens to give. An instruction that reads one stops the run as unspecified. At the end every flag the model defines is compared with the processor, also where the corpus masks it out, and the reports list the disagreements with the corpus's masks: flags it compares that the manuals leave undefined, and flags it masks that they define.

## Floating point

`Float` is IEEE 754 on bit patterns, for any exponent and fraction width, without Lean's `Float`. A finite operand becomes an integer times a power of two, the operation is exact on integers, and one function rounds: there every rounding mode, tininess (judged after rounding), FTZ and the flags of an unmasked exception are decided. What the standard leaves to the implementation is x86's: the first NaN operand comes out quieted, min and max give the second operand when the two are equal or one is a NaN, and an exception found before the operation in any element hides those found after it.

rcpps, rsqrtps and the AVX-512 approximations are not there: their results are the processor's own.

## x87

`Extended` works on 80-bit patterns, those only the 8087 made included: unnormals, pseudo-infinities and pseudo-NaNs are invalid operands, a pseudo-denormal is a denormal one. Precision control sets the bits an arithmetic result is rounded to and not its exponent range. `X87` has the stack, the tags, the exceptions and the pending ones, which the next waiting instruction raises as #MF, and the environment and state images.

What the manuals or the processor leave open is part of the state, and not a value:

- `X87.openStatus` is the status bits nobody defines after the last instructions: C1 after `fcomi`, the exceptions a transcendental may or may not find, and C0, C2 and C3 where the manuals call them undefined, unless `State.processor` says that they stay as they were. An instruction that puts one where the program can see it stops the run as unspecified, and the replay compares all the others, whatever the corpus's mask says.
- `X87.openRegisters` is the registers with the result of a transcendental, which is the processor's own. Its exceptions, the stack and C2 are certain, and so are the results the manuals give for zeros, infinities, NaNs and exact cases.
- `X87.pointers` is the last instruction's addresses and opcode, `none` where they are not known.

`State.processor` is what differs between processors and can be asked with CPUID, or was measured: whether the images have FCS and FDS, whether FDP and FOP are updated only at an unmasked exception, whether undefined condition codes stay as they were, MXCSR_MASK, XCR0. Its defaults are those of the processors that recorded the corpus, and a model of another processor sets its own.

## Segments

`State.segments` holds the six registers with their hidden parts and `State.tables` the descriptors a program can load. An operand is an offset in a segment: `linearAddress` checks type and limit and adds the base, then `checkPages` asks the memory. rip is an offset in CS too, and `State.codeWindow` says where the next instruction is and how much of it the limit leaves. The mode follows from the code segment a far transfer goes to, and the width of the stack pointer from SS. Outside 64-bit code only the low 32 bits of a linear address are left.

The rules are those of ring 3: no gates, no other ring, no accessed bit. Bases the model does not know, such as the thread pointer in fs, are marked (`baseKnown`), and using one stops the run. `Processor.nullClearsBase` and `Processor.selectorsUseOneWord` are choices the manuals leave to the processor. Where an instruction faults after a part of it has taken effect, as a far call whose second push does, the run stops as unspecified (`afterEffect`).

`Insn.holdsTraps` names the loads of ss after which the trap of TF waits for one more instruction. A step of a trace can therefore be two of the model's.

## EVEX

`VecForm` has what the prefix adds to an instruction: the write mask and whether it zeroes, the bits of an element it counts, whether an element left out cannot fault, embedded rounding and sae. `Decode` says which of them an encoding may have. The instructions themselves are those of the VEX forms: `setVec` masks the result and `readElements` reads only what the mask selects. A gather or scatter that faults leaves the elements it has done and a mask that says which are left; `perform` runs those two outside `Exec`, whose stops have no state.

## Evidence and proof

They answer different questions. The corpus says that a formula is what a processor computed, at the inputs it was given. A theorem says what the formula means at every input, and nothing about processors. `Alu.add` is one definition for every width, so each add, adc, inc, xadd and adcx in the corpus is evidence for the same few lines, and

- `add_is_carry_chain_8` to `_64` prove that its result, CF, AF and OF are those of a ripple-carry adder;
- `sub_is_add_complement` ties subtraction to it, and `add_adc_is_wide_add` proves that add and adc make a 128-bit addition;
- `compare_decides_8` to `_64` prove that after `cmp a, b` the conditions b, be, l, le and the rest are the unsigned and signed comparisons their names say;
- `step_length` proves that no instruction the model runs is longer than 15 bytes. That decoding has one answer needs no theorem: `decode` is a function;
- `step_integer` proves that an instruction of the general registers, the flags and memory leaves the vector, mask and x87 registers, MXCSR, the segments and the code mode alone, whatever it is and its operands are;
- `read_writeBytes_inside` and `_outside` prove that a store of up to 8 bytes puts those of its value in place and touches no other, in any `LawfulMemory`;
- `Fp.add_comm` and `Fp.mul_comm` prove that sums and products do not depend on the order of their operands, value and exception flags, in every format and rounding mode, unless both are NaNs, where the first one's payload comes out;
- `step_add_rax_rcx` is one whole instruction, from its bytes to the next state, for every state: the shape a proof about a program needs.

The theorems of `Carry` (`add_is_carry_chain_*`, `carry_chain_exists`, `sub_is_add_complement`, `add_adc_is_wide_add`) and `compare_decides_*` are proved by `bv_decide`: a SAT solver whose certificate a verified checker accepts. They rest on the axioms `Lean.ofReduceBool` and `Lean.trustCompiler`, which trust Lean's compiler to have run that checker. The others use at most Lean's three standard axioms, `propext`, `Quot.sound` and `Classical.choice`. There is no `sorry`.

## Growing it

`step` is generic in its memory (`class Memory`), so a proof can use a function from addresses to bytes where the program uses the recorder's process. An instruction is a constructor in `Insn`, a line in `Decode`, a function in `Alu` or `Vector` if it computes something new, and a case in `exec`; `check` then says at once what the silicon thinks of it. The next gaps in the corpus's own terms are in the "why cases were not checked" list it prints.

What it does not have: gates and other rings, system instructions, I/O, alignment checks with CR0.AM clear, debug traps and setting TF with `popf`, BF16 and FP16, AVX-VNNI, AMX, the reciprocal approximations, more than one processor. Plan 52 (`docs/plans/52-formal-corpus.md`) has the whole list, with the counts for each file.
