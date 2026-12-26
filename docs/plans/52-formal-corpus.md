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

`data/tables.txt` and `data/tables.bin` (in `crates/uemulator/src/cpu/hwcorpus/`) hold one instruction each over many inputs: all of them where the space is small, a cross product of chosen values where it is not. 903 tables: 53 with 2^32 inputs each and 850 with 98,940,888 together. Every input's result went into a hash; 717 tables also keep every result, so most of them can be used without an x86 host.

`tables.txt` is text, for a reader in any language. First the named lists of values, one per line: `set NAME V V V ...`, the values in hexadecimal. Then a paragraph per table, separated by blank lines, of `key value` lines:

| line | meaning |
|---|---|
| `table fp/addss` | the name: a group and a table |
| `asm`, `code` | the instruction and its bytes. The location counter does not matter to any of them |
| `mode` | 64 or 32: the code segment |
| `lanes L` | how many inputs one execution takes, side by side in a vector register |
| `note` | why something is not compared, if anything is not |
| `in PLACE WIDTH each\|once AXIS ...` | an input: where it lives, its bytes, and the values it takes |
| `out PLACE WIDTH each\|once MASK` | an output, and the bits of it both vendors define (hexadecimal) |
| `inputs N`, `block B` | the number of inputs (the product of the axes' counts), and how many go into one hash |
| `hashes AT` | where in `tables.bin` the N/B hashes are, 4 bytes each |
| `results AT LENGTH` | where the packed outputs are, if they were kept |
| `loop HEX OP RESUME` | the recorder's loop. Not part of the semantics |

A place is a register, `rflags` (its low 16 bits), `mxcsr`, `fcw`, `fsw`, `st0`, `st1`, `[r14+N]` or `[r15+N]` for a memory operand (`[esi+N]`, `[edi+N]` in 32-bit code), or `fault`: 0 if the instruction completed, 80h plus the vector if it faulted, in which case the other outputs are the state at the fault. Anything the instruction reads is an input, except the parts of registers around a narrow one (the elements above a scalar's are zero, as is every element of a source register that no input names).

**Inputs.** An axis is `START:STEP:COUNT` (hexadecimal, hexadecimal, decimal: the values START + k * STEP) or `@NAME`, a list. Input number n is written in mixed radix: going through the operands and through each one's axes in the order of the file, the axis takes its value number n mod COUNT, and n becomes n div COUNT. An operand is the OR of its axes' values, cut to its width.

**Lanes.** Execution number g takes inputs g * L to g * L + L - 1, input g * L + e in element e of each `each` operand. An operand marked `once` has one value for the whole execution, that of input g * L; for an output that is one value for all L inputs (a mask register, or the MXCSR flags of all elements together).

**Outputs.** The record of an execution is its outputs in order, each `each` output as L elements, little-endian and without padding. MXCSR's sticky flags and FSW are cleared before every execution (`mxcsr` is an input; `fninit` precedes the x87's), so the flags are those of this input alone.

**Hashes.** AND every output with its mask, concatenate the records of a block's B/L executions, pad with zeros to a multiple of 8 bytes and read little-endian 64-bit words w. From h = CBF29CE484222325h, for each w: h = (h XOR w) * 9E3779B97F4A7C15h mod 2^64, then h = h XOR (h >> 32). The hash is the low 32 bits of h.

**Results.** The outputs before masking, so with what the host left in undefined bits: for each output in order, for each byte of its width from the lowest, that byte for every input (or every execution if `once`). They are packed as: a count of literal bytes, those bytes, a match length and, unless that is 0, which ends the data, a distance; a match repeats bytes from that far back in the output and may overlap itself. The numbers are LEB128.

**What is covered.** Integers: every pair of 8-bit operands for the two-operand ALU operations, with the carry and the other flags set and clear; `cmpxchg`, `mul`, `imul` over the same; `div` and `idiv` over all 2^24 inputs, #DE among them; every 16-bit pair for `add`, `adc`, `sub`, `sbb`, `mul` and `imul`; shifts and rotates by every count of every 8-bit and 16-bit value; every 16-bit value for the one-operand and bit-scan instructions; `setcc` and `cmovcc` over all 64 flag patterns; the decimal adjustments in 32-bit code; and grids of boundary values, runs of ones and masks at 16, 32 and 64 bits for the rest, BMI, ADX and `crc32` included. Vector integers: every pair of bytes, every pair of words for multiplies and saturating arithmetic, and grids for wider elements, dot products and variable shifts; `pclmulqdq` over a grid, and the AES instructions over all values of two bytes that meet in MixColumns. Floating point, in single and double precision: 62 operands squared (zeros, denormals, halfway cases, NaNs whose payloads tell them apart) for the arithmetic, all 32 compare predicates, `vrange` and `vscalef`; triples for every FMA form; several hundred values for square roots, roundings and conversions; under every rounding mode with and without FTZ and DAZ, and with exceptions unmasked. All 2^32 single-precision operands for the packed square root, conversions, `vgetexp`, `vgetmant`, `vrndscale` and `vreduce`, and all 2^32 integers for the conversions from them. All 65,536 halves. The x87 over 80-bit operands with the encodings only the 8087 produced, under every precision and rounding control.

**What is left out.** Approximations (`rcp`, `rsqrt`, transcendentals). `fprem` and `fprem1` whose exponents differ by 64 or more are recorded (`x87/fprem_partial`) and not compared: each processor chooses how far a partial reduction goes. 16-bit `shld` and `shrd` by more than 16, whose result is undefined. AVX512-FP16, which the modelled processor does not have.

**Commands.** `tables.py` records everything (the 2^32 tables take about half an hour, and are cached under `target/`); `--check` records again without the cache and compares with the committed files; `--print TABLE --at N --count K` prints rows from the host, which is how to chase a hash mismatch from another model; `--diff TABLE --block B` prints the rows where the emulator differs; `--hunt SEED --scale K` adds random values to every list and replays the result. `tables_spec.py` says what is recorded. The tests in `hwcorpus/tables.rs` replay all of a table up to 2^18 inputs and a sample of the blocks of a larger one, on both engines; `UEMULATOR_TABLES_INPUTS=N` replays up to N per table instead.

### Decoding

### Segmentation and 16-bit code

### Footprints, alignment checks and fault priority

### Memory ordering and self-modifying code

### Undefined, vendor-specific and host-only behaviour

### Format, export and the Lean reader

## Not reachable

The recorder is a user process, so ring 0 (paging structures, control registers, interrupt delivery, SVM and VMX) cannot be recorded here: the recording host has no KVM device, no loadable modules and no `/dev/mem`.

## Bugs found and fixed

- `vgetmant` of a negative denormal with a sign control that makes negatives invalid raised DE beside IE (the tables).
- `vscalef` of a quiet NaN by an infinite count returned the NaN; the SDM's table of special cases, and the hardware, give +infinity or +0 (the tables).
