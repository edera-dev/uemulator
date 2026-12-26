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

Marks say which rows bind the modelled CPU: `host-only` (AMX, TSX, FP16 and the rest of `sweep.py`'s list: #UD there), `vendor` (not compared: 66 on a near branch in 64-bit code, where Intel ignores it and AMD takes a 16-bit displacement; hint nops; AMD's own instructions; `lock mov cr0`; `sysret` outside 64-bit code) and `length-only` (only the length is compared: instructions Linux emulates under UMIP, and faults of instructions that touch several places in an order no manual gives: far returns, `iret`, `maskmovq`, `maskmovdqu`, the xsave family).

File format, little endian. `HWD1`, u16 length and text of the provenance, u32 number of sections. A section is u8 family (the table's order), u8 mode (0, 1, 2 for 64, 32, 16), u8 1 if the next page is mapped non-executable, u8 0, u64 seed, u32 count, u64 FNV-1a of every `max(1, count / 1024)`th string; the packed outcomes, a byte each, `outcome << 4 | length`; the packed details, a byte for each outcome that has one, in order; u32 length and the runs of marks, LEB128 of `run << 2 | mark`. Packed is u8 coding, u32 length and the bytes as they are (0) or (byte, LEB128 count) pairs (1). `decode.py --print FAMILY` writes the same as text, a string a line.

    python3 hack/hwcorpus/decode.py                      records the two files again
    python3 hack/hwcorpus/decode.py --check              records them and compares
    python3 hack/hwcorpus/decode.py --hunt prefixed --mode 16 --seed 7 --count 1000000 [--no-execute]

`cpu/hwcorpus/decoding.rs` replays every string on the decoder (its length, and that every shorter piece is truncated) and the interpreter (outcome, detail, and the fetch fault one byte short), and one in eleven on the JIT. A hunt replays all of its strings on both.

Both files are from one host, family 6 model 207, and which bytes are #UD is that CPU's answer: `decode.py` does not record over them on another CPU, and `--check` there lists what that CPU does differently. On family 6 model 85 (Cascade Lake) 1,270 of the 2,582,944 strings differ:

- 1,193 are instructions it does not have: AVX512-FP16, BF16, AVX-VNNI, `movdiri`, `movdir64b`, `enqcmd`, `ptwrite`, `xresldtrk`, and undefined neighbours of `enqcmd`'s opcode.
- 52 are `sldt`, `str` and `smsw` with 66 and REX.W, which the two hosts' kernels treat differently under UMIP (only their length is compared).
- 25 are `mwait` at CPL 3, which completes there and is #UD on the first host, as the manuals say it is.
- Nothing else: no length, and no CR2 or branch target, not even where the manuals leave the order of accesses open.

One difference the outcomes do not show: model 85 fetches the sixteenth byte of an instruction that is too long, so that a page fault there comes before the #GP(0), and model 207 does not. The emulator does as model 207.

Left out: the length of a #UD is what this CPU fetched, and no manual says when an unassigned opcode's bytes end, so a model may stop earlier. The strings run at CPL 3 with memory unmapped, so an instruction's effect is not here, only that it exists. Real mode and virtual-8086 mode cannot be entered. 16-bit code runs from an LDT segment.

### Segmentation and 16-bit code

### Footprints, alignment checks and fault priority

### Memory ordering and self-modifying code

### Undefined, vendor-specific and host-only behaviour

### Format, export and the Lean reader

## Not reachable

The recorder is a user process, so ring 0 (paging structures, control registers, interrupt delivery, SVM and VMX) cannot be recorded here: the recording host has no KVM device, no loadable modules and no `/dev/mem`.

## Bugs found and fixed

From the decoding part (`cpu/hwcorpus/decoding.rs`):

- `mov` to and from control and debug registers read a SIB byte and displacement when ModRM.mod was not 3. The CPU ignores mod.
- `mov` with DR8 to DR15 was #GP outside ring 0. It is #UD at any CPL.
- A disp8 under EVEX was not scaled by the operand size with 16-bit addressing.
- A VEX or EVEX gather or scatter with 16-bit addressing, which has no SIB byte, ran. It is #UD.
- VEX or EVEX behind a 66, F2, F3, LOCK or REX was #UD at once. Fetching the rest of the instruction, and the limit of 15 bytes, come first.
- In 64-bit code an ES, CS, SS or DS prefix after an FS or GS one cancelled it. The four are ignored there.
- An opmask register above k7 in ModRM.reg (VEX.R, EVEX.R and R') or in vvvv ran as another register, and so did EVEX.R' with a general register. All are #UD.
- `blsr`'s group with an undefined digit, groups 4, 5, 6 and 7, `rstorssp`, `clrssbsy`, `wrss` and the undefined x87 memory forms looked at the operand's segment or memory before the #UD.
