# Hardware corpus file formats

**Status:** implemented (HWC1, the opcode maps, the traces and the tables); readers in Rust (`crates/uemulator/src/cpu/hwcorpus/mod.rs`), Python (`hack/hwcorpus/coverage.py`) and Lean (`lean/HwCorpus/`).

The hardware corpus is what a real x86-64 processor did with some tens of thousands of short programs, one starting state each. This page is enough to read and use the files without the emulator or the recorder. What the categories contain and how they are made is in [plan 37](../plans/37-hardware-corpus.md); what a formal model needs from them, in [plan 52](../plans/52-formal-corpus.md).

The files are in `crates/uemulator/src/cpu/hwcorpus/data/`. A file that starts with `HWC1` is a corpus of cases. The other formats have a section each below. A reader should skip a file it does not know.

All numbers are little-endian. `u8` to `u64` are unsigned. Nothing is aligned or padded.

## HWC1: cases

### Container

| field | type | |
|---|---|---|
| magic | 4 bytes | `HWC1` |
| blob count | u32 | |
| blobs | | each: u32 length, then the bytes |
| case count | u32 | |
| cases | | back to back, to the end of the file |

A case:

| field | type | |
|---|---|---|
| name | u16 length, UTF-8 | unique in the file: an identifier, `_`, a number |
| source | u32 length, UTF-8 | for people: the assembly, or the disassembly of a sweep's case. Not always the exact encoding; the bytes are the blob |
| blob | u32 | index of the code |
| entry | u32 | where in the blob the case starts |
| seed | u64 | of the starting state |
| override count | u8 | |
| overrides | | each: u8 register, u64 value; ascending by register, no duplicates |
| flags mask | u32 | see [Flags](#the-flags-mask) |
| record length | u32 | bytes in the record |
| record | | the state at the end |

A snippet has a blob of its own that ends in `hlt` (0xF4), sometimes with data after it. The compiled programs share blobs: each blob is a flat image with a stub per kernel, and the entry picks one.

### The starting state

Everything comes from the seed and the overrides. The generator is splitmix64: a 64-bit state `s`, starting as the seed, and

    draw():  s = s + 0x9e3779b97f4a7c15            (all arithmetic modulo 2^64)
             z = (s ^ (s >> 30)) * 0xbf58476d1ce4e5b9
             z = (z ^ (z >> 27)) * 0x94d049bb133111eb
             return z ^ (z >> 31)

Two distributions are made from it. Where a line has several draws they happen from left to right.

`integer()` draws `p = draw() mod 16`, then:

| p | value |
|---|---|
| 0, 1, 2 | 0, 1, 2^64 - 1 (no further draw) |
| 3, 4, 5 | `draw()` masked to its low 8, 16, 32 bits |
| 6 | `BOUNDARIES[draw() mod 16]` |
| 7 | `BOUNDARIES[draw() mod 16] + (draw() mod 3) - 1` |
| 8 | `(draw() mod 512) - 256` |
| 9 to 15 | `draw()` |

`lane()` draws `p = draw() mod 8`, then:

| p | value |
|---|---|
| 0 to 3 | `draw()` |
| 4 | `SINGLES[draw() mod 32]` in bits 31:0, then `SINGLES[draw() mod 32]` in bits 63:32 |
| 5 | `DOUBLES[draw() mod 16]` |
| 6 | `draw() & 0x00ff00ff00ff00ff` |
| 7 | `integer()` |

    BOUNDARIES  0x7f 0x80 0xff 0x7fff 0x8000 0xffff 0x7fffffff 0x80000000
                0xffffffff 0x7fffffffffffffff 0x8000000000000000 0x100000000
                0xffffffff00000000 0x8000000000000001 0x8080808080808080 0x0101010101010101
    SINGLES     0x00000000 0x80000000 0x3f800000 0xbf800000 0x3fc00000 0x3dcccccd 0x40400000 0xc0200000
                0x501502f9 0x2edbe6ff 0x7f800000 0xff800000 0x7fc00000 0x7f800001 0x00000001 0x7f7fffff
                0x4b800001 0x3f000000 0x477fe000 0xf149f2ca 0x00800000 0x807fffff 0x47f12065 0x4f000000
                0xcf000001 0x3eaaaaab 0x40e00000 0x437f8000 0xbf400000 0x7e967699 0x4f800000 0xffc00001
    DOUBLES     0x0000000000000000 0x8000000000000000 0x3ff0000000000000 0xbff8000000000000
                0x3fb999999999999a 0x7ff0000000000000 0xfff0000000000000 0x7ff8000000000000
                0x7ff0000000000001 0x0000000000000001 0x7fefffffffffffff 0x41e0000000000000
                0xc3e0000000000000 0x4415af1d78b58c40 0x3fd5555555555555 0x0010000000000000

The state is drawn in this order:

1. The 16 general registers, `integer()` each, in encoding order: rax, rcx, rdx, rbx, rsp, rbp, rsi, rdi, r8 to r15.
2. RFLAGS: `draw() & 0x8d5` (CF, PF, AF, ZF, SF, OF).
3. zmm0 to zmm31, each 8 × `lane()`, bits 63:0 first.
4. k0 to k7, `draw()` each.
5. The first 0x10000 bytes of scratch, as 0x2000 × `lane()`, each stored little-endian, from the lowest address.

Then rsp is set to 0x800000 (its draw is discarded), and the overrides are applied:

| register | sets |
|---|---|
| 0 to 15 | that general register, rsp included |
| 16 | RFLAGS, of which only the bits of 0x8d5 are used |
| 17 | MXCSR (low 32 bits) |
| 18 | the x87 control word (low 16 bits) |
| 19 | the mode: 1 is 64-bit code, 2 is 32-bit code |
| 20 to 29 | the segments, see "Segmented cases" |
| 40, 41 | nothing: a general register, and which of its bits are undefined at the end |
| 42 | nothing: a bit per general register that another processor may answer differently |
| 60 | where the code mapping is mapped a second time, for reading, writing and execution |

Everything else starts the same in every case: DF, TF, NT and AC clear and IF set; MXCSR 0x1f80; the x87 as after `fninit` (control word 0x37f, status word 0, every register empty and its bits zero, last instruction and operand pointers zero); scratch above the seeded bytes, the stack and the code mapping outside the blob zero.

A reader can check its derivation in two ways. FNV-1a over the seeded scratch of seed 1 without overrides is `0x3c68c24cc3ccbf68`. And every case checks itself: the initial scratch with the record's runs laid over it must have the record's hash.

### The environment

Every case ran in ring 3, in a 64-bit Linux process, on a processor in long mode. **That includes the cases without a mode override**, which are the same as mode 1: the emulator replays those at CPL 0, for speed, and the override says that a case would tell the difference.

Memory. Nothing else is mapped below 4 GiB:

| linear address | | at the start |
|---|---|---|
| 0x400000 to 0x4fffff | read, write, no execute | "scratch": seeded, then zeros |
| 0x700000 to 0x80ffff | read, write, no execute | the stack: zero. rsp starts at 0x800000, 0x10000 below the end |
| 0x1000000 to 0x11fffff | read, write, execute | the code: zero but for the blob at 0x1000200 |

Execution starts at 0x1000200 + entry. Paging is by 4-level tables, so an address is canonical if bits 63:47 are equal. What a process has mapped above 4 GiB (its loader, libraries, vDSO) is not in the file; no committed case has a page fault there. Linux reports a fault on any address in the upper half as a protection violation (error code bit 0 set), so that a process cannot tell what the kernel has mapped.

Segments: CS is 0x33 (64-bit) or 0x23 (32-bit), SS 0x2b, DS and ES null in 64-bit code and 0x2b in 32-bit code, FS and GS null. The 32-bit ones are flat with a 4 GiB limit. The GS base is 0. The FS base is the recorder's thread pointer and **not recorded**, so no case may depend on it. IOPL is 0 and there is no I/O bitmap.

Control registers, as far as ring 3 can tell:

- CR0: PE, MP, ET, NE, WP, AM and PG set; EM, TS, NW and CD clear. AM is set, so RFLAGS.AC turns alignment checks on.
- CR4: PAE, OSFXSR, OSXMMEXCPT, OSXSAVE, FSGSBASE and UMIP set; PKE, CET, LA57, TSD and PCE clear. Linux emulates sgdt, sidt and smsw instead of delivering UMIP's #GP.
- EFER: LME, LMA, SCE and NXE set.
- XCR0: 0x600e7 (x87, SSE, AVX, the three AVX-512 components, and AMX).

A case ends in one of two ways:

- `hlt` at CPL 3 is #GP(0). The recorder takes a #GP whose instruction pointer is at a 0xF4 byte in the code mapping for the end of the case: stop 0, and **rip is one past the hlt**, as if it had retired.
- Any other exception: stop 1, and the state is the one the exception handler was entered with. For a fault, rip is the faulting instruction; for a trap (#DB, #BP, #OF) the next one.

### The record

| field | type | |
|---|---|---|
| stop | u8 | 0 ended at `hlt`, 1 at another exception |
| vector | u8 | of the exception (13 for stop 0) |
| error code | u32 | 0 for exceptions without one |
| rip | u64 | |
| changed registers | u16 | bit `i`: general register `i` differs from its starting value |
| registers | | u64 for each set bit, lowest first |
| RFLAGS | u64 | whole, as saved by the exception |
| MXCSR | u32 | |
| x87 changed | u8 | 0 or 1 |
| x87 | | if 1: u16 control word, u16 status word, u8 abridged tag word (bit `i`: physical register `i` is not empty), then ST(0) to ST(7), 10 bytes each |
| changed vectors | u32 | bit `i`: zmm`i` differs |
| vectors | | 64 bytes for each set bit, lowest first |
| changed masks | u8 | bit `i`: k`i` differs |
| masks | | u64 for each set bit |
| region count | u8 | 3 |
| regions | | see below |
| CR2 | u64 | only if stop is 1 and the vector is 14 |

What is not listed as changed still has its starting value, and that is part of the expectation. RFLAGS has bit 1 and IF set, and RF (bit 16) as the processor saves it for a fault: neither is a result of the case. An x87 state left out is the starting one: the control word (as overridden), status 0, tags 0, registers zero. The instruction and operand pointers and the opcode of the x87 are not recorded.

A region is a window of memory at the end:

| field | type | |
|---|---|---|
| base | u64 | |
| length | u32 | |
| hash | u64 | FNV-1a of all its bytes at the end |
| run count | u32 | 0xffffffff: too much changed (over 4096 bytes), only the hash is known |
| runs | | each: u32 offset, u16 length, the bytes at the end |

Runs ascend and do not overlap. Every byte that differs from the start is in one. A run can hold bytes that did not change: changes less than 8 bytes apart are merged. FNV-1a is `h = 0xcbf29ce484222325`, then for each byte `h = (h xor byte) * 0x100000001b3` modulo 2^64.

The three regions are scratch (0x400000, 0x100000 bytes), the top of the stack (0x7f0000, 0x10000 bytes) and the blob (0x1000200, its length). **A write anywhere else is not recorded**: below 0x7f0000 or from 0x800000 up in the stack mapping, or in the code mapping outside the blob. A model that writes there has nothing to be compared with.

### Segmented cases

A case with override 20 (all of `segments.bin` and `code16.bin`) starts with segment registers of its own:

| register | value |
|---|---|
| 20 | the selectors of CS (bits 15:0), SS (31:16), DS (47:32) and ES (63:48) |
| 21 | the selectors of FS (bits 15:0) and GS (31:16) |
| 22 to 29 | descriptors 0 to 7 of the LDT, as they are in memory |

The accessed bit of every descriptor is set, because Linux sets it. CS decides the mode. The code is at the linear address it always has, and **rip, at the start and in the record, is the offset in CS**. A source that starts with `# not compared:` holds a result the manuals leave open, and the reason.

The record goes on after CR2, or where CR2 would be:

| field | type | |
|---|---|---|
| selectors | 6 × u16 | CS, SS, DS, ES, FS, GS at the end; a null one of DS, ES, FS or GS may have lost its RPL |
| bases | 2 × u64 | of FS and GS |

### The flags mask

The low half has the RFLAGS bits the generator says are defined at the end: CF 0x1, PF 0x4, AF 0x10, ZF 0x40, SF 0x80, DF 0x400, OF 0x800. A bit it leaves out is one that the SDM or the APM leaves undefined after the snippet, or that the two processors set differently. The recorded RFLAGS has the bit all the same; it is what this processor did, not architecture. The mask is for the end of the whole case; it says nothing about the flags between its instructions. It is a claim by the generator, not a measurement, and in places it is wider or narrower than the manuals (plan 52 lists where).

The high half has the x87 status word bits to *ignore*, shifted left by 16: the condition codes C0, C2 and C3 where the last x87 instruction leaves them undefined.

### What to be careful with

- In 32-bit code r8 to r15 and the upper halves of the other registers are not architectural. The files have what the processor kept there: zero above a 32-bit result, and otherwise the starting value.
- The file does not name the processor it was recorded on; `hack/hwcorpus/provenance.json` does, for each file. All are Intel Xeons. Where Intel and AMD are known to differ the case was left out or the flag masked.
- The recorder drops what is not a function of the starting state (the time stamp counter, `cpuid`) and what the vendors approximate differently.

## Opcode maps (`opcodes_<space>.bin`)

Which encodings raise #UD. There is no header. The file is a sequence of LEB128 numbers (7 bits a byte, low first, bit 7 set on all but the last). Each is a run: the low 2 bits are the outcome (0 is #UD, 1 exists, 2 is not to be compared: the vendors differ, or the recording host does not have the feature) and the rest the number of consecutive encodings that have it.

The encodings are not listed: they are enumerated in the order below, the outermost loop first. `opcode_space.py` and `opcode_map.rs` are two implementations.

`legacy64` and `legacy32`: prefix in (none, 66, f3, f2, 66 f3, 66 f2, f0); REX.W in (0, 1), only 0 in 32-bit code; map in (one-byte, 0F, 0F38, 0F3A); opcode 0 to 255; ModRM.reg 0 to 7; then the memory form, then the register form with rm 2, or with each rm from 0 to 7 for the opcodes that the whole ModRM byte selects (d8 to df, c6, c7, 0f01, 0fae, 0f1e, 0fc7). Skipped: the prefixes 26 2e 36 3e 64 to 67 f0 f2 f3 and 0f, 62, c4 and c5 in the one-byte map, and in 64-bit code 40 to 4f and d5; 0f38, 0f3a, 0f05 and 0f34 in the 0F map; the register forms of 0f01 with ModRM c0 to c7, cc to cf, d4 and d9.

`vex64` and `vex32`: map 1 to 3; opcode; pp 0 to 3; W 0, 1; L 0, 1; register form, memory form; register vvvv 0, 5; ModRM.reg 0 to 7. The prefix is C4 with R and X clear.

`evex64` and `evex32`: map 1, 2, 3, 5, 6; opcode; pp; W; L'L 0 to 3; register form, memory form; EVEX.b 0, 1; register vvvv 0, 5; ModRM.reg 0 to 7 for the groups (map 1 71 to 73, map 2 c6 and c7) and 1 for the rest; mask 0, 1; z 0, 1.

The operand is register 2 (or the rm above), or `[r15 + 0x40]`, which is `[edi + 0x40]` in 32-bit code; the instructions with a vector index use xmm4 as the index. REX, where W or r15 needs it, is after the prefix. Twelve bytes of f4 follow the ModRM and displacement, and supply any immediate.

## Single-step traces

`traces.bin` has what each instruction of a case changed, recorded with the trap flag. [Plan 52](../plans/52-formal-corpus.md), "Transitions", says how, and which steps are kept.

A *varint* has seven bits in each byte, lowest first, and bit 7 set in all but the last; it holds at most 64 bits. A *signed* varint is `2n` for n and `2n - 1` for -n: undone, `v >> 1` if `v` is even and the complement of `v >> 1` if it is odd.

| Field | Type | |
|---|---|---|
| magic | 4 bytes | `HWT1` |
| categories | u8 | |
| each | u8 length, bytes | the name of an HWC1 file |
| traces | u32 | |

and then each trace:

| Field | Type | |
|---|---|---|
| category | u8 | an index into the names |
| case | u32 | an index into that file's cases |
| fingerprint | u64 | the first eight bytes of the SHA-256 of what the case starts from: its blob, u32 entry, u64 seed, u8 number of overrides, and those as in the case (u8 register, u64 value) |
| end | u8 | 0: the case goes on after the last record. 1: the next instruction is the case's final `hlt`. 2: the last record is a fault |
| records | u32 | |
| length | u32 | bytes of the records, which follow |

### The state a trace starts in

The case's ([The starting state](#the-starting-state)), with what a process always has: TF and IF set, a mode override left out meaning 64-bit code. The selectors are 0x33 for cs (0x23 in 32-bit code), 0x2b for ss, and 0 for the rest (0x2b for ds and es in 32-bit code). A reader has the code mode from cs: a far transfer changes it.

### Records

A record changes the state. Its first byte says which of these parts follow, in this order; bit 7 is zero.

| Part | Bit | Content |
|---|---|---|
| | 0 | none: this is a *skip*, the sum of several steps, and says nothing about one instruction |
| rip | always | signed varint, added to rip |
| general registers | 1 | varint mask of the changed ones, then per register a signed varint, added to it |
| RFLAGS | 2 | varint, exclusive-ored |
| memory | 3 | varint number of runs, each a varint address, varint length and the new bytes |
| extended state | 4 | u8 of parts, then those present (below) |
| undefined | 5 | varint: bits 0 to 15 are RFLAGS bits and bits 16 to 30 FSW bits 0 to 14 that the manuals leave undefined after this step; bit 31 says that the whole result is, and only rip and the fault are to be compared |
| fault | 6 | u8 vector, varint error code (0 for an exception that has none), and for a page fault varint CR2 |

| Extended part | Bit | Content |
|---|---|---|
| MXCSR | 0 | varint, exclusive-ored |
| opmasks | 1 | u8 mask of the changed ones, a varint value each |
| vectors | 2 | varint mask of zmm0 to 31, then for each a u8 mask of its 8-byte lanes and the new value of those |
| x87 | 3 | u16 control word, u16 status word, u8 abridged tag word, u8 mask of the changed registers and their 10 bytes. The registers are the physical ones, R0 to R7, not ST(0) to ST(7) |
| selectors | 4 | u8 mask in the order es, cs, ss, ds, fs, gs, and a u16 each |

Additions wrap at 64 bits. An address is one the program used, so with a code alias two of them can be the same byte. No run crosses a page.

After a record TF is set again, whatever the record says of it: the recorder sets it before every step. So `pushf` stores it, and a `popf` or `iret` that clears it does so only in its own record. RF is in the image of a fault and of the trap after an iteration of a repeated string instruction. Where the undefined flags are marked, the recorded value is what this processor gave, and the next step starts from it.

A step is one instruction, whose bytes are in memory at rip, with these exceptions: a repeated string instruction makes a step of each iteration, and rip stays on it until the last; a load of ss puts the trap off, so its step has the next instruction in it too; a scatter that was interrupted by a page the recorder had closed is one step.

## Tables

One instruction over many inputs: all of them where the space is small, a cross product of chosen values where it is not. Every input's result went into a hash, and most tables also keep every result, so that they can be used without an x86 host. `data/tables.txt` says what the tables are, `data/tables.bin` has the hashes and the results. What they cover is in plan 52, "Tables".

`tables.txt` is text, for a reader in any language. First `host`, the processor that recorded the file as `provenance.json` names it, and the named lists of values, one per line: `set NAME V V V ...`, the values in hexadecimal. Then a paragraph per table, separated by blank lines, of `key value` lines:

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

### Inputs

An axis is `START:STEP:COUNT` (hexadecimal, hexadecimal, decimal: the values START + k * STEP) or `@NAME`, a list. Input number n is written in mixed radix: going through the operands and through each one's axes in the order of the file, the axis takes its value number n mod COUNT, and n becomes n div COUNT. An operand is the OR of its axes' values, cut to its width.

### Lanes

Execution number g takes inputs g * L to g * L + L - 1, input g * L + e in element e of each `each` operand. An operand marked `once` has one value for the whole execution, that of input g * L; for an output that is one value for all L inputs (a mask register, or the MXCSR flags of all elements together).

### Outputs

The record of an execution is its outputs in order, each `each` output as L elements, little-endian and without padding. MXCSR's sticky flags and FSW are cleared before every execution (`mxcsr` is an input; `fninit` precedes the x87's), so the flags are those of this input alone. Where `rflags` is an output and not an input, the flags an execution started with are not recorded: they are what the recorder's loop left, and a flag the instruction does not write (all of them, if it faults) still holds that.

### Hashes

AND every output with its mask, concatenate the records of a block's B/L executions, pad with zeros to a multiple of 8 bytes and read little-endian 64-bit words w. From h = CBF29CE484222325h, for each w: h = (h XOR w) * 9E3779B97F4A7C15h mod 2^64, then h = h XOR (h >> 32). The hash is the low 32 bits of h.

### Results

The outputs before masking, so with what the host left in undefined bits: for each output in order, for each byte of its width from the lowest, that byte for every input (or every execution if `once`). They are packed as: a count of literal bytes, those bytes, a match length and, unless that is 0, which ends the data, a distance; a match repeats bytes from that far back in the output and may overlap itself. The numbers are LEB128.

## Decode maps

To be written with the format (plan 52, "Decoding").

## Footprints

To be written with the format (plan 52, "Footprints, alignment checks and fault priority").

## Litmus tests

To be written with the format (plan 52, "Memory ordering and self-modifying code").

## Integer forms (`integer.bin`)

One instruction with many inputs, a few hundred thousand of them. The file starts with `HWI1` and is written by `hack/hwcorpus/integer.py`; `integer.rs` reads it. An input costs about ten bytes: the starting state is computed, and only what changed is stored. As above, all numbers are little-endian and nothing is padded.

| field | type | |
|---|---|---|
| magic | 4 bytes | `HWI1` |
| vendor | 12 bytes | of the processor that recorded the file, from CPUID leaf 0 |
| signature | u32 | its EAX of CPUID leaf 1: family, model, stepping |
| memory seed | u32 | |
| table count | u32 | |
| tables | | each: u8 width `w`, u16 count, then that many numbers of `w` bytes |
| group count | u32 | |
| groups | | each: u8 length, the name |
| form count | u32 | |
| forms | | back to back, to the end of the file |

A form:

| field | type | |
|---|---|---|
| group | u16 | index of the name; for people |
| mode | u8 | 1 is 64-bit code, 2 is 32-bit code |
| code | u8 length, bytes | one instruction (several in the group `chain`) |
| seed | u32 | |
| first row | u32 | the number of the first row |
| row count | u16 | |
| mask | u16 | what is defined, for the rows that do not have their own |
| cells | u8 count | each: u32 address, u8 size (1 to 8) |
| columns | u8 count | each: u8 target, u16 table, u16 stride |
| record length | u32 | bytes in the rows |
| rows | | |

### An input

Row numbers count up from the first row. For row `r` every target `t` has a value: general register `t` for 0 to 15, RFLAGS for 16, and cell `t - 17` from there on. It is found so:

1. Start the generator of HWC1 (`draw()`) with the state `seed * 2^32 + r * 2^8 + t`. The value is `integer()`, or `draw() & 0x8d5` for RFLAGS. Unlike in HWC1, every value has a generator of its own, so one can be computed without the others.
2. rsp is 0x800000 instead.
3. For each column with that target, in order: the value is `table[(r / stride) mod count]`, rounding down. The last one counts.
4. In 32-bit code, registers are cut to 32 bits (r8 to r15 too).

RFLAGS then has bit 1 and IF set besides. Vector and x87 state are not part of these cases.

Memory below 4 GiB is less than HWC1's:

| linear address | | at the start |
|---|---|---|
| 0x400000 to 0x40ffff | read, write, no execute | the first 0xf000 bytes drawn, then zeros |
| 0x7ff000 to 0x800fff | read, write, no execute | drawn |
| 0x1000000 to 0x1003fff | read, write, execute | 0xF4 (`hlt`) but for the code, at 0x1000200 |

The drawn bytes are the same for the whole file: one generator, started with `memory seed * 2^32 + 0xff`, gives an `integer()` for each 8 bytes, the first range and then the second. The cells of a row are written over them in order, the low bytes of each value.

Everything else is as for HWC1: ring 3, the segments, the control registers, how a fault in the upper half is reported (Linux does it from 0x7ffffffff000 on, a page before the end of the lower half).

### A row

The instruction runs once. It ends at a `hlt` (wherever a jump went: the code pages are full of them) or at an exception. The row holds, in this order:

| field | type | present if the header has |
|---|---|---|
| header | u8 | |
| mask | u16 | 0x80 |
| vector, error code, CR2 | u8, LEB128, LEB128 | 0x20: it ended in an exception. CR2 only for vector 14 |
| rip | LEB128 | 0x10 |
| RFLAGS | LEB128 | 0x08 |
| register count | u8 | the low three bits are 7; otherwise they are the count |
| registers | | each: u8 number, u8 byte mask, and the new value of each byte in the mask, lowest first |
| memory | u8 count | 0x40. Each: LEB128 address minus 0x400000, LEB128 length, the bytes at the end |

rip is stored as its exclusive or with where it would be anyway: the end of the instruction, or for an exception its start. **At a `hlt` it is the address of the `hlt`**, not one past it as in HWC1. RFLAGS is stored as its exclusive or with the starting value, without RF. Bytes and registers that are not listed are unchanged. Every byte that is listed changed.

The mask has the arithmetic flags that both manuals define after this instruction with this input, and in bit 1 whether they define its registers and memory: that is clear for `bsf` and `bsr` of zero, `shld` and `shrd` of 16 bits by more than 16, `bswap` of 16 bits, and a `popa` that faults half way. Bit 5 says the same of bits 63:32 of rcx, rsi and rdi: clear for a repeated string instruction with a 67 prefix in 64-bit code that has no element to do or faults on the first. Intel's processors clear the upper halves even then; AMD's leave them. The bits of RFLAGS outside 0x8d5 are always defined. After an exception all flags are, whatever the mask says of them; bits 1 and 5 still count. What is not defined is recorded all the same: it is what this processor did.

## Floating point

`varint` is LEB128 as above, `string` is a u8 length and UTF-8. A number of the 80-bit format is 10 bytes.

### HWF1: operations as tables (`float_arithmetic`, `float_conversions`, `float_functions`, `float_x87`)

A table is one function: for each case (a tuple of operands) and each mode (a control word) the result and the exception flags. With it go the instruction forms that computed exactly that on the processor.

The file is `HWF1`; a u16 count of operand sets, each a u32 length and its bytes; a u16 count of tables, each a string name, a u32 length and its bytes.

An operand set:

| field | type | |
|---|---|---|
| arity | u8 | 1 to 3 |
| sizes | u8 each | bytes of a value of each operand |
| lists | per operand: u16 count, the values | |
| explicit count | u32 | |
| explicit | | rows, a value of each operand |

The cases are the product of the lists, the last operand changing fastest (none if the lists are empty), then the explicit rows.

A table:

| field | type | |
|---|---|---|
| operand set | u16 | |
| result size | u8 | bytes; 0 if there are only flags |
| status kind | u8 | 0 none, 1 the low six bits of MXCSR, 2 the x87 status word without TOP |
| compared | u16 | the status bits that both vendors define; the recorded status has the others too |
| modes | u8 count, u32 each | MXCSR, or FCW with status kind 2. Every exception is masked |
| forms | u16 count | each: string name, u16 length, code, u8 lanes, u8 rounding, u8 quiet |
| streams | one per mode | |
| unmasked groups | u16 count | |

What the operands are: operand 0 is the first source, 1 the second and 2 the third (for a fused operation, a×b+c whatever register each is in; for `vfixupimm`, the destination, the source and the table). For x87 0 is ST(0) or the value loaded or stored, 1 is ST(1) or the memory operand. A compare has as its result all ones or zero, also where the instruction writes an opmask bit. The compares into RFLAGS have two bytes: OF, then the byte `lahf` stores (SF, ZF, AF, PF, CF, with bit 1 set). A name ends in the immediate operand, if there is one, before the `_`. The operands of `addsub`, `hadd`, `hsub`, `dp`, `fmaddsub` and `fmsubadd` are whole 128-bit vectors.

A stream is u8 reference, u8 kind, u32 entry count, u32 length, and the entries. It starts from the results and flags of the mode `reference`, or from zeros (0xff), and each entry changes one case: a varint, how many cases to skip since the last entry, then

- kind 0: a varint to xor to the status, and the result, raw;
- kind 1: a varint `t`. The result is increased by the signed number `t >> 1` stands for (n even: n/2; odd: -(n+1)/2), modulo 2^(8×size). If `t` is odd, a varint to xor to the status follows.

A form handles `lanes` cases at a time, and the status word it leaves is the OR of theirs. `rounding` 0 to 3 is an embedded rounding mode (the result is the one of the mode that has it in place of MXCSR's), 0xff none. A `quiet` form (`{er}`, `{sae}`) leaves the flags alone. Its code is a loop that may be put anywhere: rsi, rdx and rcx point at the arrays of the operands, r8 at the control word, r9 has the number of vectors, results go to rdi and a u32 status per vector to rbx; it ends in `hlt`. An 80-bit value takes 16 bytes of an array, any other its size.

An unmasked group is u16 form, u8 sink, u8 preloaded, u16 length and code (the same without the loop and the stores), u16 count, and the cases: u16 start, u16 stride, u8 mode, u8 masks, u8 status. The lanes hold the cases `start + n×stride` modulo the number of cases. `masks` replaces the six mask bits of the mode's MXCSR. `status` has the flags afterwards, and 0x40 if the instruction raised #XM. The destination is then as it was: `sink` 0 zmm0, 1 k1, 2 rax, 3 RFLAGS; before the instruction every byte of the first three is 0xa5 and RFLAGS has ZF and PF, except that zmm0 holds the operand `preloaded` (0xff none) with zeros above. Without #XM it holds the table's result.

### HWI1: x87 register stacks (`float_images`, `float_wrapped`)

Not the format of `integer.bin`, which has the same magic: go by the name of the file.

`HWI1`; a u16 count of values and the values, 10 bytes each; a u16 count of memory operands and those, 10 bytes each; a u16 count of groups. A group is a string name, what to compare, u16 code length, u16 case count, the code, and the cases. What to compare is three pairs of u16 FSW bits and u8 bits of the byte `lahf` stores: the third is for a case whose FSW afterwards has IE, DE or ZE raised and not masked, else the second for one with IE raised or a quiet NaN in ST(0), else the first. The bits left out are undefined, or the recording host does not do what the manuals say.

| field | type | |
|---|---|---|
| FCW, FSW | u16 each | |
| in use | u8 | a bit for each physical register that is not empty |
| registers | 8 u8 | indices into the values, by physical register |
| memory | u8 | index into the memory operands |
| FSW, tag word | u16 each | afterwards; the full tag word as fnsave stores it |
| changed | u8 | a bit for each physical register whose contents changed |
| contents | per bit | u8 index into the values, or 0xff and 10 bytes |
| flags | 2 bytes | OF, then the byte `lahf` stores |
| memory changed | u8 | 1: the 10 bytes at the operand follow |

FCW does not change. The code is a loop of `frstor [rsi]`, `cmp r9, r9`, the instruction with `[rdx]` as its memory operand, and `fnsave [rdi]`. The instruction pointers in the image are not recorded.

## Vector forms (`vector_*.bin`)

One instruction with several starting states, in a few dozen bytes a case. `vector_runner.c` records them, `vector.rs` replays them and `vector.py` drives both.

| field | type | |
|---|---|---|
| magic | 4 bytes | `HWV1` |
| processor | 3 × u8 | family, model, stepping the recording processor reports. Two processors can report the same ones; `hack/hwcorpus/provenance.json` says which one it was |
| section count | u16 | |
| sections | | each: u8 length and the name, a mnemonic; u32 row count; u32 bytes; the rows |

A row:

| field | type | |
|---|---|---|
| code | u8 length, bytes | exactly one instruction |
| flags | u8 | bit 0: 32-bit code, otherwise 64-bit; bit 1: the x87 state is drawn; bits 2 and 3: number of registers set; bit 4: a vector register is shaped |
| registers | | each: u8 general register, i32 value, sign-extended to 64 bits |
| shaped | | if bit 4: u8 vector register, u8 shape |
| seed | u32 | |
| state count | u8 | |
| results | | one for each state |

State `i` starts from seed + `i`. A case is the instruction alone, in ring 3 as in [The environment](#the-environment), and its address is not part of the data: no instruction here depends on it.

### The starting state of a vector form

`draw()`, `integer()` and `BOUNDARIES` are those of HWC1. In this order:

1. `pool`: 4 × `integer()`.
2. The 16 general registers, `integer()` each, rsp included.
3. RFLAGS: `draw() & 0x8d5`.
4. MXCSR: `d = draw()`; 0x1f80 if `d` is odd, else bits 31:16 of `d`.
5. k0 to k7. `p = draw() mod 8`: 0 for 0; all ones for 1; `1 << (draw() mod 64)` for 2; `draw() & draw()` for 3; `draw() | draw()` for 4; `draw() & 0xff` for 5; `draw()` for 6 and 7.
6. zmm0 to zmm31: `shape = draw() mod 12`, then `fill(shape)`. For the shaped register that draw is made and discarded, and the row's shape is used.
7. The window: 16 lines of 64 bytes from 0x404e00, each `draw() mod 12` and `fill`.
8. If the x87 state is drawn: TOP is `draw() mod 8`, the abridged tag word the low byte of `draw()`; then for each *physical* register from 0: `fill(draw() mod 12)`, of which the first 8 bytes are the mantissa, and the low 16 bits of `draw()` as sign and exponent. Otherwise it is as after `fninit`. The control word is 0x37f in both cases, and the status word has only TOP.

Then the row's registers are set, and in 32-bit code every general register is truncated to 32 bits.

`fill(shape)` makes 64 bytes. "By nibbles" means that a new `draw()` is made for every 16 lanes and lane `i` takes its bits `4(i mod 16)` and up.

| shape | |
|---|---|
| 0 | 8 × `draw()` |
| 1, 2, 3 | byte, word, doubleword lanes from `BYTES`, `WORDS`, `DWORDS` by nibbles |
| 4 | 8 × `integer()` |
| 5 | `w = 1 << (draw() mod 4)`; lanes of `w` bytes, each `draw() mod (16w + 3)`: counts up to and past twice the width |
| 6 | `p = draw() mod 8`, `b = 8 << (draw() mod 4)`; the low quadword is `draw() mod b` for `p` under 3, `b + (draw() mod 3) - 1` for `p` under 7, else `integer()`; then 7 × `draw()` |
| 7 | `w = 1 << (draw() mod 4)`; lanes of `w` bytes, each the low bytes of `pool[n]`, `n` being two bits of a draw: a new one for every 32 lanes, lowest bits first |
| 8 | 8 × `draw()`, then `keep = draw() & draw()`: byte `i` is zero unless bit `i` of `keep` is set |
| 9 | bytes by nibbles: `n` is `'a' + (n mod 4)`, 15 is zero |
| 10 | all ones if `draw()` is odd, else zero |
| 11 | one `integer()` in all 8 quadwords |
| 12 | 16 doubleword indices: `d = draw()`; if `d mod 4` is 0 and this is not the first, a copy of index `(d >> 2) mod i`; else `((d >> 2) mod 112) - 56` |
| 13 | 8 of them, sign-extended to quadwords |
| 14 | 8 of them (all drawn first), zero-extended from 32 bits, with the low half of `draw()` as the upper half |

    BYTES   00 01 02 07 08 0f 10 3f 40 7e 7f 80 81 aa fe ff
    WORDS   0000 0001 000f 0010 007f 0080 00ff 0100 7ffe 7fff 8000 8001 ff7f ff80 fffe ffff
    DWORDS  00000000 00000001 0000001f 00000020 00007fff 00008000 0000ffff 00010000
            7ffffffe 7fffffff 80000000 80000001 ffff7fff ffff8000 fffffffe ffffffff

The two pages from 0x404000 are zero outside the window. `vector_runner --derive-hash` prints an FNV-1a hash over 64 states, and the test `state_derivation_matches_the_recorder` says over which bytes.

### The result of a vector form

| field | type | |
|---|---|---|
| outcome | u8 | 0xff: completed, rip is after the instruction. Otherwise the vector of its fault, with rip at the instruction; only 13 occurs, with error code 0 |
| parts | u8 | which of the following there are, by bit |
| 0: vectors | u8 count | each: u8 register, u8 form, bytes |
| 1: masks | u8 count | each: u8 register, u8 size, the low bytes; the rest is zero |
| 2: general registers | u8 count | the same |
| 3: RFLAGS | u16 | the six arithmetic flags |
| 4: memory | u8 count | runs, each: u16 offset in the window, u8 length, the bytes |
| 5: x87 | | u16 control word, u16 status word, u8 abridged tag word, u8 bitmap of the *physical* registers that changed, 10 bytes for each |

A size `n` stands for 0, 1, 2, 4, 8, 16, 32 or 64 bytes. The form of a vector is a size in bits 2:0 with bit 3 set if the rest of the register is zero and clear if it is as before; or 0x10, and then a u16 bitmap of the doublewords that changed and those doublewords.

What is not listed is unchanged, and that is part of the expectation: all 32 vectors, the masks, the general registers, the six flags, MXCSR, the x87 state and both pages. The recorder refuses a row that writes outside the window, changes MXCSR or ends in any other exception. There is no mask of undefined flags, because every instruction here defines the ones it writes.
