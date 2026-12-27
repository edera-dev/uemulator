# Hardware corpus: instruction and program tests recorded on real silicon

**Status:** implemented. 58,077 cases (`python3 hack/hwcorpus/coverage.py --counts` lists the categories in `crates/uemulator/src/cpu/hwcorpus/`), each run on the interpreter and on the JIT, and every one matches the hardware but those in `known_failures.txt`; and a map of which encodings are #UD over the whole opcode space. The 667 x87 and long-double cases that once failed against the f64 x87 pass on the exact 80-bit one (below). The other kinds of recordings, and most of the newer categories, are described in [plan 52](52-formal-corpus.md).

The other instruction tests take their expected values from scalar models written next to them, and the differential tests (08) compare the JIT with the interpreter. Neither catches a misreading of the manual that the model's author shares. The corpus takes its expectations from an x86 CPU instead: snippets and compiled C programs run natively, the full architectural state afterwards is recorded, and each case becomes a unit test that replays the same start on the emulator and compares everything.

The generators were written from the SDM and the APM alone, without reading the emulator's code, so they test what the manuals say rather than what the code does. Running them found about two dozen emulator bugs, listed below and fixed in the same change.

## How a case is made

`hack/hwcorpus/` (see its README for the commands):

- `gen.py` drives the categories (`categories_int.py`, `categories_vec.py`, `categories_misc.py`, `categories_user.py`, `programs.py`, `sweep.py`). A snippet category is a list of `Case`s: assembly text, a seed for the starting state, register overrides, and which RFLAGS (and FSW) bits the comparison may look at. `Flags` tracks the flags an instruction leaves undefined: those bits are left out, because Intel and AMD set them differently and the emulator models AMD.
- Snippets are assembled with clang, one ELF section per case, so a snippet the assembler rejects is dropped alone. `programs.py` compiles `programs/kernels.c`, 31 freestanding kernels (sorting, CRC, SipHash, SHA-256, base64, UTF-8, bignums, matrix math, a hash table, a bytecode VM, image filters, long double, ...), with gcc and clang at 15 optimization and ISA levels (-O0 to -O3 and -Os, x86-64-v2/v3/v4, znver4). Each build links into one flat image at `CODE_BASE`, with a `call kernel; hlt` stub per kernel.
- `runner.c` and `enter.S` run a case on the host. The code is mapped at 0x1000000, 1 MiB of scratch at 0x400000 and a stack below 0x800000, all at fixed addresses. The runner loads every GPR, RFLAGS, the x87/SSE image, zmm0-31 and k0-7 from the seed and jumps in. The closing `hlt` is #GP in user mode and arrives as SIGSEGV. The handler reads the registers and the xsave area out of the signal frame, honouring XSTATE_BV, and `siglongjmp`s back. A 2 s timer (of CPU time) catches runaway code. The record holds the stop (halted or the fault vector and error code), `rip`, each changed GPR, RFLAGS, MXCSR, the x87 state if it changed, each changed zmm and k, and, for scratch, the stack window and the code, a hash plus the changed byte runs.
- The starting state comes from splitmix64 over the seed. `State::derive` in `hwcorpus/mod.rs` re-derives it bit for bit; `state_derivation_matches_the_recorder` checks it against a hash the runner prints (`runner --derive-hash`). Values are biased to the interesting ones: zeros, ones, sign and boundary bits, denormals, infinities, NaNs and the indefinite.
- `write_corpus` writes `data/<category>.bin` (format `HWC1`: blobs, then per case its name, source, blob, entry, seed, overrides, flags mask and the expected record) and `<category>.rs`, with one `#[test]` per case.

`Corpus::check` replays a case through `testkit::Harness`, once with the interpreter and once with the JIT. It sets CR4 for SSE and XSAVE, sets XCR0 to everything supported, and loads the same derived state. A failure prints the source, the starting values of every register and memory operand the source names, and each difference, per engine.

## Covering every encoding

Three things look at the instruction set as a whole rather than at a list somebody wrote:

- **The opcode map** (`opcode_map.py`, `hwcorpus/opcode_map.rs`, `data/opcodes_*.bin`). `opcode_space.py` enumerates every opcode of every legacy, VEX and EVEX map with each mandatory prefix, W, vector length, ModRM.reg, memory and register operand, vvvv use, mask, zeroing and broadcast, in 64-bit and in 32-bit code. The host runs each once to see whether it is #UD, and the emulator has to agree. `opcode_map.py` says which encodings are not compared: Intel-only extensions must be #UD instead, as on a Turin, and AMD-only ones have no answer on the recording host.
- **The sweeps** (`sweep.py`). Each form the survey finds that user mode can run gets a case with random operands: registers, addressing modes, immediates, masks, and MXCSR and FCW. One case per form is kept for 64-bit code and for legacy 32-bit code; for VEX and EVEX in 32-bit code, one per opcode, as only the decoding differs. There is a `#[test]` per mnemonic (`Corpus::check_range`). The source in the data file is the disassembly; the bytes are the case's blob.
- **Hunting** (`hunt.py`, `hwcorpus/hunt.rs`). `hunt.py sweep64 --seed 7 --repeats 20` records as many fresh cases as wanted under `target/` and replays them, printing the failures by form. The committed seed only pins what hunting found; run it with a new seed after changing an executor or the decoder.

What a sweep leaves out is listed at the top of `sweep.py`: results that are not a function of the starting state (`rdtsc`, `cpuid`), reciprocal and transcendental approximations, control flow (`flow`, `system` and `faults` have it), encodings Intel and AMD define differently (`vendor_specific`), and page faults at addresses that depend on the recorder's process.

`OVERRIDE_MODE` runs a case at CPL 3, in 64-bit code or in a compatibility-mode segment. The emulator then gets the recorder's environment (`environment.rs`): user page tables with only the case's pages mapped, NX data, flat segments, and an IOPL and I/O bitmap that allow nothing. That is what makes faults comparable: error codes, CR2, and what was or was not written before one.

## Categories

| category | cases | what |
|---|---|---|
| alu | 1133 | two- and one-operand ALU instructions, lock prefixes, flag chains and carries |
| shifts | 846 | shifts, rotates, double shifts and the BMI2 shifts at boundary counts |
| muldiv | 480 | multiplies, divides (including #DE), mulx and sign extensions |
| bits | 564 | bit tests, scans, counts, bswap, movbe and crc32 |
| bmi | 380 | BMI1/BMI2 bit manipulation and the ADX carry chains |
| moves | 829 | cmov/setcc, extensions, register merging, exchanges, lea and the stack |
| strings | 313 | string instructions with rep prefixes in both directions |
| flow | 200 | branches, loops, calls, returns, jump tables and recursion |
| sse_int | 584 | SSE2 through SSE4.2 integer instructions, and misaligned operands |
| sse_fp | 515 | SSE floating point under every MXCSR rounding, FTZ and DAZ setting |
| crypto | 342 | AES, PCLMULQDQ, SHA, GFNI and the SSE4.2 string compares |
| avx | 1227 | AVX, AVX2, FMA, F16C and AVX-VNNI at 128 and 256 bits |
| avx512 | 1390 | AVX-512 with write masks, broadcasts, embedded rounding, opmask instructions, gathers and scatters |
| lanes | 343 | VEX and EVEX forms whose immediate or data crosses 128-bit lanes |
| x87 | 882 | x87 arithmetic, conversions, comparisons, BCD and stack faults under every precision and rounding control |
| mmx | 302 | MMX arithmetic and its aliasing of the x87 register stack |
| faults | 1193 | every kind of memory access across the end of mapped memory, to read-only and to non-canonical addresses; alignment; partial progress of string instructions, gathers and masked moves |
| system | 1069 | privileged instructions, I/O and system registers from user mode, segment loads, far transfers, flags a program may change, the trap flag, #DE and FS and GS bases |
| addressing | 1594 | every ModRM and SIB form with address-size and segment prefixes, 16-bit addressing, and rip-relative operands |
| state | 424 | fxsave, xsave and their kin, x87 environment images and MXCSR |
| sweep64, sweep32 | 13256, 7017 | every legacy encoding, in 64-bit and in 32-bit code |
| sweep_vex, sweep_vex32 | 2375, 729 | every VEX encoding, and every VEX opcode in 32-bit code |
| sweep_evex, sweep_evex32 | 4905, 651 | every EVEX encoding, and every EVEX opcode in 32-bit code |
| programs | 1395 | real-world C kernels (sorting, hashing, SHA-256, base64, bignums, matrix math, a bytecode VM, ...) as gcc and clang compile them at -O0 through -O3 for x86-64-v1 through v4 and znver4 |

Transcendentals (fsin, fpatan, f2xm1, ...) are not recorded: Intel and AMD approximate them differently, so one vendor's results are no oracle for the other.

## Bugs found and fixed

The recording host was an Intel Xeon; the emulator models an AMD Turin. Every fix below is one where both vendors' manuals agree with the hardware result.

- VEX.256 `vblendps`, `vblendpd`, `vshufpd` and `vmpsadbw` gave the upper lane the low lane's immediate bits. EVEX `vshufpd` did the same for lanes 1-3 (`avx::upper_lane_immediate`, `LaneSpec::immediate_bits_per_lane`).
- `maskmovdqu` and `vmaskmovdqu` raised #UD.
- Masked EVEX unpacks, packs, `pshufb`, `palignr` and `vpermilps/pd` with an immediate, given a memory source, skipped loading the source elements the write mask disabled. Those elements feed other result elements (`crosses_elements`, `OpShape::crossing`).
- `vpshldv`/`vpshrdv` took the shift counts from vvvv and the partner from r/m: the other way round.
- `vcvtsd2ss` and `vcvtss2sd` (EVEX) zeroed or misread the bits beside the element (`fp_scalar_resized`).
- `vfixupimmss/sd` took the upper bits from the destination instead of src1. The QNaN(src) response kept a non-NaN source's exponent instead of forcing it to all ones. Denormal sources raised DE, which vfixupimm never does.
- `vgetmant` of ±0 gave 0 instead of 1.0. Interval [1/2, 2) went by the leading fraction bit instead of the exponent's parity (-1.5 gave 0.75, not 1.5). Sign control 11 did not reject negatives.
- `vreduce` raised DE and UE, and PE from the intermediate rounding. It subtracted under MXCSR rounding instead of the immediate's, giving +0 where hardware gives -0.
- `vscalef`: a floor(src2) whose exponent is above the fraction width shifted by a negative amount, so 2^25-scale counts were treated as 0 (and would panic in a debug build). A denormal src2 raised DE, which the SDM reserves for src1.
- Masked-out elements of a partly masked 128-bit lane, and a masked-out scalar, still raised MXCSR flags (`exec_lane_wise` now computes such a lane once per enabled element).
- A NaN operand did not hide a denormal one's DE (SDM vol. 1 table 4-11; QEMU differs, and the old unit test pinned QEMU). Conversions to integer raised DE. sqrt of a negative denormal raised DE beside IE.
- An unmasked pre-computation exception (IE, DE or ZE) still recorded PE, UE and OE from the other elements (`fp_commit`, SDM vol. 1 11.5.1).
- `vcvtps2ph` of a denormal single did not raise DE.
- `minps`/`maxps` with a NaN operand returned src2 unflushed under DAZ.
- FMA chose the NaN to return in encoding order instead of the order the form names its multiplicands and addend.
- `vpexpandw/b` from memory with more than eight bytes enabled in a partial lane panicked the library (a 14-byte read). A partial lane is now read an element at a time.
- `fcomi`/`fucomi` left OF, SF and AF alone instead of clearing them.
- `fxtract`, `fbld` and `fbstp` raised #UD (now exact on the 80-bit values).
- The x87 computed in host f64 and raised no exceptions: results lost the 64-bit significand and ignored precision control, FSW never showed IE, DE, ZE, OE, UE, PE or SF, stack overflow and underflow did not push the indefinite, constants were rounded to f64, and `fld` of a denormal did not set DE. 667 cases failed for this, the 23 `long_double` programs among them. The x87 is now exact on the 80-bit values with every exception (`cpu/x87_float.rs`, 03 "State"). Two orderings came from the hardware rather than the manuals' text: a denormal memory operand's DE gives way to a NaN in the other operand, and a denormal divided by zero is ZE alone.

The opcode map, the sweeps and the user-mode categories found these:

- **Encodings that should not exist.** VEX and EVEX encodings with an unused vvvv, a wrong W or length, a mask, zeroing or broadcast the instruction does not have ran instead of raising #UD; so did `movnti`, `xgetbv`, `xsetbv`, the xsave family and the fences under prefixes that mean nothing there. `vector_forms.rs` now lists every VEX and EVEX form that exists, and `prefixes_exist` (`decode.rs`) the legacy ones.
- **Encodings that should.** EVEX in 32-bit code, `int1`, `lss`/`lfs`/`lgs` in 64-bit code, `vextractps` with W1, and embedded rounding on `vcvtdq2pd` and `vcvtudq2pd` were #UD. VEX and EVEX instructions moving a general register ignore W outside 64-bit code.
- **66 with REX.W** on push, pop, pushf and popf means 8 bytes, not 2. `pause` with REX.B exchanged r8 and rax. `cmpxchg` with a register destination cleared its bits 63:32 when the compare failed.
- **32-bit code reaches only registers 0-7**: `vzeroupper`, `vzeroall` and the xsave family touched all sixteen, and the Hi16_ZMM component.
- **MXCSR in xsave and xrstor** goes with either of SSE and AVX in the standard format, and with SSE alone in the compacted one.
- **Faults.** A non-canonical operand based on rsp or rbp is #SS(0), not #GP(0). A 32-byte store, `fnsave`, `fnstenv`, `fbstp` and `maskmovdqu` wrote their first bytes before the page fault on the later ones, and x87 loads reported the wrong CR2. A fault in the middle of `rep cmps`/`scas` left the last compare's flags; hardware restores those from before the instruction. A gather that faults on its first element leaves the destination alone, and one that completes any zeroes what lies above the vector length. `rep ins`/`outs` with a zero count skipped the I/O permission check. `monitor` and `mwait` in user mode are #UD, as is a `mov` with a control register that does not exist. An aligned masked move whose mask is zero does not check its alignment.
- **Floating point.** An unmasked overflow or underflow reports precision only if the result was inexact with an unbounded exponent. A `cvtpi2pd` from memory entered MMX state. `vcvtps2ph` ignored DAZ, `vfpclass` too. `vdpbf16ps` is fused. `dpps` and `dppd` pick among several NaNs differently for each lane, and raise exceptions with an empty output mask. `vrange` mishandled quiet NaNs, sign control 0 and zeros of different signs; `vgetmant` ignored sign control 3; `vscalef` reported a denormal source beside a NaN count. The 256-bit conversions between double and dword raised the low lane's precision flag before the high lane's fault.
- **State images.** `fnstenv` and `fnsave` write ones to the reserved words, and `fxsave` zeros to the padding of the registers.

`lss`, `lfs` and `lgs` with REX.W follow AMD (a 32-bit offset), so the corpus has no case for them.

## Not covered

Alignment checks (#AC) are not in these categories but in `footprint.bin` ([plan 52](52-formal-corpus.md)). Intel's results are left out, not copied, wherever the vendors differ or the manuals leave it open: undefined flags, approximations, CR2 of a masked store that straddles the end of a page, the upper halves of rsi and rdi after an `addr32 rep` with a zero count, FIP, FDP and FOP, and `cvtps2pi`'s MMX state after an unmasked exception. Ring 0 cannot be recorded from a user process; `hack/kvm/run.sh` and the unit tests cover it.

## Known failures

`hack/hwcorpus/known_failures.txt` lists the cases the emulator fails by design. `gen.py --tests-only` writes each one as `#[ignore = "known: <reason>"]`, and `cargo test --release -p uemulator --lib hwcorpus -- --ignored corpus::faults` runs them. It has one test, `faults::canonical_target`: a near jump, call or return to a non-canonical address is #GP at the branch on the recording host, before the stack changes; the emulator completes the branch and faults on fetching the target. Doing it at the branch would cost the JIT a check on every indirect one. (667 earlier entries, all from the f64 x87, were removed when the x87 became exact.) A new entry needs a reason key in `KNOWN_REASONS` (`hwcorpus.py`).

## Regenerating

Re-recording needs an x86_64 Linux host with AVX-512, GFNI, VAES, VPCLMULQDQ and AVX-VNNI, plus clang, gcc and binutils. The recorded data does not depend on the host model as long as those features are present, except for the undefined flags and transcendentals the generators already leave out. A new category needs a `mod` line and an entry in `CORPORA` in `hwcorpus/mod.rs`, and a name in `census!` in `jit/parity_tests.rs`. A new VEX or EVEX instruction needs its row in `cpu/vector_forms.rs`, or it is #UD. After a fix makes a known failure pass, delete its line from `known_failures.txt` and run `gen.py --tests-only`.
