# Hardware corpus: instruction and program tests recorded on real silicon

**Status:** implemented. 11,726 cases in 17 categories (`crates/uemulator/src/cpu/hwcorpus/`), each run on the interpreter and on the JIT, and every one matches the hardware. The 667 x87 and long-double cases that once failed against the f64 x87 pass on the exact 80-bit one (below).

The other instruction tests take their expected values from scalar models written next to them, and the differential tests (08) compare the JIT with the interpreter. Neither catches a misreading of the manual that the model's author shares. The corpus takes its expectations from an x86 CPU instead: snippets and compiled C programs run natively, the full architectural state afterwards is recorded, and each case becomes a unit test that replays the same start on the emulator and compares everything.

The generators were written from the SDM and the APM alone, without reading the emulator's code, so they test what the manuals say rather than what the code does. Running them found about two dozen emulator bugs, listed below and fixed in the same change.

## How a case is made

`hack/hwcorpus/` (see its README for the commands):

- `gen.py` drives the categories (`categories_int.py`, `categories_vec.py`, `categories_misc.py`, `programs.py`). A snippet category is a list of `Case`s: assembly text, a seed for the starting state, register overrides, and which RFLAGS (and FSW) bits the comparison may look at. `Flags` tracks the flags an instruction leaves undefined: those bits are left out, because Intel and AMD set them differently and the emulator models AMD.
- Snippets are assembled with clang, one ELF section per case, so a snippet the assembler rejects is dropped alone. `programs.py` compiles `programs/kernels.c`, 31 freestanding kernels (sorting, CRC, SipHash, SHA-256, base64, UTF-8, bignums, matrix math, a hash table, a bytecode VM, image filters, long double, ...), with gcc and clang at 15 optimization and ISA levels (-O0 to -O3 and -Os, x86-64-v2/v3/v4, znver4). Each build links into one flat image at `CODE_BASE`, with a `call kernel; hlt` stub per kernel.
- `runner.c` and `enter.S` run a case on the host. The code is mapped at 0x1000000, 1 MiB of scratch at 0x400000 and a stack below 0x800000, all at fixed addresses. The runner loads every GPR, RFLAGS, the x87/SSE image, zmm0-31 and k0-7 from the seed and jumps in. The closing `hlt` is #GP in user mode and arrives as SIGSEGV. The handler reads the registers and the xsave area out of the signal frame, honouring XSTATE_BV, and `siglongjmp`s back. A 2 s timer catches runaway code. The record holds the stop (halted or the fault vector and error code), `rip`, each changed GPR, RFLAGS, MXCSR, the x87 state if it changed, each changed zmm and k, and, for scratch, the stack window and the code, a hash plus the changed byte runs.
- The starting state comes from splitmix64 over the seed. `State::derive` in `hwcorpus/mod.rs` re-derives it bit for bit; `state_derivation_matches_the_recorder` checks it against a hash the runner prints (`runner --derive-hash`). Values are biased to the interesting ones: zeros, ones, sign and boundary bits, denormals, infinities, NaNs and the indefinite.
- `write_corpus` writes `data/<category>.bin` (format `HWC1`: blobs, then per case its name, source, blob, entry, seed, overrides, flags mask and the expected record) and `<category>.rs`, with one `#[test]` per case.

`Corpus::check` replays a case through `testkit::Harness`, once with the interpreter and once with the JIT. It sets CR4 for SSE and XSAVE, sets XCR0 to everything supported, and loads the same derived state. A failure prints the source, the starting values of every register and memory operand the source names, and each difference, per engine.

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

## Known failures

`hack/hwcorpus/known_failures.txt` lists the cases the emulator fails by design. `gen.py --tests-only` writes each one as `#[ignore = "known: <reason>"]`, and `cargo test --release -p uemulator --lib hwcorpus -- --ignored` runs them. It is empty: its 667 entries, all from the f64 x87, were removed when the x87 became exact. A new entry needs a reason key in `KNOWN_REASONS` (`hwcorpus.py`).

## Regenerating

Re-recording needs an x86_64 Linux host with AVX-512, GFNI, VAES, VPCLMULQDQ and AVX-VNNI, plus clang, gcc and binutils. The recorded data does not depend on the host model as long as those features are present, except for the undefined flags and transcendentals the generators already leave out. A new category needs a `mod` line in `hwcorpus/mod.rs`. After a fix makes a known failure pass, delete its line from `known_failures.txt` and run `gen.py --tests-only`.
