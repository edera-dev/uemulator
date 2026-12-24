# Vector instructions on the host's vector unit

**Status:** mostly done. The lane engine (integer SSE/AVX/AVX-512 on 128-bit host lanes, plus movmsk, pinsr/pextr, insertps/extractps, pmovzx/sx, variable shifts, opmask compares, vpternlog and EVEX.b broadcasts), the host-exact floating point (arithmetic, FMA, compares, scalar and packed conversions) and AES/CLMUL run inline on the aarch64, x86-64 and WebAssembly backends, each against the interpreter (FMA only where the host has a fused multiply-add with one rounding: not on wasm; AES/CLMUL not on wasm). On every backend guest vector lanes stay in host registers across a block (`VectorCache`); x86-64 hosts with AVX2 or AVX-512 use them. What is left is under "Still open".

Before this, the JIT compiled a fixed list of SSE2 integer forms, sent all floating point through `helper_exec` (`31-host-fpu.md`'s first step only took `Cpu::exec`'s prologue off it) and every AVX and AVX-512 form through the interpreter. A guest built with `-O2 -mavx2` (glibc's string functions alone) spent most of its vector time there.

## The lane engine

`jit/vector.rs` classifies an instruction into a shared description that all three backends lower; none of them decodes x86 vector encodings on its own.

- `EvexForm` (`helpers.rs`) with `EvexKind`: lane-wise integer operations (`VectorOp`), shifts by an immediate or a count, absolute values, and `Shuffle`, a 32-entry byte table per 128-bit lane that expresses packs, unpacks, pshufd/pshufb with a constant, palignr, blends with an immediate, movhlps and the like as one generic byte permutation of two sources (`ShuffleSource`, zeroing included).
- `legacy_form`, `vex_lane_form` and `evex_lane_form` map the legacy SSE, VEX (128/256) and EVEX (128/256/512, write masks with merging or zeroing, disp8*N) encodings onto it. Anything they do not describe (EVEX.b broadcasts, embedded rounding, opmask destinations) returns `None` and keeps its old path.
- A backend commits a 128-bit lane only after everything that can still send the instruction to the interpreter, computing into spare registers first where it has to, so a fault on the memory operand or a refused lane leaves the guest registers untouched; VEX and EVEX forms zero the lanes past their length, legacy SSE keeps them.
- Memory operands go through the inline TLB (`evex_memory`): one page, aligned where the instruction requires it (#GP otherwise, in the interpreter), with an acquire `dmb` after the loads under `ordered_memory`.

Tests: `diff_lanes.rs` (every form, register and memory, masks, every vector length), `diff_evex.rs`.

## Floating point

On x86-64, and on an aarch64 host with FEAT_AFP and FEAT_FRINTTS (`jit::host_float_is_exact`), none of this section's checks are made: the host's own float instructions give x86's results and flags for every operand while its MXCSR or FPCR is the guest's (`emit_x64/host_float.rs`, `emit/host_float.rs`; `06-jit.md`, "Armed host floating point"; tests in `jit/diff_host_float.rs`). What follows is WebAssembly, aarch64 hosts without it, and code that unmasks a floating-point exception. (FMA on an x86-64 host without FMA is interpreted. Rosetta 2 raises DE for the unordered and ordered compares, predicates 3 and 7, of a denormal with a NaN, where a CPU does not; `diff_float::host_compares_flag_denormals_beside_nans` looks for that and only then lets the tests pass with it.)

The rule of `31-host-fpu.md`: the host computes only what it computes bit for bit like the soft engine (`cpu/sse.rs`), with the same MXCSR flags already set; everything else runs the whole instruction in the interpreter (`SlowAccess::Exec`). Concretely:

- Operands zero or normal. Denormals are refused (DAZ and DE would differ); for the forms that do not round (min, max, compares, cvtps2pd) NaNs are refused too (quieting, payloads and IE).
- A rounded result must be normal, strictly above the smallest normal (the soft engine decides tininess before rounding, the hosts after), and finite: no UE, OE, or FTZ difference.
- The ops that round need `MXCSR & (RC|PM|PE) == PM|PE` (`MXCSR_HOST_EXACT`): nearest rounding, the precision flag already set and masked, so an inexact result changes nothing the guest sees. The truncating conversions need only PM|PE.
- The checks compare bit patterns shifted left by one (the sign dropped), so one unsigned compare against a doubled constant (`SINGLE_MIN_NORMAL_DOUBLED`, `..._INFINITY_DOUBLED`) tests a magnitude.

Forms (`vector::float_form`, `scalar_float_form`, `convert_form`):

| Form | Encodings | Extra domain |
|---|---|---|
| add, sub, mul, div, sqrt (ps, pd, ss, sd) | legacy, VEX, EVEX with masks | the result check |
| min, max | same | NaNs refused; no MXCSR guard. On aarch64 `fcmgt` + `bsl`, on x86-64 the host's own (same operand order), on wasm a compare + `bitselect` (wasm's min/max differ on zeros and NaNs) |
| vfmadd/vfmsub/vfnmadd/vfnmsub 132/213/231 | VEX, EVEX | the destination is an operand too. aarch64 `fmla`/`fmls` on a (negated) copy of the addend; x86-64 only with the host's FMA3 (`HostVectorFeatures::fma`, never a multiply and an add); wasm by relaxed_madd where it rounds once, else exactly from ordinary operations ("The WebAssembly float path") |
| cmpps/pd/ss/sd | legacy (predicates 0-7), VEX (0-31) | NaNs refused; then all 32 predicates are one of eight relations (`CompareRelation`). EVEX writes an opmask and is not lowered |
| ucomis, comis | legacy, VEX, EVEX | eflags written directly, `LazyFlagsOp::Eflags` |
| cvtsi2ss/sd | same | the integer within 2^24 / 2^53 |
| cvt(t)ss2si, cvt(t)sd2si | same | magnitude below 2^(n-1) truncating, 2^(n-2) rounding |
| cvtss2sd, cvtsd2ss | same | cvtss2sd allows infinities; cvtsd2ss full guard and result check |
| cvtdq2ps, cvt(t)ps2dq, cvtdq2pd, cvtps2pd, cvtpd2ps, cvt(t)pd2dq | legacy, VEX, EVEX unmasked | see `Gen::float_convert`: cvtdq2ps needs the guard only for integers past 2^24; cvtpd2ps takes operands in [2^-125, 2^127) or zero |

Tests: `diff_float.rs` runs each form over operand classes (ordinary, positive, edge values, equal operands that cancel, exponent extremes, exact small integers, values around 2^23..2^63, dwords around 2^24) under five MXCSR values (reset, precision sticky, unmasked, round down, DAZ+FTZ), and checks that the steady-state cases actually stay inline (`the_float_forms_run_without_the_interpreter`, `only_min_and_max_ignore_mxcsr`). Each check in the aarch64 lowering was removed once to see a test fail; the one that survives is accepting a result equal to the smallest normal, which the soft engine does not treat as tiny for these operands either (kept for safety).

### Scalar arithmetic on aarch64

The scalar forms that round (add, sub, mul, div, sqrt, the FMAs) and the conversions have a path of their own on aarch64, `Gen::scalar_arithmetic` and `scalar_float`. The packed checks cost some 20 vector instructions around one `fadd` on a host with four vector units, so compiled scalar code (`cpu-fp` in plan 45) ran at the rate of the checks. Now:

- Element 0 is checked in general registers: `tst` of the exponent field for an operand, a biased range compare for the result. The rare outcomes (a zero, an exact zero result) are settled out of line (`FloatCheck`), the rest go to the interpreter.
- The block remembers what it checked (`ElementFacts` in `VectorCache`): element 0 of a register is not denormal, the bits above it are zero (then a host scalar operation, which zeroes them, needs no merge), and MXCSR's rounding control and precision mask are as they must be. A result is an operand of the next instruction, so most operands need no check. Any other write of the register drops its facts, an unknown instruction all of them, and a join keeps what all ways know.
- A slow path that ran the interpreter resumes behind checks it did not make. It makes them on the interpreter's result first (`Assumptions`, `Gen::resume_if`), and leaves the block when one fails.
- A clear precision flag no longer means the interpreter. Whole numbers in doubles (awk, JavaScript) never raise it, so every `addsd` and `cvttsd2si` of such a guest was interpreted. The rounding error is computed out of line (two-sum, or the residual from a fused multiply-add when the exponents rule out its underflow), and the flag is set if it is not zero.
- ucomis/comis leave the host flags live (`FlagKind::FloatCompare`), so the branch after one tests `fcmp`'s flags.
- movss, movsd, movq, movd and movlps/movhps go through the vector cache. Written to `Cpu` in two halves, the next 16-byte read of the register waited for both stores.

Reading the host's FPSR after each operation instead of checking was measured and dropped (armed blocks read it only where they leave). On an M5 Max an `fadd` takes 0.62 ns and one with an `mrs fpsr` after it 3.9 ns; clearing it takes 10.7 ns, and eight `fadd`s 0.52 ns against 19.4 with a read after each. It would not do anyway without FEAT_AFP: a denormal operand sets no flag without FPCR.FZ, where x86 raises DE.

CPU cycles per loop iteration, `jit::bench` on the M5 Max, minimum of three interleaved runs of the whole process (the host was too loaded for wall time):

| Loop | Before | After |
|---|---|---|
| mandelbrot | 55.6 | 24.3 |
| fp-memory (movsd, subsd, mulsd, sqrtsd, divsd) | 70.7 | 23.5 |
| fp-exact (whole numbers, precision flag clear) | 263.7 | 17.0 |

`diff_float.rs` has the tests: random chains of scalar forms, moves, conversions, MXCSR loads and branches in a loop; every kind of vector write between two scalar additions; conditions after a compare with a denormal.

### The WebAssembly float path

`emit_wasm/float.rs`. The checks above cost some 25 v128 instructions an operand pair, more than the arithmetic, so they run in two stages:

- The first refuses zeros along with denormals and NaNs, which makes it one integer minimum of the magnitudes (operands and result) against the smallest normal, one compare of the result with infinity and one `all_true`. A NaN or infinite operand of an operation that rounds shows in the result.
- Only what that refuses gets the exact check, from the operands again, which accepts the exact zeros; only what that refuses goes to the interpreter.
- A vector cache slot remembers that its lane is ordinary (neither denormal nor NaN, `OrdinaryLanes`: all of it, or element 0), and the block that MXCSR was checked (`Gen::mxcsr_exact`). A slow path that ran the interpreter leaves the block when its result or MXCSR does not fit what the code after it takes as known (`Gen::leave_unless_ordinary`).

Scalar add, sub, mul, div and sqrt run on the engine's scalar instructions, first check included (`on_scalar_unit`), because a v128 constant costs more than an integer one, and the result goes into the lane with a replace_lane, not a shuffle. The exact check stays the vector one.

Before anything inexact set the precision flag, a sum, difference, product, quotient or root of one lane is still finished in generated code when it is exact (`finish_exact_result`: the rounding error from a two-sum or `relaxed_nmadd`, which must not be able to underflow). An exact result raises nothing, so no exception mask matters. It leaves the block, whose rest takes MXCSR as checked. cvt(t)sd2si and cvt(t)ss2si do the same for operands that are whole numbers. awk's sums in the `shell-text` row all went to the interpreter for this.

movss and movsd between registers, movlps and movhps loads and the scalar conversions write the whole lane (`merge_register_part`): a 16-byte load right after an 8-byte store into it waits for the store.

FMA: relaxed SIMD's `relaxed_madd` may round once or twice, but the specification fixes which for the whole execution environment, so `wasm::probe_fused` runs both widths once when a `Jit` is made and compares the bits. Where it rounds twice or does not exist:

- Singles go through doubles: the product is exact, and the sum rounded to a double and then to a single is wrong only where the double fell exactly halfway between two singles. The first stage refuses that pattern of low bits; the second rounds the sum to odd first.
- Doubles are Boldo and Melquiond's algorithm (Dekker's product, two TwoSums, a sum rounded to odd) on operands between 2^-400 and 2^400 or zero, where no error term can underflow. The interpreter has the same in Rust (`emulated_fused_double`, `31-host-fpu.md`).

`EMULATE_FUSED` makes the tests take these paths on a host that fuses. `hard_fmas_match_the_interpreter` has the operands that catch a second rounding, a lost error term and the sign of a zero.

### AES and carry-less multiplication on WebAssembly

`emit_wasm/crypto.rs`. An AES round is Hamburg's vector-permute S-box (vpaes) with `i8x16.swizzle`. Sixteen lookups in the interpreter's 32-bit round tables, with a third of the latency, were tried for one block at a time (CBC encryption) and took 9% more instructions and no fewer cycles. The output tables are solved for at compile time from the S-box, and checked against it there. pclmulqdq is integer multiplication with holes: four masks an operand, sixteen `i64x2.extmul_low_i32x4_u` for the parallel halves and sixteen for the crossed ones.

## The vector register cache

Each backend keeps guest 128-bit lanes in host vector registers within a block, keyed by their `Cpu` offset (`vector_lane_offset`), so xmm, ymm and zmm lanes alike.

The aarch64 one (`emit::VectorCache`, 18 slots) and the x86-64 one (`emit_x64/lanes.rs`, ten) are write-back and are carried around a loop: `06-jit.md`, "Vector slots" and "A loop's second copy", has their rules. `diff_vector_cache.rs` runs 400 random sequences of cached, uncached and general-register instructions, memory loads and stores, interpreted instructions (cpuid, x87) and operands that take slow paths, against the interpreter, on every backend.

The WebAssembly one has ten slots and is write-through: every lane stored also goes to `Cpu`. That leaves only one way to go wrong, reading a stale slot. The rules that prevent that:

- A lane written to `Cpu` other than through the cache is forgotten (`zero_vector_lanes`).
- After an instruction that did not use the cache and may write vector state, the cache is emptied (`Gen::after_instruction`); the one-byte opcodes and the 0F general-register ones compilers put in vector loops (`leaves_vector_registers_alone`) keep it.
- A slow path reloads every slot that is live at its resume point from `Cpu` after its call, so the fast and slow paths agree where they join.

It is empty at every block entry and needs nothing at exits. Dropping any of these rules makes `diff_vector_cache.rs` fail, and two short sequences in it catch a missing drop after a VEX.128 zeroing or a clearing byte shift, which the random ones rarely line up.

The x86-64 backend holds its slots in xmm6-15, which nothing else there uses. They are caller-saved on System V and callee-saved on Win64 and UEFI, so on those hosts the trampoline saves them at entry and restores them in its one epilogue (`PRESERVES_VECTOR_CACHE`); inside block code every call loses them, and in tests `Gen::call_with` zeroes them after every call. The wasm backend (`emit_wasm::VectorCache`) uses ten v128 locals, which survive calls; there only the helpers that can write vector state (exec, whole_vector, pause) empty it, and an interpreter branch (`helper_in_branch`) reloads the live slots.

The gain of the write-through caches differed by host. Under Rosetta x86-64 packed-fp went 27.8 to 16.2 ns per iteration and sqrt-div 26.2 to 14.9; min-max, whose loop is one block, so starts with an empty cache every iteration, went 13.3 to 14.3. On wasm V8 already makes a v128 load right after a store cheap, so the xmm loops are unchanged and fma and avx2-strlen, which reuse ymm and zmm lanes inside a block, gain about 5%.

## Results

`jit::bench` on an Apple M5 Max, aarch64, ns per loop iteration (before → after):

| Loop | Before | After |
|---|---|---|
| packed-fp | 40.5 | 4.3 |
| min-max | 36.9 | 4.2 |
| sqrt-div | 38.9 | 4.2 |
| convert (`cvtdq2ps`, `cvtps2dq`, `cvtsi2sd`, `cvttsd2si`, `cvtss2sd`, `cvtsd2ss`) | 116.8 | 4.1 |
| fma (zmm, `vfmadd231ps`, `vmulps`, `vaddps`, `vfmadd231sd`) | 258 | 14.0 |

The register cache's share of that: packed-fp 5.7 to 4.3, min-max 5.7 to 4.2, sqrt-div 4.6 to 4.2. What is left per instruction is mostly the domain checks (two compares per operand, one per result, the reduction and the branch), which the host-exact rule needs.

## Next

Each item names where the work goes and how to know it is right. The method throughout: the interpreter is the oracle, so a new form gets cases in `diff_lanes.rs`, `diff_float.rs`, `diff_vector_forms.rs` or `diff_crypto.rs` (and the inline assertion in that file's `..._run_without_the_interpreter`), and a new cache path gets an instruction in `diff_vector_cache.rs`'s generator; then remove each new check once and watch a test fail. Run the corpus on all three backends: natively on aarch64, `--target x86_64-apple-darwin` (Rosetta, no FMA3 or AVX unless `ROSETTA_ADVERTISE_AVX=1` is set), and `--target wasm32-wasip1` (CLAUDE.md); CI runs x86-64 again capped at AVX2, at SSE and without AES (`UEMULATOR_TEST_HOST_VECTOR`), which is the only place the AVX-512 lowerings run.

### Done since #36

- Cache coverage on x86-64 (00f2fa1) and wasm (6818590): every path that reads or writes xmm goes through the cache; native pshufd on x86-64 still empties it (harmless, measured flat).
- x86-64 AVX2 and AVX-512 host encodings (263a3de): whole ymm registers through VEX.256, opmask commits through k1, `HostVectorFeatures` gains avx2/avx512. Since then a lane is one VEX.128 instruction on its slot (`06-jit.md`, "Vector slots") and the VEX.256 code is gone but for compares into opmasks and the guarded float checks.
- The forms below on all three backends (8caf3d9 on aarch64, 12f9054 on x86-64 and wasm): movmskps/pd (`float_move_mask_form`), pinsr/pextr b/w/d/q legacy and VEX (`insert_extract_form`), pmovzx/sx (`extend_form`), vpsllv/vpsrlv/vpsrav d/q/w (`variable_shift_form`), EVEX compares and tests into opmasks for every element size and vcmpps/pd into k (`mask_compare_form`), vpternlogd/q (`ternary_logic_form`), and EVEX.b memory broadcasts on the d/q lane forms and the packed float forms (`evex_broadcast_form`, `float_broadcast_form`).
- AES-NI and PCLMULQDQ inline: x86-64 (afe6689, `jit::bench::aes_loop` about 3,100 to 10.4 ns per iteration under Rosetta) and aarch64 with aese/aesd/aesmc/aesimc/pmull (23689a9, 1,082 to 7.7 ns). The table is `diff_crypto.rs`.
- Interpreter fixes found on the way (ff39e89): EVEX.b with memory is #UD on the forms without a broadcast operand, vpackssdw/vpackusdw broadcast a dword, and W1 is #UD on the W0-only packs, compares and dq extends.
- The interpreter's EVEX.W on the lane forms: the dword and single-precision ones are W0 only, the qword and double-precision ones W1 only (vpunpck[lh]dq/qdq, vpadd/vpsub d/q, vpmuludq, vpmuldq, vpshufd, vpabsd, the shifts by a count, every ps/pd/ss/sd lane form, vmovs[lh]dup, vmovddup), the other W #UD (`evex.rs` `required_w`, tests in `cpu/evex_encoding_tests.rs` that failed first). The JIT already refused them but EVEX vpaddd/vpsubd W1 and vpaddq/vpsubq W0, which it ran at the other width. The hardware corpus could not settle it: its cases come from an assembler, which never emits the other W.
- insertps, extractps and the EVEX pinsr/pextr b/w/d/q on all three backends, through `insert_extract_form`: insertps from a register is `umov` + `ins` on aarch64 (the zero mask `ins` from `xzr`), the host's own insertps with the guest's immediate on x86-64, extract_lane + replace_lane on wasm; extractps is pextrd. EVEX forms with a mask, zeroing, EVEX.b, a length past 128, vvvv on an extract, or W1 on vinsertps/vextractps are #UD and stay interpreted. Tests: every insertps and extractps immediate in each encoding, the EVEX encodings that must stay interpreted, the page-end cases, and five new generator cases in `diff_vector_cache.rs`; dropping the zero mask, the source element, and each EVEX check failed a test. `jit::bench::insert_extract_loop` (two insertps, extractps, EVEX vpinsrd, vpextrq, vpextrb to memory) on aarch64, medians of three interleaved runs: 229.2 to 3.5 ns per iteration.
- sha256rnds2 on aarch64: two of them with the `pshufd` between them are the host's four-round `sha256h`/`sha256h2`. `vector::next_sha256_rounds` finds the second pair, and the first instruction computes four rounds. The state now stays in the host's order between groups of rounds too (`06-jit.md`, "The kept SHA-256 state"). openssl-sha256 (plan 45) 4.49 to 1.78 s on a loaded host, 2.5 times.
- The VEX and EVEX moves on all three backends: vmovd, vmovq, vmovss, vmovsd, vmovlps/vmovhps (`insert_extract_form`, `move_or_permute`), vextracti128 and the EVEX vextract* between registers (`lane_extract_form`, the lane engine with ModRM.reg and rm exchanged), vpermilps/pd with an immediate.
- Conversion edge operands and mutations (651390a).
- A `--verify` lockstep boot of the Debian installer to its first screen on 23689a9: no divergence.

### Measured and not kept

- The cache across a block's self-loop, write-through as it was then. (aarch64 and x86-64 have it now with write-back slots, `06-jit.md`, "A loop's second copy".) Built on wasm (5c1d5fd, reverted in 351b779) and as a throwaway on aarch64: the loop bodies of min-max, packed-fp, sqrt-div, avx2-strlen and aes then load no lanes at all (six, six, four, two and eight per iteration before), yet wasm ran flat to 1.5% slower and aarch64 (11 interleaved rounds) moved by at most 2.6% (avx2-strlen) and nothing measurable elsewhere: the loads are independent and issue in parallel. fma needs more than ten slots and carries nothing. Not worth a second compile of every self-looping block. x86-64 was not tried (Rosetta would not say anything about real hardware).
- A whole boot under wasm (`node hack/wasm/boot.mjs`, Debian installer kernel to its language screen, three interleaved runs each): 11.64 s before #36, 11.59 s on 23689a9. A kernel boot runs almost no vector code; the gains are in userland (the `jit::bench` loops).

### Still open

- Packed float forms wider than a lane that round under a clear precision flag still go to the interpreter on wasm, and the inexact scalar ones. The check would be `Gen::float_check`'s, lane by lane; no plan 45 row was seen to need it.
- FMAs with a zero in any lane of the result are interpreted, exact or not (`accept_exact_zeros`; not where the host float is exact and has FMA, nor on wasm, `mark_exact_fused_zeros`). `vec-avx512` (plan 45) interprets four FMAs a repetition of its 1,024, all of them exact zeros (three elements where both inputs are zero, and the first step of the dot product). Accepting them needs a zero factor and a zero addend checked.
- Forms still interpreted: the vextract* to memory, the scalar EVEX moves with a mask, roundps/roundsd, pblendvb and blendvps/pd, scalar vcmpss/sd into k, broadcasts on the packs and movddup-style forms, masked or broadcast EVEX AES/CLMUL.
- Cache slots stay 128-bit on x86-64 even with AVX2, and a ymm instruction is two VEX.128 ones. The other way, a slot per ymm, would halve that on a real AVX2 machine and nobody has measured it: Rosetta runs a ymm instruction as two NEON ones, so nothing can be learnt from it there. Putting a ymm together from two slots for each instruction is not worth it (six instructions for two), and is left only where the halves end in a general register or an opmask (`Gen::begin_wide`).
- Timing on a real x86-64 host. Rosetta takes the SSE paths by default; with `ROSETTA_ADVERTISE_AVX=1` in the environment it has AVX, AVX2, FMA, F16C and BMI, so the AVX2 lowerings can be tested on a Mac. Two things Rosetta does differently from a CPU show there and are left out of the tests: `vpsllvq` and `vpsrlvq` read half of each count (`diff_vector_forms::host_shifts_by_half_a_count`), and `cmpunord` and `cmpord`, in SSE too, flag a denormal beside a NaN (`diff_float::host_compares_flag_denormals_beside_nans`). The AVX-512, SHA-NI, VAES and VPCLMULQDQ ones cannot. On a host with them, `hack/avx/run.sh` (below) checks those lowerings in lockstep, and `jit::bench` plus the Alpine demo boot (`hack/perf/guest/ab.py`) time them.

### Verified in a guest

`hack/avx/run.sh` boots Alpine's netboot kernel (`--firmware none`) into `hack/avx/avxtest.c`, a static musl program built twice: `-O3 -march=haswell -maes -mpclmul` and `-O3 -march=x86-64-v4 -mprefer-vector-width=512` with VAES, VPCLMULQDQ, GFNI, VBMI, VBMI2, BITALG and VPOPCNTDQ. It runs memcpy, memset, strlen, memchr and memcmp written with AVX2 or AVX-512 intrinsics (masked loads and stores, opmask compares, tails across page boundaries), auto-vectorized float (FMA, sqrt, divide, conversions) and integer loops, AES-NI/VAES and PCLMULQDQ/VPCLMULQDQ chains, and permutes, gathers, ternary logic, compress/expand, popcount, `vpermb` and `gf2p8affineqb`, checking the integer results against scalar loops and printing a checksum per test. On 2026-12-13 (aarch64 host, Alpine 6.18.58-virt) the `--verify` run (`hack/avx/run.sh`, which passes `--verify` by default; about two minutes with the build) reached `AVXTEST done ... failures=0` for both builds and powered off with no divergence, and its checksums matched a run on the JIT alone and one with `--disable-jit` (`AVX_VERIFY= hack/avx/run.sh`, `AVX_VERIFY=--disable-jit hack/avx/run.sh`). The x86-64 backend's AVX paths need the same run on an AVX2 host.
