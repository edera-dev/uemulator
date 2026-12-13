# Vector instructions on the host's vector unit

**Status:** in progress. The lane engine (integer SSE/AVX/AVX-512 on 128-bit host lanes) and the host-exact floating point (arithmetic, FMA, compares, scalar and packed conversions) run inline on the aarch64 and x86-64 backends, each against the interpreter; the WebAssembly backend has the lane engine, arithmetic, min/max and compares, with the scalar and packed conversions still to come. Host register pinning of guest vector registers is not done yet (see "Next").

Before this, the JIT compiled a fixed list of SSE2 integer forms, sent all floating point through `helper_exec` (`31-host-fpu.md`'s first step only took `Cpu::exec`'s prologue off it) and every AVX and AVX-512 form through the interpreter. A guest built with `-O2 -mavx2` (glibc's string functions alone) spent most of its vector time there.

## The lane engine

`jit/vector.rs` classifies an instruction into a shared description that all three backends lower; none of them decodes x86 vector encodings on its own.

- `EvexForm` (`helpers.rs`) with `EvexKind`: lane-wise integer operations (`VectorOp`), shifts by an immediate or a count, absolute values, and `Shuffle`, a 32-entry byte table per 128-bit lane that expresses packs, unpacks, pshufd/pshufb with a constant, palignr, blends with an immediate, movhlps and the like as one generic byte permutation of two sources (`ShuffleSource`, zeroing included).
- `legacy_form`, `vex_lane_form` and `evex_lane_form` map the legacy SSE, VEX (128/256) and EVEX (128/256/512, write masks with merging or zeroing, disp8*N) encodings onto it. Anything they do not describe (EVEX.b broadcasts, embedded rounding, opmask destinations) returns `None` and keeps its old path.
- A backend computes every 128-bit lane into host registers first, then commits them (`commit_vector_lane_from` on aarch64), so a fault on the memory operand or a refused lane leaves the guest registers untouched; VEX and EVEX forms zero the lanes past their length, legacy SSE keeps them.
- Memory operands go through the inline TLB (`evex_memory`): one page, aligned where the instruction requires it (#GP otherwise, in the interpreter), with an acquire `dmb` after the loads under `ordered_memory`.

Tests: `diff_lanes.rs` (every form, register and memory, masks, every vector length), `diff_evex.rs`.

## Floating point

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
| vfmadd/vfmsub/vfnmadd/vfnmsub 132/213/231 | VEX, EVEX | the destination is an operand too. aarch64 `fmla`/`fmls` on a (negated) copy of the addend; x86-64 only with the host's FMA3 (`HostVectorFeatures::fma`, never a multiply and an add); wasm has no deterministic fused multiply-add, so FMAs stay interpreted there |
| cmpps/pd/ss/sd | legacy (predicates 0-7), VEX (0-31) | NaNs refused; then all 32 predicates are one of eight relations (`CompareRelation`). EVEX writes an opmask and is not lowered |
| ucomis, comis | legacy, VEX, EVEX | eflags written directly, `LazyFlagsOp::Eflags` |
| cvtsi2ss/sd | same | the integer within 2^24 / 2^53 |
| cvt(t)ss2si, cvt(t)sd2si | same | magnitude below 2^(n-1) truncating, 2^(n-2) rounding |
| cvtss2sd, cvtsd2ss | same | cvtss2sd allows infinities; cvtsd2ss full guard and result check |
| cvtdq2ps, cvt(t)ps2dq, cvtdq2pd, cvtps2pd, cvtpd2ps, cvt(t)pd2dq | legacy, VEX, EVEX unmasked | see `Gen::float_convert`: cvtdq2ps needs the guard only for integers past 2^24; cvtpd2ps takes operands in [2^-125, 2^127) or zero |

Tests: `diff_float.rs` runs each form over operand classes (ordinary, positive, edge values, equal operands that cancel, exponent extremes, exact small integers, values around 2^23..2^63, dwords around 2^24) under five MXCSR values (reset, precision sticky, unmasked, round down, DAZ+FTZ), and checks that the steady-state cases actually stay inline (`the_float_forms_run_without_the_interpreter`, `only_min_and_max_ignore_mxcsr`). Each check in the aarch64 lowering was removed once to see a test fail; the one that survives is accepting a result equal to the smallest normal, which the soft engine does not treat as tiny for these operands either (kept for safety).

## Results

`jit::bench` on an Apple M5 Max, aarch64, ns per loop iteration (before → after):

| Loop | Before | After |
|---|---|---|
| packed-fp | 40.5 | 5.7 |
| min-max | 36.9 | 5.7 |
| sqrt-div | 38.9 | 4.6 |
| convert | 116.8 | 47.4 (before the packed conversions) |
| fma (zmm, `vfmadd231ps`, `vmulps`, `vaddps`, `vfmadd231sd`) | 258 | 15.1 |

## Next

- Keep guest vector registers in host registers across instructions within a block (v22-v31 on aarch64; xmm6-15 are callee-saved on Win64 and UEFI hosts, so the x86-64 backend would save them in the prologue), written back at block exits and before any helper call. The FP and lane code loads and stores `Cpu::xmm` for every instruction today.
- x86-64 hosts: VEX/EVEX host encodings for 256- and 512-bit lanes when the host has AVX2/AVX-512 (detected like FMA), instead of 128-bit pieces.
- EVEX compares into opmasks, vptestm, vpternlog, broadcasts (EVEX.b), variable shifts, pmovzx/sx, pinsr/pextr, movmskps/pd.
