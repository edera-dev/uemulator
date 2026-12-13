# Vector instructions on the host's vector unit

**Status:** in progress. The lane engine (integer SSE/AVX/AVX-512 on 128-bit host lanes) and the host-exact floating point (arithmetic, FMA, compares, scalar and packed conversions) run inline on the aarch64, x86-64 and WebAssembly backends, each against the interpreter (FMA only where the host has a fused multiply-add with one rounding: not on wasm). On every backend guest vector lanes stay in host registers across a block (`VectorCache`).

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

## The vector register cache

`emit::VectorCache` keeps up to ten guest 128-bit lanes in v22-v31 within a block, keyed by their `Cpu` offset (`vector_lane_offset`), so xmm, ymm and zmm lanes alike. The lane engine, `float_vector` and `float_convert` read and write lanes through it (`Gen::load_lane`, `lane_source`, `store_lane`); `float_vector` reads its operands straight out of the slots.

It is write-through: every lane stored also goes to `Cpu`. A dirty cache would need writing back at every block exit, fault, slow path and helper call, and one forgotten path would lose a guest write; write-through costs one store per committed lane (off the critical path) and leaves only one way to go wrong, reading a stale slot. The rules that prevent that:

- A lane written to `Cpu` other than through `store_lane` is forgotten (`zero_vector_lanes`).
- After an instruction that did not use the cache and may write vector state, the cache is emptied (`Gen::after_instruction`); the one-byte opcodes and the 0F general-register ones compilers put in vector loops (`leaves_vector_registers_alone`) keep it.
- Any call out of block code clobbers v16-v31 (the AAPCS64 caller-saved vectors), so an instruction that emitted a call (`Asm::calls`) empties it.
- A slow path reloads every slot that is live at its resume point from `Cpu` after its call (`reload_vector_cache`), so the fast and slow paths agree where they join.

The slots are caller-saved, so the cache is empty at every block entry and needs nothing at exits. In test builds every helper stub zeroes v16-v31 after its call (`arch_a64::reload_pinned`), so anything that relies on them across a call fails at once rather than when Rust happens to use them. `diff_vector_cache.rs` runs 400 random sequences of cached, uncached and general-register instructions, memory loads and stores, interpreted instructions (cpuid, x87) and operands that take slow paths, against the interpreter; dropping any of the four rules above makes it fail, and two short sequences in it catch a missing drop after a VEX.128 zeroing or a clearing byte shift, which the random ones rarely line up.

The x86-64 backend (`emit_x64::VectorCache`) holds its slots in xmm6-15, which nothing else there uses. They are caller-saved on System V and callee-saved on Win64 and UEFI, so on those hosts the trampoline saves them at entry and restores them in its one epilogue (`PRESERVES_VECTOR_CACHE`); inside block code the reload rule is the same everywhere, and in tests `Gen::call` zeroes them after every call. The wasm backend (`emit_wasm::VectorCache`) uses ten v128 locals, which survive calls; there only the helpers that can write vector state (exec, whole_vector, pause) empty it, and an interpreter branch (`helper_in_branch`) reloads the live slots. All three share `vector::leaves_vector_registers_alone`.

The gain differs by host. Under Rosetta x86-64 packed-fp went 27.8 to 16.2 ns per iteration and sqrt-div 26.2 to 14.9; min-max, whose loop is one block, so starts with an empty cache every iteration, went 13.3 to 14.3. On wasm V8 already makes a v128 load right after a store cheap, so the xmm loops are unchanged and fma and avx2-strlen, which reuse ymm and zmm lanes inside a block, gain about 5%.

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

Each item names where the work goes and how to know it is right. The method throughout: the interpreter is the oracle, so a new form gets cases in `diff_lanes.rs` or `diff_float.rs` (and the inline assertion in `the_lane_forms_run_without_the_interpreter` or `the_float_forms_run_without_the_interpreter`), and a new cache path gets an instruction in `diff_vector_cache.rs`'s generator; then remove each new check once and watch a test fail. Run the corpus on all three backends: natively on aarch64, `--target x86_64-apple-darwin` (Rosetta, no FMA3 or AVX), and `--target wasm32-wasip1` (CLAUDE.md).

### Coverage of the register cache

- x86-64 (`emit_x64.rs`): `scalar_float`, `partial_move`, `whole_vector`, movd/movq, vzeroupper and `vector_shift` still empty the cache. Port what aarch64 did in 028e4d0, a488193, 72176f4 and 616a2e8: register sources through `lane_source`/`load_lane`, results through `store_lane`, and an instruction that writes a lane with general registers calls the equivalent of `lane_written_in_memory` (drop that slot, set `uses_vector_cache`). A path that only reads xmm from `Cpu` is already safe (write-through) and just sets `uses_vector_cache`. `diff_vector_cache.rs` already generates all of these.
- wasm (`emit_wasm.rs`): `vector_move`, `movq`, `partial_move`, `vzero`, `whole_vector` and the i64 copy moves. Same pattern. Gains there are small (V8 forwards the store), so do this after x86-64.
- Across blocks, measured on wasm: 5c1d5fd compiles a self-looping block twice (a probe pass finds the cache at the back edge, the real pass loads those lanes before the loop and reconciles each back edge), and the loop bodies of min-max, avx2-strlen and packed-fp then load no lanes at all, yet under V8 they ran flat to 1.5% slower, so 351b779 takes it back out. Lane reloads are not what bounds those loops there; the write-through stores and the back-edge budget checks are the next suspects. The aarch64 and x86-64 version below is still worth measuring, since there a reload is a real load on the critical path.
- Across blocks. Today every block starts with an empty cache, so a loop whose body is one block (the min-max bench, most string functions) reloads its lanes every iteration, and on x86-64 the min-max bench got slightly slower (13.3 to 14.3 ns under Rosetta) from the extra slot copies. Option: when a block ends in a jump back to its own start (`chain_exit` to the block's own entry), emit a second entry point after the reloads of the slots live at the jump, and patch the self-link to it; the cache state at the jump must equal the one the entry assumes, so compute the set at the end of compilation and emit the reload block then. A self-loop that goes through a slow path's reload is fine (slow paths reload). Measure with min-max and avx2-strlen before keeping it.

### Forms still interpreted or on the old paths

- EVEX compares into opmasks (`vcmpps k`, `vpcmp*`), vptestm/vptestnm: the lane engine's `EvexKind` has no opmask destination. Add one (the result is a lane-wise mask packed into a `k` register, `Cpu::opmask`), then lower `fcmeq`-and-pack on aarch64 (`shrn`/`umov`), `movmskps` or `vpmovmskb` on x86-64, `bitmask` on wasm.
- vpternlog: one `Shuffle`-like table per immediate (256 truth tables); aarch64 can do any of them as at most three of `and/orr/eor/bic/bsl`, x86-64 the same on SSE2, wasm with `v128.bitselect`. Generate the sequence from the immediate at compile time.
- EVEX.b broadcasts and embedded rounding: `evex_lane_form` returns `None`. Broadcasts are a load of one element duplicated (`ld1r`, `movddup`/`pshufd`, `v128.load32_splat`); embedded rounding needs the MXCSR guard replaced by the instruction's own rounding mode, so only `{rn-sae}` can be host-exact.
- Variable shifts (vpsllv/vpsrlv/vpsrav), pmovzx/pmovsx, pinsr/pextr (pinsrw today empties the cache and runs through its own path), movmskps/pd.
- FMA on wasm is interpreted by design: wasm has no fused multiply-add with one rounding outside relaxed SIMD, whose results may differ between engines. Leave it unless a deterministic `f64x2.fma` lands.
- AES, CLMUL and the non-native `whole_vector` forms call a helper per instruction. aarch64 has `aese`/`aesmc` and `pmull`; x86-64 has AES-NI and PCLMULQDQ when the host has them (detect like FMA, `HostVectorFeatures`).

### Wider host vectors

- x86-64 hosts with AVX2 or AVX-512: the backend runs every guest 256/512-bit lane as 128-bit pieces through SSE2 encodings. Detect AVX2 and AVX-512 in `HostVectorFeatures` (as `fma` is), add the VEX and EVEX host encodings to `x64.rs` (check the bytes against an assembler, as `lane_engine_vector_forms_match_the_assembler` does on aarch64), and widen the cache slots to ymm/zmm. Rosetta runs none of this, so only CI (GitHub's Linux x86-64 runners, which normally have FMA3 and AVX2) and a real x86 machine test it; say so in the PR.

### Checks not yet done

- The x86-64 FMA path (`fma231` encodings, used only with host FMA3) has never run on this machine: Rosetta lacks FMA3. CI's Linux runner, when its CPU has FMA3 (GitHub's normally do), runs `diff_float` with it; read that job's log for the FMA tables after changing it.
- Done: the packed conversion and compare mutations on aarch64 all fail a test now; `the_dword_conversions_refuse_two_to_the_31` and the extra edge operands (the smallest-payload signaling NaN, exactly 2^31 and 2^63) were what two of them needed.
- `node hack/wasm/boot.mjs` on a real kernel with the wasm build (`hack/web.sh` first), to time the cache and float forms on a whole boot, and a `--verify` boot through a real userland that uses AVX2 (the Debian installer boots in lockstep without a divergence, but uses little vector code).
