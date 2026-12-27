//! The floating-point forms the JIT computes on the host (`vector::float_form`,
//! `scalar_float_form`, `convert_form`): sqrt, add, mul, sub, min, div, max and the FMAs in
//! their ps, pd, ss and sd variants, the compares, the scalar conversions, and the packed
//! conversions, legacy SSE, VEX and EVEX (with write masks), each against the interpreter. The operands come in classes (`Operands`): plain
//! inexact arithmetic, which must stay inline, and everything at the edges of the host-exact
//! domain (zeros, denormals, the smallest normal, infinities, NaNs, cancellations, overflow and
//! underflow, exact results), which must reach the interpreter or agree with it exactly. Every
//! case runs under several MXCSR values: precision not yet raised, raised and masked (the
//! inline steady state), unmasked (#XM), directed rounding, and DAZ with FTZ. The assembly is
//! the string in each table entry (`hack/asm.sh`).

use super::diff_evex::{setup, warmed};
use super::diff_tests::{self, HOT_RAM, Rng, difference_in};
use crate::testkit::{Differential, HLT, Harness, RAX, RDX, RSI, Stop};

/// MXCSR values each case runs under: reset (PE clear), PE set and masked (the inline steady
/// state), PE set but unmasked, PE set with rounding down, and PE set with DAZ and FTZ.
const MXCSR_RESET: u32 = 0x1f80;
const MXCSR_PRECISION_STICKY: u32 = 0x1fa0;
const MXCSR_PRECISION_UNMASKED: u32 = 0x0fa0;
const MXCSR_ROUND_DOWN_STICKY: u32 = 0x3fa0;
const MXCSR_DAZ_FTZ_STICKY: u32 = 0x9fe0;
const MXCSRS: [u32; 5] = [
    MXCSR_RESET,
    MXCSR_PRECISION_STICKY,
    MXCSR_PRECISION_UNMASKED,
    MXCSR_ROUND_DOWN_STICKY,
    MXCSR_DAZ_FTZ_STICKY,
];
/// CR4.OSXMMEXCPT: an unmasked SIMD exception is #XM rather than #UD.
const CR4_OSXMMEXCPT: u64 = 1 << 10;
const VECTOR_REGISTERS: usize = 32;
/// Bytes of operand memory from `rbx` the cases may read.
const MEMORY_BYTES: usize = 384;
const REGISTER_BYTES: usize = 64;
/// Seeds per operand class and MXCSR value.
const SEEDS: u64 = 3;

/// What the vector registers and the operand memory hold, element by element.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) enum Operands {
    /// Normal numbers of moderate exponent and random significands: inexact, inside the domain.
    Ordinary,
    /// Ordinary ones made positive, which square roots need to stay inline.
    Positive,
    /// Ordinary ones with one in four replaced by an edge value (`edge`).
    Edges,
    /// The same value in every register and in memory, negated now and then: sums and
    /// differences that cancel exactly, quotients of one, min and max of equal operands.
    Equal,
    /// Exponents near both ends of the range: products and quotients that overflow, underflow
    /// or land on the smallest normal.
    Extreme,
    /// Small integers: exact results that raise no precision flag.
    Exact,
    /// Values around the powers of two where integer conversions stop being exact or in
    /// range: 2^23, 2^24, 2^30, 2^31, 2^52, 2^53, 2^62 and 2^63, a little above or below.
    Integers,
    /// Dwords for the integer sources (cvtdq2ps, cvtdq2pd): small, around ±2^24 where
    /// singles stop holding them exactly, or anything.
    Dwords,
}

const OPERANDS: [Operands; 8] = [
    Operands::Ordinary,
    Operands::Positive,
    Operands::Edges,
    Operands::Equal,
    Operands::Extreme,
    Operands::Exact,
    Operands::Integers,
    Operands::Dwords,
];

/// Significand bits and exponent bias of an element.
fn layout(double: bool) -> (u32, i64) {
    if double { (52, 1023) } else { (23, 127) }
}

fn sign_bit(double: bool) -> u64 {
    if double { 1 << 63 } else { 1 << 31 }
}

fn compose(double: bool, negative: bool, exponent: i64, significand: u64) -> u64 {
    let (bits, bias) = layout(double);
    let sign = if negative { sign_bit(double) } else { 0 };
    sign | ((exponent + bias) as u64) << bits | (significand & ((1 << bits) - 1))
}

fn edge(rng: &mut Rng, double: bool) -> u64 {
    let (bits, bias) = layout(double);
    let exponent_all_ones = (2 * bias + 1) as u64;
    let sign = if rng.below(2) == 1 {
        sign_bit(double)
    } else {
        0
    };
    let random_significand = rng.next() & ((1 << bits) - 1);
    sign | match rng.below(13) {
        0 => 0,
        // a denormal
        1 => random_significand | 1,
        // the smallest normal, and its neighbour above
        2 => 1 << bits,
        3 => (1 << bits) + 1,
        // the largest finite
        4 => ((exponent_all_ones - 1) << bits) | ((1 << bits) - 1),
        5 => exponent_all_ones << bits,
        // a quiet and a signaling NaN with a payload
        6 => exponent_all_ones << bits | 1 << (bits - 1) | random_significand >> 1,
        7 => exponent_all_ones << bits | (random_significand >> 1 | 1),
        // the signaling NaN with the smallest payload, one above infinity
        8 => exponent_all_ones << bits | 1,
        // exactly 2^31 and 2^63, the first magnitudes the dword and qword conversions cannot
        // hold, and the float just below 2^31
        9 => ((bias + 31) as u64) << bits,
        10 => ((bias + 63) as u64) << bits,
        11 => (((bias + 31) as u64) << bits) - 1,
        // the largest denormal
        _ => (1 << bits) - 1,
    }
}

fn element(rng: &mut Rng, operands: Operands, double: bool, equal: u64) -> u64 {
    let (_, bias) = layout(double);
    let negative = rng.below(2) == 1;
    let ordinary = |rng: &mut Rng| compose(double, negative, rng.below(40) as i64 - 20, rng.next());
    match operands {
        Operands::Ordinary => ordinary(rng),
        Operands::Positive => ordinary(rng) & !sign_bit(double),
        Operands::Edges if rng.below(4) == 0 => edge(rng, double),
        Operands::Edges => ordinary(rng),
        Operands::Equal if rng.below(4) == 0 => equal ^ sign_bit(double),
        Operands::Equal => equal,
        Operands::Extreme => {
            let exponent = if rng.below(2) == 0 {
                bias - rng.below(4) as i64
            } else {
                rng.below(4) as i64 - bias + 1
            };
            compose(double, negative, exponent, rng.next())
        }
        Operands::Integers => {
            const POWERS: [i32; 8] = [23, 24, 30, 31, 52, 53, 62, 63];
            let power = POWERS[rng.below(POWERS.len() as u64) as usize];
            // Exact powers a quarter of the time: 2^31 and 2^63 are the first magnitudes the
            // conversions cannot hold, and a bound one ulp off misses only them.
            let offset = if rng.below(4) == 0 {
                0.0
            } else {
                [-1.5, -1.0, -0.5, 0.0, 0.5, 1.0][rng.below(6) as usize]
            };
            let value = 2f64.powi(power) + offset * 2f64.powi(power - if double { 52 } else { 23 });
            let value = if negative { -value } else { value };
            if double {
                value.to_bits()
            } else {
                (value as f32).to_bits() as u64
            }
        }
        Operands::Dwords => {
            const SINGLE_EXACT: i64 = 1 << 24;
            let value = match rng.below(3) {
                0 => rng.below(2000) as i64 - 1000,
                1 => SINGLE_EXACT + rng.below(5) as i64 - 2,
                _ => rng.next() as i32 as i64,
            };
            let value = if negative { -value } else { value };
            // Each dword in a double's place twice over, so either element width sees dwords.
            let dword = value as u32 as u64;
            if double { dword | dword << 32 } else { dword }
        }
        Operands::Exact => {
            let value = rng.below(64) as f64 - 32.0;
            if double {
                value.to_bits()
            } else {
                (value as f32).to_bits() as u64
            }
        }
    }
}

pub(super) fn fill(harness: &mut Harness, operands: Operands, double: bool, seed: u64, mxcsr: u32) {
    setup(harness, 0);
    harness.cpu.cr4 |= CR4_OSXMMEXCPT;
    harness.cpu.mxcsr = mxcsr;
    // The MXCSR is mixed in so that each run of a case sees different operands.
    let mut rng =
        Rng(0x5eed_f10a_7000_0001
            ^ (seed ^ (mxcsr as u64) << 8).wrapping_mul(0x9e37_79b9_7f4a_7c15));
    let element_bytes = if double { 8 } else { 4 };
    let equal = compose(double, false, rng.below(20) as i64 - 10, rng.next());
    let mut make = |bytes: &mut [u8]| {
        for chunk in bytes.chunks_mut(element_bytes) {
            let value = element(&mut rng, operands, double, equal);
            chunk.copy_from_slice(&value.to_le_bytes()[..element_bytes]);
        }
    };
    let mut memory = [0u8; MEMORY_BYTES];
    make(&mut memory);
    let address = harness.cpu.gpr[3];
    harness.write(address, &memory);
    for register in 0..VECTOR_REGISTERS {
        let mut bytes = [0u8; REGISTER_BYTES];
        make(&mut bytes);
        let lane = |index: usize| {
            u128::from_le_bytes(bytes[16 * index..16 * index + 16].try_into().unwrap())
        };
        if register < 16 {
            harness.cpu.xmm[register] = lane(0);
            harness.cpu.ymm_hi[register] = lane(1);
            harness.cpu.zmm_hi[register] = [lane(2), lane(3)];
        } else {
            harness.cpu.zmm_extra[register - 16] = [lane(0), lane(1), lane(2), lane(3)];
        }
    }
    // rcx and r9 for cvtsi2ss/sd (rax too, though `warmed`'s TLB warm-up reloads it from
    // memory): small, anything, or around the exactness limits.
    let mut rng = Rng(0x6e4e_02a1_0000_0001 ^ (seed ^ (mxcsr as u64) << 8));
    for register in [0, 1, 9] {
        harness.cpu.gpr[register] = match seed {
            0 => (rng.below(2000) as i64 - 1000) as u64,
            1 => rng.next(),
            _ => {
                let power = [24, 31, 53, 63][rng.below(4) as usize];
                let value = (1u64 << power).wrapping_add(rng.below(3)).wrapping_sub(1);
                if rng.below(2) == 0 {
                    value
                } else {
                    value.wrapping_neg()
                }
            }
        };
    }
}

/// Whether the case's floating-point source is a double: the pd and sd forms, and the
/// conversions from a double (cvt(t)sd2si, cvtsd2ss, cvtpd2ps, cvt(t)pd2dq), but not the ones
/// to a double (cvtss2sd, cvtsi2sd, cvtps2pd, cvtdq2pd).
fn is_double(name: &str) -> bool {
    let mnemonic = name.split(' ').next().unwrap();
    if mnemonic.starts_with("cvt") || mnemonic.starts_with("vcvt") {
        return mnemonic.contains("sd2") || mnemonic.contains("pd2");
    }
    mnemonic.ends_with("pd") || mnemonic.ends_with("sd")
}

/// `diff_tests::run_serialized`, first on the blocks for unmasked exceptions where the backend has
/// others for masked ones (`Cpu::code_tag`): the checked lowerings would go untested otherwise. Returns that run if it went wrong.
fn run_serialized(code: &[u8], setup: impl Fn(&mut Harness)) -> Differential {
    if super::host_float_is_exact() {
        let guarded = diff_tests::run_serialized(code, |harness| {
            setup(harness);
            harness.cpu.test_guarded_float = true;
        });
        if difference_in(&guarded, HOT_RAM).is_some() {
            return guarded;
        }
    }
    diff_tests::run_serialized(code, setup)
}

/// Rosetta 2 raises the denormal flag for a denormal beside a NaN in cmpunord and cmpord, where
/// the SDM (volume 1, 4.9.2) and every other compare of Rosetta's put the NaN first. Real CPUs
/// answer false here and get no allowance.
pub(super) fn host_compares_flag_denormals_beside_nans() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        const DENORMAL_FLAG: u32 = 1 << 1;
        let (denormal, nan) = (1u32, f32::NAN.to_bits());
        let (reset, mut flags, mut host) = (0x1f80u32, 0u32, 0u32);
        // SAFETY: SSE is part of x86-64, and the host's MXCSR is put back.
        unsafe {
            std::arch::asm!(
                "stmxcsr [{host}]",
                "ldmxcsr [{reset}]",
                "movd {a}, {denormal:e}",
                "movd {b}, {nan:e}",
                "cmpunordss {a}, {b}",
                "stmxcsr [{flags}]",
                "ldmxcsr [{host}]",
                host = in(reg) &mut host,
                reset = in(reg) &reset,
                flags = in(reg) &mut flags,
                denormal = in(reg) denormal,
                nan = in(reg) nan,
                a = out(xmm_reg) _,
                b = out(xmm_reg) _,
            );
        }
        flags & DENORMAL_FLAG != 0
    }
    #[cfg(not(target_arch = "x86_64"))]
    false
}

/// `mxcsr` of a run of the JIT without the denormal flag such a host added to `expected`.
pub(super) fn without_host_denormal_flag(name: &str, mxcsr: u32, expected: u32) -> u32 {
    const DENORMAL_FLAG: u32 = 1 << 1;
    let compares = name.starts_with("cmp") || name.starts_with("vcmp");
    if compares && mxcsr == expected | DENORMAL_FLAG && host_compares_flag_denormals_beside_nans() {
        expected
    } else {
        mxcsr
    }
}

fn run_table(table: &[(&str, &[u8])]) {
    for (name, code) in table {
        let code = warmed(code);
        let double = is_double(name);
        for operands in OPERANDS {
            for mxcsr in MXCSRS {
                for seed in 0..SEEDS {
                    let mut result = run_serialized(&code, |harness| {
                        fill(harness, operands, double, seed, mxcsr)
                    });
                    if let Some((jit, _)) = &mut result.jit {
                        let expected = result.interpreter.cpu.mxcsr;
                        jit.cpu.mxcsr = without_host_denormal_flag(name, jit.cpu.mxcsr, expected);
                    }
                    if let Some(difference) = difference_in(&result, HOT_RAM) {
                        panic!(
                            "`{name}`, {operands:?}, mxcsr {mxcsr:#x}, seed {seed}: jit differs \
                             from the interpreter, {difference}"
                        );
                    }
                    assert!(
                        mxcsr == MXCSR_PRECISION_UNMASKED
                            || result.interpreter_stop == Stop::Halted,
                        "`{name}`, {operands:?}, mxcsr {mxcsr:#x}: {:?}",
                        result.interpreter_stop
                    );
                }
            }
        }
    }
}

#[test]
fn legacy_float_forms_match_the_interpreter() {
    run_table(LEGACY);
}

#[test]
fn vex_float_forms_match_the_interpreter() {
    run_table(VEX);
}

#[test]
fn evex_float_forms_match_the_interpreter() {
    run_table(EVEX);
}

#[test]
fn scalar_compares_and_conversions_match_the_interpreter() {
    run_table(SCALAR);
}

#[test]
fn compares_match_the_interpreter() {
    run_table(COMPARE);
}

#[test]
fn packed_conversions_match_the_interpreter() {
    run_table(CONVERT);
}

#[test]
fn fma_forms_match_the_interpreter() {
    run_table(FMA_VEX);
    run_table(FMA_EVEX);
}

/// With ordinary positive operands and the precision flag sticky every form stays out of the
/// interpreter: a fast path which is classified but never taken shows up here.
#[cfg(feature = "jit")] // `histogram_key`
#[test]
fn the_float_forms_run_without_the_interpreter() {
    // The FMAs need the host's own fused multiply-add with one rounding (never a multiply and
    // an add) or an exact emulation: every aarch64, WebAssembly, an x86-64 with FMA3 (not
    // Rosetta). Without it they rightly stay interpreted. On x86-64 ask the generator, not the
    // CPU: `UEMULATOR_TEST_HOST_VECTOR=sse` takes FMA3 away from it.
    #[cfg(target_arch = "x86_64")]
    let host_fma = super::emit_x64::HostVectorFeatures::detect().fma;
    #[cfg(not(target_arch = "x86_64"))]
    let host_fma = true;
    let tables: &[&[(&str, &[u8])]] = if host_fma {
        &[
            LEGACY, VEX, EVEX, SCALAR, CONVERT, COMPARE, FMA_VEX, FMA_EVEX,
        ]
    } else {
        &[LEGACY, VEX, EVEX, SCALAR, CONVERT, COMPARE]
    };
    for &table in tables {
        for (name, code) in table {
            // The operand memory holds floats, which as integers are too large for cvtsi2ss/sd
            // to convert exactly.
            let inexact = name.contains("cvtsi2") && name.contains("ptr");
            assert_inline(name, code, MXCSR_PRECISION_STICKY, !inexact);
        }
    }
}

/// min and max round nothing, so they stay inline whatever MXCSR says; the rounding forms go to
/// the interpreter under directed rounding and, except for aarch64's scalar ones
/// (`FloatCheckKind::Precision`), before the precision flag is set.
/// FMAs from ordinary operations while this lives, as on an engine whose relaxed_madd rounds
/// twice; the tests of the wasm backend run on one thread.
#[cfg(target_family = "wasm")]
struct EmulatedFused;

#[cfg(target_family = "wasm")]
impl EmulatedFused {
    fn new() -> EmulatedFused {
        super::wasm::EMULATE_FUSED.store(true, core::sync::atomic::Ordering::Relaxed);
        EmulatedFused
    }
}

#[cfg(target_family = "wasm")]
impl Drop for EmulatedFused {
    fn drop(&mut self) {
        super::wasm::EMULATE_FUSED.store(false, core::sync::atomic::Ordering::Relaxed);
    }
}

#[cfg(target_family = "wasm")]
#[test]
fn emulated_fma_forms_match_the_interpreter() {
    let _emulated = EmulatedFused::new();
    run_table(FMA_VEX);
    run_table(FMA_EVEX);
    for table in [FMA_VEX, FMA_EVEX] {
        for (name, code) in table {
            assert_inline(name, code, MXCSR_PRECISION_STICKY, true);
        }
    }
}

#[cfg(target_family = "wasm")]
#[test]
fn hard_emulated_fmas_match_the_interpreter() {
    let _emulated = EmulatedFused::new();
    check_hard_fmas();
}

#[test]
fn hard_fmas_match_the_interpreter() {
    check_hard_fmas();
}

/// Triples x * y + z where rounding twice, a lost error term or a zero's sign shows: sums a hair
/// off halfway between two floats, exact and near cancellations, and zeros and tiny values, whose
/// zero results may be underflows.
fn check_hard_fmas() {
    const ROUNDS: u64 = 60;
    for (index, (name, code)) in FUSED_REGISTERS.iter().enumerate() {
        let double = is_double(name);
        let (significand_bits, _) = layout(double);
        let element_bits = if double { 64 } else { 32 };
        let mut rng = Rng(0x0f3a_0000_0000_0001 ^ (index as u64) << 20);
        let mut triple = || -> [u64; 3] {
            // 1 + n units in the last place, times 2^exponent
            let near_one = |rng: &mut Rng, exponent: i64| {
                let units = rng.below(5) as i64 - 2;
                let exponent = exponent - (units < 0) as i64;
                compose(double, rng.below(2) == 1, exponent, (units * 2) as u64)
            };
            let values = match rng.below(4) {
                0 => {
                    let half_unit = -(significand_bits as i64) - 1;
                    let z = compose(double, rng.below(2) == 1, 0, rng.next());
                    [near_one(&mut rng, half_unit), near_one(&mut rng, 0), z]
                }
                1 => {
                    let exponent = rng.below(8) as i64 - 4;
                    let (x, y) = (near_one(&mut rng, exponent), near_one(&mut rng, -exponent));
                    [x, y, near_one(&mut rng, 0)]
                }
                _ => {
                    let limits = if double {
                        [-1022, -900, -801, -799, -500, -401, -399, 399, 401, 511]
                    } else {
                        [-126, -100, -70, -61, -59, -30, 20, 40, 60, 63]
                    };
                    [0; 3].map(|_| match rng.below(3) {
                        0 => compose(double, rng.below(2) == 1, 0, 0) & sign_bit(double),
                        1 => near_one(&mut rng, 0),
                        _ => {
                            let exponent = limits[rng.below(10) as usize];
                            compose(double, rng.below(2) == 1, exponent, 0)
                        }
                    })
                }
            };
            // the same values in every order, whichever operand is the addend
            let turn = rng.below(3) as usize;
            [0, 1, 2].map(|place| values[(place + turn) % 3])
        };
        let code = warmed(code);
        for round in 0..ROUNDS {
            let mut registers = [0u128; 3];
            for element in 0..128 / element_bits {
                for (register, value) in registers.iter_mut().zip(triple()) {
                    *register |= (value as u128) << (element_bits * element);
                }
            }
            let mxcsr = MXCSRS[(round % 2) as usize];
            let result = run_serialized(&code, |harness| {
                fill(harness, Operands::Ordinary, double, round, mxcsr);
                harness.cpu.xmm[1..4].copy_from_slice(&registers);
            });
            if let Some(difference) = difference_in(&result, HOT_RAM) {
                panic!("`{name}` of {registers:x?}, mxcsr {mxcsr:#x}: {difference}");
            }
        }
    }
}

#[rustfmt::skip]
const FUSED_REGISTERS: &[(&str, &[u8])] = &[
    ("vfmadd132ps xmm1, xmm2, xmm3", &[0xc4, 0xe2, 0x69, 0x98, 0xcb, 0xf4]),
    ("vfmsub132ps xmm1, xmm2, xmm3", &[0xc4, 0xe2, 0x69, 0x9a, 0xcb, 0xf4]),
    ("vfnmadd132ps xmm1, xmm2, xmm3", &[0xc4, 0xe2, 0x69, 0x9c, 0xcb, 0xf4]),
    ("vfnmsub132ps xmm1, xmm2, xmm3", &[0xc4, 0xe2, 0x69, 0x9e, 0xcb, 0xf4]),
    ("vfmadd213ps xmm1, xmm2, xmm3", &[0xc4, 0xe2, 0x69, 0xa8, 0xcb, 0xf4]),
    ("vfmsub213ps xmm1, xmm2, xmm3", &[0xc4, 0xe2, 0x69, 0xaa, 0xcb, 0xf4]),
    ("vfnmadd213ps xmm1, xmm2, xmm3", &[0xc4, 0xe2, 0x69, 0xac, 0xcb, 0xf4]),
    ("vfnmsub213ps xmm1, xmm2, xmm3", &[0xc4, 0xe2, 0x69, 0xae, 0xcb, 0xf4]),
    ("vfmadd231ps xmm1, xmm2, xmm3", &[0xc4, 0xe2, 0x69, 0xb8, 0xcb, 0xf4]),
    ("vfmsub231ps xmm1, xmm2, xmm3", &[0xc4, 0xe2, 0x69, 0xba, 0xcb, 0xf4]),
    ("vfnmadd231ps xmm1, xmm2, xmm3", &[0xc4, 0xe2, 0x69, 0xbc, 0xcb, 0xf4]),
    ("vfnmsub231ps xmm1, xmm2, xmm3", &[0xc4, 0xe2, 0x69, 0xbe, 0xcb, 0xf4]),
    ("vfmadd132pd xmm1, xmm2, xmm3", &[0xc4, 0xe2, 0xe9, 0x98, 0xcb, 0xf4]),
    ("vfmsub132pd xmm1, xmm2, xmm3", &[0xc4, 0xe2, 0xe9, 0x9a, 0xcb, 0xf4]),
    ("vfnmadd132pd xmm1, xmm2, xmm3", &[0xc4, 0xe2, 0xe9, 0x9c, 0xcb, 0xf4]),
    ("vfnmsub132pd xmm1, xmm2, xmm3", &[0xc4, 0xe2, 0xe9, 0x9e, 0xcb, 0xf4]),
    ("vfmadd213pd xmm1, xmm2, xmm3", &[0xc4, 0xe2, 0xe9, 0xa8, 0xcb, 0xf4]),
    ("vfmsub213pd xmm1, xmm2, xmm3", &[0xc4, 0xe2, 0xe9, 0xaa, 0xcb, 0xf4]),
    ("vfnmadd213pd xmm1, xmm2, xmm3", &[0xc4, 0xe2, 0xe9, 0xac, 0xcb, 0xf4]),
    ("vfnmsub213pd xmm1, xmm2, xmm3", &[0xc4, 0xe2, 0xe9, 0xae, 0xcb, 0xf4]),
    ("vfmadd231pd xmm1, xmm2, xmm3", &[0xc4, 0xe2, 0xe9, 0xb8, 0xcb, 0xf4]),
    ("vfmsub231pd xmm1, xmm2, xmm3", &[0xc4, 0xe2, 0xe9, 0xba, 0xcb, 0xf4]),
    ("vfnmadd231pd xmm1, xmm2, xmm3", &[0xc4, 0xe2, 0xe9, 0xbc, 0xcb, 0xf4]),
    ("vfnmsub231pd xmm1, xmm2, xmm3", &[0xc4, 0xe2, 0xe9, 0xbe, 0xcb, 0xf4]),
    ("vfmadd231ss xmm1, xmm2, xmm3", &[0xc4, 0xe2, 0x69, 0xb9, 0xcb, 0xf4]),
    ("vfmsub231ss xmm1, xmm2, xmm3", &[0xc4, 0xe2, 0x69, 0xbb, 0xcb, 0xf4]),
    ("vfnmadd231ss xmm1, xmm2, xmm3", &[0xc4, 0xe2, 0x69, 0xbd, 0xcb, 0xf4]),
    ("vfnmsub231ss xmm1, xmm2, xmm3", &[0xc4, 0xe2, 0x69, 0xbf, 0xcb, 0xf4]),
    ("vfmadd213sd xmm1, xmm2, xmm3", &[0xc4, 0xe2, 0xe9, 0xa9, 0xcb, 0xf4]),
    ("vfmsub213sd xmm1, xmm2, xmm3", &[0xc4, 0xe2, 0xe9, 0xab, 0xcb, 0xf4]),
    ("vfnmadd213sd xmm1, xmm2, xmm3", &[0xc4, 0xe2, 0xe9, 0xad, 0xcb, 0xf4]),
    ("vfnmsub213sd xmm1, xmm2, xmm3", &[0xc4, 0xe2, 0xe9, 0xaf, 0xcb, 0xf4]),
];

#[cfg(feature = "jit")] // `histogram_key`
#[test]
fn only_min_and_max_ignore_mxcsr() {
    for (name, code) in LEGACY {
        let selects = name.starts_with("min") || name.starts_with("max");
        assert_inline(name, code, MXCSR_ROUND_DOWN_STICKY, selects);
        let mnemonic = name.split(' ').next().unwrap();
        let scalar = mnemonic.ends_with("ss") || mnemonic.ends_with("sd");
        // There some of these operands give an exact result, which stays inline.
        if cfg!(target_family = "wasm") && !selects {
            continue;
        }
        // An exact result raises nothing, and then only a flag that other code left in the host's
        // MXCSR sends it to the interpreter. The VM's starts without any.
        if cfg!(target_arch = "x86_64") && !selects && !raises(name, code) {
            continue;
        }
        let raises_inline = cfg!(target_arch = "aarch64") && scalar;
        assert_inline(name, code, MXCSR_RESET, selects || raises_inline);
    }
}

/// Whether `code`, as `assert_inline` runs it under `MXCSR_RESET`, sets a flag in MXCSR.
#[cfg(feature = "jit")]
fn raises(name: &str, code: &[u8]) -> bool {
    let mut harness = Harness::new(code);
    let double = is_double(name);
    fill(&mut harness, Operands::Positive, double, 0, MXCSR_RESET);
    harness.run_to_halt();
    harness.cpu.mxcsr != MXCSR_RESET
}

/// Results whose rounding error is far below the smallest denormal, or none: a test for an exact
/// result that computes the error (`emit_wasm/float.rs`, `push_inexact`) sees zero in both.
#[test]
fn results_with_a_vanishing_error_match_the_interpreter() {
    #[rustfmt::skip]
    const FORMS: [(&str, [&[u8]; 4]); 5] = [
        ("add", [&[0xf3, 0x0f, 0x58, 0xca, 0xf4], &[0xf2, 0x0f, 0x58, 0xca, 0xf4], &[0x0f, 0x58, 0xca, 0xf4], &[0x66, 0x0f, 0x58, 0xca, 0xf4]]),
        ("sub", [&[0xf3, 0x0f, 0x5c, 0xca, 0xf4], &[0xf2, 0x0f, 0x5c, 0xca, 0xf4], &[0x0f, 0x5c, 0xca, 0xf4], &[0x66, 0x0f, 0x5c, 0xca, 0xf4]]),
        ("mul", [&[0xf3, 0x0f, 0x59, 0xca, 0xf4], &[0xf2, 0x0f, 0x59, 0xca, 0xf4], &[0x0f, 0x59, 0xca, 0xf4], &[0x66, 0x0f, 0x59, 0xca, 0xf4]]),
        ("div", [&[0xf3, 0x0f, 0x5e, 0xca, 0xf4], &[0xf2, 0x0f, 0x5e, 0xca, 0xf4], &[0x0f, 0x5e, 0xca, 0xf4], &[0x66, 0x0f, 0x5e, 0xca, 0xf4]]),
        ("sqrt", [&[0xf3, 0x0f, 0x51, 0xca, 0xf4], &[0xf2, 0x0f, 0x51, 0xca, 0xf4], &[0x0f, 0x51, 0xca, 0xf4], &[0x66, 0x0f, 0x51, 0xca, 0xf4]]),
    ];
    for double in [false, true] {
        let one_up = |exponent, ulps| compose(double, false, exponent, ulps);
        // About half the lowest normal exponent, and just above all of it (even, for the root).
        let (half, lowest) = if double { (-490, -1000) } else { (-55, -120) };
        let pairs = [
            (one_up(half, 1), one_up(half - 10, 1)),
            (one_up(lowest, 2), one_up(0, 1)),
            (one_up(lowest, 1 << 20), one_up(0, 1 << 10)),
            (one_up(0, 2), one_up(lowest, 2)),
            (one_up(0, 0), one_up(if double { -60 } else { -30 }, 0)),
            (one_up(0, 1), one_up(0, 1)),
            (one_up(3, 0), one_up(1, 0)),
            (one_up(2, 0), one_up(4, 0)),
        ];
        for (name, encodings) in FORMS {
            for packed in [false, true] {
                let code = warmed(encodings[2 * packed as usize + double as usize]);
                for (first, second) in pairs {
                    for mxcsr in MXCSRS {
                        let every = |value: u64| {
                            if double {
                                value as u128 | (value as u128) << 64
                            } else {
                                value as u128 * 0x0000_0001_0000_0001_0000_0001_0000_0001
                            }
                        };
                        let result = run_serialized(&code, |harness| {
                            fill(harness, Operands::Positive, double, 0, mxcsr);
                            harness.cpu.xmm[1] = every(first);
                            harness.cpu.xmm[2] = every(second);
                        });
                        if let Some(difference) = difference_in(&result, HOT_RAM) {
                            panic!(
                                "{name}, double {double}, packed {packed}, {first:#x} and \
                                 {second:#x}, mxcsr {mxcsr:#x}: {difference}"
                            );
                        }
                    }
                }
            }
        }
    }
}

/// Whole numbers in doubles never set the precision flag (awk, JavaScript), and need not go to
/// the interpreter for it. aarch64 and x86-64 have their own ways and tests.
#[cfg(target_family = "wasm")]
#[test]
fn exact_results_stay_in_generated_code_before_the_precision_flag() {
    #[rustfmt::skip]
    let table: &[(&str, &[u8])] = &[
        ("addsd xmm1, xmm2", &[0xf2, 0x0f, 0x58, 0xca, 0xf4]),
        ("subsd xmm1, [rbx]", &[0xf2, 0x0f, 0x5c, 0x0b, 0xf4]),
        ("mulsd xmm1, xmm2", &[0xf2, 0x0f, 0x59, 0xca, 0xf4]),
        ("divsd xmm1, xmm2", &[0xf2, 0x0f, 0x5e, 0xca, 0xf4]),
        ("sqrtsd xmm1, xmm2", &[0xf2, 0x0f, 0x51, 0xca, 0xf4]),
        ("addpd xmm1, xmm2", &[0x66, 0x0f, 0x58, 0xca, 0xf4]),
        ("cvttsd2si eax, xmm1", &[0xf2, 0x0f, 0x2c, 0xc1, 0xf4]),
        ("cvtsd2si rax, xmm1", &[0xf2, 0x48, 0x0f, 0x2d, 0xc1, 0xf4]),
    ];
    const TWELVE: u64 = 0x4028_0000_0000_0000;
    const FOUR: u64 = 0x4010_0000_0000_0000;
    for (name, code) in table {
        assert_inline_with(name, code, |harness| {
            fill(harness, Operands::Positive, true, 0, MXCSR_RESET);
            harness.cpu.xmm[1] = TWELVE as u128 | (TWELVE as u128) << 64;
            harness.cpu.xmm[2] = FOUR as u128 | (FOUR as u128) << 64;
            let address = harness.cpu.gpr[3];
            harness.write_u64(address, FOUR);
        });
    }
}

/// A float instruction between one that writes flags and the jcc that reads them, where the exact
/// result, the interpreter's (which may fault) or a budget that runs out ends the block: every
/// way out hands over the flags from before it. Stopped after every few instructions.
#[test]
fn pending_flags_survive_every_way_out_of_a_float_instruction() {
    #[rustfmt::skip]
    const PRODUCERS: &[&[u8]] = &[
        &[0x48, 0x29, 0xf0],                   // sub rax, rsi
        &[0x48, 0x39, 0xf0],                   // cmp rax, rsi
        &[0x48, 0xd1, 0xe0],                   // shl rax, 1 (CF from the operand)
        &[0x48, 0x11, 0xf0],                   // adc rax, rsi
        &[0x85, 0xf0],                         // test eax, esi
        &[0x48, 0xff, 0xc6],                   // inc rsi (CF is older)
        &[0x48, 0x01, 0xf0, 0x48, 0xd3, 0xe6], // add rax, rsi; shl rsi, cl
        &[0x48, 0x0f, 0xba, 0xe6, 0x3f],       // bt rsi, 63
    ];
    #[rustfmt::skip]
    const FLOATS: &[(&str, bool, &[u8])] = &[
        ("addsd xmm1, xmm2", true, &[0xf2, 0x0f, 0x58, 0xca]),
        ("mulsd xmm1, qword ptr [rbx+8]", true, &[0xf2, 0x0f, 0x59, 0x4b, 0x08]),
        ("divpd xmm1, xmm2", true, &[0x66, 0x0f, 0x5e, 0xca]),
        ("sqrtsd xmm1, xmm2", true, &[0xf2, 0x0f, 0x51, 0xca]),
        ("addps xmm1, xmm2", false, &[0x0f, 0x58, 0xca]),
        ("vfmadd231sd xmm1, xmm2, xmm3", true, &[0xc4, 0xe2, 0xe9, 0xb9, 0xcb]),
        ("cvttsd2si edi, xmm1", true, &[0xf2, 0x0f, 0x2c, 0xf9]),
        ("ucomisd xmm1, xmm2", true, &[0x66, 0x0f, 0x2e, 0xca]),
    ];
    /// Every exception unmasked.
    const UNMASKED: u32 = 0;
    const LONGEST_SLICE: u64 = 9;
    let _guard = super::serialize_jit_tests();
    for producer in PRODUCERS {
        for (name, double, float) in FLOATS {
            let body = [
                producer,
                *float,
                &[0x76, 0x04],             // jbe +4
                &[0x48, 0x8d, 0x52, 0x01], // lea rdx, [rdx + 1]
                &[0x41, 0x0f, 0x98, 0xc0], // sets r8b
                &[0xff, 0xc9],             // dec ecx
            ]
            .concat();
            let mut code = vec![0xb9, 3, 0, 0, 0]; // mov ecx, 3
            code.extend(&body);
            code.extend([0x75, (body.len() as u8 + 2).wrapping_neg(), HLT]); // jnz body
            for operands in [Operands::Ordinary, Operands::Exact, Operands::Edges] {
                for mxcsr in MXCSRS.into_iter().chain([UNMASKED]) {
                    for slice in 1..=LONGEST_SLICE {
                        let start = || {
                            let mut harness = Harness::new(&code);
                            fill(&mut harness, operands, *double, slice, mxcsr);
                            harness.cpu.gpr[RAX] = 0x8000_0000_0000_0001;
                            harness.cpu.gpr[RDX] = 0;
                            harness.cpu.gpr[RSI] = 0xc000_0000_0000_0003;
                            harness
                        };
                        let (mut oracle, mut jit) = (start(), start());
                        if !jit.enable_jit() {
                            return;
                        }
                        loop {
                            let stop = jit.run(slice);
                            let behind = jit.cpu.icount - oracle.cpu.icount;
                            let expected = oracle.run(behind);
                            assert!(
                                stop == expected && jit.snapshot() == oracle.snapshot(),
                                "{producer:02x?}, `{name}`, {operands:?}, mxcsr {mxcsr:#x}, \
                                 slices of {slice}: {stop:?}\n{}\ninterpreter: {expected:?}\n{}",
                                jit.cpu.dump_regs(),
                                oracle.cpu.dump_regs()
                            );
                            if stop != Stop::Limit {
                                break;
                            }
                        }
                    }
                }
            }
        }
    }
}

/// Zero results that are exact by construction (`docs/plans/31-host-fpu.md`): a product with a
/// zero factor, a zero dividend, the square root of a zero, a sum or difference that cancels.
/// Windows 11 runs millions of them a second (mulps by a zero lane, subps of equal values).
/// Registers as `zero_result_setup` leaves them; each case ends in `hlt`.
const EXACT_ZEROS: &[(&str, &[u8])] = &[
    ("mulps xmm1, xmm2", &[0x0f, 0x59, 0xca, 0xf4]),
    ("mulps xmm1, xmm5", &[0x0f, 0x59, 0xcd, 0xf4]),
    ("mulss xmm1, xmm2", &[0xf3, 0x0f, 0x59, 0xca, 0xf4]),
    ("mulpd xmm1, xmm2", &[0x66, 0x0f, 0x59, 0xca, 0xf4]),
    ("mulps xmm1, [rbx]", &[0x0f, 0x59, 0x0b, 0xf4]),
    ("divps xmm2, xmm1", &[0x0f, 0x5e, 0xd1, 0xf4]),
    ("divss xmm2, xmm1", &[0xf3, 0x0f, 0x5e, 0xd1, 0xf4]),
    ("sqrtps xmm1, xmm2", &[0x0f, 0x51, 0xca, 0xf4]),
    ("addps xmm1, xmm3", &[0x0f, 0x58, 0xcb, 0xf4]),
    ("subps xmm1, xmm4", &[0x0f, 0x5c, 0xcc, 0xf4]),
    ("subss xmm1, xmm4", &[0xf3, 0x0f, 0x5c, 0xcc, 0xf4]),
    ("subpd xmm1, xmm1", &[0x66, 0x0f, 0x5c, 0xc9, 0xf4]),
    ("vmulps xmm6, xmm1, xmm2", &[0xc5, 0xf0, 0x59, 0xf2, 0xf4]),
    ("vsubps ymm6, ymm1, ymm1", &[0xc5, 0xf4, 0x5c, 0xf1, 0xf4]),
];

/// A zero dividend or factor whose result is a NaN, not a zero: the exact-zero rule must leave
/// these refused (they raise invalid).
const ZERO_OPERAND_NANS: &[(&str, &[u8])] = &[
    ("divps xmm2, xmm2", &[0x0f, 0x5e, 0xd2, 0xf4]),
    ("divsd xmm2, xmm2", &[0xf2, 0x0f, 0x5e, 0xd2, 0xf4]),
];

/// `fill` with positive ordinary operands, then: xmm2 zeros (a negative one in element 1),
/// xmm3 = -xmm1, xmm4 = xmm1, xmm5 = xmm1 with its even elements zero, and zeros in the first
/// 16 bytes at rbx.
fn zero_result_setup(harness: &mut Harness, double: bool, seed: u64, mxcsr: u32) {
    fill(harness, Operands::Positive, double, seed, mxcsr);
    let (element_bits, elements) = if double { (64, 2) } else { (32, 4) };
    let element_mask = u128::MAX >> (128 - element_bits);
    let sign = 1u128 << (element_bits - 1);
    let every = |pick: &dyn Fn(usize) -> u128| {
        (0..elements).fold(0, |v, i| v | pick(i) << (element_bits * i))
    };
    let first = harness.cpu.xmm[1];
    let element = |i: usize| (first >> (element_bits * i)) & element_mask;
    harness.cpu.xmm[2] = sign << element_bits;
    harness.cpu.ymm_hi[2] = 0;
    harness.cpu.xmm[3] = every(&|i| element(i) ^ sign);
    harness.cpu.xmm[4] = first;
    harness.cpu.xmm[5] = every(&|i| if i % 2 == 0 { 0 } else { element(i) });
    let address = harness.cpu.gpr[3];
    harness.write(address, &[0; 16]);
}

#[test]
fn exact_zero_results_match_the_interpreter() {
    for (name, code) in EXACT_ZEROS.iter().chain(ZERO_OPERAND_NANS) {
        let code = warmed(code);
        let double = is_double(name);
        for mxcsr in MXCSRS {
            for seed in 0..SEEDS {
                let result = run_serialized(&code, |harness| {
                    zero_result_setup(harness, double, seed, mxcsr)
                });
                if let Some(difference) = difference_in(&result, HOT_RAM) {
                    panic!(
                        "`{name}`, mxcsr {mxcsr:#x}, seed {seed}: jit differs from the \
                         interpreter, {difference}"
                    );
                }
            }
        }
    }
}

#[cfg(feature = "jit")] // `histogram_key`
#[test]
fn exact_zero_results_run_without_the_interpreter() {
    for (name, code) in EXACT_ZEROS {
        let double = is_double(name);
        assert_inline_with(name, code, |harness| {
            zero_result_setup(harness, double, 0, MXCSR_DAZ_FTZ_STICKY)
        });
    }
}

#[cfg(feature = "jit")] // `histogram_key`
fn assert_inline(name: &str, code: &[u8], mxcsr: u32, inline: bool) {
    // Once: repeating `vmulps xmm1, xmm1, xmm1` would overflow and rightly leave the domain.
    let instruction = &code[..code.len() - 1];
    let code = warmed(code);
    let mut harness = Harness::new(&code);
    if !harness.enable_jit() {
        return;
    }
    fill(&mut harness, Operands::Positive, is_double(name), 0, mxcsr);
    // What stays inline depends on MXCSR only for the checked lowerings.
    harness.cpu.test_guarded_float = true;
    assert_eq!(
        interpreted_runs(&mut harness, instruction).is_none(),
        inline,
        "{name} under mxcsr {mxcsr:#x}"
    );
}

/// Runs the harness and tells how often `instruction` went through the interpreter.
#[cfg(feature = "jit")] // `histogram_key`
fn interpreted_runs(harness: &mut Harness, instruction: &[u8]) -> Option<u64> {
    harness.cpu.helper_histogram = Some(Default::default());
    let _ = harness.run(1000);
    let key = crate::cpu::decode::decode(instruction)
        .unwrap()
        .histogram_key();
    harness
        .cpu
        .helper_histogram
        .as_ref()
        .unwrap()
        .get(&key)
        .copied()
}

/// With an exact host and every exception masked, nothing about the operands or MXCSR sends a
/// form to the interpreter, bar the FMAs on an x86-64 without FMA3.
#[cfg(feature = "jit")] // `histogram_key`
#[test]
fn no_operand_or_mode_leaves_an_exact_host() {
    if !super::host_float_is_exact() {
        return;
    }
    #[cfg(target_arch = "x86_64")]
    let host_fma = super::emit_x64::HostVectorFeatures::detect().fma;
    #[cfg(not(target_arch = "x86_64"))]
    let host_fma = true;
    let fused: &[_] = if host_fma { &[FMA_VEX, FMA_EVEX] } else { &[] };
    for &table in [LEGACY, VEX, EVEX, SCALAR, CONVERT, COMPARE]
        .iter()
        .chain(fused)
    {
        for (name, code) in table {
            for mxcsr in [MXCSR_RESET, MXCSR_ROUND_DOWN_STICKY, MXCSR_DAZ_FTZ_STICKY] {
                let mut harness = Harness::new(&warmed(code));
                assert!(harness.enable_jit());
                fill(&mut harness, Operands::Edges, is_double(name), 0, mxcsr);
                assert_eq!(
                    interpreted_runs(&mut harness, &code[..code.len() - 1]),
                    None,
                    "{name} under mxcsr {mxcsr:#x}"
                );
            }
        }
    }
}

const LEGACY: &[(&str, &[u8])] = &[
    ("sqrtps xmm1, xmm2", &[0x0f, 0x51, 0xca, 0xf4]),
    ("sqrtps xmm1, [rbx+16]", &[0x0f, 0x51, 0x4b, 0x10, 0xf4]),
    ("sqrtps xmm9, xmm1", &[0x44, 0x0f, 0x51, 0xc9, 0xf4]),
    ("sqrtpd xmm1, xmm2", &[0x66, 0x0f, 0x51, 0xca, 0xf4]),
    (
        "sqrtpd xmm1, [rbx+16]",
        &[0x66, 0x0f, 0x51, 0x4b, 0x10, 0xf4],
    ),
    ("sqrtpd xmm9, xmm1", &[0x66, 0x44, 0x0f, 0x51, 0xc9, 0xf4]),
    ("sqrtss xmm1, xmm2", &[0xf3, 0x0f, 0x51, 0xca, 0xf4]),
    (
        "sqrtss xmm1, dword ptr [rbx+4]",
        &[0xf3, 0x0f, 0x51, 0x4b, 0x04, 0xf4],
    ),
    ("sqrtss xmm9, xmm1", &[0xf3, 0x44, 0x0f, 0x51, 0xc9, 0xf4]),
    ("sqrtsd xmm1, xmm2", &[0xf2, 0x0f, 0x51, 0xca, 0xf4]),
    (
        "sqrtsd xmm1, qword ptr [rbx+8]",
        &[0xf2, 0x0f, 0x51, 0x4b, 0x08, 0xf4],
    ),
    ("sqrtsd xmm9, xmm1", &[0xf2, 0x44, 0x0f, 0x51, 0xc9, 0xf4]),
    ("addps xmm1, xmm2", &[0x0f, 0x58, 0xca, 0xf4]),
    ("addps xmm1, [rbx+16]", &[0x0f, 0x58, 0x4b, 0x10, 0xf4]),
    ("addps xmm9, xmm1", &[0x44, 0x0f, 0x58, 0xc9, 0xf4]),
    ("addpd xmm1, xmm2", &[0x66, 0x0f, 0x58, 0xca, 0xf4]),
    (
        "addpd xmm1, [rbx+16]",
        &[0x66, 0x0f, 0x58, 0x4b, 0x10, 0xf4],
    ),
    ("addpd xmm9, xmm1", &[0x66, 0x44, 0x0f, 0x58, 0xc9, 0xf4]),
    ("addss xmm1, xmm2", &[0xf3, 0x0f, 0x58, 0xca, 0xf4]),
    (
        "addss xmm1, dword ptr [rbx+4]",
        &[0xf3, 0x0f, 0x58, 0x4b, 0x04, 0xf4],
    ),
    ("addss xmm9, xmm1", &[0xf3, 0x44, 0x0f, 0x58, 0xc9, 0xf4]),
    ("addsd xmm1, xmm2", &[0xf2, 0x0f, 0x58, 0xca, 0xf4]),
    (
        "addsd xmm1, qword ptr [rbx+8]",
        &[0xf2, 0x0f, 0x58, 0x4b, 0x08, 0xf4],
    ),
    ("addsd xmm9, xmm1", &[0xf2, 0x44, 0x0f, 0x58, 0xc9, 0xf4]),
    ("mulps xmm1, xmm2", &[0x0f, 0x59, 0xca, 0xf4]),
    ("mulps xmm1, [rbx+16]", &[0x0f, 0x59, 0x4b, 0x10, 0xf4]),
    ("mulps xmm9, xmm1", &[0x44, 0x0f, 0x59, 0xc9, 0xf4]),
    ("mulpd xmm1, xmm2", &[0x66, 0x0f, 0x59, 0xca, 0xf4]),
    (
        "mulpd xmm1, [rbx+16]",
        &[0x66, 0x0f, 0x59, 0x4b, 0x10, 0xf4],
    ),
    ("mulpd xmm9, xmm1", &[0x66, 0x44, 0x0f, 0x59, 0xc9, 0xf4]),
    ("mulss xmm1, xmm2", &[0xf3, 0x0f, 0x59, 0xca, 0xf4]),
    (
        "mulss xmm1, dword ptr [rbx+4]",
        &[0xf3, 0x0f, 0x59, 0x4b, 0x04, 0xf4],
    ),
    ("mulss xmm9, xmm1", &[0xf3, 0x44, 0x0f, 0x59, 0xc9, 0xf4]),
    ("mulsd xmm1, xmm2", &[0xf2, 0x0f, 0x59, 0xca, 0xf4]),
    (
        "mulsd xmm1, qword ptr [rbx+8]",
        &[0xf2, 0x0f, 0x59, 0x4b, 0x08, 0xf4],
    ),
    ("mulsd xmm9, xmm1", &[0xf2, 0x44, 0x0f, 0x59, 0xc9, 0xf4]),
    ("subps xmm1, xmm2", &[0x0f, 0x5c, 0xca, 0xf4]),
    ("subps xmm1, [rbx+16]", &[0x0f, 0x5c, 0x4b, 0x10, 0xf4]),
    ("subps xmm9, xmm1", &[0x44, 0x0f, 0x5c, 0xc9, 0xf4]),
    ("subpd xmm1, xmm2", &[0x66, 0x0f, 0x5c, 0xca, 0xf4]),
    (
        "subpd xmm1, [rbx+16]",
        &[0x66, 0x0f, 0x5c, 0x4b, 0x10, 0xf4],
    ),
    ("subpd xmm9, xmm1", &[0x66, 0x44, 0x0f, 0x5c, 0xc9, 0xf4]),
    ("subss xmm1, xmm2", &[0xf3, 0x0f, 0x5c, 0xca, 0xf4]),
    (
        "subss xmm1, dword ptr [rbx+4]",
        &[0xf3, 0x0f, 0x5c, 0x4b, 0x04, 0xf4],
    ),
    ("subss xmm9, xmm1", &[0xf3, 0x44, 0x0f, 0x5c, 0xc9, 0xf4]),
    ("subsd xmm1, xmm2", &[0xf2, 0x0f, 0x5c, 0xca, 0xf4]),
    (
        "subsd xmm1, qword ptr [rbx+8]",
        &[0xf2, 0x0f, 0x5c, 0x4b, 0x08, 0xf4],
    ),
    ("subsd xmm9, xmm1", &[0xf2, 0x44, 0x0f, 0x5c, 0xc9, 0xf4]),
    ("minps xmm1, xmm2", &[0x0f, 0x5d, 0xca, 0xf4]),
    ("minps xmm1, [rbx+16]", &[0x0f, 0x5d, 0x4b, 0x10, 0xf4]),
    ("minps xmm9, xmm1", &[0x44, 0x0f, 0x5d, 0xc9, 0xf4]),
    ("minpd xmm1, xmm2", &[0x66, 0x0f, 0x5d, 0xca, 0xf4]),
    (
        "minpd xmm1, [rbx+16]",
        &[0x66, 0x0f, 0x5d, 0x4b, 0x10, 0xf4],
    ),
    ("minpd xmm9, xmm1", &[0x66, 0x44, 0x0f, 0x5d, 0xc9, 0xf4]),
    ("minss xmm1, xmm2", &[0xf3, 0x0f, 0x5d, 0xca, 0xf4]),
    (
        "minss xmm1, dword ptr [rbx+4]",
        &[0xf3, 0x0f, 0x5d, 0x4b, 0x04, 0xf4],
    ),
    ("minss xmm9, xmm1", &[0xf3, 0x44, 0x0f, 0x5d, 0xc9, 0xf4]),
    ("minsd xmm1, xmm2", &[0xf2, 0x0f, 0x5d, 0xca, 0xf4]),
    (
        "minsd xmm1, qword ptr [rbx+8]",
        &[0xf2, 0x0f, 0x5d, 0x4b, 0x08, 0xf4],
    ),
    ("minsd xmm9, xmm1", &[0xf2, 0x44, 0x0f, 0x5d, 0xc9, 0xf4]),
    ("divps xmm1, xmm2", &[0x0f, 0x5e, 0xca, 0xf4]),
    ("divps xmm1, [rbx+16]", &[0x0f, 0x5e, 0x4b, 0x10, 0xf4]),
    ("divps xmm9, xmm1", &[0x44, 0x0f, 0x5e, 0xc9, 0xf4]),
    ("divpd xmm1, xmm2", &[0x66, 0x0f, 0x5e, 0xca, 0xf4]),
    (
        "divpd xmm1, [rbx+16]",
        &[0x66, 0x0f, 0x5e, 0x4b, 0x10, 0xf4],
    ),
    ("divpd xmm9, xmm1", &[0x66, 0x44, 0x0f, 0x5e, 0xc9, 0xf4]),
    ("divss xmm1, xmm2", &[0xf3, 0x0f, 0x5e, 0xca, 0xf4]),
    (
        "divss xmm1, dword ptr [rbx+4]",
        &[0xf3, 0x0f, 0x5e, 0x4b, 0x04, 0xf4],
    ),
    ("divss xmm9, xmm1", &[0xf3, 0x44, 0x0f, 0x5e, 0xc9, 0xf4]),
    ("divsd xmm1, xmm2", &[0xf2, 0x0f, 0x5e, 0xca, 0xf4]),
    (
        "divsd xmm1, qword ptr [rbx+8]",
        &[0xf2, 0x0f, 0x5e, 0x4b, 0x08, 0xf4],
    ),
    ("divsd xmm9, xmm1", &[0xf2, 0x44, 0x0f, 0x5e, 0xc9, 0xf4]),
    ("maxps xmm1, xmm2", &[0x0f, 0x5f, 0xca, 0xf4]),
    ("maxps xmm1, [rbx+16]", &[0x0f, 0x5f, 0x4b, 0x10, 0xf4]),
    ("maxps xmm9, xmm1", &[0x44, 0x0f, 0x5f, 0xc9, 0xf4]),
    ("maxpd xmm1, xmm2", &[0x66, 0x0f, 0x5f, 0xca, 0xf4]),
    (
        "maxpd xmm1, [rbx+16]",
        &[0x66, 0x0f, 0x5f, 0x4b, 0x10, 0xf4],
    ),
    ("maxpd xmm9, xmm1", &[0x66, 0x44, 0x0f, 0x5f, 0xc9, 0xf4]),
    ("maxss xmm1, xmm2", &[0xf3, 0x0f, 0x5f, 0xca, 0xf4]),
    (
        "maxss xmm1, dword ptr [rbx+4]",
        &[0xf3, 0x0f, 0x5f, 0x4b, 0x04, 0xf4],
    ),
    ("maxss xmm9, xmm1", &[0xf3, 0x44, 0x0f, 0x5f, 0xc9, 0xf4]),
    ("maxsd xmm1, xmm2", &[0xf2, 0x0f, 0x5f, 0xca, 0xf4]),
    (
        "maxsd xmm1, qword ptr [rbx+8]",
        &[0xf2, 0x0f, 0x5f, 0x4b, 0x08, 0xf4],
    ),
    ("maxsd xmm9, xmm1", &[0xf2, 0x44, 0x0f, 0x5f, 0xc9, 0xf4]),
];

const VEX: &[(&str, &[u8])] = &[
    ("vsqrtps xmm1, xmm2", &[0xc5, 0xf8, 0x51, 0xca, 0xf4]),
    (
        "vsqrtps ymm1, ymmword ptr [rbx+32]",
        &[0xc5, 0xfc, 0x51, 0x4b, 0x20, 0xf4],
    ),
    ("vsqrtpd xmm1, xmm2", &[0xc5, 0xf9, 0x51, 0xca, 0xf4]),
    (
        "vsqrtpd ymm1, ymmword ptr [rbx+32]",
        &[0xc5, 0xfd, 0x51, 0x4b, 0x20, 0xf4],
    ),
    ("vsqrtss xmm1, xmm2, xmm3", &[0xc5, 0xea, 0x51, 0xcb, 0xf4]),
    (
        "vsqrtss xmm1, xmm2, dword ptr [rbx+4]",
        &[0xc5, 0xea, 0x51, 0x4b, 0x04, 0xf4],
    ),
    ("vsqrtsd xmm1, xmm2, xmm3", &[0xc5, 0xeb, 0x51, 0xcb, 0xf4]),
    (
        "vsqrtsd xmm1, xmm2, qword ptr [rbx+8]",
        &[0xc5, 0xeb, 0x51, 0x4b, 0x08, 0xf4],
    ),
    ("vaddps xmm1, xmm2, xmm3", &[0xc5, 0xe8, 0x58, 0xcb, 0xf4]),
    ("vaddps ymm1, ymm2, ymm3", &[0xc5, 0xec, 0x58, 0xcb, 0xf4]),
    (
        "vaddps ymm1, ymm2, ymmword ptr [rbx+32]",
        &[0xc5, 0xec, 0x58, 0x4b, 0x20, 0xf4],
    ),
    ("vaddps xmm1, xmm1, xmm1", &[0xc5, 0xf0, 0x58, 0xc9, 0xf4]),
    ("vaddpd xmm1, xmm2, xmm3", &[0xc5, 0xe9, 0x58, 0xcb, 0xf4]),
    ("vaddpd ymm1, ymm2, ymm3", &[0xc5, 0xed, 0x58, 0xcb, 0xf4]),
    (
        "vaddpd ymm1, ymm2, ymmword ptr [rbx+32]",
        &[0xc5, 0xed, 0x58, 0x4b, 0x20, 0xf4],
    ),
    ("vaddpd xmm1, xmm1, xmm1", &[0xc5, 0xf1, 0x58, 0xc9, 0xf4]),
    ("vaddss xmm1, xmm2, xmm3", &[0xc5, 0xea, 0x58, 0xcb, 0xf4]),
    (
        "vaddss xmm1, xmm2, dword ptr [rbx+4]",
        &[0xc5, 0xea, 0x58, 0x4b, 0x04, 0xf4],
    ),
    ("vaddsd xmm1, xmm2, xmm3", &[0xc5, 0xeb, 0x58, 0xcb, 0xf4]),
    (
        "vaddsd xmm1, xmm2, qword ptr [rbx+8]",
        &[0xc5, 0xeb, 0x58, 0x4b, 0x08, 0xf4],
    ),
    ("vmulps xmm1, xmm2, xmm3", &[0xc5, 0xe8, 0x59, 0xcb, 0xf4]),
    ("vmulps ymm1, ymm2, ymm3", &[0xc5, 0xec, 0x59, 0xcb, 0xf4]),
    (
        "vmulps ymm1, ymm2, ymmword ptr [rbx+32]",
        &[0xc5, 0xec, 0x59, 0x4b, 0x20, 0xf4],
    ),
    ("vmulps xmm1, xmm1, xmm1", &[0xc5, 0xf0, 0x59, 0xc9, 0xf4]),
    ("vmulpd xmm1, xmm2, xmm3", &[0xc5, 0xe9, 0x59, 0xcb, 0xf4]),
    ("vmulpd ymm1, ymm2, ymm3", &[0xc5, 0xed, 0x59, 0xcb, 0xf4]),
    (
        "vmulpd ymm1, ymm2, ymmword ptr [rbx+32]",
        &[0xc5, 0xed, 0x59, 0x4b, 0x20, 0xf4],
    ),
    ("vmulpd xmm1, xmm1, xmm1", &[0xc5, 0xf1, 0x59, 0xc9, 0xf4]),
    ("vmulss xmm1, xmm2, xmm3", &[0xc5, 0xea, 0x59, 0xcb, 0xf4]),
    (
        "vmulss xmm1, xmm2, dword ptr [rbx+4]",
        &[0xc5, 0xea, 0x59, 0x4b, 0x04, 0xf4],
    ),
    ("vmulsd xmm1, xmm2, xmm3", &[0xc5, 0xeb, 0x59, 0xcb, 0xf4]),
    (
        "vmulsd xmm1, xmm2, qword ptr [rbx+8]",
        &[0xc5, 0xeb, 0x59, 0x4b, 0x08, 0xf4],
    ),
    ("vsubps xmm1, xmm2, xmm3", &[0xc5, 0xe8, 0x5c, 0xcb, 0xf4]),
    ("vsubps ymm1, ymm2, ymm3", &[0xc5, 0xec, 0x5c, 0xcb, 0xf4]),
    (
        "vsubps ymm1, ymm2, ymmword ptr [rbx+32]",
        &[0xc5, 0xec, 0x5c, 0x4b, 0x20, 0xf4],
    ),
    ("vsubps xmm1, xmm1, xmm1", &[0xc5, 0xf0, 0x5c, 0xc9, 0xf4]),
    ("vsubpd xmm1, xmm2, xmm3", &[0xc5, 0xe9, 0x5c, 0xcb, 0xf4]),
    ("vsubpd ymm1, ymm2, ymm3", &[0xc5, 0xed, 0x5c, 0xcb, 0xf4]),
    (
        "vsubpd ymm1, ymm2, ymmword ptr [rbx+32]",
        &[0xc5, 0xed, 0x5c, 0x4b, 0x20, 0xf4],
    ),
    ("vsubpd xmm1, xmm1, xmm1", &[0xc5, 0xf1, 0x5c, 0xc9, 0xf4]),
    ("vsubss xmm1, xmm2, xmm3", &[0xc5, 0xea, 0x5c, 0xcb, 0xf4]),
    (
        "vsubss xmm1, xmm2, dword ptr [rbx+4]",
        &[0xc5, 0xea, 0x5c, 0x4b, 0x04, 0xf4],
    ),
    ("vsubsd xmm1, xmm2, xmm3", &[0xc5, 0xeb, 0x5c, 0xcb, 0xf4]),
    (
        "vsubsd xmm1, xmm2, qword ptr [rbx+8]",
        &[0xc5, 0xeb, 0x5c, 0x4b, 0x08, 0xf4],
    ),
    ("vminps xmm1, xmm2, xmm3", &[0xc5, 0xe8, 0x5d, 0xcb, 0xf4]),
    ("vminps ymm1, ymm2, ymm3", &[0xc5, 0xec, 0x5d, 0xcb, 0xf4]),
    (
        "vminps ymm1, ymm2, ymmword ptr [rbx+32]",
        &[0xc5, 0xec, 0x5d, 0x4b, 0x20, 0xf4],
    ),
    ("vminps xmm1, xmm1, xmm1", &[0xc5, 0xf0, 0x5d, 0xc9, 0xf4]),
    ("vminpd xmm1, xmm2, xmm3", &[0xc5, 0xe9, 0x5d, 0xcb, 0xf4]),
    ("vminpd ymm1, ymm2, ymm3", &[0xc5, 0xed, 0x5d, 0xcb, 0xf4]),
    (
        "vminpd ymm1, ymm2, ymmword ptr [rbx+32]",
        &[0xc5, 0xed, 0x5d, 0x4b, 0x20, 0xf4],
    ),
    ("vminpd xmm1, xmm1, xmm1", &[0xc5, 0xf1, 0x5d, 0xc9, 0xf4]),
    ("vminss xmm1, xmm2, xmm3", &[0xc5, 0xea, 0x5d, 0xcb, 0xf4]),
    (
        "vminss xmm1, xmm2, dword ptr [rbx+4]",
        &[0xc5, 0xea, 0x5d, 0x4b, 0x04, 0xf4],
    ),
    ("vminsd xmm1, xmm2, xmm3", &[0xc5, 0xeb, 0x5d, 0xcb, 0xf4]),
    (
        "vminsd xmm1, xmm2, qword ptr [rbx+8]",
        &[0xc5, 0xeb, 0x5d, 0x4b, 0x08, 0xf4],
    ),
    ("vdivps xmm1, xmm2, xmm3", &[0xc5, 0xe8, 0x5e, 0xcb, 0xf4]),
    ("vdivps ymm1, ymm2, ymm3", &[0xc5, 0xec, 0x5e, 0xcb, 0xf4]),
    (
        "vdivps ymm1, ymm2, ymmword ptr [rbx+32]",
        &[0xc5, 0xec, 0x5e, 0x4b, 0x20, 0xf4],
    ),
    ("vdivps xmm1, xmm1, xmm1", &[0xc5, 0xf0, 0x5e, 0xc9, 0xf4]),
    ("vdivpd xmm1, xmm2, xmm3", &[0xc5, 0xe9, 0x5e, 0xcb, 0xf4]),
    ("vdivpd ymm1, ymm2, ymm3", &[0xc5, 0xed, 0x5e, 0xcb, 0xf4]),
    (
        "vdivpd ymm1, ymm2, ymmword ptr [rbx+32]",
        &[0xc5, 0xed, 0x5e, 0x4b, 0x20, 0xf4],
    ),
    ("vdivpd xmm1, xmm1, xmm1", &[0xc5, 0xf1, 0x5e, 0xc9, 0xf4]),
    ("vdivss xmm1, xmm2, xmm3", &[0xc5, 0xea, 0x5e, 0xcb, 0xf4]),
    (
        "vdivss xmm1, xmm2, dword ptr [rbx+4]",
        &[0xc5, 0xea, 0x5e, 0x4b, 0x04, 0xf4],
    ),
    ("vdivsd xmm1, xmm2, xmm3", &[0xc5, 0xeb, 0x5e, 0xcb, 0xf4]),
    (
        "vdivsd xmm1, xmm2, qword ptr [rbx+8]",
        &[0xc5, 0xeb, 0x5e, 0x4b, 0x08, 0xf4],
    ),
    ("vmaxps xmm1, xmm2, xmm3", &[0xc5, 0xe8, 0x5f, 0xcb, 0xf4]),
    ("vmaxps ymm1, ymm2, ymm3", &[0xc5, 0xec, 0x5f, 0xcb, 0xf4]),
    (
        "vmaxps ymm1, ymm2, ymmword ptr [rbx+32]",
        &[0xc5, 0xec, 0x5f, 0x4b, 0x20, 0xf4],
    ),
    ("vmaxps xmm1, xmm1, xmm1", &[0xc5, 0xf0, 0x5f, 0xc9, 0xf4]),
    ("vmaxpd xmm1, xmm2, xmm3", &[0xc5, 0xe9, 0x5f, 0xcb, 0xf4]),
    ("vmaxpd ymm1, ymm2, ymm3", &[0xc5, 0xed, 0x5f, 0xcb, 0xf4]),
    (
        "vmaxpd ymm1, ymm2, ymmword ptr [rbx+32]",
        &[0xc5, 0xed, 0x5f, 0x4b, 0x20, 0xf4],
    ),
    ("vmaxpd xmm1, xmm1, xmm1", &[0xc5, 0xf1, 0x5f, 0xc9, 0xf4]),
    ("vmaxss xmm1, xmm2, xmm3", &[0xc5, 0xea, 0x5f, 0xcb, 0xf4]),
    (
        "vmaxss xmm1, xmm2, dword ptr [rbx+4]",
        &[0xc5, 0xea, 0x5f, 0x4b, 0x04, 0xf4],
    ),
    ("vmaxsd xmm1, xmm2, xmm3", &[0xc5, 0xeb, 0x5f, 0xcb, 0xf4]),
    (
        "vmaxsd xmm1, xmm2, qword ptr [rbx+8]",
        &[0xc5, 0xeb, 0x5f, 0x4b, 0x08, 0xf4],
    ),
];

const EVEX: &[(&str, &[u8])] = &[
    (
        "vsqrtps zmm1, zmm2",
        &[0x62, 0xf1, 0x7c, 0x48, 0x51, 0xca, 0xf4],
    ),
    (
        "vsqrtps zmm1 {k1}, zmmword ptr [rbx+64]",
        &[0x62, 0xf1, 0x7c, 0x49, 0x51, 0x4b, 0x01, 0xf4],
    ),
    (
        "vsqrtps ymm17 {k2} {z}, ymm18",
        &[0x62, 0xa1, 0x7c, 0xaa, 0x51, 0xca, 0xf4],
    ),
    (
        "vsqrtpd zmm1, zmm2",
        &[0x62, 0xf1, 0xfd, 0x48, 0x51, 0xca, 0xf4],
    ),
    (
        "vsqrtpd zmm1 {k1}, zmmword ptr [rbx+64]",
        &[0x62, 0xf1, 0xfd, 0x49, 0x51, 0x4b, 0x01, 0xf4],
    ),
    (
        "vsqrtpd ymm17 {k2} {z}, ymm18",
        &[0x62, 0xa1, 0xfd, 0xaa, 0x51, 0xca, 0xf4],
    ),
    (
        "vsqrtss xmm17, xmm18, xmm19",
        &[0x62, 0xa1, 0x6e, 0x00, 0x51, 0xcb, 0xf4],
    ),
    (
        "vsqrtss xmm1, xmm2, dword ptr [rbx+4]",
        &[0xc5, 0xea, 0x51, 0x4b, 0x04, 0xf4],
    ),
    (
        "vsqrtsd xmm17, xmm18, xmm19",
        &[0x62, 0xa1, 0xef, 0x00, 0x51, 0xcb, 0xf4],
    ),
    (
        "vsqrtsd xmm1, xmm2, qword ptr [rbx+8]",
        &[0xc5, 0xeb, 0x51, 0x4b, 0x08, 0xf4],
    ),
    (
        "vaddps zmm1, zmm2, zmm3",
        &[0x62, 0xf1, 0x6c, 0x48, 0x58, 0xcb, 0xf4],
    ),
    (
        "vaddps zmm1 {k1}, zmm2, zmmword ptr [rbx+64]",
        &[0x62, 0xf1, 0x6c, 0x49, 0x58, 0x4b, 0x01, 0xf4],
    ),
    (
        "vaddps ymm17 {k2} {z}, ymm18, ymm19",
        &[0x62, 0xa1, 0x6c, 0xa2, 0x58, 0xcb, 0xf4],
    ),
    (
        "vaddps xmm1, xmm2, xmmword ptr [rbx+16]",
        &[0xc5, 0xe8, 0x58, 0x4b, 0x10, 0xf4],
    ),
    (
        "vaddpd zmm1, zmm2, zmm3",
        &[0x62, 0xf1, 0xed, 0x48, 0x58, 0xcb, 0xf4],
    ),
    (
        "vaddpd zmm1 {k1}, zmm2, zmmword ptr [rbx+64]",
        &[0x62, 0xf1, 0xed, 0x49, 0x58, 0x4b, 0x01, 0xf4],
    ),
    (
        "vaddpd ymm17 {k2} {z}, ymm18, ymm19",
        &[0x62, 0xa1, 0xed, 0xa2, 0x58, 0xcb, 0xf4],
    ),
    (
        "vaddpd xmm1, xmm2, xmmword ptr [rbx+16]",
        &[0xc5, 0xe9, 0x58, 0x4b, 0x10, 0xf4],
    ),
    (
        "vaddss xmm17, xmm18, xmm19",
        &[0x62, 0xa1, 0x6e, 0x00, 0x58, 0xcb, 0xf4],
    ),
    (
        "vaddss xmm1, xmm2, dword ptr [rbx+4]",
        &[0xc5, 0xea, 0x58, 0x4b, 0x04, 0xf4],
    ),
    (
        "vaddsd xmm17, xmm18, xmm19",
        &[0x62, 0xa1, 0xef, 0x00, 0x58, 0xcb, 0xf4],
    ),
    (
        "vaddsd xmm1, xmm2, qword ptr [rbx+8]",
        &[0xc5, 0xeb, 0x58, 0x4b, 0x08, 0xf4],
    ),
    (
        "vmulps zmm1, zmm2, zmm3",
        &[0x62, 0xf1, 0x6c, 0x48, 0x59, 0xcb, 0xf4],
    ),
    (
        "vmulps zmm1 {k1}, zmm2, zmmword ptr [rbx+64]",
        &[0x62, 0xf1, 0x6c, 0x49, 0x59, 0x4b, 0x01, 0xf4],
    ),
    (
        "vmulps ymm17 {k2} {z}, ymm18, ymm19",
        &[0x62, 0xa1, 0x6c, 0xa2, 0x59, 0xcb, 0xf4],
    ),
    (
        "vmulps xmm1, xmm2, xmmword ptr [rbx+16]",
        &[0xc5, 0xe8, 0x59, 0x4b, 0x10, 0xf4],
    ),
    (
        "vmulpd zmm1, zmm2, zmm3",
        &[0x62, 0xf1, 0xed, 0x48, 0x59, 0xcb, 0xf4],
    ),
    (
        "vmulpd zmm1 {k1}, zmm2, zmmword ptr [rbx+64]",
        &[0x62, 0xf1, 0xed, 0x49, 0x59, 0x4b, 0x01, 0xf4],
    ),
    (
        "vmulpd ymm17 {k2} {z}, ymm18, ymm19",
        &[0x62, 0xa1, 0xed, 0xa2, 0x59, 0xcb, 0xf4],
    ),
    (
        "vmulpd xmm1, xmm2, xmmword ptr [rbx+16]",
        &[0xc5, 0xe9, 0x59, 0x4b, 0x10, 0xf4],
    ),
    (
        "vmulss xmm17, xmm18, xmm19",
        &[0x62, 0xa1, 0x6e, 0x00, 0x59, 0xcb, 0xf4],
    ),
    (
        "vmulss xmm1, xmm2, dword ptr [rbx+4]",
        &[0xc5, 0xea, 0x59, 0x4b, 0x04, 0xf4],
    ),
    (
        "vmulsd xmm17, xmm18, xmm19",
        &[0x62, 0xa1, 0xef, 0x00, 0x59, 0xcb, 0xf4],
    ),
    (
        "vmulsd xmm1, xmm2, qword ptr [rbx+8]",
        &[0xc5, 0xeb, 0x59, 0x4b, 0x08, 0xf4],
    ),
    (
        "vsubps zmm1, zmm2, zmm3",
        &[0x62, 0xf1, 0x6c, 0x48, 0x5c, 0xcb, 0xf4],
    ),
    (
        "vsubps zmm1 {k1}, zmm2, zmmword ptr [rbx+64]",
        &[0x62, 0xf1, 0x6c, 0x49, 0x5c, 0x4b, 0x01, 0xf4],
    ),
    (
        "vsubps ymm17 {k2} {z}, ymm18, ymm19",
        &[0x62, 0xa1, 0x6c, 0xa2, 0x5c, 0xcb, 0xf4],
    ),
    (
        "vsubps xmm1, xmm2, xmmword ptr [rbx+16]",
        &[0xc5, 0xe8, 0x5c, 0x4b, 0x10, 0xf4],
    ),
    (
        "vsubpd zmm1, zmm2, zmm3",
        &[0x62, 0xf1, 0xed, 0x48, 0x5c, 0xcb, 0xf4],
    ),
    (
        "vsubpd zmm1 {k1}, zmm2, zmmword ptr [rbx+64]",
        &[0x62, 0xf1, 0xed, 0x49, 0x5c, 0x4b, 0x01, 0xf4],
    ),
    (
        "vsubpd ymm17 {k2} {z}, ymm18, ymm19",
        &[0x62, 0xa1, 0xed, 0xa2, 0x5c, 0xcb, 0xf4],
    ),
    (
        "vsubpd xmm1, xmm2, xmmword ptr [rbx+16]",
        &[0xc5, 0xe9, 0x5c, 0x4b, 0x10, 0xf4],
    ),
    (
        "vsubss xmm17, xmm18, xmm19",
        &[0x62, 0xa1, 0x6e, 0x00, 0x5c, 0xcb, 0xf4],
    ),
    (
        "vsubss xmm1, xmm2, dword ptr [rbx+4]",
        &[0xc5, 0xea, 0x5c, 0x4b, 0x04, 0xf4],
    ),
    (
        "vsubsd xmm17, xmm18, xmm19",
        &[0x62, 0xa1, 0xef, 0x00, 0x5c, 0xcb, 0xf4],
    ),
    (
        "vsubsd xmm1, xmm2, qword ptr [rbx+8]",
        &[0xc5, 0xeb, 0x5c, 0x4b, 0x08, 0xf4],
    ),
    (
        "vminps zmm1, zmm2, zmm3",
        &[0x62, 0xf1, 0x6c, 0x48, 0x5d, 0xcb, 0xf4],
    ),
    (
        "vminps zmm1 {k1}, zmm2, zmmword ptr [rbx+64]",
        &[0x62, 0xf1, 0x6c, 0x49, 0x5d, 0x4b, 0x01, 0xf4],
    ),
    (
        "vminps ymm17 {k2} {z}, ymm18, ymm19",
        &[0x62, 0xa1, 0x6c, 0xa2, 0x5d, 0xcb, 0xf4],
    ),
    (
        "vminps xmm1, xmm2, xmmword ptr [rbx+16]",
        &[0xc5, 0xe8, 0x5d, 0x4b, 0x10, 0xf4],
    ),
    (
        "vminpd zmm1, zmm2, zmm3",
        &[0x62, 0xf1, 0xed, 0x48, 0x5d, 0xcb, 0xf4],
    ),
    (
        "vminpd zmm1 {k1}, zmm2, zmmword ptr [rbx+64]",
        &[0x62, 0xf1, 0xed, 0x49, 0x5d, 0x4b, 0x01, 0xf4],
    ),
    (
        "vminpd ymm17 {k2} {z}, ymm18, ymm19",
        &[0x62, 0xa1, 0xed, 0xa2, 0x5d, 0xcb, 0xf4],
    ),
    (
        "vminpd xmm1, xmm2, xmmword ptr [rbx+16]",
        &[0xc5, 0xe9, 0x5d, 0x4b, 0x10, 0xf4],
    ),
    (
        "vminss xmm17, xmm18, xmm19",
        &[0x62, 0xa1, 0x6e, 0x00, 0x5d, 0xcb, 0xf4],
    ),
    (
        "vminss xmm1, xmm2, dword ptr [rbx+4]",
        &[0xc5, 0xea, 0x5d, 0x4b, 0x04, 0xf4],
    ),
    (
        "vminsd xmm17, xmm18, xmm19",
        &[0x62, 0xa1, 0xef, 0x00, 0x5d, 0xcb, 0xf4],
    ),
    (
        "vminsd xmm1, xmm2, qword ptr [rbx+8]",
        &[0xc5, 0xeb, 0x5d, 0x4b, 0x08, 0xf4],
    ),
    (
        "vdivps zmm1, zmm2, zmm3",
        &[0x62, 0xf1, 0x6c, 0x48, 0x5e, 0xcb, 0xf4],
    ),
    (
        "vdivps zmm1 {k1}, zmm2, zmmword ptr [rbx+64]",
        &[0x62, 0xf1, 0x6c, 0x49, 0x5e, 0x4b, 0x01, 0xf4],
    ),
    (
        "vdivps ymm17 {k2} {z}, ymm18, ymm19",
        &[0x62, 0xa1, 0x6c, 0xa2, 0x5e, 0xcb, 0xf4],
    ),
    (
        "vdivps xmm1, xmm2, xmmword ptr [rbx+16]",
        &[0xc5, 0xe8, 0x5e, 0x4b, 0x10, 0xf4],
    ),
    (
        "vdivpd zmm1, zmm2, zmm3",
        &[0x62, 0xf1, 0xed, 0x48, 0x5e, 0xcb, 0xf4],
    ),
    (
        "vdivpd zmm1 {k1}, zmm2, zmmword ptr [rbx+64]",
        &[0x62, 0xf1, 0xed, 0x49, 0x5e, 0x4b, 0x01, 0xf4],
    ),
    (
        "vdivpd ymm17 {k2} {z}, ymm18, ymm19",
        &[0x62, 0xa1, 0xed, 0xa2, 0x5e, 0xcb, 0xf4],
    ),
    (
        "vdivpd xmm1, xmm2, xmmword ptr [rbx+16]",
        &[0xc5, 0xe9, 0x5e, 0x4b, 0x10, 0xf4],
    ),
    (
        "vdivss xmm17, xmm18, xmm19",
        &[0x62, 0xa1, 0x6e, 0x00, 0x5e, 0xcb, 0xf4],
    ),
    (
        "vdivss xmm1, xmm2, dword ptr [rbx+4]",
        &[0xc5, 0xea, 0x5e, 0x4b, 0x04, 0xf4],
    ),
    (
        "vdivsd xmm17, xmm18, xmm19",
        &[0x62, 0xa1, 0xef, 0x00, 0x5e, 0xcb, 0xf4],
    ),
    (
        "vdivsd xmm1, xmm2, qword ptr [rbx+8]",
        &[0xc5, 0xeb, 0x5e, 0x4b, 0x08, 0xf4],
    ),
    (
        "vmaxps zmm1, zmm2, zmm3",
        &[0x62, 0xf1, 0x6c, 0x48, 0x5f, 0xcb, 0xf4],
    ),
    (
        "vmaxps zmm1 {k1}, zmm2, zmmword ptr [rbx+64]",
        &[0x62, 0xf1, 0x6c, 0x49, 0x5f, 0x4b, 0x01, 0xf4],
    ),
    (
        "vmaxps ymm17 {k2} {z}, ymm18, ymm19",
        &[0x62, 0xa1, 0x6c, 0xa2, 0x5f, 0xcb, 0xf4],
    ),
    (
        "vmaxps xmm1, xmm2, xmmword ptr [rbx+16]",
        &[0xc5, 0xe8, 0x5f, 0x4b, 0x10, 0xf4],
    ),
    (
        "vmaxpd zmm1, zmm2, zmm3",
        &[0x62, 0xf1, 0xed, 0x48, 0x5f, 0xcb, 0xf4],
    ),
    (
        "vmaxpd zmm1 {k1}, zmm2, zmmword ptr [rbx+64]",
        &[0x62, 0xf1, 0xed, 0x49, 0x5f, 0x4b, 0x01, 0xf4],
    ),
    (
        "vmaxpd ymm17 {k2} {z}, ymm18, ymm19",
        &[0x62, 0xa1, 0xed, 0xa2, 0x5f, 0xcb, 0xf4],
    ),
    (
        "vmaxpd xmm1, xmm2, xmmword ptr [rbx+16]",
        &[0xc5, 0xe9, 0x5f, 0x4b, 0x10, 0xf4],
    ),
    (
        "vmaxss xmm17, xmm18, xmm19",
        &[0x62, 0xa1, 0x6e, 0x00, 0x5f, 0xcb, 0xf4],
    ),
    (
        "vmaxss xmm1, xmm2, dword ptr [rbx+4]",
        &[0xc5, 0xea, 0x5f, 0x4b, 0x04, 0xf4],
    ),
    (
        "vmaxsd xmm17, xmm18, xmm19",
        &[0x62, 0xa1, 0xef, 0x00, 0x5f, 0xcb, 0xf4],
    ),
    (
        "vmaxsd xmm1, xmm2, qword ptr [rbx+8]",
        &[0xc5, 0xeb, 0x5f, 0x4b, 0x08, 0xf4],
    ),
];

/// Products that round up to the smallest normal: `mulss xmm1, xmm2` and `mulsd xmm1, xmm2`
/// with (1 - ulp/2) times the smallest normal, a tie that rounds to even. Hardware calls the
/// result tiny (UE, and a zero under FTZ); the soft engine does not, so accepting it inline would
/// still match the interpreter and this case cannot catch that. The domain refuses it anyway to
/// stay inside `docs/plans/31-host-fpu.md`'s argument; this pins that both paths agree on it.
#[test]
fn a_product_rounding_up_to_the_smallest_normal_matches_the_interpreter() {
    const MULSS: &[u8] = &[0xf3, 0x0f, 0x59, 0xca, 0xf4];
    const MULSD: &[u8] = &[0xf2, 0x0f, 0x59, 0xca, 0xf4];
    let cases: [(&[u8], u128, u128); 2] = [
        (MULSS, 0x3f7f_ffff, 0x0080_0000),
        (MULSD, 0x3fef_ffff_ffff_ffff, 0x0010_0000_0000_0000),
    ];
    for (code, first, second) in cases {
        for mxcsr in MXCSRS {
            let result = run_serialized(&warmed(code), |harness| {
                fill(harness, Operands::Ordinary, false, 0, mxcsr);
                harness.cpu.xmm[1] = first;
                harness.cpu.xmm[2] = second;
            });
            if let Some(difference) = difference_in(&result, HOT_RAM) {
                panic!("mxcsr {mxcsr:#x}: jit differs from the interpreter, {difference}");
            }
        }
    }
}

const FMA_VEX: &[(&str, &[u8])] = &[
    (
        "vfmadd132ps xmm1, xmm2, xmm3",
        &[0xc4, 0xe2, 0x69, 0x98, 0xcb, 0xf4],
    ),
    (
        "vfmadd132ps ymm1, ymm2, ymmword ptr [rbx+32]",
        &[0xc4, 0xe2, 0x6d, 0x98, 0x4b, 0x20, 0xf4],
    ),
    (
        "vfmadd132pd xmm1, xmm2, xmm3",
        &[0xc4, 0xe2, 0xe9, 0x98, 0xcb, 0xf4],
    ),
    (
        "vfmadd132pd ymm1, ymm2, ymmword ptr [rbx+32]",
        &[0xc4, 0xe2, 0xed, 0x98, 0x4b, 0x20, 0xf4],
    ),
    (
        "vfmadd132ss xmm1, xmm2, xmm3",
        &[0xc4, 0xe2, 0x69, 0x99, 0xcb, 0xf4],
    ),
    (
        "vfmadd132ss xmm1, xmm2, dword ptr [rbx+4]",
        &[0xc4, 0xe2, 0x69, 0x99, 0x4b, 0x04, 0xf4],
    ),
    (
        "vfmadd132sd xmm1, xmm2, xmm3",
        &[0xc4, 0xe2, 0xe9, 0x99, 0xcb, 0xf4],
    ),
    (
        "vfmadd132sd xmm1, xmm2, qword ptr [rbx+8]",
        &[0xc4, 0xe2, 0xe9, 0x99, 0x4b, 0x08, 0xf4],
    ),
    (
        "vfmadd213ps xmm1, xmm2, xmm3",
        &[0xc4, 0xe2, 0x69, 0xa8, 0xcb, 0xf4],
    ),
    (
        "vfmadd213ps ymm1, ymm2, ymmword ptr [rbx+32]",
        &[0xc4, 0xe2, 0x6d, 0xa8, 0x4b, 0x20, 0xf4],
    ),
    (
        "vfmadd213pd xmm1, xmm2, xmm3",
        &[0xc4, 0xe2, 0xe9, 0xa8, 0xcb, 0xf4],
    ),
    (
        "vfmadd213pd ymm1, ymm2, ymmword ptr [rbx+32]",
        &[0xc4, 0xe2, 0xed, 0xa8, 0x4b, 0x20, 0xf4],
    ),
    (
        "vfmadd213ss xmm1, xmm2, xmm3",
        &[0xc4, 0xe2, 0x69, 0xa9, 0xcb, 0xf4],
    ),
    (
        "vfmadd213ss xmm1, xmm2, dword ptr [rbx+4]",
        &[0xc4, 0xe2, 0x69, 0xa9, 0x4b, 0x04, 0xf4],
    ),
    (
        "vfmadd213sd xmm1, xmm2, xmm3",
        &[0xc4, 0xe2, 0xe9, 0xa9, 0xcb, 0xf4],
    ),
    (
        "vfmadd213sd xmm1, xmm2, qword ptr [rbx+8]",
        &[0xc4, 0xe2, 0xe9, 0xa9, 0x4b, 0x08, 0xf4],
    ),
    (
        "vfmadd231ps xmm1, xmm2, xmm3",
        &[0xc4, 0xe2, 0x69, 0xb8, 0xcb, 0xf4],
    ),
    (
        "vfmadd231ps ymm1, ymm2, ymmword ptr [rbx+32]",
        &[0xc4, 0xe2, 0x6d, 0xb8, 0x4b, 0x20, 0xf4],
    ),
    (
        "vfmadd231pd xmm1, xmm2, xmm3",
        &[0xc4, 0xe2, 0xe9, 0xb8, 0xcb, 0xf4],
    ),
    (
        "vfmadd231pd ymm1, ymm2, ymmword ptr [rbx+32]",
        &[0xc4, 0xe2, 0xed, 0xb8, 0x4b, 0x20, 0xf4],
    ),
    (
        "vfmadd231ss xmm1, xmm2, xmm3",
        &[0xc4, 0xe2, 0x69, 0xb9, 0xcb, 0xf4],
    ),
    (
        "vfmadd231ss xmm1, xmm2, dword ptr [rbx+4]",
        &[0xc4, 0xe2, 0x69, 0xb9, 0x4b, 0x04, 0xf4],
    ),
    (
        "vfmadd231sd xmm1, xmm2, xmm3",
        &[0xc4, 0xe2, 0xe9, 0xb9, 0xcb, 0xf4],
    ),
    (
        "vfmadd231sd xmm1, xmm2, qword ptr [rbx+8]",
        &[0xc4, 0xe2, 0xe9, 0xb9, 0x4b, 0x08, 0xf4],
    ),
    (
        "vfmsub132ps xmm1, xmm2, xmm3",
        &[0xc4, 0xe2, 0x69, 0x9a, 0xcb, 0xf4],
    ),
    (
        "vfmsub132ps ymm1, ymm2, ymmword ptr [rbx+32]",
        &[0xc4, 0xe2, 0x6d, 0x9a, 0x4b, 0x20, 0xf4],
    ),
    (
        "vfmsub132pd xmm1, xmm2, xmm3",
        &[0xc4, 0xe2, 0xe9, 0x9a, 0xcb, 0xf4],
    ),
    (
        "vfmsub132pd ymm1, ymm2, ymmword ptr [rbx+32]",
        &[0xc4, 0xe2, 0xed, 0x9a, 0x4b, 0x20, 0xf4],
    ),
    (
        "vfmsub132ss xmm1, xmm2, xmm3",
        &[0xc4, 0xe2, 0x69, 0x9b, 0xcb, 0xf4],
    ),
    (
        "vfmsub132ss xmm1, xmm2, dword ptr [rbx+4]",
        &[0xc4, 0xe2, 0x69, 0x9b, 0x4b, 0x04, 0xf4],
    ),
    (
        "vfmsub132sd xmm1, xmm2, xmm3",
        &[0xc4, 0xe2, 0xe9, 0x9b, 0xcb, 0xf4],
    ),
    (
        "vfmsub132sd xmm1, xmm2, qword ptr [rbx+8]",
        &[0xc4, 0xe2, 0xe9, 0x9b, 0x4b, 0x08, 0xf4],
    ),
    (
        "vfmsub213ps xmm1, xmm2, xmm3",
        &[0xc4, 0xe2, 0x69, 0xaa, 0xcb, 0xf4],
    ),
    (
        "vfmsub213ps ymm1, ymm2, ymmword ptr [rbx+32]",
        &[0xc4, 0xe2, 0x6d, 0xaa, 0x4b, 0x20, 0xf4],
    ),
    (
        "vfmsub213pd xmm1, xmm2, xmm3",
        &[0xc4, 0xe2, 0xe9, 0xaa, 0xcb, 0xf4],
    ),
    (
        "vfmsub213pd ymm1, ymm2, ymmword ptr [rbx+32]",
        &[0xc4, 0xe2, 0xed, 0xaa, 0x4b, 0x20, 0xf4],
    ),
    (
        "vfmsub213ss xmm1, xmm2, xmm3",
        &[0xc4, 0xe2, 0x69, 0xab, 0xcb, 0xf4],
    ),
    (
        "vfmsub213ss xmm1, xmm2, dword ptr [rbx+4]",
        &[0xc4, 0xe2, 0x69, 0xab, 0x4b, 0x04, 0xf4],
    ),
    (
        "vfmsub213sd xmm1, xmm2, xmm3",
        &[0xc4, 0xe2, 0xe9, 0xab, 0xcb, 0xf4],
    ),
    (
        "vfmsub213sd xmm1, xmm2, qword ptr [rbx+8]",
        &[0xc4, 0xe2, 0xe9, 0xab, 0x4b, 0x08, 0xf4],
    ),
    (
        "vfmsub231ps xmm1, xmm2, xmm3",
        &[0xc4, 0xe2, 0x69, 0xba, 0xcb, 0xf4],
    ),
    (
        "vfmsub231ps ymm1, ymm2, ymmword ptr [rbx+32]",
        &[0xc4, 0xe2, 0x6d, 0xba, 0x4b, 0x20, 0xf4],
    ),
    (
        "vfmsub231pd xmm1, xmm2, xmm3",
        &[0xc4, 0xe2, 0xe9, 0xba, 0xcb, 0xf4],
    ),
    (
        "vfmsub231pd ymm1, ymm2, ymmword ptr [rbx+32]",
        &[0xc4, 0xe2, 0xed, 0xba, 0x4b, 0x20, 0xf4],
    ),
    (
        "vfmsub231ss xmm1, xmm2, xmm3",
        &[0xc4, 0xe2, 0x69, 0xbb, 0xcb, 0xf4],
    ),
    (
        "vfmsub231ss xmm1, xmm2, dword ptr [rbx+4]",
        &[0xc4, 0xe2, 0x69, 0xbb, 0x4b, 0x04, 0xf4],
    ),
    (
        "vfmsub231sd xmm1, xmm2, xmm3",
        &[0xc4, 0xe2, 0xe9, 0xbb, 0xcb, 0xf4],
    ),
    (
        "vfmsub231sd xmm1, xmm2, qword ptr [rbx+8]",
        &[0xc4, 0xe2, 0xe9, 0xbb, 0x4b, 0x08, 0xf4],
    ),
    (
        "vfnmadd132ps xmm1, xmm2, xmm3",
        &[0xc4, 0xe2, 0x69, 0x9c, 0xcb, 0xf4],
    ),
    (
        "vfnmadd132ps ymm1, ymm2, ymmword ptr [rbx+32]",
        &[0xc4, 0xe2, 0x6d, 0x9c, 0x4b, 0x20, 0xf4],
    ),
    (
        "vfnmadd132pd xmm1, xmm2, xmm3",
        &[0xc4, 0xe2, 0xe9, 0x9c, 0xcb, 0xf4],
    ),
    (
        "vfnmadd132pd ymm1, ymm2, ymmword ptr [rbx+32]",
        &[0xc4, 0xe2, 0xed, 0x9c, 0x4b, 0x20, 0xf4],
    ),
    (
        "vfnmadd132ss xmm1, xmm2, xmm3",
        &[0xc4, 0xe2, 0x69, 0x9d, 0xcb, 0xf4],
    ),
    (
        "vfnmadd132ss xmm1, xmm2, dword ptr [rbx+4]",
        &[0xc4, 0xe2, 0x69, 0x9d, 0x4b, 0x04, 0xf4],
    ),
    (
        "vfnmadd132sd xmm1, xmm2, xmm3",
        &[0xc4, 0xe2, 0xe9, 0x9d, 0xcb, 0xf4],
    ),
    (
        "vfnmadd132sd xmm1, xmm2, qword ptr [rbx+8]",
        &[0xc4, 0xe2, 0xe9, 0x9d, 0x4b, 0x08, 0xf4],
    ),
    (
        "vfnmadd213ps xmm1, xmm2, xmm3",
        &[0xc4, 0xe2, 0x69, 0xac, 0xcb, 0xf4],
    ),
    (
        "vfnmadd213ps ymm1, ymm2, ymmword ptr [rbx+32]",
        &[0xc4, 0xe2, 0x6d, 0xac, 0x4b, 0x20, 0xf4],
    ),
    (
        "vfnmadd213pd xmm1, xmm2, xmm3",
        &[0xc4, 0xe2, 0xe9, 0xac, 0xcb, 0xf4],
    ),
    (
        "vfnmadd213pd ymm1, ymm2, ymmword ptr [rbx+32]",
        &[0xc4, 0xe2, 0xed, 0xac, 0x4b, 0x20, 0xf4],
    ),
    (
        "vfnmadd213ss xmm1, xmm2, xmm3",
        &[0xc4, 0xe2, 0x69, 0xad, 0xcb, 0xf4],
    ),
    (
        "vfnmadd213ss xmm1, xmm2, dword ptr [rbx+4]",
        &[0xc4, 0xe2, 0x69, 0xad, 0x4b, 0x04, 0xf4],
    ),
    (
        "vfnmadd213sd xmm1, xmm2, xmm3",
        &[0xc4, 0xe2, 0xe9, 0xad, 0xcb, 0xf4],
    ),
    (
        "vfnmadd213sd xmm1, xmm2, qword ptr [rbx+8]",
        &[0xc4, 0xe2, 0xe9, 0xad, 0x4b, 0x08, 0xf4],
    ),
    (
        "vfnmadd231ps xmm1, xmm2, xmm3",
        &[0xc4, 0xe2, 0x69, 0xbc, 0xcb, 0xf4],
    ),
    (
        "vfnmadd231ps ymm1, ymm2, ymmword ptr [rbx+32]",
        &[0xc4, 0xe2, 0x6d, 0xbc, 0x4b, 0x20, 0xf4],
    ),
    (
        "vfnmadd231pd xmm1, xmm2, xmm3",
        &[0xc4, 0xe2, 0xe9, 0xbc, 0xcb, 0xf4],
    ),
    (
        "vfnmadd231pd ymm1, ymm2, ymmword ptr [rbx+32]",
        &[0xc4, 0xe2, 0xed, 0xbc, 0x4b, 0x20, 0xf4],
    ),
    (
        "vfnmadd231ss xmm1, xmm2, xmm3",
        &[0xc4, 0xe2, 0x69, 0xbd, 0xcb, 0xf4],
    ),
    (
        "vfnmadd231ss xmm1, xmm2, dword ptr [rbx+4]",
        &[0xc4, 0xe2, 0x69, 0xbd, 0x4b, 0x04, 0xf4],
    ),
    (
        "vfnmadd231sd xmm1, xmm2, xmm3",
        &[0xc4, 0xe2, 0xe9, 0xbd, 0xcb, 0xf4],
    ),
    (
        "vfnmadd231sd xmm1, xmm2, qword ptr [rbx+8]",
        &[0xc4, 0xe2, 0xe9, 0xbd, 0x4b, 0x08, 0xf4],
    ),
    (
        "vfnmsub132ps xmm1, xmm2, xmm3",
        &[0xc4, 0xe2, 0x69, 0x9e, 0xcb, 0xf4],
    ),
    (
        "vfnmsub132ps ymm1, ymm2, ymmword ptr [rbx+32]",
        &[0xc4, 0xe2, 0x6d, 0x9e, 0x4b, 0x20, 0xf4],
    ),
    (
        "vfnmsub132pd xmm1, xmm2, xmm3",
        &[0xc4, 0xe2, 0xe9, 0x9e, 0xcb, 0xf4],
    ),
    (
        "vfnmsub132pd ymm1, ymm2, ymmword ptr [rbx+32]",
        &[0xc4, 0xe2, 0xed, 0x9e, 0x4b, 0x20, 0xf4],
    ),
    (
        "vfnmsub132ss xmm1, xmm2, xmm3",
        &[0xc4, 0xe2, 0x69, 0x9f, 0xcb, 0xf4],
    ),
    (
        "vfnmsub132ss xmm1, xmm2, dword ptr [rbx+4]",
        &[0xc4, 0xe2, 0x69, 0x9f, 0x4b, 0x04, 0xf4],
    ),
    (
        "vfnmsub132sd xmm1, xmm2, xmm3",
        &[0xc4, 0xe2, 0xe9, 0x9f, 0xcb, 0xf4],
    ),
    (
        "vfnmsub132sd xmm1, xmm2, qword ptr [rbx+8]",
        &[0xc4, 0xe2, 0xe9, 0x9f, 0x4b, 0x08, 0xf4],
    ),
    (
        "vfnmsub213ps xmm1, xmm2, xmm3",
        &[0xc4, 0xe2, 0x69, 0xae, 0xcb, 0xf4],
    ),
    (
        "vfnmsub213ps ymm1, ymm2, ymmword ptr [rbx+32]",
        &[0xc4, 0xe2, 0x6d, 0xae, 0x4b, 0x20, 0xf4],
    ),
    (
        "vfnmsub213pd xmm1, xmm2, xmm3",
        &[0xc4, 0xe2, 0xe9, 0xae, 0xcb, 0xf4],
    ),
    (
        "vfnmsub213pd ymm1, ymm2, ymmword ptr [rbx+32]",
        &[0xc4, 0xe2, 0xed, 0xae, 0x4b, 0x20, 0xf4],
    ),
    (
        "vfnmsub213ss xmm1, xmm2, xmm3",
        &[0xc4, 0xe2, 0x69, 0xaf, 0xcb, 0xf4],
    ),
    (
        "vfnmsub213ss xmm1, xmm2, dword ptr [rbx+4]",
        &[0xc4, 0xe2, 0x69, 0xaf, 0x4b, 0x04, 0xf4],
    ),
    (
        "vfnmsub213sd xmm1, xmm2, xmm3",
        &[0xc4, 0xe2, 0xe9, 0xaf, 0xcb, 0xf4],
    ),
    (
        "vfnmsub213sd xmm1, xmm2, qword ptr [rbx+8]",
        &[0xc4, 0xe2, 0xe9, 0xaf, 0x4b, 0x08, 0xf4],
    ),
    (
        "vfnmsub231ps xmm1, xmm2, xmm3",
        &[0xc4, 0xe2, 0x69, 0xbe, 0xcb, 0xf4],
    ),
    (
        "vfnmsub231ps ymm1, ymm2, ymmword ptr [rbx+32]",
        &[0xc4, 0xe2, 0x6d, 0xbe, 0x4b, 0x20, 0xf4],
    ),
    (
        "vfnmsub231pd xmm1, xmm2, xmm3",
        &[0xc4, 0xe2, 0xe9, 0xbe, 0xcb, 0xf4],
    ),
    (
        "vfnmsub231pd ymm1, ymm2, ymmword ptr [rbx+32]",
        &[0xc4, 0xe2, 0xed, 0xbe, 0x4b, 0x20, 0xf4],
    ),
    (
        "vfnmsub231ss xmm1, xmm2, xmm3",
        &[0xc4, 0xe2, 0x69, 0xbf, 0xcb, 0xf4],
    ),
    (
        "vfnmsub231ss xmm1, xmm2, dword ptr [rbx+4]",
        &[0xc4, 0xe2, 0x69, 0xbf, 0x4b, 0x04, 0xf4],
    ),
    (
        "vfnmsub231sd xmm1, xmm2, xmm3",
        &[0xc4, 0xe2, 0xe9, 0xbf, 0xcb, 0xf4],
    ),
    (
        "vfnmsub231sd xmm1, xmm2, qword ptr [rbx+8]",
        &[0xc4, 0xe2, 0xe9, 0xbf, 0x4b, 0x08, 0xf4],
    ),
];

const FMA_EVEX: &[(&str, &[u8])] = &[
    (
        "vfmadd132ps zmm1, zmm2, zmm3",
        &[0x62, 0xf2, 0x6d, 0x48, 0x98, 0xcb, 0xf4],
    ),
    (
        "vfmadd132ps zmm1 {k1}, zmm2, zmmword ptr [rbx+64]",
        &[0x62, 0xf2, 0x6d, 0x49, 0x98, 0x4b, 0x01, 0xf4],
    ),
    (
        "vfmadd132ps ymm17 {k2} {z}, ymm18, ymm19",
        &[0x62, 0xa2, 0x6d, 0xa2, 0x98, 0xcb, 0xf4],
    ),
    (
        "vfmadd132pd zmm1, zmm2, zmm3",
        &[0x62, 0xf2, 0xed, 0x48, 0x98, 0xcb, 0xf4],
    ),
    (
        "vfmadd132pd zmm1 {k1}, zmm2, zmmword ptr [rbx+64]",
        &[0x62, 0xf2, 0xed, 0x49, 0x98, 0x4b, 0x01, 0xf4],
    ),
    (
        "vfmadd132pd ymm17 {k2} {z}, ymm18, ymm19",
        &[0x62, 0xa2, 0xed, 0xa2, 0x98, 0xcb, 0xf4],
    ),
    (
        "vfmadd132ss xmm17, xmm18, xmm19",
        &[0x62, 0xa2, 0x6d, 0x00, 0x99, 0xcb, 0xf4],
    ),
    (
        "vfmadd132sd xmm17, xmm18, xmm19",
        &[0x62, 0xa2, 0xed, 0x00, 0x99, 0xcb, 0xf4],
    ),
    (
        "vfmadd213ps zmm1, zmm2, zmm3",
        &[0x62, 0xf2, 0x6d, 0x48, 0xa8, 0xcb, 0xf4],
    ),
    (
        "vfmadd213ps zmm1 {k1}, zmm2, zmmword ptr [rbx+64]",
        &[0x62, 0xf2, 0x6d, 0x49, 0xa8, 0x4b, 0x01, 0xf4],
    ),
    (
        "vfmadd213ps ymm17 {k2} {z}, ymm18, ymm19",
        &[0x62, 0xa2, 0x6d, 0xa2, 0xa8, 0xcb, 0xf4],
    ),
    (
        "vfmadd213pd zmm1, zmm2, zmm3",
        &[0x62, 0xf2, 0xed, 0x48, 0xa8, 0xcb, 0xf4],
    ),
    (
        "vfmadd213pd zmm1 {k1}, zmm2, zmmword ptr [rbx+64]",
        &[0x62, 0xf2, 0xed, 0x49, 0xa8, 0x4b, 0x01, 0xf4],
    ),
    (
        "vfmadd213pd ymm17 {k2} {z}, ymm18, ymm19",
        &[0x62, 0xa2, 0xed, 0xa2, 0xa8, 0xcb, 0xf4],
    ),
    (
        "vfmadd213ss xmm17, xmm18, xmm19",
        &[0x62, 0xa2, 0x6d, 0x00, 0xa9, 0xcb, 0xf4],
    ),
    (
        "vfmadd213sd xmm17, xmm18, xmm19",
        &[0x62, 0xa2, 0xed, 0x00, 0xa9, 0xcb, 0xf4],
    ),
    (
        "vfmadd231ps zmm1, zmm2, zmm3",
        &[0x62, 0xf2, 0x6d, 0x48, 0xb8, 0xcb, 0xf4],
    ),
    (
        "vfmadd231ps zmm1 {k1}, zmm2, zmmword ptr [rbx+64]",
        &[0x62, 0xf2, 0x6d, 0x49, 0xb8, 0x4b, 0x01, 0xf4],
    ),
    (
        "vfmadd231ps ymm17 {k2} {z}, ymm18, ymm19",
        &[0x62, 0xa2, 0x6d, 0xa2, 0xb8, 0xcb, 0xf4],
    ),
    (
        "vfmadd231pd zmm1, zmm2, zmm3",
        &[0x62, 0xf2, 0xed, 0x48, 0xb8, 0xcb, 0xf4],
    ),
    (
        "vfmadd231pd zmm1 {k1}, zmm2, zmmword ptr [rbx+64]",
        &[0x62, 0xf2, 0xed, 0x49, 0xb8, 0x4b, 0x01, 0xf4],
    ),
    (
        "vfmadd231pd ymm17 {k2} {z}, ymm18, ymm19",
        &[0x62, 0xa2, 0xed, 0xa2, 0xb8, 0xcb, 0xf4],
    ),
    (
        "vfmadd231ss xmm17, xmm18, xmm19",
        &[0x62, 0xa2, 0x6d, 0x00, 0xb9, 0xcb, 0xf4],
    ),
    (
        "vfmadd231sd xmm17, xmm18, xmm19",
        &[0x62, 0xa2, 0xed, 0x00, 0xb9, 0xcb, 0xf4],
    ),
    (
        "vfmsub132ps zmm1, zmm2, zmm3",
        &[0x62, 0xf2, 0x6d, 0x48, 0x9a, 0xcb, 0xf4],
    ),
    (
        "vfmsub132ps zmm1 {k1}, zmm2, zmmword ptr [rbx+64]",
        &[0x62, 0xf2, 0x6d, 0x49, 0x9a, 0x4b, 0x01, 0xf4],
    ),
    (
        "vfmsub132ps ymm17 {k2} {z}, ymm18, ymm19",
        &[0x62, 0xa2, 0x6d, 0xa2, 0x9a, 0xcb, 0xf4],
    ),
    (
        "vfmsub132pd zmm1, zmm2, zmm3",
        &[0x62, 0xf2, 0xed, 0x48, 0x9a, 0xcb, 0xf4],
    ),
    (
        "vfmsub132pd zmm1 {k1}, zmm2, zmmword ptr [rbx+64]",
        &[0x62, 0xf2, 0xed, 0x49, 0x9a, 0x4b, 0x01, 0xf4],
    ),
    (
        "vfmsub132pd ymm17 {k2} {z}, ymm18, ymm19",
        &[0x62, 0xa2, 0xed, 0xa2, 0x9a, 0xcb, 0xf4],
    ),
    (
        "vfmsub132ss xmm17, xmm18, xmm19",
        &[0x62, 0xa2, 0x6d, 0x00, 0x9b, 0xcb, 0xf4],
    ),
    (
        "vfmsub132sd xmm17, xmm18, xmm19",
        &[0x62, 0xa2, 0xed, 0x00, 0x9b, 0xcb, 0xf4],
    ),
    (
        "vfmsub213ps zmm1, zmm2, zmm3",
        &[0x62, 0xf2, 0x6d, 0x48, 0xaa, 0xcb, 0xf4],
    ),
    (
        "vfmsub213ps zmm1 {k1}, zmm2, zmmword ptr [rbx+64]",
        &[0x62, 0xf2, 0x6d, 0x49, 0xaa, 0x4b, 0x01, 0xf4],
    ),
    (
        "vfmsub213ps ymm17 {k2} {z}, ymm18, ymm19",
        &[0x62, 0xa2, 0x6d, 0xa2, 0xaa, 0xcb, 0xf4],
    ),
    (
        "vfmsub213pd zmm1, zmm2, zmm3",
        &[0x62, 0xf2, 0xed, 0x48, 0xaa, 0xcb, 0xf4],
    ),
    (
        "vfmsub213pd zmm1 {k1}, zmm2, zmmword ptr [rbx+64]",
        &[0x62, 0xf2, 0xed, 0x49, 0xaa, 0x4b, 0x01, 0xf4],
    ),
    (
        "vfmsub213pd ymm17 {k2} {z}, ymm18, ymm19",
        &[0x62, 0xa2, 0xed, 0xa2, 0xaa, 0xcb, 0xf4],
    ),
    (
        "vfmsub213ss xmm17, xmm18, xmm19",
        &[0x62, 0xa2, 0x6d, 0x00, 0xab, 0xcb, 0xf4],
    ),
    (
        "vfmsub213sd xmm17, xmm18, xmm19",
        &[0x62, 0xa2, 0xed, 0x00, 0xab, 0xcb, 0xf4],
    ),
    (
        "vfmsub231ps zmm1, zmm2, zmm3",
        &[0x62, 0xf2, 0x6d, 0x48, 0xba, 0xcb, 0xf4],
    ),
    (
        "vfmsub231ps zmm1 {k1}, zmm2, zmmword ptr [rbx+64]",
        &[0x62, 0xf2, 0x6d, 0x49, 0xba, 0x4b, 0x01, 0xf4],
    ),
    (
        "vfmsub231ps ymm17 {k2} {z}, ymm18, ymm19",
        &[0x62, 0xa2, 0x6d, 0xa2, 0xba, 0xcb, 0xf4],
    ),
    (
        "vfmsub231pd zmm1, zmm2, zmm3",
        &[0x62, 0xf2, 0xed, 0x48, 0xba, 0xcb, 0xf4],
    ),
    (
        "vfmsub231pd zmm1 {k1}, zmm2, zmmword ptr [rbx+64]",
        &[0x62, 0xf2, 0xed, 0x49, 0xba, 0x4b, 0x01, 0xf4],
    ),
    (
        "vfmsub231pd ymm17 {k2} {z}, ymm18, ymm19",
        &[0x62, 0xa2, 0xed, 0xa2, 0xba, 0xcb, 0xf4],
    ),
    (
        "vfmsub231ss xmm17, xmm18, xmm19",
        &[0x62, 0xa2, 0x6d, 0x00, 0xbb, 0xcb, 0xf4],
    ),
    (
        "vfmsub231sd xmm17, xmm18, xmm19",
        &[0x62, 0xa2, 0xed, 0x00, 0xbb, 0xcb, 0xf4],
    ),
    (
        "vfnmadd132ps zmm1, zmm2, zmm3",
        &[0x62, 0xf2, 0x6d, 0x48, 0x9c, 0xcb, 0xf4],
    ),
    (
        "vfnmadd132ps zmm1 {k1}, zmm2, zmmword ptr [rbx+64]",
        &[0x62, 0xf2, 0x6d, 0x49, 0x9c, 0x4b, 0x01, 0xf4],
    ),
    (
        "vfnmadd132ps ymm17 {k2} {z}, ymm18, ymm19",
        &[0x62, 0xa2, 0x6d, 0xa2, 0x9c, 0xcb, 0xf4],
    ),
    (
        "vfnmadd132pd zmm1, zmm2, zmm3",
        &[0x62, 0xf2, 0xed, 0x48, 0x9c, 0xcb, 0xf4],
    ),
    (
        "vfnmadd132pd zmm1 {k1}, zmm2, zmmword ptr [rbx+64]",
        &[0x62, 0xf2, 0xed, 0x49, 0x9c, 0x4b, 0x01, 0xf4],
    ),
    (
        "vfnmadd132pd ymm17 {k2} {z}, ymm18, ymm19",
        &[0x62, 0xa2, 0xed, 0xa2, 0x9c, 0xcb, 0xf4],
    ),
    (
        "vfnmadd132ss xmm17, xmm18, xmm19",
        &[0x62, 0xa2, 0x6d, 0x00, 0x9d, 0xcb, 0xf4],
    ),
    (
        "vfnmadd132sd xmm17, xmm18, xmm19",
        &[0x62, 0xa2, 0xed, 0x00, 0x9d, 0xcb, 0xf4],
    ),
    (
        "vfnmadd213ps zmm1, zmm2, zmm3",
        &[0x62, 0xf2, 0x6d, 0x48, 0xac, 0xcb, 0xf4],
    ),
    (
        "vfnmadd213ps zmm1 {k1}, zmm2, zmmword ptr [rbx+64]",
        &[0x62, 0xf2, 0x6d, 0x49, 0xac, 0x4b, 0x01, 0xf4],
    ),
    (
        "vfnmadd213ps ymm17 {k2} {z}, ymm18, ymm19",
        &[0x62, 0xa2, 0x6d, 0xa2, 0xac, 0xcb, 0xf4],
    ),
    (
        "vfnmadd213pd zmm1, zmm2, zmm3",
        &[0x62, 0xf2, 0xed, 0x48, 0xac, 0xcb, 0xf4],
    ),
    (
        "vfnmadd213pd zmm1 {k1}, zmm2, zmmword ptr [rbx+64]",
        &[0x62, 0xf2, 0xed, 0x49, 0xac, 0x4b, 0x01, 0xf4],
    ),
    (
        "vfnmadd213pd ymm17 {k2} {z}, ymm18, ymm19",
        &[0x62, 0xa2, 0xed, 0xa2, 0xac, 0xcb, 0xf4],
    ),
    (
        "vfnmadd213ss xmm17, xmm18, xmm19",
        &[0x62, 0xa2, 0x6d, 0x00, 0xad, 0xcb, 0xf4],
    ),
    (
        "vfnmadd213sd xmm17, xmm18, xmm19",
        &[0x62, 0xa2, 0xed, 0x00, 0xad, 0xcb, 0xf4],
    ),
    (
        "vfnmadd231ps zmm1, zmm2, zmm3",
        &[0x62, 0xf2, 0x6d, 0x48, 0xbc, 0xcb, 0xf4],
    ),
    (
        "vfnmadd231ps zmm1 {k1}, zmm2, zmmword ptr [rbx+64]",
        &[0x62, 0xf2, 0x6d, 0x49, 0xbc, 0x4b, 0x01, 0xf4],
    ),
    (
        "vfnmadd231ps ymm17 {k2} {z}, ymm18, ymm19",
        &[0x62, 0xa2, 0x6d, 0xa2, 0xbc, 0xcb, 0xf4],
    ),
    (
        "vfnmadd231pd zmm1, zmm2, zmm3",
        &[0x62, 0xf2, 0xed, 0x48, 0xbc, 0xcb, 0xf4],
    ),
    (
        "vfnmadd231pd zmm1 {k1}, zmm2, zmmword ptr [rbx+64]",
        &[0x62, 0xf2, 0xed, 0x49, 0xbc, 0x4b, 0x01, 0xf4],
    ),
    (
        "vfnmadd231pd ymm17 {k2} {z}, ymm18, ymm19",
        &[0x62, 0xa2, 0xed, 0xa2, 0xbc, 0xcb, 0xf4],
    ),
    (
        "vfnmadd231ss xmm17, xmm18, xmm19",
        &[0x62, 0xa2, 0x6d, 0x00, 0xbd, 0xcb, 0xf4],
    ),
    (
        "vfnmadd231sd xmm17, xmm18, xmm19",
        &[0x62, 0xa2, 0xed, 0x00, 0xbd, 0xcb, 0xf4],
    ),
    (
        "vfnmsub132ps zmm1, zmm2, zmm3",
        &[0x62, 0xf2, 0x6d, 0x48, 0x9e, 0xcb, 0xf4],
    ),
    (
        "vfnmsub132ps zmm1 {k1}, zmm2, zmmword ptr [rbx+64]",
        &[0x62, 0xf2, 0x6d, 0x49, 0x9e, 0x4b, 0x01, 0xf4],
    ),
    (
        "vfnmsub132ps ymm17 {k2} {z}, ymm18, ymm19",
        &[0x62, 0xa2, 0x6d, 0xa2, 0x9e, 0xcb, 0xf4],
    ),
    (
        "vfnmsub132pd zmm1, zmm2, zmm3",
        &[0x62, 0xf2, 0xed, 0x48, 0x9e, 0xcb, 0xf4],
    ),
    (
        "vfnmsub132pd zmm1 {k1}, zmm2, zmmword ptr [rbx+64]",
        &[0x62, 0xf2, 0xed, 0x49, 0x9e, 0x4b, 0x01, 0xf4],
    ),
    (
        "vfnmsub132pd ymm17 {k2} {z}, ymm18, ymm19",
        &[0x62, 0xa2, 0xed, 0xa2, 0x9e, 0xcb, 0xf4],
    ),
    (
        "vfnmsub132ss xmm17, xmm18, xmm19",
        &[0x62, 0xa2, 0x6d, 0x00, 0x9f, 0xcb, 0xf4],
    ),
    (
        "vfnmsub132sd xmm17, xmm18, xmm19",
        &[0x62, 0xa2, 0xed, 0x00, 0x9f, 0xcb, 0xf4],
    ),
    (
        "vfnmsub213ps zmm1, zmm2, zmm3",
        &[0x62, 0xf2, 0x6d, 0x48, 0xae, 0xcb, 0xf4],
    ),
    (
        "vfnmsub213ps zmm1 {k1}, zmm2, zmmword ptr [rbx+64]",
        &[0x62, 0xf2, 0x6d, 0x49, 0xae, 0x4b, 0x01, 0xf4],
    ),
    (
        "vfnmsub213ps ymm17 {k2} {z}, ymm18, ymm19",
        &[0x62, 0xa2, 0x6d, 0xa2, 0xae, 0xcb, 0xf4],
    ),
    (
        "vfnmsub213pd zmm1, zmm2, zmm3",
        &[0x62, 0xf2, 0xed, 0x48, 0xae, 0xcb, 0xf4],
    ),
    (
        "vfnmsub213pd zmm1 {k1}, zmm2, zmmword ptr [rbx+64]",
        &[0x62, 0xf2, 0xed, 0x49, 0xae, 0x4b, 0x01, 0xf4],
    ),
    (
        "vfnmsub213pd ymm17 {k2} {z}, ymm18, ymm19",
        &[0x62, 0xa2, 0xed, 0xa2, 0xae, 0xcb, 0xf4],
    ),
    (
        "vfnmsub213ss xmm17, xmm18, xmm19",
        &[0x62, 0xa2, 0x6d, 0x00, 0xaf, 0xcb, 0xf4],
    ),
    (
        "vfnmsub213sd xmm17, xmm18, xmm19",
        &[0x62, 0xa2, 0xed, 0x00, 0xaf, 0xcb, 0xf4],
    ),
    (
        "vfnmsub231ps zmm1, zmm2, zmm3",
        &[0x62, 0xf2, 0x6d, 0x48, 0xbe, 0xcb, 0xf4],
    ),
    (
        "vfnmsub231ps zmm1 {k1}, zmm2, zmmword ptr [rbx+64]",
        &[0x62, 0xf2, 0x6d, 0x49, 0xbe, 0x4b, 0x01, 0xf4],
    ),
    (
        "vfnmsub231ps ymm17 {k2} {z}, ymm18, ymm19",
        &[0x62, 0xa2, 0x6d, 0xa2, 0xbe, 0xcb, 0xf4],
    ),
    (
        "vfnmsub231pd zmm1, zmm2, zmm3",
        &[0x62, 0xf2, 0xed, 0x48, 0xbe, 0xcb, 0xf4],
    ),
    (
        "vfnmsub231pd zmm1 {k1}, zmm2, zmmword ptr [rbx+64]",
        &[0x62, 0xf2, 0xed, 0x49, 0xbe, 0x4b, 0x01, 0xf4],
    ),
    (
        "vfnmsub231pd ymm17 {k2} {z}, ymm18, ymm19",
        &[0x62, 0xa2, 0xed, 0xa2, 0xbe, 0xcb, 0xf4],
    ),
    (
        "vfnmsub231ss xmm17, xmm18, xmm19",
        &[0x62, 0xa2, 0x6d, 0x00, 0xbf, 0xcb, 0xf4],
    ),
    (
        "vfnmsub231sd xmm17, xmm18, xmm19",
        &[0x62, 0xa2, 0xed, 0x00, 0xbf, 0xcb, 0xf4],
    ),
];

/// A denormal destination is an FMA operand too: under DAZ the interpreter reads it as zero, so
/// `4 * MIN + MIN / 2` (231) and `4 * (MIN / 2) + MIN` (213) differ from the host's sum and must
/// reach the interpreter. MIN is the smallest single normal.
#[test]
fn an_fma_with_a_denormal_destination_matches_the_interpreter() {
    const CASES: &[(&str, &[u8])] = &[
        (
            "vfmadd231ss xmm1, xmm2, xmm3",
            &[0xc4, 0xe2, 0x69, 0xb9, 0xcb, 0xf4],
        ),
        (
            "vfmadd213ss xmm1, xmm2, xmm3",
            &[0xc4, 0xe2, 0x69, 0xa9, 0xcb, 0xf4],
        ),
        (
            "vfmadd132ss xmm1, xmm2, xmm3",
            &[0xc4, 0xe2, 0x69, 0x99, 0xcb, 0xf4],
        ),
    ];
    const HALF_MIN: u128 = 0x0040_0000;
    const FOUR: u128 = 0x4080_0000;
    const MIN: u128 = 0x0080_0000;
    for (name, code) in CASES {
        for mxcsr in MXCSRS {
            let result = run_serialized(&warmed(code), |harness| {
                fill(harness, Operands::Ordinary, false, 0, mxcsr);
                harness.cpu.xmm[1] = HALF_MIN;
                harness.cpu.xmm[2] = FOUR;
                harness.cpu.xmm[3] = MIN;
            });
            if let Some(difference) = difference_in(&result, HOT_RAM) {
                panic!(
                    "`{name}`, mxcsr {mxcsr:#x}: jit differs from the interpreter, {difference}"
                );
            }
        }
    }
}

const SCALAR: &[(&str, &[u8])] = &[
    ("ucomiss xmm1, xmm2", &[0x0f, 0x2e, 0xca, 0xf4]),
    (
        "ucomisd xmm1, qword ptr [rbx+8]",
        &[0x66, 0x0f, 0x2e, 0x4b, 0x08, 0xf4],
    ),
    (
        "comiss xmm1, dword ptr [rbx+4]",
        &[0x0f, 0x2f, 0x4b, 0x04, 0xf4],
    ),
    ("comisd xmm9, xmm1", &[0x66, 0x44, 0x0f, 0x2f, 0xc9, 0xf4]),
    ("cvtsi2sd xmm1, r9", &[0xf2, 0x49, 0x0f, 0x2a, 0xc9, 0xf4]),
    ("cvtsi2sd xmm1, ecx", &[0xf2, 0x0f, 0x2a, 0xc9, 0xf4]),
    ("cvtsi2ss xmm1, r9", &[0xf3, 0x49, 0x0f, 0x2a, 0xc9, 0xf4]),
    ("cvtsi2ss xmm1, ecx", &[0xf3, 0x0f, 0x2a, 0xc9, 0xf4]),
    (
        "cvtsi2ss xmm1, dword ptr [rbx]",
        &[0xf3, 0x0f, 0x2a, 0x0b, 0xf4],
    ),
    (
        "cvtsi2sd xmm1, qword ptr [rbx+8]",
        &[0xf2, 0x48, 0x0f, 0x2a, 0x4b, 0x08, 0xf4],
    ),
    ("cvttsd2si rax, xmm1", &[0xf2, 0x48, 0x0f, 0x2c, 0xc1, 0xf4]),
    ("cvttsd2si ecx, xmm2", &[0xf2, 0x0f, 0x2c, 0xca, 0xf4]),
    ("cvttss2si rax, xmm1", &[0xf3, 0x48, 0x0f, 0x2c, 0xc1, 0xf4]),
    (
        "cvttss2si ecx, dword ptr [rbx+4]",
        &[0xf3, 0x0f, 0x2c, 0x4b, 0x04, 0xf4],
    ),
    ("cvtsd2si rax, xmm1", &[0xf2, 0x48, 0x0f, 0x2d, 0xc1, 0xf4]),
    (
        "cvtsd2si ecx, qword ptr [rbx+8]",
        &[0xf2, 0x0f, 0x2d, 0x4b, 0x08, 0xf4],
    ),
    ("cvtss2si eax, xmm2", &[0xf3, 0x0f, 0x2d, 0xc2, 0xf4]),
    ("cvtss2si r9, xmm9", &[0xf3, 0x4d, 0x0f, 0x2d, 0xc9, 0xf4]),
    ("cvtss2sd xmm1, xmm2", &[0xf3, 0x0f, 0x5a, 0xca, 0xf4]),
    (
        "cvtss2sd xmm1, dword ptr [rbx+4]",
        &[0xf3, 0x0f, 0x5a, 0x4b, 0x04, 0xf4],
    ),
    ("cvtsd2ss xmm1, xmm2", &[0xf2, 0x0f, 0x5a, 0xca, 0xf4]),
    (
        "cvtsd2ss xmm9, qword ptr [rbx+8]",
        &[0xf2, 0x44, 0x0f, 0x5a, 0x4b, 0x08, 0xf4],
    ),
    ("vucomisd xmm1, xmm2", &[0xc5, 0xf9, 0x2e, 0xca, 0xf4]),
    (
        "vcomiss xmm1, dword ptr [rbx+4]",
        &[0xc5, 0xf8, 0x2f, 0x4b, 0x04, 0xf4],
    ),
    (
        "vcvtsi2sd xmm1, xmm2, r9",
        &[0xc4, 0xc1, 0xeb, 0x2a, 0xc9, 0xf4],
    ),
    ("vcvtsi2ss xmm1, xmm2, ecx", &[0xc5, 0xea, 0x2a, 0xc9, 0xf4]),
    (
        "vcvtsi2sd xmm1, xmm2, qword ptr [rbx+8]",
        &[0xc4, 0xe1, 0xeb, 0x2a, 0x4b, 0x08, 0xf4],
    ),
    (
        "vcvttsd2si rax, xmm1",
        &[0xc4, 0xe1, 0xfb, 0x2c, 0xc1, 0xf4],
    ),
    ("vcvtsd2si ecx, xmm2", &[0xc5, 0xfb, 0x2d, 0xca, 0xf4]),
    (
        "vcvttss2si rax, dword ptr [rbx+4]",
        &[0xc4, 0xe1, 0xfa, 0x2c, 0x43, 0x04, 0xf4],
    ),
    (
        "vcvtss2sd xmm1, xmm2, xmm3",
        &[0xc5, 0xea, 0x5a, 0xcb, 0xf4],
    ),
    (
        "vcvtsd2ss xmm1, xmm2, qword ptr [rbx+8]",
        &[0xc5, 0xeb, 0x5a, 0x4b, 0x08, 0xf4],
    ),
    (
        "vucomisd xmm17, xmm18",
        &[0x62, 0xa1, 0xfd, 0x08, 0x2e, 0xca, 0xf4],
    ),
    (
        "vcomiss xmm20, xmm1",
        &[0x62, 0xe1, 0x7c, 0x08, 0x2f, 0xe1, 0xf4],
    ),
    (
        "vcvtsi2sd xmm17, xmm18, r9",
        &[0x62, 0xc1, 0xef, 0x00, 0x2a, 0xc9, 0xf4],
    ),
    (
        "vcvtsi2ss xmm17, xmm18, ecx",
        &[0x62, 0xe1, 0x6e, 0x00, 0x2a, 0xc9, 0xf4],
    ),
    (
        "vcvttsd2si rax, xmm17",
        &[0x62, 0xb1, 0xff, 0x08, 0x2c, 0xc1, 0xf4],
    ),
    (
        "vcvtss2si ecx, xmm18",
        &[0x62, 0xb1, 0x7e, 0x08, 0x2d, 0xca, 0xf4],
    ),
    (
        "vcvtss2sd xmm17, xmm18, xmm19",
        &[0x62, 0xa1, 0x6e, 0x00, 0x5a, 0xcb, 0xf4],
    ),
    (
        "vcvtsd2ss xmm17, xmm18, xmm19",
        &[0x62, 0xa1, 0xef, 0x00, 0x5a, 0xcb, 0xf4],
    ),
];

/// cvtsd2si and cvttsd2si at the edge of the integer: just below 2^31 a double rounds up out of
/// range, where the host saturates and x86 stores the indefinite and raises IE. Truncated it fits.
/// Doubles just below 2^63 are whole, so only the 32-bit form can round out of range.
#[test]
fn conversions_that_round_out_of_the_integer_match_the_interpreter() {
    const CVTSD2SI_ECX: &[u8] = &[0xf2, 0x0f, 0x2d, 0xca, 0xf4];
    const CVTTSD2SI_ECX: &[u8] = &[0xf2, 0x0f, 0x2c, 0xca, 0xf4];
    const LIMIT: f64 = 2_147_483_648.0;
    for code in [CVTSD2SI_ECX, CVTTSD2SI_ECX] {
        for magnitude in [
            LIMIT - 1.0,
            LIMIT - 0.75,
            LIMIT - 0.5,
            LIMIT - 0.25,
            LIMIT,
            LIMIT + 0.25,
            LIMIT + 0.5,
            LIMIT + 1.0,
        ] {
            for value in [magnitude, -magnitude] {
                for mxcsr in MXCSRS {
                    let result = run_serialized(&warmed(code), |harness| {
                        fill(harness, Operands::Ordinary, true, 0, mxcsr);
                        harness.cpu.xmm[2] = value.to_bits() as u128;
                    });
                    if let Some(difference) = difference_in(&result, HOT_RAM) {
                        panic!("{code:02x?} of {value}, mxcsr {mxcsr:#x}: {difference}");
                    }
                }
            }
        }
    }
}

/// A compare writes eflags itself, and leaves the size of the record it retires alone:
/// `flags::compute` works out the operand's sign bit before it looks at the record's kind, which
/// overflows for a size of 0.
#[test]
fn a_compare_leaves_a_real_operand_size_in_the_flag_record() {
    // cmp ecx, ecx; ucomisd xmm1, xmm2; hlt
    let result =
        super::diff_tests::check_with(&[0x39, 0xc9, 0x66, 0x0f, 0x2e, 0xca, 0xf4], |harness| {
            fill(harness, Operands::Ordinary, false, 0, MXCSRS[0])
        });
    if let Some((jitted, _)) = &result.jit {
        assert!([1, 2, 4, 8].contains(&jitted.cpu.lazy_size));
    }
}

/// cvtsi2sd and cvtsi2ss (from rcx: the TLB warm-up loads rax) at the edge of exactness: 2^53
/// and 2^24 convert exactly, one more does not (and raises the precision flag), whatever the
/// sign. And ucomisd and comiss with a NaN, denormal or infinite first operand.
#[test]
fn integer_conversions_and_compares_at_the_edges_match_the_interpreter() {
    const CVTSI2SD_RCX: &[u8] = &[0xf2, 0x48, 0x0f, 0x2a, 0xc9, 0xf4];
    const CVTSI2SS_RCX: &[u8] = &[0xf3, 0x48, 0x0f, 0x2a, 0xc9, 0xf4];
    const UCOMISD: &[u8] = &[0x66, 0x0f, 0x2e, 0xca, 0xf4];
    const COMISS: &[u8] = &[0x0f, 0x2f, 0xca, 0xf4];
    let integers = [
        1u64 << 53,
        (1 << 53) + 1,
        (1 << 53) + 2,
        1 << 24,
        (1 << 24) + 1,
        (1 << 24) + 3,
    ];
    for code in [CVTSI2SD_RCX, CVTSI2SS_RCX] {
        for value in integers {
            for value in [value, value.wrapping_neg()] {
                for mxcsr in MXCSRS {
                    let result = run_serialized(&warmed(code), |harness| {
                        fill(harness, Operands::Ordinary, false, 0, mxcsr);
                        harness.cpu.gpr[1] = value;
                    });
                    if let Some(difference) = difference_in(&result, HOT_RAM) {
                        panic!("{code:02x?} of {value:#x}, mxcsr {mxcsr:#x}: {difference}");
                    }
                }
            }
        }
    }
    let doubles = [
        f64::NAN.to_bits(),
        1,
        f64::INFINITY.to_bits(),
        0x7ff0_0000_0000_0001,
    ];
    let singles = [f32::NAN.to_bits(), 1, f32::INFINITY.to_bits(), 0x7f80_0001];
    for (code, firsts) in [
        (UCOMISD, doubles.to_vec()),
        (COMISS, singles.iter().map(|&bits| bits as u64).collect()),
    ] {
        for first in firsts {
            for mxcsr in MXCSRS {
                let result = run_serialized(&warmed(code), |harness| {
                    fill(harness, Operands::Ordinary, false, 0, mxcsr);
                    harness.cpu.xmm[1] = first as u128;
                    harness.cpu.xmm[2] = 0x3ff0_0000_0000_0000;
                });
                if let Some(difference) = difference_in(&result, HOT_RAM) {
                    panic!("{code:02x?} of {first:#x}, mxcsr {mxcsr:#x}: {difference}");
                }
            }
        }
    }
}

const CONVERT: &[(&str, &[u8])] = &[
    ("cvtdq2ps xmm1, xmm2", &[0x0f, 0x5b, 0xca, 0xf4]),
    (
        "cvtdq2ps xmm1, xmmword ptr [rbx]",
        &[0x0f, 0x5b, 0x0b, 0xf4],
    ),
    ("cvtps2dq xmm1, xmm2", &[0x66, 0x0f, 0x5b, 0xca, 0xf4]),
    (
        "cvtps2dq xmm1, xmmword ptr [rbx]",
        &[0x66, 0x0f, 0x5b, 0x0b, 0xf4],
    ),
    ("cvttps2dq xmm1, xmm2", &[0xf3, 0x0f, 0x5b, 0xca, 0xf4]),
    ("cvtps2pd xmm1, xmm2", &[0x0f, 0x5a, 0xca, 0xf4]),
    ("cvtps2pd xmm1, qword ptr [rbx]", &[0x0f, 0x5a, 0x0b, 0xf4]),
    ("cvtpd2ps xmm1, xmm2", &[0x66, 0x0f, 0x5a, 0xca, 0xf4]),
    (
        "cvtpd2ps xmm1, xmmword ptr [rbx]",
        &[0x66, 0x0f, 0x5a, 0x0b, 0xf4],
    ),
    ("cvtdq2pd xmm1, xmm2", &[0xf3, 0x0f, 0xe6, 0xca, 0xf4]),
    (
        "cvtdq2pd xmm1, qword ptr [rbx]",
        &[0xf3, 0x0f, 0xe6, 0x0b, 0xf4],
    ),
    ("cvtpd2dq xmm1, xmm2", &[0xf2, 0x0f, 0xe6, 0xca, 0xf4]),
    ("cvttpd2dq xmm1, xmm2", &[0x66, 0x0f, 0xe6, 0xca, 0xf4]),
    (
        "cvttpd2dq xmm1, xmmword ptr [rbx]",
        &[0x66, 0x0f, 0xe6, 0x0b, 0xf4],
    ),
    ("vcvtdq2ps ymm1, ymm2", &[0xc5, 0xfc, 0x5b, 0xca, 0xf4]),
    (
        "vcvtdq2ps xmm1, xmmword ptr [rbx]",
        &[0xc5, 0xf8, 0x5b, 0x0b, 0xf4],
    ),
    (
        "vcvtps2dq ymm1, ymmword ptr [rbx]",
        &[0xc5, 0xfd, 0x5b, 0x0b, 0xf4],
    ),
    ("vcvttps2dq xmm1, xmm2", &[0xc5, 0xfa, 0x5b, 0xca, 0xf4]),
    ("vcvtps2pd ymm1, xmm2", &[0xc5, 0xfc, 0x5a, 0xca, 0xf4]),
    (
        "vcvtps2pd xmm1, qword ptr [rbx]",
        &[0xc5, 0xf8, 0x5a, 0x0b, 0xf4],
    ),
    ("vcvtpd2ps xmm1, ymm2", &[0xc5, 0xfd, 0x5a, 0xca, 0xf4]),
    ("vcvtpd2ps xmm1, xmm2", &[0xc5, 0xf9, 0x5a, 0xca, 0xf4]),
    (
        "vcvtpd2ps xmm1, ymmword ptr [rbx]",
        &[0xc5, 0xfd, 0x5a, 0x0b, 0xf4],
    ),
    ("vcvtdq2pd ymm1, xmm2", &[0xc5, 0xfe, 0xe6, 0xca, 0xf4]),
    (
        "vcvtdq2pd ymm1, xmmword ptr [rbx]",
        &[0xc5, 0xfe, 0xe6, 0x0b, 0xf4],
    ),
    ("vcvtpd2dq xmm1, ymm2", &[0xc5, 0xff, 0xe6, 0xca, 0xf4]),
    (
        "vcvttpd2dq xmm1, xmmword ptr [rbx]",
        &[0xc5, 0xf9, 0xe6, 0x0b, 0xf4],
    ),
    (
        "vcvtdq2ps zmm17, zmm18",
        &[0x62, 0xa1, 0x7c, 0x48, 0x5b, 0xca, 0xf4],
    ),
    (
        "vcvtps2dq zmm17, zmmword ptr [rbx+64]",
        &[0x62, 0xe1, 0x7d, 0x48, 0x5b, 0x4b, 0x01, 0xf4],
    ),
    (
        "vcvttps2dq ymm17, ymm18",
        &[0x62, 0xa1, 0x7e, 0x28, 0x5b, 0xca, 0xf4],
    ),
    (
        "vcvtps2pd zmm17, ymm18",
        &[0x62, 0xa1, 0x7c, 0x48, 0x5a, 0xca, 0xf4],
    ),
    (
        "vcvtps2pd zmm1, ymmword ptr [rbx+32]",
        &[0x62, 0xf1, 0x7c, 0x48, 0x5a, 0x4b, 0x01, 0xf4],
    ),
    (
        "vcvtpd2ps ymm17, zmm18",
        &[0x62, 0xa1, 0xfd, 0x48, 0x5a, 0xca, 0xf4],
    ),
    (
        "vcvtpd2ps ymm1, zmmword ptr [rbx+64]",
        &[0x62, 0xf1, 0xfd, 0x48, 0x5a, 0x4b, 0x01, 0xf4],
    ),
    (
        "vcvtpd2ps xmm17, xmm18",
        &[0x62, 0xa1, 0xfd, 0x08, 0x5a, 0xca, 0xf4],
    ),
    (
        "vcvtdq2pd zmm17, ymm18",
        &[0x62, 0xa1, 0x7e, 0x48, 0xe6, 0xca, 0xf4],
    ),
    (
        "vcvtdq2pd xmm17, qword ptr [rbx+8]",
        &[0x62, 0xe1, 0x7e, 0x08, 0xe6, 0x4b, 0x01, 0xf4],
    ),
    (
        "vcvtpd2dq ymm17, zmm18",
        &[0x62, 0xa1, 0xff, 0x48, 0xe6, 0xca, 0xf4],
    ),
    (
        "vcvttpd2dq xmm17, xmm18",
        &[0x62, 0xa1, 0xfd, 0x08, 0xe6, 0xca, 0xf4],
    ),
    (
        "vcvtpd2dq xmm17, ymm18",
        &[0x62, 0xa1, 0xff, 0x28, 0xe6, 0xca, 0xf4],
    ),
];

const COMPARE: &[(&str, &[u8])] = &[
    ("cmpps xmm1, xmm2, 0", &[0x0f, 0xc2, 0xca, 0x00, 0xf4]),
    ("cmpps xmm1, xmm2, 1", &[0x0f, 0xc2, 0xca, 0x01, 0xf4]),
    ("cmpps xmm1, xmm2, 2", &[0x0f, 0xc2, 0xca, 0x02, 0xf4]),
    ("cmpps xmm1, xmm2, 3", &[0x0f, 0xc2, 0xca, 0x03, 0xf4]),
    ("cmpps xmm1, xmm2, 4", &[0x0f, 0xc2, 0xca, 0x04, 0xf4]),
    ("cmpps xmm1, xmm2, 5", &[0x0f, 0xc2, 0xca, 0x05, 0xf4]),
    ("cmpps xmm1, xmm2, 6", &[0x0f, 0xc2, 0xca, 0x06, 0xf4]),
    ("cmpps xmm1, xmm2, 7", &[0x0f, 0xc2, 0xca, 0x07, 0xf4]),
    ("cmppd xmm1, xmm2, 1", &[0x66, 0x0f, 0xc2, 0xca, 0x01, 0xf4]),
    ("cmpss xmm1, xmm2, 2", &[0xf3, 0x0f, 0xc2, 0xca, 0x02, 0xf4]),
    ("cmpsd xmm1, xmm2, 5", &[0xf2, 0x0f, 0xc2, 0xca, 0x05, 0xf4]),
    (
        "cmpps xmm1, xmmword ptr [rbx], 6",
        &[0x0f, 0xc2, 0x0b, 0x06, 0xf4],
    ),
    (
        "cmpsd xmm1, qword ptr [rbx], 0",
        &[0xf2, 0x0f, 0xc2, 0x0b, 0x00, 0xf4],
    ),
    (
        "vcmpps ymm1, ymm2, ymm3, 8",
        &[0xc5, 0xec, 0xc2, 0xcb, 0x08, 0xf4],
    ),
    (
        "vcmpps ymm1, ymm2, ymm3, 9",
        &[0xc5, 0xec, 0xc2, 0xcb, 0x09, 0xf4],
    ),
    (
        "vcmpps ymm1, ymm2, ymm3, 10",
        &[0xc5, 0xec, 0xc2, 0xcb, 0x0a, 0xf4],
    ),
    (
        "vcmpps ymm1, ymm2, ymm3, 11",
        &[0xc5, 0xec, 0xc2, 0xcb, 0x0b, 0xf4],
    ),
    (
        "vcmpps ymm1, ymm2, ymm3, 12",
        &[0xc5, 0xec, 0xc2, 0xcb, 0x0c, 0xf4],
    ),
    (
        "vcmpps ymm1, ymm2, ymm3, 13",
        &[0xc5, 0xec, 0xc2, 0xcb, 0x0d, 0xf4],
    ),
    (
        "vcmpps ymm1, ymm2, ymm3, 14",
        &[0xc5, 0xec, 0xc2, 0xcb, 0x0e, 0xf4],
    ),
    (
        "vcmpps ymm1, ymm2, ymm3, 15",
        &[0xc5, 0xec, 0xc2, 0xcb, 0x0f, 0xf4],
    ),
    (
        "vcmpps ymm1, ymm2, ymm3, 16",
        &[0xc5, 0xec, 0xc2, 0xcb, 0x10, 0xf4],
    ),
    (
        "vcmpps ymm1, ymm2, ymm3, 17",
        &[0xc5, 0xec, 0xc2, 0xcb, 0x11, 0xf4],
    ),
    (
        "vcmpps ymm1, ymm2, ymm3, 29",
        &[0xc5, 0xec, 0xc2, 0xcb, 0x1d, 0xf4],
    ),
    (
        "vcmpps ymm1, ymm2, ymm3, 30",
        &[0xc5, 0xec, 0xc2, 0xcb, 0x1e, 0xf4],
    ),
    (
        "vcmpps ymm1, ymm2, ymm3, 31",
        &[0xc5, 0xec, 0xc2, 0xcb, 0x1f, 0xf4],
    ),
    (
        "vcmppd xmm1, xmm2, xmmword ptr [rbx], 13",
        &[0xc5, 0xe9, 0xc2, 0x0b, 0x0d, 0xf4],
    ),
    (
        "vcmpss xmm1, xmm2, dword ptr [rbx], 18",
        &[0xc5, 0xea, 0xc2, 0x0b, 0x12, 0xf4],
    ),
    (
        "vcmpsd xmm1, xmm2, xmm3, 4",
        &[0xc5, 0xeb, 0xc2, 0xcb, 0x04, 0xf4],
    ),
    (
        "vcmppd ymm1, ymm2, ymmword ptr [rbx], 2",
        &[0xc5, 0xed, 0xc2, 0x0b, 0x02, 0xf4],
    ),
];

/// Exactly 2^31, -2^31 and their neighbours through the dword conversions: 2^31 is the first
/// magnitude a dword cannot hold, so a bound one ulp too high lets it reach the host, which
/// saturates where x86 gives the integer indefinite and IE.
#[test]
fn the_dword_conversions_refuse_two_to_the_31() {
    const CVTTPS2DQ: &[u8] = &[0xf3, 0x0f, 0x5b, 0xca, 0xf4];
    const CVTPS2DQ: &[u8] = &[0x66, 0x0f, 0x5b, 0xca, 0xf4];
    const TWO_POW_31: u32 = 0x4f00_0000;
    const NEGATIVE_TWO_POW_31: u32 = 0xcf00_0000;
    let lanes = |elements: [u32; 4]| {
        elements
            .iter()
            .rev()
            .fold(0u128, |lanes, &element| lanes << 32 | element as u128)
    };
    let operands = [
        lanes([TWO_POW_31; 4]),
        lanes([NEGATIVE_TWO_POW_31; 4]),
        lanes([
            TWO_POW_31 - 1,
            TWO_POW_31 + 1,
            NEGATIVE_TWO_POW_31 - 1,
            NEGATIVE_TWO_POW_31 + 1,
        ]),
    ];
    for code in [CVTTPS2DQ, CVTPS2DQ] {
        for operand in operands {
            for mxcsr in MXCSRS {
                let result = run_serialized(&warmed(code), |harness| {
                    fill(harness, Operands::Ordinary, false, 0, mxcsr);
                    harness.cpu.xmm[2] = operand;
                });
                if let Some(difference) = difference_in(&result, HOT_RAM) {
                    panic!("{code:02x?} {operand:#x}, mxcsr {mxcsr:#x}: {difference}");
                }
            }
        }
    }
}

/// Fails unless `code` (one instruction, then `hlt`) runs without the interpreter after `setup`.
#[cfg(feature = "jit")] // `histogram_key`
fn assert_inline_with(name: &str, code: &[u8], setup: impl Fn(&mut Harness)) {
    let instruction = &code[..code.len() - 1];
    let mut harness = Harness::new(&warmed(code));
    if !harness.enable_jit() {
        return;
    }
    setup(&mut harness);
    harness.cpu.test_guarded_float = true;
    harness.cpu.helper_histogram = Some(Default::default());
    assert_eq!(harness.run(1000), Stop::Halted, "{name}");
    let key = crate::cpu::decode::decode(instruction)
        .unwrap()
        .histogram_key();
    let interpreted = harness
        .cpu
        .helper_histogram
        .as_ref()
        .unwrap()
        .get(&key)
        .copied();
    assert_eq!(interpreted, None, "{name}: through the interpreter");
}

/// The x86-64 backend runs the rounding forms and min/max as the host's own instruction when
/// MXCSR rounds to nearest without DAZ or FTZ, and keeps the result only if the host raised no
/// exception flag the guest has not already set and masked. A flag set but unmasked must still
/// raise #XM, a flag clear must still be set: each MXCSR below has one exception unmasked or
/// clear, over operands that raise every exception (zero divisors, NaNs, denormals, overflow).
#[test]
fn a_flag_already_set_but_unmasked_still_raises_and_a_clear_one_is_still_set() {
    const MXCSR_MASKS: u32 = 0x3f << 7;
    const INVALID: u32 = 1 << 0;
    const DENORMAL: u32 = 1 << 1;
    const DIVIDE_BY_ZERO: u32 = 1 << 2;
    const OVERFLOW: u32 = 1 << 3;
    const UNDERFLOW: u32 = 1 << 4;
    const PRECISION: u32 = 1 << 5;
    const MASK_SHIFT: u32 = 7;
    let mut mxcsrs = Vec::new();
    for flag in [INVALID, DENORMAL, DIVIDE_BY_ZERO, OVERFLOW, UNDERFLOW] {
        // All flags set, this one unmasked; and all masked, this one clear.
        mxcsrs.push((MXCSR_MASKS & !(flag << MASK_SHIFT)) | 0x3f);
        mxcsrs.push(MXCSR_MASKS | (0x3f & !flag) | PRECISION);
    }
    #[rustfmt::skip]
    let table: &[(&str, &[u8])] = &[
        ("divps xmm1, xmm2", &[0x0f, 0x5e, 0xca, 0xf4]),
        ("divsd xmm1, xmm2", &[0xf2, 0x0f, 0x5e, 0xca, 0xf4]),
        ("mulss xmm1, xmm2", &[0xf3, 0x0f, 0x59, 0xca, 0xf4]),
        ("addpd xmm1, [rbx]", &[0x66, 0x0f, 0x58, 0x0b, 0xf4]),
        ("sqrtps xmm1, xmm2", &[0x0f, 0x51, 0xca, 0xf4]),
        ("maxss xmm1, xmm2", &[0xf3, 0x0f, 0x5f, 0xca, 0xf4]),
        ("vmulpd ymm1, ymm2, ymm3", &[0xc5, 0xed, 0x59, 0xcb, 0xf4]),
        ("cvttsd2si rax, xmm2", &[0xf2, 0x48, 0x0f, 0x2c, 0xc2, 0xf4]),
        ("cvtsd2si eax, [rbx]", &[0xf2, 0x0f, 0x2d, 0x03, 0xf4]),
        ("cvttss2si eax, xmm2", &[0xf3, 0x0f, 0x2c, 0xc2, 0xf4]),
        ("cvtss2si rax, xmm2", &[0xf3, 0x48, 0x0f, 0x2d, 0xc2, 0xf4]),
    ];
    for (name, code) in table {
        let code = warmed(code);
        let double = is_double(name);
        for operands in [
            Operands::Edges,
            Operands::Extreme,
            Operands::Ordinary,
            Operands::Integers,
        ] {
            for &mxcsr in &mxcsrs {
                for seed in 0..SEEDS {
                    let result = run_serialized(&code, |harness| {
                        fill(harness, operands, double, seed, mxcsr)
                    });
                    if let Some(difference) = difference_in(&result, HOT_RAM) {
                        panic!(
                            "`{name}`, {operands:?}, mxcsr {mxcsr:#x}, seed {seed}: jit differs \
                             from the interpreter, {difference}"
                        );
                    }
                }
            }
        }
    }
}

/// Host MXCSR flags are sticky and may be left by anything the host ran before the block (the
/// interpreter's float lanes, a helper): with every one of them set, the x86-64 backend's host
/// flag check refuses, clears them, and the domain-checked path still decides as it would
/// have; results match and later instructions run inline again.
#[cfg(target_arch = "x86_64")]
#[test]
fn stale_host_mxcsr_flags_cost_only_a_detour() {
    // Rust's default control with all six exception flags set.
    const HOST_MXCSR_ALL_FLAGS: u32 = 0x1f80 | 0x3f;
    #[rustfmt::skip]
    let table: &[(&str, &[u8])] = &[
        ("mulps xmm1, xmm2", &[0x0f, 0x59, 0xca, 0xf4]),
        ("addsd xmm1, [rbx]", &[0xf2, 0x0f, 0x58, 0x0b, 0xf4]),
        ("minpd xmm1, xmm2", &[0x66, 0x0f, 0x5d, 0xca, 0xf4]),
    ];
    for (name, code) in table {
        let code = warmed(code);
        let double = is_double(name);
        for mxcsr in [MXCSR_RESET, MXCSR_PRECISION_STICKY] {
            let result = run_serialized(&code, |harness| {
                fill(harness, Operands::Ordinary, double, 0, mxcsr);
                let host = HOST_MXCSR_ALL_FLAGS;
                // SAFETY: only the status flags differ from Rust's default environment, and
                // nothing reads them; the generated code under test clears them again.
                unsafe { core::arch::asm!("ldmxcsr [{}]", in(reg) &host) };
            });
            if let Some(difference) = difference_in(&result, HOT_RAM) {
                panic!(
                    "`{name}`, mxcsr {mxcsr:#x}: jit differs from the interpreter, {difference}"
                );
            }
        }
    }
}

/// movss/movsd loads and register merges now go through the vector cache: chained with the
/// arithmetic that reads and writes the same registers, in one block, the cached copies and
/// `Cpu` must agree with the interpreter throughout.
#[test]
fn scalar_moves_chained_with_arithmetic_match_the_interpreter() {
    #[rustfmt::skip]
    let code: &[u8] = &[
        0xf2, 0x0f, 0x10, 0x0b,             // movsd xmm1, [rbx]
        0xf2, 0x0f, 0x59, 0xca,             // mulsd xmm1, xmm2
        0xf2, 0x0f, 0x10, 0xd1,             // movsd xmm2, xmm1
        0xf3, 0x44, 0x0f, 0x10, 0x43, 0x08, // movss xmm8, [rbx+8]
        0xf3, 0x41, 0x0f, 0x58, 0xc8,       // addss xmm1, xmm8
        0xf2, 0x0f, 0x58, 0x53, 0x10,       // addsd xmm2, [rbx+16]
        0xf3, 0x0f, 0x10, 0xcc,             // movss xmm1, xmm4
        0xf2, 0x45, 0x0f, 0x10, 0xc0,       // movsd xmm8, xmm8
        0xf3, 0x0f, 0x7e, 0x5b, 0x18,       // movq xmm3, [rbx+24]
        0xf2, 0x0f, 0x5e, 0xd3,             // divsd xmm2, xmm3
        0xf2, 0x0f, 0x11, 0x53, 0x20,       // movsd [rbx+32], xmm2
        0xf4,
    ];
    let code = warmed(code);
    for operands in OPERANDS {
        for mxcsr in MXCSRS {
            for seed in 0..SEEDS {
                let result =
                    run_serialized(&code, |harness| fill(harness, operands, true, seed, mxcsr));
                if let Some(difference) = difference_in(&result, HOT_RAM) {
                    panic!("{operands:?}, mxcsr {mxcsr:#x}, seed {seed}: {difference}");
                }
            }
        }
    }
}

/// With the underflow mask clear the guest raises underflow for every tiny result, exact or not,
/// while the host (all masked) raises it only for a tiny inexact one and so leaves no flag for
/// an exact denormal. The x86-64 backend therefore takes the host-flag path only when the
/// guest's underflow is masked: 2^-126 * 0.5 and 2^-126 / 2 must still reach the interpreter's #XM.
#[test]
fn an_exact_tiny_result_with_underflow_unmasked_still_raises() {
    // Reset with UM (bit 11) clear, with PE also set, and with UE already set (unmasked).
    const MXCSRS_UNDERFLOW_UNMASKED: [u32; 3] = [0x1780, 0x17a0, 0x1790];
    const SINGLE_MIN_NORMAL: u128 = 0x0080_0000;
    const SINGLE_HALF: u128 = 0x3f00_0000;
    const SINGLE_TWO: u128 = 0x4000_0000;
    const DOUBLE_MIN_NORMAL: u128 = 0x0010_0000_0000_0000;
    const DOUBLE_HALF: u128 = 0x3fe0_0000_0000_0000;
    const DOUBLE_TWO: u128 = 0x4000_0000_0000_0000;
    #[rustfmt::skip]
    let table: &[(&str, &[u8], u128, u128)] = &[
        ("mulss xmm1, xmm2", &[0xf3, 0x0f, 0x59, 0xca, 0xf4], SINGLE_MIN_NORMAL, SINGLE_HALF),
        ("divss xmm1, xmm2", &[0xf3, 0x0f, 0x5e, 0xca, 0xf4], SINGLE_MIN_NORMAL, SINGLE_TWO),
        ("mulsd xmm1, xmm2", &[0xf2, 0x0f, 0x59, 0xca, 0xf4], DOUBLE_MIN_NORMAL, DOUBLE_HALF),
        ("divsd xmm1, xmm2", &[0xf2, 0x0f, 0x5e, 0xca, 0xf4], DOUBLE_MIN_NORMAL, DOUBLE_TWO),
    ];
    for (name, code, tiny, factor) in table {
        let code = warmed(code);
        let double = is_double(name);
        for mxcsr in MXCSRS_UNDERFLOW_UNMASKED {
            let result = run_serialized(&code, |harness| {
                fill(harness, Operands::Ordinary, double, 0, mxcsr);
                harness.cpu.xmm[1] = *tiny;
                harness.cpu.xmm[2] = *factor;
            });
            if let Some(difference) = difference_in(&result, HOT_RAM) {
                panic!(
                    "`{name}`, mxcsr {mxcsr:#x}: jit differs from the interpreter, {difference}"
                );
            }
        }
    }
}

/// What the scalar float forms leave each other in a block (`ElementFacts` and the host flags of
/// a compare on aarch64), with everything that invalidates it mixed in: other writes to the same
/// registers at either width, MXCSR loads, merges, branches that skip an instruction, and slow
/// paths that resume with a denormal. Three passes of a loop, so the facts also meet a back edge.
#[rustfmt::skip]
const CHAINED: &[(&str, &[u8])] = &[
    ("addsd xmm1, xmm2", &[0xf2, 0x0f, 0x58, 0xca]),
    ("subsd xmm2, xmm1", &[0xf2, 0x0f, 0x5c, 0xd1]),
    ("mulsd xmm1, xmm3", &[0xf2, 0x0f, 0x59, 0xcb]),
    ("divsd xmm3, xmm1", &[0xf2, 0x0f, 0x5e, 0xd9]),
    ("sqrtsd xmm2, xmm1", &[0xf2, 0x0f, 0x51, 0xd1]),
    ("addss xmm1, xmm2", &[0xf3, 0x0f, 0x58, 0xca]),
    ("mulss xmm3, xmm1", &[0xf3, 0x0f, 0x59, 0xd9]),
    ("divss xmm2, xmm3", &[0xf3, 0x0f, 0x5e, 0xd3]),
    ("subss xmm2, xmm1", &[0xf3, 0x0f, 0x5c, 0xd1]),
    ("addsd xmm1, qword ptr [rbx]", &[0xf2, 0x0f, 0x58, 0x0b]),
    ("mulsd xmm2, qword ptr [rbx+24]", &[0xf2, 0x0f, 0x59, 0x53, 0x18]),
    ("addss xmm3, dword ptr [rbx+12]", &[0xf3, 0x0f, 0x58, 0x5b, 0x0c]),
    ("movsd xmm1, qword ptr [rbx+16]", &[0xf2, 0x0f, 0x10, 0x4b, 0x10]),
    ("movsd xmm2, xmm3", &[0xf2, 0x0f, 0x10, 0xd3]),
    ("movss xmm1, xmm2", &[0xf3, 0x0f, 0x10, 0xca]),
    ("movss xmm3, dword ptr [rbx+32]", &[0xf3, 0x0f, 0x10, 0x5b, 0x20]),
    ("movapd xmm3, xmm1", &[0x66, 0x0f, 0x28, 0xd9]),
    ("movaps xmm1, xmm2", &[0x0f, 0x28, 0xca]),
    ("movlpd xmm1, qword ptr [rbx+40]", &[0x66, 0x0f, 0x12, 0x4b, 0x28]),
    ("movhpd xmm2, qword ptr [rbx+48]", &[0x66, 0x0f, 0x16, 0x53, 0x30]),
    ("movq xmm1, xmm3", &[0xf3, 0x0f, 0x7e, 0xcb]),
    ("movsd qword ptr [rbx+56], xmm1", &[0xf2, 0x0f, 0x11, 0x4b, 0x38]),
    ("movss dword ptr [rbx+64], xmm3", &[0xf3, 0x0f, 0x11, 0x5b, 0x40]),
    ("movhpd qword ptr [rbx+72], xmm2", &[0x66, 0x0f, 0x17, 0x53, 0x48]),
    ("pxor xmm3, xmm3", &[0x66, 0x0f, 0xef, 0xdb]),
    ("psllq xmm1, 1", &[0x66, 0x0f, 0x73, 0xf1, 0x01]),
    ("psrlq xmm2, 3", &[0x66, 0x0f, 0x73, 0xd2, 0x03]),
    ("paddq xmm1, xmm2", &[0x66, 0x0f, 0xd4, 0xca]),
    ("ucomisd xmm1, xmm2", &[0x66, 0x0f, 0x2e, 0xca]),
    ("comisd xmm3, xmm1", &[0x66, 0x0f, 0x2f, 0xd9]),
    ("ucomiss xmm1, xmm3", &[0x0f, 0x2e, 0xcb]),
    ("ucomisd xmm1, qword ptr [rbx+8]", &[0x66, 0x0f, 0x2e, 0x4b, 0x08]),
    ("cvttsd2si eax, xmm1", &[0xf2, 0x0f, 0x2c, 0xc1]),
    ("cvttsd2si rcx, xmm2", &[0xf2, 0x48, 0x0f, 0x2c, 0xca]),
    ("cvtsd2si eax, xmm3", &[0xf2, 0x0f, 0x2d, 0xc3]),
    ("cvttss2si eax, xmm1", &[0xf3, 0x0f, 0x2c, 0xc1]),
    ("cvtsi2sd xmm1, eax", &[0xf2, 0x0f, 0x2a, 0xc8]),
    ("cvtsi2ss xmm2, ecx", &[0xf3, 0x0f, 0x2a, 0xd1]),
    ("cvtsi2sd xmm3, rcx", &[0xf2, 0x48, 0x0f, 0x2a, 0xd9]),
    ("cvtss2sd xmm1, xmm2", &[0xf3, 0x0f, 0x5a, 0xca]),
    ("cvtsd2ss xmm2, xmm1", &[0xf2, 0x0f, 0x5a, 0xd1]),
    ("cvtsd2ss xmm3, xmm3", &[0xf2, 0x0f, 0x5a, 0xdb]),
    ("vaddsd xmm1, xmm2, xmm3", &[0xc5, 0xeb, 0x58, 0xcb]),
    ("vmulss xmm3, xmm1, xmm2", &[0xc5, 0xf2, 0x59, 0xda]),
    ("vfmadd213sd xmm1, xmm2, xmm3", &[0xc4, 0xe2, 0xe9, 0xa9, 0xcb]),
    ("vfnmsub231ss xmm3, xmm1, xmm2", &[0xc4, 0xe2, 0x71, 0xbf, 0xda]),
    ("vaddsd xmm17, xmm1, xmm2", &[0x62, 0xe1, 0xf7, 0x08, 0x58, 0xca]),
    ("vmulsd xmm1, xmm17, xmm2", &[0x62, 0xf1, 0xf7, 0x00, 0x59, 0xca]),
    ("ldmxcsr dword ptr [rbx+128]", &[0x0f, 0xae, 0x93, 0x80, 0x00, 0x00, 0x00]),
    ("ldmxcsr dword ptr [rbx+132]", &[0x0f, 0xae, 0x93, 0x84, 0x00, 0x00, 0x00]),
    ("ldmxcsr dword ptr [rbx+136]", &[0x0f, 0xae, 0x93, 0x88, 0x00, 0x00, 0x00]),
    ("stmxcsr dword ptr [rbx+140]", &[0x0f, 0xae, 0x9b, 0x8c, 0x00, 0x00, 0x00]),
    ("seta al", &[0x0f, 0x97, 0xc0]),
    ("setb al", &[0x0f, 0x92, 0xc0]),
    ("setp al", &[0x0f, 0x9a, 0xc0]),
    ("adc eax, ecx", &[0x11, 0xc8]),
    ("cmovl eax, ecx", &[0x0f, 0x4c, 0xc1]),
    ("cmovbe eax, ecx", &[0x0f, 0x46, 0xc1]),
    ("maxsd xmm1, xmm2", &[0xf2, 0x0f, 0x5f, 0xca]),
    ("addpd xmm1, xmm3", &[0x66, 0x0f, 0x58, 0xcb]),
    ("mulps xmm2, xmm1", &[0x0f, 0x59, 0xd1]),
    ("cmp eax, ecx", &[0x39, 0xc8]),
    ("movd xmm1, eax", &[0x66, 0x0f, 0x6e, 0xc8]),
    ("movq xmm2, rcx", &[0x66, 0x48, 0x0f, 0x6e, 0xd1]),
    ("movd xmm3, dword ptr [rbx+84]", &[0x66, 0x0f, 0x6e, 0x5b, 0x54]),
    ("movq qword ptr [rbx+88], xmm1", &[0x66, 0x0f, 0xd6, 0x4b, 0x58]),
    ("movq xmm2, xmm1 (66 0f d6)", &[0x66, 0x0f, 0xd6, 0xca]),
];

/// `CHAINED` for the packed forms: what is known of a whole lane, or of its element 0 alone, with
/// lanes that are replaced behind it, vectors of different lengths, and more lanes than the
/// vector cache has slots.
#[rustfmt::skip]
const PACKED_CHAINED: &[(&str, &[u8])] = &[
    ("addps xmm1, xmm2", &[0x0f, 0x58, 0xca]),
    ("subps xmm2, xmm1", &[0x0f, 0x5c, 0xd1]),
    ("mulps xmm1, xmm3", &[0x0f, 0x59, 0xcb]),
    ("divps xmm3, xmm1", &[0x0f, 0x5e, 0xd9]),
    ("sqrtps xmm2, xmm1", &[0x0f, 0x51, 0xd1]),
    ("addpd xmm1, xmm2", &[0x66, 0x0f, 0x58, 0xca]),
    ("mulpd xmm3, xmm1", &[0x66, 0x0f, 0x59, 0xd9]),
    ("divpd xmm2, xmm3", &[0x66, 0x0f, 0x5e, 0xd3]),
    ("subpd xmm2, xmm1", &[0x66, 0x0f, 0x5c, 0xd1]),
    ("minpd xmm1, xmm3", &[0x66, 0x0f, 0x5d, 0xcb]),
    ("maxps xmm3, xmm2", &[0x0f, 0x5f, 0xda]),
    ("minps xmm2, xmmword ptr [rbx+16]", &[0x0f, 0x5d, 0x53, 0x10]),
    ("addps xmm1, xmmword ptr [rbx]", &[0x0f, 0x58, 0x0b]),
    ("mulpd xmm2, xmmword ptr [rbx+32]", &[0x66, 0x0f, 0x59, 0x53, 0x20]),
    ("addss xmm1, xmm2", &[0xf3, 0x0f, 0x58, 0xca]),
    ("mulsd xmm3, xmm1", &[0xf2, 0x0f, 0x59, 0xd9]),
    ("vaddps ymm1, ymm2, ymm3", &[0xc5, 0xec, 0x58, 0xcb]),
    ("vmulpd ymm3, ymm1, ymm2", &[0xc5, 0xf5, 0x59, 0xda]),
    ("vsubpd ymm2, ymm3, ymmword ptr [rbx+40]", &[0xc5, 0xe5, 0x5c, 0x53, 0x28]),
    ("vmaxpd ymm1, ymm1, ymm3", &[0xc5, 0xf5, 0x5f, 0xcb]),
    ("vminps ymm3, ymm3, ymmword ptr [rbx+8]", &[0xc5, 0xe4, 0x5d, 0x5b, 0x08]),
    ("vcmpltps ymm3, ymm1, ymm2", &[0xc5, 0xf4, 0xc2, 0xda, 0x01]),
    ("vcmpunordpd xmm2, xmm1, xmm3", &[0xc5, 0xf1, 0xc2, 0xd3, 0x03]),
    ("vaddps zmm1, zmm2, zmm3", &[0x62, 0xf1, 0x6c, 0x48, 0x58, 0xcb]),
    ("vmulpd zmm2, zmm1, zmmword ptr [rbx]", &[0x62, 0xf1, 0xf5, 0x48, 0x59, 0x13]),
    ("vaddpd zmm3, zmm2, qword ptr [rbx+8]{1to8}", &[0x62, 0xf1, 0xed, 0x58, 0x58, 0x5b, 0x01]),
    ("vmulps zmm1, zmm3, dword ptr [rbx+12]{1to16}", &[0x62, 0xf1, 0x64, 0x58, 0x59, 0x4b, 0x03]),
    ("vfmadd231ps ymm1, ymm2, ymm3", &[0xc4, 0xe2, 0x6d, 0xb8, 0xcb]),
    ("vfmadd213pd ymm2, ymm1, ymmword ptr [rbx+32]", &[0xc4, 0xe2, 0xf5, 0xa8, 0x53, 0x20]),
    ("vfnmadd132ps zmm3, zmm1, zmm2", &[0x62, 0xf2, 0x75, 0x48, 0x9c, 0xda]),
    ("vfmsub231pd zmm1, zmm2, zmm3", &[0x62, 0xf2, 0xed, 0x48, 0xba, 0xcb]),
    ("vfnmsub213ps xmm2, xmm1, xmm3", &[0xc4, 0xe2, 0x71, 0xae, 0xd3]),
    ("vfmadd231sd xmm3, xmm1, xmm2", &[0xc4, 0xe2, 0xf1, 0xb9, 0xda]),
    ("vfmsub132ss xmm1, xmm3, xmm2", &[0xc4, 0xe2, 0x61, 0x9b, 0xca]),
    ("vfmadd231ps zmm3, zmm1, dword ptr [rbx+20]{1to16}", &[0x62, 0xf2, 0x75, 0x58, 0xb8, 0x5b, 0x05]),
    ("movaps xmm1, xmm2", &[0x0f, 0x28, 0xca]),
    ("movapd xmm3, xmm1", &[0x66, 0x0f, 0x28, 0xd9]),
    ("vmovaps ymm2, ymm1", &[0xc5, 0xfc, 0x28, 0xd1]),
    ("vmovupd zmm3, zmm2", &[0x62, 0xf1, 0xfd, 0x48, 0x10, 0xda]),
    ("movups xmm1, xmmword ptr [rbx+64]", &[0x0f, 0x10, 0x4b, 0x40]),
    ("movaps xmmword ptr [rbx+192], xmm3", &[0x0f, 0x29, 0x9b, 0xc0, 0x00, 0x00, 0x00]),
    ("shufps xmm1, xmm2, 0x4e", &[0x0f, 0xc6, 0xca, 0x4e]),
    ("unpcklpd xmm3, xmm1", &[0x66, 0x0f, 0x14, 0xd9]),
    ("movhlps xmm2, xmm3", &[0x0f, 0x12, 0xd3]),
    ("vperm2f128 ymm1, ymm2, ymm3, 0x21", &[0xc4, 0xe3, 0x6d, 0x06, 0xcb, 0x21]),
    ("vextractf128 xmm2, ymm1, 1", &[0xc4, 0xe3, 0x7d, 0x19, 0xca, 0x01]),
    ("vbroadcastss ymm3, dword ptr [rbx+4]", &[0xc4, 0xe2, 0x7d, 0x18, 0x5b, 0x04]),
    ("xorps xmm3, xmm3", &[0x0f, 0x57, 0xdb]),
    ("xorps xmm2, xmm1", &[0x0f, 0x57, 0xd1]),
    ("psllq xmm1, 1", &[0x66, 0x0f, 0x73, 0xf1, 0x01]),
    ("psrld xmm2, 3", &[0x66, 0x0f, 0x72, 0xd2, 0x03]),
    ("ldmxcsr dword ptr [rbx+128]", &[0x0f, 0xae, 0x93, 0x80, 0x00, 0x00, 0x00]),
    ("ldmxcsr dword ptr [rbx+132]", &[0x0f, 0xae, 0x93, 0x84, 0x00, 0x00, 0x00]),
    ("ldmxcsr dword ptr [rbx+136]", &[0x0f, 0xae, 0x93, 0x88, 0x00, 0x00, 0x00]),
    ("stmxcsr dword ptr [rbx+140]", &[0x0f, 0xae, 0x9b, 0x8c, 0x00, 0x00, 0x00]),
    ("cvtps2pd xmm1, xmm2", &[0x0f, 0x5a, 0xca]),
    ("cvtpd2ps xmm3, xmm1", &[0x66, 0x0f, 0x5a, 0xd9]),
    ("movmskps eax, xmm1", &[0x0f, 0x50, 0xc1]),
    ("adc eax, ecx", &[0x11, 0xc8]),
];

#[test]
fn random_chains_of_scalar_float_forms_match_the_interpreter() {
    run_random_chains(CHAINED);
}

#[test]
fn random_chains_of_packed_float_forms_match_the_interpreter() {
    run_random_chains(PACKED_CHAINED);
}

fn run_random_chains(forms: &[(&str, &[u8])]) {
    const PROGRAMS: u64 = if cfg!(target_family = "wasm") {
        60
    } else {
        400
    };
    const INSTRUCTIONS: u64 = 14;
    /// Where the ldmxcsr forms in `CHAINED` read, from rbx.
    const CONTROLS_AT: u64 = 128;
    const CONTROLS: [u32; 3] = [MXCSR_RESET, MXCSR_PRECISION_STICKY, MXCSR_ROUND_DOWN_STICKY];
    /// jo to jg with a displacement of one byte.
    const SHORT_JCC: u8 = 0x70;
    let mut rng = Rng(0x0dd5_eed0_c4a1_0001);
    for program in 0..PROGRAMS {
        // mov r10d, 3
        let mut code = warmed(&[0x41, 0xba, 3, 0, 0, 0]);
        let body = code.len();
        let mut names = Vec::new();
        for _ in 0..INSTRUCTIONS {
            let (name, bytes) = *rng.pick(forms);
            if rng.below(5) == 0 {
                let condition = rng.below(16) as u8;
                names.push(format!("j{condition:x} over"));
                code.extend([SHORT_JCC | condition, bytes.len() as u8]);
            }
            names.push(name.into());
            code.extend(bytes);
        }
        // dec r10d; jnz body
        code.extend([0x41, 0xff, 0xca, 0x0f, 0x85]);
        let back = body as i32 - (code.len() as i32 + 4);
        code.extend(back.to_le_bytes());
        code.push(0xf4);
        let operands = *rng.pick(&OPERANDS);
        let mxcsr = *rng.pick(&MXCSRS);
        let double = rng.below(3) != 0;
        let result = run_serialized(&code, |harness| {
            fill(harness, operands, double, program, mxcsr);
            for (index, control) in CONTROLS.iter().enumerate() {
                let address = harness.cpu.gpr[3] + CONTROLS_AT + 4 * index as u64;
                harness.write(address, &control.to_le_bytes());
            }
        });
        if let Some(difference) = difference_in(&result, HOT_RAM) {
            panic!(
                "program {program}, {operands:?}, mxcsr {mxcsr:#x}: jit differs from the \
                 interpreter, {difference}\n{}",
                names.join("\n")
            );
        }
    }
}

/// Conditions right after a compare come from the host flags of `fcmp` on aarch64, which a
/// denormal operand's detour through the interpreter has to put back: less, equal, greater and
/// unordered pairs with and without a denormal.
#[test]
fn conditions_after_a_compare_with_denormals_match_the_interpreter() {
    // setb al; setbe cl; setl dl; setp r8b; sets r9b; adc r10d, 0; cmova r11d, ecx; je 1f;
    // inc r12d; 1: hlt
    const CONDITIONS: &[u8] = &[
        0x0f, 0x92, 0xc0, 0x0f, 0x96, 0xc1, 0x0f, 0x9c, 0xc2, 0x41, 0x0f, 0x9a, 0xc0, 0x41, 0x0f,
        0x98, 0xc1, 0x41, 0x83, 0xd2, 0x00, 0x44, 0x0f, 0x47, 0xd9, 0x74, 0x03, 0x41, 0xff, 0xc4,
        0xf4,
    ];
    // ucomisd xmm1, xmm2; comiss xmm1, xmm2
    const COMPARES: [(&[u8], bool); 2] = [
        (&[0x66, 0x0f, 0x2e, 0xca], true),
        (&[0x0f, 0x2f, 0xca], false),
    ];
    let values = |double: bool| {
        if double {
            [1, 2, 0, 1 << 63 | 1, 1.0f64.to_bits(), f64::NAN.to_bits()]
        } else {
            let singles = [1, 2, 0, 1 << 31 | 1, 1.0f32.to_bits(), f32::NAN.to_bits()];
            singles.map(u64::from)
        }
    };
    for (compare, double) in COMPARES {
        let code = warmed(&[compare, CONDITIONS].concat());
        for first in values(double) {
            for second in values(double) {
                let result = run_serialized(&code, |harness| {
                    fill(harness, Operands::Ordinary, double, 0, MXCSR_RESET);
                    harness.cpu.xmm[1] = first as u128;
                    harness.cpu.xmm[2] = second as u128;
                });
                if let Some(difference) = difference_in(&result, HOT_RAM) {
                    panic!("double {double}, {first:#x} and {second:#x}: {difference}");
                }
            }
        }
    }
}

/// Writes of xmm1 between two scalar additions into it, from xmm2 and memory whose low elements
/// are denormal below other bits.
#[rustfmt::skip]
const WRITERS: &[(&str, &[u8])] = &[
    ("movapd xmm1, xmm2", &[0x66, 0x0f, 0x28, 0xca]),
    ("movdqa xmm1, xmmword ptr [rbx+16]", &[0x66, 0x0f, 0x6f, 0x4b, 0x10]),
    ("pand xmm1, xmm2", &[0x66, 0x0f, 0xdb, 0xca]),
    ("pxor xmm1, xmm2", &[0x66, 0x0f, 0xef, 0xca]),
    ("psrlq xmm1, 12", &[0x66, 0x0f, 0x73, 0xd1, 0x0c]),
    ("psrld xmm1, 9", &[0x66, 0x0f, 0x72, 0xd1, 0x09]),
    ("pslldq xmm1, 9", &[0x66, 0x0f, 0x73, 0xf9, 0x09]),
    ("pshufd xmm1, xmm2, 0x54", &[0x66, 0x0f, 0x70, 0xca, 0x54]),
    ("unpcklpd xmm1, xmm2", &[0x66, 0x0f, 0x14, 0xca]),
    ("movhlps xmm1, xmm2", &[0x0f, 0x12, 0xca]),
    ("mulps xmm1, xmm2", &[0x0f, 0x59, 0xca]),
    ("addpd xmm1, xmm2", &[0x66, 0x0f, 0x58, 0xca]),
    ("cvtps2pd xmm1, xmm2", &[0x0f, 0x5a, 0xca]),
    ("movss xmm1, xmm2", &[0xf3, 0x0f, 0x10, 0xca]),
    ("movsd xmm1, xmm2", &[0xf2, 0x0f, 0x10, 0xca]),
    ("movss xmm1, dword ptr [rbx+16]", &[0xf3, 0x0f, 0x10, 0x4b, 0x10]),
    ("movsd xmm1, qword ptr [rbx+16]", &[0xf2, 0x0f, 0x10, 0x4b, 0x10]),
    ("movlpd xmm1, qword ptr [rbx+16]", &[0x66, 0x0f, 0x12, 0x4b, 0x10]),
    ("movhpd xmm1, qword ptr [rbx+16]", &[0x66, 0x0f, 0x16, 0x4b, 0x10]),
    ("movd xmm1, ecx", &[0x66, 0x0f, 0x6e, 0xc9]),
    ("movq xmm1, rcx", &[0x66, 0x48, 0x0f, 0x6e, 0xc9]),
    ("movq xmm1, xmm2", &[0xf3, 0x0f, 0x7e, 0xca]),
    ("minsd xmm1, xmm2", &[0xf2, 0x0f, 0x5d, 0xca]),
    ("minps xmm1, xmm2", &[0x0f, 0x5d, 0xca]),
    ("pinsrd xmm1, ecx, 0", &[0x66, 0x0f, 0x3a, 0x22, 0xc9, 0x00]),
    ("pinsrw xmm1, ecx, 7", &[0x66, 0x0f, 0xc4, 0xc9, 0x07]),
    ("pmovzxbw xmm1, xmm2", &[0x66, 0x0f, 0x38, 0x30, 0xca]),
    ("aesenc xmm1, xmm2", &[0x66, 0x0f, 0x38, 0xdc, 0xca]),
    ("sha256msg1 xmm1, xmm2", &[0x0f, 0x38, 0xcc, 0xca]),
    ("crc32 eax, ecx", &[0xf2, 0x0f, 0x38, 0xf1, 0xc1]),
    ("cvtsi2sd xmm1, ecx", &[0xf2, 0x0f, 0x2a, 0xc9]),
    ("sqrtsd xmm1, xmm2", &[0xf2, 0x0f, 0x51, 0xca]),
    ("vpand ymm1, ymm1, ymm2", &[0xc5, 0xf5, 0xdb, 0xca]),
    ("vmovdqa ymm1, ymm2", &[0xc5, 0xfd, 0x6f, 0xca]),
    ("vpaddq xmm1, xmm1, xmm2", &[0xc5, 0xf1, 0xd4, 0xca]),
    ("vmovsd xmm1, xmm1, xmm2", &[0xc5, 0xf3, 0x10, 0xca]),
    ("vmovq xmm1, rcx", &[0xc4, 0xe1, 0xf9, 0x6e, 0xc9]),
    ("vpbroadcastq xmm1, xmm2", &[0xc4, 0xe2, 0x79, 0x59, 0xca]),
    ("vpternlogq xmm1, xmm1, xmm2, 0x96", &[0x62, 0xf3, 0xf5, 0x08, 0x25, 0xca, 0x96]),
    ("pblendw xmm1, xmm2, 0x0f", &[0x66, 0x0f, 0x3a, 0x0e, 0xca, 0x0f]),
    ("pshufb xmm1, xmm2", &[0x66, 0x0f, 0x38, 0x00, 0xca]),
];

/// Whatever writes a register between two scalar float instructions ends what the first left
/// known about it (`ElementFacts`): the second must see its denormals and keep its high part.
#[test]
fn a_write_between_scalar_float_forms_matches_the_interpreter() {
    // (movsd xmm1, [rbx+32]; addsd xmm1, xmm3), addsd xmm1, xmm3, and the same for singles.
    const FORMS: [(&[u8], &[u8], bool); 2] = [
        (
            &[0xf2, 0x0f, 0x10, 0x4b, 0x20, 0xf2, 0x0f, 0x58, 0xcb],
            &[0xf2, 0x0f, 0x58, 0xcb, 0xf4],
            true,
        ),
        (
            &[0xf3, 0x0f, 0x10, 0x4b, 0x20, 0xf3, 0x0f, 0x58, 0xcb],
            &[0xf3, 0x0f, 0x58, 0xcb, 0xf4],
            false,
        ),
    ];
    const DENORMAL_BELOW_OTHERS: u128 = 0x3ff0_1234_5678_9abc_0000_0000_0000_0123;
    const DENORMAL_SINGLE_BELOW_OTHERS: u128 = 0x3ff0_1234_5678_9abc_4000_0000_0000_0123;
    for (before, after, double) in FORMS {
        for (name, writer) in WRITERS {
            let code = warmed(&[before, writer, after].concat());
            for mxcsr in [MXCSR_RESET, MXCSR_PRECISION_STICKY] {
                for source in [DENORMAL_BELOW_OTHERS, DENORMAL_SINGLE_BELOW_OTHERS] {
                    let result = run_serialized(&code, |harness| {
                        fill(harness, Operands::Ordinary, double, 0, mxcsr);
                        harness.cpu.gpr[1] = 0x0123;
                        harness.cpu.xmm[2] = source;
                        // Tiny, so that a sum with a denormal shows it.
                        harness.cpu.xmm[3] = if double {
                            f64::MIN_POSITIVE.to_bits() as u128 * 2
                        } else {
                            f32::MIN_POSITIVE.to_bits() as u128 * 2
                        };
                        let address = harness.cpu.gpr[3] + 16;
                        harness.write(address, &source.to_le_bytes());
                    });
                    if let Some(difference) = difference_in(&result, HOT_RAM) {
                        panic!("`{name}`, double {double}, mxcsr {mxcsr:#x}: {difference}");
                    }
                }
            }
        }
    }
}
