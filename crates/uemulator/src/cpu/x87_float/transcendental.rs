//! fsin, fcos, fsincos, fptan, fpatan, f2xm1, fyl2x and fyl2xp1. Neither vendor documents the low
//! bit of their results, only an error bound (within one unit in the last place when rounding to
//! nearest, 1.5 otherwise: SDM vol. 1, 8.3.10). Here every result is the rounding, under FCW.RC, of
//! a value good to about 120 bits, so it is the correctly rounded one but for odds of 2^-55, and the
//! same on every host. Precision control does not apply (SDM vol. 1, 8.1.5.2).
//!
//! The approximations are power series on `Wide`, a number with a 128-bit significand whose
//! operations all round toward zero. Series are arranged so that a small operand comes out as
//! itself times something near 1: that keeps the relative error of tiny results, and leaves them on
//! the right side of the operand for the directed roundings.
//!
//! An unmasked denormal operand ends the instruction before anything is computed, or PE and UE of a
//! result nobody sees would be raised with it: hence the `proceeds` tests.

use super::*;

/// The operands of fsin and its kin from here on (2^63) set C2 and are left alone.
const RANGE_LIMIT_EXPONENT: i32 = 63;
/// pi/2 as the hardware reduces by: pi cut to 66 bits (SDM vol. 1, 8.3.8), in units of 2^-67.
const HALF_PI: u128 = 0xc_90fd_aa22_168c_234c;
const HALF_PI_UNIT: i32 = -67;
/// Operands below 1/2 need no reduction.
const LEAST_REDUCED_EXPONENT: i32 = -1;

const SINE_TERMS: u32 = 17;
const EXPONENTIAL_TERMS: u32 = 31;
/// For arguments up to 1/5 (`logarithm`).
const LOGARITHM_TERMS: u32 = 28;
/// For arguments up to 1/16 (`arctangent`).
const ARCTANGENT_TERMS: u32 = 17;

/// sign x significand x 2^(exponent - 127), with bit 127 of the significand set, or 0.
#[derive(Clone, Copy)]
struct Wide {
    sign: bool,
    exponent: i32,
    significand: u128,
}

const ONE: Wide = Wide::constant(0, 1 << 127);
const PI: Wide = Wide::constant(1, 0xc90f_daa2_2168_c234_c4c6_628b_80dc_1cd1);
const LN_2: Wide = Wide::constant(-1, 0xb172_17f7_d1cf_79ab_c9e3_b398_03f2_f6af);
const LOG2_E: Wide = Wide::constant(0, 0xb8aa_3b29_5c17_f0bb_be87_fed0_691d_3e88);
/// atan(n / 8) for n = 1 to 8.
const ARCTANGENT_OF_EIGHTHS: [Wide; 8] = [
    Wide::constant(-4, 0xfead_d4d5_617b_6e32_c897_989f_3e88_8ef7),
    Wide::constant(-3, 0xfadb_afc9_6406_eb15_6dc7_9ef5_f7a2_17e5),
    Wide::constant(-2, 0xb7b0_ca0f_26f7_8473_8aa3_2122_dcfe_4483),
    Wide::constant(-2, 0xed63_382b_0dda_7b45_6fe4_45ec_bc3a_8d03),
    Wide::constant(-1, 0x8f00_5d5e_f7f5_9f9b_5c83_5e16_65c4_3747),
    Wide::constant(-1, 0xa4bc_7d19_34f7_0924_19a8_7f2a_457d_ac9e),
    Wide::constant(-1, 0xb805_3e2b_c231_9e73_cb2d_a552_10a4_443d),
    Wide::constant(-1, 0xc90f_daa2_2168_c234_c4c6_628b_80dc_1cd1),
];

impl Wide {
    const ZERO: Wide = Wide::constant(0, 0);

    const fn constant(exponent: i32, significand: u128) -> Wide {
        Wide {
            sign: false,
            exponent,
            significand,
        }
    }

    fn of(x: &Unpacked) -> Wide {
        Wide {
            sign: x.sign,
            exponent: x.exponent,
            significand: (x.significand as u128) << 64,
        }
    }

    /// `magnitude` x 2^unit.
    fn from_integer(sign: bool, magnitude: u128, unit: i32) -> Wide {
        if magnitude == 0 {
            return Wide::ZERO;
        }
        let shift = magnitude.leading_zeros();
        Wide {
            sign,
            exponent: unit + 127 - shift as i32,
            significand: magnitude << shift,
        }
    }

    fn magnitude(self) -> Wide {
        Wide {
            sign: false,
            ..self
        }
    }

    fn negated_if(self, negate: bool) -> Wide {
        Wide {
            sign: self.sign ^ negate,
            ..self
        }
    }

    fn doubled(self) -> Wide {
        Wide {
            exponent: self.exponent + 1,
            ..self
        }
    }

    fn times(self, other: Wide) -> Wide {
        const LOW: u128 = u64::MAX as u128;
        let (a, b) = (self.significand, other.significand);
        let (a_high, a_low, b_high, b_low) = (a >> 64, a & LOW, b >> 64, b & LOW);
        let (cross_a, cross_b) = (a_high * b_low, a_low * b_high);
        let carry = ((a_low * b_low) >> 64) + (cross_a & LOW) + (cross_b & LOW);
        let high = a_high * b_high + (cross_a >> 64) + (cross_b >> 64) + (carry >> 64);
        Wide::from_integer(
            self.sign ^ other.sign,
            high,
            self.exponent + other.exponent - 126,
        )
    }

    /// The bits a small divisor costs are made up with zeros: the error is below n x 2^-127.
    fn divided_by_integer(self, n: u32) -> Wide {
        Wide::from_integer(self.sign, self.significand / n as u128, self.exponent - 127)
    }

    fn divided_by(self, other: Wide) -> Wide {
        let mut remainder = self.significand;
        let mut quotient = 0u128;
        let mut exponent = self.exponent - other.exponent;
        if remainder == 0 {
            return Wide::ZERO;
        }
        // Long division; a remainder's top bit that a shift moves out still counts.
        let mut moved_out = false;
        if remainder < other.significand {
            exponent -= 1;
            moved_out = remainder >> 127 != 0;
            remainder <<= 1;
        }
        for _ in 0..u128::BITS {
            quotient <<= 1;
            if moved_out || remainder >= other.significand {
                remainder = remainder.wrapping_sub(other.significand);
                quotient |= 1;
            }
            moved_out = remainder >> 127 != 0;
            remainder <<= 1;
        }
        Wide {
            sign: self.sign ^ other.sign,
            exponent,
            significand: quotient,
        }
    }

    fn plus(self, other: Wide) -> Wide {
        let key = |value: &Wide| (value.significand != 0, value.exponent, value.significand);
        let (large, small) = if key(&self) >= key(&other) {
            (self, other)
        } else {
            (other, self)
        };
        if small.significand == 0 {
            return large;
        }
        let distance = (large.exponent - small.exponent) as u32;
        let aligned = small.significand.checked_shr(distance).unwrap_or(0);
        if large.sign == small.sign {
            let (sum, carry) = large.significand.overflowing_add(aligned);
            return if carry {
                Wide {
                    sign: large.sign,
                    exponent: large.exponent + 1,
                    significand: sum >> 1 | 1 << 127,
                }
            } else {
                Wide {
                    significand: sum,
                    ..large
                }
            };
        }
        // One less when bits were shifted out, so that 1 minus something tiny stays below 1.
        let inexact = distance != 0 && small.significand.trailing_zeros() < distance;
        let difference = large.significand - aligned - inexact as u128;
        Wide::from_integer(large.sign, difference, large.exponent - 127)
    }

    fn minus(self, other: Wide) -> Wide {
        self.plus(other.negated_if(true))
    }

    fn rounded(self, env: &mut Env) -> Extended {
        round_extended(
            env,
            EXTENDED_PRECISION_BITS,
            self.sign,
            self.exponent,
            self.significand >> 1 | 1,
        )
    }

    /// For the few results that are exact. The hardware reports them as inexact all the same.
    fn rounded_exact(self, env: &mut Env) -> Extended {
        let result = round_extended(
            env,
            EXTENDED_PRECISION_BITS,
            self.sign,
            self.exponent,
            self.significand >> 1 | self.significand & 1,
        );
        env.flags |= EXCEPTION_PRECISION;
        if self.exponent < MIN_EXPONENT {
            env.flags |= EXCEPTION_UNDERFLOW;
        }
        result
    }
}

/// 1 - y/(first (first + 1)) (1 - y/((first + 2)(first + 3)) (1 - ...)): sin(r)/r for `first` 2 and
/// cos(r) for `first` 1, with y = r^2 and r up to pi/4.
fn alternating_factorials(square: Wide, first: u32) -> Wide {
    let mut sum = ONE;
    for term in (0..SINE_TERMS).rev() {
        let n = first + 2 * term;
        sum = ONE.minus(square.times(sum).divided_by_integer(n * (n + 1)));
    }
    sum
}

/// 1 + y/3 + y^2/5 + ...: atanh(s)/s for y = s^2, atan(s)/s for y = -s^2.
fn odd_reciprocals(square: Wide, terms: u32) -> Wide {
    let mut sum = Wide::ZERO;
    for term in (0..terms).rev() {
        sum = ONE.divided_by_integer(2 * term + 1).plus(square.times(sum));
    }
    sum
}

/// Sine and cosine of a finite, nonzero operand below 2^63.
fn sine_cosine(x: &Unpacked) -> (Wide, Wide) {
    let (quadrant, rest) = if x.exponent < LEAST_REDUCED_EXPONENT {
        (0, Wide::of(x).magnitude())
    } else {
        // |x| in units of 2^-67, modulo pi/2; the shift is split to stay within 128 bits.
        let shift = (x.exponent - 63 - HALF_PI_UNIT) as u32;
        let first_shift = shift.min(60);
        let second_shift = shift - first_shift;
        let first = (x.significand as u128) << first_shift;
        let second = (first % HALF_PI) << second_shift;
        let quotient = ((first / HALF_PI) << second_shift) + second / HALF_PI;
        let left = second % HALF_PI;
        // To the nearest multiple. It is never one exactly: that takes a 66-bit significand.
        let (quotient, past, left) = if left > HALF_PI / 2 {
            (quotient + 1, true, HALF_PI - left)
        } else {
            (quotient, false, left)
        };
        (
            quotient as u32 & 3,
            Wide::from_integer(past, left, HALF_PI_UNIT),
        )
    };
    let square = rest.times(rest);
    let sine = rest.times(alternating_factorials(square, 2));
    let cosine = alternating_factorials(square, 1);
    let (sine, cosine) = match quadrant {
        0 => (sine, cosine),
        1 => (cosine, sine.negated_if(true)),
        2 => (sine.negated_if(true), cosine.negated_if(true)),
        _ => (cosine.negated_if(true), sine),
    };
    (sine.negated_if(x.sign), cosine)
}

/// What the four trigonometric functions share: a NaN, an invalid infinity or a zero is answered
/// by `Err`, with `at_zero` made from the zero; an operand out of range by `Ok(None)`.
fn trigonometric_operand(
    env: &mut Env,
    value: Extended,
    at_zero: (Extended, Extended),
) -> Result<Option<Unpacked>, (Extended, Extended)> {
    let before = env.begin();
    let x = unpack(env, value);
    if let Some(nan) = propagate_nan_one(env, &x) {
        env.forget_denormal(before);
        return Err((nan, nan));
    }
    match x.kind {
        Kind::Infinity => {
            let invalid = env.invalid();
            Err((invalid, invalid))
        }
        Kind::Zero => Err(at_zero),
        _ if x.exponent >= RANGE_LIMIT_EXPONENT => Ok(None),
        _ => Ok(Some(x)),
    }
}

/// Which results `trigonometric` rounds: rounding one raises flags for it.
#[derive(Clone, Copy, PartialEq)]
pub(in crate::cpu) enum Trigonometric {
    Sine,
    Cosine,
    Both,
    Tangent,
}

/// (new ST(0), value to push) of fsin, fcos, fsincos and fptan, or `None` for an operand out of
/// range. The instructions that push nothing ignore the second.
pub(in crate::cpu) fn trigonometric(
    env: &mut Env,
    value: Extended,
    function: Trigonometric,
) -> Option<(Extended, Extended)> {
    let one = Extended::from_integer(1);
    let at_zero = match function {
        Trigonometric::Cosine => (one, one),
        _ => (value, one),
    };
    let x = match trigonometric_operand(env, value, at_zero) {
        Err(special) => return Some(special),
        Ok(operand) => operand?,
    };
    if !env.proceeds() {
        return Some((value, one));
    }
    let (sine, cosine) = sine_cosine(&x);
    Some(match function {
        Trigonometric::Sine => (sine.rounded(env), one),
        Trigonometric::Cosine => (cosine.rounded(env), one),
        Trigonometric::Both => (sine.rounded(env), cosine.rounded(env)),
        Trigonometric::Tangent => (sine.divided_by(cosine).rounded(env), one),
    })
}

/// atan(a / b) for positive a <= b.
fn arctangent_of_ratio(a: Wide, b: Wide) -> Wide {
    let ratio = a.divided_by(b);
    // atan(t) = atan(c) + atan((t - c)/(1 + tc)) with c the nearest eighth.
    let eighths = if ratio.exponent < -4 {
        0
    } else {
        let doubled = (ratio.significand >> (123 - ratio.exponent)) as usize;
        doubled.div_ceil(2)
    };
    let (base, rest) = if eighths == 0 {
        (Wide::ZERO, ratio)
    } else {
        let nearest = Wide::from_integer(false, eighths as u128, -3);
        (
            ARCTANGENT_OF_EIGHTHS[eighths - 1],
            ratio
                .minus(nearest)
                .divided_by(ONE.plus(ratio.times(nearest))),
        )
    };
    let square = rest.times(rest).negated_if(true);
    base.plus(rest.times(odd_reciprocals(square, ARCTANGENT_TERMS)))
}

/// fpatan: the angle of the point (x, y), from ST(0) and ST(1).
pub(in crate::cpu) fn arctangent(env: &mut Env, x: Extended, y: Extended) -> Extended {
    let before = env.begin();
    let x = unpack(env, x);
    let y = unpack(env, y);
    if let Some(nan) = propagate_nan(env, &x, &y) {
        env.forget_denormal(before);
        return nan;
    }
    if !env.proceeds() {
        return y.raw;
    }
    // The angle within the first quadrant.
    let half_pi = Wide { exponent: 0, ..PI };
    let angle = match (x.kind, y.kind) {
        (_, Kind::Zero) | (Kind::Infinity, Kind::Finite) => Wide::ZERO,
        (Kind::Zero, _) | (Kind::Finite, Kind::Infinity) => half_pi,
        (Kind::Infinity, Kind::Infinity) => Wide { exponent: -1, ..PI },
        _ => {
            let (width, height) = (Wide::of(&x).magnitude(), Wide::of(&y).magnitude());
            if (height.exponent, height.significand) <= (width.exponent, width.significand) {
                arctangent_of_ratio(height, width)
            } else {
                half_pi.minus(arctangent_of_ratio(width, height))
            }
        }
    };
    let angle = if x.sign { PI.minus(angle) } else { angle };
    if angle.significand == 0 {
        return Extended::zero(y.sign);
    }
    angle.negated_if(y.sign).rounded(env)
}

/// 2 atanh(s)/ln 2.
fn logarithm_from_ratio(s: Wide) -> Wide {
    s.times(odd_reciprocals(s.times(s), LOGARITHM_TERMS))
        .times(LOG2_E)
        .doubled()
}

/// log2 of a positive number, and whether that is exact (for a power of two).
fn logarithm(x: Wide) -> (Wide, bool) {
    // x = 2^power m with m in [3/4, 3/2): log2(m) = 2 atanh((m - 1)/(m + 1))/ln 2.
    let above = x.significand >> 126 == 3;
    let power = x.exponent + above as i32;
    let mantissa = Wide {
        exponent: -(above as i32),
        ..x
    };
    let power = Wide::from_integer(power < 0, power.unsigned_abs() as u128, 0);
    let distance = mantissa.minus(ONE);
    if distance.significand == 0 {
        return (power, true);
    }
    let fraction = logarithm_from_ratio(distance.divided_by(mantissa.plus(ONE)));
    (power.plus(fraction), false)
}

fn finish_product(env: &mut Env, logarithm: Wide, y: &Unpacked, exact: bool) -> Extended {
    let product = logarithm.times(Wide::of(y));
    if exact {
        product.rounded_exact(env)
    } else {
        product.rounded(env)
    }
}

/// fyl2x: y log2(x), from ST(0) and ST(1).
pub(in crate::cpu) fn y_log2_x(env: &mut Env, x: Extended, y: Extended) -> Extended {
    let before = env.begin();
    let x = unpack(env, x);
    let y = unpack(env, y);
    if let Some(nan) = propagate_nan(env, &x, &y) {
        env.forget_denormal(before);
        return nan;
    }
    let invalid = match (x.kind, y.kind) {
        (Kind::Zero | Kind::Infinity, Kind::Zero) => true,
        (Kind::Zero, _) => false,
        _ if x.sign => true,
        (Kind::Finite, Kind::Infinity) => (x.exponent, x.significand) == (0, INTEGER_BIT),
        _ => false,
    };
    if invalid {
        env.forget_denormal(before);
        return env.invalid();
    }
    match (x.kind, y.kind) {
        (Kind::Zero, Kind::Infinity) => return Extended::infinity(!y.sign),
        (Kind::Zero, _) => {
            env.forget_denormal(before);
            env.flags |= EXCEPTION_ZERO_DIVIDE;
            return Extended::infinity(!y.sign);
        }
        (Kind::Infinity, _) => return Extended::infinity(y.sign),
        (_, Kind::Infinity) => return Extended::infinity(y.sign ^ (x.exponent < 0)),
        (_, Kind::Zero) => return Extended::zero(y.sign ^ (x.exponent < 0)),
        _ if !env.proceeds() => return y.raw,
        _ => {}
    }
    let (logarithm, exact) = logarithm(Wide::of(&x));
    if logarithm.significand == 0 {
        return Extended::zero(y.sign);
    }
    finish_product(env, logarithm, &y, exact)
}

/// fyl2xp1: y log2(x + 1), from ST(0) and ST(1). The manuals define it for |x| up to 1 - sqrt(1/2)
/// only. It goes on being right above that, and at -1 and below returns x, as Intel's does.
pub(in crate::cpu) fn y_log2_x_plus_1(env: &mut Env, x: Extended, y: Extended) -> Extended {
    let before = env.begin();
    let x = unpack(env, x);
    let y = unpack(env, y);
    if let Some(nan) = propagate_nan(env, &x, &y) {
        env.forget_denormal(before);
        return nan;
    }
    let sign = x.sign ^ y.sign;
    match (x.kind, y.kind) {
        (Kind::Infinity, _) if x.sign || y.kind == Kind::Zero => {
            env.forget_denormal(before);
            return env.invalid();
        }
        (Kind::Zero, Kind::Infinity) => return env.invalid(),
        (Kind::Infinity, _) | (_, Kind::Infinity) => return Extended::infinity(sign),
        (Kind::Zero, _) | (_, Kind::Zero) => return Extended::zero(sign),
        _ if !env.proceeds() => return y.raw,
        _ if x.sign && x.exponent >= 0 => {
            env.flags |= EXCEPTION_PRECISION;
            return x.raw;
        }
        _ => {}
    }
    let value = Wide::of(&x);
    // Up to 1/4 the sum would lose bits of a small x: log2(1 + x) = 2 atanh(x/(2 + x))/ln 2.
    let (logarithm, exact) = if x.exponent < -2 {
        let ratio = value.divided_by(ONE.doubled().plus(value));
        (logarithm_from_ratio(ratio), false)
    } else {
        logarithm(ONE.plus(value))
    };
    finish_product(env, logarithm, &y, exact)
}

/// f2xm1: 2^x - 1. The manuals define it for |x| up to 1 only; beyond, x comes back, as from
/// Intel's.
pub(in crate::cpu) fn exponential_less_1(env: &mut Env, value: Extended) -> Extended {
    let before = env.begin();
    let x = unpack(env, value);
    if let Some(nan) = propagate_nan_one(env, &x) {
        env.forget_denormal(before);
        return nan;
    }
    match x.kind {
        Kind::Zero => return value,
        Kind::Infinity if x.sign => return Extended::from_integer(-1),
        Kind::Infinity => return value,
        _ if !env.proceeds() => return value,
        _ => {}
    }
    if x.exponent >= 0 {
        env.flags |= EXCEPTION_PRECISION;
        // 2^1 - 1 = 1 is among the values that come back; 2^-1 - 1 = -1/2 is not.
        let minus_one = x.sign && (x.exponent, x.significand) == (0, INTEGER_BIT);
        return if minus_one {
            Extended::pack(true, EXPONENT_BIAS as u16 - 1, INTEGER_BIT)
        } else {
            value
        };
    }
    let power = Wide::of(&x).times(LN_2);
    let mut sum = ONE;
    for term in (0..EXPONENTIAL_TERMS).rev() {
        sum = ONE.plus(power.times(sum).divided_by_integer(term + 2));
    }
    power.times(sum).rounded(env)
}
