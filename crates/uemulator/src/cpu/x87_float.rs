//! Exact arithmetic on x87 80-bit extended values. Every operation takes and returns the raw
//! register format, rounds once under FCW's rounding and precision control, and records the
//! exception flags it raises in an `Env`; `fpu.rs` merges them into FSW and decides from the masks
//! whether the result is written. The host FPU never sees these values: it has no 64-bit
//! significand on most hosts, and no portable way to pick x87 NaNs or report the flags.

use super::sse::{
    WIDE_BITS, WIDE_LEADING_BIT, leading_bit, rounds_up, shift_right_sticky, split_significand,
};
use core::cmp::Ordering;

mod transcendental;

pub(super) use transcendental::{
    Trigonometric, arctangent, exponential_less_1, trigonometric, y_log2_x, y_log2_x_plus_1,
};

/// FSW (and FCW mask) bits of the six exceptions, and the stack fault that accompanies IE.
pub(super) const EXCEPTION_INVALID: u16 = 1 << 0;
pub(super) const EXCEPTION_DENORMAL: u16 = 1 << 1;
pub(super) const EXCEPTION_ZERO_DIVIDE: u16 = 1 << 2;
pub(super) const EXCEPTION_OVERFLOW: u16 = 1 << 3;
pub(super) const EXCEPTION_UNDERFLOW: u16 = 1 << 4;
pub(super) const EXCEPTION_PRECISION: u16 = 1 << 5;
pub(super) const EXCEPTION_STACK_FAULT: u16 = 1 << 6;
pub(super) const EXCEPTION_FLAGS: u16 = 0x3f;
/// Exceptions detected before the result is computed: unmasked, they leave the destination and
/// the stack untouched (SDM vol. 1, 8.5).
const PRE_COMPUTATION: u16 = EXCEPTION_INVALID | EXCEPTION_DENORMAL | EXCEPTION_ZERO_DIVIDE;

pub(super) const ROUND_NEAREST_EVEN: u32 = 0;
pub(super) const ROUND_DOWN: u32 = 1;
pub(super) const ROUND_UP: u32 = 2;
pub(super) const ROUND_TOWARD_ZERO: u32 = 3;
const ROUNDING_CONTROL_SHIFT: u32 = 10;
const ROUNDING_CONTROL_MASK: u16 = 3;
const PRECISION_CONTROL_SHIFT: u32 = 8;
const PRECISION_CONTROL_MASK: u16 = 3;
const PRECISION_SINGLE: u16 = 0;
const PRECISION_DOUBLE: u16 = 2;
/// Significand widths precision control selects. The reserved setting 01 behaves as extended.
const SINGLE_PRECISION_BITS: u32 = 24;
const DOUBLE_PRECISION_BITS: u32 = 53;
pub(super) const EXTENDED_PRECISION_BITS: u32 = 64;

const EXPONENT_BIAS: i32 = 16383;
const EXPONENT_SPECIAL: u16 = 0x7fff;
const SIGN_BIT: u16 = 0x8000;
const INTEGER_BIT: u64 = 1 << 63;
const QUIET_BIT: u64 = 1 << 62;
/// Unbiased exponents of the smallest and largest normal extended numbers.
const MIN_EXPONENT: i32 = 1 - EXPONENT_BIAS;
const MAX_EXPONENT: i32 = EXPONENT_BIAS;
/// Unmasked overflow and underflow deliver the rounded result with its exponent moved this far
/// back into range (SDM vol. 1, 8.5.4 and 8.5.5).
const WRAP_BIAS: i32 = 24576;
/// Where a 64-bit significand's integer bit lands when widened for rounding.
const WIDEN_SHIFT: u32 = WIDE_LEADING_BIT - 63;
/// fscale counts beyond this overflow or underflow any extended value, so larger ones are clamped
/// to it before the exponent arithmetic.
const SCALE_LIMIT: i64 = 1 << 16;
/// fprem and fprem1 reduce by at most this many quotient bits per step: with a larger exponent
/// difference they compute a partial remainder and set C2.
const REMAINDER_STEP_LIMIT: i32 = 64;
/// A partial remainder step clears 32 + (difference mod 32) quotient bits, as AMD documents and
/// Intel hardware does, so the last step of a loop is the one that yields the quotient bits.
const PARTIAL_REMAINDER_BASE: i32 = 32;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) struct Extended {
    pub(super) sign_exponent: u16,
    pub(super) significand: u64,
}

impl Extended {
    /// The QNaN invalid operations produce with IE masked: negative, quiet, empty payload.
    pub(super) const INDEFINITE: Extended = Extended {
        sign_exponent: 0xffff,
        significand: INTEGER_BIT | QUIET_BIT,
    };

    pub(super) fn from_bytes(raw: [u8; 10]) -> Extended {
        Extended {
            significand: u64::from_le_bytes(raw[..8].try_into().unwrap()),
            sign_exponent: u16::from_le_bytes([raw[8], raw[9]]),
        }
    }

    pub(super) fn to_bytes(self) -> [u8; 10] {
        let mut raw = [0u8; 10];
        raw[..8].copy_from_slice(&self.significand.to_le_bytes());
        raw[8..].copy_from_slice(&self.sign_exponent.to_le_bytes());
        raw
    }

    fn pack(sign: bool, exponent_field: u16, significand: u64) -> Extended {
        Extended {
            sign_exponent: exponent_field | if sign { SIGN_BIT } else { 0 },
            significand,
        }
    }

    pub(super) fn zero(sign: bool) -> Extended {
        Self::pack(sign, 0, 0)
    }

    pub(super) fn infinity(sign: bool) -> Extended {
        Self::pack(sign, EXPONENT_SPECIAL, INTEGER_BIT)
    }

    pub(super) fn sign(self) -> bool {
        self.sign_exponent & SIGN_BIT != 0
    }

    fn exponent_field(self) -> u16 {
        self.sign_exponent & !SIGN_BIT
    }

    pub(super) fn negated(self) -> Extended {
        Extended {
            sign_exponent: self.sign_exponent ^ SIGN_BIT,
            ..self
        }
    }

    pub(super) fn absolute(self) -> Extended {
        Extended {
            sign_exponent: self.sign_exponent & !SIGN_BIT,
            ..self
        }
    }

    fn is_normal(self) -> bool {
        (1..EXPONENT_SPECIAL).contains(&self.exponent_field())
            && self.significand & INTEGER_BIT != 0
    }

    fn quieted(self) -> Extended {
        Extended {
            significand: self.significand | QUIET_BIT,
            ..self
        }
    }

    /// What the register holds, from the raw bits as FXAM and the tag word see it.
    pub(super) fn class(self) -> Class {
        let integer_bit_set = self.significand & INTEGER_BIT != 0;
        match self.exponent_field() {
            0 if self.significand == 0 => Class::Zero,
            0 => Class::Denormal,
            EXPONENT_SPECIAL if !integer_bit_set => Class::Unsupported,
            EXPONENT_SPECIAL if self.significand << 1 == 0 => Class::Infinity,
            EXPONENT_SPECIAL => Class::Nan,
            _ if integer_bit_set => Class::Normal,
            _ => Class::Unsupported,
        }
    }

    /// A finite value from a sign, the unbiased exponent of bit 63 and a nonzero significand that
    /// needs no rounding (it is normalised here). Used for exact results.
    fn exact(sign: bool, exponent: i32, significand: u64) -> Extended {
        let shift = significand.leading_zeros();
        Self::pack(
            sign,
            (exponent - shift as i32 + EXPONENT_BIAS) as u16,
            significand << shift,
        )
    }

    pub(super) fn from_integer(value: i64) -> Extended {
        if value == 0 {
            return Self::zero(false);
        }
        Self::exact(value < 0, 63, value.unsigned_abs())
    }
}

/// FXAM's classes. A pseudo-denormal (exponent 0, integer bit set) is a denormal.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum Class {
    /// Unnormals, pseudo-infinities and pseudo-NaNs: formats the 387 and later reject.
    Unsupported,
    Nan,
    Normal,
    Infinity,
    Zero,
    Denormal,
}

/// Rounding and precision control and the masks from FCW, and what one instruction raises.
pub(super) struct Env {
    rounding: u32,
    precision_bits: u32,
    masks: u16,
    pub(super) flags: u16,
    /// C1 afterwards: set when rounding increased the magnitude, cleared by a stack underflow and
    /// set by an overflow. `None` leaves C1 as it was.
    pub(super) condition_1: Option<bool>,
    /// A memory operand converted by `from_format` was denormal. Its DE is raised when the
    /// operation starts (`begin`), so that a NaN operand can still take priority over it.
    memory_denormal: bool,
}

impl Env {
    pub(super) fn new(fcw: u16) -> Env {
        Env {
            rounding: ((fcw >> ROUNDING_CONTROL_SHIFT) & ROUNDING_CONTROL_MASK) as u32,
            precision_bits: match (fcw >> PRECISION_CONTROL_SHIFT) & PRECISION_CONTROL_MASK {
                PRECISION_SINGLE => SINGLE_PRECISION_BITS,
                PRECISION_DOUBLE => DOUBLE_PRECISION_BITS,
                _ => EXTENDED_PRECISION_BITS,
            },
            masks: fcw & EXCEPTION_FLAGS,
            flags: 0,
            condition_1: Some(false),
            memory_denormal: false,
        }
    }

    pub(super) fn rounding(&self) -> u32 {
        self.rounding
    }

    fn masked(&self, exception: u16) -> bool {
        self.masks & exception != 0
    }

    /// The exceptions raised so far that FCW does not mask.
    pub(super) fn unmasked(&self) -> u16 {
        self.flags & !self.masks & EXCEPTION_FLAGS
    }

    /// Whether the instruction writes its result: not after an unmasked IE, DE or ZE.
    pub(super) fn proceeds(&self) -> bool {
        self.unmasked() & PRE_COMPUTATION == 0
    }

    /// `proceeds` for a store to memory, which an unmasked overflow or underflow also suppresses.
    pub(super) fn stores(&self) -> bool {
        self.unmasked() & (PRE_COMPUTATION | EXCEPTION_OVERFLOW | EXCEPTION_UNDERFLOW) == 0
    }

    /// The flags and C1 of an instruction that an unmasked IE, DE or ZE stopped before it computed
    /// anything.
    pub(super) fn before_computation(&self) -> (u16, Option<bool>) {
        let condition_1 = if self.flags & EXCEPTION_STACK_FAULT != 0 {
            self.condition_1
        } else {
            self.condition_1.and(Some(false))
        };
        (
            self.flags & (PRE_COMPUTATION | EXCEPTION_STACK_FAULT),
            condition_1,
        )
    }

    /// An unmasked overflow or underflow of a store to memory leaves the value in its register as
    /// it was, so nothing was inexact and C1 is clear.
    pub(super) fn forget_rounding(&mut self) {
        if self.flags & EXCEPTION_STACK_FAULT == 0 {
            self.flags &= !EXCEPTION_PRECISION;
            self.condition_1 = Some(false);
        }
    }

    pub(super) fn stack_underflow(&mut self) {
        self.flags |= EXCEPTION_INVALID | EXCEPTION_STACK_FAULT;
        self.condition_1 = Some(false);
    }

    /// An instruction that also underflowed (fld of an empty register onto a full stack) reports
    /// the underflow.
    pub(super) fn stack_overflow(&mut self) {
        if self.flags & EXCEPTION_STACK_FAULT == 0 {
            self.condition_1 = Some(true);
        }
        self.flags |= EXCEPTION_INVALID | EXCEPTION_STACK_FAULT;
    }

    fn invalid(&mut self) -> Extended {
        self.flags |= EXCEPTION_INVALID;
        Extended::INDEFINITE
    }

    /// Starts an operation: returns the flags to restore DE from (`forget_denormal`) and raises
    /// a memory operand's pending DE.
    fn begin(&mut self) -> u16 {
        let before = self.flags;
        if core::mem::take(&mut self.memory_denormal) {
            self.flags |= EXCEPTION_DENORMAL;
        }
        before
    }

    /// Drops a denormal-operand flag raised since `before`: a NaN operand, and every invalid
    /// operation, take priority over it (SDM vol. 1, 4.9.2).
    fn forget_denormal(&mut self, before: u16) {
        self.flags = self.flags & !EXCEPTION_DENORMAL | before & EXCEPTION_DENORMAL;
    }
}

#[derive(Clone, Copy, PartialEq, Debug)]
enum Kind {
    Zero,
    Finite,
    Infinity,
    QuietNan,
    SignalingNan,
    Unsupported,
}

/// A decoded operand. A finite value is normalised: bit 63 of `significand` is set and `exponent`
/// is that bit's unbiased exponent, so denormals get exponents below `MIN_EXPONENT`.
#[derive(Clone, Copy)]
struct Unpacked {
    sign: bool,
    kind: Kind,
    exponent: i32,
    significand: u64,
    raw: Extended,
}

impl Unpacked {
    fn is_nan(&self) -> bool {
        matches!(self.kind, Kind::QuietNan | Kind::SignalingNan)
    }

    /// The significand at `WIDE_LEADING_BIT`, as `round` takes it.
    fn wide(&self) -> u128 {
        (self.significand as u128) << WIDEN_SHIFT
    }
}

/// Decodes without raising anything.
fn decode(value: Extended) -> Unpacked {
    let mut unpacked = Unpacked {
        sign: value.sign(),
        kind: Kind::Finite,
        exponent: 0,
        significand: value.significand,
        raw: value,
    };
    unpacked.kind = match value.class() {
        Class::Zero => Kind::Zero,
        Class::Infinity => Kind::Infinity,
        Class::Unsupported => Kind::Unsupported,
        Class::Nan if value.significand & QUIET_BIT != 0 => Kind::QuietNan,
        Class::Nan => Kind::SignalingNan,
        Class::Normal => {
            unpacked.exponent = value.exponent_field() as i32 - EXPONENT_BIAS;
            Kind::Finite
        }
        Class::Denormal => {
            // Exponent field 0 weighs bit 63 as 2^MIN_EXPONENT, like field 1.
            let shift = value.significand.leading_zeros();
            unpacked.significand <<= shift;
            unpacked.exponent = MIN_EXPONENT - shift as i32;
            Kind::Finite
        }
    };
    unpacked
}

/// Decodes an arithmetic operand: a denormal (pseudo-denormals included) raises DE.
fn unpack(env: &mut Env, value: Extended) -> Unpacked {
    if value.class() == Class::Denormal {
        env.flags |= EXCEPTION_DENORMAL;
    }
    decode(value)
}

/// NaN selection for two operands (SDM vol. 1, table 4-7): a QNaN beats an SNaN, otherwise the
/// larger significand wins, and on a tie the positive one. An SNaN raises IE; the result is quiet.
/// An unsupported operand is invalid outright.
fn propagate_nan(env: &mut Env, a: &Unpacked, b: &Unpacked) -> Option<Extended> {
    if a.kind == Kind::Unsupported || b.kind == Kind::Unsupported {
        return Some(env.invalid());
    }
    if !a.is_nan() && !b.is_nan() {
        return None;
    }
    if a.kind == Kind::SignalingNan || b.kind == Kind::SignalingNan {
        env.flags |= EXCEPTION_INVALID;
    }
    let chosen = match (a.kind, b.kind) {
        (Kind::SignalingNan, Kind::QuietNan) => b,
        (Kind::QuietNan, Kind::SignalingNan) => a,
        _ if a.is_nan() && b.is_nan() => match a.significand.cmp(&b.significand) {
            Ordering::Less => b,
            Ordering::Greater => a,
            Ordering::Equal if a.sign => b,
            Ordering::Equal => a,
        },
        _ if a.is_nan() => a,
        _ => b,
    };
    Some(chosen.raw.quieted())
}

/// `propagate_nan` for one operand.
fn propagate_nan_one(env: &mut Env, a: &Unpacked) -> Option<Extended> {
    propagate_nan(env, a, a)
}

/// The exponent range and significand width a result is rounded to. `wraps` is whether an
/// unmasked overflow or underflow delivers a wrapped result (register destinations) rather than
/// nothing (memory, where the caller stores nothing).
#[derive(Clone, Copy)]
struct Range {
    min_exponent: i32,
    max_exponent: i32,
    precision_bits: u32,
    wraps: bool,
}

/// A rounded finite result: `significand` holds `precision_bits` bits, its top bit at
/// `precision_bits - 1` for a normal number. A subnormal one has `exponent == min_exponent - 1`
/// and a top bit lower than that (or exactly that bit when rounding carried it up to the smallest
/// normal number, which the packers turn into exponent `min_exponent`).
enum Rounded {
    Zero,
    Finite { exponent: i32, significand: u64 },
    Subnormal { significand: u64 },
    Infinity,
    MaxFinite,
}

/// Rounds `significand` x 2^(exponent - 126) (bit 126 set, anything below bit 0 already folded
/// into it as a sticky bit) to `range` under the rounding control, raising OE, UE and PE and
/// recording in C1 whether the magnitude went up. Tininess is detected after rounding, as on x86:
/// a value that would round to the smallest normal number with an unbounded exponent is not tiny.
/// Masked, underflow is only reported for an inexact tiny result.
fn round(env: &mut Env, range: Range, sign: bool, exponent: i32, significand: u128) -> Rounded {
    let normal_shift = WIDE_BITS - 1 - range.precision_bits;
    let (kept, remainder, half) = split_significand(significand, normal_shift);
    let rounded_up = rounds_up(env.rounding, sign, kept, remainder, half);
    if exponent < range.min_exponent {
        let carries_to_normal = exponent == range.min_exponent - 1
            && (kept + rounded_up as u128) >> range.precision_bits != 0;
        let tiny = !carries_to_normal;
        if tiny && !env.masked(EXCEPTION_UNDERFLOW) {
            env.flags |= EXCEPTION_UNDERFLOW;
            if range.wraps {
                if exponent + WRAP_BIAS >= range.min_exponent {
                    return round_normal(env, range, sign, exponent + WRAP_BIAS, significand);
                }
                // Past the reach of one wrap (only fscale gets there) the result is zero in every
                // rounding mode (SDM vol. 1, 8.5.5).
                env.flags |= EXCEPTION_PRECISION;
                env.condition_1 = Some(false);
                return Rounded::Zero;
            }
        }
        let shift = normal_shift.saturating_add((range.min_exponent - exponent) as u32);
        let (kept, remainder, half) = split_significand(significand, shift);
        let rounded_up = rounds_up(env.rounding, sign, kept, remainder, half);
        env.condition_1 = Some(rounded_up);
        if remainder != 0 {
            env.flags |= EXCEPTION_PRECISION;
            if tiny {
                env.flags |= EXCEPTION_UNDERFLOW;
            }
        }
        let kept = (kept + rounded_up as u128) as u64;
        return if kept == 0 {
            Rounded::Zero
        } else {
            Rounded::Subnormal { significand: kept }
        };
    }
    round_normal(env, range, sign, exponent, significand)
}

fn round_normal(
    env: &mut Env,
    range: Range,
    sign: bool,
    mut exponent: i32,
    significand: u128,
) -> Rounded {
    let (kept, remainder, half) =
        split_significand(significand, WIDE_BITS - 1 - range.precision_bits);
    let rounded_up = rounds_up(env.rounding, sign, kept, remainder, half);
    env.condition_1 = Some(rounded_up);
    if remainder != 0 {
        env.flags |= EXCEPTION_PRECISION;
    }
    let mut kept = kept + rounded_up as u128;
    if kept >> range.precision_bits != 0 {
        kept >>= 1;
        exponent += 1;
    }
    if exponent > range.max_exponent {
        env.flags |= EXCEPTION_OVERFLOW;
        if range.wraps
            && !env.masked(EXCEPTION_OVERFLOW)
            && exponent - WRAP_BIAS <= range.max_exponent
        {
            exponent -= WRAP_BIAS;
        } else {
            env.flags |= EXCEPTION_PRECISION;
            let to_infinity = match env.rounding {
                // Past the reach of one wrap, infinity in every rounding mode (SDM vol. 1, 8.5.4).
                _ if range.wraps && !env.masked(EXCEPTION_OVERFLOW) => true,
                ROUND_NEAREST_EVEN => true,
                ROUND_DOWN => sign,
                ROUND_UP => !sign,
                _ => false,
            };
            env.condition_1 = Some(to_infinity);
            return if to_infinity {
                Rounded::Infinity
            } else {
                Rounded::MaxFinite
            };
        }
    }
    Rounded::Finite {
        exponent,
        significand: kept as u64,
    }
}

/// Rounds to an extended register at `precision_bits`.
fn round_extended(
    env: &mut Env,
    precision_bits: u32,
    sign: bool,
    exponent: i32,
    significand: u128,
) -> Extended {
    let range = Range {
        min_exponent: MIN_EXPONENT,
        max_exponent: MAX_EXPONENT,
        precision_bits,
        wraps: true,
    };
    let unused_bits = EXTENDED_PRECISION_BITS - precision_bits;
    match round(env, range, sign, exponent, significand) {
        Rounded::Zero => Extended::zero(sign),
        Rounded::Infinity => Extended::infinity(sign),
        Rounded::MaxFinite => Extended::pack(sign, EXPONENT_SPECIAL - 1, u64::MAX << unused_bits),
        Rounded::Finite {
            exponent,
            significand,
        } => Extended::pack(
            sign,
            (exponent + EXPONENT_BIAS) as u16,
            significand << unused_bits,
        ),
        Rounded::Subnormal { significand } => {
            let significand = significand << unused_bits;
            // A carry into bit 63 makes it the smallest normal number, exponent field 1.
            Extended::pack(sign, (significand >> 63) as u16, significand)
        }
    }
}

/// Rounds `value` x 2^(exponent - 126) at the precision FCW.PC selects (the arithmetic
/// instructions and fsqrt).
fn round_controlled(env: &mut Env, sign: bool, exponent: i32, significand: u128) -> Extended {
    let precision_bits = env.precision_bits;
    round_extended(env, precision_bits, sign, exponent, significand)
}

#[derive(Clone, Copy, PartialEq, Debug)]
pub(super) enum Arithmetic {
    Add,
    Subtract,
    Multiply,
    Divide,
}

/// `a op b`, rounded under precision control.
pub(super) fn arithmetic(
    env: &mut Env,
    operation: Arithmetic,
    a: Extended,
    b: Extended,
) -> Extended {
    let before = env.begin();
    if let Some(result) = normal_arithmetic(env, operation, a, b) {
        return result;
    }
    general_arithmetic(env, operation, a, b, before)
}

/// The sums and products long double code is made of: normal (or zero) operands and a normal
/// result, to 64 bits and to nearest. `None`, with nothing raised, leaves the rest to `general_arithmetic`,
/// which gives the same answers here.
#[inline]
pub(super) fn normal_arithmetic(
    env: &mut Env,
    operation: Arithmetic,
    a: Extended,
    b: Extended,
) -> Option<Extended> {
    if env.precision_bits != EXTENDED_PRECISION_BITS || env.rounding != ROUND_NEAREST_EVEN {
        return None;
    }
    if !a.is_normal() || !b.is_normal() {
        return arithmetic_with_a_zero(operation, a, b);
    }
    let (sign, exponent_field, wide) = match operation {
        Arithmetic::Multiply => (
            a.sign() != b.sign(),
            a.exponent_field() as i32 + b.exponent_field() as i32 - EXPONENT_BIAS + 1,
            a.significand as u128 * b.significand as u128,
        ),
        Arithmetic::Add | Arithmetic::Subtract => {
            let b = if operation == Arithmetic::Subtract {
                b.negated()
            } else {
                b
            };
            let magnitude = |x: Extended| (x.exponent_field(), x.significand);
            let (large, small) = if magnitude(b) > magnitude(a) {
                (b, a)
            } else {
                (a, b)
            };
            let widen = |x: Extended| (x.significand as u128) << 63;
            let aligned = shift_right_sticky(
                widen(small),
                (large.exponent_field() - small.exponent_field()) as u32,
            );
            let sum = if a.sign() == b.sign() {
                widen(large) + aligned
            } else {
                widen(large) - aligned
            };
            if sum == 0 {
                return Some(Extended::zero(false));
            }
            (large.sign(), large.exponent_field() as i32 + 1, sum)
        }
        Arithmetic::Divide => return None,
    };
    // Bit 127 weighs 2^exponent_field from here on.
    let shift = wide.leading_zeros();
    let wide = wide << shift;
    let exponent_field = exponent_field - shift as i32;
    let (kept, remainder) = ((wide >> 64) as u64, wide as u64);
    const HALF: u64 = 1 << 63;
    let rounded_up = remainder > HALF || remainder == HALF && kept & 1 != 0;
    let (mut significand, carried) = kept.overflowing_add(rounded_up as u64);
    if carried {
        significand = INTEGER_BIT;
    }
    // Before the carry too: a result that only rounds up to the smallest normal number is rounded
    // where a subnormal one is.
    let rounded_field = exponent_field + carried as i32;
    if exponent_field < 1 || rounded_field >= EXPONENT_SPECIAL as i32 {
        return None;
    }
    env.condition_1 = Some(rounded_up);
    if remainder != 0 {
        env.flags |= EXCEPTION_PRECISION;
    }
    Some(Extended::pack(sign, rounded_field as u16, significand))
}

/// A product with a zero and the sum of a zero and a normal number, which are exact.
fn arithmetic_with_a_zero(operation: Arithmetic, a: Extended, b: Extended) -> Option<Extended> {
    let is_zero = |x: Extended| x.exponent_field() == 0 && x.significand == 0;
    let is_ordinary = |x: Extended| is_zero(x) || x.is_normal();
    if !is_ordinary(a) || !is_ordinary(b) {
        return None;
    }
    match operation {
        Arithmetic::Multiply => Some(Extended::zero(a.sign() != b.sign())),
        // The sign of a zero sum depends on both.
        Arithmetic::Add | Arithmetic::Subtract if is_zero(a) && is_zero(b) => None,
        Arithmetic::Add if is_zero(a) => Some(b),
        Arithmetic::Subtract if is_zero(a) => Some(b.negated()),
        Arithmetic::Add | Arithmetic::Subtract => Some(a),
        Arithmetic::Divide => None,
    }
}

/// `arithmetic` for any operands and control word. `before` is what `Env::begin` returned.
fn general_arithmetic(
    env: &mut Env,
    operation: Arithmetic,
    a: Extended,
    b: Extended,
    before: u16,
) -> Extended {
    let x = unpack(env, a);
    let y = unpack(env, b);
    if let Some(nan) = propagate_nan(env, &x, &y) {
        env.forget_denormal(before);
        return nan;
    }
    let result = match operation {
        Arithmetic::Add => add(env, &x, &y, false),
        Arithmetic::Subtract => add(env, &x, &y, true),
        Arithmetic::Multiply => multiply(env, &x, &y),
        Arithmetic::Divide => divide(env, &x, &y),
    };
    // Divide-by-zero outranks the denormal operand too: a denormal divided by zero is ZE alone,
    // as hardware reports it.
    if env.flags & !before & EXCEPTION_ZERO_DIVIDE != 0 {
        env.forget_denormal(before);
    }
    result
}

fn add(env: &mut Env, a: &Unpacked, b: &Unpacked, subtract: bool) -> Extended {
    let b_sign = b.sign != subtract;
    match (a.kind, b.kind) {
        (Kind::Infinity, Kind::Infinity) if a.sign != b_sign => return env.invalid(),
        (Kind::Infinity, _) => return Extended::infinity(a.sign),
        (_, Kind::Infinity) => return Extended::infinity(b_sign),
        // An exact zero sum is -0 only when both are -0, or for opposite signs rounding down.
        (Kind::Zero, Kind::Zero) => {
            let sign = if a.sign == b_sign {
                a.sign
            } else {
                env.rounding == ROUND_DOWN
            };
            return Extended::zero(sign);
        }
        // x + 0 is still rounded: precision control may shorten x.
        (Kind::Zero, _) => return round_controlled(env, b_sign, b.exponent, b.wide()),
        (_, Kind::Zero) => return round_controlled(env, a.sign, a.exponent, a.wide()),
        _ => {}
    }
    let (mut x, mut y) = (
        (a.sign, a.exponent, a.wide()),
        (b_sign, b.exponent, b.wide()),
    );
    if (y.1, y.2) > (x.1, x.2) {
        core::mem::swap(&mut x, &mut y);
    }
    // Exponents of finite extended values differ by less than 2^15, which fits a u32 shift.
    let aligned = shift_right_sticky(y.2, (x.1 - y.1) as u32);
    if x.0 == y.0 {
        let mut sum = x.2 + aligned;
        let mut exponent = x.1;
        if sum >> (WIDE_BITS - 1) != 0 {
            sum = shift_right_sticky(sum, 1);
            exponent += 1;
        }
        round_controlled(env, x.0, exponent, sum)
    } else {
        let difference = x.2 - aligned;
        if difference == 0 {
            return Extended::zero(env.rounding == ROUND_DOWN);
        }
        let shift = WIDE_LEADING_BIT - leading_bit(difference);
        round_controlled(env, x.0, x.1 - shift as i32, difference << shift)
    }
}

fn multiply(env: &mut Env, a: &Unpacked, b: &Unpacked) -> Extended {
    let sign = a.sign != b.sign;
    match (a.kind, b.kind) {
        (Kind::Infinity, Kind::Zero) | (Kind::Zero, Kind::Infinity) => return env.invalid(),
        (Kind::Infinity, _) | (_, Kind::Infinity) => return Extended::infinity(sign),
        (Kind::Zero, _) | (_, Kind::Zero) => return Extended::zero(sign),
        _ => {}
    }
    // Two significands in [2^63, 2^64) multiply to [2^126, 2^128).
    let product = a.significand as u128 * b.significand as u128;
    let exponent = a.exponent + b.exponent;
    if leading_bit(product) > WIDE_LEADING_BIT {
        round_controlled(env, sign, exponent + 1, shift_right_sticky(product, 1))
    } else {
        round_controlled(env, sign, exponent, product)
    }
}

fn divide(env: &mut Env, a: &Unpacked, b: &Unpacked) -> Extended {
    let sign = a.sign != b.sign;
    match (a.kind, b.kind) {
        (Kind::Infinity, Kind::Infinity) | (Kind::Zero, Kind::Zero) => return env.invalid(),
        (Kind::Infinity, _) => return Extended::infinity(sign),
        (_, Kind::Infinity) | (Kind::Zero, _) => return Extended::zero(sign),
        (_, Kind::Zero) => {
            env.flags |= EXCEPTION_ZERO_DIVIDE;
            return Extended::infinity(sign);
        }
        _ => {}
    }
    // Two steps of 64 quotient bits each: the first gives 64 or 65 bits, the second the rest that
    // round and sticky need. Together the quotient is (a / b) x 2^126.
    let divisor = b.significand as u128;
    let first_numerator = (a.significand as u128) << 64;
    let (first, first_remainder) = (first_numerator / divisor, first_numerator % divisor);
    let second_numerator = first_remainder << 64;
    let (second, second_remainder) = (second_numerator / divisor, second_numerator % divisor);
    let quotient =
        (first << 62) | (second >> 2) | (second & 3 != 0 || second_remainder != 0) as u128;
    let leading = leading_bit(quotient);
    let exponent = a.exponent - b.exponent + leading as i32 - WIDE_LEADING_BIT as i32;
    let normalised = if leading > WIDE_LEADING_BIT {
        shift_right_sticky(quotient, leading - WIDE_LEADING_BIT)
    } else {
        quotient << (WIDE_LEADING_BIT - leading)
    };
    round_controlled(env, sign, exponent, normalised)
}

/// Pairs of radicand bits `square_root` feeds the digit-by-digit root: the 66-bit significand
/// (made even-exponent) then 36 zero pairs, for a 69-bit root that leaves the 64-bit result its
/// round bit and enough below it for the sticky remainder test.
const RADICAND_SIGNIFICAND_PAIRS: u32 = 33;
const RADICAND_EXTRA_PAIRS: u32 = 36;

pub(super) fn square_root(env: &mut Env, value: Extended) -> Extended {
    let before = env.begin();
    let x = unpack(env, value);
    if let Some(nan) = propagate_nan_one(env, &x) {
        env.forget_denormal(before);
        return nan;
    }
    match x.kind {
        Kind::Zero => return value,
        Kind::Infinity if !x.sign => return value,
        _ if x.sign => {
            env.forget_denormal(before);
            return env.invalid();
        }
        _ => {}
    }
    // x = m x 2^(e - 64) with e even and m in [2^64, 2^66), so sqrt(x) = sqrt(m x 2^72) x
    // 2^((e - 136) / 2), and that root has its leading bit at 68.
    let (radicand, even_exponent) = if x.exponent & 1 == 0 {
        ((x.significand as u128) << 1, x.exponent)
    } else {
        ((x.significand as u128) << 2, x.exponent - 1)
    };
    let mut root = 0u128;
    let mut remainder = 0u128;
    for pair in (0..RADICAND_SIGNIFICAND_PAIRS + RADICAND_EXTRA_PAIRS).rev() {
        let bits = if pair >= RADICAND_EXTRA_PAIRS {
            (radicand >> (2 * (pair - RADICAND_EXTRA_PAIRS))) & 3
        } else {
            0
        };
        remainder = (remainder << 2) | bits;
        let trial = (root << 2) | 1;
        root <<= 1;
        if remainder >= trial {
            remainder -= trial;
            root |= 1;
        }
    }
    let leading = leading_bit(root);
    let significand = (root << (WIDE_LEADING_BIT - leading)) | (remainder != 0) as u128;
    let exponent = even_exponent / 2 + leading as i32 - 68;
    round_controlled(env, false, exponent, significand)
}

/// fprem/fprem1's result: the (partial) remainder, and the low three quotient bits unless the
/// step was partial.
pub(super) struct Remainder {
    pub(super) value: Extended,
    pub(super) quotient: u64,
    pub(super) partial: bool,
}

/// fprem (`nearest` false: the quotient is truncated) and fprem1 (rounded to nearest even). The
/// remainder is exact, so neither precision nor rounding control applies.
pub(super) fn remainder(
    env: &mut Env,
    dividend: Extended,
    divisor: Extended,
    nearest: bool,
) -> Remainder {
    let done = |value| Remainder {
        value,
        quotient: 0,
        partial: false,
    };
    let before = env.begin();
    let x = unpack(env, dividend);
    let y = unpack(env, divisor);
    if let Some(nan) = propagate_nan(env, &x, &y) {
        env.forget_denormal(before);
        return done(nan);
    }
    match (x.kind, y.kind) {
        (Kind::Infinity, _) | (_, Kind::Zero) => {
            env.forget_denormal(before);
            return done(env.invalid());
        }
        (Kind::Zero, _) => return done(dividend),
        (_, Kind::Infinity) => return done(unchanged(&x)),
        _ => {}
    }
    let difference = x.exponent - y.exponent;
    if difference >= REMAINDER_STEP_LIMIT {
        let step = PARTIAL_REMAINDER_BASE + difference % PARTIAL_REMAINDER_BASE;
        // Reduce x by y x 2^(difference - step) with a truncated quotient of `step` bits.
        let scaled = (x.significand as u128) << step;
        let left = scaled % y.significand as u128;
        return Remainder {
            value: exact_remainder(env, x.sign, x.exponent - step, left),
            quotient: 0,
            partial: true,
        };
    }
    if difference < -1 || (difference < 0 && !nearest) {
        // |x| < |y| / 2 (or < |y| when truncating): the quotient is 0 and x is the remainder.
        return done(exact_remainder(
            env,
            x.sign,
            x.exponent,
            x.significand as u128,
        ));
    }
    // Both significands in units of the smaller exponent's last bit. The difference is below 64,
    // so neither shift reaches bit 128.
    let base = x.exponent.min(y.exponent);
    let numerator = (x.significand as u128) << (x.exponent - base);
    let denominator = (y.significand as u128) << (y.exponent - base);
    let mut quotient = numerator / denominator;
    let mut left = numerator % denominator;
    let mut sign = x.sign;
    if nearest && (2 * left > denominator || (2 * left == denominator && quotient & 1 == 1)) {
        quotient += 1;
        left = denominator - left;
        sign = !sign;
    }
    if left == 0 {
        sign = x.sign;
    }
    Remainder {
        value: exact_remainder(env, sign, base, left),
        quotient: quotient as u64,
        partial: false,
    }
}

/// What fprem by an infinity and fscale by zero make of a finite value: a denormal is not an
/// underflow even with that unmasked, unlike in every other case where it is the result.
fn unchanged(x: &Unpacked) -> Extended {
    let mut masked = Env::new(EXCEPTION_FLAGS);
    exact_remainder(&mut masked, x.sign, x.exponent, x.significand as u128)
}

/// `left` x 2^(exponent - 63), which is exact in extended precision (possibly as a denormal, which
/// is an underflow when that is unmasked). A pseudo-denormal comes out as the normal number it is.
fn exact_remainder(env: &mut Env, sign: bool, exponent: i32, left: u128) -> Extended {
    if left == 0 {
        return Extended::zero(sign);
    }
    let leading = leading_bit(left);
    round_extended(
        env,
        EXTENDED_PRECISION_BITS,
        sign,
        exponent - 63 + leading as i32,
        left << (WIDE_LEADING_BIT - leading),
    )
}

/// fscale: `value` x 2^trunc(`scale`), rounded only for overflow and underflow.
pub(super) fn scale(env: &mut Env, value: Extended, scale: Extended) -> Extended {
    let before = env.begin();
    let x = unpack(env, value);
    let s = unpack(env, scale);
    if let Some(nan) = propagate_nan(env, &x, &s) {
        env.forget_denormal(before);
        return nan;
    }
    match (x.kind, s.kind) {
        (Kind::Zero, Kind::Infinity) if !s.sign => return env.invalid(),
        (Kind::Infinity, Kind::Infinity) if s.sign => return env.invalid(),
        (Kind::Zero | Kind::Infinity, _) => return value,
        (_, Kind::Infinity) if s.sign => return Extended::zero(x.sign),
        (_, Kind::Infinity) => return Extended::infinity(x.sign),
        (_, Kind::Zero) => return unchanged(&x),
        _ => {}
    }
    let count = match s.exponent {
        ..0 => 0,
        17.. => SCALE_LIMIT,
        exponent => ((s.significand >> (63 - exponent)) as i64).min(SCALE_LIMIT),
    };
    let count = if s.sign { -count } else { count };
    round_extended(
        env,
        EXTENDED_PRECISION_BITS,
        x.sign,
        x.exponent + count as i32,
        x.wide(),
    )
}

/// The integer nearest `x` under `rounding` (a finite, normalised operand), as a magnitude, and
/// whether any fraction was dropped. `None` when the magnitude is 2^64 or more.
fn integer_magnitude(rounding: u32, x: &Unpacked) -> (Option<u64>, bool, bool) {
    if x.exponent >= 64 {
        return (None, false, false);
    }
    // Fraction bits below the binary point, counted from WIDE_LEADING_BIT.
    let shift = (WIDE_LEADING_BIT as i32 - x.exponent) as u32;
    let (kept, remainder, half) = split_significand(x.wide(), shift);
    let up = rounds_up(rounding, x.sign, kept, remainder, half);
    let magnitude = kept + up as u128;
    let fits = magnitude >> 64 == 0;
    (fits.then_some(magnitude as u64), remainder != 0, up)
}

/// frndint: `value` rounded to an integer under the rounding control, at full precision.
pub(super) fn round_to_integral(env: &mut Env, value: Extended) -> Extended {
    let before = env.begin();
    let x = unpack(env, value);
    if let Some(nan) = propagate_nan_one(env, &x) {
        env.forget_denormal(before);
        return nan;
    }
    if x.kind != Kind::Finite || x.exponent >= 63 {
        return value;
    }
    let (magnitude, inexact, up) = integer_magnitude(env.rounding, &x);
    // Below 2^63 rounding gives at most 2^63, which always fits.
    let magnitude = magnitude.unwrap_or(0);
    if inexact {
        env.flags |= EXCEPTION_PRECISION;
        env.condition_1 = Some(up);
    }
    if magnitude == 0 {
        Extended::zero(x.sign)
    } else {
        Extended::exact(x.sign, 63, magnitude)
    }
}

/// fist/fistp/fisttp: `value` rounded under `rounding` to a signed integer of `bits` bits. `None`
/// is invalid (NaN, infinity, unsupported or out of range): the caller stores the integer
/// indefinite. A denormal source raises no DE here.
pub(super) fn to_integer(env: &mut Env, value: Extended, bits: u32, rounding: u32) -> Option<i64> {
    let x = decode(value);
    match x.kind {
        Kind::Zero => return Some(0),
        Kind::Finite => {}
        _ => {
            env.invalid();
            return None;
        }
    }
    let (magnitude, inexact, up) = integer_magnitude(rounding, &x);
    let limit = 1u64 << (bits - 1);
    let in_range = magnitude.filter(|&m| if x.sign { m <= limit } else { m < limit });
    let Some(magnitude) = in_range else {
        env.invalid();
        return None;
    };
    if inexact {
        env.flags |= EXCEPTION_PRECISION;
        env.condition_1 = Some(up);
    }
    Some(if x.sign {
        (magnitude as i64).wrapping_neg()
    } else {
        magnitude as i64
    })
}

/// fbstp: `value` rounded under the rounding control to an integer below `limit` in magnitude,
/// as (sign, magnitude). `None` is invalid.
pub(super) fn to_decimal_integer(
    env: &mut Env,
    value: Extended,
    limit: u64,
) -> Option<(bool, u64)> {
    let x = decode(value);
    match x.kind {
        Kind::Zero => return Some((x.sign, 0)),
        Kind::Finite => {}
        _ => {
            env.invalid();
            return None;
        }
    }
    let (magnitude, inexact, up) = integer_magnitude(env.rounding, &x);
    let Some(magnitude) = magnitude.filter(|&m| m < limit) else {
        env.invalid();
        return None;
    };
    if inexact {
        env.flags |= EXCEPTION_PRECISION;
        env.condition_1 = Some(up);
    }
    Some((x.sign, magnitude))
}

/// fxtract: the unbiased exponent as a value, and the significand with the source's sign scaled
/// into [1, 2). Zero gives -infinity and the zero with ZE; infinity gives +infinity and itself.
pub(super) fn extract(env: &mut Env, value: Extended) -> (Extended, Extended) {
    let before = env.begin();
    let x = unpack(env, value);
    if let Some(nan) = propagate_nan_one(env, &x) {
        env.forget_denormal(before);
        return (nan, nan);
    }
    match x.kind {
        Kind::Zero => {
            env.flags |= EXCEPTION_ZERO_DIVIDE;
            (Extended::infinity(true), value)
        }
        Kind::Infinity => (Extended::infinity(false), value),
        _ => (
            Extended::from_integer(x.exponent as i64),
            Extended::pack(x.sign, EXPONENT_BIAS as u16, x.significand),
        ),
    }
}

/// fcom/fucom and friends. `quiet` (the fucom forms) raises IE only for an SNaN or unsupported
/// operand; the others raise it for any NaN. `None` is unordered.
pub(super) fn compare(env: &mut Env, a: Extended, b: Extended, quiet: bool) -> Option<Ordering> {
    let before = env.begin();
    let x = unpack(env, a);
    let y = unpack(env, b);
    let unsupported = x.kind == Kind::Unsupported || y.kind == Kind::Unsupported;
    if unsupported || x.is_nan() || y.is_nan() {
        env.forget_denormal(before);
        let signaling = x.kind == Kind::SignalingNan || y.kind == Kind::SignalingNan;
        if unsupported || signaling || !quiet {
            env.flags |= EXCEPTION_INVALID;
        }
        return None;
    }
    Some(order(&x, &y))
}

/// Orders two non-NaN operands numerically; zeros of either sign are equal.
fn order(a: &Unpacked, b: &Unpacked) -> Ordering {
    let negative = |v: &Unpacked| v.sign && v.kind != Kind::Zero;
    let magnitude = |v: &Unpacked| match v.kind {
        Kind::Zero => (0, 0, 0),
        Kind::Infinity => (2, 0, 0),
        _ => (1, v.exponent, v.significand),
    };
    match (negative(a), negative(b)) {
        (true, false) => Ordering::Less,
        (false, true) => Ordering::Greater,
        (true, true) => magnitude(b).cmp(&magnitude(a)),
        (false, false) => magnitude(a).cmp(&magnitude(b)),
    }
}

/// An IEEE binary interchange format memory operands come in.
#[derive(Clone, Copy)]
pub(super) struct Format {
    exponent_bits: u32,
    fraction_bits: u32,
}

pub(super) const SINGLE: Format = Format {
    exponent_bits: 8,
    fraction_bits: 23,
};
pub(super) const DOUBLE: Format = Format {
    exponent_bits: 11,
    fraction_bits: 52,
};

impl Format {
    fn exponent_mask(self) -> u64 {
        (1 << self.exponent_bits) - 1
    }
    fn fraction_mask(self) -> u64 {
        (1 << self.fraction_bits) - 1
    }
    fn bias(self) -> i32 {
        (1 << (self.exponent_bits - 1)) - 1
    }
    fn sign_bit(self) -> u64 {
        1 << (self.exponent_bits + self.fraction_bits)
    }
    fn signed(self, sign: bool, bits: u64) -> u64 {
        bits | if sign { self.sign_bit() } else { 0 }
    }
    fn infinity(self, sign: bool) -> u64 {
        self.signed(sign, self.exponent_mask() << self.fraction_bits)
    }
    /// The QNaN indefinite of the format: negative, quiet, empty payload.
    fn indefinite(self) -> u64 {
        self.infinity(true) | 1 << (self.fraction_bits - 1)
    }
    /// Shift from the format's fraction to the top of a 63-bit extended fraction.
    fn fraction_to_extended(self) -> u32 {
        63 - self.fraction_bits
    }
}

/// A memory operand as an extended value, exactly. A denormal raises DE when the operation using
/// it starts; an SNaN stays signaling (so NaN selection in an arithmetic instruction still sees it
/// as one).
pub(super) fn from_format(env: &mut Env, format: Format, bits: u64) -> Extended {
    let sign = bits & format.sign_bit() != 0;
    let exponent_field = (bits >> format.fraction_bits) & format.exponent_mask();
    let fraction = bits & format.fraction_mask();
    if exponent_field == format.exponent_mask() {
        return Extended::pack(
            sign,
            EXPONENT_SPECIAL,
            INTEGER_BIT | fraction << format.fraction_to_extended(),
        );
    }
    if exponent_field == 0 {
        if fraction == 0 {
            return Extended::zero(sign);
        }
        env.memory_denormal = true;
        return Extended::exact(
            sign,
            1 - format.bias() - format.fraction_bits as i32 + 63,
            fraction,
        );
    }
    Extended::pack(
        sign,
        (exponent_field as i32 - format.bias() + EXPONENT_BIAS) as u16,
        INTEGER_BIT | fraction << format.fraction_to_extended(),
    )
}

/// fld m32/m64: `from_format`, then an SNaN raises IE and is quieted.
pub(super) fn load_format(env: &mut Env, format: Format, bits: u64) -> Extended {
    let value = from_format(env, format, bits);
    env.begin();
    if value.class() == Class::Nan && value.significand & QUIET_BIT == 0 {
        env.flags |= EXCEPTION_INVALID;
        return value.quieted();
    }
    value
}

/// fst m32/m64: `value` rounded to `format` under the rounding control (precision control does
/// not apply). A NaN keeps the top of its payload; a denormal source raises no DE.
pub(super) fn to_format(env: &mut Env, format: Format, value: Extended) -> u64 {
    if let Some(bits) = normal_to_format(env, format, value) {
        return bits;
    }
    general_to_format(env, format, value)
}

/// `to_format` to nearest for a value well inside the format's normal range; `None`, with nothing
/// raised, for the rest.
#[inline]
fn normal_to_format(env: &mut Env, format: Format, value: Extended) -> Option<u64> {
    let exponent = value.exponent_field() as i32 - EXPONENT_BIAS + format.bias();
    // One short of the largest exponent, so that rounding up cannot overflow.
    if env.rounding != ROUND_NEAREST_EVEN
        || !value.is_normal()
        || !(1..format.exponent_mask() as i32 - 1).contains(&exponent)
    {
        return None;
    }
    let dropped_bits = format.fraction_to_extended();
    let kept = value.significand >> dropped_bits;
    let remainder = value.significand & ((1 << dropped_bits) - 1);
    let half = 1 << (dropped_bits - 1);
    let rounded_up = remainder > half || remainder == half && kept & 1 != 0;
    env.condition_1 = Some(rounded_up);
    if remainder != 0 {
        env.flags |= EXCEPTION_PRECISION;
    }
    // A carry out of the fraction moves on to the exponent.
    let magnitude = ((exponent as u64) << format.fraction_bits | kept & format.fraction_mask())
        + rounded_up as u64;
    Some(format.signed(value.sign(), magnitude))
}

fn general_to_format(env: &mut Env, format: Format, value: Extended) -> u64 {
    let x = decode(value);
    match x.kind {
        Kind::Unsupported => {
            env.invalid();
            return format.indefinite();
        }
        Kind::SignalingNan | Kind::QuietNan => {
            if x.kind == Kind::SignalingNan {
                env.flags |= EXCEPTION_INVALID;
            }
            let fraction = (value.significand | QUIET_BIT) & !INTEGER_BIT;
            return format.infinity(x.sign) | fraction >> format.fraction_to_extended();
        }
        Kind::Infinity => return format.infinity(x.sign),
        Kind::Zero => return format.signed(x.sign, 0),
        Kind::Finite => {}
    }
    let range = Range {
        min_exponent: 1 - format.bias(),
        max_exponent: format.bias(),
        precision_bits: format.fraction_bits + 1,
        wraps: false,
    };
    let bits = match round(env, range, x.sign, x.exponent, x.wide()) {
        Rounded::Zero => 0,
        Rounded::Infinity => format.infinity(false),
        Rounded::MaxFinite => {
            (format.exponent_mask() - 1) << format.fraction_bits | format.fraction_mask()
        }
        Rounded::Finite {
            exponent,
            significand,
        } => {
            ((exponent + format.bias()) as u64) << format.fraction_bits
                | significand & format.fraction_mask()
        }
        // A carry into the implicit bit position is exponent field 1: the same bits.
        Rounded::Subnormal { significand } => significand,
    };
    format.signed(x.sign, bits)
}

/// What fst m32/m64 stores for an empty ST(0) with invalid masked.
pub(super) fn format_indefinite(format: Format) -> u64 {
    format.indefinite()
}

/// A constant (fldpi and friends) rounded to 64 bits under the rounding control: `significand`
/// holds the leading 128 bits with the leading one at bit 127, `exponent` is that bit's. None of
/// them is exact, and the instructions raise no PE and leave C1 clear.
pub(super) fn constant(rounding: u32, exponent: i32, significand: u128) -> Extended {
    let mut scratch = Env::new(EXCEPTION_FLAGS);
    scratch.rounding = rounding;
    // Fold bit 0 into a sticky bit after halving, so the value sits at WIDE_LEADING_BIT.
    round_extended(
        &mut scratch,
        EXTENDED_PRECISION_BITS,
        false,
        exponent,
        shift_right_sticky(significand, 1),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    const ALL_MASKED: u16 = 0x037f;

    fn ext(value: f64) -> Extended {
        let mut env = Env::new(ALL_MASKED);
        from_format(&mut env, DOUBLE, value.to_bits())
    }

    fn back(value: Extended) -> f64 {
        let mut env = Env::new(ALL_MASKED);
        f64::from_bits(to_format(&mut env, DOUBLE, value))
    }

    fn raw(sign_exponent: u16, significand: u64) -> Extended {
        Extended {
            sign_exponent,
            significand,
        }
    }

    /// Every shortcut against the general path, on operands whose exponents and significands sit
    /// near each other, near rounding ties and near the ends of the range.
    #[test]
    fn the_paths_for_normal_numbers_match_the_general_ones() {
        const ROUNDS: usize = 200_000;
        const EXPONENTS: [u16; 8] = [1, 2, 0x3bff, 0x3c02, 0x3ffe, 0x3fff, 0x43fd, 0x7ffd];
        let mut state = 0x9e37_79b9_7f4a_7c15u64;
        let mut random = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        let mut operand = |near: u16| {
            let exponent = (near + (random() % 70) as u16).min(EXPONENT_SPECIAL);
            let sign = (random() as u16) & SIGN_BIT;
            let low = random();
            let significand = match random() % 6 {
                0 => INTEGER_BIT,
                1 => u64::MAX,
                2 => INTEGER_BIT | 1 << (low % 63),
                3 => INTEGER_BIT | 1 << (low % 63) | 1 << (low >> 8 & 31),
                4 => u64::MAX << (low % 63),
                _ => INTEGER_BIT | low,
            };
            match random() % 16 {
                0 => raw(sign, 0),
                _ => raw(exponent | sign, significand),
            }
        };
        let observed = |env: &Env, value: u64| (value, env.flags, env.condition_1);
        let mut shortcuts = [0usize; 5];
        for round in 0..ROUNDS {
            let near = EXPONENTS[round % EXPONENTS.len()];
            let (a, b) = (operand(near), operand(near));
            let operations = [Arithmetic::Add, Arithmetic::Subtract, Arithmetic::Multiply];
            for (index, operation) in operations.into_iter().enumerate() {
                let mut fast = Env::new(ALL_MASKED);
                let Some(result) = normal_arithmetic(&mut fast, operation, a, b) else {
                    assert_eq!((fast.flags, fast.condition_1), (0, Some(false)));
                    continue;
                };
                shortcuts[index] += 1;
                let mut general = Env::new(ALL_MASKED);
                let expected = general_arithmetic(&mut general, operation, a, b, 0);
                assert_eq!(result, expected, "{a:?} {operation:?} {b:?}");
                assert_eq!(
                    observed(&fast, 0),
                    observed(&general, 0),
                    "{a:?} {operation:?} {b:?}"
                );
            }
            for (index, format) in [SINGLE, DOUBLE].into_iter().enumerate() {
                let mut fast = Env::new(ALL_MASKED);
                let Some(bits) = normal_to_format(&mut fast, format, a) else {
                    assert_eq!((fast.flags, fast.condition_1), (0, Some(false)));
                    continue;
                };
                shortcuts[3 + index] += 1;
                let mut general = Env::new(ALL_MASKED);
                let expected = general_to_format(&mut general, format, a);
                assert_eq!(observed(&fast, bits), observed(&general, expected), "{a:?}");
            }
        }
        assert!(
            shortcuts.iter().all(|&count| count > ROUNDS / 20),
            "{shortcuts:?}"
        );
    }

    #[test]
    fn doubles_round_trip_exactly() {
        for value in [
            1.0,
            -2.5,
            1e300,
            -1e-300,
            4.9e-324,
            f64::MAX,
            f64::MIN_POSITIVE,
            0.1,
        ] {
            assert_eq!(back(ext(value)), value);
        }
        assert!(back(ext(-0.0)).is_sign_negative());
    }

    // The unmasked-underflow wrap adds 24576 once; a value so tiny that the wrapped exponent is
    // still out of range (only fscale gets there) takes the masked response instead, as an
    // overflow too large to wrap does, rather than packing a negative biased exponent whose
    // top bit lands in the sign.
    #[test]
    fn an_underflow_too_deep_to_wrap_is_zero_in_every_rounding_mode() {
        let rounds_up = (ROUND_UP as u16) << ROUNDING_CONTROL_SHIFT;
        let mut env = Env::new(ALL_MASKED & !EXCEPTION_UNDERFLOW | rounds_up);
        let tiny = scale(&mut env, ext(1.0), ext(-100_000.0));
        assert_eq!(tiny, raw(0, 0));
        assert_eq!(
            env.flags & (EXCEPTION_UNDERFLOW | EXCEPTION_PRECISION),
            EXCEPTION_UNDERFLOW | EXCEPTION_PRECISION
        );
    }

    #[test]
    fn one_third_keeps_sixty_four_bits_at_extended_precision() {
        let mut env = Env::new(ALL_MASKED);
        let third = arithmetic(&mut env, Arithmetic::Divide, ext(1.0), ext(3.0));
        assert_eq!(third, raw(0x3ffd, 0xaaaa_aaaa_aaaa_aaab));
        assert_eq!(env.flags, EXCEPTION_PRECISION);
        assert_eq!(env.condition_1, Some(true));
    }

    #[test]
    fn precision_control_rounds_the_significand_only() {
        // PC = single: 1/3 keeps 24 bits but the extended exponent range.
        let mut env = Env::new(ALL_MASKED & !0x300);
        let third = arithmetic(&mut env, Arithmetic::Divide, ext(1.0), ext(3.0));
        assert_eq!(third, raw(0x3ffd, 0xaaaa_ab00_0000_0000));
        let mut env = Env::new(ALL_MASKED & !0x300);
        let tiny = arithmetic(&mut env, Arithmetic::Multiply, ext(1e-300), ext(1e-300));
        assert_eq!(
            tiny.class(),
            Class::Normal,
            "far below f64's range, still normal"
        );
    }

    #[test]
    fn rounding_control_directs_inexact_results() {
        let third = |rounding: u16| {
            let mut env = Env::new(ALL_MASKED | rounding << 10);
            arithmetic(&mut env, Arithmetic::Divide, ext(-1.0), ext(3.0))
        };
        assert_eq!(third(0).significand, 0xaaaa_aaaa_aaaa_aaab);
        assert_eq!(
            third(1).significand,
            0xaaaa_aaaa_aaaa_aaab,
            "down is away from zero"
        );
        assert_eq!(third(2).significand, 0xaaaa_aaaa_aaaa_aaaa);
        assert_eq!(third(3).significand, 0xaaaa_aaaa_aaaa_aaaa);
    }

    #[test]
    fn square_root_is_correctly_rounded() {
        let mut env = Env::new(ALL_MASKED);
        // sqrt(2) = 1.6a09e667f3bcc908b2fb1366ea957d3e...
        assert_eq!(
            square_root(&mut env, ext(2.0)),
            raw(0x3fff, 0xb504_f333_f9de_6484)
        );
        let mut env = Env::new(ALL_MASKED);
        assert_eq!(square_root(&mut env, ext(16.0)), ext(4.0));
        assert_eq!(env.flags, 0);
        let mut env = Env::new(ALL_MASKED);
        assert_eq!(square_root(&mut env, ext(-1.0)), Extended::INDEFINITE);
        assert_eq!(env.flags, EXCEPTION_INVALID);
    }

    #[test]
    fn overflow_and_underflow_follow_the_masks() {
        let huge = raw(0x7ffe, u64::MAX);
        let mut env = Env::new(ALL_MASKED);
        let sum = arithmetic(&mut env, Arithmetic::Add, huge, huge);
        assert_eq!(sum, Extended::infinity(false));
        assert_eq!(env.flags, EXCEPTION_OVERFLOW | EXCEPTION_PRECISION);
        // Unmasked: the exponent wraps by 24576.
        let mut env = Env::new(ALL_MASKED & !EXCEPTION_OVERFLOW);
        let sum = arithmetic(&mut env, Arithmetic::Add, huge, huge);
        assert_eq!(sum, raw(0x7fff - WRAP_BIAS as u16, u64::MAX));
        assert_eq!(env.flags, EXCEPTION_OVERFLOW);
        // Masked underflow to a denormal: UE only with PE.
        let smallest = raw(0x0001, INTEGER_BIT);
        let mut env = Env::new(ALL_MASKED);
        let half = arithmetic(&mut env, Arithmetic::Divide, smallest, ext(2.0));
        assert_eq!(half, raw(0, 1 << 62));
        assert_eq!(env.flags, 0, "exact tiny result: no underflow while masked");
        let mut env = Env::new(ALL_MASKED);
        let third = arithmetic(&mut env, Arithmetic::Divide, smallest, ext(3.0));
        assert_eq!(third.exponent_field(), 0);
        assert_eq!(env.flags, EXCEPTION_UNDERFLOW | EXCEPTION_PRECISION);
    }

    #[test]
    fn nan_selection_prefers_quiet_then_larger_significand() {
        let quiet_small = raw(0x7fff, 0xc000_0000_0000_0001);
        let quiet_large = raw(0xffff, 0xc000_0000_0000_0002);
        let signaling = raw(0x7fff, 0x8000_0000_0000_0005);
        let mut env = Env::new(ALL_MASKED);
        let r = arithmetic(&mut env, Arithmetic::Add, quiet_small, quiet_large);
        assert_eq!(r, quiet_large);
        assert_eq!(env.flags, 0);
        let mut env = Env::new(ALL_MASKED);
        let r = arithmetic(&mut env, Arithmetic::Add, signaling, quiet_small);
        assert_eq!(r, quiet_small);
        assert_eq!(env.flags, EXCEPTION_INVALID);
        let mut env = Env::new(ALL_MASKED);
        let r = arithmetic(&mut env, Arithmetic::Multiply, ext(2.0), signaling);
        assert_eq!(r, signaling.quieted());
    }

    #[test]
    fn denormal_operands_raise_de_unless_a_nan_is_present() {
        let denormal = raw(0, 1);
        let mut env = Env::new(ALL_MASKED);
        arithmetic(&mut env, Arithmetic::Add, denormal, ext(1.0));
        assert_eq!(env.flags & EXCEPTION_DENORMAL, EXCEPTION_DENORMAL);
        let mut env = Env::new(ALL_MASKED);
        arithmetic(
            &mut env,
            Arithmetic::Add,
            denormal,
            raw(0x7fff, 0xc000_0000_0000_0000),
        );
        assert_eq!(env.flags, 0);
    }

    #[test]
    fn unsupported_formats_are_invalid() {
        let unnormal = raw(0x3fff, 0x4000_0000_0000_0000);
        let mut env = Env::new(ALL_MASKED);
        assert_eq!(
            arithmetic(&mut env, Arithmetic::Add, unnormal, ext(1.0)),
            Extended::INDEFINITE
        );
        assert_eq!(env.flags, EXCEPTION_INVALID);
    }

    #[test]
    fn remainder_gives_quotient_bits_and_partial_steps() {
        let mut env = Env::new(ALL_MASKED);
        let r = remainder(&mut env, ext(17.0), ext(5.0), false);
        assert_eq!((back(r.value), r.quotient & 7, r.partial), (2.0, 3, false));
        let r = remainder(&mut env, ext(17.0), ext(5.0), true);
        assert_eq!((back(r.value), r.quotient & 7), (2.0, 3));
        let r = remainder(&mut env, ext(18.0), ext(5.0), true);
        assert_eq!((back(r.value), r.quotient & 7), (-2.0, 4));
        let r = remainder(&mut env, ext(-7.0), ext(2.0), true);
        assert_eq!(
            (back(r.value), r.quotient & 7),
            (1.0, 4),
            "ties go to the even quotient"
        );
        let r = remainder(&mut env, ext(1e300), ext(3.0), false);
        assert!(r.partial);
        assert_eq!(env.flags, 0);
    }

    #[test]
    fn scale_handles_large_counts() {
        let mut env = Env::new(ALL_MASKED);
        assert_eq!(back(scale(&mut env, ext(3.0), ext(4.75))), 48.0);
        assert_eq!(back(scale(&mut env, ext(3.0), ext(-1.5))), 1.5);
        assert_eq!(
            scale(&mut env, ext(3.0), ext(1e10)),
            Extended::infinity(false)
        );
        assert_eq!(env.flags, EXCEPTION_OVERFLOW | EXCEPTION_PRECISION);
        let mut env = Env::new(ALL_MASKED);
        assert_eq!(
            scale(&mut env, ext(0.0), ext(f64::INFINITY)),
            Extended::INDEFINITE
        );
    }

    #[test]
    fn integer_conversions_round_and_range_check() {
        let mut env = Env::new(ALL_MASKED);
        assert_eq!(
            to_integer(&mut env, ext(2.5), 16, ROUND_NEAREST_EVEN),
            Some(2)
        );
        assert_eq!(env.flags, EXCEPTION_PRECISION);
        assert_eq!(to_integer(&mut env, ext(-2.5), 16, ROUND_DOWN), Some(-3));
        assert_eq!(
            to_integer(&mut env, ext(-32768.0), 16, ROUND_NEAREST_EVEN),
            Some(-32768)
        );
        let mut env = Env::new(ALL_MASKED);
        assert_eq!(
            to_integer(&mut env, ext(32768.0), 16, ROUND_NEAREST_EVEN),
            None
        );
        assert_eq!(env.flags, EXCEPTION_INVALID);
        let mut env = Env::new(ALL_MASKED);
        assert_eq!(round_to_integral(&mut env, ext(-0.4)), ext(-0.0));
        assert_eq!(env.flags, EXCEPTION_PRECISION);
        assert_eq!(Extended::from_integer(i64::MIN), raw(0xc03e, INTEGER_BIT));
    }

    #[test]
    fn stores_round_to_the_memory_format() {
        let mut env = Env::new(ALL_MASKED);
        let third = arithmetic(&mut env, Arithmetic::Divide, ext(1.0), ext(3.0));
        let mut env = Env::new(ALL_MASKED);
        assert_eq!(
            f32::from_bits(to_format(&mut env, SINGLE, third) as u32),
            1.0 / 3.0
        );
        assert_eq!(env.flags, EXCEPTION_PRECISION);
        let mut env = Env::new(ALL_MASKED);
        let big = to_format(&mut env, SINGLE, ext(1e300));
        assert_eq!(f32::from_bits(big as u32), f32::INFINITY);
        assert_eq!(env.flags, EXCEPTION_OVERFLOW | EXCEPTION_PRECISION);
        let mut env = Env::new(ALL_MASKED);
        assert_eq!(
            f32::from_bits(to_format(&mut env, SINGLE, ext(1e-40)) as u32),
            1e-40
        );
        assert_eq!(env.flags, EXCEPTION_UNDERFLOW | EXCEPTION_PRECISION);
    }

    #[test]
    fn constants_round_under_rounding_control() {
        const PI: u128 = 0xc90f_daa2_2168_c234_c4c6_628b_80dc_1cd1;
        assert_eq!(
            constant(ROUND_NEAREST_EVEN, 1, PI),
            raw(0x4000, 0xc90f_daa2_2168_c235)
        );
        assert_eq!(
            constant(ROUND_DOWN, 1, PI),
            raw(0x4000, 0xc90f_daa2_2168_c234)
        );
    }
}
