//! The instructions whose results the manuals bound rather than define: rcpps, rsqrtps, vrcp14,
//! vrsqrt14 and the x87 transcendentals. `hack/hwcorpus/approx.py` recorded inputs and one
//! processor's answers and describes the file. What both vendors define exactly (special values,
//! range, stack effects, exceptions) is compared exactly, the rest by its documented error, and
//! what they define nothing about not at all.

use super::{CR4_OSFXSR, CR4_OSXMMEXCPT, CR4_OSXSAVE, Reader, XCR0_SUPPORTED};
use crate::testkit::{HLT, Harness, RBX, RCX, RDI, RSI, SCRATCH, Stop};

static DATA: &[u8] = include_bytes!("data/approx.bin");

/// `Group::flags`: the manuals define the function at these operands.
const IN_RANGE: u8 = 1;
const C1: u16 = 1 << 9;
const C2: u16 = 1 << 10;
/// TOP, C2, the exceptions, the stack fault and their summaries. C0 and C3 are undefined after the
/// transcendentals.
const FSW_COMPARED: u16 = 0b1011_1000_1111_1111 | C2;
const UNDERFLOW: u16 = 1 << 4;
const PRECISION: u16 = 1 << 5;
const ROUNDING_CONTROL: u16 = 3 << 10;

const OPERANDS: u64 = SCRATCH;
const RESULTS: u64 = SCRATCH + 0x4_0000;
const CONTROL: u64 = SCRATCH + 0xf_0000;
const OPERAND_STRIDE: usize = 32;
const RESULT_STRIDE: usize = 128;
/// Where fnsave leaves FSW and ST(0).
const IMAGE_FSW: usize = 4;
const IMAGE_ST0: usize = 28;
const EXTENDED_BYTES: usize = 10;

struct Group {
    name: &'static str,
    flags: u8,
    fcw: u16,
    count: usize,
}

/// Calls `visit` for each group the test is about; `visit` reads its records.
fn for_each_group(names: &[&str], mut visit: impl FnMut(&Group, &mut Reader)) {
    let mut reader = Reader { bytes: DATA, at: 0 };
    assert_eq!(reader.take(4), b"HWA1");
    for _ in 0..reader.u32() {
        let name_length = reader.u8() as usize;
        let group = Group {
            name: reader.str(name_length),
            flags: reader.u8(),
            fcw: reader.u16(),
            count: reader.u32() as usize,
        };
        if names.contains(&group.name) {
            visit(&group, &mut reader);
        } else {
            let record = match transcendental(group.name) {
                Some(shape) => shape.record_bytes(),
                None => 2 * reciprocal(group.name).size,
            };
            reader.take(record * group.count);
        }
    }
    assert_eq!(reader.at, DATA.len());
}

/// The interpreter, and the JIT where the host has one.
fn engines(code: &[u8], mut check: impl FnMut(&mut Harness, &str)) {
    let harness = || {
        let mut h = Harness::new(code);
        h.cpu.cr4 |= CR4_OSFXSR | CR4_OSXMMEXCPT | CR4_OSXSAVE;
        h.cpu.xcr0 = XCR0_SUPPORTED;
        h
    };
    check(&mut harness(), "interpreter");
    let mut jitted = harness();
    if jitted.enable_jit() {
        check(&mut jitted, "JIT");
    }
}

struct Transcendental {
    opcode: u8,
    operands: usize,
    results: usize,
}

impl Transcendental {
    fn record_bytes(&self) -> usize {
        (self.operands + self.results) * EXTENDED_BYTES + 2
    }
}

fn transcendental(name: &str) -> Option<Transcendental> {
    let (opcode, operands, results) = match name {
        "f2xm1" => (0xf0, 1, 1),
        "fyl2x" => (0xf1, 2, 1),
        "fptan" => (0xf2, 1, 2),
        "fpatan" => (0xf3, 2, 1),
        "fyl2xp1" => (0xf9, 2, 1),
        "fsincos" => (0xfb, 1, 2),
        "fsin" => (0xfe, 1, 1),
        "fcos" => (0xff, 1, 1),
        _ => return None,
    };
    Some(Transcendental {
        opcode,
        operands,
        results,
    })
}

fn extended(bytes: &[u8]) -> u128 {
    let mut value = [0; 16];
    value[..EXTENDED_BYTES].copy_from_slice(bytes);
    u128::from_le_bytes(value)
}

/// The value's place among the finite numbers of its sign, in units in the last place; `None` for
/// infinities, NaNs and unsupported values.
fn position(value: u128) -> Option<i128> {
    let exponent = (value >> 64) as i128 & 0x7fff;
    let significand = value as u64;
    let integer_bit = significand >> 63 != 0;
    if exponent == 0x7fff || exponent != 0 && !integer_bit {
        return None;
    }
    // Exponent fields 0 and 1 weigh the significand the same.
    Some((exponent.max(1) - 1) * (1 << 63) + significand as i128)
}

/// Whether `ours` may stand for `recorded`. Correctly rounded we are within 1/2 ulp of the exact
/// value (1 when not rounding to nearest); the hardware is documented to be within 1.35 (1.5, and
/// nothing for a logarithm times a y other than 1), so the two are one (two) apart at most.
fn close(ours: u128, recorded: u128, fcw: u16) -> bool {
    let limit = if fcw & ROUNDING_CONTROL == 0 { 1 } else { 2 };
    if ours >> 79 != recorded >> 79 {
        return false;
    }
    match (position(ours), position(recorded)) {
        (Some(a), Some(b)) => (a - b).abs() <= limit,
        _ => ours == recorded,
    }
}

fn next_to_smallest_normal(value: u128) -> bool {
    position(value & !(1 << 79)).is_some_and(|place| (place - (1 << 63)).abs() <= 2)
}

/// How a run differs from the record, if it does.
fn transcendental_difference(
    group: &Group,
    image: &[u8],
    fsw: u16,
    recorded: &[u128],
) -> Option<String> {
    let ours_fsw = u16::from_le_bytes(image[IMAGE_FSW..][..2].try_into().unwrap());
    let ours: Vec<u128> = (0..recorded.len())
        .map(|i| extended(&image[IMAGE_ST0 + i * EXTENDED_BYTES..][..EXTENDED_BYTES]))
        .collect();
    let mut compared = FSW_COMPARED;
    if fsw & PRECISION == 0 {
        // C1 says which way an inexact result was rounded, so it depends on the approximation;
        // otherwise it is clear.
        compared |= C1;
    }
    if ours
        .iter()
        .zip(recorded)
        .any(|(&a, &b)| next_to_smallest_normal(a) && next_to_smallest_normal(b))
    {
        compared &= !UNDERFLOW;
    }
    let values_match = ours
        .iter()
        .zip(recorded)
        .all(|(&a, &b)| close(a, b, group.fcw));
    (!values_match || (ours_fsw ^ fsw) & compared != 0).then(|| {
        format!("got {ours:020x?} fsw {ours_fsw:04x}, hardware {recorded:020x?} fsw {fsw:04x}")
    })
}

fn check_transcendentals(names: &[&str]) {
    let mut failures = Vec::new();
    let mut compared = 0;
    for_each_group(names, |group, reader| {
        let shape = transcendental(group.name).unwrap();
        #[rustfmt::skip]
        let code = [
            0xdb, 0xe3,             // again: fninit
            0xd9, 0x2f,             // fldcw [rdi]
            0xdb, 0x6e, 0x10,       // fld tbyte ptr [rsi + 16]
            0xdb, 0x2e,             // fld tbyte ptr [rsi]
            0xd9, shape.opcode,
            0xdd, 0x33,             // fnsave [rbx]
            0x48, 0x83, 0xc6, OPERAND_STRIDE as u8, // add rsi, 32
            0x48, 0x83, 0xeb, 0x80, // sub rbx, -128
            0xff, 0xc9,             // dec ecx
            0x75, 0xe7,             // jnz again
            HLT,
        ];
        let records: Vec<(u128, u128, u16, Vec<u128>)> = (0..group.count)
            .map(|_| {
                let x = extended(reader.take(EXTENDED_BYTES));
                let y = if shape.operands > 1 {
                    extended(reader.take(EXTENDED_BYTES))
                } else {
                    0
                };
                let fsw = reader.u16();
                let results = (0..shape.results)
                    .map(|_| extended(reader.take(EXTENDED_BYTES)))
                    .collect();
                (x, y, fsw, results)
            })
            .collect();
        engines(&code, |h, engine| {
            h.write(CONTROL, &group.fcw.to_le_bytes());
            for (index, (x, y, ..)) in records.iter().enumerate() {
                let at = OPERANDS + (index * OPERAND_STRIDE) as u64;
                h.write(at, &x.to_le_bytes());
                h.write(at + 16, &y.to_le_bytes());
            }
            h.cpu.gpr[RCX] = group.count as u64;
            h.cpu.gpr[RSI] = OPERANDS;
            h.cpu.gpr[RBX] = RESULTS;
            h.cpu.gpr[RDI] = CONTROL;
            assert!(matches!(h.run(u64::MAX / 2), Stop::Halted));
            if group.flags & IN_RANGE == 0 {
                return;
            }
            for (index, (x, y, fsw, recorded)) in records.iter().enumerate() {
                let image = h.read(RESULTS + (index * RESULT_STRIDE) as u64, RESULT_STRIDE);
                compared += 1;
                // Out of range nothing is pushed: what is under ST(0) is the operand's neighbour.
                let recorded = if fsw & C2 != 0 {
                    &recorded[..1]
                } else {
                    recorded
                };
                if let Some(difference) = transcendental_difference(group, &image, *fsw, recorded) {
                    failures.push(format!(
                        "{} {engine} fcw {:04x} x {x:020x} y {y:020x}: {difference}",
                        group.name, group.fcw
                    ));
                }
            }
        });
    });
    report(failures, compared);
}

fn report(failures: Vec<String>, compared: usize) {
    const SHOWN: usize = 20;
    assert!(compared != 0);
    assert!(
        failures.is_empty(),
        "{} of {compared} differ:\n{}",
        failures.len(),
        failures[..failures.len().min(SHOWN)].join("\n")
    );
}

#[test]
fn trigonometry() {
    check_transcendentals(&["fsin", "fcos", "fsincos", "fptan"]);
}

#[test]
fn arctangent() {
    check_transcendentals(&["fpatan"]);
}

#[test]
fn logarithms_and_exponential() {
    check_transcendentals(&["fyl2x", "fyl2xp1", "f2xm1"]);
}

struct Reciprocal {
    code: &'static [u8],
    /// Bytes per element.
    size: usize,
    root: bool,
    /// Within 2^-14 rather than 1.5 x 2^-12, and denormals are operands like any other.
    fourteen_bits: bool,
}

fn reciprocal(name: &str) -> Reciprocal {
    let (code, size, root, fourteen_bits): (&[u8], _, _, _) = match name {
        "rcpps" => (&[0x0f, 0x53, 0xc8], 4, false, false),
        "rsqrtps" => (&[0x0f, 0x52, 0xc8], 4, true, false),
        "vrcp14ps" => (&[0x62, 0xf2, 0x7d, 0x08, 0x4c, 0xc8], 4, false, true),
        "vrsqrt14ps" => (&[0x62, 0xf2, 0x7d, 0x08, 0x4e, 0xc8], 4, true, true),
        "vrcp14pd" => (&[0x62, 0xf2, 0xfd, 0x08, 0x4c, 0xc8], 8, false, true),
        "vrsqrt14pd" => (&[0x62, 0xf2, 0xfd, 0x08, 0x4e, 0xc8], 8, true, true),
        _ => panic!("unknown group {name}"),
    };
    Reciprocal {
        code,
        size,
        root,
        fourteen_bits,
    }
}

impl Reciprocal {
    fn fraction_bits(&self) -> u32 {
        if self.size == 4 { 23 } else { 52 }
    }

    /// Whether `result` is allowed for `input`. All of it is integer arithmetic.
    fn allows(&self, input: u64, result: u64) -> bool {
        let fraction_bits = self.fraction_bits();
        let sign = 1 << (self.size * 8 - 1);
        let infinity = (sign - 1) & !((1 << fraction_bits) - 1);
        let quiet = 1 << (fraction_bits - 1);
        let magnitude = input & !sign;
        let denormal = magnitude >> fraction_bits == 0;
        if magnitude > infinity {
            return result == input | quiet;
        }
        if magnitude == 0 || denormal && !self.fourteen_bits {
            return result == input & sign | infinity;
        }
        if self.root && input & sign != 0 {
            return result == sign | infinity | quiet;
        }
        if magnitude == infinity {
            return result == input & sign;
        }
        if result & sign != input & sign {
            return false;
        }
        let (size, exponent_bias) = (result & !sign, infinity >> fraction_bits >> 1);
        // The value is significand x 2^exponent.
        let split = |bits: u64| {
            let field = bits >> fraction_bits;
            let fraction = bits & ((1 << fraction_bits) - 1);
            let significand = if field == 0 {
                fraction
            } else {
                fraction | 1 << fraction_bits
            };
            (
                significand,
                field.max(1) as i32 - exponent_bias as i32 - fraction_bits as i32,
            )
        };
        if !self.root {
            // 1/x overflows for x up to 2^-128 (2^-1024).
            if magnitude <= quiet >> 1 {
                return size == infinity;
            }
            // rcpps flushes a tiny result to zero, and whether one near 2^-126 is tiny depends on
            // its error: after 2^126 (1 - 1.5 x 2^-12) it can be, from 2^126 (1 + 1.5 x 2^-12) on
            // it has to be.
            const FLUSH_ALLOWED: u64 = 0x7e7f_e801;
            const FLUSH_REQUIRED: u64 = 0x7e80_0c00;
            if !self.fourteen_bits && magnitude >= FLUSH_ALLOWED && size == 0 {
                return true;
            }
            if !self.fourteen_bits && magnitude >= FLUSH_REQUIRED {
                return false;
            }
        }
        if size == 0 || size >= infinity {
            return false;
        }
        // The error is |r x - 1|, or |r^2 x - 1| for a root, which is at most (1 + e)^2 - 1. Both
        // factors are cut to 32 bits so that everything fits, and the last unit counts against us.
        const KEPT_BITS: u32 = 32;
        let cut = |(significand, exponent): (u64, i32)| {
            let shift = (u64::BITS - significand.leading_zeros()).saturating_sub(KEPT_BITS);
            let inexact = significand & ((1 << shift) - 1) != 0;
            let low = (significand >> shift) as u128;
            (low, low + inexact as u128, exponent + shift as i32)
        };
        let (x_low, x_high, x_exponent) = cut(split(magnitude));
        let (r_low, r_high, r_exponent) = cut(split(size));
        let (low, high, exponent) = if self.root {
            (
                r_low * r_low * x_low,
                r_high * r_high * x_high,
                2 * r_exponent + x_exponent,
            )
        } else {
            (r_low * x_low, r_high * x_high, r_exponent + x_exponent)
        };
        // About the number of bits of the product, or the result is nowhere near.
        if !(1..=3 * KEPT_BITS as i32).contains(&-exponent) {
            return false;
        }
        let one = 1u128 << -exponent;
        // Bounds in units of 2^-26 (2^-28 for the 14-bit ones), which hold the e^2 of a root.
        let (unit, below, above) = match (self.fourteen_bits, self.root) {
            (false, false) => (13, 3, 3),
            (false, true) => (26, 2 * (3 << 13) - 9, 2 * (3 << 13) + 9),
            (true, false) => (14, 1, 1),
            (true, true) => (28, (2 << 14) - 1, (2 << 14) + 1),
        };
        let within = |difference: u128, bound: u128| difference << unit <= bound * one;
        one.saturating_sub(low).leading_zeros() > unit
            && high.saturating_sub(one).leading_zeros() > unit
            && within(one.saturating_sub(low), below)
            && within(high.saturating_sub(one), above)
    }
}

#[test]
fn reciprocals() {
    let mut failures = Vec::new();
    let mut compared = 0;
    let names = [
        "rcpps",
        "rsqrtps",
        "vrcp14ps",
        "vrsqrt14ps",
        "vrcp14pd",
        "vrsqrt14pd",
    ];
    for_each_group(&names, |group, reader| {
        let instruction = reciprocal(group.name);
        let mut code = vec![0x0f, 0x28, 0x06]; // again: movaps xmm0, [rsi]
        code.extend(instruction.code);
        code.extend([0x0f, 0x29, 0x0b]); // movaps [rbx], xmm1
        code.extend([0x48, 0x83, 0xc6, 0x10]); // add rsi, 16
        code.extend([0x48, 0x83, 0xc3, 0x10]); // add rbx, 16
        code.extend([0xff, 0xc9]); // dec ecx
        code.extend([0x75, (code.len() as u8 + 2).wrapping_neg()]); // jnz again
        code.push(HLT);
        let size = instruction.size;
        let element = |bytes: &[u8]| {
            let mut value = [0; 8];
            value[..size].copy_from_slice(bytes);
            u64::from_le_bytes(value)
        };
        let records: Vec<(u64, u64)> = (0..group.count)
            .map(|_| (element(reader.take(size)), element(reader.take(size))))
            .collect();
        for &(input, recorded) in &records {
            if !instruction.allows(input, recorded) {
                failures.push(format!(
                    "{} {input:x}: the hardware's {recorded:x} fails the check itself",
                    group.name
                ));
            }
        }
        engines(&code, |h, engine| {
            for (index, (input, _)) in records.iter().enumerate() {
                let at = OPERANDS + (index * size) as u64;
                h.write(at, &input.to_le_bytes()[..size]);
            }
            h.cpu.gpr[RCX] = (group.count * size / 16) as u64;
            h.cpu.gpr[RSI] = OPERANDS;
            h.cpu.gpr[RBX] = RESULTS;
            let mxcsr = h.cpu.mxcsr;
            assert!(matches!(h.run(u64::MAX / 2), Stop::Halted));
            assert_eq!(h.cpu.mxcsr, mxcsr, "{}: no flags", group.name);
            for (index, &(input, recorded)) in records.iter().enumerate() {
                let result = element(&h.read(RESULTS + (index * size) as u64, size));
                compared += 1;
                if !instruction.allows(input, result) {
                    failures.push(format!(
                        "{} {engine} {input:x}: got {result:x}, hardware {recorded:x}",
                        group.name
                    ));
                }
            }
        });
    });
    report(failures, compared);
}
