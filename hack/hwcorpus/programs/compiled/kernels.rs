//! Kernels in Rust, for the idioms rustc makes and C has no words for: checked and saturating
//! arithmetic, 128-bit integers, slices with their bounds checks, iterators, `match` on enums and
//! ranges, dynamic dispatch, and `core`'s sorting, formatting and parsing. The same contract as
//! the C ones in compiled.h.
#![no_std]
#![allow(clippy::missing_safety_doc)]

use core::fmt::Write;

#[panic_handler]
fn panic(_: &core::panic::PanicInfo) -> ! {
    // A kernel that panics ends in #UD, where no kernel may end.
    unsafe { core::arch::asm!("ud2", options(noreturn)) }
}

const BYTES: usize = 0x10000;

fn mix(h: u64, v: u64) -> u64 {
    h ^ v
        .wrapping_add(0x9e37_79b9_7f4a_7c15)
        .wrapping_add(h << 6)
        .wrapping_add(h >> 2)
}

fn word(input: &[u8], at: usize) -> u64 {
    u64::from_le_bytes(input[at..at + 8].try_into().unwrap())
}

macro_rules! kernel {
    ($name:ident, |$input:ident, $n:ident, $out:ident, $arg:ident| $body:block) => {
        #[unsafe(no_mangle)]
        pub unsafe extern "sysv64" fn $name(input: *const u8, n: u32, out: *mut u8, $arg: u64) -> u64 {
            let ($input, $n) = (unsafe { core::slice::from_raw_parts(input, BYTES) }, n as usize);
            #[allow(unused_variables)]
            let $out = unsafe { core::slice::from_raw_parts_mut(out, BYTES) };
            $body
        }
    };
}

kernel!(k_rust_checked, |input, n, out, arg| {
    let mut h = arg;
    for i in 0..n.min(30) {
        let (a, b) = (word(input, 8 * i), word(input, 5 * i + 1));
        let (x, y) = (a as i32, b as i32);
        h = mix(h, a.checked_add(b).unwrap_or(1) ^ a.saturating_sub(b));
        h = mix(h, (a as i64).checked_mul(b as i64 >> 40).map_or(7, |v| v as u64));
        h = mix(h, x.saturating_add(y) as u64 ^ x.saturating_mul(3) as u64);
        h = mix(h, x.checked_div(y).unwrap_or(-1) as u64);
        h = mix(h, (a as i8).saturating_sub(b as i8) as u64 ^ (a as u16).saturating_add(b as u16) as u64);
        h = mix(h, x.checked_abs().map_or(0, |v| v as u64) + x.rem_euclid(97) as u64);
        h = mix(h, a.abs_diff(b).leading_zeros() as u64 + (y.signum() + 1) as u64);
        h = mix(h, a.checked_shl(b as u32 & 127).unwrap_or(3) ^ b.checked_next_power_of_two().unwrap_or(9));
        let (wrapped, over) = x.overflowing_sub(y);
        h = mix(h, (wrapped as u64).wrapping_add(over as u64 + a.isqrt()).wrapping_add(x.div_euclid(12) as u64));
        h = mix(h, a.midpoint(b).wrapping_add((x.cmp(&y) as i32 + 1) as u64));
    }
    h
});

kernel!(k_rust_wide, |input, n, out, arg| {
    let mut h = arg as u128;
    for i in 0..n.min(8) {
        let a = (word(input, 16 * i) as u128) << 64 | word(input, 16 * i + 8) as u128;
        let b = (a ^ h) as i128 >> (i * 9);
        h = h.wrapping_mul(a | 1).rotate_left(i as u32 * 7 + 1);
        h ^= (a / ((b as u128 >> 40) | 1)).wrapping_add(a % 1_000_000_007);
        h = h.wrapping_add((a as i128).wrapping_div((b >> 70) | 1) as u128);
        h = h.saturating_add(a.checked_mul(b as u128 & 0xffff).unwrap_or(5));
        h ^= (a.leading_zeros() + a.count_ones() * 256 + (a > h) as u32) as u128;
    }
    out[..16].copy_from_slice(&h.to_be_bytes());
    (h >> 64) as u64 ^ h as u64
});

kernel!(k_rust_sort, |input, n, out, arg| {
    let n = n.min(60);
    let mut keys = [0u32; 60];
    for (key, chunk) in keys.iter_mut().zip(input.chunks_exact(4)) {
        *key = u32::from_le_bytes(chunk.try_into().unwrap());
    }
    let keys = &mut keys[..n];
    keys.sort_unstable();
    let found = keys.binary_search(&(arg as u32)).unwrap_or_else(|at| at + 1000);
    for (slot, key) in out.chunks_exact_mut(4).zip(keys.iter()) {
        slot.copy_from_slice(&key.to_le_bytes());
    }
    keys.sort_unstable_by_key(|key| core::cmp::Reverse(key.swap_bytes()));
    keys.iter().fold(found as u64, |h, &key| mix(h, key as u64))
});

kernel!(k_rust_iterators, |input, n, out, arg| {
    let bytes = &input[..n.min(200)];
    let evens: u64 = bytes.iter().filter(|b| **b % 2 == 0).map(|&b| b as u64 * b as u64).sum();
    let windows = bytes.windows(3).filter(|w| w[0] < w[1] && w[1] < w[2]).count() as u64;
    let largest = bytes.iter().enumerate().max_by_key(|(_, b)| **b).map_or(0, |(i, _)| i as u64);
    let dot: i64 = bytes.iter().zip(&input[300..]).map(|(&a, &b)| a as i8 as i64 * b as i64).sum();
    let run = bytes.chunks(7).map(|c| c.iter().fold(0u8, |x, &b| x.rotate_left(3) ^ b)).rev();
    let runs = run.fold(0u64, |h, b| h.wrapping_mul(31).wrapping_add(b as u64));
    let first = bytes.iter().position(|&b| b == arg as u8).unwrap_or(999) as u64;
    for (o, b) in out.iter_mut().zip(bytes.iter().rev().step_by(2).skip(1)) {
        *o = b.to_ascii_uppercase();
    }
    mix(mix(evens, windows << 32 | largest), dot as u64) ^ runs ^ first << 50
});

struct Sink<'a>(&'a mut [u8], usize);
impl Write for Sink<'_> {
    fn write_str(&mut self, text: &str) -> core::fmt::Result {
        let end = self.1 + text.len();
        self.0.get_mut(self.1..end).ok_or(core::fmt::Error)?.copy_from_slice(text.as_bytes());
        self.1 = end;
        Ok(())
    }
}

kernel!(k_rust_format, |input, n, out, arg| {
    let mut sink = Sink(&mut out[..4096], 0);
    for i in 0..n.min(4) {
        let v = word(input, 8 * i);
        let _ = write!(sink, "{v:>22} {:#x} {:+} {:08b} {:?};", v >> 9, v as i16, v as u8, v & 1 == 0);
    }
    sink.1 as u64 ^ arg
});

kernel!(k_rust_parse, |input, n, out, arg| {
    let texts = ["18446744073709551615", "-129", "7f", "+42", "", "99999999999999999999", "0b1"];
    let mut h = arg;
    for i in 0..texts.len() {
        let text = texts[(i + n) % texts.len()];
        h = mix(h, text.parse::<u64>().unwrap_or(1));
        h = mix(h, text.parse::<i8>().map_or(2, |v| v as u64));
        h = mix(h, u32::from_str_radix(text, 16).unwrap_or(3) as u64);
        h = mix(h, text.chars().rev().filter(char::is_ascii_digit).count() as u64);
    }
    let line = "un d\u{e9}mon, \u{4e16}\u{754c} \u{1f980}!";
    h = mix(h, line.char_indices().map(|(i, c)| i as u64 * c as u64).sum());
    mix(h, core::str::from_utf8(&input[..n.min(64)]).map_or_else(|e| e.valid_up_to() as u64, |_| 77))
});

enum Operation {
    Push(i64),
    Add,
    Multiply { by: i32 },
    Swap(u8, u8),
    Skip,
}
kernel!(k_rust_match, |input, n, out, arg| {
    let mut stack = [arg as i64, 2, 3, 4];
    let mut top = 0usize;
    for (i, &b) in input[..n.min(90)].iter().enumerate() {
        let operation = match b {
            0..=40 => Operation::Push(i as i64),
            41 | 43 | 47 | 53 | 59 | 61 | 67 | 71 => Operation::Skip,
            b if b % 5 == 0 => Operation::Multiply { by: b as i32 - 130 },
            100..200 => Operation::Swap(b & 3, b >> 2 & 3),
            _ => Operation::Add,
        };
        match operation {
            Operation::Push(v) => stack[top] ^= v,
            Operation::Add => stack[top] = stack[top].wrapping_add(stack[(top + 1) & 3]),
            Operation::Multiply { by } => stack[top] = stack[top].wrapping_mul(by as i64),
            Operation::Swap(a, b) => stack.swap(a as usize, b as usize),
            Operation::Skip => {}
        }
        top = (top + 1) & 3;
    }
    stack.iter().fold(0, |h, &v| mix(h, v as u64))
});

trait Shape {
    fn area(&self) -> u64;
    fn grow(&mut self, by: u32);
}
struct Square(u32);
struct Oblong(u32, u16);
impl Shape for Square {
    fn area(&self) -> u64 {
        self.0 as u64 * self.0 as u64
    }
    fn grow(&mut self, by: u32) {
        self.0 = self.0.wrapping_add(by);
    }
}
impl Shape for Oblong {
    fn area(&self) -> u64 {
        self.0 as u64 * self.1 as u64
    }
    fn grow(&mut self, by: u32) {
        self.0 ^= by;
        self.1 = self.1.rotate_right(by & 15);
    }
}
kernel!(k_rust_dynamic, |input, n, out, arg| {
    let (mut a, mut b, mut c) = (Square(arg as u32), Oblong(9, 77), Square(5));
    let shapes: [&mut dyn Shape; 3] = [&mut a, &mut b, &mut c];
    let mut h = 0;
    for &byte in &input[..n.min(60)] {
        let shape = &mut *shapes[byte as usize % 3];
        shape.grow(byte as u32 * 257);
        h = mix(h, shape.area());
    }
    h
});

kernel!(k_rust_floats, |input, n, out, arg| {
    let mut h = arg;
    for i in 0..n.min(20) {
        let v = word(input, 8 * i);
        let (x, y) = ((v as i32) as f64 / 4096.0, (v >> 32) as i32 as f32 / 512.0);
        h = mix(h, (x * 1e300 * 1e10) as i32 as u64 ^ (y as u8) as u64 ^ (-x) as u64);
        h = mix(h, (x as f32).to_bits() as u64 ^ (y as f64 * x).to_bits());
        h = mix(h, x.total_cmp(&(y as f64)) as u64 ^ x.clamp(-5.0, 1000.0).to_bits());
        h = mix(h, f64::from_bits(v) as i64 as u64 ^ f32::from_bits(v as u32) as u16 as u64);
    }
    h
});
