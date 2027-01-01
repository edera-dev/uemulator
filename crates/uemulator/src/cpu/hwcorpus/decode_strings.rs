//! The byte strings of the decoding corpus, one per family, mode, seed and index. They are not in
//! the data files: `make_string` in `hack/hwcorpus/decode_probe.c` makes the same ones, and a hash
//! in the file says so. Change one, change both.

pub(super) const STRING_BYTES: usize = 16;

/// The code segment the string runs in; the order is the file format's.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum Mode {
    Bits64,
    Bits32,
    Bits16,
}

impl Mode {
    pub fn from_number(number: u8) -> Mode {
        [Mode::Bits64, Mode::Bits32, Mode::Bits16][number as usize]
    }

    /// Which half of the prefix tables: the second has no REX.
    fn table(self) -> usize {
        (self != Mode::Bits64) as usize
    }
}

pub(super) const FAMILIES: [&str; 8] = [
    "uniform",
    "prefixed",
    "opcodes",
    "prefix_order",
    "addressing",
    "length_limit",
    "evex_bits",
    "vex_forms",
];

fn mix(mut z: u64) -> u64 {
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

/// splitmix64.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        mix(self.0)
    }
}

/// Collects the first sixteen bytes; the CPU never looks at more.
#[derive(Default)]
struct Writer {
    bytes: [u8; STRING_BYTES],
    at: usize,
}

impl Writer {
    fn put(&mut self, bytes: &[u8]) {
        for &byte in bytes {
            if self.at < STRING_BYTES {
                self.bytes[self.at] = byte;
                self.at += 1;
            }
        }
    }
}

/// A random REX (or, without REX, 66 or 67) goes where the table has 0.
const RANDOM_PREFIXES: [u8; 16] = [
    0x26, 0x2e, 0x36, 0x3e, 0x64, 0x65, 0x66, 0x66, 0x67, 0x67, 0xf0, 0xf2, 0xf3, 0, 0, 0,
];
const PREFIX_COUNTS: [u8; 16] = [0, 1, 1, 1, 2, 2, 2, 3, 3, 4, 5, 7, 9, 11, 13, 14];

fn random_string(w: &mut Writer, mode: Mode, rng: &mut Rng) {
    let long = mode == Mode::Bits64;
    for _ in 0..PREFIX_COUNTS[(rng.next() % 16) as usize] {
        let r = rng.next();
        let prefix = match RANDOM_PREFIXES[(r % 16) as usize] {
            0 if long => 0x40 | (r >> 8 & 15) as u8,
            0 => 0x66 + (r >> 8 & 1) as u8,
            prefix => prefix,
        };
        w.put(&[prefix]);
    }
    let shape = rng.next();
    let fields = rng.next();
    let (mut p0, mut p1, p2) = (fields as u8, (fields >> 8) as u8, (fields >> 16) as u8);
    let map = 1 + ((fields >> 24) % 3) as u8;
    let odd_map = (fields >> 32).is_multiple_of(8);
    if shape >> 8 & 1 != 0 {
        p1 |= 0x78;
    }
    if !long {
        p0 |= 0xc0;
    }
    match shape % 16 {
        0..=4 => {}
        5..=8 => w.put(&[0x0f]),
        9 => w.put(&[0x0f, 0x38]),
        10 => w.put(&[0x0f, 0x3a]),
        11 => w.put(&[0xc5, if long { p1 } else { p1 | 0xc0 }]),
        12 | 13 => w.put(&[0xc4, if odd_map { p0 } else { p0 & 0xe0 | map }, p1]),
        _ => w.put(&[
            0x62,
            if odd_map { p0 } else { p0 & 0xf0 | map },
            if (fields >> 40).is_multiple_of(8) {
                p1
            } else {
                p1 | 4
            },
            if shape >> 9 & 1 != 0 { p2 | 8 } else { p2 },
        ]),
    }
    w.put(&rng.next().to_le_bytes());
    w.put(&rng.next().to_le_bytes());
}

const ESCAPES: [&[u8]; 4] = [&[], &[0x0f], &[0x0f, 0x38], &[0x0f, 0x3a]];

const OPCODE_PREFIXES: [[&[u8]; 16]; 2] = [
    [
        &[],
        &[0x66],
        &[0x67],
        &[0xf2],
        &[0xf3],
        &[0x40],
        &[0x48],
        &[0x4f],
        &[0x66, 0x48],
        &[0x48, 0x66],
        &[0xf0],
        &[0xf0, 0x66],
        &[0xf2, 0xf3],
        &[0xf3, 0xf2],
        &[0x64],
        &[0x66, 0x67],
    ],
    [
        &[],
        &[0x66],
        &[0x67],
        &[0xf2],
        &[0xf3],
        &[0x26],
        &[0x2e],
        &[0x36],
        &[0x3e],
        &[0x65],
        &[0xf0],
        &[0xf0, 0x66],
        &[0xf2, 0xf3],
        &[0xf3, 0xf2],
        &[0x64],
        &[0x66, 0x67],
    ],
];

/// Prefix, map, opcode, then ModRM.reg of a register and of a memory operand.
fn opcode_string(w: &mut Writer, mode: Mode, index: usize) {
    let modrm = if index >> 3 & 1 != 0 { 0x01 } else { 0xc1 };
    w.put(OPCODE_PREFIXES[mode.table()][index >> 14 & 15]);
    w.put(ESCAPES[index >> 12 & 3]);
    w.put(&[(index >> 4) as u8, modrm | (index as u8 & 7) << 3]);
}

const ORDERED_PREFIXES: [[&[u8]; 16]; 2] = [
    [
        &[],
        &[0x26],
        &[0x2e],
        &[0x36],
        &[0x3e],
        &[0x64],
        &[0x65],
        &[0x66],
        &[0x67],
        &[0xf0],
        &[0xf2],
        &[0xf3],
        &[0x40],
        &[0x48],
        &[0x41],
        &[0x4f],
    ],
    [
        &[],
        &[0x26],
        &[0x2e],
        &[0x36],
        &[0x3e],
        &[0x64],
        &[0x65],
        &[0x66],
        &[0x67],
        &[0xf0],
        &[0xf2],
        &[0xf3],
        &[0x66, 0x67],
        &[0x67, 0x66],
        &[0xf0, 0xf0],
        &[0x64, 0x64],
    ],
];
/// Instructions that tell prefixes apart, by the address, the length or whether they exist.
const ORDER_TAILS: [&[u8]; 16] = [
    &[0x8b, 0x01],                         // mov r, [rcx]
    &[0x01, 0x01],                         // add [rcx], eax: takes lock
    &[0xc7, 0x01],                         // mov [rcx], imm
    &[0xb8],                               // mov eax, imm
    &[0xa1],                               // mov eax, [moffs]
    &[0x90],                               // nop, pause, xchg r8
    &[0x0f, 0x10, 0x01],                   // movups and its three siblings
    &[0x0f, 0xb8, 0xc1],                   // popcnt with f3, else #UD
    &[0x0f, 0x38, 0xf0, 0x01],             // movbe, crc32
    &[0x0f, 0xc7, 0xc9],                   // cmpxchg8b of a register: #UD
    &[0xc4, 0xe1, 0x78, 0x58, 0xc1],       // vaddps
    &[0xc5, 0xf8, 0x58, 0xc1],             // the same
    &[0x62, 0xf1, 0x7c, 0x48, 0x58, 0xc1], // the same
    &[0xe9],                               // jmp rel
    &[0x0f, 0x01, 0xd0],                   // xgetbv: none allowed
    &[0xa4],                               // movsb
];

fn prefix_order_string(w: &mut Writer, mode: Mode, index: usize) {
    for shift in [0, 4, 8] {
        w.put(ORDERED_PREFIXES[mode.table()][index >> shift & 15]);
    }
    w.put(ORDER_TAILS[index >> 12 & 15]);
}

const ADDRESSING_PREFIXES: [[&[u8]; 8]; 2] = [
    [
        &[],
        &[0x67],
        &[0x41],
        &[0x42],
        &[0x43],
        &[0x67, 0x4f],
        &[0x64],
        &[0x65, 0x67],
    ],
    [
        &[],
        &[0x67],
        &[0x36],
        &[0x2e],
        &[0x26, 0x67],
        &[0x36, 0x67],
        &[0x64],
        &[0x65, 0x67],
    ],
];
/// What stands in front of the ModRM byte.
const ADDRESSING_OPCODES: [&[u8]; 16] = [
    &[0x8a],
    &[0x88],
    &[0x8d],
    &[0x81],
    &[0x80],
    &[0xf7],
    &[0x69],
    &[0x6b],
    &[0xd9],
    &[0x0f, 0x28],
    &[0x0f, 0xa4],
    &[0x0f, 0x38, 0xf0],
    &[0x0f, 0x3a, 0x0f],
    &[0xc5, 0xf8, 0x10],
    &[0xc4, 0xe2, 0x79, 0x90],
    &[0x62, 0xf1, 0x7c, 0x48, 0x10],
];

/// Every ModRM byte, then every SIB byte under each mod that has one.
fn addressing_string(w: &mut Writer, mode: Mode, index: usize) {
    let form = index & 1023;
    w.put(ADDRESSING_PREFIXES[mode.table()][index >> 10 & 7]);
    w.put(ADDRESSING_OPCODES[index >> 13 & 15]);
    if form < 256 {
        w.put(&[form as u8]);
    } else {
        w.put(&[((form >> 8) as u8 - 1) << 6 | 4, form as u8]);
    }
    w.put(&[0x11, 0x22, 0x33, 0x44]);
}

const PADDINGS: [[u8; 8]; 2] = [
    [0x66, 0x2e, 0x67, 0xf2, 0xf3, 0x48, 0x64, 0xf0],
    [0x66, 0x2e, 0x67, 0xf2, 0xf3, 0x26, 0x64, 0xf0],
];

/// 8 to 15 prefixes of one kind, then an opcode of the first two maps with a register, an 8-bit
/// and a 32-bit displacement form.
fn length_limit_string(w: &mut Writer, mode: Mode, index: usize) {
    const OPERANDS: [&[u8]; 4] = [&[0xc1], &[0x41], &[0x81], &[0x84, 0x24]];
    for _ in 0..8 + (index >> 3 & 7) {
        w.put(&[PADDINGS[mode.table()][index & 7]]);
    }
    w.put(ESCAPES[index >> 16 & 1]);
    w.put(&[(index >> 8) as u8]);
    w.put(OPERANDS[index >> 6 & 3]);
}

const EVEX_FORMS: [&[u8]; 16] = [
    &[0x62, 0xf1, 0x7c, 0x48, 0x58, 0xc1],       // vaddps zmm
    &[0x62, 0xf1, 0x7c, 0x08, 0x58, 0xc1],       // vaddps xmm
    &[0x62, 0xf1, 0x7c, 0x48, 0x10, 0xc1],       // vmovups
    &[0x62, 0xf1, 0x7c, 0x48, 0x10, 0x01],       // vmovups load
    &[0x62, 0xf1, 0x7c, 0x48, 0x58, 0x01],       // vaddps load
    &[0x62, 0xf2, 0x7d, 0x48, 0x90, 0x04, 0xb1], // vpgatherdd without a mask
    &[0x62, 0xf2, 0x7d, 0x49, 0x90, 0x04, 0xb1], // with one
    &[0x62, 0xf1, 0x7d, 0x48, 0xe7, 0x01],       // vmovntdq
    &[0x62, 0xf2, 0x7d, 0x48, 0x18, 0x01],       // vbroadcastss
    &[0x62, 0xf1, 0x7d, 0x48, 0x6e, 0xc1],       // vmovd
    &[0x62, 0xf1, 0xfe, 0x48, 0x2a, 0xc1],       // vcvtsi2ss
    &[0x62, 0xf3, 0x7d, 0x48, 0x25, 0xc1, 0xff], // vpternlogd
    &[0x62, 0xf1, 0x7d, 0x48, 0x72, 0xf1, 0x05], // vpslld by an immediate: vvvv is the destination
    &[0x62, 0xf2, 0x7d, 0x48, 0x39, 0xc1],       // vpminsd
    &[0x62, 0xf5, 0x7c, 0x48, 0x58, 0xc1],       // vaddph, in map 5
    &[0x62, 0xf2, 0x7e, 0x48, 0x28, 0x01],       // vpmovm2b: no memory form
];

/// A normal EVEX instruction with one of its three payload bytes replaced by each value.
fn evex_bits_string(w: &mut Writer, index: usize) {
    let byte = (index >> 8) % 3;
    w.put(EVEX_FORMS[((index >> 8) / 3) & 15]);
    w.bytes[1 + byte] = index as u8;
}

/// Every opcode of map 0f as VEX, in the two-byte form and the same in the three-byte one.
fn vex_forms_string(w: &mut Writer, mode: Mode, index: usize) {
    const VVVV: [u8; 4] = [0x00, 0x38, 0x40, 0x78];
    let long = mode == Mode::Bits64;
    let payload = VVVV[index >> 1 & 3] | ((index >> 3 & 1) as u8 * 0x04) | (index >> 5 & 3) as u8;
    let r = if index & 1 != 0 && long { 0 } else { 0x80 };
    if index >> 7 & 1 != 0 {
        w.put(&[0xc4, r | 0x61, payload]);
    } else {
        w.put(&[0xc5, r | payload | if long { 0 } else { 0x40 }]);
    }
    let modrm = if index >> 4 & 1 != 0 { 0x01 } else { 0xc1 };
    w.put(&[(index >> 8) as u8, modrm]);
}

/// The string `index` of family number `family`.
pub(super) fn make_string(family: u8, mode: Mode, seed: u64, index: u64) -> [u8; STRING_BYTES] {
    let mut rng = Rng(mix(seed ^ mix(index + 1)));
    let mut w = Writer::default();
    let at = index as usize;
    match FAMILIES[family as usize] {
        "uniform" => {
            w.put(&rng.next().to_le_bytes());
            w.put(&rng.next().to_le_bytes());
        }
        "prefixed" => random_string(&mut w, mode, &mut rng),
        "opcodes" => opcode_string(&mut w, mode, at),
        "prefix_order" => prefix_order_string(&mut w, mode, at),
        "addressing" => addressing_string(&mut w, mode, at),
        "length_limit" => length_limit_string(&mut w, mode, at),
        "evex_bits" => evex_bits_string(&mut w, at),
        "vex_forms" => vex_forms_string(&mut w, mode, at),
        other => unreachable!("{other}"),
    }
    w.bytes
}
