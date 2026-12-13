//! Pixel layout conversions between what the guest's formats hold and what GLES can upload or
//! read back: channel reorders (BGRA), packed 16-bit formats WebGL2 has no matching type for,
//! X channels forced to one, the depth-stencil words whose bits GL packs the other way round,
//! and RGTC decompression (GLES 3.0 has no RGTC; Mesa needs it for desktop GL 3.0).
//!
//! Packed formats are described the way Gallium names them: channels from the least
//! significant bit up, each pixel a little-endian integer of `bytes` bytes.

use alloc::vec;
use alloc::vec::Vec;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ChannelKind {
    Unorm,
    Float,
    Uint,
    Sint,
}

/// `component` is 0 to 3 for red to alpha.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Channel {
    pub component: u8,
    pub shift: u8,
    pub bits: u8,
}

const fn channel(component: u8, shift: u8, bits: u8) -> Channel {
    Channel {
        component,
        shift,
        bits,
    }
}

pub(crate) const RED: u8 = 0;
pub(crate) const GREEN: u8 = 1;
pub(crate) const BLUE: u8 = 2;
pub(crate) const ALPHA: u8 = 3;

/// One pixel: `bytes` long (at most 16), every channel of the same kind.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Layout {
    pub bytes: u8,
    pub kind: ChannelKind,
    pub channels: &'static [Channel],
}

impl Layout {
    const fn new(bytes: u8, kind: ChannelKind, channels: &'static [Channel]) -> Layout {
        Layout {
            bytes,
            kind,
            channels,
        }
    }

    fn find(&self, component: u8) -> Option<Channel> {
        self.channels
            .iter()
            .copied()
            .find(|channel| channel.component == component)
    }
}

macro_rules! byte_layout {
    ($name:ident, $kind:ident, [$($component:expr),*]) => {
        pub(crate) const $name: Layout = Layout::new(
            byte_layout!(@count $($component),*),
            ChannelKind::$kind,
            &byte_layout!(@channels 0u8; []; $($component),*),
        );
    };
    (@count $($component:expr),*) => { 0u8 $(+ { let _ = $component; 1u8 })* };
    (@channels $index:expr; [$($done:expr),*]; ) => { [$($done),*] };
    (@channels $index:expr; [$($done:expr),*]; $first:expr $(, $rest:expr)*) => {
        byte_layout!(@channels $index + 1; [$($done,)* channel($first, $index * 8, 8)]; $($rest),*)
    };
}

/// A component that is not stored: the `X` of `B8G8R8X8`, read back as one.
const SKIP: u8 = 0xff;

byte_layout!(RGBA8, Unorm, [RED, GREEN, BLUE, ALPHA]);
byte_layout!(RGBX8, Unorm, [RED, GREEN, BLUE, SKIP]);
byte_layout!(BGRA8, Unorm, [BLUE, GREEN, RED, ALPHA]);
byte_layout!(BGRX8, Unorm, [BLUE, GREEN, RED, SKIP]);
byte_layout!(ARGB8, Unorm, [ALPHA, RED, GREEN, BLUE]);
byte_layout!(XRGB8, Unorm, [SKIP, RED, GREEN, BLUE]);
byte_layout!(ABGR8, Unorm, [ALPHA, BLUE, GREEN, RED]);
byte_layout!(XBGR8, Unorm, [SKIP, BLUE, GREEN, RED]);
byte_layout!(R8, Unorm, [RED]);
byte_layout!(RG8, Unorm, [RED, GREEN]);
byte_layout!(RGB8, Unorm, [RED, GREEN, BLUE]);
byte_layout!(R8_UINT, Uint, [RED]);
byte_layout!(RG8_UINT, Uint, [RED, GREEN]);
byte_layout!(RGBA8_UINT, Uint, [RED, GREEN, BLUE, ALPHA]);
byte_layout!(R8_SINT, Sint, [RED]);
byte_layout!(RG8_SINT, Sint, [RED, GREEN]);
byte_layout!(RGBA8_SINT, Sint, [RED, GREEN, BLUE, ALPHA]);

pub(crate) const B5G6R5: Layout = Layout::new(
    2,
    ChannelKind::Unorm,
    &[
        channel(BLUE, 0, 5),
        channel(GREEN, 5, 6),
        channel(RED, 11, 5),
    ],
);
pub(crate) const B5G5R5A1: Layout = Layout::new(
    2,
    ChannelKind::Unorm,
    &[
        channel(BLUE, 0, 5),
        channel(GREEN, 5, 5),
        channel(RED, 10, 5),
        channel(ALPHA, 15, 1),
    ],
);
pub(crate) const B5G5R5X1: Layout = Layout::new(
    2,
    ChannelKind::Unorm,
    &[
        channel(BLUE, 0, 5),
        channel(GREEN, 5, 5),
        channel(RED, 10, 5),
    ],
);
pub(crate) const B4G4R4A4: Layout = Layout::new(
    2,
    ChannelKind::Unorm,
    &[
        channel(BLUE, 0, 4),
        channel(GREEN, 4, 4),
        channel(RED, 8, 4),
        channel(ALPHA, 12, 4),
    ],
);
pub(crate) const B4G4R4X4: Layout = Layout::new(
    2,
    ChannelKind::Unorm,
    &[
        channel(BLUE, 0, 4),
        channel(GREEN, 4, 4),
        channel(RED, 8, 4),
    ],
);
pub(crate) const R10G10B10A2: Layout = Layout::new(
    4,
    ChannelKind::Unorm,
    &[
        channel(RED, 0, 10),
        channel(GREEN, 10, 10),
        channel(BLUE, 20, 10),
        channel(ALPHA, 30, 2),
    ],
);
pub(crate) const B10G10R10A2: Layout = Layout::new(
    4,
    ChannelKind::Unorm,
    &[
        channel(BLUE, 0, 10),
        channel(GREEN, 10, 10),
        channel(RED, 20, 10),
        channel(ALPHA, 30, 2),
    ],
);

macro_rules! wide_layout {
    ($name:ident, $kind:ident, $bits:tt, $count:tt) => {
        pub(crate) const $name: Layout = Layout::new(
            ($bits / 8) * $count,
            ChannelKind::$kind,
    wide_layout!(@pick $bits, $count),
        );
    };
    (@pick $bits:tt, 1) => {
        &[channel(RED, 0, $bits)]
    };
    (@pick $bits:tt, 2) => {
        &[channel(RED, 0, $bits), channel(GREEN, $bits, $bits)]
    };
    (@pick $bits:tt, 3) => {
        &[
            channel(RED, 0, $bits),
            channel(GREEN, $bits, $bits),
            channel(BLUE, 2 * $bits, $bits),
        ]
    };
    (@pick $bits:tt, 4) => {
        &[
            channel(RED, 0, $bits),
            channel(GREEN, $bits, $bits),
            channel(BLUE, 2 * $bits, $bits),
            channel(ALPHA, 3 * $bits, $bits),
        ]
    };
}

wide_layout!(R16_FLOAT, Float, 16, 1);
wide_layout!(RG16_FLOAT, Float, 16, 2);
wide_layout!(RGB16_FLOAT, Float, 16, 3);
wide_layout!(RGBA16_FLOAT, Float, 16, 4);
wide_layout!(R32_FLOAT, Float, 32, 1);
wide_layout!(RG32_FLOAT, Float, 32, 2);
wide_layout!(RGB32_FLOAT, Float, 32, 3);
wide_layout!(RGBA32_FLOAT, Float, 32, 4);
wide_layout!(R16_UINT, Uint, 16, 1);
wide_layout!(RG16_UINT, Uint, 16, 2);
wide_layout!(RGBA16_UINT, Uint, 16, 4);
wide_layout!(R16_SINT, Sint, 16, 1);
wide_layout!(RG16_SINT, Sint, 16, 2);
wide_layout!(RGBA16_SINT, Sint, 16, 4);
wide_layout!(R32_UINT, Uint, 32, 1);
wide_layout!(RG32_UINT, Uint, 32, 2);
wide_layout!(RGBA32_UINT, Uint, 32, 4);
wide_layout!(R32_SINT, Sint, 32, 1);
wide_layout!(RG32_SINT, Sint, 32, 2);
wide_layout!(RGBA32_SINT, Sint, 32, 4);

fn load(pixel: &[u8]) -> u128 {
    let mut bytes = [0u8; 16];
    bytes[..pixel.len()].copy_from_slice(pixel);
    u128::from_le_bytes(bytes)
}

fn store(value: u128, pixel: &mut [u8]) {
    let length = pixel.len();
    pixel.copy_from_slice(&value.to_le_bytes()[..length]);
}

fn mask(bits: u8) -> u64 {
    if bits >= 64 {
        u64::MAX
    } else {
        (1u64 << bits) - 1
    }
}

/// A component in transit between layouts of the same kind.
#[derive(Clone, Copy)]
enum Value {
    /// A normalized value and its width, rescaled exactly as integers.
    Unorm(u64, u8),
    Float(f32),
    Uint(u64),
    Sint(i64),
}

fn extract(raw: u128, channel: Channel, kind: ChannelKind) -> Value {
    let bits = u64::try_from((raw >> channel.shift) & u128::from(mask(channel.bits))).unwrap_or(0);
    match kind {
        ChannelKind::Unorm => Value::Unorm(bits, channel.bits),
        ChannelKind::Float => Value::Float(match channel.bits {
            16 => half_to_float(bits as u16),
            32 => f32::from_bits(bits as u32),
            _ => 0.0,
        }),
        ChannelKind::Uint => Value::Uint(bits),
        ChannelKind::Sint => Value::Sint(sign_extend(bits, channel.bits)),
    }
}

fn sign_extend(bits: u64, width: u8) -> i64 {
    let shift = 64 - u32::from(width.clamp(1, 64));
    ((bits << shift) as i64) >> shift
}

/// What an absent component reads as: 0 for colour, 1 for alpha (Gallium's rule for formats
/// without the channel).
fn default_value(component: u8, kind: ChannelKind) -> Value {
    let one = component == ALPHA;
    match kind {
        ChannelKind::Unorm => Value::Unorm(u64::from(one), 1),
        ChannelKind::Float => Value::Float(if one { 1.0 } else { 0.0 }),
        ChannelKind::Uint => Value::Uint(u64::from(one)),
        ChannelKind::Sint => Value::Sint(i64::from(one)),
    }
}

fn insert(value: Value, channel: Channel) -> u128 {
    let field = mask(channel.bits);
    let bits = match value {
        Value::Unorm(value, width) => rescale(value, mask(width), field),
        Value::Float(value) => match channel.bits {
            16 => u64::from(float_to_half(value)),
            32 => u64::from(value.to_bits()),
            _ => 0,
        },
        Value::Uint(value) => value,
        Value::Sint(value) => value as u64,
    };
    u128::from(bits & field) << channel.shift
}

fn rescale(value: u64, from_max: u64, to_max: u64) -> u64 {
    if from_max == to_max || from_max == 0 {
        return value.min(to_max);
    }
    (u128::from(value) * u128::from(to_max) + u128::from(from_max / 2)) as u64 / from_max.max(1)
}

/// Rewrites `pixels` (whole pixels of `from`) as pixels of `to`. Both layouts must be of the
/// same kind; a component `to` has and `from` lacks gets its default (alpha one).
pub(crate) fn repack(from: &Layout, to: &Layout, pixels: &[u8]) -> Vec<u8> {
    let from_bytes = usize::from(from.bytes);
    let to_bytes = usize::from(to.bytes);
    let count = pixels.len() / from_bytes.max(1);
    let mut out = vec![0u8; count * to_bytes];
    if let Some(map) = byte_permutation(from, to) {
        for (source, destination) in pixels
            .as_chunks::<4>()
            .0
            .iter()
            .zip(out.as_chunks_mut::<4>().0)
        {
            for (index, byte) in destination.iter_mut().enumerate() {
                *byte = match map[index] {
                    Some(at) => source[at],
                    None => u8::MAX,
                };
            }
        }
        return out;
    }
    for (source, destination) in pixels
        .chunks_exact(from_bytes)
        .zip(out.chunks_exact_mut(to_bytes))
    {
        let raw = load(source);
        let mut packed = 0u128;
        for &target in to.channels {
            let value = match from.find(target.component) {
                Some(found) if target.component != SKIP => extract(raw, found, from.kind),
                _ => default_value(target.component, to.kind),
            };
            packed |= insert(value, target);
        }
        store(packed, destination);
    }
    out
}

/// Four unorm bytes to four unorm bytes is a shuffle; the hot path (BGRA scanouts).
fn byte_permutation(from: &Layout, to: &Layout) -> Option<[Option<usize>; 4]> {
    let all_bytes = |layout: &Layout| {
        layout.bytes == 4
            && layout.kind == ChannelKind::Unorm
            && layout.channels.iter().all(|channel| channel.bits == 8)
    };
    if !all_bytes(from) || !all_bytes(to) {
        return None;
    }
    let mut map = [None; 4];
    for target in to.channels {
        let index = usize::from(target.shift / 8);
        map[index] = from
            .find(target.component)
            .filter(|_| target.component != SKIP)
            .map(|found| usize::from(found.shift / 8));
    }
    Some(map)
}

pub(crate) fn half_to_float(half: u16) -> f32 {
    let sign = u32::from(half >> 15) << 31;
    let exponent = u32::from((half >> 10) & 0x1f);
    let mantissa = u32::from(half & 0x3ff);
    let bits = match (exponent, mantissa) {
        (0, 0) => sign,
        (0, _) => {
            // Subnormal: normalize it into an f32 exponent.
            let mut exponent = 127 - 15 + 1;
            let mut mantissa = mantissa;
            while mantissa & 0x400 == 0 {
                mantissa <<= 1;
                exponent -= 1;
            }
            sign | (exponent << 23) | ((mantissa & 0x3ff) << 13)
        }
        (0x1f, _) => sign | 0x7f80_0000 | (mantissa << 13),
        _ => sign | ((exponent + 127 - 15) << 23) | (mantissa << 13),
    };
    f32::from_bits(bits)
}

/// Round to nearest even, overflow to infinity, NaN kept a NaN.
pub(crate) fn float_to_half(value: f32) -> u16 {
    let bits = value.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exponent = ((bits >> 23) & 0xff) as i32;
    let mantissa = bits & 0x7f_ffff;
    if exponent == 0xff {
        return sign | 0x7c00 | if mantissa != 0 { 0x200 } else { 0 };
    }
    let half_exponent = exponent - 127 + 15;
    if half_exponent >= 0x1f {
        return sign | 0x7c00;
    }
    if half_exponent <= 0 {
        if half_exponent < -10 {
            return sign;
        }
        let full = mantissa | 0x80_0000;
        let shift = (14 - half_exponent) as u32;
        let half = full >> shift;
        let remainder = full & ((1 << shift) - 1);
        let halfway = 1 << (shift - 1);
        let rounded = if remainder > halfway || (remainder == halfway && half & 1 == 1) {
            half + 1
        } else {
            half
        };
        return sign | rounded as u16;
    }
    let half = ((half_exponent as u32) << 10) | (mantissa >> 13);
    let remainder = mantissa & 0x1fff;
    let rounded = if remainder > 0x1000 || (remainder == 0x1000 && half & 1 == 1) {
        half + 1
    } else {
        half
    };
    sign | rounded as u16
}

/// Gallium's `Z24_UNORM_S8_UINT` keeps depth in the low 24 bits; GL's `UNSIGNED_INT_24_8`
/// keeps it in the high 24. The same rotation turns either into the other's... only one way:
/// `to_gl` true goes from Gallium to GL.
pub(crate) fn rotate_depth_stencil(words: &[u8], to_gl: bool) -> Vec<u8> {
    map_words(words, |word| {
        if to_gl {
            word.rotate_left(8)
        } else {
            word.rotate_right(8)
        }
    })
}

/// `Z24X8_UNORM` (depth in the low 24 bits) to GL's `DEPTH_COMPONENT` with `UNSIGNED_INT`,
/// which reads the whole word as a 32-bit normalized depth: shift up and replicate the top
/// bits into the bottom so 0xffffff stays exactly 1.0.
pub(crate) fn depth24_low_to_gl(words: &[u8]) -> Vec<u8> {
    map_words(words, |word| {
        let depth = word & 0xff_ffff;
        (depth << 8) | (depth >> 16)
    })
}

/// `X8Z24_UNORM` (depth in the high 24 bits) likewise.
pub(crate) fn depth24_high_to_gl(words: &[u8]) -> Vec<u8> {
    map_words(words, |word| (word & 0xffff_ff00) | (word >> 24))
}

fn map_words(bytes: &[u8], function: impl Fn(u32) -> u32) -> Vec<u8> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .flat_map(|chunk| function(u32::from_le_bytes(*chunk)).to_le_bytes())
        .collect()
}

/// An RGTC (BC4/BC5) block is 4x4 texels.
pub(crate) const RGTC_BLOCK: u32 = 4;
const RGTC_CHANNEL_BYTES: usize = 8;
const TEXELS_PER_BLOCK: usize = 16;

/// One BC4 channel block to 16 texels in row order, as unsigned bytes or (`signed`) the bytes
/// of `i8`s.
fn decode_bc4(block: &[u8], signed: bool) -> [u8; TEXELS_PER_BLOCK] {
    let mut indices = 0u64;
    for (index, byte) in block[2..RGTC_CHANNEL_BYTES].iter().enumerate() {
        indices |= u64::from(*byte) << (index * 8);
    }
    let palette: [i32; 8] = if signed {
        // -128 decodes as -127 (both endpoints are clamped to the symmetric range).
        let first = i32::from(block[0] as i8).max(-127);
        let second = i32::from(block[1] as i8).max(-127);
        rgtc_palette(first, second, -127, 127)
    } else {
        rgtc_palette(i32::from(block[0]), i32::from(block[1]), 0, 255)
    };
    core::array::from_fn(|texel| {
        let index = ((indices >> (texel * 3)) & 0x7) as usize;
        palette[index] as u8
    })
}

/// The BC4 palette: endpoints, then six interpolated values, or four and the two extremes when
/// the first endpoint is not the larger.
fn rgtc_palette(first: i32, second: i32, minimum: i32, maximum: i32) -> [i32; 8] {
    let mut palette = [first, second, 0, 0, 0, 0, 0, 0];
    if first > second {
        for step in 1..7 {
            palette[step as usize + 1] = ((7 - step) * first + step * second) / 7;
        }
    } else {
        for step in 1..5 {
            palette[step as usize + 1] = ((5 - step) * first + step * second) / 5;
        }
        palette[6] = minimum;
        palette[7] = maximum;
    }
    palette
}

/// Decodes `blocks_wide` x `blocks_high` RGTC blocks (`channels` 1 for RGTC1, 2 for RGTC2) to
/// texels of `channels` bytes, rows of `blocks_wide * 4` texels.
pub(crate) fn decode_rgtc(
    data: &[u8],
    blocks_wide: usize,
    blocks_high: usize,
    channels: usize,
    signed: bool,
) -> Vec<u8> {
    let block_bytes = RGTC_CHANNEL_BYTES * channels;
    let row_texels = blocks_wide * RGTC_BLOCK as usize;
    let mut out = vec![0u8; row_texels * blocks_high * RGTC_BLOCK as usize * channels];
    for block_y in 0..blocks_high {
        for block_x in 0..blocks_wide {
            let at = (block_y * blocks_wide + block_x) * block_bytes;
            let Some(block) = data.get(at..at + block_bytes) else {
                return out;
            };
            for channel in 0..channels {
                let texels = decode_bc4(&block[channel * RGTC_CHANNEL_BYTES..], signed);
                for (texel, value) in texels.iter().enumerate() {
                    let x = block_x * RGTC_BLOCK as usize + texel % RGTC_BLOCK as usize;
                    let y = block_y * RGTC_BLOCK as usize + texel / RGTC_BLOCK as usize;
                    out[(y * row_texels + x) * channels + channel] = *value;
                }
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bgra_becomes_rgba_and_back() {
        let bgra = [1u8, 2, 3, 4, 5, 6, 7, 8];
        let rgba = repack(&BGRA8, &RGBA8, &bgra);
        assert_eq!(rgba, [3, 2, 1, 4, 7, 6, 5, 8]);
        assert_eq!(repack(&RGBA8, &BGRA8, &rgba), bgra);
    }

    #[test]
    fn x_channels_read_as_one() {
        assert_eq!(repack(&BGRX8, &RGBA8, &[1, 2, 3, 99]), [3, 2, 1, 255]);
        assert_eq!(repack(&RGBA8, &XRGB8, &[10, 20, 30, 40]), [255, 10, 20, 30]);
    }

    #[test]
    fn packed_16_bit_formats_round_trip_through_rgba8() {
        // Red full, green half, blue zero, alpha set.
        let pixel: u16 = (1 << 15) | (31 << 10) | (16 << 5);
        let rgba = repack(&B5G5R5A1, &RGBA8, &pixel.to_le_bytes());
        assert_eq!(rgba, [255, 132, 0, 255]);
        assert_eq!(repack(&RGBA8, &B5G5R5A1, &rgba), pixel.to_le_bytes());
        let pixel: u16 = (0xf << 12) | (0x8 << 8) | (0x4 << 4) | 0x1;
        let rgba = repack(&B4G4R4A4, &RGBA8, &pixel.to_le_bytes());
        assert_eq!(rgba, [0x88, 0x44, 0x11, 0xff]);
        assert_eq!(repack(&RGBA8, &B4G4R4A4, &rgba), pixel.to_le_bytes());
        let pixel: u16 = (31 << 11) | (63 << 5);
        assert_eq!(
            repack(&B5G6R5, &RGBA8, &pixel.to_le_bytes()),
            [255, 255, 0, 255]
        );
    }

    #[test]
    fn ten_bit_channels_swap_red_and_blue() {
        let pixel: u32 = 0x3ff | (0x200 << 10) | (3 << 30);
        let swapped = repack(&R10G10B10A2, &B10G10R10A2, &pixel.to_le_bytes());
        assert_eq!(
            u32::from_le_bytes(swapped.try_into().unwrap()),
            (0x3ff << 20) | (0x200 << 10) | (3 << 30)
        );
    }

    #[test]
    fn floats_pack_to_halves() {
        let floats: Vec<u8> = [1.0f32, -2.0, 0.5, 65504.0]
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect();
        let halves = repack(&RGBA32_FLOAT, &RGBA16_FLOAT, &floats);
        assert_eq!(halves, [0x00, 0x3c, 0x00, 0xc0, 0x00, 0x38, 0xff, 0x7b]);
        assert_eq!(repack(&RGBA16_FLOAT, &RGBA32_FLOAT, &halves), floats);
        assert_eq!(float_to_half(1.0e-7), 0x0002);
        assert_eq!(half_to_float(0x0002), 1.1920929e-7);
        assert_eq!(float_to_half(1.0e9), 0x7c00);
        assert!(half_to_float(float_to_half(f32::NAN)).is_nan());
    }

    #[test]
    fn integers_truncate_and_sign_extend() {
        let words: Vec<u8> = [0x1_0005u32, 0xffff_fffe, 7, 9]
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect();
        assert_eq!(repack(&RGBA32_UINT, &RGBA8_UINT, &words), [5, 0xfe, 7, 9]);
        assert_eq!(repack(&RGBA32_SINT, &RGBA8_SINT, &words), [5, 0xfe, 7, 9]);
        let back = repack(&RGBA8_SINT, &RGBA32_SINT, &[0xfe, 1, 2, 3]);
        assert_eq!(&back[..4], &(-2i32).to_le_bytes());
    }

    #[test]
    fn depth_words_move_between_gallium_and_gl() {
        let gallium = (0xab_u32 << 24 | 0x12_3456).to_le_bytes();
        let gl = rotate_depth_stencil(&gallium, true);
        assert_eq!(
            u32::from_le_bytes(gl.clone().try_into().unwrap()),
            0x1234_56ab
        );
        assert_eq!(rotate_depth_stencil(&gl, false), gallium);
        let full = depth24_low_to_gl(&0xff_ffffu32.to_le_bytes());
        assert_eq!(full, u32::MAX.to_le_bytes());
        let high = depth24_high_to_gl(&0x8000_0011u32.to_le_bytes());
        assert_eq!(u32::from_le_bytes(high.try_into().unwrap()), 0x8000_0080);
    }

    #[test]
    fn rgtc_blocks_decode_to_their_palettes() {
        // Endpoints 255 and 0, every index 0 except texel 1 at index 1 and texel 2 at index 2.
        let mut block = [255u8, 0, 0, 0, 0, 0, 0, 0];
        block[2] = 0b010_001_000;
        let texels = decode_rgtc(&block, 1, 1, 1, false);
        assert_eq!(&texels[..4], &[255, 0, 218, 255]);
        // first <= second: index 6 is 0 and 7 is 255.
        let block = [10u8, 20, 0b1111_1110, 0b1111_1111, 0xff, 0xff, 0xff, 0xff];
        let texels = decode_rgtc(&block, 1, 1, 1, false);
        assert_eq!(texels[0], 0);
        assert_eq!(texels[1], 255);
        // Signed: -128 is -127.
        let block = [0x80u8, 127, 0, 0, 0, 0, 0, 0];
        assert_eq!(decode_rgtc(&block, 1, 1, 1, true)[0] as i8, -127);
        // Two channels interleave, and a short buffer stops rather than panics.
        let two = decode_rgtc(
            &[255, 0, 0, 0, 0, 0, 0, 0, 7, 0, 0, 0, 0, 0, 0, 0],
            1,
            1,
            2,
            false,
        );
        assert_eq!(&two[..2], &[255, 7]);
        assert_eq!(decode_rgtc(&[1, 2, 3], 2, 2, 1, false).len(), 64);
    }
}
