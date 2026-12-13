//! The vector instructions every backend lowers through its lane engine (`Gen::evex` and its
//! counterparts), classified once here: which operation, on which operands, at which width, under
//! which gate. Legacy SSE, VEX and EVEX encodings of the same operation become the same
//! `EvexForm`, differing only in `gate` (legacy SSE keeps the destination's upper lanes, takes
//! its first source from ModRM.reg and needs aligned memory), vector length and masking.
//!
//! Everything that rearranges bytes without computing on them (unpacks, pshufd and friends,
//! palignr, shufps/shufpd, the immediate blends, movddup/movsldup/movshdup, broadcasts, 128-bit
//! lane permutes and inserts, byte shifts) is one `Shuffle`: per destination 128-bit lane, a
//! 32-entry byte table over two source lanes. Backends implement that once (aarch64 `tbl` of two
//! registers, x86-64 two `pshufb` and `por`, wasm `i8x16.shuffle`) instead of one lowering per
//! instruction. `Cpu::sse`, `Cpu::sse_ext`, `Cpu::exec_vex_vector` and `Cpu::exec_evex` are the
//! definition; every form here has a differential case in `diff_lanes.rs`.

use super::helpers::{EvexForm, EvexKind, VectorGate, VectorOp};
use crate::cpu::decode::{EVEX_OP_FLAG, Insn, VEX_OP_FLAG};

const MAP_0F: u16 = 1;
const MAP_0F38: u16 = 2;
const MAP_0F3A: u16 = 3;
const XMM_BYTES: usize = 16;
/// The most 128-bit lanes a vector has (zmm).
pub(crate) const MAX_LANES: usize = 4;
/// A `Shuffle` table entry that makes its byte zero (any index past 31 does on every backend).
pub(crate) const SHUFFLE_ZERO: u8 = 0x80;
/// Entries below this index the first source lane, the rest the second.
pub(crate) const SHUFFLE_SECOND: u8 = 16;

/// Which instruction operand a `Shuffle` source lane comes from: `First` is `EvexForm::first`
/// (vvvv, or ModRM.reg for legacy SSE), `Second` ModRM.rm or memory.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum ShuffleOperand {
    First,
    Second,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct ShuffleSource {
    pub operand: ShuffleOperand,
    /// 128-bit lane of that operand.
    pub lane: u8,
}

/// Destination lane `i` is `tables[i]` applied to the 32 bytes `sources[i][0]` (indices 0..16)
/// followed by `sources[i][1]` (16..32); `SHUFFLE_ZERO` or any index past 31 gives a zero byte.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Shuffle {
    pub sources: [[ShuffleSource; 2]; MAX_LANES],
    pub tables: [[u8; XMM_BYTES]; MAX_LANES],
}

/// Table indices at or past this select no source byte: a zero (`SHUFFLE_ZERO`).
const SHUFFLE_SOURCE_BYTES: u8 = 2 * SHUFFLE_SECOND;

// The aarch64 backend's `tbl` needs none of these: an index past the table reads zero, and
// loading both sources costs nothing extra there. The x86-64 and wasm backends use them.
impl Shuffle {
    /// Whether table `lane` reads only its first source (so a backend may load just that one).
    #[cfg_attr(
        not(any(target_arch = "x86_64", target_family = "wasm")),
        allow(dead_code)
    )]
    pub fn first_only(&self, lane: usize) -> bool {
        self.tables[lane]
            .iter()
            .all(|&index| !(SHUFFLE_SECOND..SHUFFLE_SOURCE_BYTES).contains(&index))
    }
    /// Whether table `lane` reads only its second source.
    #[cfg_attr(
        not(any(target_arch = "x86_64", target_family = "wasm")),
        allow(dead_code)
    )]
    pub fn second_only(&self, lane: usize) -> bool {
        self.tables[lane]
            .iter()
            .all(|&index| index >= SHUFFLE_SECOND)
    }
    /// Whether table `lane` has a zero byte.
    #[cfg_attr(not(target_family = "wasm"), allow(dead_code))]
    pub fn zeroes(&self, lane: usize) -> bool {
        self.tables[lane]
            .iter()
            .any(|&index| index >= SHUFFLE_SOURCE_BYTES)
    }
}

/// The kind of a shift of every element by an immediate count.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum ElementShift {
    Left,
    RightLogical,
    RightArithmetic,
}

const fn source(operand: ShuffleOperand, lane: u8) -> ShuffleSource {
    ShuffleSource { operand, lane }
}

/// A shuffle whose destination lane `i` reads lane `i` of both operands, with `table(i)`.
fn in_lane(table: impl Fn(usize) -> [u8; XMM_BYTES]) -> Shuffle {
    let mut shuffle = Shuffle {
        sources: [[
            source(ShuffleOperand::First, 0),
            source(ShuffleOperand::Second, 0),
        ]; MAX_LANES],
        tables: [[0; XMM_BYTES]; MAX_LANES],
    };
    for lane in 0..MAX_LANES {
        shuffle.sources[lane] = [
            source(ShuffleOperand::First, lane as u8),
            source(ShuffleOperand::Second, lane as u8),
        ];
        shuffle.tables[lane] = table(lane);
    }
    shuffle
}

/// A shuffle that reads only the second operand, lane by lane (pshufd and other one-source
/// forms): both sources are that lane, so the table only uses indices 16..32.
fn unary_in_lane(table: impl Fn(usize) -> [u8; XMM_BYTES]) -> Shuffle {
    let mut shuffle = in_lane(|lane| table(lane).map(|index| index.saturating_add(SHUFFLE_SECOND)));
    for (lane, sources) in shuffle.sources.iter_mut().enumerate() {
        sources[0] = source(ShuffleOperand::Second, lane as u8);
    }
    shuffle
}

/// Bytes of element `element` (of `1 << element_log2` bytes) of a lane, as table indices.
fn element_bytes(element_log2: u32, element: usize, base: u8) -> impl Iterator<Item = u8> {
    let size = 1usize << element_log2;
    (0..size).map(move |byte| base + (element * size + byte) as u8)
}

/// punpckl*/punpckh*, unpcklps/pd, unpckhps/pd: elements of the low (`high` false) or high half
/// of the first and second source, interleaved first, second.
pub(crate) fn unpack(element_log2: u32, high: bool) -> Shuffle {
    in_lane(|_| {
        let size = 1usize << element_log2;
        let half = XMM_BYTES / size / 2;
        let mut table = [0u8; XMM_BYTES];
        let mut out = 0;
        for pair in 0..half {
            let element = pair + if high { half } else { 0 };
            for base in [0, SHUFFLE_SECOND] {
                for index in element_bytes(element_log2, element, base) {
                    table[out] = index;
                    out += 1;
                }
            }
        }
        table
    })
}

/// pshufd: dword `k` of each lane is dword `order >> 2k & 3` of the source lane.
pub(crate) fn shuffle_dwords(order: u8) -> Shuffle {
    unary_in_lane(|_| {
        let mut table = [0u8; XMM_BYTES];
        for dword in 0..4 {
            let from = (order >> (2 * dword) & 3) as usize;
            for (byte, index) in element_bytes(2, from, 0).enumerate() {
                table[4 * dword + byte] = index;
            }
        }
        table
    })
}

/// pshuflw (`high` false) and pshufhw: the four words of one half picked by `order`, the other
/// half copied.
pub(crate) fn shuffle_words(order: u8, high: bool) -> Shuffle {
    unary_in_lane(|_| {
        let mut table: [u8; XMM_BYTES] = core::array::from_fn(|byte| byte as u8);
        let base = if high { 4 } else { 0 };
        for word in 0..4 {
            let from = base + (order >> (2 * word) & 3) as usize;
            for (byte, index) in element_bytes(1, from, 0).enumerate() {
                table[2 * (base + word) + byte] = index;
            }
        }
        table
    })
}

/// palignr: each lane is the 32 bytes `first:second` (second the low half) shifted right by
/// `count` bytes, zero past the end.
pub(crate) fn align_right(count: u8) -> Shuffle {
    in_lane(|_| {
        core::array::from_fn(|byte| {
            let index = byte + count as usize;
            if index < XMM_BYTES {
                SHUFFLE_SECOND + index as u8
            } else if index < 2 * XMM_BYTES {
                (index - XMM_BYTES) as u8
            } else {
                SHUFFLE_ZERO
            }
        })
    })
}

/// shufps: dwords 0 and 1 of each lane from the first source, 2 and 3 from the second, picked by
/// `order` (the same for every lane).
pub(crate) fn shuffle_singles(order: u8) -> Shuffle {
    in_lane(|_| {
        let mut table = [0u8; XMM_BYTES];
        for dword in 0..4 {
            let from = (order >> (2 * dword) & 3) as usize;
            let base = if dword < 2 { 0 } else { SHUFFLE_SECOND };
            for (byte, index) in element_bytes(2, from, base).enumerate() {
                table[4 * dword + byte] = index;
            }
        }
        table
    })
}

/// shufpd: quadword 0 of lane `i` from the first source, quadword 1 from the second, each picked
/// by its own bit of `order` (bits `2i` and `2i + 1`).
pub(crate) fn shuffle_doubles(order: u8) -> Shuffle {
    in_lane(|lane| {
        let mut table = [0u8; XMM_BYTES];
        for quadword in 0..2 {
            let from = (order >> (2 * lane + quadword) & 1) as usize;
            let base = if quadword == 0 { 0 } else { SHUFFLE_SECOND };
            for (byte, index) in element_bytes(3, from, base).enumerate() {
                table[8 * quadword + byte] = index;
            }
        }
        table
    })
}

/// The immediate blends: element `k` of lane `i` from the second source where bit
/// `k + i * per_lane_bits` of `mask` is set (`per_lane_bits` 0 when every lane reuses the
/// same bits, as vpblendw does), else from the first.
pub(crate) fn blend(element_log2: u32, mask: u8, per_lane_bits: u32) -> Shuffle {
    in_lane(|lane| {
        let elements = XMM_BYTES >> element_log2;
        let mut table = [0u8; XMM_BYTES];
        for element in 0..elements {
            let bit = element as u32 + lane as u32 * per_lane_bits;
            let base = if bit < 8 && mask >> bit & 1 == 1 {
                SHUFFLE_SECOND
            } else {
                0
            };
            for (byte, index) in element_bytes(element_log2, element, base).enumerate() {
                table[(element << element_log2) + byte] = index;
            }
        }
        table
    })
}

/// movddup (`element_log2` 3, `odd` false), movsldup (2, false), movshdup (2, true): the even
/// (or odd) element of each pair in both.
pub(crate) fn duplicate(element_log2: u32, odd: bool) -> Shuffle {
    unary_in_lane(|_| {
        let size = 1usize << element_log2;
        core::array::from_fn(|byte| {
            let element = byte / size;
            let from = (element & !1) + odd as usize;
            (from * size + byte % size) as u8
        })
    })
}

/// psrldq (`right`) and pslldq of each lane by `count` bytes.
pub(crate) fn shift_bytes(count: u8, right: bool) -> Shuffle {
    unary_in_lane(|_| {
        core::array::from_fn(|byte| {
            let from = if right {
                byte as i32 + count as i32
            } else {
                byte as i32 - count as i32
            };
            if (0..XMM_BYTES as i32).contains(&from) {
                from as u8
            } else {
                // `unary_in_lane` adds 16, which keeps this past 31
                SHUFFLE_ZERO
            }
        })
    })
}

/// The element of `element_log2` at the bottom of the second source's lane 0, in every element
/// of every lane (vpbroadcast*, vbroadcastss/sd, movddup of a register is not this).
pub(crate) fn broadcast(element_log2: u32) -> Shuffle {
    let mut shuffle = unary_in_lane(|_| {
        let size = 1usize << element_log2;
        core::array::from_fn(|byte| (byte % size) as u8)
    });
    shuffle.sources = [[source(ShuffleOperand::Second, 0); 2]; MAX_LANES];
    shuffle
}

/// vbroadcasti128/vbroadcastf128: the second source's lane 0 in every lane.
pub(crate) fn broadcast_lane() -> Shuffle {
    let mut shuffle = broadcast(4);
    shuffle.tables = [core::array::from_fn(|byte| SHUFFLE_SECOND + byte as u8); MAX_LANES];
    shuffle
}

/// vpermq/vpermpd with an immediate (256 bits): quadword `k` of the destination is quadword
/// `order >> 2k & 3` of the second source, across lanes.
pub(crate) fn permute_quadwords(order: u8) -> Shuffle {
    let mut shuffle = in_lane(|_| [0; XMM_BYTES]);
    for lane in 0..2 {
        let low = (order >> (4 * lane) & 3) as usize;
        let high = (order >> (4 * lane + 2) & 3) as usize;
        shuffle.sources[lane] = [
            source(ShuffleOperand::Second, (low / 2) as u8),
            source(ShuffleOperand::Second, (high / 2) as u8),
        ];
        let mut table = [0u8; XMM_BYTES];
        for (byte, index) in element_bytes(3, low % 2, 0).enumerate() {
            table[byte] = index;
        }
        for (byte, index) in element_bytes(3, high % 2, SHUFFLE_SECOND).enumerate() {
            table[8 + byte] = index;
        }
        shuffle.tables[lane] = table;
    }
    shuffle
}

/// vperm2i128/vperm2f128: destination lane `i` is lane `control >> 4i & 1` of the first
/// (`control >> 4i & 2` clear) or second source, or zero when `control >> 4i & 8` is set.
pub(crate) fn permute_lanes(control: u8) -> Shuffle {
    let mut shuffle = in_lane(|_| [0; XMM_BYTES]);
    for lane in 0..2 {
        let nibble = control >> (4 * lane);
        let operand = if nibble & 2 == 0 {
            ShuffleOperand::First
        } else {
            ShuffleOperand::Second
        };
        shuffle.sources[lane] = [source(operand, nibble & 1); 2];
        shuffle.tables[lane] = if nibble & 8 != 0 {
            [SHUFFLE_ZERO; XMM_BYTES]
        } else {
            core::array::from_fn(|byte| byte as u8)
        };
    }
    shuffle
}

/// vinserti128/vinsertf128: the first source with lane `lane` replaced by the second's lane 0.
pub(crate) fn insert_lane(lane: u8) -> Shuffle {
    let mut shuffle = in_lane(|_| core::array::from_fn(|byte| byte as u8));
    shuffle.sources[lane as usize] = [source(ShuffleOperand::Second, 0); 2];
    shuffle
}

/// The lane-wise integer operations that read two vector operands and write a vector, by their
/// map and opcode with the 66 prefix, the same for legacy SSE, VEX and EVEX: the operation, its
/// lane width (`VectorOp` documents what each means by it), the element size a write mask
/// applies to, and the EVEX.W that encoding needs (`None`: either).
fn lane_wise(map: u16, opcode: u8) -> Option<(VectorOp, u32, u32, Option<bool>)> {
    use VectorOp::*;
    let same = |op, log2| Some((op, log2, log2, None));
    let w0 = |op, log2, element| Some((op, log2, element, Some(false)));
    let w1 = |op, log2, element| Some((op, log2, element, Some(true)));
    match (map, opcode) {
        (MAP_0F, 0x63) => same(PackSigned, 1).map(|(op, log2, _, w)| (op, log2, 0, w)),
        (MAP_0F, 0x67) => same(PackUnsigned, 1).map(|(op, log2, _, w)| (op, log2, 0, w)),
        (MAP_0F, 0x6b) => w0(PackSigned, 2, 1),
        (MAP_0F38, 0x2b) => w0(PackUnsigned, 2, 1),
        (MAP_0F, 0xd5) => same(MultiplyLow, 1),
        (MAP_0F38, 0x40) => w0(MultiplyLow, 2, 2),
        (MAP_0F, 0xe5) => same(MultiplyHighSigned, 1),
        (MAP_0F, 0xe4) => same(MultiplyHighUnsigned, 1),
        (MAP_0F, 0xf4) => w1(MultiplyEvenUnsigned, 3, 3),
        (MAP_0F38, 0x28) => w1(MultiplyEvenSigned, 3, 3),
        (MAP_0F, 0xf5) => same(MultiplyAddWords, 2).map(|(op, log2, _, w)| (op, log2, 2, w)),
        (MAP_0F, 0xd8) => same(SubtractSaturateUnsigned, 0),
        (MAP_0F, 0xd9) => same(SubtractSaturateUnsigned, 1),
        (MAP_0F, 0xe8) => same(SubtractSaturateSigned, 0),
        (MAP_0F, 0xe9) => same(SubtractSaturateSigned, 1),
        (MAP_0F, 0xdc) => same(AddSaturateUnsigned, 0),
        (MAP_0F, 0xdd) => same(AddSaturateUnsigned, 1),
        (MAP_0F, 0xec) => same(AddSaturateSigned, 0),
        (MAP_0F, 0xed) => same(AddSaturateSigned, 1),
        (MAP_0F, 0xe0) => same(Average, 0),
        (MAP_0F, 0xe3) => same(Average, 1),
        (MAP_0F, 0xea) => same(MinSigned, 1),
        (MAP_0F, 0xee) => same(MaxSigned, 1),
        (MAP_0F38, 0x38) => same(MinSigned, 0),
        (MAP_0F38, 0x39) => w0(MinSigned, 2, 2),
        (MAP_0F38, 0x3a) => same(MinUnsigned, 1),
        (MAP_0F38, 0x3b) => w0(MinUnsigned, 2, 2),
        (MAP_0F38, 0x3c) => same(MaxSigned, 0),
        (MAP_0F38, 0x3d) => w0(MaxSigned, 2, 2),
        (MAP_0F38, 0x3e) => same(MaxUnsigned, 1),
        (MAP_0F38, 0x3f) => w0(MaxUnsigned, 2, 2),
        _ => None,
    }
}

/// Compares that write a vector (legacy and VEX only: EVEX ones write an opmask).
fn vector_compare(map: u16, opcode: u8) -> Option<(VectorOp, u32)> {
    match (map, opcode) {
        (MAP_0F, 0x64..=0x66) => Some((VectorOp::CompareGreater, (opcode - 0x64) as u32)),
        (MAP_0F38, 0x37) => Some((VectorOp::CompareGreater, 3)),
        (MAP_0F38, 0x29) => Some((VectorOp::CompareEqual, 3)),
        _ => None,
    }
}

/// The two-source shuffles without an immediate, with the 66 prefix, and the element size a
/// write mask applies to and EVEX.W.
fn unpack_form(map: u16, opcode: u8) -> Option<(Shuffle, u32, Option<bool>)> {
    if map != MAP_0F {
        return None;
    }
    let (element_log2, high, w) = match opcode {
        0x60 => (0, false, None),
        0x61 => (1, false, None),
        0x62 => (2, false, Some(false)),
        0x6c => (3, false, Some(true)),
        0x68 => (0, true, None),
        0x69 => (1, true, None),
        0x6a => (2, true, Some(false)),
        0x6d => (3, true, Some(true)),
        _ => return None,
    };
    Some((unpack(element_log2, high), element_log2, w))
}

/// The SSE/AVX/AVX-512 floating-point arithmetic `float_form` classifies: 0F 51 and 58-5F.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum FloatOp {
    Add,
    Subtract,
    Multiply,
    Divide,
    SquareRoot,
    Minimum,
    Maximum,
    /// vfmadd/vfmsub/vfnmadd/vfnmsub 132, 213 and 231 (0F38 98-9F, A8-AF, B8-BF): the product
    /// of two operands, negated or not, plus the third, negated or not, with one rounding.
    Fused {
        order: FusedOrder,
        negate_product: bool,
        negate_addend: bool,
    },
    /// cmpps/cmppd/cmpss/cmpsd (0F C2) with its predicate: all ones where it holds, zeros
    /// elsewhere. Run only on operands that are neither NaN nor denormal, where every one of
    /// the 32 VEX predicates is one of eight relations (`CompareRelation`) and raises nothing.
    Compare(CompareRelation),
}

/// What cmpps and friends test once NaNs are out of the way: predicate bits 2:0 (bit 3 only
/// changes what an unordered pair gives, bit 4 whether a quiet NaN signals). `Never` is UNORD
/// and FALSE, `Always` ORD and TRUE.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum CompareRelation {
    Equal,
    Less,
    LessOrEqual,
    Never,
    NotEqual,
    GreaterOrEqual,
    Greater,
    Always,
}

impl CompareRelation {
    fn from_predicate(predicate: u8) -> CompareRelation {
        const RELATIONS: [CompareRelation; 8] = [
            CompareRelation::Equal,
            CompareRelation::Less,
            CompareRelation::LessOrEqual,
            CompareRelation::Never,
            CompareRelation::NotEqual,
            CompareRelation::GreaterOrEqual,
            CompareRelation::Greater,
            CompareRelation::Always,
        ];
        RELATIONS[(predicate & 7) as usize]
    }
}

/// Which operands an FMA multiplies and which it adds, named by the instruction's digits with
/// 1 = ModRM.reg (the destination), 2 = vvvv, 3 = ModRM.rm or memory: 132 is 1 * 3 + 2, 213 is
/// 2 * 1 + 3 and 231 is 2 * 3 + 1.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum FusedOrder {
    First,
    Second,
    Third,
}

impl FloatOp {
    /// Whether the result is rounded, so that it can raise the precision flag and depends on
    /// MXCSR.RC; min and max only select an operand, and compares only test.
    pub fn rounds(self) -> bool {
        !matches!(
            self,
            FloatOp::Minimum | FloatOp::Maximum | FloatOp::Compare(_)
        )
    }
}

/// sqrt/add/mul/sub/min/div/max ps, pd, ss and sd in their legacy SSE, VEX and EVEX encodings,
/// and cmpps/pd/ss/sd in their legacy and VEX ones.
/// A backend computes them on the host's own floating point only inside the domain of
/// `docs/plans/31-host-fpu.md` (and `docs/plans/39-vector-jit.md`, "Floating point"), and runs
/// the instruction in the interpreter otherwise.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct FloatForm {
    pub op: FloatOp,
    pub double: bool,
    /// ss/sd: element 0 alone is computed; the rest of the destination is the first operand's
    /// (legacy: the destination's own, which is the same register).
    pub scalar: bool,
    /// Vector length in bytes (16 for the scalar forms).
    pub bytes: u32,
    pub gate: VectorGate,
}

impl FloatForm {
    pub fn legacy(&self) -> bool {
        self.gate == VectorGate::Sse
    }

    /// log2 of the element size.
    pub fn element_log2(&self) -> u32 {
        if self.double { 3 } else { 2 }
    }

    /// The register of the first source (the destination too for legacy SSE): vvvv, or ModRM.reg.
    /// Unused by the packed square roots, which read ModRM.rm alone.
    pub fn first(&self, insn: &Insn) -> u8 {
        if self.legacy() { insn.reg } else { insn.vex_v }
    }

    /// Bytes the memory operand has: one element for the scalar forms, the vector otherwise.
    pub fn memory_bytes(&self) -> u32 {
        if self.scalar {
            1 << self.element_log2()
        } else {
            self.bytes
        }
    }

    /// Legacy SSE packed forms need a 16-byte aligned memory operand; scalar ones and every VEX
    /// and EVEX form take any alignment.
    pub fn aligned_memory(&self) -> bool {
        self.legacy() && !self.scalar
    }
}

/// MXCSR bits the inline rounding forms need, and the value they need them to have: rounding to
/// nearest-even (RC 0), the precision exception masked (PM) and its flag already set (PE). In
/// the host-exact domain precision is the only flag an operation can raise, so with PE sticky
/// and masked the instruction changes no MXCSR bit, and the backend need not compute exactness.
/// This is the steady state of a process that does floating point: Linux starts each with
/// 0x1f80 and the first inexact result sets PE. Every other mask, DAZ and FTZ are free, since no
/// operand or result inside the domain is denormal, infinite or NaN.
pub(crate) const MXCSR_PRECISION_FLAG: u32 = 1 << 5;
pub(crate) const MXCSR_PRECISION_MASK: u32 = 1 << 12;
pub(crate) const MXCSR_ROUNDING_CONTROL: u32 = 3 << 13;
pub(crate) const MXCSR_HOST_EXACT_BITS: u32 =
    MXCSR_ROUNDING_CONTROL | MXCSR_PRECISION_MASK | MXCSR_PRECISION_FLAG;
pub(crate) const MXCSR_HOST_EXACT: u32 = MXCSR_PRECISION_MASK | MXCSR_PRECISION_FLAG;

/// The domain checks are integer compares on the element's bits shifted left by one, which
/// drops the sign: then zero is 0, the denormals are below `min_normal`, the normals from it up
/// to below `infinity`, and NaNs above `infinity`. Single and double values of both.
pub(crate) const SINGLE_MIN_NORMAL_DOUBLED: u32 = 0x0080_0000 << 1;
pub(crate) const SINGLE_INFINITY_DOUBLED: u32 = 0x7f80_0000 << 1;
pub(crate) const DOUBLE_MIN_NORMAL_DOUBLED: u64 = 0x0010_0000_0000_0000 << 1;
pub(crate) const DOUBLE_INFINITY_DOUBLED: u64 = 0x7ff0_0000_0000_0000 << 1;

/// The `FloatForm` of `insn`, if it is one. EVEX embedded rounding and embedded broadcasts
/// (EVEX.b), masked EVEX scalar forms (whose mask covers element 0 alone, which the lane commit
/// does not do) and the encodings that are #UD (a VEX or EVEX packed square root with vvvv in
/// use, EVEX.W that does not match the element size) are left to the interpreter.
pub(crate) fn float_form(insn: &Insn) -> Option<FloatForm> {
    const VECTOR_LENGTH_RESERVED: u8 = 3;
    let flags = insn.op & (VEX_OP_FLAG | EVEX_OP_FLAG);
    let op = insn.op & !(VEX_OP_FLAG | EVEX_OP_FLAG);
    let (map, opcode) = (op >> 8, (op & 0xff) as u8);
    if map == MAP_0F38 {
        return fused_form(insn, flags, opcode);
    }
    if map != MAP_0F {
        return None;
    }
    let op = match opcode {
        0x51 => FloatOp::SquareRoot,
        0x58 => FloatOp::Add,
        0x59 => FloatOp::Multiply,
        0x5c => FloatOp::Subtract,
        0x5d => FloatOp::Minimum,
        0x5e => FloatOp::Divide,
        0x5f => FloatOp::Maximum,
        // Legacy SSE has predicates 0-7 (the rest are reserved), VEX 0-31; EVEX compares into
        // an opmask, which is left to the interpreter.
        0xc2 if insn.evex => return None,
        0xc2 if (0..if insn.vex { 32 } else { 8 }).contains(&insn.imm) => {
            FloatOp::Compare(CompareRelation::from_predicate(insn.imm as u8))
        }
        _ => return None,
    };
    let (double, scalar) = match prefix_of(insn) {
        Prefix::None => (false, false),
        Prefix::P66 => (true, false),
        Prefix::F3 => (false, true),
        Prefix::F2 => (true, true),
    };
    let unary_packed = op == FloatOp::SquareRoot && !scalar;
    let (gate, bytes) = if insn.evex {
        if flags & EVEX_OP_FLAG == 0
            || insn.evex_b
            || insn.evex_ll == VECTOR_LENGTH_RESERVED
            || (insn.opsize == 8) != double
            || (insn.evex_zeroing && insn.evex_mask == 0)
            || (scalar && insn.evex_mask != 0)
            || (unary_packed && insn.vex_v != 0)
        {
            return None;
        }
        (VectorGate::Avx512, 16 << insn.evex_ll)
    } else if insn.vex {
        if flags & VEX_OP_FLAG == 0 || (unary_packed && insn.vex_v != 0) {
            return None;
        }
        (VectorGate::Avx, if insn.vex_l && !scalar { 32 } else { 16 })
    } else {
        if flags != 0 {
            return None;
        }
        (VectorGate::Sse, XMM_BYTES as u32)
    };
    Some(FloatForm {
        op,
        double,
        scalar,
        bytes: if scalar { XMM_BYTES as u32 } else { bytes },
        gate,
    })
}

/// The FMA forms of `float_form` (VEX and EVEX, 66 prefix, W the element size). vfmaddsub and
/// vfmsubadd (x6, x7), which alternate, are left to the interpreter.
fn fused_form(insn: &Insn, flags: u16, opcode: u8) -> Option<FloatForm> {
    const VECTOR_LENGTH_RESERVED: u8 = 3;
    let order = match opcode >> 4 {
        0x9 => FusedOrder::First,
        0xa => FusedOrder::Second,
        0xb => FusedOrder::Third,
        _ => return None,
    };
    let (negate_product, negate_addend, scalar) = match opcode & 0xf {
        0x8 => (false, false, false),
        0x9 => (false, false, true),
        0xa => (false, true, false),
        0xb => (false, true, true),
        0xc => (true, false, false),
        0xd => (true, false, true),
        0xe => (true, true, false),
        0xf => (true, true, true),
        _ => return None,
    };
    if prefix_of(insn) != Prefix::P66 {
        return None;
    }
    let double = insn.opsize == 8;
    let (gate, bytes) = if insn.evex {
        if flags & EVEX_OP_FLAG == 0
            || insn.evex_b
            || insn.evex_ll == VECTOR_LENGTH_RESERVED
            || (insn.evex_zeroing && insn.evex_mask == 0)
            || (scalar && insn.evex_mask != 0)
        {
            return None;
        }
        (VectorGate::Avx512, 16 << insn.evex_ll)
    } else if insn.vex && flags & VEX_OP_FLAG != 0 {
        (VectorGate::Avx, if insn.vex_l { 32 } else { 16 })
    } else {
        return None;
    };
    Some(FloatForm {
        op: FloatOp::Fused {
            order,
            negate_product,
            negate_addend,
        },
        double,
        scalar,
        bytes: if scalar { XMM_BYTES as u32 } else { bytes },
        gate,
    })
}

/// The scalar floating-point instructions of `scalar_float_form` besides the arithmetic.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum ScalarFloatOp {
    /// ucomiss/ucomisd (`signaling` false) and comiss/comisd: ZF, PF and CF from comparing
    /// element 0 of ModRM.reg with the source, the other arithmetic flags cleared.
    Compare { signaling: bool },
    /// cvtsi2ss/cvtsi2sd: a signed integer of `integer_bytes` into element 0.
    FromInteger,
    /// cvttss2si/cvttsd2si (`truncate`) and cvtss2si/cvtsd2si (MXCSR.RC): element 0 into a
    /// general register of `integer_bytes`.
    ToInteger { truncate: bool },
    /// cvtss2sd.
    Widen,
    /// cvtsd2ss.
    Narrow,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct ScalarFloatForm {
    pub op: ScalarFloatOp,
    /// Whether the floating-point side is a double: the source of `Compare`, `ToInteger` and
    /// `Narrow`, the destination of `FromInteger` and `Widen`.
    pub double: bool,
    /// The general register or integer memory operand's size for the integer conversions.
    pub integer_bytes: u32,
    pub gate: VectorGate,
}

impl ScalarFloatForm {
    pub fn legacy(&self) -> bool {
        self.gate == VectorGate::Sse
    }

    /// Bytes of the memory source operand.
    pub fn memory_bytes(&self) -> u32 {
        match self.op {
            ScalarFloatOp::FromInteger => self.integer_bytes,
            ScalarFloatOp::Widen => 4,
            _ if self.double => 8,
            _ => 4,
        }
    }
}

/// ucomis/comis, cvtsi2ss/sd, cvt(t)ss2si/cvt(t)sd2si, cvtss2sd and cvtsd2ss in their legacy,
/// VEX and EVEX encodings. EVEX.b (embedded rounding or SAE), masked cvtss2sd/cvtsd2ss and the
/// #UD encodings (vvvv in use where it must be 1111) go to the interpreter.
pub(crate) fn scalar_float_form(insn: &Insn) -> Option<ScalarFloatForm> {
    let flags = insn.op & (VEX_OP_FLAG | EVEX_OP_FLAG);
    let op = insn.op & !(VEX_OP_FLAG | EVEX_OP_FLAG);
    let (map, opcode) = (op >> 8, (op & 0xff) as u8);
    if map != MAP_0F {
        return None;
    }
    let prefix = prefix_of(insn);
    let integer_bytes = if insn.opsize == 8 { 8 } else { 4 };
    let (op, double, uses_vvvv) = match (opcode, prefix) {
        (0x2e | 0x2f, Prefix::None | Prefix::P66) => (
            ScalarFloatOp::Compare {
                signaling: opcode == 0x2f,
            },
            prefix == Prefix::P66,
            false,
        ),
        (0x2a, Prefix::F3 | Prefix::F2) => (ScalarFloatOp::FromInteger, prefix == Prefix::F2, true),
        (0x2c | 0x2d, Prefix::F3 | Prefix::F2) => (
            ScalarFloatOp::ToInteger {
                truncate: opcode == 0x2c,
            },
            prefix == Prefix::F2,
            false,
        ),
        (0x5a, Prefix::F3) => (ScalarFloatOp::Widen, true, true),
        (0x5a, Prefix::F2) => (ScalarFloatOp::Narrow, true, true),
        _ => return None,
    };
    let gate = if insn.evex {
        if flags & EVEX_OP_FLAG == 0 || insn.evex_b || insn.evex_mask != 0 || insn.evex_zeroing {
            return None;
        }
        VectorGate::Avx512
    } else if insn.vex {
        if flags & VEX_OP_FLAG == 0 {
            return None;
        }
        VectorGate::Avx
    } else {
        if flags != 0 {
            return None;
        }
        VectorGate::Sse
    };
    if gate != VectorGate::Sse && !uses_vvvv && insn.vex_v != 0 {
        return None;
    }
    Some(ScalarFloatForm {
        op,
        double,
        integer_bytes,
        gate,
    })
}

/// The packed conversions of `convert_form`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum ConvertOp {
    /// cvtdq2ps: dwords to singles.
    IntToSingle,
    /// cvtps2dq (MXCSR.RC) and cvttps2dq (`truncate`): singles to dwords.
    SingleToInt { truncate: bool },
    /// cvtdq2pd: dwords to doubles, the source half as wide.
    IntToDouble,
    /// cvtps2pd: singles to doubles, the source half as wide.
    SingleToDouble,
    /// cvtpd2ps: doubles to singles, the destination half as wide.
    DoubleToSingle,
    /// cvtpd2dq (MXCSR.RC) and cvttpd2dq (`truncate`): doubles to dwords, the destination half
    /// as wide.
    DoubleToInt { truncate: bool },
}

impl ConvertOp {
    /// Whether each source element is half the width of the result's (64-bit chunks of the
    /// source make 128-bit lanes of the destination).
    pub fn widens(self) -> bool {
        matches!(self, ConvertOp::IntToDouble | ConvertOp::SingleToDouble)
    }

    /// Whether each result element is half the width of the source's.
    pub fn narrows(self) -> bool {
        matches!(
            self,
            ConvertOp::DoubleToSingle | ConvertOp::DoubleToInt { .. }
        )
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct ConvertForm {
    pub op: ConvertOp,
    /// Bytes read from ModRM.rm or memory, and bytes written to ModRM.reg (the rest of the
    /// register is zeroed, except past 16 bytes for legacy SSE).
    pub source_bytes: u32,
    pub destination_bytes: u32,
    pub gate: VectorGate,
}

impl ConvertForm {
    pub fn legacy(&self) -> bool {
        self.gate == VectorGate::Sse
    }
}

/// cvtdq2ps, cvt(t)ps2dq, cvtdq2pd, cvtps2pd, cvtpd2ps and cvt(t)pd2dq in their legacy, VEX and
/// EVEX encodings. Write masks, EVEX.b (embedded rounding or broadcast), a vvvv in use (#UD) and
/// an EVEX.W that does not match the element size go to the interpreter.
pub(crate) fn convert_form(insn: &Insn) -> Option<ConvertForm> {
    const VECTOR_LENGTH_RESERVED: u8 = 3;
    let flags = insn.op & (VEX_OP_FLAG | EVEX_OP_FLAG);
    let op = insn.op & !(VEX_OP_FLAG | EVEX_OP_FLAG);
    let (map, opcode) = (op >> 8, (op & 0xff) as u8);
    if map != MAP_0F {
        return None;
    }
    // The operation and whether its double side needs EVEX.W1.
    let (op, wide) = match (opcode, prefix_of(insn)) {
        (0x5b, Prefix::None) => (ConvertOp::IntToSingle, false),
        (0x5b, Prefix::P66) => (ConvertOp::SingleToInt { truncate: false }, false),
        (0x5b, Prefix::F3) => (ConvertOp::SingleToInt { truncate: true }, false),
        (0x5a, Prefix::None) => (ConvertOp::SingleToDouble, false),
        (0x5a, Prefix::P66) => (ConvertOp::DoubleToSingle, true),
        (0xe6, Prefix::F3) => (ConvertOp::IntToDouble, false),
        (0xe6, Prefix::P66) => (ConvertOp::DoubleToInt { truncate: true }, true),
        (0xe6, Prefix::F2) => (ConvertOp::DoubleToInt { truncate: false }, true),
        _ => return None,
    };
    // The width of the wider side.
    let (gate, bytes) = if insn.evex {
        if flags & EVEX_OP_FLAG == 0
            || insn.evex_b
            || insn.evex_mask != 0
            || insn.evex_zeroing
            || insn.evex_ll == VECTOR_LENGTH_RESERVED
            || (insn.opsize == 8) != wide
            || insn.vex_v != 0
        {
            return None;
        }
        (VectorGate::Avx512, 16u32 << insn.evex_ll)
    } else if insn.vex {
        if flags & VEX_OP_FLAG == 0 || insn.vex_v != 0 {
            return None;
        }
        (VectorGate::Avx, if insn.vex_l { 32 } else { 16 })
    } else {
        if flags != 0 {
            return None;
        }
        (VectorGate::Sse, XMM_BYTES as u32)
    };
    let (source_bytes, destination_bytes) = if op.widens() {
        (bytes / 2, bytes)
    } else if op.narrows() {
        (bytes, bytes / 2)
    } else {
        (bytes, bytes)
    };
    Some(ConvertForm {
        op,
        source_bytes,
        destination_bytes,
        gate,
    })
}

/// How the instruction's prefix byte (66, F3, F2 or none) and EVEX.W read for these maps.
#[derive(Clone, Copy, PartialEq)]
enum Prefix {
    None,
    P66,
    F3,
    F2,
}

fn prefix_of(insn: &Insn) -> Prefix {
    // F3 and F2 win over 66, as `Cpu::sse` and the VEX/EVEX pp field read it.
    match (insn.rep, insn.p66) {
        (1, _) => Prefix::F3,
        (2, _) => Prefix::F2,
        (_, true) => Prefix::P66,
        _ => Prefix::None,
    }
}

/// A shuffle with an immediate: its kind, the element size for masking, whether it reads only
/// ModRM.rm (vvvv must then be zero for VEX and EVEX) and the EVEX.W it needs.
struct OneSource {
    kind: EvexKind,
    element_log2: u32,
    unary: bool,
    w: Option<bool>,
}

fn shuffle_kind(shuffle: Shuffle) -> EvexKind {
    EvexKind::Shuffle(shuffle)
}

fn immediate_form(map: u16, opcode: u8, prefix: Prefix, insn: &Insn) -> Option<OneSource> {
    let imm = insn.imm as u8;
    let form = |kind, element_log2, unary, w| {
        Some(OneSource {
            kind,
            element_log2,
            unary,
            w,
        })
    };
    match (map, opcode, prefix) {
        (MAP_0F, 0x70, Prefix::P66) => {
            form(shuffle_kind(shuffle_dwords(imm)), 2, true, Some(false))
        }
        (MAP_0F, 0x70, Prefix::F2) => form(shuffle_kind(shuffle_words(imm, false)), 1, true, None),
        (MAP_0F, 0x70, Prefix::F3) => form(shuffle_kind(shuffle_words(imm, true)), 1, true, None),
        (MAP_0F, 0xc6, Prefix::None) => {
            form(shuffle_kind(shuffle_singles(imm)), 2, false, Some(false))
        }
        (MAP_0F, 0xc6, Prefix::P66) => {
            form(shuffle_kind(shuffle_doubles(imm)), 3, false, Some(true))
        }
        (MAP_0F3A, 0x0f, Prefix::P66) => form(shuffle_kind(align_right(imm)), 0, false, None),
        _ => None,
    }
}

/// The shifts by an immediate in groups 71, 72 and 73 (66 prefix, register operand for legacy
/// and VEX): `Some((kind, element_log2, w))`, where a count past the width became a `Shuffle` to
/// zero (logical) or a shift by width - 1 (arithmetic), and a zero count a copy.
fn shift_form(opcode: u8, group: u8, count: u8) -> Option<(EvexKind, u32, Option<bool>)> {
    let (shift, element_log2, w) = match (opcode, group) {
        (0x71, 2) => (ElementShift::RightLogical, 1, None),
        (0x71, 4) => (ElementShift::RightArithmetic, 1, None),
        (0x71, 6) => (ElementShift::Left, 1, None),
        (0x72, 2) => (ElementShift::RightLogical, 2, Some(false)),
        (0x72, 4) => (ElementShift::RightArithmetic, 2, Some(false)),
        (0x72, 6) => (ElementShift::Left, 2, Some(false)),
        (0x73, 2) => (ElementShift::RightLogical, 3, Some(true)),
        (0x73, 6) => (ElementShift::Left, 3, Some(true)),
        (0x73, 3 | 7) => {
            // psrldq/pslldq move whole bytes; EVEX gives them no write mask.
            let shuffle = shift_bytes(count.min(XMM_BYTES as u8), group == 3);
            return Some((EvexKind::Shuffle(shuffle), 0, None));
        }
        _ => return None,
    };
    let bits = 8u32 << element_log2;
    let kind = if count == 0 {
        EvexKind::Shuffle(unary_in_lane(|_| core::array::from_fn(|byte| byte as u8)))
    } else if count as u32 >= bits {
        match shift {
            ElementShift::RightArithmetic => EvexKind::Shift {
                shift,
                element_log2,
                count: (bits - 1) as u8,
            },
            _ => EvexKind::Shuffle(unary_in_lane(|_| [SHUFFLE_ZERO; XMM_BYTES])),
        }
    } else {
        EvexKind::Shift {
            shift,
            element_log2,
            count,
        }
    };
    Some((kind, element_log2, w))
}

/// `Some` for a legacy-SSE instruction (66, F3 or F2 0F, 0F 38, 0F 3A, no VEX or EVEX) the lane
/// engine lowers that `vector_alu`, `vector_shift`, `partial_move` and `whole_vector` would not
/// already take first, or that it lowers better: lane-wise arithmetic, packs and unpacks,
/// compares into a vector, shuffles, blends, shifts by an immediate, the float logic and
/// unpacks, and pabs*. Memory operands are 16 bytes and must be 16-byte aligned (`#GP`
/// otherwise), which the backends check; `aligned` is set for that.
pub(crate) fn legacy_form(insn: &Insn) -> Option<EvexForm> {
    if insn.vex || insn.evex || insn.op & (VEX_OP_FLAG | EVEX_OP_FLAG) != 0 {
        return None;
    }
    let (map, opcode) = (insn.op >> 8, (insn.op & 0xff) as u8);
    let prefix = prefix_of(insn);
    let register = insn.md == 3;
    let shift_group = map == MAP_0F && matches!(opcode, 0x71..=0x73);
    let build = |kind, element_log2| {
        Some(EvexForm {
            kind,
            bytes: XMM_BYTES as u32,
            memory_bytes: XMM_BYTES as u32,
            element_log2,
            gate: VectorGate::Sse,
            shift_group,
        })
    };
    if prefix == Prefix::P66 {
        if let Some((op, lane_log2, element_log2, _)) = lane_wise(map, opcode) {
            return build(EvexKind::Alu { op, lane_log2 }, element_log2);
        }
        if let Some((op, lane_log2)) = vector_compare(map, opcode) {
            return build(EvexKind::Alu { op, lane_log2 }, lane_log2);
        }
        if let Some((shuffle, element_log2, _)) = unpack_form(map, opcode) {
            return build(EvexKind::Shuffle(shuffle), element_log2);
        }
        if map == MAP_0F && matches!(opcode, 0x71 | 0x72) && register {
            let (kind, element_log2, _) = shift_form(opcode, insn.reg & 7, insn.imm as u8)?;
            return build(kind, element_log2);
        }
        if map == MAP_0F38 && matches!(opcode, 0x1c..=0x1e) {
            let lane_log2 = (opcode - 0x1c) as u32;
            return build(EvexKind::Absolute { lane_log2 }, lane_log2);
        }
        match (map, opcode) {
            // pblendw, blendps, blendpd
            (MAP_0F3A, 0x0e) => return build(EvexKind::Shuffle(blend(1, insn.imm as u8, 0)), 1),
            (MAP_0F3A, 0x0c) => return build(EvexKind::Shuffle(blend(2, insn.imm as u8, 0)), 2),
            (MAP_0F3A, 0x0d) => return build(EvexKind::Shuffle(blend(3, insn.imm as u8, 0)), 3),
            _ => {}
        }
    }
    if map == MAP_0F && matches!(prefix, Prefix::None | Prefix::P66) {
        let double = prefix == Prefix::P66;
        let element_log2 = if double { 3 } else { 2 };
        match opcode {
            // andps/andpd, andnps/andnpd, orps/orpd, xorps/xorpd: bitwise, so exact
            0x54 => {
                return build(
                    EvexKind::Alu {
                        op: VectorOp::And,
                        lane_log2: 0,
                    },
                    element_log2,
                );
            }
            0x55 => {
                return build(
                    EvexKind::Alu {
                        op: VectorOp::AndNot,
                        lane_log2: 0,
                    },
                    element_log2,
                );
            }
            0x56 => {
                return build(
                    EvexKind::Alu {
                        op: VectorOp::Or,
                        lane_log2: 0,
                    },
                    element_log2,
                );
            }
            0x57 => {
                return build(
                    EvexKind::Alu {
                        op: VectorOp::Xor,
                        lane_log2: 0,
                    },
                    element_log2,
                );
            }
            // unpcklps/pd, unpckhps/pd
            0x14 | 0x15 => {
                return build(
                    EvexKind::Shuffle(unpack(element_log2, opcode == 0x15)),
                    element_log2,
                );
            }
            _ => {}
        }
    }
    if map == MAP_0F && prefix == Prefix::F3 && matches!(opcode, 0x12 | 0x16) {
        return build(EvexKind::Shuffle(duplicate(2, opcode == 0x16)), 2);
    }
    // movddup of a register (its memory form reads 8 bytes, with no alignment rule)
    if map == MAP_0F && prefix == Prefix::F2 && opcode == 0x12 && register {
        return build(EvexKind::Shuffle(duplicate(3, false)), 3);
    }
    let one = immediate_form(map, opcode, prefix, insn)?;
    build(one.kind, one.element_log2)
}

/// `Some` for a VEX-encoded (AVX, AVX2) instruction of the lane engine beyond what
/// `helpers::vex_form` has: the forms of `legacy_form` at 128 and 256 bits with vvvv as first
/// source (and as destination of the shifts by an immediate), plus the AVX2 broadcasts,
/// vpblendd, vpermq/vpermpd, vperm2i128/vperm2f128 and vinserti128/vinsertf128.
pub(crate) fn vex_lane_form(insn: &Insn) -> Option<EvexForm> {
    if !insn.vex || insn.evex {
        return None;
    }
    let op = insn.op & !VEX_OP_FLAG;
    let (map, opcode) = (op >> 8, (op & 0xff) as u8);
    let prefix = prefix_of(insn);
    let wide = insn.opsize == 8;
    let bytes = if insn.vex_l { 32 } else { 16 };
    let register = insn.md == 3;
    let no_vvvv = insn.vex_v == 0;
    let shift_group = map == MAP_0F && matches!(opcode, 0x71..=0x73);
    let build = |kind, element_log2, memory_bytes| {
        Some(EvexForm {
            kind,
            bytes,
            memory_bytes,
            element_log2,
            gate: VectorGate::Avx,
            shift_group,
        })
    };
    let full = bytes;
    if prefix == Prefix::P66 {
        if let Some((op, lane_log2, element_log2, _)) = lane_wise(map, opcode) {
            return build(EvexKind::Alu { op, lane_log2 }, element_log2, full);
        }
        if let Some((op, lane_log2)) = vector_compare(map, opcode) {
            return build(EvexKind::Alu { op, lane_log2 }, lane_log2, full);
        }
        if let Some((shuffle, element_log2, _)) = unpack_form(map, opcode) {
            return build(EvexKind::Shuffle(shuffle), element_log2, full);
        }
        if map == MAP_0F && matches!(opcode, 0x71..=0x73) && register {
            let (kind, element_log2, _) = shift_form(opcode, insn.reg & 7, insn.imm as u8)?;
            return build(kind, element_log2, full);
        }
        if map == MAP_0F38 && matches!(opcode, 0x1c..=0x1e) && no_vvvv {
            let lane_log2 = (opcode - 0x1c) as u32;
            return build(EvexKind::Absolute { lane_log2 }, lane_log2, full);
        }
        let imm = insn.imm as u8;
        match (map, opcode) {
            (MAP_0F3A, 0x0e) => return build(EvexKind::Shuffle(blend(1, imm, 0)), 1, full),
            (MAP_0F3A, 0x0c) => return build(EvexKind::Shuffle(blend(2, imm, 4)), 2, full),
            (MAP_0F3A, 0x0d) => return build(EvexKind::Shuffle(blend(3, imm, 2)), 3, full),
            // vpblendd
            (MAP_0F3A, 0x02) if !wide => {
                return build(EvexKind::Shuffle(blend(2, imm, 4)), 2, full);
            }
            // vpermq, vpermpd (256 bits only)
            (MAP_0F3A, 0x00 | 0x01) if wide && insn.vex_l && no_vvvv => {
                return build(EvexKind::Shuffle(permute_quadwords(imm)), 3, full);
            }
            // vperm2f128, vperm2i128
            (MAP_0F3A, 0x06 | 0x46) if !wide && insn.vex_l => {
                return build(EvexKind::Shuffle(permute_lanes(imm)), 4, full);
            }
            // vinsertf128, vinserti128: a 16-byte second source
            (MAP_0F3A, 0x18 | 0x38) if !wide && insn.vex_l => {
                return build(EvexKind::Shuffle(insert_lane(imm & 1)), 4, 16);
            }
            // vpbroadcastb/w/d/q and vbroadcastss from xmm or memory, vbroadcastsd from xmm or
            // memory (256 bits only), vbroadcastf128/vbroadcasti128 from memory: the memory operand is the
            // element
            (MAP_0F38, 0x78 | 0x79 | 0x58 | 0x59 | 0x18 | 0x19 | 0x1a | 0x5a)
                if !wide && no_vvvv =>
            {
                let element_log2 = match opcode {
                    0x78 => 0,
                    0x79 => 1,
                    0x58 | 0x18 => 2,
                    0x59 | 0x19 => 3,
                    _ => 4,
                };
                if matches!(opcode, 0x19 | 0x1a | 0x5a) && !insn.vex_l {
                    return None;
                }
                if matches!(opcode, 0x1a | 0x5a) && register {
                    return None;
                }
                let shuffle = if element_log2 == 4 {
                    broadcast_lane()
                } else {
                    broadcast(element_log2)
                };
                return build(
                    EvexKind::Shuffle(shuffle),
                    element_log2.min(3),
                    1 << element_log2,
                );
            }
            _ => {}
        }
    }
    if map == MAP_0F && matches!(prefix, Prefix::None | Prefix::P66) {
        let element_log2 = if prefix == Prefix::P66 { 3 } else { 2 };
        let kind = match opcode {
            0x54 => Some(VectorOp::And),
            0x55 => Some(VectorOp::AndNot),
            0x56 => Some(VectorOp::Or),
            0x57 => Some(VectorOp::Xor),
            _ => None,
        };
        if let Some(op) = kind {
            return build(EvexKind::Alu { op, lane_log2: 0 }, element_log2, full);
        }
        if matches!(opcode, 0x14 | 0x15) {
            return build(
                EvexKind::Shuffle(unpack(element_log2, opcode == 0x15)),
                element_log2,
                full,
            );
        }
    }
    if map == MAP_0F && prefix == Prefix::F3 && matches!(opcode, 0x12 | 0x16) && no_vvvv {
        return build(EvexKind::Shuffle(duplicate(2, opcode == 0x16)), 2, full);
    }
    // vmovddup: the 128-bit memory form reads 8 bytes, the 256-bit one 32
    if map == MAP_0F
        && prefix == Prefix::F2
        && opcode == 0x12
        && no_vvvv
        && (register || insn.vex_l)
    {
        return build(EvexKind::Shuffle(duplicate(3, false)), 3, full);
    }
    let one = immediate_form(map, opcode, prefix, insn)?;
    if one.unary && !no_vvvv {
        return None;
    }
    build(one.kind, one.element_log2, full)
}

/// `Some` for an EVEX-encoded instruction of the lane engine beyond what `helpers::evex_form`
/// has: the integer forms of `legacy_form` that keep their meaning under EVEX (compares write an
/// opmask there and are not included), with the EVEX.W each needs, write masks of the element
/// size, and a full-vector memory operand (no embedded broadcast, which `evex_form` already
/// refused).
pub(crate) fn evex_lane_form(insn: &Insn, bytes: u32) -> Option<EvexForm> {
    let op = insn.op & !EVEX_OP_FLAG;
    let (map, opcode) = (op >> 8, (op & 0xff) as u8);
    let prefix = prefix_of(insn);
    let wide = insn.opsize == 8;
    let register = insn.md == 3;
    let no_vvvv = insn.vex_v == 0;
    let masked = insn.evex_mask != 0;
    if insn.evex_zeroing && !masked {
        return None;
    }
    let w_ok = |w: Option<bool>| w.is_none_or(|w| w == wide);
    let shift_group = map == MAP_0F && matches!(opcode, 0x71..=0x73);
    let build = |kind, element_log2| {
        Some(EvexForm {
            kind,
            bytes,
            memory_bytes: bytes,
            element_log2,
            gate: VectorGate::Avx512,
            shift_group,
        })
    };
    if prefix == Prefix::P66 {
        if let Some((op, lane_log2, element_log2, w)) = lane_wise(map, opcode) {
            return if w_ok(w) {
                build(EvexKind::Alu { op, lane_log2 }, element_log2)
            } else {
                None
            };
        }
        if let Some((shuffle, element_log2, w)) = unpack_form(map, opcode) {
            return if w_ok(w) {
                build(EvexKind::Shuffle(shuffle), element_log2)
            } else {
                None
            };
        }
        if map == MAP_0F && matches!(opcode, 0x71..=0x73) {
            // The destination is vvvv; group 72 /0 and /1 are vprord/vprold, not lowered here.
            let group = insn.reg & 7;
            let (kind, element_log2, w) = shift_form(opcode, group, insn.imm as u8)?;
            if opcode == 0x73 && matches!(group, 3 | 7) && masked {
                return None;
            }
            return if w_ok(w) {
                build(kind, element_log2)
            } else {
                None
            };
        }
        if map == MAP_0F38 && matches!(opcode, 0x1c..=0x1e) && no_vvvv {
            let lane_log2 = (opcode - 0x1c) as u32;
            if opcode == 0x1e && wide {
                return None;
            }
            return build(EvexKind::Absolute { lane_log2 }, lane_log2);
        }
        if map == MAP_0F38
            && matches!(opcode, 0x78 | 0x79 | 0x58 | 0x59 | 0x18 | 0x19)
            && no_vvvv
            && register
        {
            let (element_log2, w) = match opcode {
                0x78 => (0, None),
                0x79 => (1, None),
                0x58 | 0x18 => (2, Some(false)),
                _ => (3, Some(true)),
            };
            if opcode == 0x19 && bytes == 16 {
                return None;
            }
            return if w_ok(w) {
                build(EvexKind::Shuffle(broadcast(element_log2)), element_log2)
            } else {
                None
            };
        }
    }
    if map == MAP_0F
        && matches!(prefix, Prefix::None | Prefix::P66)
        && matches!(opcode, 0x14 | 0x15)
    {
        let double = prefix == Prefix::P66;
        if wide != double {
            return None;
        }
        let element_log2 = if double { 3 } else { 2 };
        return build(
            EvexKind::Shuffle(unpack(element_log2, opcode == 0x15)),
            element_log2,
        );
    }
    if map == MAP_0F && prefix == Prefix::F3 && matches!(opcode, 0x12 | 0x16) && no_vvvv && !wide {
        return build(EvexKind::Shuffle(duplicate(2, opcode == 0x16)), 2);
    }
    if map == MAP_0F
        && prefix == Prefix::F2
        && opcode == 0x12
        && no_vvvv
        && wide
        && (register || bytes > 16)
    {
        return build(EvexKind::Shuffle(duplicate(3, false)), 3);
    }
    let one = immediate_form(map, opcode, prefix, insn)?;
    // vshufpd and the shufps with EVEX number their immediate bits per lane the same way as
    // VEX; vpalignr has no write-mask element of its own beyond bytes.
    if (one.unary && !no_vvvv) || !w_ok(one.w) {
        return None;
    }
    build(one.kind, one.element_log2)
}

/// Whether an instruction leaves every vector register alone, so a backend's vector register
/// cache (`emit::VectorCache` and the x86-64 and wasm ones) may stay across it: the one-byte opcodes and the 0F general-register ones compilers put inside vector
/// loops. Anything else that the cache does not see (fxrstor, xrstor, ldmxcsr-free helpers,
/// the vector forms compiled without the cache) empties it.
pub(crate) fn leaves_vector_registers_alone(insn: &Insn) -> bool {
    const MAP_SHIFT: u32 = 8;
    const MAP_ONE_BYTE: u16 = 0;
    const MAP_0F: u16 = 1;
    if insn.op & (VEX_OP_FLAG | EVEX_OP_FLAG) != 0 {
        return false;
    }
    let opcode = insn.op & 0xff;
    match insn.op >> MAP_SHIFT {
        MAP_ONE_BYTE => true,
        // cmov, jcc, setcc, cpuid, bt/bts/btr/btc, shld/shrd, imul, cmpxchg, movzx, popcnt,
        // bsf/bsr, movsx, xadd, bswap, nop r/m
        MAP_0F => matches!(
            opcode,
            0x1f | 0x40..=0x4f
                | 0x80..=0x9f
                | 0xa2..=0xa5
                | 0xab..=0xad
                | 0xaf..=0xb3
                | 0xb6..=0xbf
                | 0xc0
                | 0xc1
                | 0xc8..=0xcf
        ),
        _ => false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn apply(shuffle: &Shuffle, lanes: usize, first: &[u8], second: &[u8]) -> Vec<u8> {
        let mut out = Vec::new();
        for lane in 0..lanes {
            let pick = |source: ShuffleSource| {
                let operand = match source.operand {
                    ShuffleOperand::First => first,
                    ShuffleOperand::Second => second,
                };
                let start = source.lane as usize * XMM_BYTES;
                operand[start..start + XMM_BYTES].to_vec()
            };
            let both = [
                pick(shuffle.sources[lane][0]),
                pick(shuffle.sources[lane][1]),
            ]
            .concat();
            for &index in &shuffle.tables[lane] {
                out.push(if index < 32 { both[index as usize] } else { 0 });
            }
        }
        out
    }

    fn numbered(base: u8, lanes: usize) -> Vec<u8> {
        (0..lanes * XMM_BYTES)
            .map(|byte| base + byte as u8)
            .collect()
    }

    #[test]
    fn unpacks_interleave_the_halves() {
        let (a, b) = (numbered(0, 1), numbered(0x80, 1));
        let low = apply(&unpack(0, false), 1, &a, &b);
        assert_eq!(&low[..4], &[0, 0x80, 1, 0x81]);
        let high = apply(&unpack(2, true), 1, &a, &b);
        assert_eq!(&high[..8], &[8, 9, 10, 11, 0x88, 0x89, 0x8a, 0x8b]);
        let quadwords = apply(&unpack(3, false), 1, &a, &b);
        assert_eq!(quadwords, [&a[..8], &b[..8]].concat());
    }

    #[test]
    fn pshufd_palignr_and_shufps_pick_the_documented_bytes() {
        let (a, b) = (numbered(0, 2), numbered(0x80, 2));
        // pshufd 0x1b reverses the dwords of each lane of the source (the second operand)
        let reversed = apply(&shuffle_dwords(0x1b), 2, &a, &b);
        assert_eq!(&reversed[..4], &[0x8c, 0x8d, 0x8e, 0x8f]);
        assert_eq!(&reversed[16..20], &[0x9c, 0x9d, 0x9e, 0x9f]);
        // palignr 4: bytes 4..16 of the second source, then 0..4 of the first
        let aligned = apply(&align_right(4), 1, &a, &b);
        assert_eq!(&aligned[..2], &[0x84, 0x85]);
        assert_eq!(&aligned[12..], &[0, 1, 2, 3]);
        assert!(
            apply(&align_right(32), 1, &a, &b)
                .iter()
                .all(|&byte| byte == 0)
        );
        // shufps 0x4e: dwords 2, 3 of the first, then 0, 1 of the second
        let singles = apply(&shuffle_singles(0x4e), 1, &a, &b);
        assert_eq!(singles[0], 8);
        assert_eq!(singles[8], 0x80);
    }

    #[test]
    fn cross_lane_forms_pick_the_documented_lanes() {
        let (a, b) = (numbered(0, 2), numbered(0x80, 2));
        // vpermq 0x4e swaps the lanes
        let swapped = apply(&permute_quadwords(0x4e), 2, &a, &b);
        assert_eq!(swapped, [&b[16..], &b[..16]].concat());
        // vperm2i128 0x31: lane 1 of the first, then lane 1 of the second
        let permuted = apply(&permute_lanes(0x31), 2, &a, &b);
        assert_eq!(permuted, [&a[16..], &b[16..]].concat());
        assert!(
            apply(&permute_lanes(0x88), 2, &a, &b)
                .iter()
                .all(|&byte| byte == 0)
        );
        let inserted = apply(&insert_lane(1), 2, &a, &b);
        assert_eq!(inserted, [&a[..16], &b[..16]].concat());
        let broadcast_words = apply(&broadcast(1), 2, &a, &b);
        assert!(broadcast_words.chunks(2).all(|word| word == [0x80, 0x81]));
    }

    #[test]
    fn byte_shifts_blends_and_duplicates() {
        let (a, b) = (numbered(0, 1), numbered(0x80, 1));
        let right = apply(&shift_bytes(3, true), 1, &a, &b);
        assert_eq!(&right[..1], &[0x83]);
        assert_eq!(&right[13..], &[0, 0, 0]);
        let left = apply(&shift_bytes(15, false), 1, &a, &b);
        assert_eq!(left[15], 0x80);
        assert!(left[..15].iter().all(|&byte| byte == 0));
        let blended = apply(&blend(2, 0b0101, 0), 1, &a, &b);
        assert_eq!(
            [blended[0], blended[4], blended[8], blended[12]],
            [0x80, 4, 0x88, 12]
        );
        let odd = apply(&duplicate(2, true), 1, &a, &b);
        assert_eq!(&odd[..8], &[0x84, 0x85, 0x86, 0x87, 0x84, 0x85, 0x86, 0x87]);
    }
}
