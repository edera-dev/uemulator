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
#[cfg(target_arch = "aarch64")]
use super::helpers::{WholeVectorOp, whole_vector};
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
// loading both sources costs nothing extra there. The x86-64 backend looks for one instruction per
// table instead (`emit_x64/lane_operations.rs`). The wasm backend uses them.
impl Shuffle {
    /// Whether table `lane` reads only its first source (so a backend may load just that one).
    #[cfg_attr(not(target_family = "wasm"), allow(dead_code))]
    pub fn first_only(&self, lane: usize) -> bool {
        self.tables[lane]
            .iter()
            .all(|&index| !(SHUFFLE_SECOND..SHUFFLE_SOURCE_BYTES).contains(&index))
    }
    /// Whether table `lane` reads only its second source.
    #[cfg_attr(not(target_family = "wasm"), allow(dead_code))]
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

/// vpermilpd with an immediate, whose bits are the doubles of the result in order: each is one
/// of the second source's in its lane.
fn permute_doubles(order: u8) -> Shuffle {
    unary_in_lane(|lane| {
        let mut table = [0u8; XMM_BYTES];
        for (byte, entry) in table.iter_mut().enumerate() {
            let picked = order as usize >> (2 * lane + byte / 8) & 1;
            *entry = (8 * picked + byte % 8) as u8;
        }
        table
    })
}

/// The VEX and EVEX rearranging forms besides the legacy ones, without a write mask: a shuffle,
/// the bytes of its memory operand, and whether it is a scalar or xmm-only one (which L or L'L
/// above 0 leaves to the interpreter):
/// - vmovss, vmovsd and vmovq from memory, and vmovq between registers: the rest is zero;
/// - vmovss and vmovsd between registers: element 0 of the second source, the rest the first's;
/// - vpermilps and vpermilpd with an immediate.
fn move_or_permute(insn: &Insn, map: u16, opcode: u8, bytes: u32) -> Option<(Shuffle, u32, u32)> {
    let evex = insn.evex;
    let wide = insn.opsize == 8;
    let register = insn.md == 3;
    let no_vvvv = insn.vex_v == 0;
    let xmm = bytes == XMM_BYTES as u32;
    let w_ok = |double: bool| !evex || wide == double;
    let low_element = |element_log2: u32| {
        unary_in_lane(|_| {
            core::array::from_fn(|byte| {
                if byte < 1 << element_log2 {
                    byte as u8
                } else {
                    SHUFFLE_ZERO
                }
            })
        })
    };
    match (map, opcode, prefix_of(insn)) {
        (MAP_0F, 0x10, prefix @ (Prefix::F3 | Prefix::F2)) if xmm && w_ok(prefix == Prefix::F2) => {
            let element_log2 = if prefix == Prefix::F2 { 3 } else { 2 };
            if register {
                Some((blend(element_log2, 1, 0), element_log2, bytes))
            } else {
                no_vvvv.then(|| (low_element(element_log2), element_log2, 1 << element_log2))
            }
        }
        (MAP_0F, 0x7e, Prefix::F3) if xmm && no_vvvv && w_ok(true) => Some((low_element(3), 3, 8)),
        (MAP_0F3A, 0x04, Prefix::P66) if no_vvvv && !wide => {
            Some((shuffle_dwords(insn.imm as u8), 2, bytes))
        }
        (MAP_0F3A, 0x05, Prefix::P66) if no_vvvv && w_ok(true) && (evex || !wide) => {
            Some((permute_doubles(insn.imm as u8), 3, bytes))
        }
        _ => None,
    }
}

/// vextracti128, vextractf128 and the EVEX vextract* between registers: the lane engine's form
/// and the instruction with its operands exchanged, since the destination is ModRM.rm and the
/// lane engine writes ModRM.reg. An extract to memory stays with the interpreter.
pub(crate) fn lane_extract_form(insn: &Insn) -> Option<(Insn, EvexForm)> {
    const VECTOR_LENGTH_256: u8 = 1;
    let op = insn.op & !(VEX_OP_FLAG | EVEX_OP_FLAG);
    if !(insn.vex || insn.evex)
        || insn.md != 3
        || insn.vex_v != 0
        || prefix_of(insn) != Prefix::P66
        || op >> 8 != MAP_0F3A
    {
        return None;
    }
    let wide = insn.opsize == 8;
    // 19 and 39 extract one lane, 1b and 3b two.
    let lanes: u8 = match (op & 0xff) as u8 {
        0x19 | 0x39 => 1,
        0x1b | 0x3b if insn.evex => 2,
        _ => return None,
    };
    let gate = if insn.evex {
        let length_ok = insn.evex_ll == VECTOR_LENGTH_256 && lanes == 1
            || insn.evex_ll == VECTOR_LENGTH_256 + 1;
        if !length_ok || insn.evex_b || insn.evex_mask != 0 || insn.evex_zeroing {
            return None;
        }
        VectorGate::Avx512
    } else {
        if !insn.vex_l || wide {
            return None;
        }
        VectorGate::Avx
    };
    let source_lanes = if insn.evex { 1 << insn.evex_ll } else { 2 };
    let first = lanes * (insn.imm as u8 % (source_lanes / lanes));
    let mut shuffle = unary_in_lane(|_| core::array::from_fn(|byte| byte as u8));
    for lane in 0..lanes {
        shuffle.sources[lane as usize] = [source(ShuffleOperand::Second, first + lane); 2];
    }
    let bytes = lanes as u32 * XMM_BYTES as u32;
    let form = EvexForm {
        kind: EvexKind::Shuffle(shuffle),
        bytes,
        memory_bytes: bytes,
        element_log2: if wide { 3 } else { 2 },
        gate,
        shift_group: false,
    };
    let exchanged = Insn {
        reg: insn.rm,
        rm: insn.reg,
        ..*insn
    };
    Some((exchanged, form))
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
    if let Some((shuffle, element_log2, memory)) = move_or_permute(insn, map, opcode, bytes) {
        return build(EvexKind::Shuffle(shuffle), element_log2, memory);
    }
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
        // vpshufb (WIG): the first source (vvvv) shuffled by the second's bytes, lane by lane
        if map == MAP_0F38 && opcode == 0x00 {
            let op = VectorOp::ShuffleBytes;
            return build(EvexKind::Alu { op, lane_log2: 0 }, 0, full);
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
    if !masked
        && let Some((shuffle, element_log2, memory_bytes)) =
            move_or_permute(insn, map, opcode, bytes)
    {
        return build(EvexKind::Shuffle(shuffle), element_log2).map(|form| EvexForm {
            memory_bytes,
            ..form
        });
    }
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
                0x78 => (0, Some(false)),
                0x79 => (1, Some(false)),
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

// The aarch64, x86-64 and WebAssembly backends lower the forms below (`Gen::mask_compare` and
// its neighbors in `emit.rs`, `emit_x64.rs` and `emit_wasm.rs`).
/// EVEX.L'L 3 is reserved (#UD).
#[cfg_attr(
    not(any(
        target_arch = "aarch64",
        target_arch = "x86_64",
        target_arch = "wasm32"
    )),
    allow(dead_code)
)]
const VECTOR_LENGTH_RESERVED: u8 = 3;
/// The opmask registers a compare can write: ModRM.reg names one, and with EVEX.R or R' set it
/// names none, which these classifiers leave to the interpreter.
#[cfg_attr(
    not(any(
        target_arch = "aarch64",
        target_arch = "x86_64",
        target_arch = "wasm32"
    )),
    allow(dead_code)
)]
const OPMASK_REGISTERS: u8 = 8;
/// ModRM.mod of a register operand.
#[cfg_attr(
    not(any(
        target_arch = "aarch64",
        target_arch = "x86_64",
        target_arch = "wasm32"
    )),
    allow(dead_code)
)]
const MODRM_MOD_REGISTER: u8 = 3;

/// The EVEX length of `insn` in bytes, `None` for the reserved L'L, EVEX.z without a write mask
/// (accepted and ignored by the interpreter, not worth a lowering) or EVEX.b on a register
/// operand (embedded rounding or SAE).
#[cfg_attr(
    not(any(
        target_arch = "aarch64",
        target_arch = "x86_64",
        target_arch = "wasm32"
    )),
    allow(dead_code)
)]
fn evex_bytes(insn: &Insn) -> Option<u32> {
    let rounding = insn.evex_b && insn.md == MODRM_MOD_REGISTER;
    if insn.op & EVEX_OP_FLAG == 0
        || insn.evex_ll == VECTOR_LENGTH_RESERVED
        || (insn.evex_zeroing && insn.evex_mask == 0)
        || rounding
    {
        return None;
    }
    Some(16 << insn.evex_ll)
}

/// The lane-engine forms that take an EVEX.b embedded broadcast (`evex_broadcast_form`): the
/// form for the instruction without it, whose memory operand is instead the one element of
/// `1 << element_log2` bytes (`form.memory_bytes`) at the operand's address, in every element of
/// every lane. Its compressed disp8 is scaled by the element, not the vector.
#[cfg_attr(
    not(any(
        target_arch = "aarch64",
        target_arch = "x86_64",
        target_arch = "wasm32"
    )),
    allow(dead_code)
)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct BroadcastForm {
    pub form: EvexForm,
    pub element_log2: u32,
}

/// The element a lane-engine instruction broadcasts with EVEX.b, by the SDM's `m32bcst` and
/// `m64bcst` operands and the EVEX.W each needs. Only dword and quadword instructions have one;
/// the byte and word ones (AVX512BW), the packs and movsldup/movshdup/movddup do not, and are
/// left out here even though `Cpu::exec_evex`'s generic path would broadcast for them.
#[cfg_attr(
    not(any(
        target_arch = "aarch64",
        target_arch = "x86_64",
        target_arch = "wasm32"
    )),
    allow(dead_code)
)]
fn broadcast_element(map: u16, opcode: u8, prefix: Prefix, wide: bool, group: u8) -> Option<u32> {
    let dwords = (!wide).then_some(2);
    let quadwords = wide.then_some(3);
    match (map, opcode, prefix) {
        // vpandd/q, vpandnd/q, vpord/q, vpxord/q
        (MAP_0F, 0xdb | 0xdf | 0xeb | 0xef, Prefix::P66) => Some(if wide { 3 } else { 2 }),
        // vpaddd, vpsubd, vpunpckldq, vpunpckhdq, vpshufd
        (MAP_0F, 0xfe | 0xfa | 0x62 | 0x6a | 0x70, Prefix::P66) => dwords,
        // vpaddq, vpsubq, vpmuludq, vpunpcklqdq, vpunpckhqdq
        (MAP_0F, 0xd4 | 0xfb | 0xf4 | 0x6c | 0x6d, Prefix::P66) => quadwords,
        // vpsrld, vpsrad, vpslld by an immediate; vpsrlq, vpsllq
        (MAP_0F, 0x72, Prefix::P66) if matches!(group, 2 | 4 | 6) => dwords,
        (MAP_0F, 0x73, Prefix::P66) if matches!(group, 2 | 6) => quadwords,
        // vunpcklps, vunpckhps, vshufps; the pd forms
        (MAP_0F, 0x14 | 0x15 | 0xc6, Prefix::None) => dwords,
        (MAP_0F, 0x14 | 0x15 | 0xc6, Prefix::P66) => quadwords,
        // vpmulld, vpminsd, vpminud, vpmaxsd, vpmaxud, vpabsd
        (MAP_0F38, 0x40 | 0x39 | 0x3b | 0x3d | 0x3f | 0x1e, Prefix::P66) => dwords,
        // vpmuldq
        (MAP_0F38, 0x28, Prefix::P66) => quadwords,
        _ => None,
    }
}

/// `Some` for an EVEX lane-engine instruction with an embedded broadcast memory operand (EVEX.b
/// with memory), which `evex_form` and `evex_lane_form` refuse. Kept apart so that a backend sees
/// broadcasts only once it asks for them.
#[cfg_attr(
    not(any(
        target_arch = "aarch64",
        target_arch = "x86_64",
        target_arch = "wasm32"
    )),
    allow(dead_code)
)]
pub(crate) fn evex_broadcast_form(insn: &Insn) -> Option<BroadcastForm> {
    if !insn.evex || !insn.evex_b || insn.md == MODRM_MOD_REGISTER {
        return None;
    }
    let op = insn.op & !EVEX_OP_FLAG;
    let (map, opcode) = (op >> 8, (op & 0xff) as u8);
    let element_log2 =
        broadcast_element(map, opcode, prefix_of(insn), insn.opsize == 8, insn.reg & 7)?;
    let mut whole = *insn;
    whole.evex_b = false;
    let mut form = super::helpers::evex_form(&whole)?;
    let lane_wise = matches!(
        form.kind,
        EvexKind::Alu { .. }
            | EvexKind::Shuffle(_)
            | EvexKind::Shift { .. }
            | EvexKind::Absolute { .. }
    );
    // The mask applies to the broadcast element in all of these; anything else is a
    // classification this table did not mean.
    if !lane_wise || form.element_log2 != element_log2 {
        return None;
    }
    form.memory_bytes = 1 << element_log2;
    Some(BroadcastForm { form, element_log2 })
}

/// `Some` for a packed floating-point instruction of `float_form` with an EVEX.b broadcast
/// memory operand: one element (`FloatForm::element_log2`) read at the operand's address, its
/// disp8 scaled by the element, in every element. `float_form` refuses EVEX.b, so a backend only
/// gets these by asking.
#[cfg_attr(
    not(any(
        target_arch = "aarch64",
        target_arch = "x86_64",
        target_arch = "wasm32"
    )),
    allow(dead_code)
)]
pub(crate) fn float_broadcast_form(insn: &Insn) -> Option<FloatForm> {
    if !insn.evex || !insn.evex_b || insn.md == MODRM_MOD_REGISTER {
        return None;
    }
    let mut whole = *insn;
    whole.evex_b = false;
    let form = float_form(&whole)?;
    if form.scalar {
        return None;
    }
    Some(form)
}

/// The predicate of a compare into an opmask register (`MaskCompareForm`).
#[cfg_attr(
    not(any(
        target_arch = "aarch64",
        target_arch = "x86_64",
        target_arch = "wasm32"
    )),
    allow(dead_code)
)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum MaskPredicate {
    /// vpcmpeq*, vpcmpgt*, vpcmp* and vpcmpu*: the vpcmp immediate's relation (`PREDICATE_*`:
    /// eq, lt, le, false, ne, nlt, nle, true) of the first operand to the second, signed or not.
    Integer { signed: bool, predicate: u8 },
    /// vptestm* (`negate` false): `first & second` is not zero; vptestnm*: it is.
    Test { negate: bool },
    /// vcmpps/vcmppd: as `FloatOp::Compare`, on operands that are neither NaN nor denormal.
    Float(CompareRelation),
}

/// vpcmp's predicates that vpcmpeq and vpcmpgt are (`Cpu::exec_evex_int` gives vpcmpgt as "b is
/// less than a", which is "a is not less than or equal to b").
#[cfg_attr(
    not(any(
        target_arch = "aarch64",
        target_arch = "x86_64",
        target_arch = "wasm32"
    )),
    allow(dead_code)
)]
const PREDICATE_EQUAL: u8 = 0;
#[cfg_attr(
    not(any(
        target_arch = "aarch64",
        target_arch = "x86_64",
        target_arch = "wasm32"
    )),
    allow(dead_code)
)]
const PREDICATE_NOT_LESS_EQUAL: u8 = 6;
#[cfg_attr(
    not(any(
        target_arch = "aarch64",
        target_arch = "x86_64",
        target_arch = "wasm32"
    )),
    allow(dead_code)
)]
const PREDICATE_MASK: i64 = 7;

/// An EVEX compare of every element of vvvv with ModRM.rm or memory into the opmask register
/// ModRM.reg: one bit per element, ANDed with the write mask, zero above the vector length.
#[cfg_attr(
    not(any(
        target_arch = "aarch64",
        target_arch = "x86_64",
        target_arch = "wasm32"
    )),
    allow(dead_code)
)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct MaskCompareForm {
    pub predicate: MaskPredicate,
    pub element_log2: u32,
    pub bytes: u32,
    /// The memory operand is one element broadcast (EVEX.b; dwords and quadwords only).
    pub broadcast: bool,
}

/// vpcmpeqb/w/d/q, vpcmpgtb/w/d/q, vpcmp[u]b/w/d/q, vptestm/vptestnm b/w/d/q and vcmpps/pd into
/// an opmask, with the EVEX.W each needs (`Cpu::compare_to_mask`, `Cpu::fp_compare`). EVEX.z
/// (reserved for an opmask destination), embedded rounding or SAE, a broadcast of bytes or words
/// and an opmask register past k7 go to the interpreter.
#[cfg_attr(
    not(any(
        target_arch = "aarch64",
        target_arch = "x86_64",
        target_arch = "wasm32"
    )),
    allow(dead_code)
)]
pub(crate) fn mask_compare_form(insn: &Insn) -> Option<MaskCompareForm> {
    const FLOAT_PREDICATE_MASK: i64 = 0x1f;
    if !insn.evex || insn.evex_zeroing || insn.reg >= OPMASK_REGISTERS {
        return None;
    }
    let bytes = evex_bytes(insn)?;
    let op = insn.op & !EVEX_OP_FLAG;
    let (map, opcode) = (op >> 8, (op & 0xff) as u8);
    let wide = insn.opsize == 8;
    let prefix = prefix_of(insn);
    let integer = |signed, predicate| MaskPredicate::Integer { signed, predicate };
    let (predicate, element_log2) = match (map, opcode, prefix) {
        (MAP_0F, 0x74..=0x76 | 0x64..=0x66, Prefix::P66) => {
            let element_log2 = (opcode & 3) as u32;
            // vpcmpeqd and vpcmpgtd are W0; the byte and word forms ignore W
            if element_log2 == 2 && wide {
                return None;
            }
            let predicate = if opcode >= 0x74 {
                PREDICATE_EQUAL
            } else {
                PREDICATE_NOT_LESS_EQUAL
            };
            (integer(true, predicate), element_log2)
        }
        (MAP_0F38, 0x29, Prefix::P66) if wide => (integer(true, PREDICATE_EQUAL), 3),
        (MAP_0F38, 0x37, Prefix::P66) if wide => (integer(true, PREDICATE_NOT_LESS_EQUAL), 3),
        (MAP_0F3A, 0x3e | 0x3f | 0x1e | 0x1f, Prefix::P66) => {
            let bytes_or_words = opcode & 0x20 != 0;
            let element_log2 = match (bytes_or_words, wide) {
                (true, false) => 0,
                (true, true) => 1,
                (false, false) => 2,
                (false, true) => 3,
            };
            let predicate = (insn.imm & PREDICATE_MASK) as u8;
            (integer(opcode & 1 == 1, predicate), element_log2)
        }
        (MAP_0F38, 0x26 | 0x27, Prefix::P66 | Prefix::F3) => {
            let element_log2 = match (opcode, wide) {
                (0x26, false) => 0,
                (0x26, true) => 1,
                (_, false) => 2,
                (_, true) => 3,
            };
            let negate = prefix == Prefix::F3;
            (MaskPredicate::Test { negate }, element_log2)
        }
        (MAP_0F, 0xc2, Prefix::None | Prefix::P66) => {
            let double = prefix == Prefix::P66;
            if wide != double {
                return None;
            }
            let relation = CompareRelation::from_predicate((insn.imm & FLOAT_PREDICATE_MASK) as u8);
            (MaskPredicate::Float(relation), if double { 3 } else { 2 })
        }
        _ => return None,
    };
    if insn.evex_b && element_log2 < 2 {
        return None;
    }
    Some(MaskCompareForm {
        predicate,
        element_log2,
        bytes,
        broadcast: insn.evex_b,
    })
}

/// vpternlogd/vpternlogq (EVEX 66 0F3A 25): every bit of the destination becomes bit
/// `(destination << 2) | (vvvv << 1) | rm` of `table`, the immediate.
#[cfg_attr(
    not(any(
        target_arch = "aarch64",
        target_arch = "x86_64",
        target_arch = "wasm32"
    )),
    allow(dead_code)
)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct TernaryLogicForm {
    pub table: u8,
    /// The write mask's element: W0 dwords, W1 quadwords.
    pub element_log2: u32,
    pub bytes: u32,
    /// The memory operand is one element broadcast (EVEX.b).
    pub broadcast: bool,
}

/// `Some` for vpternlogd/q with any immediate, write mask and length.
#[cfg_attr(
    not(any(
        target_arch = "aarch64",
        target_arch = "x86_64",
        target_arch = "wasm32"
    )),
    allow(dead_code)
)]
pub(crate) fn ternary_logic_form(insn: &Insn) -> Option<TernaryLogicForm> {
    if !insn.evex || insn.op & !EVEX_OP_FLAG != MAP_0F3A << 8 | 0x25 {
        return None;
    }
    if prefix_of(insn) != Prefix::P66 {
        return None;
    }
    Some(TernaryLogicForm {
        table: insn.imm as u8,
        element_log2: if insn.opsize == 8 { 3 } else { 2 },
        bytes: evex_bytes(insn)?,
        broadcast: insn.evex_b,
    })
}

/// vpsllv/vpsrlv/vpsrav: every element of vvvv shifted by the same element of ModRM.rm or
/// memory, the whole element being the count. A logical shift by at least the width gives zero,
/// an arithmetic one the sign (`Cpu::exec_vex_special`, `elementwise` in `avx512_int.rs`).
#[cfg_attr(
    not(any(
        target_arch = "aarch64",
        target_arch = "x86_64",
        target_arch = "wasm32"
    )),
    allow(dead_code)
)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct VariableShiftForm {
    pub shift: ElementShift,
    /// 1 (EVEX only), 2 or 3; also the write mask's element.
    pub element_log2: u32,
    pub bytes: u32,
    pub gate: VectorGate,
    /// The memory operand is one element broadcast (EVEX.b; dwords and quadwords only).
    pub broadcast: bool,
}

/// VEX vpsrlvd/q, vpsravd, vpsllvd/q (0F38 45-47, W the element) and their EVEX forms, which
/// add vpsravq (W1 46) and the word forms vpsrlvw, vpsravw and vpsllvw (W1 10, 11, 12).
#[cfg_attr(
    not(any(
        target_arch = "aarch64",
        target_arch = "x86_64",
        target_arch = "wasm32"
    )),
    allow(dead_code)
)]
pub(crate) fn variable_shift_form(insn: &Insn) -> Option<VariableShiftForm> {
    let flags = insn.op & (VEX_OP_FLAG | EVEX_OP_FLAG);
    let op = insn.op & !(VEX_OP_FLAG | EVEX_OP_FLAG);
    let (map, opcode) = (op >> 8, (op & 0xff) as u8);
    let wide = insn.opsize == 8;
    if map != MAP_0F38 || prefix_of(insn) != Prefix::P66 {
        return None;
    }
    let (shift, element_log2) = match opcode {
        0x45 => (ElementShift::RightLogical, if wide { 3 } else { 2 }),
        0x46 => (ElementShift::RightArithmetic, if wide { 3 } else { 2 }),
        0x47 => (ElementShift::Left, if wide { 3 } else { 2 }),
        0x10 if wide && insn.evex => (ElementShift::RightLogical, 1),
        0x11 if wide && insn.evex => (ElementShift::RightArithmetic, 1),
        0x12 if wide && insn.evex => (ElementShift::Left, 1),
        _ => return None,
    };
    let (bytes, gate) = if insn.evex {
        (evex_bytes(insn)?, VectorGate::Avx512)
    } else if insn.vex && flags == VEX_OP_FLAG {
        // vpsravq exists only in EVEX
        if opcode == 0x46 && wide {
            return None;
        }
        (if insn.vex_l { 32 } else { 16 }, VectorGate::Avx)
    } else {
        return None;
    };
    if insn.evex_b && element_log2 < 2 {
        return None;
    }
    Some(VariableShiftForm {
        shift,
        element_log2,
        bytes,
        gate,
        broadcast: insn.evex && insn.evex_b,
    })
}

/// pmovsx*/pmovzx*: the low elements of ModRM.rm or memory, of `1 << from_log2` bytes, sign-
/// or zero-extended to `1 << to_log2` bytes, filling the destination ModRM.reg.
#[cfg_attr(
    not(any(
        target_arch = "aarch64",
        target_arch = "x86_64",
        target_arch = "wasm32"
    )),
    allow(dead_code)
)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct ExtendForm {
    pub signed: bool,
    pub from_log2: u32,
    pub to_log2: u32,
    /// Bytes written (the rest of the register zeroed, except past 16 bytes for legacy SSE).
    pub bytes: u32,
    pub gate: VectorGate,
}

#[cfg_attr(
    not(any(
        target_arch = "aarch64",
        target_arch = "x86_64",
        target_arch = "wasm32"
    )),
    allow(dead_code)
)]
impl ExtendForm {
    pub fn legacy(&self) -> bool {
        self.gate == VectorGate::Sse
    }

    /// log2 of how many times wider the result elements are.
    pub fn ratio_log2(&self) -> u32 {
        self.to_log2 - self.from_log2
    }

    /// Bytes of the source read: those of the memory operand, which needs no alignment.
    pub fn source_bytes(&self) -> u32 {
        self.bytes >> self.ratio_log2()
    }
}

/// pmovsxbw/bd/bq/wd/wq/dq and the pmovzx ones (66 0F38 20-25, 30-35) in their legacy, VEX and
/// EVEX encodings. EVEX takes a write mask of the result element and no broadcast; vpmovsxdq and
/// vpmovzxdq are W0 there, and W1 goes to the interpreter (which ignores W).
#[cfg_attr(
    not(any(
        target_arch = "aarch64",
        target_arch = "x86_64",
        target_arch = "wasm32"
    )),
    allow(dead_code)
)]
pub(crate) fn extend_form(insn: &Insn) -> Option<ExtendForm> {
    /// (source, result) element log2 of the six pairs, in opcode order.
    const PAIRS: [(u32, u32); 6] = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)];
    const DWORDS_TO_QUADWORDS: u8 = 5;
    let flags = insn.op & (VEX_OP_FLAG | EVEX_OP_FLAG);
    let op = insn.op & !(VEX_OP_FLAG | EVEX_OP_FLAG);
    let (map, opcode) = (op >> 8, (op & 0xff) as u8);
    if map != MAP_0F38 || prefix_of(insn) != Prefix::P66 {
        return None;
    }
    let signed = match opcode {
        0x20..=0x25 => true,
        0x30..=0x35 => false,
        _ => return None,
    };
    let pair = opcode & 0xf;
    let (from_log2, to_log2) = PAIRS[pair as usize];
    let (bytes, gate) = if insn.evex {
        if insn.evex_b || insn.vex_v != 0 || (pair == DWORDS_TO_QUADWORDS && insn.opsize == 8) {
            return None;
        }
        (evex_bytes(insn)?, VectorGate::Avx512)
    } else if insn.vex {
        if flags != VEX_OP_FLAG || insn.vex_v != 0 {
            return None;
        }
        (if insn.vex_l { 32 } else { 16 }, VectorGate::Avx)
    } else {
        if flags != 0 {
            return None;
        }
        (XMM_BYTES as u32, VectorGate::Sse)
    };
    Some(ExtendForm {
        signed,
        from_log2,
        to_log2,
        bytes,
        gate,
    })
}

/// pinsrb/w/d/q (`insert`), pextrb/w/d/q, insertps and extractps: one element of the low 128
/// bits of a vector register to or from a general register, memory, or (insertps) another
/// vector register. So are the VEX and EVEX vmovd/vmovq from and to a general register, the
/// vmovss, vmovsd and vmovq stores, and vmovlps/vmovhps.
#[cfg_attr(
    not(any(
        target_arch = "aarch64",
        target_arch = "x86_64",
        target_arch = "wasm32"
    )),
    allow(dead_code)
)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct InsertExtractForm {
    pub insert: bool,
    /// 0 bytes, 1 words, 2 dwords, 3 quadwords (pinsrq/pextrq, W1).
    pub element_log2: u32,
    /// The element, the immediate already taken modulo the element count.
    pub index: u32,
    /// pextrw 0F C5: the general register is ModRM.reg and the vector ModRM.rm (a register
    /// only). Every other form has the vector in ModRM.reg and the general register or memory
    /// in ModRM.rm.
    pub general_in_reg: bool,
    /// insertps: a dword from a vector register or an m32, never a general register.
    pub insertps: bool,
    /// insertps with a register source: the dword comes from this element of vector ModRM.rm,
    /// not from a general register (imm8 bits 7:6; the m32 form ignores them).
    pub vector_element: Option<u32>,
    /// insertps: the result dwords cleared after the insert (imm8 bits 3:0, which may include
    /// the one just inserted); 0 for every other form.
    pub zero_mask: u8,
    /// vmovd/vmovq to a vector: the other elements become zero instead of `vector_source`'s.
    pub zero_rest: bool,
    pub gate: VectorGate,
}

#[cfg_attr(
    not(any(
        target_arch = "aarch64",
        target_arch = "x86_64",
        target_arch = "wasm32"
    )),
    allow(dead_code)
)]
impl InsertExtractForm {
    pub fn legacy(&self) -> bool {
        self.gate == VectorGate::Sse
    }

    /// The vector register read: for an insert the one whose other elements are kept (vvvv,
    /// or the destination for legacy SSE), for an extract the source.
    pub fn vector_source(&self, insn: &Insn) -> u8 {
        match (self.insert, self.legacy(), self.general_in_reg) {
            (true, false, _) => insn.vex_v,
            (_, _, true) => insn.rm,
            _ => insn.reg,
        }
    }
}

/// pinsrw/pextrw (66 0F C4, C5), pextrb/w/d/q (66 0F3A 14-16), extractps (17), pinsrb/d/q (20,
/// 22) and insertps (21), legacy, VEX and EVEX. VEX and EVEX are 128-bit only (L'L above 0 is
/// #UD for EVEX) and EVEX takes no mask, zeroing or EVEX.b (#UD too, `Cpu::insert_general`,
/// `check_general_move`): those, and vinsertps and vextractps with EVEX.W1, which the
/// interpreter refuses, stay with it. The extracts need vvvv 1111. pextrw C5 with memory is
/// #UD. An EVEX memory operand is a T1S tuple, so its disp8 scales by the element, which is the
/// size every backend hands `evex_memory`.
#[cfg_attr(
    not(any(
        target_arch = "aarch64",
        target_arch = "x86_64",
        target_arch = "wasm32"
    )),
    allow(dead_code)
)]
pub(crate) fn insert_extract_form(insn: &Insn) -> Option<InsertExtractForm> {
    const INSERTPS_SOURCE_SHIFT: u8 = 6;
    const INSERTPS_DESTINATION_SHIFT: u8 = 4;
    const INSERTPS_ELEMENT_MASK: u8 = 3;
    const INSERTPS_ZERO_MASK: u8 = 0xf;
    let flags = insn.op & (VEX_OP_FLAG | EVEX_OP_FLAG);
    let op = insn.op & !(VEX_OP_FLAG | EVEX_OP_FLAG);
    let (map, opcode) = (op >> 8, (op & 0xff) as u8);
    let prefix = prefix_of(insn);
    let wide = insn.opsize == 8;
    let gate = if insn.evex {
        if flags != EVEX_OP_FLAG
            || insn.evex_ll != 0
            || insn.evex_mask != 0
            || insn.evex_zeroing
            || insn.evex_b
        {
            return None;
        }
        VectorGate::Avx512
    } else if insn.vex {
        if flags != VEX_OP_FLAG || insn.vex_l {
            return None;
        }
        VectorGate::Avx
    } else {
        if flags != 0 {
            return None;
        }
        VectorGate::Sse
    };
    let dword_or_quadword = if wide { 3 } else { 2 };
    let register = insn.md == MODRM_MOD_REGISTER;
    let single_w_ok = !(gate == VectorGate::Avx512 && wide);
    // The moves, which legacy SSE has elsewhere (`partial_move`, movd, movq_store). EVEX.W must
    // be the element's; vmovd takes it as the operand size, like VEX.
    let moves = gate != VectorGate::Sse;
    let w_ok = |double: bool| gate != VectorGate::Avx512 || wide == double;
    let half = u32::from(opcode & 4 != 0);
    let (insert, element_log2, general_in_reg, move_index) = match (map, opcode, prefix) {
        (MAP_0F, 0x6e, Prefix::P66) if moves => (true, dword_or_quadword, false, Some(0)),
        (MAP_0F, 0x7e, Prefix::P66) if moves => (false, dword_or_quadword, false, Some(0)),
        (MAP_0F, 0xd6, Prefix::P66) if moves && !register && w_ok(true) => {
            (false, 3, false, Some(0))
        }
        (MAP_0F, 0x11, Prefix::F3) if moves && !register && w_ok(false) => {
            (false, 2, false, Some(0))
        }
        (MAP_0F, 0x11, Prefix::F2) if moves && !register && w_ok(true) => {
            (false, 3, false, Some(0))
        }
        // vmovlps/vmovlpd and vmovhps/vmovhpd: a load merges into vvvv
        (MAP_0F, 0x12 | 0x13 | 0x16 | 0x17, Prefix::None | Prefix::P66)
            if moves && !register && w_ok(prefix == Prefix::P66) =>
        {
            (opcode & 1 == 0, 3, false, Some(half))
        }
        (MAP_0F, 0xc4, Prefix::P66) => (true, 1, false, None),
        (MAP_0F, 0xc5, Prefix::P66) if register => (false, 1, true, None),
        (MAP_0F3A, 0x14, Prefix::P66) => (false, 0, false, None),
        (MAP_0F3A, 0x15, Prefix::P66) => (false, 1, false, None),
        (MAP_0F3A, 0x16, Prefix::P66) => (false, dword_or_quadword, false, None),
        (MAP_0F3A, 0x17, Prefix::P66) if single_w_ok => (false, 2, false, None),
        (MAP_0F3A, 0x20, Prefix::P66) => (true, 0, false, None),
        (MAP_0F3A, 0x21, Prefix::P66) if single_w_ok => (true, 2, false, None),
        (MAP_0F3A, 0x22, Prefix::P66) => (true, dword_or_quadword, false, None),
        _ => return None,
    };
    let zero_rest = insert && move_index.is_some() && opcode == 0x6e;
    // An extract names no second vector, nor does vmovd: VEX.vvvv (and EVEX.V') must be 1111
    if (!insert || zero_rest) && gate != VectorGate::Sse && insn.vex_v != 0 {
        return None;
    }
    let elements = XMM_BYTES as u32 >> element_log2;
    let insertps = (map, opcode) == (MAP_0F3A, 0x21);
    let (index, vector_element, zero_mask) = if insertps {
        let imm = insn.imm as u8;
        let destination = imm >> INSERTPS_DESTINATION_SHIFT & INSERTPS_ELEMENT_MASK;
        let source = imm >> INSERTPS_SOURCE_SHIFT & INSERTPS_ELEMENT_MASK;
        (
            destination as u32,
            register.then_some(source as u32),
            imm & INSERTPS_ZERO_MASK,
        )
    } else {
        let index = move_index.unwrap_or(insn.imm as u32 % elements);
        (index, None, 0)
    };
    Some(InsertExtractForm {
        insert,
        element_log2,
        index,
        general_in_reg,
        insertps,
        vector_element,
        zero_mask,
        zero_rest,
        gate,
    })
}

/// movmskps/movmskpd: the sign bit of every single or double of ModRM.rm (a register) into the
/// general register ModRM.reg, zero-extended.
#[cfg_attr(
    not(any(
        target_arch = "aarch64",
        target_arch = "x86_64",
        target_arch = "wasm32"
    )),
    allow(dead_code)
)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct FloatMoveMaskForm {
    pub double: bool,
    /// 16, or 32 for VEX.256.
    pub bytes: u32,
    pub gate: VectorGate,
}

/// movmskps/movmskpd (0F 50, none or 66) legacy and VEX; the memory forms are #UD, and so is a
/// VEX one with vvvv in use.
#[cfg_attr(
    not(any(
        target_arch = "aarch64",
        target_arch = "x86_64",
        target_arch = "wasm32"
    )),
    allow(dead_code)
)]
pub(crate) fn float_move_mask_form(insn: &Insn) -> Option<FloatMoveMaskForm> {
    let flags = insn.op & (VEX_OP_FLAG | EVEX_OP_FLAG);
    let op = insn.op & !(VEX_OP_FLAG | EVEX_OP_FLAG);
    if op != MAP_0F << 8 | 0x50 || insn.evex || insn.md != MODRM_MOD_REGISTER {
        return None;
    }
    let double = match prefix_of(insn) {
        Prefix::None => false,
        Prefix::P66 => true,
        _ => return None,
    };
    let (bytes, gate) = if insn.vex {
        if flags != VEX_OP_FLAG || insn.vex_v != 0 {
            return None;
        }
        (if insn.vex_l { 32 } else { 16 }, VectorGate::Avx)
    } else {
        if flags != 0 {
            return None;
        }
        (XMM_BYTES as u32, VectorGate::Sse)
    };
    Some(FloatMoveMaskForm {
        double,
        bytes,
        gate,
    })
}

/// Whether an instruction leaves every vector register alone, so what a backend keeps of them
/// (wasm's cache, aarch64's SHA-256 state) may stay across it: the one-byte opcodes and the 0F
/// general-register ones compilers put inside vector loops. Anything else that the cache does not
/// see (fxrstor, xrstor, ldmxcsr-free helpers, the vector forms compiled without the cache)
/// empties it.
#[cfg_attr(target_arch = "x86_64", allow(dead_code))]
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

/// The index of the `sha256rnds2` that runs rounds 2 and 3 of the four `insns[first]` starts, in
/// the shape all SHA-NI code has: `rnds2 cdgh, abef`, then `pshufd xmm0, xmm0, 0x0e` to bring down
/// the next two schedule words, then `rnds2 abef, cdgh`, with message-schedule work mixed in.
/// Everything between must be known to leave the state registers and xmm0 alone but for that one
/// pshufd; an instruction this does not know ends the search. `enterable` says whether other code
/// can jump to an instruction, which must not happen between the two.
#[cfg(target_arch = "aarch64")]
pub(crate) fn next_sha256_rounds(
    insns: &[Insn],
    first: usize,
    enterable: impl Fn(usize) -> bool,
) -> Option<usize> {
    /// The low two selectors of the pshufd: dwords 2 and 3. Nothing reads the other two.
    const HIGH_HALF_DOWN: u8 = 0x0e;
    const LOW_SELECTORS: u8 = 0x0f;
    /// OpenSSL has at most eight instructions between the two.
    const LONGEST_GAP: usize = 16;
    let register = |insn: &Insn| insn.md == MODRM_MOD_REGISTER;
    let (cdgh, abef) = (insns[first].reg, insns[first].rm);
    if !register(&insns[first]) || cdgh == abef || cdgh == 0 || abef == 0 {
        return None;
    }
    let mut schedule_moved = false;
    for (index, insn) in insns.iter().enumerate().skip(first + 1).take(LONGEST_GAP) {
        if enterable(index) {
            return None;
        }
        let whole = whole_vector(insn);
        match whole.map(|form| form.op) {
            Some(WholeVectorOp::Sha256Rounds2) => {
                let continues = register(insn) && insn.reg == abef && insn.rm == cdgh;
                return (schedule_moved && continues).then_some(index);
            }
            Some(WholeVectorOp::ShuffleDwords)
                if insn.reg == 0 && insn.rm == 0 && register(insn) && !schedule_moved =>
            {
                if whole?.imm & LOW_SELECTORS != HIGH_HALF_DOWN {
                    return None;
                }
                schedule_moved = true;
                continue;
            }
            _ => {}
        }
        // movdqu/movdqa loads and register moves, movups, movaps, paddd: only ModRM.reg is written.
        const MOVES_AND_ADD: [u16; 4] = [0x110, 0x128, 0x16f, 0x1fe];
        // The same moves the other way: a register destination is ModRM.rm.
        const STORES: [u16; 3] = [0x111, 0x129, 0x17f];
        let written = if whole.is_some() || MOVES_AND_ADD.contains(&insn.op) {
            Some(insn.reg)
        } else if STORES.contains(&insn.op) {
            register(insn).then_some(insn.rm)
        } else if leaves_vector_registers_alone(insn) {
            None
        } else {
            return None;
        };
        if written.is_some_and(|written| [0, cdgh, abef].contains(&written)) {
            return None;
        }
    }
    None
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

/// The AES-NI opcodes in map 0F38 (`CryptoOp::Round` carries one of the first four, which the
/// x86-64 backend emits as the host's own) and aeskeygenassist and pclmulqdq in 0F3A.
#[cfg_attr(target_family = "wasm", allow(dead_code))]
pub(crate) const AESIMC_OPCODE: u8 = 0xdb;
#[cfg_attr(target_family = "wasm", allow(dead_code))]
pub(crate) const AESENC_OPCODE: u8 = 0xdc;
#[cfg_attr(target_family = "wasm", allow(dead_code))]
pub(crate) const AESENCLAST_OPCODE: u8 = 0xdd;
#[cfg_attr(target_family = "wasm", allow(dead_code))]
pub(crate) const AESDEC_OPCODE: u8 = 0xde;
#[cfg_attr(target_family = "wasm", allow(dead_code))]
pub(crate) const AESDECLAST_OPCODE: u8 = 0xdf;
#[cfg_attr(target_family = "wasm", allow(dead_code))]
const AESKEYGENASSIST_OPCODE: u8 = 0xdf;
#[cfg_attr(target_family = "wasm", allow(dead_code))]
const PCLMULQDQ_OPCODE: u8 = 0x44;

/// An AES-NI or PCLMULQDQ instruction (`crypto_form`), each 128-bit lane of the result computed
/// from the same lane of the operands.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(target_family = "wasm", allow(dead_code))]
pub(crate) enum CryptoOp {
    /// aesenc, aesenclast, aesdec or aesdeclast (`AES*_OPCODE`): the state is the first
    /// operand, the round key the second.
    Round(u8),
    /// aesimc of the second operand.
    InverseMixColumns,
    /// aeskeygenassist of the second operand, with the round constant.
    KeyGenerationAssist(u8),
    /// pclmulqdq, with the quadword selector (bit 0 for the first operand, bit 4 the second).
    CarrylessMultiply(u8),
}

#[cfg_attr(target_family = "wasm", allow(dead_code))]
impl CryptoOp {
    /// aesimc and aeskeygenassist do not read the first operand (and have no vvvv).
    pub fn unary(self) -> bool {
        matches!(
            self,
            CryptoOp::InverseMixColumns | CryptoOp::KeyGenerationAssist(_)
        )
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(target_family = "wasm", allow(dead_code))]
pub(crate) struct CryptoForm {
    pub op: CryptoOp,
    /// 128-bit lanes: 1, or 2 and 4 for the VAES and VPCLMULQDQ forms.
    pub lanes: u32,
    /// `Sse` for the legacy forms, whose first operand is ModRM.reg, which keep the upper lanes
    /// and whose memory operand must be aligned.
    pub gate: VectorGate,
}

/// The AES-NI and PCLMULQDQ forms `Gen::crypto` lowers: legacy, VEX.128 and VEX.256, and the
/// EVEX forms without a mask or broadcast (which these never take). Anything else of the
/// opcodes, a #UD included (VEX.L or a vvvv on aesimc, a mask on VAES), is left to the
/// interpreter.
#[cfg_attr(target_family = "wasm", allow(dead_code))]
pub(crate) fn crypto_form(insn: &Insn) -> Option<CryptoForm> {
    const MAP_SHIFT: u32 = 8;
    // The EVEX vector length past 512 bits is reserved.
    const EVEX_LONGEST: u8 = 2;
    if !insn.p66 || insn.rep != 0 {
        return None;
    }
    let map = (insn.op & !(VEX_OP_FLAG | EVEX_OP_FLAG)) >> MAP_SHIFT;
    let imm = insn.imm as u8;
    let op = match (map, insn.op as u8) {
        (
            MAP_0F38,
            opcode @ (AESENC_OPCODE | AESENCLAST_OPCODE | AESDEC_OPCODE | AESDECLAST_OPCODE),
        ) => CryptoOp::Round(opcode),
        (MAP_0F38, AESIMC_OPCODE) => CryptoOp::InverseMixColumns,
        (MAP_0F3A, AESKEYGENASSIST_OPCODE) => CryptoOp::KeyGenerationAssist(imm),
        (MAP_0F3A, PCLMULQDQ_OPCODE) => CryptoOp::CarrylessMultiply(imm),
        _ => return None,
    };
    let (lanes, gate) = if insn.evex {
        if op.unary()
            || insn.evex_mask != 0
            || insn.evex_zeroing
            || insn.evex_b
            || insn.evex_ll > EVEX_LONGEST
        {
            return None;
        }
        (1 << insn.evex_ll, VectorGate::Avx512)
    } else if insn.vex {
        if op.unary() && (insn.vex_l || insn.vex_v != 0) {
            return None;
        }
        (if insn.vex_l { 2 } else { 1 }, VectorGate::Avx)
    } else {
        (1, VectorGate::Sse)
    };
    Some(CryptoForm { op, lanes, gate })
}
