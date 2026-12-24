//! A minimal WebAssembly binary encoder: the function body instructions the block generator
//! (`emit_wasm.rs`) uses and the one fixed module shape every block is wrapped in (one or more
//! functions, each exported under its index). Nothing here
//! knows about the guest. Pure `alloc`, so it also builds and is unit-tested on hosts that cannot
//! run the modules (where nothing but those tests uses it).

#![cfg_attr(not(target_arch = "wasm32"), allow(dead_code))]

#[cfg(target_arch = "wasm32")]
use super::recorder::{Interrupted, Recorder, Role};
#[cfg(freestanding)]
use crate::prelude::*;

pub(crate) const I32: u8 = 0x7f;
pub(crate) const I64: u8 = 0x7e;
/// Only in functions that use SIMD: an engine without it refuses a module that declares one.
pub(crate) const V128: u8 = 0x7b;

/// Block types of `if` and `block`: no result, or one i32 or i64.
pub(crate) const BLOCK_VOID: u8 = 0x40;
pub(crate) const BLOCK_I32: u8 = I32;
pub(crate) const BLOCK_I64: u8 = I64;

/// Opcodes (WebAssembly core spec, "Binary Format: Instructions"), named as in the text format.
pub(crate) mod op {
    pub const UNREACHABLE: u8 = 0x00;
    #[cfg(test)]
    pub const NOP: u8 = 0x01;
    pub const BLOCK: u8 = 0x02;
    pub const LOOP: u8 = 0x03;
    pub const IF: u8 = 0x04;
    pub const ELSE: u8 = 0x05;
    pub const END: u8 = 0x0b;
    pub const BR: u8 = 0x0c;
    pub const BR_IF: u8 = 0x0d;
    pub const RETURN: u8 = 0x0f;
    pub const CALL: u8 = 0x10;
    pub const CALL_INDIRECT: u8 = 0x11;
    /// Tail calls (WebAssembly 3.0, shipped in Chrome 112, Firefox 121 and Safari 18.2).
    pub const RETURN_CALL: u8 = 0x12;
    pub const RETURN_CALL_INDIRECT: u8 = 0x13;
    pub const DROP: u8 = 0x1a;
    pub const SELECT: u8 = 0x1b;
    pub const LOCAL_GET: u8 = 0x20;
    pub const LOCAL_SET: u8 = 0x21;
    pub const LOCAL_TEE: u8 = 0x22;
    pub const I32_LOAD: u8 = 0x28;
    pub const I64_LOAD: u8 = 0x29;
    pub const I32_LOAD8_U: u8 = 0x2d;
    pub const I64_LOAD8_S: u8 = 0x30;
    pub const I64_LOAD8_U: u8 = 0x31;
    pub const I64_LOAD16_S: u8 = 0x32;
    pub const I64_LOAD16_U: u8 = 0x33;
    pub const I64_LOAD32_S: u8 = 0x34;
    pub const I64_LOAD32_U: u8 = 0x35;
    pub const I32_STORE: u8 = 0x36;
    pub const I64_STORE: u8 = 0x37;
    pub const I32_STORE16: u8 = 0x3b;
    pub const I64_STORE8: u8 = 0x3c;
    pub const I64_STORE16: u8 = 0x3d;
    pub const I64_STORE32: u8 = 0x3e;
    pub const I32_CONST: u8 = 0x41;
    pub const I64_CONST: u8 = 0x42;
    pub const I32_EQZ: u8 = 0x45;
    pub const I32_NE: u8 = 0x47;
    pub const I32_LT_S: u8 = 0x48;
    pub const I32_LT_U: u8 = 0x49;
    pub const I32_LE_S: u8 = 0x4c;
    pub const I32_LE_U: u8 = 0x4d;
    pub const I32_GE_U: u8 = 0x4f;
    pub const I64_GE_U: u8 = 0x5a;
    pub const I64_EQZ: u8 = 0x50;
    pub const I64_EQ: u8 = 0x51;
    pub const I64_NE: u8 = 0x52;
    pub const I64_LT_S: u8 = 0x53;
    pub const I64_LT_U: u8 = 0x54;
    pub const I64_GT_U: u8 = 0x56;
    pub const I64_GE_S: u8 = 0x59;
    pub const I64_LE_S: u8 = 0x57;
    pub const I64_LE_U: u8 = 0x58;
    /// The float compares are ordered: false with a NaN operand.
    pub const F32_EQ: u8 = 0x5b;
    pub const F32_LT: u8 = 0x5d;
    pub const F64_EQ: u8 = 0x61;
    pub const F64_LT: u8 = 0x63;
    pub const I32_CLZ: u8 = 0x67;
    pub const I32_CTZ: u8 = 0x68;
    pub const I32_ADD: u8 = 0x6a;
    pub const I32_MUL: u8 = 0x6c;
    pub const I32_SUB: u8 = 0x6b;
    pub const I32_AND: u8 = 0x71;
    pub const I32_OR: u8 = 0x72;
    pub const I32_XOR: u8 = 0x73;
    pub const I32_SHL: u8 = 0x74;
    pub const I32_SHR_S: u8 = 0x75;
    pub const I32_SHR_U: u8 = 0x76;
    pub const I32_ROTL: u8 = 0x77;
    pub const I32_ROTR: u8 = 0x78;
    pub const I64_CLZ: u8 = 0x79;
    pub const I64_CTZ: u8 = 0x7a;
    pub const I64_POPCNT: u8 = 0x7b;
    pub const I64_ADD: u8 = 0x7c;
    pub const I64_SUB: u8 = 0x7d;
    pub const I64_MUL: u8 = 0x7e;
    pub const I64_DIV_S: u8 = 0x7f;
    pub const I64_DIV_U: u8 = 0x80;
    pub const I64_AND: u8 = 0x83;
    pub const I64_OR: u8 = 0x84;
    pub const I64_XOR: u8 = 0x85;
    pub const I64_SHL: u8 = 0x86;
    pub const I64_SHR_S: u8 = 0x87;
    pub const I64_SHR_U: u8 = 0x88;
    pub const I64_ROTL: u8 = 0x89;
    pub const I64_ROTR: u8 = 0x8a;
    /// Round to the nearest integer, ties to even.
    pub const F32_NEAREST: u8 = 0x90;
    pub const F32_SQRT: u8 = 0x91;
    pub const F32_ADD: u8 = 0x92;
    pub const F32_SUB: u8 = 0x93;
    pub const F32_MUL: u8 = 0x94;
    pub const F32_DIV: u8 = 0x95;
    pub const F64_NEAREST: u8 = 0x9e;
    pub const F64_SQRT: u8 = 0x9f;
    pub const F64_ADD: u8 = 0xa0;
    pub const F64_SUB: u8 = 0xa1;
    pub const F64_MUL: u8 = 0xa2;
    pub const F64_DIV: u8 = 0xa3;
    pub const I32_WRAP_I64: u8 = 0xa7;
    /// The truncations trap on a NaN or an out-of-range value: only reach them in range.
    pub const I32_TRUNC_F32_S: u8 = 0xa8;
    pub const I32_TRUNC_F64_S: u8 = 0xaa;
    pub const I64_TRUNC_F32_S: u8 = 0xae;
    pub const I64_TRUNC_F64_S: u8 = 0xb0;
    pub const F32_CONVERT_I64_S: u8 = 0xb4;
    pub const F32_DEMOTE_F64: u8 = 0xb6;
    pub const F64_CONVERT_I64_S: u8 = 0xb9;
    pub const F64_PROMOTE_F32: u8 = 0xbb;
    pub const I32_REINTERPRET_F32: u8 = 0xbc;
    pub const I64_REINTERPRET_F64: u8 = 0xbd;
    pub const F32_REINTERPRET_I32: u8 = 0xbe;
    pub const F64_REINTERPRET_I64: u8 = 0xbf;
    pub const I64_EXTEND_I32_S: u8 = 0xac;
    pub const I64_EXTEND_I32_U: u8 = 0xad;
    pub const I32_EXTEND8_S: u8 = 0xc0;
    pub const I32_EXTEND16_S: u8 = 0xc1;
    pub const I64_EXTEND8_S: u8 = 0xc2;
    pub const I64_EXTEND16_S: u8 = 0xc3;
    pub const I64_EXTEND32_S: u8 = 0xc4;
    /// The prefix of the fixed-width SIMD instructions; the opcodes in `simd` follow it as a
    /// LEB128 number (WebAssembly 2.0, shipped in Chrome 91, Firefox 89 and Safari 16.4).
    pub const SIMD_PREFIX: u8 = 0xfd;
}

/// Fixed-width SIMD opcodes (after `op::SIMD_PREFIX`).
pub(crate) mod simd {
    pub const V128_LOAD: u32 = 0x00;
    /// One byte (word) from memory in every byte (word) of the vector.
    pub const V128_LOAD8_SPLAT: u32 = 0x07;
    pub const V128_LOAD16_SPLAT: u32 = 0x08;
    pub const V128_LOAD32_SPLAT: u32 = 0x09;
    pub const V128_LOAD64_SPLAT: u32 = 0x0a;
    pub const V128_STORE: u32 = 0x0b;
    /// Followed by the 16 bytes of the constant (`Code::v128_const`).
    pub const V128_CONST: u32 = 0x0c;
    /// Followed by 16 lane indices into the 32 bytes of its two operands (`Code::shuffle`).
    pub const I8X16_SHUFFLE: u32 = 0x0d;
    pub const I8X16_SWIZZLE: u32 = 0x0e;
    pub const I8X16_SPLAT: u32 = 0x0f;
    pub const I16X8_SPLAT: u32 = 0x10;
    pub const I32X4_SPLAT: u32 = 0x11;
    pub const I64X2_SPLAT: u32 = 0x12;
    /// The extract_lane and replace_lane opcodes take the lane as an immediate byte
    /// (`Code::extract_lane`). The byte and word extracts give an i32, sign- (`_s`) or
    /// zero-extended (`_u`); a replace takes an i32 (i64 for i64x2) and keeps its low bits.
    pub const I8X16_EXTRACT_LANE_U: u32 = 0x16;
    pub const I8X16_REPLACE_LANE: u32 = 0x17;
    pub const I16X8_EXTRACT_LANE_S: u32 = 0x18;
    pub const I16X8_EXTRACT_LANE_U: u32 = 0x19;
    pub const I16X8_REPLACE_LANE: u32 = 0x1a;
    pub const I32X4_EXTRACT_LANE: u32 = 0x1b;
    pub const I32X4_REPLACE_LANE: u32 = 0x1c;
    pub const I64X2_EXTRACT_LANE: u32 = 0x1d;
    pub const I64X2_REPLACE_LANE: u32 = 0x1e;
    pub const F32X4_EXTRACT_LANE: u32 = 0x1f;
    pub const F32X4_REPLACE_LANE: u32 = 0x20;
    pub const F64X2_EXTRACT_LANE: u32 = 0x21;
    pub const F64X2_REPLACE_LANE: u32 = 0x22;
    pub const I8X16_EQ: u32 = 0x23;
    pub const I8X16_NE: u32 = 0x24;
    pub const I8X16_LT_S: u32 = 0x25;
    pub const I8X16_LT_U: u32 = 0x26;
    pub const I8X16_GT_S: u32 = 0x27;
    pub const I8X16_GT_U: u32 = 0x28;
    pub const I8X16_LE_S: u32 = 0x29;
    pub const I8X16_LE_U: u32 = 0x2a;
    pub const I8X16_GE_S: u32 = 0x2b;
    pub const I8X16_GE_U: u32 = 0x2c;
    pub const I16X8_EQ: u32 = 0x2d;
    pub const I16X8_NE: u32 = 0x2e;
    pub const I16X8_LT_S: u32 = 0x2f;
    pub const I16X8_LT_U: u32 = 0x30;
    pub const I16X8_GT_S: u32 = 0x31;
    pub const I16X8_GT_U: u32 = 0x32;
    pub const I16X8_LE_S: u32 = 0x33;
    pub const I16X8_LE_U: u32 = 0x34;
    pub const I16X8_GE_S: u32 = 0x35;
    pub const I16X8_GE_U: u32 = 0x36;
    pub const I32X4_EQ: u32 = 0x37;
    pub const I32X4_NE: u32 = 0x38;
    pub const I32X4_LT_S: u32 = 0x39;
    pub const I32X4_LT_U: u32 = 0x3a;
    pub const I32X4_GT_S: u32 = 0x3b;
    pub const I32X4_GT_U: u32 = 0x3c;
    pub const I32X4_LE_S: u32 = 0x3d;
    pub const I32X4_LE_U: u32 = 0x3e;
    pub const I32X4_GE_S: u32 = 0x3f;
    pub const I32X4_GE_U: u32 = 0x40;
    /// Ordered compares: false where either operand is NaN.
    /// The float compares are ordered (false with a NaN operand) except `ne` (true).
    pub const F32X4_EQ: u32 = 0x41;
    pub const F32X4_NE: u32 = 0x42;
    pub const F32X4_LT: u32 = 0x43;
    pub const F32X4_GT: u32 = 0x44;
    pub const F32X4_LE: u32 = 0x45;
    pub const F32X4_GE: u32 = 0x46;
    pub const F64X2_EQ: u32 = 0x47;
    pub const F64X2_NE: u32 = 0x48;
    pub const F64X2_LT: u32 = 0x49;
    pub const F64X2_GT: u32 = 0x4a;
    pub const F64X2_LE: u32 = 0x4b;
    pub const F64X2_GE: u32 = 0x4c;
    pub const V128_NOT: u32 = 0x4d;
    pub const V128_AND: u32 = 0x4e;
    pub const V128_ANDNOT: u32 = 0x4f;
    pub const V128_OR: u32 = 0x50;
    pub const V128_XOR: u32 = 0x51;
    /// `v128.bitselect(a, b, c)`: the bits of `a` where `c` is set, of `b` elsewhere.
    pub const V128_BITSELECT: u32 = 0x52;
    /// 1 when any bit of the vector is set.
    pub const V128_ANY_TRUE: u32 = 0x53;
    /// Four (eight) bytes from memory into the low lane, the rest zero.
    pub const V128_LOAD32_ZERO: u32 = 0x5c;
    pub const V128_LOAD64_ZERO: u32 = 0x5d;
    /// The two doubles rounded to singles in the low half, the high half zero.
    pub const F32X4_DEMOTE_F64X2_ZERO: u32 = 0x5e;
    /// The low two singles widened to doubles.
    pub const F64X2_PROMOTE_LOW_F32X4: u32 = 0x5f;
    pub const I8X16_ABS: u32 = 0x60;
    pub const I8X16_BITMASK: u32 = 0x64;
    /// The narrows read both operands as signed and saturate to the narrower signed (`_s`) or
    /// unsigned (`_u`) range, the first operand's elements first: packsswb/packuswb exactly.
    pub const I8X16_NARROW_I16X8_S: u32 = 0x65;
    pub const I8X16_NARROW_I16X8_U: u32 = 0x66;
    /// Round to the nearest integer, ties to even.
    pub const F32X4_NEAREST: u32 = 0x6a;
    pub const I8X16_SHR_S: u32 = 0x6c;
    pub const I8X16_SHR_U: u32 = 0x6d;
    pub const I8X16_ADD: u32 = 0x6e;
    pub const I8X16_ADD_SAT_S: u32 = 0x6f;
    pub const I8X16_ADD_SAT_U: u32 = 0x70;
    pub const I8X16_SUB: u32 = 0x71;
    pub const I8X16_SUB_SAT_S: u32 = 0x72;
    pub const I8X16_SUB_SAT_U: u32 = 0x73;
    pub const I8X16_MIN_S: u32 = 0x76;
    pub const I8X16_MIN_U: u32 = 0x77;
    pub const I8X16_MAX_S: u32 = 0x78;
    pub const I8X16_MAX_U: u32 = 0x79;
    pub const I8X16_AVGR_U: u32 = 0x7b;
    pub const I16X8_ABS: u32 = 0x80;
    /// The sign bit of every element, element `n` in bit `n` of the i32 (`i8x16.bitmask` too).
    pub const I16X8_BITMASK: u32 = 0x84;
    pub const I16X8_NARROW_I32X4_S: u32 = 0x85;
    pub const I16X8_NARROW_I32X4_U: u32 = 0x86;
    /// The low half's elements sign- (`_s`) or zero-extended (`_u`) to twice the width.
    pub const I16X8_EXTEND_LOW_I8X16_S: u32 = 0x87;
    pub const I16X8_EXTEND_LOW_I8X16_U: u32 = 0x89;
    pub const I16X8_SHL: u32 = 0x8b;
    pub const I16X8_SHR_S: u32 = 0x8c;
    pub const I16X8_SHR_U: u32 = 0x8d;
    pub const I16X8_ADD: u32 = 0x8e;
    pub const I16X8_ADD_SAT_S: u32 = 0x8f;
    pub const I16X8_ADD_SAT_U: u32 = 0x90;
    pub const I16X8_SUB: u32 = 0x91;
    pub const I16X8_SUB_SAT_S: u32 = 0x92;
    pub const I16X8_SUB_SAT_U: u32 = 0x93;
    pub const F64X2_NEAREST: u32 = 0x94;
    pub const I16X8_MUL: u32 = 0x95;
    pub const I16X8_MIN_S: u32 = 0x96;
    pub const I16X8_MIN_U: u32 = 0x97;
    pub const I16X8_MAX_S: u32 = 0x98;
    pub const I16X8_MAX_U: u32 = 0x99;
    pub const I16X8_AVGR_U: u32 = 0x9b;
    pub const I32X4_ABS: u32 = 0xa0;
    /// 1 when no element is zero.
    pub const I32X4_ALL_TRUE: u32 = 0xa3;
    pub const I32X4_BITMASK: u32 = 0xa4;
    pub const I32X4_EXTEND_LOW_I16X8_S: u32 = 0xa7;
    pub const I32X4_EXTEND_LOW_I16X8_U: u32 = 0xa9;
    pub const I32X4_SHL: u32 = 0xab;
    pub const I32X4_SHR_S: u32 = 0xac;
    pub const I32X4_SHR_U: u32 = 0xad;
    pub const I32X4_ADD: u32 = 0xae;
    pub const I32X4_SUB: u32 = 0xb1;
    pub const I32X4_MUL: u32 = 0xb5;
    pub const I32X4_MIN_S: u32 = 0xb6;
    pub const I32X4_MIN_U: u32 = 0xb7;
    pub const I32X4_MAX_S: u32 = 0xb8;
    pub const I32X4_MAX_U: u32 = 0xb9;
    /// Signed word products, adjacent pairs added into dwords, wrapping: pmaddwd exactly.
    pub const I32X4_DOT_I16X8_S: u32 = 0xba;
    /// The 32-bit products of the low (high) four words of both operands.
    pub const I32X4_EXTMUL_LOW_I16X8_S: u32 = 0xbc;
    pub const I32X4_EXTMUL_HIGH_I16X8_S: u32 = 0xbd;
    pub const I32X4_EXTMUL_LOW_I16X8_U: u32 = 0xbe;
    pub const I32X4_EXTMUL_HIGH_I16X8_U: u32 = 0xbf;
    pub const I64X2_ALL_TRUE: u32 = 0xc3;
    pub const I64X2_BITMASK: u32 = 0xc4;
    pub const I64X2_EXTEND_LOW_I32X4_S: u32 = 0xc7;
    pub const I64X2_EXTEND_LOW_I32X4_U: u32 = 0xc9;
    pub const I64X2_SHL: u32 = 0xcb;
    pub const I64X2_SHR_S: u32 = 0xcc;
    pub const I64X2_SHR_U: u32 = 0xcd;
    pub const I64X2_ADD: u32 = 0xce;
    pub const I64X2_SUB: u32 = 0xd1;
    pub const I64X2_EQ: u32 = 0xd6;
    /// i64x2 has only the signed orderings.
    pub const I64X2_NE: u32 = 0xd7;
    pub const I64X2_LT_S: u32 = 0xd8;
    pub const I64X2_GT_S: u32 = 0xd9;
    pub const I64X2_LE_S: u32 = 0xda;
    pub const I64X2_GE_S: u32 = 0xdb;
    /// The 64-bit products of the low two dwords of both operands.
    pub const I64X2_EXTMUL_LOW_I32X4_S: u32 = 0xdc;
    pub const I64X2_EXTMUL_LOW_I32X4_U: u32 = 0xde;
    /// Clear and flip the sign bit, of a NaN too.
    pub const F32X4_ABS: u32 = 0xe0;
    pub const F32X4_NEG: u32 = 0xe1;
    pub const F64X2_ABS: u32 = 0xec;
    pub const F64X2_NEG: u32 = 0xed;
    /// The float arithmetic rounds to nearest-even, as IEEE 754 defines it; a NaN result's bits
    /// are not deterministic.
    pub const F32X4_SQRT: u32 = 0xe3;
    pub const F32X4_ADD: u32 = 0xe4;
    pub const F32X4_SUB: u32 = 0xe5;
    pub const F32X4_MUL: u32 = 0xe6;
    pub const F32X4_DIV: u32 = 0xe7;
    pub const F64X2_SQRT: u32 = 0xef;
    pub const F64X2_ADD: u32 = 0xf0;
    pub const F64X2_SUB: u32 = 0xf1;
    pub const F64X2_MUL: u32 = 0xf2;
    pub const F64X2_DIV: u32 = 0xf3;
    /// `b < a ? b : a`: a NaN gives the first operand.
    pub const F64X2_PMIN: u32 = 0xf6;
    /// Saturating truncations toward zero (a NaN gives 0), and the signed conversions.
    pub const I32X4_TRUNC_SAT_F32X4_S: u32 = 0xf8;
    pub const F32X4_CONVERT_I32X4_S: u32 = 0xfa;
    /// The two dwords in the low half, the high half zero.
    pub const I32X4_TRUNC_SAT_F64X2_S_ZERO: u32 = 0xfc;
    /// The low two dwords.
    pub const F64X2_CONVERT_LOW_I32X4_S: u32 = 0xfe;
    /// Relaxed SIMD: `a * b + c` and `-(a * b) + c`, rounded once or twice as the engine likes
    /// (`wasm::probe_fused`).
    pub const F32X4_RELAXED_MADD: u32 = 0x105;
    pub const F32X4_RELAXED_NMADD: u32 = 0x106;
    pub const F64X2_RELAXED_MADD: u32 = 0x107;
    pub const F64X2_RELAXED_NMADD: u32 = 0x108;
}

/// Appends `value` as unsigned LEB128.
pub(crate) fn leb_u32(out: &mut Vec<u8>, mut value: u32) {
    loop {
        let byte = (value & 0x7f) as u8;
        value >>= 7;
        if value == 0 {
            out.push(byte);
            return;
        }
        out.push(byte | 0x80);
    }
}

/// Appends `value` as signed LEB128 (the encoding of `i32.const` and `i64.const` operands).
pub(crate) fn leb_i64(out: &mut Vec<u8>, mut value: i64) {
    loop {
        let byte = (value & 0x7f) as u8;
        value >>= 7;
        let done = (value == 0 && byte & 0x40 == 0) || (value == -1 && byte & 0x40 != 0);
        if done {
            out.push(byte);
            return;
        }
        out.push(byte | 0x80);
    }
}

/// The instructions of one function body.
#[derive(Default)]
pub(crate) struct Code {
    pub bytes: Vec<u8>,
    /// Structured constructs (`block`, `if`, `loop`) open at the end of `bytes`, for branch
    /// label depths (`Code::depth`).
    depth: u32,
    pub hints: Vec<BranchHint>,
    /// What the `jit-profile` feature notes; empty without it.
    #[cfg(target_arch = "wasm32")]
    pub recorder: Recorder,
}

/// Which way a conditional branch of a function nearly always goes, for the engine's optimizing
/// compiler (the branch hinting proposal, on in V8 since 13.x): the other side then goes out of
/// line, and what lives across a call there is spilled there, not on the way everything takes.
/// An engine that does not know the section skips it.
#[derive(Clone, Copy, PartialEq, Debug)]
pub(crate) struct BranchHint {
    /// Offset of the `if` or `br_if` in `Code::bytes`.
    pub at: u32,
    /// The condition is nearly always not zero, rather than zero.
    pub likely: bool,
}

/// What the `jit-profile` feature counts (`jit/profile.rs`); nothing without it.
#[cfg(target_arch = "wasm32")]
impl Code {
    /// What the operators emitted until `leave_role` are for.
    #[inline]
    pub fn enter_role(&mut self, role: Role) -> Role {
        self.recorder.enter_role(self.bytes.len(), role)
    }

    #[inline]
    pub fn leave_role(&mut self, outer: Role) {
        self.recorder.leave_role(self.bytes.len(), outer);
    }

    /// Counts the executions of the code from here to the next `count_from` or `count_end`:
    /// that of guest instruction `insn`, or an exit or slow path, `tail`. Needs nothing of the
    /// operand stack, so it may go anywhere.
    #[cfg_attr(not(jit_profile), inline, allow(unused_variables))]
    pub fn count_from(&mut self, insn: Option<usize>, tail: &'static str) {
        #[cfg(jit_profile)]
        if let Some((counter, address)) = self.recorder.claim_counter(self.bytes.len()) {
            self.i32_const(address as i32)
                .i32_const(address as i32)
                .mem(op::I64_LOAD, 0)
                .i64_const(1)
                .op(op::I64_ADD)
                .mem(op::I64_STORE, 0);
            self.recorder.begin(insn, tail, counter, self.bytes.len());
        }
    }

    /// `count_from` for a rarely taken arm in the middle of an instruction's code, just after
    /// the `if` or `else` that opens it; `resume_count` goes on with the instruction's own span
    /// after the arm.
    #[inline]
    pub fn count_arm(&mut self, tail: &'static str) -> Interrupted {
        let interrupted = self.recorder.interrupt();
        self.count_from(None, tail);
        interrupted
    }

    #[inline]
    pub fn resume_count(&mut self, interrupted: Interrupted) {
        self.recorder.resume(interrupted, self.bytes.len());
    }
}

/// The length of the operator `code` starts with, and whether `jit-profile` counts it: not the
/// structure an engine makes no code of. `None` for an operator nothing here emits yet, which
/// belongs in this table then.
#[cfg(any(test, jit_profile))]
pub(crate) fn measure_operator(code: &[u8]) -> Option<(usize, bool)> {
    let leb = |at: usize| Some(at + 1 + code[at..].iter().position(|byte| byte & 0x80 == 0)?);
    let counted = !matches!(
        *code.first()?,
        op::UNREACHABLE | op::BLOCK | op::LOOP | op::ELSE | op::END | 0x01
    );
    let length = match code[0] {
        // `block`, `loop` and `if` with a one-byte block type.
        0x02..=0x04 => 2,
        // br, br_if, call, return_call; locals and globals; constants
        0x0c | 0x0d | 0x10 | 0x12 | 0x20..=0x24 | 0x41 | 0x42 => leb(1)?,
        // br_table: a count, that many labels and the default
        0x0e => {
            let (mut at, labels) = (leb(1)?, code.get(1).filter(|&&count| count < 0x80)?);
            for _ in 0..=*labels {
                at = leb(at)?;
            }
            at
        }
        0x11 | 0x13 | 0x28..=0x3e => leb(leb(1)?)?,
        0x43 => 5,
        0x44 => 9,
        // The saturating truncations, memory.copy and memory.fill.
        0xfc => match code.get(1)? {
            0..=7 => 2,
            10 => 4,
            11 => 3,
            _ => return None,
        },
        op::SIMD_PREFIX => {
            let after = leb(1)?;
            let low = (code[1] & 0x7f) as u32;
            let opcode = match code[1..after] {
                [_] => low,
                [_, high] => low | (high as u32) << 7,
                _ => return None,
            };
            match opcode {
                0x00..=0x0b | 0x5c | 0x5d => leb(leb(after)?)?,
                simd::V128_CONST | simd::I8X16_SHUFFLE => after + 16,
                0x15..=0x22 => after + 1,
                // Loads and stores of one lane: a memarg, then the lane.
                0x54..=0x5b => leb(leb(after)?)? + 1,
                _ => after,
            }
        }
        // Atomics: only the fence has no memarg.
        0xfe => match code.get(1)? {
            0x03 => 3,
            _ => leb(leb(leb(1)?)?)?,
        },
        0x00 | 0x01 | 0x05 | 0x0b | 0x0f | 0x1a | 0x1b | 0x45..=0xc4 => 1,
        _ => return None,
    };
    (length <= code.len()).then_some((length, counted))
}

impl Code {
    pub fn op(&mut self, opcode: u8) -> &mut Self {
        self.bytes.push(opcode);
        if opcode == op::END {
            // The function's own `end` closes nothing that was opened here.
            self.depth = self.depth.saturating_sub(1);
        }
        self
    }

    /// How many `block`/`if`/`loop` constructs are open: a `br` to the construct opened when
    /// this was `d` takes the label `depth() - d`.
    pub fn depth(&self) -> u32 {
        self.depth
    }

    pub fn i32_const(&mut self, value: i32) -> &mut Self {
        self.bytes.push(op::I32_CONST);
        leb_i64(&mut self.bytes, value as i64);
        self
    }

    pub fn i64_const(&mut self, value: i64) -> &mut Self {
        self.bytes.push(op::I64_CONST);
        leb_i64(&mut self.bytes, value);
        self
    }

    pub fn local_get(&mut self, index: u32) -> &mut Self {
        self.bytes.push(op::LOCAL_GET);
        leb_u32(&mut self.bytes, index);
        self
    }

    pub fn local_set(&mut self, index: u32) -> &mut Self {
        self.bytes.push(op::LOCAL_SET);
        leb_u32(&mut self.bytes, index);
        self
    }

    pub fn local_tee(&mut self, index: u32) -> &mut Self {
        self.bytes.push(op::LOCAL_TEE);
        leb_u32(&mut self.bytes, index);
        self
    }

    /// A load or store: the opcode, then the memarg. The alignment is only a hint to the engine,
    /// and guest accesses are unaligned, so it is always 0 (byte alignment).
    pub fn mem(&mut self, opcode: u8, offset: u32) -> &mut Self {
        self.bytes.push(opcode);
        leb_u32(&mut self.bytes, 0);
        leb_u32(&mut self.bytes, offset);
        self
    }

    pub fn begin_if(&mut self, block_type: u8) -> &mut Self {
        self.bytes.push(op::IF);
        self.bytes.push(block_type);
        self.depth += 1;
        self
    }

    /// Says of the `if` or `br_if` emitted next that its condition nearly always holds, or
    /// (`likely` false) that it hardly ever does (`BranchHint`).
    pub fn hint(&mut self, likely: bool) -> &mut Self {
        self.hints.push(BranchHint {
            at: self.bytes.len() as u32,
            likely,
        });
        self
    }

    /// `loop`: a `br` to it goes back to its start.
    pub fn begin_loop(&mut self, block_type: u8) -> &mut Self {
        self.bytes.push(op::LOOP);
        self.bytes.push(block_type);
        self.depth += 1;
        self
    }

    /// A fixed-width SIMD instruction without immediates (`simd`).
    pub fn simd(&mut self, opcode: u32) -> &mut Self {
        self.bytes.push(op::SIMD_PREFIX);
        leb_u32(&mut self.bytes, opcode);
        self
    }

    /// `v128.const`, little-endian like the lanes of a guest vector register.
    pub fn v128_const(&mut self, value: u128) -> &mut Self {
        self.simd(simd::V128_CONST);
        self.bytes.extend_from_slice(&value.to_le_bytes());
        self
    }

    /// `i8x16.shuffle`: byte `i` of the result is byte `lanes[i]` of the first operand followed
    /// by the second (0..32).
    pub fn shuffle(&mut self, lanes: [u8; 16]) -> &mut Self {
        self.simd(simd::I8X16_SHUFFLE);
        self.bytes.extend_from_slice(&lanes);
        self
    }

    /// An `extract_lane` or `replace_lane` opcode with its lane immediate.
    pub fn extract_lane(&mut self, opcode: u32, lane: u8) -> &mut Self {
        self.simd(opcode);
        self.bytes.push(lane);
        self
    }

    /// `v128.load` or `v128.store` with its memarg (byte alignment, as for `mem`).
    pub fn simd_mem(&mut self, opcode: u32, offset: u32) -> &mut Self {
        self.simd(opcode);
        leb_u32(&mut self.bytes, 0);
        leb_u32(&mut self.bytes, offset);
        self
    }

    pub fn br(&mut self, label: u32) -> &mut Self {
        self.bytes.push(op::BR);
        leb_u32(&mut self.bytes, label);
        self
    }

    /// Calls function `index`; in a block module that is one of the `import` functions.
    pub fn call(&mut self, index: u32) -> &mut Self {
        self.bytes.push(op::CALL);
        leb_u32(&mut self.bytes, index);
        self
    }

    /// `call`, replacing this frame (see `return_call_indirect`).
    pub fn return_call(&mut self, index: u32) -> &mut Self {
        self.bytes.push(op::RETURN_CALL);
        leb_u32(&mut self.bytes, index);
        self
    }

    pub fn call_indirect(&mut self, type_index: u32) -> &mut Self {
        self.bytes.push(op::CALL_INDIRECT);
        leb_u32(&mut self.bytes, type_index);
        leb_u32(&mut self.bytes, 0);
        self
    }

    /// Calls `import` function `import` the way `calls` says.
    pub fn call_import(&mut self, import: u32, calls: &Calls) -> &mut Self {
        match calls {
            Calls::Table(slots) => self
                .i32_const(slots[import as usize] as i32)
                .call_indirect(IMPORT_TYPES[import as usize]),
            Calls::Imported(_) => self.call(import),
        }
    }

    /// `call_import`, replacing this frame.
    pub fn return_call_import(&mut self, import: u32, calls: &Calls) -> &mut Self {
        match calls {
            Calls::Table(slots) => self
                .i32_const(slots[import as usize] as i32)
                .return_call_indirect(IMPORT_TYPES[import as usize]),
            Calls::Imported(_) => self.return_call(import),
        }
    }

    /// Jumps to the function in the table slot on top of the stack with the arguments below it,
    /// replacing this frame, so a chain of blocks does not grow the stack.
    pub fn return_call_indirect(&mut self, type_index: u32) -> &mut Self {
        self.bytes.push(op::RETURN_CALL_INDIRECT);
        leb_u32(&mut self.bytes, type_index);
        leb_u32(&mut self.bytes, 0);
        self
    }

    /// `block` with no result; `br_if(0)` inside it leaves it.
    pub fn begin_block(&mut self) -> &mut Self {
        self.begin_block_of(BLOCK_VOID)
    }

    pub fn begin_block_of(&mut self, block_type: u8) -> &mut Self {
        self.bytes.push(op::BLOCK);
        self.bytes.push(block_type);
        self.depth += 1;
        self
    }

    pub fn br_if(&mut self, label: u32) -> &mut Self {
        self.bytes.push(op::BR_IF);
        leb_u32(&mut self.bytes, label);
        self
    }

    /// Starts a block function whose parameter `cpu` is null only when the compile worker warms
    /// it up (`www/jit_compiler.js`): it then goes straight to its end and returns 0. The worker
    /// calls it so a few thousand times, which makes V8 optimize it after far fewer runs here.
    /// The way out has to be at the very end (`end_of_warming`), whatever comes in between: V8
    /// charges a run for the machine code between the function's start and where it returned.
    pub fn enter_unless_warming(&mut self, cpu: u32) -> &mut Self {
        self.begin_block()
            .local_get(cpu)
            .op(op::I32_EQZ)
            .hint(false)
            .br_if(0)
    }

    /// Ends the function `enter_unless_warming` started, after the `end` of its body, which
    /// closed that one's `block` instead.
    pub fn end_of_warming(&mut self) -> &mut Self {
        self.i64_const(0).op(op::END)
    }
}

/// The function types every module declares, in this order; `emit_wasm.rs` names them by index.
/// A helper's type must match the Rust `extern "C"` signature exactly (a pointer is i32, a `u64`
/// is i64) or the module fails to instantiate (an import) or traps (`call_indirect`), which
/// would take the whole emulator down.
pub(crate) const BLOCK_TYPE: u32 = 0;
pub(crate) const EXEC_TYPE: u32 = 1;
pub(crate) const COND_TYPE: u32 = 2;
pub(crate) const LOAD_TYPE: u32 = 3;
pub(crate) const STORE_TYPE: u32 = 4;
/// The linking chain stub: `(cpu: i32, link_cell: i32) -> i64` (`emit_wasm::compile_chain_stub`).
/// A tail call only needs the callee's result to match the caller's, so a block can tail-call it.
pub(crate) const LINK_TYPE: u32 = 5;

/// The functions block code calls (`Code::call_import`): the helpers, the chain stubs and the
/// dispatcher. With `Calls::Imported` a block module imports them, in this order, which makes
/// each one's position its function index; each under its table slot in decimal from module
/// `slot`, and `www/jit_host.js` hands over what that slot holds (a function that throws for slot
/// 0, which a block never calls: an `Addrs` field of 0 means the code is not generated).
pub(crate) mod import {
    pub const EXEC: u32 = 0;
    pub const LOAD: u32 = 1;
    pub const STORE: u32 = 2;
    pub const LOAD_STACK: u32 = 3;
    pub const STORE_STACK: u32 = 4;
    pub const COND: u32 = 5;
    pub const ROTATE_FLAGS: u32 = 6;
    pub const WHOLE_VECTOR: u32 = 7;
    pub const MATERIALIZE_FLAGS: u32 = 8;
    pub const RDTSC: u32 = 9;
    pub const PAUSE: u32 = 10;
    pub const STI: u32 = 11;
    pub const CHAIN: u32 = 12;
    pub const CHAIN_LINK: u32 = 13;
    /// `emit_wasm::compile_dispatch`: tail-calls the block in a table slot, for link cells.
    pub const DISPATCH: u32 = 14;
    /// `helpers::helper_tlb_entry`: the TLB entry an inline probe did not find.
    pub const TLB_ENTRY: u32 = 15;
    pub const COUNT: usize = 16;
}

/// The type of each `import`, by index.
const IMPORT_TYPES: [u32; import::COUNT] = [
    EXEC_TYPE, LOAD_TYPE, STORE_TYPE, LOAD_TYPE, STORE_TYPE, COND_TYPE, COND_TYPE, STORE_TYPE,
    COND_TYPE, COND_TYPE, COND_TYPE, COND_TYPE, BLOCK_TYPE, LINK_TYPE, LINK_TYPE, EXEC_TYPE,
];

/// The table slot of each `import`, by index.
pub(crate) type ImportSlots = [u32; import::COUNT];

/// How block code reaches the `import` functions, which decides what its module imports
/// (`module_of_functions`).
#[derive(Clone, Copy)]
pub(crate) enum Calls {
    /// Through the emulator's function table, which the module imports: `call_indirect` with
    /// the slot as a constant.
    Table(ImportSlots),
    /// As functions the module imports, by `call`; it does not import the table. For engines
    /// that never free an instance that imports a table (`module_of_functions`).
    Imported(ImportSlots),
}

/// The module the `import` functions come from. `www/jit_host.js` and `www/jit_compiler.js`
/// answer for it.
const IMPORT_MODULE: &str = "slot";

const FUNCTION_TYPES: [(&[u8], &[u8]); 6] = [
    (&[I32], &[I64]),
    (&[I32, I32, I64], &[I64]),
    (&[I32, I64], &[I64]),
    (&[I32, I64, I64, I32], &[I64]),
    (&[I32, I64, I64, I64], &[I64]),
    (&[I32, I32], &[I64]),
];

const SECTION_CUSTOM: u8 = 0;
const SECTION_TYPE: u8 = 1;
const SECTION_IMPORT: u8 = 2;
const SECTION_FUNCTION: u8 = 3;
const SECTION_EXPORT: u8 = 7;
const SECTION_CODE: u8 = 10;
const FUNC_TYPE_FORM: u8 = 0x60;
const EXTERN_FUNC: u8 = 0;
const EXTERN_TABLE: u8 = 1;
const EXTERN_MEMORY: u8 = 2;
const REF_FUNCREF: u8 = 0x70;
/// Limits with a minimum and no maximum. The minimum is 0 so any memory or table matches the
/// import; the engine checks the real one against it.
const LIMITS_MIN_ONLY: u8 = 0;

fn name(out: &mut Vec<u8>, text: &str) {
    leb_u32(out, text.len() as u32);
    out.extend_from_slice(text.as_bytes());
}

fn section(module: &mut Vec<u8>, id: u8, contents: &[u8]) {
    module.push(id);
    leb_u32(module, contents.len() as u32);
    module.extend_from_slice(contents);
}

/// One function of a module: its type (one of the `FUNCTION_TYPES`), its body (which must end
/// with its own `end`) and the locals declared after the type's parameters, i32, then i64, then
/// v128.
pub(crate) struct Function<'a> {
    pub type_index: u32,
    pub code: &'a [u8],
    pub hints: &'a [BranchHint],
    pub i32_locals: u32,
    pub i64_locals: u32,
    pub v128_locals: u32,
}

/// A module of `functions`, each exported under its index in decimal ("0", "1", ...), which is
/// how `www/jit_host.js` finds them. It imports `env.memory`, the emulator's linear memory, so
/// the code reads the `Cpu` directly, and what `calls` needs: `env.table`, or the `import`
/// functions. The functions never call each other, so a block's body is the same bytes whichever
/// module it ends up in.
///
/// `Calls::Imported` is for V8 12.4 (Node 22; 13.6 in Node 24 does not), which keeps every
/// instance that imports a table alive as long as the table, along with its own copy of the
/// table's dispatch table, which it grows with the table: a guest that keeps generating code took
/// the page past 8 GB in a minute and a half. It costs elsewhere: fourteen imports made each
/// module slower to instantiate (6% on the Alpine boot under Node 24, with a linked exit's extra
/// tail call through the dispatcher). The chain stubs and the dispatcher, a handful of instances
/// made once, import the table either way (`table_module_of_type`).
pub(crate) fn module_of_functions(functions: &[Function], calls: &Calls) -> Vec<u8> {
    let slots = match calls {
        Calls::Table(_) => return table_module(functions),
        Calls::Imported(slots) => slots,
    };
    let mut import_section = Vec::new();
    leb_u32(&mut import_section, 1 + import::COUNT as u32);
    name(&mut import_section, "env");
    name(&mut import_section, "memory");
    import_section.extend_from_slice(&[EXTERN_MEMORY, LIMITS_MIN_ONLY, 0]);
    for (slot, type_index) in slots.iter().zip(IMPORT_TYPES) {
        name(&mut import_section, IMPORT_MODULE);
        name(&mut import_section, &slot.to_string());
        import_section.push(EXTERN_FUNC);
        leb_u32(&mut import_section, type_index);
    }
    module(functions, &import_section, import::COUNT as u32)
}

/// A module of `functions` that imports `env.memory` and `env.table`.
fn table_module(functions: &[Function]) -> Vec<u8> {
    let mut import_section = Vec::new();
    leb_u32(&mut import_section, 2);
    name(&mut import_section, "env");
    name(&mut import_section, "memory");
    import_section.extend_from_slice(&[EXTERN_MEMORY, LIMITS_MIN_ONLY, 0]);
    name(&mut import_section, "env");
    name(&mut import_section, "table");
    import_section.extend_from_slice(&[EXTERN_TABLE, REF_FUNCREF, LIMITS_MIN_ONLY, 0]);
    module(functions, &import_section, 0)
}

/// A module of one function of type `function_type` (one of the `FUNCTION_TYPES`), exported as
/// "0", that imports `env.memory` and `env.table`: for the code that has to call a function in a
/// table slot it reads at run time (the chain stubs, the dispatcher). No block may be built this
/// way where the table must not be imported (see `module_of_functions`).
pub(crate) fn table_module_of_type(
    function_type: u32,
    code: &[u8],
    i32_locals: u32,
    i64_locals: u32,
) -> Vec<u8> {
    table_module(&[Function {
        type_index: function_type,
        code,
        hints: &[],
        i32_locals,
        i64_locals,
        v128_locals: 0,
    }])
}

/// The module around `functions`, given its import section; `imported_functions` is how many
/// functions that imports, which come first in the function index space.
fn module(functions: &[Function], import_section: &[u8], imported_functions: u32) -> Vec<u8> {
    let mut module = vec![0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00];

    let mut types = Vec::new();
    leb_u32(&mut types, FUNCTION_TYPES.len() as u32);
    for (params, results) in FUNCTION_TYPES {
        types.push(FUNC_TYPE_FORM);
        leb_u32(&mut types, params.len() as u32);
        types.extend_from_slice(params);
        leb_u32(&mut types, results.len() as u32);
        types.extend_from_slice(results);
    }
    section(&mut module, SECTION_TYPE, &types);
    section(&mut module, SECTION_IMPORT, import_section);

    let mut declarations = Vec::new();
    leb_u32(&mut declarations, functions.len() as u32);
    for function in functions {
        leb_u32(&mut declarations, function.type_index);
    }
    section(&mut module, SECTION_FUNCTION, &declarations);

    let mut exports = Vec::new();
    leb_u32(&mut exports, functions.len() as u32);
    for index in 0..functions.len() as u32 {
        name(&mut exports, &index.to_string());
        exports.push(EXTERN_FUNC);
        leb_u32(&mut exports, imported_functions + index);
    }
    section(&mut module, SECTION_EXPORT, &exports);

    let mut code_section = Vec::new();
    leb_u32(&mut code_section, functions.len() as u32);
    let mut hint_section = Vec::new();
    name(&mut hint_section, "metadata.code.branch_hint");
    let hinted = functions
        .iter()
        .filter(|function| !function.hints.is_empty());
    leb_u32(&mut hint_section, hinted.count() as u32);
    for (index, function) in functions.iter().enumerate() {
        let mut body = Vec::new();
        let local_groups = [
            (function.i32_locals, I32),
            (function.i64_locals, I64),
            (function.v128_locals, V128),
        ];
        let declared: Vec<_> = local_groups
            .iter()
            .filter(|(count, _)| *count > 0)
            .collect();
        leb_u32(&mut body, declared.len() as u32);
        for (count, ty) in declared {
            leb_u32(&mut body, *count);
            body.push(*ty);
        }
        if !function.hints.is_empty() {
            leb_u32(&mut hint_section, imported_functions + index as u32);
            leb_u32(&mut hint_section, function.hints.len() as u32);
            for hint in function.hints {
                // From the start of the body, the locals' declarations included.
                leb_u32(&mut hint_section, body.len() as u32 + hint.at);
                hint_section.extend_from_slice(&[1, hint.likely as u8]);
            }
        }
        body.extend_from_slice(function.code);
        leb_u32(&mut code_section, body.len() as u32);
        code_section.extend_from_slice(&body);
    }
    if functions.iter().any(|function| !function.hints.is_empty()) {
        // It belongs right before the code section.
        section(&mut module, SECTION_CUSTOM, &hint_section);
    }
    section(&mut module, SECTION_CODE, &code_section);
    module
}

#[cfg(test)]
mod tests {
    use super::*;

    fn unsigned(value: u32) -> Vec<u8> {
        let mut out = Vec::new();
        leb_u32(&mut out, value);
        out
    }

    fn signed(value: i64) -> Vec<u8> {
        let mut out = Vec::new();
        leb_i64(&mut out, value);
        out
    }

    #[test]
    fn unsigned_leb128_matches_the_spec_examples() {
        assert_eq!(unsigned(0), [0x00]);
        assert_eq!(unsigned(127), [0x7f]);
        assert_eq!(unsigned(128), [0x80, 0x01]);
        assert_eq!(unsigned(624485), [0xe5, 0x8e, 0x26]);
        assert_eq!(unsigned(u32::MAX), [0xff, 0xff, 0xff, 0xff, 0x0f]);
    }

    #[test]
    fn signed_leb128_matches_the_spec_examples() {
        assert_eq!(signed(0), [0x00]);
        assert_eq!(signed(63), [0x3f]);
        assert_eq!(signed(64), [0xc0, 0x00]);
        assert_eq!(signed(-1), [0x7f]);
        assert_eq!(signed(-64), [0x40]);
        assert_eq!(signed(-65), [0xbf, 0x7f]);
        assert_eq!(signed(-123456), [0xc0, 0xbb, 0x78]);
        assert_eq!(
            signed(i64::MIN),
            [0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x7f]
        );
        assert_eq!(
            signed(i64::MAX),
            [0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0x00]
        );
    }

    #[test]
    fn constants_and_memory_operands_are_encoded_with_their_opcode() {
        let mut code = Code::default();
        code.i32_const(-1)
            .i64_const(300)
            .local_get(2)
            .mem(op::I64_LOAD, 200);
        assert_eq!(
            code.bytes,
            [
                0x41, 0x7f, 0x42, 0xac, 0x02, 0x20, 0x02, 0x29, 0x00, 0xc8, 0x01
            ]
        );
    }

    /// A module of one `BLOCK_TYPE` function with these locals, importing slots 1, 2, 3...
    fn block_module(code: &[u8], i32_locals: u32, i64_locals: u32) -> Vec<u8> {
        let function = Function {
            type_index: BLOCK_TYPE,
            code,
            hints: &[],
            i32_locals,
            i64_locals,
            v128_locals: 0,
        };
        module_of_functions(
            &[function],
            &Calls::Imported(core::array::from_fn(|i| i as u32 + 1)),
        )
    }

    #[test]
    fn a_block_module_has_the_header_and_the_sections_in_order() {
        let module = block_module(&[op::END], 2, 3);
        assert_eq!(
            &module[..8],
            [0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00]
        );
        let mut ids = Vec::new();
        let mut offset = 8;
        while offset < module.len() {
            ids.push(module[offset]);
            let mut length = 0usize;
            let mut shift = 0;
            offset += 1;
            loop {
                let byte = module[offset];
                offset += 1;
                length |= ((byte & 0x7f) as usize) << shift;
                shift += 7;
                if byte & 0x80 == 0 {
                    break;
                }
            }
            offset += length;
        }
        assert_eq!(offset, module.len(), "every section length is exact");
        assert_eq!(
            ids,
            [
                SECTION_TYPE,
                SECTION_IMPORT,
                SECTION_FUNCTION,
                SECTION_EXPORT,
                SECTION_CODE
            ]
        );
        // two local groups: 2 x i32, 3 x i64, then the body
        assert!(module.ends_with(&[0x02, 0x02, I32, 0x03, I64, op::END]));
    }

    /// The sections of `module` as (id, contents), checking every length on the way.
    fn sections(module: &[u8]) -> Vec<(u8, &[u8])> {
        let mut out = Vec::new();
        let mut offset = 8;
        while offset < module.len() {
            let id = module[offset];
            let (length, at) = read_leb(module, offset + 1);
            out.push((id, &module[at..at + length as usize]));
            offset = at + length as usize;
        }
        assert_eq!(offset, module.len());
        out
    }

    fn read_leb(bytes: &[u8], mut at: usize) -> (u32, usize) {
        let (mut value, mut shift) = (0u32, 0);
        loop {
            let byte = bytes[at];
            at += 1;
            value |= ((byte & 0x7f) as u32) << shift;
            shift += 7;
            if byte & 0x80 == 0 {
                return (value, at);
            }
        }
    }

    #[test]
    fn a_module_of_several_functions_exports_each_under_its_index() {
        let bodies: [&[u8]; 3] = [
            &[op::END],
            &[op::NOP, op::END],
            &[op::NOP, op::NOP, op::END],
        ];
        let functions: Vec<Function> = bodies
            .iter()
            .enumerate()
            .map(|(i, code)| Function {
                type_index: if i == 1 { LINK_TYPE } else { BLOCK_TYPE },
                code,
                hints: &[],
                i32_locals: i as u32,
                i64_locals: 0,
                v128_locals: 0,
            })
            .collect();
        let module = module_of_functions(&functions, &Calls::Imported([0; import::COUNT]));
        let sections = sections(&module);
        let section = |id| sections.iter().find(|(i, _)| *i == id).unwrap().1;
        assert_eq!(
            section(SECTION_FUNCTION),
            [3, BLOCK_TYPE as u8, LINK_TYPE as u8, BLOCK_TYPE as u8]
        );
        // three exports: the name "0" for the first function after the imported ones, and so on
        let first = import::COUNT as u8;
        assert_eq!(
            section(SECTION_EXPORT),
            [
                3,
                1,
                b'0',
                EXTERN_FUNC,
                first,
                1,
                b'1',
                EXTERN_FUNC,
                first + 1,
                1,
                b'2',
                EXTERN_FUNC,
                first + 2
            ]
        );
        let code = section(SECTION_CODE);
        assert_eq!(code[0], 3);
        // function 2: 2 x i32, two nops
        assert!(code.ends_with(&[6, 1, 2, I32, op::NOP, op::NOP, op::END]));
    }

    /// The (module, name, kind, rest) of each import in an import section.
    fn imports_of(section: &[u8]) -> Vec<(String, String, u8, u32)> {
        let (count, mut at) = read_leb(section, 0);
        let text = |at: &mut usize| {
            let (length, start) = read_leb(section, *at);
            *at = start + length as usize;
            String::from_utf8(section[start..*at].to_vec()).unwrap()
        };
        (0..count)
            .map(|_| {
                let module = text(&mut at);
                let name = text(&mut at);
                let kind = section[at];
                let detail = match kind {
                    EXTERN_FUNC => {
                        let (type_index, next) = read_leb(section, at + 1);
                        at = next;
                        type_index
                    }
                    EXTERN_MEMORY => {
                        at += 3;
                        0
                    }
                    _ => {
                        at += 4;
                        0
                    }
                };
                (module, name, kind, detail)
            })
            .collect()
    }

    #[test]
    fn a_block_module_imports_the_memory_and_its_functions_by_slot_but_never_the_table() {
        let module = block_module(&[op::END], 0, 0);
        let sections = sections(&module);
        let imports = imports_of(
            sections
                .iter()
                .find(|(id, _)| *id == SECTION_IMPORT)
                .unwrap()
                .1,
        );
        assert_eq!(imports.len(), 1 + import::COUNT);
        assert_eq!(
            imports[0],
            ("env".into(), "memory".into(), EXTERN_MEMORY, 0)
        );
        for (index, entry) in imports[1..].iter().enumerate() {
            let slot = index as u32 + 1;
            let expected = (
                IMPORT_MODULE.into(),
                slot.to_string(),
                EXTERN_FUNC,
                IMPORT_TYPES[index],
            );
            assert_eq!(*entry, expected);
        }
        assert_eq!(imports[1 + import::DISPATCH as usize].3, LINK_TYPE);
    }

    #[test]
    fn a_block_module_that_calls_through_the_table_imports_only_the_memory_and_the_table() {
        let function = Function {
            type_index: BLOCK_TYPE,
            code: &[op::END],
            hints: &[],
            i32_locals: 0,
            i64_locals: 0,
            v128_locals: 0,
        };
        let module = module_of_functions(&[function], &Calls::Table([7; import::COUNT]));
        let sections = sections(&module);
        let imports = imports_of(
            sections
                .iter()
                .find(|(id, _)| *id == SECTION_IMPORT)
                .unwrap()
                .1,
        );
        let kinds: Vec<_> = imports
            .iter()
            .map(|(_, name, kind, _)| (name.as_str(), *kind))
            .collect();
        assert_eq!(kinds, [("memory", EXTERN_MEMORY), ("table", EXTERN_TABLE)]);
        let exports = sections
            .iter()
            .find(|(id, _)| *id == SECTION_EXPORT)
            .unwrap()
            .1;
        assert_eq!(exports, [1, 1, b'0', EXTERN_FUNC, 0]);
    }

    #[test]
    fn an_import_is_called_by_index_or_through_its_table_slot() {
        let mut imported = Code::default();
        imported.call_import(import::RDTSC, &Calls::Imported([42; import::COUNT]));
        assert_eq!(imported.bytes, [op::CALL, import::RDTSC as u8]);
        let mut through_table = Code::default();
        through_table.call_import(import::RDTSC, &Calls::Table([42; import::COUNT]));
        assert_eq!(
            through_table.bytes,
            [op::I32_CONST, 42, op::CALL_INDIRECT, COND_TYPE as u8, 0]
        );
    }

    #[test]
    fn a_table_module_imports_the_memory_and_the_table() {
        let module = table_module_of_type(LINK_TYPE, &[op::END], 0, 0);
        let sections = sections(&module);
        let imports = imports_of(
            sections
                .iter()
                .find(|(id, _)| *id == SECTION_IMPORT)
                .unwrap()
                .1,
        );
        let kinds: Vec<_> = imports
            .iter()
            .map(|(_, name, kind, _)| (name.as_str(), *kind))
            .collect();
        assert_eq!(kinds, [("memory", EXTERN_MEMORY), ("table", EXTERN_TABLE)]);
        // exported as "0", function 0
        let exports = sections
            .iter()
            .find(|(id, _)| *id == SECTION_EXPORT)
            .unwrap()
            .1;
        assert_eq!(exports, [1, 1, b'0', EXTERN_FUNC, 0]);
    }

    #[test]
    fn locals_that_are_not_used_are_not_declared() {
        let module = block_module(&[op::END], 0, 1);
        assert!(module.ends_with(&[0x01, 0x01, I64, op::END]));
        let module = block_module(&[op::END], 0, 0);
        assert!(module.ends_with(&[0x00, op::END]));
    }

    #[test]
    fn v128_locals_are_declared_after_the_i64_ones() {
        let function = Function {
            type_index: BLOCK_TYPE,
            code: &[op::END],
            hints: &[],
            i32_locals: 0,
            i64_locals: 1,
            v128_locals: 3,
        };
        let module = module_of_functions(&[function], &Calls::Imported([0; import::COUNT]));
        assert!(module.ends_with(&[0x02, 0x01, I64, 0x03, V128, op::END]));
    }

    #[test]
    fn branch_hints_go_right_before_the_code_with_offsets_into_the_body() {
        let mut code = Code::default();
        code.i32_const(1).hint(true).begin_if(BLOCK_VOID);
        code.op(op::END).op(op::END);
        let function = Function {
            type_index: BLOCK_TYPE,
            code: &code.bytes,
            hints: &code.hints,
            i32_locals: 0,
            i64_locals: 1,
            v128_locals: 0,
        };
        let module = module_of_functions(&[function], &Calls::Table([0; import::COUNT]));
        let sections = sections(&module);
        let position = sections.iter().position(|(id, _)| *id == SECTION_CUSTOM);
        let hints = position.expect("a hint section");
        assert_eq!(sections[hints + 1].0, SECTION_CODE);
        let mut expected = Vec::new();
        name(&mut expected, "metadata.code.branch_hint");
        // one function, number 0, one hint: 3 bytes of locals and 2 of i32.const before the if
        expected.extend_from_slice(&[1, 0, 1, 5, 1, 1]);
        assert_eq!(sections[hints].1, expected);
    }

    #[test]
    fn extract_lane_takes_its_lane_as_a_byte() {
        let mut code = Code::default();
        code.extract_lane(simd::I64X2_EXTRACT_LANE, 1)
            .extract_lane(simd::I32X4_EXTRACT_LANE, 3);
        assert_eq!(code.bytes, [0xfd, 0x1d, 0x01, 0xfd, 0x1b, 0x03]);
    }

    /// The SIMD opcodes past 0x7f take two LEB128 bytes after the prefix (the spec's binary
    /// format lists each as `0xFD` then its number as u32).
    #[test]
    fn every_kind_of_operator_has_its_length() {
        const OFFSET: u32 = 0x1234;
        let slots = [0x4321; import::COUNT];
        type Emit = Box<dyn Fn(&mut Code)>;
        let operators: Vec<(Emit, bool)> = vec![
            (Box::new(|c| _ = c.begin_block()), false),
            (Box::new(|c| _ = c.begin_loop(BLOCK_I64)), false),
            (Box::new(|c| _ = c.begin_if(BLOCK_I64)), true),
            (Box::new(|c| _ = c.op(op::ELSE)), false),
            (Box::new(|c| _ = c.op(op::END)), false),
            (Box::new(|c| _ = c.op(op::I64_ADD)), true),
            (Box::new(|c| _ = c.op(op::RETURN)), true),
            (Box::new(|c| _ = c.br(1)), true),
            (Box::new(|c| _ = c.br_if(200)), true),
            (Box::new(|c| _ = c.call(3)), true),
            (Box::new(|c| _ = c.return_call(300)), true),
            (Box::new(|c| _ = c.call_indirect(EXEC_TYPE)), true),
            (Box::new(|c| _ = c.return_call_indirect(BLOCK_TYPE)), true),
            (Box::new(|c| _ = c.local_get(5)), true),
            (Box::new(|c| _ = c.local_tee(500)), true),
            (Box::new(|c| _ = c.i32_const(-77777)), true),
            (Box::new(|c| _ = c.i64_const(i64::MIN)), true),
            (Box::new(|c| _ = c.mem(op::I64_LOAD, OFFSET)), true),
            (Box::new(|c| _ = c.mem(op::I32_STORE16, 0)), true),
            (Box::new(|c| _ = c.v128_const(1 << 90)), true),
            (Box::new(|c| _ = c.shuffle([9; 16])), true),
            (
                Box::new(|c| _ = c.extract_lane(simd::I64X2_EXTRACT_LANE, 1)),
                true,
            ),
            (Box::new(|c| _ = c.simd_mem(simd::V128_STORE, OFFSET)), true),
            (
                Box::new(|c| _ = c.simd_mem(simd::V128_LOAD64_ZERO, OFFSET)),
                true,
            ),
            (Box::new(|c| _ = c.simd(simd::V128_XOR)), true),
            (
                Box::new(|c| _ = c.simd(simd::I32X4_TRUNC_SAT_F64X2_S_ZERO)),
                true,
            ),
        ];
        for (index, (emit, counted)) in operators.iter().enumerate() {
            let mut code = Code::default();
            emit(&mut code);
            let length = code.bytes.len();
            // What follows must not matter.
            code.bytes.extend_from_slice(&[0xff; 20]);
            assert_eq!(
                measure_operator(&code.bytes),
                Some((length, *counted)),
                "operator {index}"
            );
        }
        let mut call = Code::default();
        call.call_import(import::LOAD, &Calls::Table(slots));
        let (constant, _) = measure_operator(&call.bytes).unwrap();
        let (indirect, _) = measure_operator(&call.bytes[constant..]).unwrap();
        assert_eq!(constant + indirect, call.bytes.len());
    }

    #[test]
    fn simd_opcodes_are_prefixed_and_leb128_encoded() {
        let mut code = Code::default();
        code.simd(simd::I8X16_ADD_SAT_S)
            .simd(simd::I8X16_AVGR_U)
            .simd(simd::I16X8_MUL)
            .simd(simd::I32X4_DOT_I16X8_S)
            .simd(simd::I64X2_EXTMUL_LOW_I32X4_U)
            .simd(simd::I8X16_NARROW_I16X8_U)
            .simd(simd::F32X4_LT)
            .simd(simd::V128_ANY_TRUE)
            .simd(simd::F64X2_DIV)
            .simd(simd::F64X2_CONVERT_LOW_I32X4_S);
        assert_eq!(
            code.bytes,
            [
                0xfd, 0x6f, 0xfd, 0x7b, 0xfd, 0x95, 0x01, 0xfd, 0xba, 0x01, 0xfd, 0xde, 0x01, 0xfd,
                0x66, 0xfd, 0x43, 0xfd, 0x53, 0xfd, 0xf3, 0x01, 0xfd, 0xfe, 0x01
            ]
        );
        let mut code = Code::default();
        code.local_get(1)
            .simd_mem(simd::V128_LOAD32_ZERO, 4)
            .local_get(1)
            .simd_mem(simd::V128_LOAD8_SPLAT, 0);
        assert_eq!(
            code.bytes,
            [
                0x20, 0x01, 0xfd, 0x5c, 0x00, 0x04, 0x20, 0x01, 0xfd, 0x07, 0x00, 0x00
            ]
        );
    }
}
