//! Which VEX and EVEX encodings exist: for every opcode, mandatory prefix and W, the vector
//! lengths, operand kinds, and uses of vvvv, broadcast, rounding, masking and zeroing the
//! instruction has. Anything else is #UD (SDM volume 2, 2.8 "Exception classes" and the EVEX
//! tables of 2.7), which the decoder raises, so neither engine sees such an encoding.
//!
//! The executors need not check any of it, but a new instruction must be listed here before it
//! decodes at all. `hwcorpus/opcode_map.rs` compares the tables with a real CPU over the whole
//! space.

use super::decode::Insn;

/// Vector lengths (VEX.L, EVEX.L'L).
const L128: u16 = 1 << 0;
const L256: u16 = 1 << 1;
const L512: u16 = 1 << 2;
const ALL_LENGTHS: u16 = L128 | L256 | L512;
/// Operand kinds ModRM.rm may have.
const REGISTER: u16 = 1 << 3;
const MEMORY: u16 = 1 << 4;
const RM: u16 = REGISTER | MEMORY;
/// EVEX.b with a memory operand.
const BROADCAST: u16 = 1 << 5;
/// EVEX.b with a register operand: rounding control or suppress-all-exceptions. L'L is then free.
const ROUNDING: u16 = 1 << 6;
/// vvvv names an operand; it must be 1111b otherwise.
const VVVV: u16 = 1 << 7;
/// The same, but only when rm is a register: movss and movsd.
const VVVV_REGISTER_FORM: u16 = 1 << 8;
/// EVEX.aaa may be other than k0.
const MASK: u16 = 1 << 9;
/// EVEX.aaa must be other than k0: gathers and scatters.
const MASK_REQUIRED: u16 = 1 << 10;
/// EVEX.z may be set, under a mask.
const ZEROING: u16 = 1 << 11;
/// The same, but only when rm is a register: a masked store merges.
const ZEROING_REGISTER_FORM: u16 = 1 << 12;

/// Mandatory prefix (pp) and W, one bit each, so that an entry can cover several.
const NP_W0: u8 = 1 << 0;
const NP_W1: u8 = 1 << 1;
const NP: u8 = NP_W0 | NP_W1;
const P66_W0: u8 = 1 << 2;
const P66_W1: u8 = 1 << 3;
const P66: u8 = P66_W0 | P66_W1;
const F3_W0: u8 = 1 << 4;
const F3_W1: u8 = 1 << 5;
const F3: u8 = F3_W0 | F3_W1;
const F2_W0: u8 = 1 << 6;
const F2_W1: u8 = 1 << 7;
const F2: u8 = F2_W0 | F2_W1;
const PREFIXES: usize = 8;

/// `(form, prefixes, opcodes)`, an opcode being `map << 8 | byte`. ModRM.reg selects the
/// instruction for 0F 71-73: bits 12-14 hold it in the EVEX list.
type Entry = (u16, u8, &'static [u16]);

#[rustfmt::skip]
const VEX: &[Entry] = &[
    (L128 | L256 | RM, NP | P66, &[0x110, 0x111, 0x128, 0x129, 0x12e, 0x12f, 0x151, 0x15a]),
    (L128 | L256 | RM, F3 | F2, &[0x112, 0x12c, 0x12d]),
    (L128 | L256 | RM, F3, &[0x116]),
    (L128 | L256 | RM, NP, &[0x152, 0x153, 0x177]),
    (L128 | L256 | RM, NP | P66 | F3, &[0x15b]),
    (L128 | L256 | RM, P66 | F3, &[0x16f, 0x17f]),
    (L128 | L256 | RM, P66 | F3 | F2, &[0x170, 0x1e6]),
    (L128 | L256 | RM, P66_W0, &[0x20e, 0x20f, 0x213, 0x218, 0x258, 0x259, 0x278, 0x279, 0x304, 0x305, 0x31d]),
    (L128 | L256 | RM, P66, &[0x217, 0x21c, 0x21d, 0x21e, 0x220, 0x221, 0x222, 0x223, 0x224, 0x225, 0x230, 0x231, 0x232, 0x233, 0x234, 0x235, 0x308, 0x309]),
    (L128 | L256 | RM | VVVV_REGISTER_FORM, F3 | F2, &[0x110, 0x111]),
    (L128 | RM | VVVV, NP, &[0x112, 0x116, 0x2f2, 0x2f3]),
    (L128 | RM | VVVV, P66, &[0x1c4, 0x320, 0x321, 0x322, 0x341]),
    (L128 | RM | VVVV, NP | F3 | F2, &[0x2f5]),
    (L128 | RM | VVVV, F2, &[0x2f6]),
    (L128 | RM | VVVV, NP | P66 | F3 | F2, &[0x2f7]),
    (L128 | MEMORY | VVVV, P66, &[0x112, 0x116]),
    (L128 | MEMORY, NP | P66, &[0x113, 0x117, 0x191]),
    (L128 | MEMORY, NP, &[0x1ae]),
    (L128 | L256 | RM | VVVV, NP | P66, &[0x114, 0x115, 0x154, 0x155, 0x156, 0x157, 0x1c6]),
    (L128 | L256 | RM | VVVV, F3 | F2, &[0x12a, 0x151, 0x15a]),
    (L128 | L256 | RM | VVVV, F3, &[0x152, 0x153]),
    (L128 | L256 | RM | VVVV, NP | P66 | F3 | F2, &[0x158, 0x159, 0x15c, 0x15d, 0x15e, 0x15f, 0x1c2]),
    (L128 | L256 | RM | VVVV, P66, &[0x160, 0x161, 0x162, 0x163, 0x164, 0x165, 0x166, 0x167, 0x168, 0x169, 0x16a, 0x16b, 0x16c, 0x16d, 0x174, 0x175, 0x176, 0x1d1, 0x1d2, 0x1d3, 0x1d4, 0x1d5, 0x1d8, 0x1d9, 0x1da, 0x1db, 0x1dc, 0x1dd, 0x1de, 0x1df, 0x1e0, 0x1e1, 0x1e2, 0x1e3, 0x1e4, 0x1e5, 0x1e8, 0x1e9, 0x1ea, 0x1eb, 0x1ec, 0x1ed, 0x1ee, 0x1ef, 0x1f1, 0x1f2, 0x1f3, 0x1f4, 0x1f5, 0x1f6, 0x1f8, 0x1f9, 0x1fa, 0x1fb, 0x1fc, 0x1fd, 0x1fe, 0x200, 0x201, 0x202, 0x203, 0x204, 0x205, 0x206, 0x207, 0x208, 0x209, 0x20a, 0x20b, 0x228, 0x229, 0x22b, 0x237, 0x238, 0x239, 0x23a, 0x23b, 0x23c, 0x23d, 0x23e, 0x23f, 0x240, 0x245, 0x247, 0x296, 0x297, 0x298, 0x299, 0x29a, 0x29b, 0x29c, 0x29d, 0x29e, 0x29f, 0x2a6, 0x2a7, 0x2a8, 0x2a9, 0x2aa, 0x2ab, 0x2ac, 0x2ad, 0x2ae, 0x2af, 0x2b6, 0x2b7, 0x2b8, 0x2b9, 0x2ba, 0x2bb, 0x2bc, 0x2bd, 0x2be, 0x2bf, 0x2dc, 0x2dd, 0x2de, 0x2df, 0x30a, 0x30b, 0x30c, 0x30d, 0x30e, 0x30f, 0x340, 0x342, 0x344]),
    (L128 | L256 | RM | VVVV, P66 | F2, &[0x17c, 0x17d, 0x1d0]),
    (L128 | L256 | RM | VVVV, P66_W0, &[0x20c, 0x20d, 0x246, 0x250, 0x251, 0x252, 0x253, 0x2cf, 0x302, 0x34a, 0x34b, 0x34c]),
    (L128 | L256 | RM | VVVV, P66_W1, &[0x3ce, 0x3cf]),
    (L128 | L256 | MEMORY, NP | P66, &[0x12b]),
    (L128 | L256 | MEMORY, P66, &[0x1e7, 0x22a]),
    (L128 | L256 | MEMORY, F2, &[0x1f0]),
    (L256 | REGISTER | VVVV, NP | P66, &[0x141, 0x142, 0x145, 0x146, 0x147, 0x14a]),
    (L256 | REGISTER | VVVV, NP | P66_W0, &[0x14b]),
    (L128 | REGISTER, NP | P66, &[0x144, 0x198, 0x199]),
    (L128 | REGISTER, NP_W0 | P66_W0 | F2, &[0x192, 0x193]),
    (L128 | REGISTER, P66, &[0x1c5, 0x1f7, 0x330, 0x331, 0x332, 0x333]),
    (L128 | L256 | REGISTER, NP | P66, &[0x150]),
    (L128 | L256 | REGISTER, P66, &[0x1d7]),
    (L128 | RM, P66, &[0x16e, 0x1d6, 0x241, 0x2db, 0x314, 0x315, 0x316, 0x317, 0x360, 0x361, 0x362, 0x363, 0x3df]),
    (L128 | RM, P66 | F3, &[0x17e]),
    (L128 | RM, NP | P66, &[0x190]),
    (L128 | RM, F2, &[0x3f0]),
    (L128 | L256 | REGISTER | VVVV, P66, &[0x171, 0x172, 0x173]),
    (L256 | RM | VVVV, P66_W0, &[0x216, 0x236, 0x306, 0x318, 0x338, 0x346]),
    (L256 | RM, P66_W0, &[0x219, 0x319, 0x339]),
    (L256 | RM, P66_W1, &[0x300, 0x301]),
    (L256 | MEMORY, P66_W0, &[0x21a, 0x25a]),
    (L128 | L256 | MEMORY | VVVV, P66_W0, &[0x22c, 0x22d, 0x22e, 0x22f]),
    (L128 | L256 | MEMORY | VVVV, P66, &[0x28c, 0x28e, 0x290, 0x291, 0x292, 0x293]),
];

#[rustfmt::skip]
const EVEX: &[Entry] = &[
    (ALL_LENGTHS | RM | MASK | ZEROING, NP_W0 | P66_W1, &[0x110, 0x128]),
    (ALL_LENGTHS | RM | MASK | ZEROING, F3_W0 | F2_W1, &[0x112]),
    (ALL_LENGTHS | RM | MASK | ZEROING, F3_W0, &[0x116]),
    (ALL_LENGTHS | RM | MASK | ZEROING, P66 | F3 | F2, &[0x16f]),
    (ALL_LENGTHS | RM | MASK | ZEROING, F3 | F2, &[0x170]),
    (ALL_LENGTHS | RM | MASK | ZEROING, P66_W0, &[0x218, 0x225, 0x235, 0x258, 0x278, 0x279]),
    (ALL_LENGTHS | RM | MASK | ZEROING, P66, &[0x21c, 0x21d, 0x220, 0x221, 0x222, 0x223, 0x224, 0x230, 0x231, 0x232, 0x233, 0x234, 0x254, 0x259, 0x262, 0x288, 0x289]),
    (ALL_LENGTHS | RM | VVVV_REGISTER_FORM | MASK | ZEROING, F3_W0 | F2_W1, &[0x110]),
    (ALL_LENGTHS | RM | MASK | ZEROING_REGISTER_FORM, NP_W0 | P66_W1, &[0x111, 0x129]),
    (ALL_LENGTHS | RM | MASK | ZEROING_REGISTER_FORM, P66 | F3 | F2, &[0x17f]),
    (ALL_LENGTHS | RM | MASK | ZEROING_REGISTER_FORM, F3_W0, &[0x210, 0x211, 0x212, 0x213, 0x214, 0x215, 0x220, 0x221, 0x222, 0x223, 0x224, 0x225, 0x230, 0x231, 0x232, 0x233, 0x234, 0x235]),
    (ALL_LENGTHS | RM | MASK | ZEROING_REGISTER_FORM, P66, &[0x263, 0x28a, 0x28b]),
    (ALL_LENGTHS | RM | VVVV_REGISTER_FORM | MASK | ZEROING_REGISTER_FORM, F3_W0 | F2_W1, &[0x111]),
    (L128 | RM | VVVV, NP_W0, &[0x112, 0x116]),
    (L128 | RM | VVVV, P66, &[0x1c4, 0x320, 0x322]),
    (L128 | RM | VVVV, P66_W0, &[0x321]),
    (L128 | MEMORY | VVVV, P66_W1, &[0x112, 0x116]),
    (L128 | MEMORY, NP_W0 | P66_W1, &[0x113, 0x117]),
    (ALL_LENGTHS | RM | BROADCAST | VVVV | MASK | ZEROING, NP_W0 | P66_W1, &[0x114, 0x115, 0x154, 0x155, 0x156, 0x157, 0x1c6]),
    (ALL_LENGTHS | RM | BROADCAST | VVVV | MASK | ZEROING, P66_W0, &[0x162, 0x16a, 0x16b, 0x1fa, 0x1fe, 0x20c, 0x22b, 0x250, 0x251, 0x253, 0x2172, 0x6172]),
    (ALL_LENGTHS | RM | BROADCAST | VVVV | MASK | ZEROING, P66_W1, &[0x16c, 0x16d, 0x1d4, 0x1f4, 0x1fb, 0x20d, 0x228, 0x283, 0x2b4, 0x2b5, 0x3ce, 0x3cf, 0x2173, 0x6173]),
    (ALL_LENGTHS | RM | BROADCAST | VVVV | MASK | ZEROING, P66, &[0x172, 0x1db, 0x1df, 0x1eb, 0x1ef, 0x214, 0x215, 0x239, 0x23b, 0x23d, 0x23f, 0x240, 0x245, 0x246, 0x247, 0x264, 0x265, 0x271, 0x273, 0x276, 0x277, 0x27e, 0x27f, 0x303, 0x325, 0x371, 0x373, 0x1172, 0x4172]),
    (ALL_LENGTHS | RM | BROADCAST | VVVV | MASK | ZEROING, P66_W0 | F3_W0, &[0x252]),
    (ALL_LENGTHS | RM | BROADCAST | VVVV | MASK | ZEROING, F2_W0, &[0x272]),
    (ALL_LENGTHS | RM | ROUNDING | VVVV, F3 | F2, &[0x12a, 0x17b]),
    (ALL_LENGTHS | MEMORY, NP_W0 | P66_W1, &[0x12b]),
    (ALL_LENGTHS | MEMORY, P66_W0, &[0x1e7, 0x22a]),
    (ALL_LENGTHS | RM | ROUNDING, F3 | F2, &[0x12c, 0x12d, 0x178, 0x179]),
    (ALL_LENGTHS | RM | ROUNDING, NP_W0 | P66_W1, &[0x12e, 0x12f]),
    (ALL_LENGTHS | RM | BROADCAST | ROUNDING | MASK | ZEROING, NP_W0 | P66_W1, &[0x151, 0x15a]),
    (ALL_LENGTHS | RM | BROADCAST | ROUNDING | MASK | ZEROING, NP | P66_W0 | F3_W0, &[0x15b]),
    (ALL_LENGTHS | RM | BROADCAST | ROUNDING | MASK | ZEROING, NP | P66, &[0x178, 0x179]),
    (ALL_LENGTHS | RM | BROADCAST | ROUNDING | MASK | ZEROING, P66 | F3 | F2, &[0x17a]),
    (ALL_LENGTHS | RM | BROADCAST | ROUNDING | MASK | ZEROING, P66, &[0x17b, 0x242, 0x326, 0x356]),
    (ALL_LENGTHS | RM | BROADCAST | ROUNDING | MASK | ZEROING, P66_W1 | F3 | F2_W1, &[0x1e6]),
    (ALL_LENGTHS | RM | BROADCAST | ROUNDING | MASK | ZEROING, P66_W0, &[0x308]),
    (ALL_LENGTHS | RM | BROADCAST | ROUNDING | MASK | ZEROING, P66_W1, &[0x309]),
    (ALL_LENGTHS | RM | ROUNDING | VVVV | MASK | ZEROING, F3_W0 | F2_W1, &[0x151, 0x158, 0x159, 0x15a, 0x15c, 0x15d, 0x15e, 0x15f]),
    (ALL_LENGTHS | RM | ROUNDING | VVVV | MASK | ZEROING, P66, &[0x22d, 0x243, 0x299, 0x29b, 0x29d, 0x29f, 0x2a9, 0x2ab, 0x2ad, 0x2af, 0x2b9, 0x2bb, 0x2bd, 0x2bf, 0x327, 0x351, 0x355, 0x357]),
    (ALL_LENGTHS | RM | ROUNDING | VVVV | MASK | ZEROING, P66_W0, &[0x30a]),
    (ALL_LENGTHS | RM | ROUNDING | VVVV | MASK | ZEROING, P66_W1, &[0x30b]),
    (ALL_LENGTHS | RM | BROADCAST | ROUNDING | VVVV | MASK | ZEROING, NP_W0 | P66_W1, &[0x158, 0x159, 0x15c, 0x15d, 0x15e, 0x15f]),
    (ALL_LENGTHS | RM | BROADCAST | ROUNDING | VVVV | MASK | ZEROING, P66, &[0x22c, 0x296, 0x297, 0x298, 0x29a, 0x29c, 0x29e, 0x2a6, 0x2a7, 0x2a8, 0x2aa, 0x2ac, 0x2ae, 0x2b6, 0x2b7, 0x2b8, 0x2ba, 0x2bc, 0x2be, 0x350, 0x354]),
    (ALL_LENGTHS | RM | VVVV | MASK | ZEROING, P66, &[0x160, 0x161, 0x163, 0x167, 0x168, 0x169, 0x1d1, 0x1d5, 0x1d8, 0x1d9, 0x1da, 0x1dc, 0x1dd, 0x1de, 0x1e0, 0x1e1, 0x1e2, 0x1e3, 0x1e4, 0x1e5, 0x1e8, 0x1e9, 0x1ea, 0x1ec, 0x1ed, 0x1ee, 0x1f1, 0x1f5, 0x1f8, 0x1f9, 0x1fc, 0x1fd, 0x200, 0x204, 0x20b, 0x238, 0x23a, 0x23c, 0x23e, 0x24d, 0x24f, 0x266, 0x275, 0x27d, 0x28d, 0x30f, 0x2171, 0x4171, 0x6171]),
    (ALL_LENGTHS | RM | VVVV | MASK | ZEROING, P66_W0, &[0x1d2, 0x1f2, 0x2cf, 0x342]),
    (ALL_LENGTHS | RM | VVVV | MASK | ZEROING, P66_W1, &[0x1d3, 0x1f3, 0x210, 0x211, 0x212, 0x270, 0x272, 0x370, 0x372]),
    (ALL_LENGTHS | RM | VVVV | MASK, P66, &[0x164, 0x165, 0x174, 0x175, 0x33e, 0x33f]),
    (ALL_LENGTHS | RM | VVVV | MASK, P66 | F3, &[0x226]),
    (ALL_LENGTHS | RM | VVVV | MASK, P66_W0, &[0x28f]),
    (ALL_LENGTHS | RM | BROADCAST | VVVV | MASK, P66_W0, &[0x166, 0x176]),
    (ALL_LENGTHS | RM | BROADCAST | VVVV | MASK, P66 | F3, &[0x227]),
    (ALL_LENGTHS | RM | BROADCAST | VVVV | MASK, P66_W1, &[0x229, 0x237]),
    (ALL_LENGTHS | RM | BROADCAST | VVVV | MASK, P66, &[0x31e, 0x31f]),
    (L128 | RM, P66, &[0x16e, 0x314, 0x315, 0x316, 0x317]),
    (L128 | RM, P66 | F3_W1, &[0x17e]),
    (L128 | RM, P66_W1, &[0x1d6]),
    (ALL_LENGTHS | RM | BROADCAST | MASK | ZEROING, P66_W0, &[0x170, 0x21e, 0x304]),
    (ALL_LENGTHS | RM | BROADCAST | MASK | ZEROING, P66_W1, &[0x21f, 0x305]),
    (ALL_LENGTHS | RM | BROADCAST | MASK | ZEROING, P66, &[0x244, 0x24c, 0x24e, 0x255, 0x2c4]),
    (ALL_LENGTHS | RM | BROADCAST | MASK | ZEROING, F3_W0, &[0x272]),
    (ALL_LENGTHS | RM | BROADCAST | ROUNDING | VVVV | MASK, NP_W0 | P66_W1, &[0x1c2]),
    (ALL_LENGTHS | RM | ROUNDING | VVVV | MASK, F3_W0 | F2_W1, &[0x1c2]),
    (L128 | REGISTER, P66, &[0x1c5]),
    (ALL_LENGTHS | RM | VVVV, P66, &[0x1f6, 0x2dc, 0x2dd, 0x2de, 0x2df, 0x344, 0x3173, 0x7173]),
    (ALL_LENGTHS | RM | ROUNDING | MASK | ZEROING, P66_W0, &[0x213]),
    (L256 | L512 | RM | BROADCAST | VVVV | MASK | ZEROING, P66, &[0x216, 0x236, 0x323, 0x343]),
    (L256 | L512 | RM | MASK | ZEROING, P66, &[0x219]),
    (L256 | L512 | MEMORY | MASK | ZEROING, P66, &[0x21a, 0x25a]),
    (L512 | MEMORY | MASK | ZEROING, P66, &[0x21b, 0x25b]),
    (ALL_LENGTHS | REGISTER, F3, &[0x228, 0x229, 0x238, 0x239]),
    (ALL_LENGTHS | REGISTER, F3_W1, &[0x22a]),
    (ALL_LENGTHS | REGISTER, F3_W0, &[0x23a]),
    (ALL_LENGTHS | RM | BROADCAST | VVVV, F2, &[0x268]),
    (ALL_LENGTHS | REGISTER | MASK | ZEROING, P66_W0, &[0x27a, 0x27b]),
    (ALL_LENGTHS | REGISTER | MASK | ZEROING, P66, &[0x27c]),
    (ALL_LENGTHS | MEMORY | MASK_REQUIRED, P66, &[0x290, 0x291, 0x292, 0x293, 0x2a0, 0x2a1, 0x2a2, 0x2a3]),
    (L256 | L512 | RM | BROADCAST | MASK | ZEROING, P66_W1, &[0x300, 0x301]),
    (L256 | L512 | RM | VVVV | MASK | ZEROING, P66, &[0x318, 0x338]),
    (L256 | L512 | RM | MASK | ZEROING_REGISTER_FORM, P66, &[0x319, 0x339]),
    (L512 | RM | VVVV | MASK | ZEROING, P66, &[0x31a, 0x33a]),
    (L512 | RM | MASK | ZEROING_REGISTER_FORM, P66, &[0x31b, 0x33b]),
    (ALL_LENGTHS | RM | ROUNDING | MASK | ZEROING_REGISTER_FORM, P66_W0, &[0x31d]),
    (ALL_LENGTHS | RM | BROADCAST | MASK, P66, &[0x366]),
    (ALL_LENGTHS | RM | MASK, P66, &[0x367]),
];

const MAPS: usize = 3;
const OPCODES: usize = 256;
/// The immediate shift groups, 0F 71-73.
const FIRST_GROUP: usize = 0x171;
const LAST_GROUP: usize = 0x173;
const DIGIT_SHIFT: usize = 12;
const DIGITS: usize = 8;
const GROUP_ROWS: usize = (LAST_GROUP - FIRST_GROUP + 1) * DIGITS;
/// A row per opcode of maps 0F, 0F38 and 0F3A, then one per ModRM.reg value of the groups.
const ROWS: usize = MAPS * OPCODES + GROUP_ROWS;

type Table = [[u16; PREFIXES]; ROWS];

const fn row(opcode: usize, digit: usize) -> usize {
    if FIRST_GROUP <= opcode && opcode <= LAST_GROUP {
        MAPS * OPCODES + (opcode - FIRST_GROUP) * DIGITS + digit
    } else {
        // map 0 is the one-byte map, which neither prefix can select
        opcode - OPCODES
    }
}

const fn expand(entries: &[Entry], grouped: bool) -> Table {
    let mut table = [[0; PREFIXES]; ROWS];
    let mut entry = 0;
    while entry < entries.len() {
        let (form, prefixes, opcodes) = entries[entry];
        let mut at = 0;
        while at < opcodes.len() {
            let opcode = opcodes[at] as usize & ((1 << DIGIT_SHIFT) - 1);
            let mut digit = opcodes[at] as usize >> DIGIT_SHIFT;
            let last = if grouped { digit } else { DIGITS - 1 };
            while digit <= last {
                let mut prefix = 0;
                while prefix < PREFIXES {
                    if prefixes & 1 << prefix != 0 {
                        table[row(opcode, digit)][prefix] = form;
                    }
                    prefix += 1;
                }
                digit += 1;
            }
            at += 1;
        }
        entry += 1;
    }
    table
}

static VEX_FORMS: Table = expand(VEX, false);
static EVEX_FORMS: Table = expand(EVEX, true);

/// Whether ModRM.reg and vvvv name registers that there are. There are eight opmask registers and
/// sixteen general ones, and an extension bit that names more is #UD. In ModRM.rm it is ignored.
fn registers_exist(i: &Insn, map: u16, opcode: u8) -> bool {
    const OPMASK_LAST: u8 = 7;
    const GENERAL_LAST: u8 = 15;
    let scalar = i.rep != 0;
    let opmask = match (i.evex, map) {
        // kand to kunpck, kmov but the form to a general register (93), kortest, ktest
        (false, 1) => matches!(opcode, 0x41..=0x4b | 0x90..=0x92 | 0x98 | 0x99),
        // kshiftr, kshiftl
        (false, 3) => matches!(opcode, 0x30..=0x33),
        // vpcmpgt, vpcmpeq, vcmp
        (true, 1) => matches!(opcode, 0x64..=0x66 | 0x74..=0x76 | 0xc2),
        // vptestm and vptestnm, vpcmpeqq, vpcmpgtq, vpmovb2m to vpmovq2m, vpshufbitqmb,
        // vp2intersect
        (true, 2) => {
            matches!(opcode, 0x26 | 0x27 | 0x29 | 0x37 | 0x68 | 0x8f) || (opcode == 0x39 && scalar)
        }
        // vpcmp, vpcmpu, vfpclass
        (true, 3) => matches!(opcode, 0x1e | 0x1f | 0x3e | 0x3f | 0x66 | 0x67),
        _ => false,
    };
    if opmask {
        return i.reg <= OPMASK_LAST && (i.evex || map != 1 || i.vex_v <= OPMASK_LAST);
    }
    // vcvt(t)ss2si and its kin
    let general = i.evex && map == 1 && scalar && matches!(opcode, 0x2c | 0x2d | 0x78 | 0x79);
    !general || i.reg <= GENERAL_LAST
}

/// Whether the decoded VEX or EVEX instruction `i` exists. `vvvv` is the field as encoded, before
/// 32-bit code drops its top bit: a form without that operand needs all four bits set even there.
pub(super) fn exists(i: &Insn, map: u16, opcode: u8, vvvv_used: bool) -> bool {
    const MODRM_MOD_REGISTER: u8 = 3;
    const WIDE: u8 = 8;
    let prefix = match (i.rep, i.p66) {
        (1, _) => 4,
        (2, _) => 6,
        (_, true) => 2,
        _ => 0,
    } + (i.opsize == WIDE) as usize;
    let digit = (i.modrm >> 3 & 7) as usize;
    let row = row((map as usize) << 8 | opcode as usize, digit);
    let form = if i.evex { &EVEX_FORMS } else { &VEX_FORMS }[row][prefix];
    let has = |flags: u16| form & flags != 0;
    // vzeroupper has no ModRM, and its row allows either kind
    let register = i.md == MODRM_MOD_REGISTER;
    if !has(if register { REGISTER } else { MEMORY }) {
        return false;
    }
    if vvvv_used && !has(VVVV) && !(register && has(VVVV_REGISTER_FORM)) {
        return false;
    }
    if !registers_exist(i, map, opcode) {
        return false;
    }
    let length = if i.evex { i.evex_ll } else { i.vex_l as u8 };
    if i.evex_b && !has(if register { ROUNDING } else { BROADCAST }) {
        return false;
    }
    if !(i.evex_b && register) && !has(L128 << length & ALL_LENGTHS) {
        return false;
    }
    if !i.evex {
        return true;
    }
    if i.evex_mask == 0 {
        return !i.evex_zeroing && !has(MASK_REQUIRED);
    }
    has(MASK | MASK_REQUIRED)
        && (!i.evex_zeroing || has(ZEROING) || (register && has(ZEROING_REGISTER_FORM)))
}
