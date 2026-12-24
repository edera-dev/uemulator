//! AES-NI, VAES and PCLMULQDQ on wasm SIMD, which has no instruction for either.
//!
//! The S-box is Hamburg's ("Accelerating AES with Vector Permute Instructions", CHES 2009, the
//! vpaes of OpenSSL): the inversion in GF(2^8) is done in a basis over GF(2^4) where it is a few
//! lookups in 16-entry tables, and i8x16.swizzle does sixteen of those at once. The linear maps
//! into and out of that basis are lookups of the two nibbles too, so they can carry the affine
//! half of the S-box, or a multiplication for MixColumns, for nothing. A round has some 45
//! instructions and 35 host cycles of latency. Sixteen lookups in the interpreter's 32-bit round
//! tables have a third of the latency, but took 9% more instructions and no fewer cycles on the
//! one row that encrypts one block at a time (`openssl-aes-256-cbc`).

use super::*;
use crate::cpu::{AES_INVERSE_SBOX, AES_SBOX, gf_inverse};
use crate::jit::vector::{AESDEC_OPCODE, AESENC_OPCODE, AESENCLAST_OPCODE, CryptoForm, CryptoOp};

/// A 16-byte table or index vector, at an address v128.load is fast for.
#[repr(C, align(16))]
struct Nibbles([u8; 16]);

const fn nibbles(value: u128) -> Nibbles {
    Nibbles(value.to_le_bytes())
}

/// The isomorphism from the AES field to GF(2^4)[t], by low and by high nibble (OpenSSL's
/// `Lk_ipt`). The result's nibbles are the element's two coordinates.
const TO_TOWER: [u128; 2] = [
    0xcaba_e090_5222_7808_c2b2_e898_5a2a_7000,
    0xcd80_b1fc_b0fd_cc81_4c01_307d_317c_4d00,
];
/// `1 / n` and `a / n` in GF(2^4) for vpaes's constant a (`Lk_inv`). Infinity, the inverse of 0,
/// is 0x80: swizzle gives 0 for it, and it stays past 15 whatever nibble is added to it.
const RECIPROCAL: u128 = 0x0407_0309_0a0b_0c02_0e05_060f_0d08_0180;
const SCALED_RECIPROCAL: u128 = 0x030d_0e0c_0205_0809_0104_0a06_0f0b_0780;

/// The S-box's constant, which `SubstitutionTables` leaves out of the forward direction: the
/// lookups give 0 for the byte 0, whose nibbles are both infinite.
const SBOX_CONSTANT: u8 = 0x63;

/// i8x16.swizzle of `table` with one index.
const fn look_up(table: u128, index: u8) -> u8 {
    if index < 16 {
        (table >> (8 * index as u32)) as u8
    } else {
        0
    }
}

const fn to_tower(byte: u8) -> u8 {
    look_up(TO_TOWER[0], byte & 0xf) ^ look_up(TO_TOWER[1], byte >> 4)
}

/// The two indices the inversion of tower element `x` ends with, one for each output table:
/// `Gen::invert_nibbles` in scalar form.
const fn inverted(x: u8) -> (u8, u8) {
    let (high, low) = (x >> 4, x & 0xf);
    let sum = high ^ low;
    let scaled = look_up(SCALED_RECIPROCAL, low);
    let first = look_up(RECIPROCAL, high) ^ scaled;
    let second = look_up(RECIPROCAL, sum) ^ scaled;
    (
        look_up(RECIPROCAL, first) ^ sum,
        look_up(RECIPROCAL, second) ^ high,
    )
}

const fn double(byte: u8) -> u8 {
    (byte << 1) ^ ((byte >> 7) * 0x1b)
}

/// The pair of output tables with which the inversion computes `output[x]` from `input[x]`. Each
/// byte gives one equation `first[i] ^ second[j] == output`, infinite indices reading 0; following
/// them from there settles every entry that occurs (0 is no index).
const fn output_tables(input: &[u8; 256], output: &[u8; 256]) -> [Nibbles; 2] {
    const INFINITE: usize = 16;
    let mut tables = [[0u8; INFINITE + 1]; 2];
    let mut known = [[false; INFINITE + 1]; 2];
    known[0][INFINITE] = true;
    known[1][INFINITE] = true;
    let mut followed = 0;
    while followed < input.len() {
        followed = 0;
        let mut settled = true;
        let mut byte = 0;
        while byte < 256 {
            let (first, second) = inverted(input[byte]);
            let first = if first < 16 { first as usize } else { INFINITE };
            let second = if second < 16 {
                second as usize
            } else {
                INFINITE
            };
            if known[0][first] && !known[1][second] {
                tables[1][second] = tables[0][first] ^ output[byte];
                known[1][second] = true;
                settled = false;
            } else if known[1][second] && !known[0][first] {
                tables[0][first] = tables[1][second] ^ output[byte];
                known[0][first] = true;
                settled = false;
            } else if known[0][first] {
                assert!(tables[0][first] ^ tables[1][second] == output[byte]);
                followed += 1;
            }
            byte += 1;
        }
        assert!(!settled || followed == input.len());
    }
    let mut result = [Nibbles([0; 16]), Nibbles([0; 16])];
    let mut index = 0;
    while index < 16 {
        result[0].0[index] = tables[0][index];
        result[1].0[index] = tables[1][index];
        index += 1;
    }
    result
}

/// What the inversion starts from for each byte of the state: the byte itself, or for the inverse
/// S-box the byte with the affine map undone, both in the tower basis.
const FORWARD_INPUT: [u8; 256] = {
    let mut table = [0; 256];
    let mut byte = 0;
    while byte < 256 {
        table[byte] = to_tower(byte as u8);
        byte += 1;
    }
    table
};
const INVERSE_INPUT: [u8; 256] = {
    let mut table = [0; 256];
    let mut byte = 0;
    while byte < 256 {
        table[byte] = to_tower(gf_inverse(AES_INVERSE_SBOX[byte]));
        byte += 1;
    }
    table
};
const FORWARD_OUTPUT: [u8; 256] = {
    let mut table = AES_SBOX;
    let mut byte = 0;
    while byte < 256 {
        table[byte] ^= SBOX_CONSTANT;
        byte += 1;
    }
    table
};
const INVERSE_OUTPUT_TIMES_4: [u8; 256] = {
    let mut table = AES_INVERSE_SBOX;
    let mut byte = 0;
    while byte < 256 {
        table[byte] = double(double(table[byte]));
        byte += 1;
    }
    table
};

/// The affine map `input` as lookups of the low nibble (with the constant) and of the high one.
const fn input_tables(input: &[u8; 256]) -> [Nibbles; 2] {
    let mut result = [Nibbles([0; 16]), Nibbles([0; 16])];
    let mut nibble = 0;
    while nibble < 16 {
        result[0].0[nibble] = input[nibble];
        result[1].0[nibble] = input[nibble << 4] ^ input[0];
        nibble += 1;
    }
    let mut byte = 0;
    while byte < 256 {
        assert!(result[0].0[byte & 0xf] ^ result[1].0[byte >> 4] == input[byte]);
        byte += 1;
    }
    result
}

/// What the generated code loads, rather than v128.const: V8 on arm64 builds a constant that is
/// not a splat from up to ten instructions every time.
struct SwizzleTables {
    reciprocal: Nibbles,
    scaled_reciprocal: Nibbles,
    forward_input: [Nibbles; 2],
    forward_output: [Nibbles; 2],
    inverse_input: [Nibbles; 2],
    inverse_output: [Nibbles; 2],
    inverse_output_times_4: [Nibbles; 2],
    /// ShiftRows and its inverse as swizzle indices.
    shift_rows: Nibbles,
    inverse_shift_rows: Nibbles,
    /// Every column rotated so that row `n + 1` is in row `n`.
    next_row: Nibbles,
    /// aeskeygenassist: dwords 1, 1 rotated, 3 and 3 rotated.
    key_words: Nibbles,
}

static TABLES: SwizzleTables = SwizzleTables {
    reciprocal: nibbles(RECIPROCAL),
    scaled_reciprocal: nibbles(SCALED_RECIPROCAL),
    forward_input: input_tables(&FORWARD_INPUT),
    forward_output: output_tables(&FORWARD_INPUT, &FORWARD_OUTPUT),
    inverse_input: input_tables(&INVERSE_INPUT),
    inverse_output: output_tables(&INVERSE_INPUT, &AES_INVERSE_SBOX),
    inverse_output_times_4: output_tables(&INVERSE_INPUT, &INVERSE_OUTPUT_TIMES_4),
    shift_rows: Nibbles([0, 5, 10, 15, 4, 9, 14, 3, 8, 13, 2, 7, 12, 1, 6, 11]),
    inverse_shift_rows: Nibbles([0, 13, 10, 7, 4, 1, 14, 11, 8, 5, 2, 15, 12, 9, 6, 3]),
    next_row: Nibbles([1, 2, 3, 0, 5, 6, 7, 4, 9, 10, 11, 8, 13, 14, 15, 12]),
    key_words: Nibbles([4, 5, 6, 7, 5, 6, 7, 4, 12, 13, 14, 15, 13, 14, 15, 12]),
};

/// Rows 2 and 3 of every column in rows 0 and 1 and back: a pattern the engines have one
/// instruction for on arm64 (rev32) and x86 (pshufb, or pshuflw and pshufhw).
const ROWS_HALVES_SWAPPED: [u8; 16] = [2, 3, 0, 1, 6, 7, 4, 5, 10, 11, 8, 9, 14, 15, 12, 13];
/// The low byte of every dword of the aeskeygenassist result that takes the round constant.
const KEY_CONSTANT_SHIFTS: [u32; 2] = [32, 96];

/// Locals of the lowerings here, on top of `VECTOR_FIRST`...
const STATE: u32 = VECTOR_EXTRA_FIRST;
const HIGH: u32 = VECTOR_EXTRA_FIRST + 1;
const SUM: u32 = VECTOR_EXTRA_FIRST + 2;
const SCALED: u32 = VECTOR_EXTRA_FIRST + 3;
const ROTATED: u32 = VECTOR_EXTRA_FIRST + 4;
/// pclmulqdq: the operands' bits by their position modulo 4.
const FIRST_CLASSES: u32 = VECTOR_EXTRA_FIRST;
const SECOND_CLASSES: u32 = VECTOR_EXTRA_FIRST + CLASSES;
const PRODUCTS: u32 = VECTOR_EXTRA_FIRST + 2 * CLASSES;
const CLASSES: u32 = 4;
const _: () = assert!(PRODUCTS < VECTOR_EXTRA_FIRST + VECTOR_EXTRA_LOCALS);

impl Gen<'_> {
    /// The AES-NI, VAES and (V)PCLMULQDQ forms `vector::crypto_form` describes.
    pub(super) fn crypto(
        &mut self,
        insn: &Insn,
        form: CryptoForm,
        next: u64,
        index: usize,
        rip: u64,
    ) {
        self.vector_locals = true;
        self.extra_vector_locals = true;
        self.uses_vector_cache = true;
        let legacy = form.gate == VectorGate::Sse;
        let opened = self.begin_vector_access(
            insn,
            form.lanes * LANE_BYTES,
            legacy,
            false,
            Some(form.gate),
            next,
        );
        let first = if legacy { insn.reg } else { insn.vex_v };
        for lane in 0..form.lanes {
            match form.op {
                CryptoOp::Round(opcode) => {
                    self.push_register_lane(first, lane);
                    self.aes_round(opcode);
                    self.push_rm_lane(insn, lane);
                    self.c.simd(simd::V128_XOR);
                }
                CryptoOp::InverseMixColumns => {
                    self.push_rm_lane(insn, lane);
                    self.c.local_set(STATE);
                    self.inverse_mix_columns();
                }
                CryptoOp::KeyGenerationAssist(constant) => {
                    self.push_rm_lane(insn, lane);
                    self.load_nibbles(&TABLES.key_words);
                    self.c.simd(simd::I8X16_SWIZZLE);
                    self.invert_nibbles(&TABLES.forward_input);
                    self.output_nibbles(&TABLES.forward_output);
                    let everywhere = u128::from_le_bytes([SBOX_CONSTANT; 16]);
                    let constants = KEY_CONSTANT_SHIFTS
                        .iter()
                        .fold(0, |sum, shift| sum | (constant as u128) << shift);
                    self.c
                        .v128_const(everywhere ^ constants)
                        .simd(simd::V128_XOR);
                }
                CryptoOp::CarrylessMultiply(selector) => {
                    self.carryless_multiply(insn, first, lane, selector);
                }
            }
            self.c.local_set(VECTOR_RESULTS + lane);
        }
        // No write mask (`crypto_form`), so the element size does not matter.
        self.commit_results(insn, 0, form.lanes, legacy);
        self.end_vector_access(opened, index, rip);
    }

    fn load_nibbles(&mut self, table: &'static Nibbles) {
        self.c
            .i32_const(0)
            .simd_mem(simd::V128_LOAD, table as *const Nibbles as usize as u32);
    }

    /// Pushes `table` looked up at `index`.
    fn swizzle(&mut self, table: &'static Nibbles, index: u32) {
        self.load_nibbles(table);
        self.c.local_get(index).simd(simd::I8X16_SWIZZLE);
    }

    /// Splits the v128 on the stack: the high nibbles of its bytes into `HIGH`, the low ones onto
    /// the stack.
    fn split_nibbles(&mut self) {
        const NIBBLE_BITS: i32 = 4;
        self.c
            .local_tee(STATE)
            .i32_const(NIBBLE_BITS)
            .simd(simd::I8X16_SHR_U)
            .local_set(HIGH)
            .local_get(STATE)
            .v128_const(u128::from_le_bytes([0xf; 16]))
            .simd(simd::V128_AND);
    }

    /// Takes the bytes on the stack into the tower basis with `input`, inverts them, and leaves
    /// the index vectors of the output tables in `SUM` (the first) and `HIGH`: `inverted`.
    fn invert_nibbles(&mut self, input: &'static [Nibbles; 2]) {
        self.split_nibbles();
        self.c.local_set(SUM);
        self.swizzle(&input[0], SUM);
        self.swizzle(&input[1], HIGH);
        self.c.simd(simd::V128_XOR);
        self.split_nibbles();
        self.c.local_set(SCALED);
        self.c
            .local_get(SCALED)
            .local_get(HIGH)
            .simd(simd::V128_XOR)
            .local_set(SUM);
        self.swizzle(&TABLES.scaled_reciprocal, SCALED);
        self.c.local_set(SCALED);
        for (start, added) in [(HIGH, SUM), (SUM, HIGH)] {
            self.load_nibbles(&TABLES.reciprocal);
            self.swizzle(&TABLES.reciprocal, start);
            self.c
                .local_get(SCALED)
                .simd(simd::V128_XOR)
                .simd(simd::I8X16_SWIZZLE)
                .local_get(added)
                .simd(simd::V128_XOR);
        }
        // Both were computed before either is stored: each reads the other's local.
        self.c.local_set(HIGH).local_set(SUM);
    }

    fn output_nibbles(&mut self, output: &'static [Nibbles; 2]) {
        self.swizzle(&output[0], SUM);
        self.swizzle(&output[1], HIGH);
        self.c.simd(simd::V128_XOR);
    }

    /// Pushes the bytes of local `value` times 2 in the AES field.
    fn double_bytes(&mut self, value: u32) {
        const SIGN_FILL: i32 = 7;
        const REDUCTION: u8 = 0x1b;
        self.c
            .local_get(value)
            .local_get(value)
            .simd(simd::I8X16_ADD)
            .local_get(value)
            .i32_const(SIGN_FILL)
            .simd(simd::I8X16_SHR_S)
            .v128_const(u128::from_le_bytes([REDUCTION; 16]))
            .simd(simd::V128_AND)
            .simd(simd::V128_XOR);
    }

    /// Pushes MixColumns of `STATE`: row n becomes 2(a + b) + b + (c + d), where a..d are rows n
    /// to n + 3 and c + d is a + b two rows on.
    fn mix_columns(&mut self) {
        self.c.local_get(STATE);
        self.load_nibbles(&TABLES.next_row);
        self.c
            .simd(simd::I8X16_SWIZZLE)
            .local_tee(ROTATED)
            .local_get(STATE)
            .simd(simd::V128_XOR)
            .local_set(SUM);
        self.double_bytes(SUM);
        self.c
            .local_get(ROTATED)
            .simd(simd::V128_XOR)
            .local_get(SUM)
            .local_get(SUM)
            .shuffle(ROWS_HALVES_SWAPPED)
            .simd(simd::V128_XOR);
    }

    /// Pushes InvMixColumns of `STATE`: MixColumns after adding 4(a + c) to every row.
    fn inverse_mix_columns(&mut self) {
        self.c
            .local_get(STATE)
            .local_get(STATE)
            .local_get(STATE)
            .shuffle(ROWS_HALVES_SWAPPED)
            .simd(simd::V128_XOR)
            .local_set(SUM);
        self.double_bytes(SUM);
        self.c.local_set(SUM);
        self.double_bytes(SUM);
        self.c
            .local_get(STATE)
            .simd(simd::V128_XOR)
            .local_set(STATE);
        self.mix_columns();
    }

    /// The round `opcode` of the state on the stack, all but its AddRoundKey.
    fn aes_round(&mut self, opcode: u8) {
        if matches!(opcode, AESENC_OPCODE | AESENCLAST_OPCODE) {
            self.load_nibbles(&TABLES.shift_rows);
            self.c.simd(simd::I8X16_SWIZZLE);
            self.invert_nibbles(&TABLES.forward_input);
            self.output_nibbles(&TABLES.forward_output);
            self.c
                .v128_const(u128::from_le_bytes([SBOX_CONSTANT; 16]))
                .simd(simd::V128_XOR);
            if opcode == AESENC_OPCODE {
                self.c.local_set(STATE);
                self.mix_columns();
            }
            return;
        }
        self.load_nibbles(&TABLES.inverse_shift_rows);
        self.c.simd(simd::I8X16_SWIZZLE);
        self.invert_nibbles(&TABLES.inverse_input);
        self.output_nibbles(&TABLES.inverse_output);
        if opcode == AESDEC_OPCODE {
            // `inverse_mix_columns` with the 4(a + c) looked up
            self.output_nibbles(&TABLES.inverse_output_times_4);
            self.c
                .local_tee(ROTATED)
                .local_get(ROTATED)
                .local_get(ROTATED)
                .shuffle(ROWS_HALVES_SWAPPED)
                .simd(simd::V128_XOR)
                .simd(simd::V128_XOR)
                .local_set(STATE);
            self.mix_columns();
        }
    }

    /// Pushes the carry-less product of a quadword of `first` and one of the r/m operand, for
    /// 128-bit lane `lane`. Integer multiplication carries, so each operand is cut into four with
    /// every bit but each fourth clear: at most eight of the 32-bit products' ones meet in a bit
    /// position, whose sum fits the four bits up to the next, and the lowest of those is the xor
    /// (Pornin's method in BearSSL). The four 32-bit products of a 64-bit one are done two at a
    /// time, first low by low and high by high, then across.
    fn carryless_multiply(&mut self, insn: &Insn, first: u8, lane: u32, selector: u8) {
        const FIRST_HIGH_QUADWORD: u8 = 1 << 0;
        const SECOND_HIGH_QUADWORD: u8 = 1 << 4;
        const HIGH_QUADWORD_DOWN: [u8; 16] =
            [8, 9, 10, 11, 12, 13, 14, 15, 8, 9, 10, 11, 12, 13, 14, 15];
        const DWORDS_SWAPPED: [u8; 16] = [4, 5, 6, 7, 0, 1, 2, 3, 12, 13, 14, 15, 8, 9, 10, 11];
        /// The low quadword of the first operand at bit 32, between zeros from the second.
        const MIDDLE: [u8; 16] = [16, 16, 16, 16, 0, 1, 2, 3, 4, 5, 6, 7, 16, 16, 16, 16];
        const EVERY_FOURTH_BIT: u128 = 0x1111_1111_1111_1111_1111_1111_1111_1111;
        let operands = [
            (selector & FIRST_HIGH_QUADWORD != 0, FIRST_CLASSES),
            (selector & SECOND_HIGH_QUADWORD != 0, SECOND_CLASSES),
        ];
        for (operand, (high, classes)) in operands.into_iter().enumerate() {
            if operand == 0 {
                self.push_register_lane(first, lane);
            } else {
                self.push_rm_lane(insn, lane);
            }
            self.c.local_set(VECTOR_FIRST);
            if high {
                self.c
                    .local_get(VECTOR_FIRST)
                    .local_get(VECTOR_FIRST)
                    .shuffle(HIGH_QUADWORD_DOWN)
                    .local_set(VECTOR_FIRST);
            }
            for class in 0..CLASSES {
                self.c
                    .local_get(VECTOR_FIRST)
                    .v128_const(EVERY_FOURTH_BIT << class)
                    .simd(simd::V128_AND)
                    .local_set(classes + class);
            }
        }
        for across in [false, true] {
            if across {
                for class in 0..CLASSES {
                    self.c
                        .local_get(SECOND_CLASSES + class)
                        .local_get(SECOND_CLASSES + class)
                        .shuffle(DWORDS_SWAPPED)
                        .local_set(SECOND_CLASSES + class);
                }
            }
            for class in 0..CLASSES {
                for part in 0..CLASSES {
                    self.c
                        .local_get(FIRST_CLASSES + part)
                        .local_get(SECOND_CLASSES + (class + CLASSES - part) % CLASSES)
                        .simd(simd::I64X2_EXTMUL_LOW_I32X4_U);
                    if part > 0 {
                        self.c.simd(simd::V128_XOR);
                    }
                }
                self.c
                    .v128_const(EVERY_FOURTH_BIT << class)
                    .simd(simd::V128_AND);
                if class > 0 {
                    self.c.simd(simd::V128_OR);
                }
            }
            if !across {
                self.c.local_set(PRODUCTS);
            }
        }
        // the two products across, added, belong 32 bits up
        self.c
            .local_tee(VECTOR_FIRST)
            .local_get(VECTOR_FIRST)
            .local_get(VECTOR_FIRST)
            .shuffle(HIGH_QUADWORD_DOWN)
            .simd(simd::V128_XOR)
            .v128_const(0)
            .shuffle(MIDDLE)
            .local_get(PRODUCTS)
            .simd(simd::V128_XOR);
    }
}
