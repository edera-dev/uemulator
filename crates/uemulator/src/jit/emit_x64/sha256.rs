//! SHA-256 on a host without SHA-NI. SHA extensions are advertised to every guest, so OpenSSL and
//! the kernel hash with them whatever the host has. SSE2 and general registers alone.

use super::lane_operations::{SHIFT_GROUP_LEFT_BYTES, SHIFT_GROUP_RIGHT_BYTES, Source};
use super::*;

/// pshufd order that moves each dword one place down and the lowest to the top.
const DWORDS_DOWN: u8 = 0b00_11_10_01;
/// pshufd orders for two dwords, each twice, so that a quadword shift is a dword rotate.
const HIGH_DWORDS_TWICE: u8 = 0b11_11_10_10;
const LOW_DWORDS_TWICE: u8 = 0b01_01_00_00;
/// pshufd orders that gather dwords 0 and 2 in the high or the low quadword.
const EVEN_DWORDS_HIGH: u8 = 0b10_00_00_00;
const EVEN_DWORDS_LOW: u8 = 0b00_00_10_00;

/// H and G with their schedule words added.
const ADDENDS_SLOT: i32 = LANE_STAGING_SLOT;

const SCRATCH: u8 = HOST_XMM_ZERO;
const SHIFTED: u8 = 3;

const fn dword(slot: i32, index: i32) -> Mem {
    mem(RSP, slot + index * size_of::<u32>() as i32)
}
/// The right rotations of SHA-256's Σ0 and Σ1, in ascending order.
const BIG_SIGMA_0: [u8; 3] = [2, 13, 22];
const BIG_SIGMA_1: [u8; 3] = [6, 11, 25];

impl Gen<'_> {
    /// sha256rnds2, sha256msg1 or sha256msg2 on the lane at `Cpu` offset `destination`.
    /// `source_lane` is the source's offset if it is a register.
    pub(super) fn sha256_without_host_support(
        &mut self,
        op: WholeVectorOp,
        destination: i32,
        source: Source,
        source_lane: Option<i32>,
    ) {
        let source = self.source_register(source);
        match op {
            WholeVectorOp::Sha256Rounds2 => self.sha256_rounds(destination, source, source_lane),
            WholeVectorOp::Sha256Message1 => self.sha256_message_1(destination, source),
            _ => self.sha256_message_2(destination, source),
        }
    }

    /// `sum += ` the xor of `word` rotated right by each of `rotations`. Clobbers `scratch`.
    fn add_big_sigma(&mut self, sum: u8, word: u8, rotations: [u8; 3], scratch: u8) {
        let [low, middle, high] = rotations;
        self.a.mov_rr(scratch, word, false);
        self.a.shift_ri(ROR, scratch, high - middle, false);
        self.a.alu_rr(XOR, scratch, word, false);
        self.a.shift_ri(ROR, scratch, middle - low, false);
        self.a.alu_rr(XOR, scratch, word, false);
        self.a.shift_ri(ROR, scratch, low, false);
        self.a.alu_rr(ADD, sum, scratch, false);
    }

    /// The `SHA256_STATE_SLOTS` index that holds the value of `lane`, which is in xmm `register`:
    /// stored now, not over index `other`, unless an earlier `sha256_rounds` left it there.
    fn sha256_state_slot(
        &mut self,
        lane: Option<i32>,
        register: u8,
        other: Option<usize>,
    ) -> usize {
        let kept = &self.vector_cache.lanes.sha256_state;
        if let Some(slot) = kept.iter().position(|&kept| kept.is_some() && kept == lane) {
            return slot;
        }
        let slot = usize::from(other == Some(0));
        self.a.xmm_st(mem(RSP, SHA256_STATE_SLOTS[slot]), register);
        slot
    }

    /// Two rounds.
    ///
    /// The next sha256rnds2 takes this one's result as its source and this one's source as its
    /// destination. The result is therefore left in the frame too, from the general registers it
    /// was made in: with a trip through an xmm register and back between any two instructions a
    /// round takes twice as long. Only for a register source: the slow path of a load comes back
    /// behind the stores.
    ///
    /// A round's Maj(a, b, c) is `((a ^ b) & (b ^ c)) ^ b`, whose `b ^ c` is the
    /// `a ^ b` of the round before.
    fn sha256_rounds(&mut self, destination: i32, abef: u8, abef_lane: Option<i32>) {
        // `next` letters are the first round's results.
        const OLD_E: u8 = ACC;
        const OLD_A: u8 = OPERAND;
        const NEXT_E: u8 = ADDR;
        const NEXT_A: u8 = SCRATCH_C;
        const A_XOR_B: u8 = SCRATCH_A;
        const TEMPORARY: u8 = VALUE;
        let load = |this: &mut Self, register: u8, m: Mem| this.a.ld_ext(register, m, 4, false);

        self.load_lane(HOST_XMM_DST, XMM);
        let cdgh = self.lane_source(destination);
        self.a.xmm_op(OPCODE_PADDD, HOST_XMM_DST, cdgh);
        self.a.xmm_st(mem(RSP, ADDENDS_SLOT), HOST_XMM_DST);

        let kept = self.vector_cache.lanes.sha256_state;
        let kept_cdgh = kept.iter().position(|&kept| kept == Some(destination));
        let abef_slot = self.sha256_state_slot(abef_lane, abef, kept_cdgh);
        let cdgh_slot = if abef_lane == Some(destination) {
            abef_slot
        } else {
            self.sha256_state_slot(Some(destination), cdgh, Some(abef_slot))
        };
        let [f, e, b, a] = [0, 1, 2, 3].map(|index| dword(SHA256_STATE_SLOTS[abef_slot], index));
        let [h, g, d, c] = [0, 1, 2, 3].map(|index| dword(SHA256_STATE_SLOTS[cdgh_slot], index));

        load(self, OLD_E, e);
        load(self, OLD_A, a);
        load(self, NEXT_A, dword(ADDENDS_SLOT, 0));
        self.add_big_sigma(NEXT_A, OLD_E, BIG_SIGMA_1, TEMPORARY);
        // Ch(e, f, g) = ((f ^ g) & e) ^ g
        load(self, TEMPORARY, f);
        self.a.alu_rm_sized(XOR, TEMPORARY, g, 4);
        self.a.alu_rr(AND, TEMPORARY, OLD_E, false);
        self.a.alu_rm_sized(XOR, TEMPORARY, g, 4);
        self.a.alu_rr(ADD, NEXT_A, TEMPORARY, false);
        load(self, NEXT_E, d);
        self.a.alu_rr(ADD, NEXT_E, NEXT_A, false);
        self.add_big_sigma(NEXT_A, OLD_A, BIG_SIGMA_0, TEMPORARY);
        load(self, TEMPORARY, b);
        self.a.mov_rr(A_XOR_B, OLD_A, false);
        self.a.alu_rr(XOR, A_XOR_B, TEMPORARY, false);
        self.a.alu_rm_sized(XOR, TEMPORARY, c, 4);
        self.a.alu_rr(AND, TEMPORARY, A_XOR_B, false);
        self.a.alu_rm_sized(XOR, TEMPORARY, b, 4);
        self.a.alu_rr(ADD, NEXT_A, TEMPORARY, false);

        // The second round's sum takes the place of the old e, which only its Ch reads.
        const SUM: u8 = OLD_E;
        self.a.alu_rm_sized(XOR, SUM, f, 4);
        self.a.alu_rr(AND, SUM, NEXT_E, false);
        self.a.alu_rm_sized(XOR, SUM, f, 4);
        self.a.alu_rm_sized(ADD, SUM, dword(ADDENDS_SLOT, 1), 4);
        self.add_big_sigma(SUM, NEXT_E, BIG_SIGMA_1, TEMPORARY);
        // The result's low quadword: the last e over the one before.
        load(self, TEMPORARY, c);
        self.a.alu_rr(ADD, TEMPORARY, SUM, false);
        // Over the C, D, G and H nothing reads any more. H's place takes the new F.
        self.a.st(h, NEXT_E, 4);
        self.a.st(g, TEMPORARY, 4);
        self.a.shift_ri(SHL, TEMPORARY, 32, true);
        self.a.alu_rr(OR, NEXT_E, TEMPORARY, true);
        self.add_big_sigma(SUM, NEXT_A, BIG_SIGMA_0, TEMPORARY);
        self.a.mov_rr(TEMPORARY, NEXT_A, false);
        self.a.alu_rr(XOR, TEMPORARY, OLD_A, false);
        self.a.alu_rr(AND, TEMPORARY, A_XOR_B, false);
        self.a.alu_rr(XOR, TEMPORARY, OLD_A, false);
        self.a.alu_rr(ADD, SUM, TEMPORARY, false);
        self.a.st(d, NEXT_A, 4);
        self.a.st(c, SUM, 4);
        self.a.shift_ri(SHL, SUM, 32, true);
        self.a.alu_rr(OR, SUM, NEXT_A, true);

        let result = self.lane_destination(destination);
        self.a.movq_xmm_gpr(result, NEXT_E);
        self.a.movq_xmm_gpr(SCRATCH, SUM);
        self.a.xmm_op(OPCODE_PUNPCKLQDQ, result, SCRATCH);

        let mut kept = [None; 2];
        if abef_lane.is_some() {
            kept[abef_slot] = abef_lane;
            kept[cdgh_slot] = Some(destination);
        }
        self.vector_cache.lanes.sha256_state = kept;
    }

    /// Adds σ0 of the next word up to each word: `x >> 3 ^ x ror 7 ^ x ror 18`.
    fn sha256_message_1(&mut self, destination: i32, newer: u8) {
        const NEXT_WORDS: u8 = HOST_XMM_DST;
        let older = self.lane_source(destination);
        self.a.xmm_op(OPCODE_MOVDQA, SHIFTED, older);
        // movss: the lowest dword alone
        self.a.float_op(
            FloatShape::ScalarSingle,
            OPCODE_FLOAT_MOVE_LOW,
            SHIFTED,
            newer,
        );
        self.a.pshufd(NEXT_WORDS, SHIFTED, DWORDS_DOWN);
        self.a.xmm_op(OPCODE_MOVDQA, SHIFTED, NEXT_WORDS);
        self.a.xmm_op(OPCODE_MOVDQA, SCRATCH, NEXT_WORDS);
        let shift = |this: &mut Self, group: u8, x: u8, count: u8| {
            this.a
                .xmm_shift(OPCODE_SHIFT_DWORDS_IMMEDIATE, group, x, count)
        };
        shift(self, SHIFT_GROUP_RIGHT_LOGICAL, SCRATCH, 3);
        for count in [7, 18 - 7] {
            shift(self, SHIFT_GROUP_RIGHT_LOGICAL, SHIFTED, count);
            self.a.xmm_op(OPCODE_PXOR, SCRATCH, SHIFTED);
        }
        for count in [32 - 18, 18 - 7] {
            shift(self, SHIFT_GROUP_LEFT, NEXT_WORDS, count);
            self.a.xmm_op(OPCODE_PXOR, SCRATCH, NEXT_WORDS);
        }
        let result = self.lane_destination(destination);
        self.a.xmm_op(OPCODE_PADDD, result, SCRATCH);
    }

    /// Adds σ1 of the word two before to each word, `x >> 10 ^ x ror 17 ^ x ror 19`: the high
    /// two words take theirs from the low two of the result.
    fn sha256_message_2(&mut self, destination: i32, latest: u8) {
        const ROTATED: u8 = HOST_XMM_DST;
        self.lane_source(destination);
        self.a.pshufd(ROTATED, latest, HIGH_DWORDS_TWICE);
        let result = self.lane_destination(destination);
        for (gather, byte_shift) in [
            (EVEN_DWORDS_HIGH, SHIFT_GROUP_RIGHT_BYTES),
            (EVEN_DWORDS_LOW, SHIFT_GROUP_LEFT_BYTES),
        ] {
            if byte_shift == SHIFT_GROUP_LEFT_BYTES {
                self.a.pshufd(ROTATED, result, LOW_DWORDS_TWICE);
            }
            self.a.xmm_op(OPCODE_MOVDQA, SCRATCH, ROTATED);
            self.a.xmm_shift(
                OPCODE_SHIFT_DWORDS_IMMEDIATE,
                SHIFT_GROUP_RIGHT_LOGICAL,
                SCRATCH,
                10,
            );
            for count in [17, 19 - 17] {
                self.a
                    .xmm_shift_immediate(SHIFT_GROUP_RIGHT_LOGICAL, ROTATED, count);
                self.a.xmm_op(OPCODE_PXOR, SCRATCH, ROTATED);
            }
            // The other half zero.
            self.a.pshufd(SCRATCH, SCRATCH, gather);
            self.a
                .xmm_shift_immediate(byte_shift, SCRATCH, XMM_HALF as u8);
            self.a.xmm_op(OPCODE_PADDD, result, SCRATCH);
        }
    }
}
