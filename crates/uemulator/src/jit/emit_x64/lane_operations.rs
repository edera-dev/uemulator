//! One host instruction per 128-bit lane: how the vector lowerings read their operands from cache
//! slots or memory and write a lane's slot, and which instruction a lane of a `Shuffle` is.
//!
//! A host with AVX takes the three-operand VEX.128 forms, others the legacy SSE ones, which work
//! on a copy of the first operand. A guest ymm or zmm is two or four such instructions: with a
//! slot per lane that is less than putting ymm registers together and taking them apart again
//! (`Gen::begin_wide`), which only pays where the halves come back together in a general
//! register or where the instruction is long.

use super::*;

/// Scratch for a legacy SSE instruction whose destination is its second operand.
const TEMPORARY: u8 = 3;

/// movq between xmm registers: the low quadword, the rest zero.
const MOVQ: VexOp = VexOp {
    map: VexMap::Map0F,
    prefix: VexPrefix::RepeatF3,
    w: false,
    opcode: 0x7e,
};
const OPCODE_WORD_SHUFFLE: u8 = 0x70;
const PSHUFD: VexOp = VexOp::sse2(OPCODE_WORD_SHUFFLE);
const PSHUFLW: VexOp = VexOp {
    prefix: VexPrefix::RepeatF2,
    ..PSHUFD
};
const PSHUFHW: VexOp = VexOp {
    prefix: VexPrefix::RepeatF3,
    ..PSHUFD
};
const SHUFPS: VexOp = VexOp {
    map: VexMap::Map0F,
    prefix: VexPrefix::None,
    w: false,
    opcode: 0xc6,
};
const PBLENDW: VexOp = VexOp::map3a(0x0e);
const PALIGNR: VexOp = VexOp::map3a(0x0f);
/// punpckl and punpckh of bytes, words, dwords and quadwords.
const UNPACK_LOW: [u8; 4] = [0x60, 0x61, 0x62, 0x6c];
const UNPACK_HIGH: [u8; 4] = [0x68, 0x69, 0x6a, 0x6d];
/// pslldq and psrldq in the `66 0f 73` group.
pub(super) const SHIFT_GROUP_LEFT_BYTES: u8 = 7;
pub(super) const SHIFT_GROUP_RIGHT_BYTES: u8 = 3;

const LANE_BYTES: usize = XMM_SIZE as usize;

/// The second operand of a host instruction.
#[derive(Clone, Copy)]
pub(super) enum Source {
    Register(u8),
    Memory(Mem),
}

/// The host instruction that rearranges bytes as a table of `Shuffle` says. An operand is 0 for
/// the table's first source and 1 for its second.
#[derive(Clone, Copy, Debug, PartialEq)]
enum HostShuffle {
    Zero,
    Copy(usize),
    Unary {
        op: VexOp,
        imm: Option<u8>,
        operand: usize,
    },
    /// pslldq or psrldq.
    ByteShift {
        group: u8,
        count: u8,
        operand: usize,
    },
    Binary {
        op: VexOp,
        imm: Option<u8>,
        operands: [usize; 2],
    },
}

/// The instruction for `table`, or `None` where it takes pshufb. `same` says that both sources
/// are one lane.
fn host_shuffle(
    table: [u8; LANE_BYTES],
    same: bool,
    features: HostVectorFeatures,
) -> Option<HostShuffle> {
    let table = if same {
        shuffle_table_folded(table)
    } else {
        table.map(|index| {
            if index < SHUFFLE_SOURCE_BYTES {
                index
            } else {
                SHUFFLE_ZERO
            }
        })
    };
    if table == [SHUFFLE_ZERO; LANE_BYTES] {
        return Some(HostShuffle::Zero);
    }
    for operand in 0..2 {
        if let Some(found) = one_operand_shuffle(table, operand) {
            return Some(found);
        }
    }
    let is = |expected: &dyn Fn(usize) -> usize| {
        (0..LANE_BYTES).all(|byte| table[byte] as usize == expected(byte))
    };
    for operands in [[0, 1], [1, 0], [0, 0], [1, 1]] {
        let [first, second] = operands.map(|operand| operand * LANE_BYTES);
        for log2 in 0..4 {
            let bytes = 1 << log2;
            for (opcodes, start) in [(UNPACK_LOW, 0), (UNPACK_HIGH, LANE_BYTES / 2)] {
                let unpacked = |byte: usize| {
                    let element = byte / bytes;
                    let from = if element.is_multiple_of(2) {
                        first
                    } else {
                        second
                    };
                    from + start + element / 2 * bytes + byte % bytes
                };
                if is(&unpacked) {
                    return Some(HostShuffle::Binary {
                        op: VexOp::sse2(opcodes[log2]),
                        imm: None,
                        operands,
                    });
                }
            }
        }
        if features.ssse3 {
            // The second operand is the low half of what is shifted right.
            let count = (table[0] as usize).wrapping_sub(second);
            let aligned = |byte: usize| match byte + count {
                index if index < LANE_BYTES => second + index,
                index => first + index - LANE_BYTES,
            };
            if count < LANE_BYTES && is(&aligned) {
                return Some(HostShuffle::Binary {
                    op: PALIGNR,
                    imm: Some(count as u8),
                    operands,
                });
            }
        }
        if let Some(imm) = shufps_immediate(table, first, second) {
            return Some(HostShuffle::Binary {
                op: SHUFPS,
                imm: Some(imm),
                operands,
            });
        }
    }
    if features.sse41 {
        const WORDS: usize = LANE_BYTES / 2;
        let from_second = |word: usize| table[2 * word] as usize >= LANE_BYTES;
        let blended = |byte: usize| byte + from_second(byte / 2) as usize * LANE_BYTES;
        if is(&blended) {
            return Some(HostShuffle::Binary {
                op: PBLENDW,
                imm: Some((0..WORDS).fold(0, |imm, word| imm | (from_second(word) as u8) << word)),
                operands: [0, 1],
            });
        }
    }
    None
}

/// `host_shuffle` for the instructions that read only `operand`.
fn one_operand_shuffle(table: [u8; LANE_BYTES], operand: usize) -> Option<HostShuffle> {
    let base = operand * LANE_BYTES;
    let is = |expected: &dyn Fn(usize) -> Option<usize>| {
        (0..LANE_BYTES).all(|byte| match expected(byte) {
            Some(index) => table[byte] as usize == base + index,
            None => table[byte] == SHUFFLE_ZERO,
        })
    };
    if is(&Some) {
        return Some(HostShuffle::Copy(operand));
    }
    let unary = |op: VexOp, imm: Option<u8>| Some(HostShuffle::Unary { op, imm, operand });
    if is(&|byte| (byte < LANE_BYTES / 2).then_some(byte)) {
        return unary(MOVQ, None);
    }
    for count in 1..LANE_BYTES {
        let shift = |group: u8| {
            Some(HostShuffle::ByteShift {
                group,
                count: count as u8,
                operand,
            })
        };
        if is(&|byte| byte.checked_sub(count)) {
            return shift(SHIFT_GROUP_LEFT_BYTES);
        }
        if is(&|byte| Some(byte + count).filter(|&index| index < LANE_BYTES)) {
            return shift(SHIFT_GROUP_RIGHT_BYTES);
        }
    }
    // Four elements of `bytes` bytes from byte `start` on, each any of the four.
    let order = |start: usize, bytes: usize| {
        (0..4).try_fold(0, |imm, element| {
            let from = (table[start + element * bytes] as usize).checked_sub(base + start)?;
            (from < 4 * bytes).then_some(imm | ((from / bytes) as u8) << (2 * element))
        })
    };
    let picked = |imm: u8, start: usize, bytes: usize, byte: usize| {
        let (element, within) = ((byte - start) / bytes, (byte - start) % bytes);
        Some(start + (imm >> (2 * element) & 3) as usize * bytes + within)
    };
    if let Some(imm) = order(0, 4)
        && is(&|byte| picked(imm, 0, 4, byte))
    {
        return unary(PSHUFD, Some(imm));
    }
    const HALF: usize = LANE_BYTES / 2;
    if let Some(imm) = order(0, 2)
        && is(&|byte| {
            if byte < HALF {
                picked(imm, 0, 2, byte)
            } else {
                Some(byte)
            }
        })
    {
        return unary(PSHUFLW, Some(imm));
    }
    if let Some(imm) = order(HALF, 2)
        && is(&|byte| {
            if byte < HALF {
                Some(byte)
            } else {
                picked(imm, HALF, 2, byte)
            }
        })
    {
        return unary(PSHUFHW, Some(imm));
    }
    None
}

/// The immediate with which shufps of the lanes whose tables indices start at `first` and
/// `second` is `table`: two dwords of the one, then two of the other.
fn shufps_immediate(table: [u8; LANE_BYTES], first: usize, second: usize) -> Option<u8> {
    let mut imm = 0;
    for dword in 0..4 {
        let from = if dword < 2 { first } else { second };
        let index = (table[4 * dword] as usize).checked_sub(from)?;
        if index >= LANE_BYTES || !index.is_multiple_of(4) {
            return None;
        }
        if (1..4).any(|byte| table[4 * dword + byte] as usize != from + index + byte) {
            return None;
        }
        imm |= ((index / 4) as u8) << (2 * dword);
    }
    Some(imm)
}

impl Gen<'_> {
    /// `out = first op second` for an instruction of two operands, with its imm8 if it has one;
    /// `out` may be either operand. Without AVX a packed operand in memory has to be aligned
    /// (`packed_source`).
    pub(super) fn vector_operation(
        &mut self,
        op: VexOp,
        imm: Option<u8>,
        out: u8,
        first: u8,
        second: Source,
    ) {
        if self.addrs.vector_features.avx2 {
            match second {
                Source::Register(second) => self.a.vex_rr(op, false, out, first, second),
                Source::Memory(m) => self.a.vex_rm(op, false, out, first, m),
            }
            self.a.code.extend(imm);
            return;
        }
        // In a direct block a memory operand may fault, before which `out`, a guest register in the
        // vector cache maybe, must not have changed.
        let overlaps = out != first
            && match second {
                Source::Register(second) => second == out,
                Source::Memory(_) => self.addrs.direct,
            };
        let work = if overlaps { TEMPORARY } else { out };
        if work != first {
            self.a.xmm_op(OPCODE_MOVDQA, work, first);
        }
        self.legacy_operation(op, imm, work, second);
        if overlaps {
            self.a.xmm_op(OPCODE_MOVDQA, out, work);
        }
    }

    /// `out = op source` for an instruction of one operand.
    pub(super) fn unary_operation(&mut self, op: VexOp, imm: Option<u8>, out: u8, source: Source) {
        if self.addrs.vector_features.avx2 {
            match source {
                Source::Register(source) => self.a.vex_rr(op, false, out, 0, source),
                Source::Memory(m) => self.a.vex_rm(op, false, out, 0, m),
            }
            self.a.code.extend(imm);
        } else {
            self.legacy_operation(op, imm, out, source);
        }
    }

    /// The legacy SSE form of `op`, which reads and writes `d` if it has two operands.
    pub(super) fn legacy_operation(&mut self, op: VexOp, imm: Option<u8>, d: u8, source: Source) {
        match source {
            Source::Register(source) => self.a.legacy_rr(op, d, source),
            Source::Memory(m) => self.a.legacy_rm(op, d, m),
        }
        self.a.code.extend(imm);
    }

    /// `out` = `source` shifted by `count`: `opcode` is one of the `66 0f 71..73` groups.
    fn shift_operation(&mut self, opcode: u8, group: u8, out: u8, source: u8, count: u8) {
        if self.addrs.vector_features.avx2 {
            // The destination is VEX.vvvv, ModRM.reg the group.
            self.a
                .vex_rri(VexOp::sse2(opcode), false, group, out, source, count);
        } else {
            if out != source {
                self.a.xmm_op(OPCODE_MOVDQA, out, source);
            }
            self.a.xmm_shift(opcode, group, out, count);
        }
    }

    /// `source` as an operand legacy SSE takes: loaded into `HOST_XMM_SRC` when it is a vector in
    /// memory. Even one the guest had to align: generated code does not count on where guest RAM
    /// starts in the host (`Gen::require_alignment`), and the host would fault.
    pub(super) fn packed_source(&mut self, source: Source) -> Source {
        match source {
            Source::Memory(m) if !self.addrs.vector_features.avx2 => {
                self.a.xmm_ld(HOST_XMM_SRC, m);
                Source::Register(HOST_XMM_SRC)
            }
            source => source,
        }
    }

    /// `source` in a register: `HOST_XMM_SRC` for a vector in memory.
    pub(super) fn source_register(&mut self, source: Source) -> u8 {
        match source {
            Source::Register(register) => register,
            Source::Memory(m) => {
                self.a.xmm_ld(HOST_XMM_SRC, m);
                HOST_XMM_SRC
            }
        }
    }

    /// Lane `source.lane` of an operand of a lane-engine instruction where it is: a register
    /// (`EvexForm::first`, or ModRM.rm) in its slot, the memory operand `evex_memory` set up in
    /// memory if an instruction can take it from there. An operand of less than 16 bytes is read
    /// alone, zero-extended, into `HOST_XMM_SRC`.
    pub(super) fn operand_source(
        &mut self,
        insn: &Insn,
        form: &EvexForm,
        source: ShuffleSource,
    ) -> Source {
        let lane = source.lane as u32;
        let register = match source.operand {
            ShuffleOperand::First => form.first(insn),
            ShuffleOperand::Second if insn.md == MODRM_MOD_REGISTER => insn.rm,
            ShuffleOperand::Second => {
                let memory = self.vector_operand;
                match form.memory_bytes {
                    1 | 2 => {
                        self.a.ld_ext(VALUE, memory, form.memory_bytes as u8, false);
                        self.a.movd_xmm_gpr(HOST_XMM_SRC, VALUE);
                    }
                    4 => self.a.movd_xmm_mem(HOST_XMM_SRC, memory),
                    8 => self.a.movq_xmm_mem(HOST_XMM_SRC, memory),
                    _ => {
                        let vector = Source::Memory(memory.plus(lane as i32 * XMM_SIZE));
                        return self.packed_source(vector);
                    }
                }
                return Source::Register(HOST_XMM_SRC);
            }
        };
        Source::Register(self.lane_source(vector_lane_offset(register, lane) as i32))
    }

    /// Where an instruction computes lane `lane` of its result, vector register `register`: the
    /// lane's slot, or, under a write mask, xmm0 for `commit_lane_result`. As
    /// `lane_destination`: after the reads of the operands' slots.
    pub(super) fn lane_result(&mut self, insn: &Insn, register: u8, lane: u32) -> u8 {
        if insn.evex_mask == 0 {
            self.lane_destination(vector_lane_offset(register, lane) as i32)
        } else {
            HOST_XMM_DST
        }
    }

    /// Merges what is in `lane_result`'s register into the guest's under the write mask, if the
    /// instruction has one.
    pub(super) fn commit_lane_result(
        &mut self,
        insn: &Insn,
        element_log2: u32,
        register: u8,
        lane: u32,
    ) {
        if insn.evex_mask != 0 {
            self.commit_vector_lane(insn, element_log2, register, lane);
        }
    }

    /// The shuffles, shifts by an immediate and absolute values of the lane engine, lane by lane
    /// and committed as they go, unless a later lane reads a lane of the destination an earlier
    /// one wrote (`reads_written_lane`): then every lane goes to `LANE_STAGING_SLOT` first.
    pub(super) fn lane_rearrange(&mut self, insn: &Insn, form: &EvexForm, lanes: u32) {
        let staged = match form.kind {
            EvexKind::Shuffle(shuffle) => self.reads_written_lane(insn, form, &shuffle, lanes),
            _ => false,
        };
        let staging = |lane: u32| mem(RSP, LANE_STAGING_SLOT + lane as i32 * XMM_SIZE);
        let destination = form.destination(insn);
        for lane in 0..lanes {
            let result = |this: &mut Self| {
                if staged {
                    HOST_XMM_DST
                } else {
                    this.lane_result(insn, destination, lane)
                }
            };
            let second = ShuffleSource {
                operand: ShuffleOperand::Second,
                lane: lane as u8,
            };
            match form.kind {
                EvexKind::Shuffle(shuffle) => {
                    let index = lane as usize;
                    let repeats = index > 0
                        && shuffle.sources[0] == shuffle.sources[index]
                        && shuffle.tables[0] == shuffle.tables[index];
                    if repeats && !staged && insn.evex_mask == 0 {
                        let first = self.lane_source(vector_lane_offset(destination, 0) as i32);
                        let out = result(self);
                        self.lane_copy(out, first);
                    } else {
                        self.shuffle_lane(insn, form, &shuffle, index, result);
                    }
                }
                EvexKind::Shift {
                    shift,
                    element_log2,
                    count,
                } => {
                    let opcode = match element_log2 {
                        1 => OPCODE_SHIFT_WORDS_IMMEDIATE,
                        2 => OPCODE_SHIFT_DWORDS_IMMEDIATE,
                        _ => OPCODE_SHIFT_QUADWORDS_IMMEDIATE,
                    };
                    let group = match shift {
                        ElementShift::Left => SHIFT_GROUP_LEFT,
                        ElementShift::RightLogical => SHIFT_GROUP_RIGHT_LOGICAL,
                        ElementShift::RightArithmetic => SHIFT_GROUP_RIGHT_ARITHMETIC,
                    };
                    let source = self.operand_source(insn, form, second);
                    let source = self.source_register(source);
                    let out = result(self);
                    self.shift_operation(opcode, group, out, source, count);
                }
                EvexKind::Absolute { lane_log2 } => {
                    let source = self.operand_source(insn, form, second);
                    let out = result(self);
                    let op = VexOp::map38(PABS_OPCODES[lane_log2 as usize]);
                    self.unary_operation(op, None, out, source);
                }
                _ => unreachable!("not a rearranging lane form"),
            }
            if staged {
                self.a.xmm_st(staging(lane), HOST_XMM_DST);
            } else {
                self.commit_lane_result(insn, form.element_log2, destination, lane);
            }
        }
        if staged {
            for lane in 0..lanes {
                self.a.xmm_ld(HOST_XMM_DST, staging(lane));
                self.commit_vector_lane(insn, form.element_log2, destination, lane);
            }
        }
    }

    /// Lane `lane` of a `Shuffle` into `result`: the one host instruction for it
    /// (`host_shuffle`), or each source through pshufb with the table's bytes from it kept and
    /// the rest zero (`SHUFFLE_ZERO`, bit 7, is pshufb's zero too), then the two ORed.
    fn shuffle_lane(
        &mut self,
        insn: &Insn,
        form: &EvexForm,
        shuffle: &Shuffle,
        lane: usize,
        result: impl Fn(&mut Self) -> u8,
    ) {
        let sources = shuffle.sources[lane];
        let same = sources[0] == sources[1];
        let mut table = shuffle.tables[lane];
        if insn.md != MODRM_MOD_REGISTER
            && form.memory_bytes < XMM_SIZE as u32
            && sources[1].operand == ShuffleOperand::Second
        {
            // The load cleared what is past the operand, as the table asks for with explicit
            // zeros: name them alike, which makes most of these a plain load.
            for (byte, index) in table.iter_mut().enumerate() {
                if *index >= SHUFFLE_SOURCE_BYTES && byte as u32 >= form.memory_bytes {
                    *index = SHUFFLE_SECOND + byte as u8;
                }
            }
        }
        if let Some(shuffle) = host_shuffle(table, same, self.addrs.vector_features) {
            let read =
                |this: &mut Self, operand: usize| this.operand_source(insn, form, sources[operand]);
            match shuffle {
                HostShuffle::Zero => {
                    let out = result(self);
                    self.a.xmm_op(OPCODE_PXOR, out, out);
                }
                HostShuffle::Copy(operand) => {
                    let source = read(self, operand);
                    let out = result(self);
                    match source {
                        Source::Register(source) => self.lane_copy(out, source),
                        Source::Memory(m) => self.a.xmm_ld(out, m),
                    }
                }
                HostShuffle::Unary { op, imm, operand } => {
                    let mut source = read(self, operand);
                    if op == MOVQ {
                        // Its memory form reads 8 bytes, not the 16 of `Source::Memory`.
                        source = Source::Register(self.source_register(source));
                    }
                    let out = result(self);
                    self.unary_operation(op, imm, out, source);
                }
                HostShuffle::ByteShift {
                    group,
                    count,
                    operand,
                } => {
                    let source = read(self, operand);
                    let source = self.source_register(source);
                    let out = result(self);
                    self.shift_operation(
                        OPCODE_SHIFT_QUADWORDS_IMMEDIATE,
                        group,
                        out,
                        source,
                        count,
                    );
                }
                HostShuffle::Binary { op, imm, operands } => {
                    let first = read(self, operands[0]);
                    let mut first = self.source_register(first);
                    let second = if operands[0] == operands[1] {
                        Source::Register(first)
                    } else {
                        if first == HOST_XMM_SRC {
                            // The other may come from memory too.
                            self.a.xmm_op(OPCODE_MOVDQA, HOST_XMM_DST, HOST_XMM_SRC);
                            first = HOST_XMM_DST;
                        }
                        read(self, operands[1])
                    };
                    let out = result(self);
                    self.vector_operation(op, imm, out, first, second);
                }
            }
            return;
        }
        let one_source = if same
            || !(SHUFFLE_SECOND..SHUFFLE_SOURCE_BYTES).any(|index| table.contains(&index))
        {
            Some((sources[0], shuffle_table_folded(table)))
        } else if !(0..SHUFFLE_SECOND).any(|index| table.contains(&index)) {
            Some((sources[1], shuffle_table_folded(table)))
        } else {
            None
        };
        if let Some((source, table)) = one_source {
            let source = self.operand_source(insn, form, source);
            let source = self.source_register(source);
            let out = result(self);
            self.shuffle_bytes(out, source, table);
            return;
        }
        let only = |range: core::ops::Range<u8>| shuffle_table_only(table, range);
        // One after the other: both may be lanes of an operand in memory.
        let first = self.operand_source(insn, form, sources[0]);
        let first = self.source_register(first);
        self.shuffle_bytes(HOST_XMM_DST, first, only(0..SHUFFLE_SECOND));
        let second = self.operand_source(insn, form, sources[1]);
        let second = self.source_register(second);
        self.shuffle_bytes(
            HOST_XMM_SRC,
            second,
            only(SHUFFLE_SECOND..SHUFFLE_SOURCE_BYTES),
        );
        let out = result(self);
        self.vector_operation(
            VexOp::sse2(OPCODE_POR),
            None,
            out,
            HOST_XMM_DST,
            Source::Register(HOST_XMM_SRC),
        );
    }

    /// `out` = pshufb of `source` by a constant table.
    fn shuffle_bytes(&mut self, out: u8, source: u8, table: [u8; LANE_BYTES]) {
        let literal = self.a.literal16(table);
        if self.addrs.vector_features.avx2 {
            let op = VexOp::map38(OPCODE38_PSHUFB);
            self.a.vex_literal(op, false, out, source, literal);
        } else {
            if out != source {
                self.a.xmm_op(OPCODE_MOVDQA, out, source);
            }
            self.a.xmm_op38_literal(OPCODE38_PSHUFB, out, literal);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// What `shuffle` makes of bytes numbered as a table numbers them.
    fn run(shuffle: HostShuffle) -> [u8; LANE_BYTES] {
        let lane =
            |operand: usize| core::array::from_fn(|byte| (operand * LANE_BYTES + byte) as u8);
        let pick = |from: [u8; LANE_BYTES], imm: u8, start: usize, bytes: usize, byte: usize| {
            let (element, within) = ((byte - start) / bytes, (byte - start) % bytes);
            from[start + (imm >> (2 * element) & 3) as usize * bytes + within]
        };
        match shuffle {
            HostShuffle::Zero => [SHUFFLE_ZERO; LANE_BYTES],
            HostShuffle::Copy(operand) => lane(operand),
            HostShuffle::Unary { op, imm, operand } => {
                let from: [u8; LANE_BYTES] = lane(operand);
                core::array::from_fn(|byte| match (op, byte < LANE_BYTES / 2) {
                    (MOVQ, true) | (PSHUFHW, true) | (PSHUFLW, false) => from[byte],
                    (MOVQ, false) => SHUFFLE_ZERO,
                    (PSHUFLW, true) => pick(from, imm.unwrap(), 0, 2, byte),
                    (PSHUFHW, false) => pick(from, imm.unwrap(), LANE_BYTES / 2, 2, byte),
                    _ => pick(from, imm.unwrap(), 0, 4, byte),
                })
            }
            HostShuffle::ByteShift {
                group,
                count,
                operand,
            } => {
                let from: [u8; LANE_BYTES] = lane(operand);
                core::array::from_fn(|byte| {
                    let index = if group == SHIFT_GROUP_LEFT_BYTES {
                        byte.checked_sub(count as usize)
                    } else {
                        Some(byte + count as usize)
                    };
                    let taken = index.and_then(|index| from.get(index));
                    taken.copied().unwrap_or(SHUFFLE_ZERO)
                })
            }
            HostShuffle::Binary { op, imm, operands } => {
                let [first, second]: [[u8; LANE_BYTES]; 2] = operands.map(lane);
                core::array::from_fn(|byte| match op {
                    PALIGNR => {
                        let index = byte + imm.unwrap() as usize;
                        let both = [second, first].concat();
                        both[index]
                    }
                    PBLENDW if imm.unwrap() >> (byte / 2) & 1 != 0 => second[byte],
                    PBLENDW => first[byte],
                    SHUFPS => {
                        let from = if byte < 8 { first } else { second };
                        pick(from, imm.unwrap(), 0, 4, byte)
                    }
                    _ => {
                        let low = UNPACK_LOW.iter().position(|&opcode| opcode == op.opcode);
                        let high = UNPACK_HIGH.iter().position(|&opcode| opcode == op.opcode);
                        let bytes = 1 << low.or(high).unwrap();
                        let start = if low.is_some() { 0 } else { LANE_BYTES / 2 };
                        let element = byte / bytes;
                        let from = [first, second][element % 2];
                        from[start + element / 2 * bytes + byte % bytes]
                    }
                })
            }
        }
    }

    /// Whatever instruction a table gets makes that table, and the tables of the instructions
    /// all get one.
    #[test]
    fn a_table_gets_an_instruction_that_makes_it() {
        const SAMPLES: [u8; 6] = [0x00, 0x1b, 0x4e, 0x93, 0xe4, 0xff];
        let features = HostVectorFeatures::detect();
        if !features.sse41 {
            return;
        }
        let mut made = vec![HostShuffle::Zero];
        for operand in 0..2 {
            made.push(HostShuffle::Copy(operand));
            for op in [PSHUFD, PSHUFLW, PSHUFHW] {
                made.extend(SAMPLES.map(|imm| HostShuffle::Unary {
                    op,
                    imm: Some(imm),
                    operand,
                }));
            }
            made.push(HostShuffle::Unary {
                op: MOVQ,
                imm: None,
                operand,
            });
            for count in 1..LANE_BYTES as u8 {
                for group in [SHIFT_GROUP_LEFT_BYTES, SHIFT_GROUP_RIGHT_BYTES] {
                    made.push(HostShuffle::ByteShift {
                        group,
                        count,
                        operand,
                    });
                }
            }
        }
        for operands in [[0, 1], [1, 0], [0, 0], [1, 1]] {
            let binary = |op: VexOp, imm: Option<u8>| HostShuffle::Binary { op, imm, operands };
            made.extend(
                [UNPACK_LOW, UNPACK_HIGH]
                    .concat()
                    .into_iter()
                    .map(|opcode| binary(VexOp::sse2(opcode), None)),
            );
            made.extend((0..LANE_BYTES as u8).map(|count| binary(PALIGNR, Some(count))));
            for imm in SAMPLES {
                made.push(binary(SHUFPS, Some(imm)));
                made.push(binary(PBLENDW, Some(imm)));
            }
        }
        for shuffle in made {
            let table = run(shuffle);
            let found = host_shuffle(table, false, features);
            assert_eq!(found.map(run), Some(table), "{shuffle:?} became {found:?}");
        }
        let reversed = core::array::from_fn(|byte| 15 - byte as u8);
        assert_eq!(host_shuffle(reversed, false, features), None);
    }
}
