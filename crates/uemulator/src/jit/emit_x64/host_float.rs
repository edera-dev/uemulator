//! Guest floating point as the host's own instruction, with nothing checked before or after: the
//! host has the guest's MXCSR loaded (`arch_x64::arm_float_stub`), so results, NaNs, rounding,
//! DAZ, FTZ and the exception flags are the guest's by definition as long as the operands go in
//! in the guest's order (it decides which of two NaNs comes out).
//!
//! That works only while every exception is masked, since an unmasked one would fault in the
//! host: with one unmasked the guest runs other blocks, compiled with `Gen::host_float` off
//! (`Cpu::code_tag`), which check each operation. An element raises its flags even if its result
//! is thrown away, so elements a write mask turns off are zeroed in the operands first.

use super::*;

/// The operands of an instruction with a write mask, zero where the mask is.
const MASKED_FIRST: u8 = 0;
const MASKED_SECOND: u8 = 1;
const MASKED_DESTINATION: u8 = 4;
/// Results that do not go straight to the destination's slot, and scratch.
const RESULT: u8 = 5;
const TEMPORARY: u8 = 3;
/// The legacy predicates `Gen::emulated_compare` is made of (SDM, CMPPD, table 3-1).
const EQUAL: u8 = 0;
const LESS: u8 = 1;
const LESS_EQUAL: u8 = 2;
const UNORDERED: u8 = 3;
const NOT_EQUAL: u8 = 4;
const NOT_LESS: u8 = 5;
const NOT_LESS_EQUAL: u8 = 6;
const ORDERED: u8 = 7;
const LEGACY_PREDICATES: u8 = 8;

/// The second operand of a host instruction.
#[derive(Clone, Copy)]
pub(super) enum Source {
    Register(u8),
    Memory(Mem),
}

impl Gen<'_> {
    /// Makes sure the guest's MXCSR is the host's. Before anything of the instruction can branch
    /// to its slow path, or the code after it would not know: a helper called while armed comes
    /// back armed (`arch_x64::pinned_call`). Clobbers the host flags.
    pub(super) fn arm_float(&mut self) {
        if core::mem::replace(&mut self.float_armed, true) {
            return;
        }
        let (entry, resume) = (self.a.label(), self.a.label());
        self.a.cmp_m8_imm(mem(CPU, HOST_FLOAT_ARMED), 0);
        self.a.jcc(E, entry);
        self.a.bind(resume);
        self.float_gates.push((entry, resume));
    }

    /// `out = first op second` with `opcode` in the encoding of `shape`, and its imm8 if it has
    /// one; `out` may be either operand. A scalar instruction keeps the rest of `first`. Without
    /// AVX a packed operand in memory has to be aligned.
    fn float_operation(
        &mut self,
        shape: FloatShape,
        opcode: u8,
        imm: Option<u8>,
        out: u8,
        first: u8,
        second: Source,
    ) {
        if self.addrs.vector_features.avx2 {
            match second {
                Source::Register(second) => {
                    self.a.vex_rr(shape.vex(opcode), false, out, first, second)
                }
                Source::Memory(m) => self.a.vex_rm(shape.vex(opcode), false, out, first, m),
            }
        } else {
            let overlaps =
                out != first && matches!(second, Source::Register(second) if second == out);
            let work = if overlaps { TEMPORARY } else { out };
            if work != first {
                self.a.xmm_op(OPCODE_MOVDQA, work, first);
            }
            match second {
                Source::Register(second) => self.a.float_op(shape, opcode, work, second),
                Source::Memory(m) => self.a.float_op_mem(shape, opcode, false, work, m),
            }
            if let Some(imm) = imm {
                self.a.code.push(imm);
            }
            if overlaps {
                self.a.xmm_op(OPCODE_MOVDQA, out, work);
            }
            return;
        }
        if let Some(imm) = imm {
            self.a.code.push(imm);
        }
    }

    /// `out = op source` for the instructions with one operand: packed square roots and the
    /// packed conversions.
    fn float_unary(&mut self, shape: FloatShape, opcode: u8, out: u8, source: Source) {
        match (self.addrs.vector_features.avx2, source) {
            (true, Source::Register(source)) => {
                self.a.vex_rr(shape.vex(opcode), false, out, 0, source)
            }
            (true, Source::Memory(m)) => self.a.vex_rm(shape.vex(opcode), false, out, 0, m),
            (false, Source::Register(source)) => self.a.float_op(shape, opcode, out, source),
            (false, Source::Memory(m)) => self.a.float_op_mem(shape, opcode, false, out, m),
        }
    }

    /// `x` = the operand at `m`, as many bytes as an instruction of `shape` reads: only those are
    /// known to be in the page.
    fn load_operand(&mut self, shape: FloatShape, x: u8, m: Mem) {
        match shape {
            FloatShape::ScalarSingle => self.a.movd_xmm_mem(x, m),
            FloatShape::ScalarDouble => self.a.movq_xmm_mem(x, m),
            _ => self.a.xmm_ld(x, m),
        }
    }

    /// `source` as an operand legacy SSE takes: loaded into `HOST_XMM_SRC` when it is a vector in
    /// memory that may not be aligned.
    fn packed_source(&mut self, source: Source, aligned: bool) -> Source {
        match source {
            Source::Memory(m) if !aligned && !self.addrs.vector_features.avx2 => {
                self.a.xmm_ld(HOST_XMM_SRC, m);
                Source::Register(HOST_XMM_SRC)
            }
            source => source,
        }
    }

    /// `Gen::float_vector` with the host armed.
    pub(super) fn host_float_vector(
        &mut self,
        insn: &Insn,
        form: FloatForm,
        broadcast: bool,
        next: u64,
        insn_index: u32,
        rip: u64,
    ) {
        self.arm_float();
        let (slow, resume) = self.evex_entry(form.gate, insn_index, rip);
        let memory = insn.md != MODRM_MOD_REGISTER;
        if memory && broadcast {
            self.broadcast_memory(insn, form.element_log2(), form.bytes, next, slow);
        } else if memory {
            let aligned = form.aligned_memory();
            self.evex_memory(insn, form.memory_bytes(), aligned, false, next, slow);
        }
        let masked = insn.evex_mask != 0;
        if masked {
            self.begin_masked_write(insn, form.element_log2());
        }
        let lanes = form.bytes / XMM_SIZE as u32;
        for lane in 0..lanes {
            let second = if memory {
                let m = mem_idx(ADDR, SCRATCH_B, 0, lane as i32 * XMM_SIZE);
                if form.scalar {
                    Source::Memory(m)
                } else {
                    self.packed_source(Source::Memory(m), form.aligned_memory())
                }
            } else {
                Source::Register(self.lane_source(vector_lane_offset(insn.rm, lane) as i32))
            };
            if masked {
                self.host_float_masked_lane(insn, form, second, lane);
            } else {
                self.host_float_lane(insn, form, second, lane);
            }
        }
        if !form.legacy() {
            self.zero_vector_lanes(insn.reg, lanes);
        }
        self.a.bind(resume);
        self.live = false;
    }

    fn host_float_lane(&mut self, insn: &Insn, form: FloatForm, second: Source, lane: u32) {
        let destination = vector_lane_offset(insn.reg, lane) as i32;
        if matches!(form.op, FloatOp::Fused { .. }) {
            let first = self.lane_source(vector_lane_offset(insn.vex_v, lane) as i32);
            let held = self.lane_source(destination);
            self.fused(insn, form, held, first, second);
            self.lane_written(destination);
            return;
        }
        let first = if form.op == FloatOp::SquareRoot && !form.scalar {
            0
        } else {
            self.lane_source(vector_lane_offset(form.first(insn), lane) as i32)
        };
        let out = self.lane_destination(destination);
        self.host_float_operation(insn, form, out, first, second);
        self.lane_written(destination);
    }

    /// `out` = `form` of `first` (not read by a packed square root) and `second`.
    fn host_float_operation(
        &mut self,
        insn: &Insn,
        form: FloatForm,
        out: u8,
        first: u8,
        second: Source,
    ) {
        let shape = FloatShape::new(form.double, form.scalar);
        let opcode = match form.op {
            FloatOp::Add => OPCODE_FLOAT_ADD,
            FloatOp::Subtract => OPCODE_FLOAT_SUBTRACT,
            FloatOp::Multiply => OPCODE_FLOAT_MULTIPLY,
            FloatOp::Divide => OPCODE_FLOAT_DIVIDE,
            FloatOp::Minimum => OPCODE_FLOAT_MINIMUM,
            FloatOp::Maximum => OPCODE_FLOAT_MAXIMUM,
            FloatOp::SquareRoot if !form.scalar => {
                self.float_unary(shape, OPCODE_FLOAT_SQRT, out, second);
                return;
            }
            FloatOp::SquareRoot => OPCODE_FLOAT_SQRT,
            FloatOp::Compare(_) => {
                self.host_compare(shape, insn.imm as u8, out, first, second);
                return;
            }
            FloatOp::Fused { .. } => unreachable!("`fused` does those"),
        };
        self.float_operation(shape, opcode, None, out, first, second);
    }

    /// The guest's own FMA instruction on `held`, a copy of its destination that becomes the
    /// result.
    fn fused(&mut self, insn: &Insn, form: FloatForm, held: u8, first: u8, second: Source) {
        let op = VexOp {
            w: form.double,
            ..VexOp::map38(insn.op as u8)
        };
        match second {
            Source::Register(second) => self.a.vex_rr(op, false, held, first, second),
            Source::Memory(m) => self.a.vex_rm(op, false, held, first, m),
        }
    }

    /// `host_float_lane` under a write mask (`begin_masked_write` came first).
    fn host_float_masked_lane(&mut self, insn: &Insn, form: FloatForm, second: Source, lane: u32) {
        let select = HOST_XMM_SELECT;
        let element_log2 = form.element_log2();
        let second = match second {
            Source::Memory(m) => {
                self.load_operand(FloatShape::new(form.double, form.scalar), MASKED_SECOND, m);
                MASKED_SECOND
            }
            Source::Register(second) => second,
        };
        self.select_masked_elements(ACC, element_log2, lane);
        if second != MASKED_SECOND {
            self.a.xmm_op(OPCODE_MOVDQA, MASKED_SECOND, second);
        }
        self.a.xmm_op(OPCODE_PAND, MASKED_SECOND, select);
        if form.op != FloatOp::SquareRoot {
            let first = vector_lane_offset(form.first(insn), lane) as i32;
            self.load_lane(MASKED_FIRST, first);
            self.a.xmm_op(OPCODE_PAND, MASKED_FIRST, select);
        }
        if form.op == FloatOp::Divide {
            // 0 / 0 is invalid: all ones is a quiet NaN, which raises nothing.
            self.a.xmm_op(OPCODE_PCMPEQD, TEMPORARY, TEMPORARY);
            self.a.xmm_op(OPCODE_PXOR, TEMPORARY, select);
            self.a.xmm_op(OPCODE_POR, MASKED_SECOND, TEMPORARY);
        }
        let result = if matches!(form.op, FloatOp::Fused { .. }) {
            self.load_lane(
                MASKED_DESTINATION,
                vector_lane_offset(insn.reg, lane) as i32,
            );
            self.a.xmm_op(OPCODE_PAND, MASKED_DESTINATION, select);
            let second = Source::Register(MASKED_SECOND);
            self.fused(insn, form, MASKED_DESTINATION, MASKED_FIRST, second);
            MASKED_DESTINATION
        } else {
            let second = Source::Register(MASKED_SECOND);
            self.host_float_operation(insn, form, RESULT, MASKED_FIRST, second);
            RESULT
        };
        self.commit_vector_lane_from(result, insn, element_log2, insn.reg, lane);
    }

    /// `out` = `predicate` (the 32 of vcmpps) of `first` against `second`, all ones per element
    /// where it holds, raising what the guest's raises. A scalar shape keeps the rest of `first`.
    /// Without AVX clobbers xmm2 to xmm5 for the predicates past the first eight.
    fn host_compare(
        &mut self,
        shape: FloatShape,
        predicate: u8,
        out: u8,
        first: u8,
        second: Source,
    ) {
        if self.addrs.vector_features.avx2 || predicate < LEGACY_PREDICATES {
            let compare = OPCODE_FLOAT_COMPARE;
            self.float_operation(shape, compare, Some(predicate), out, first, second);
            return;
        }
        let second = match second {
            Source::Register(second) => second,
            Source::Memory(m) => {
                self.load_operand(shape, HOST_XMM_SRC, m);
                HOST_XMM_SRC
            }
        };
        let result = self.emulated_compare(shape, predicate, first, second);
        match shape {
            FloatShape::ScalarSingle | FloatShape::ScalarDouble => {
                let result = Source::Register(result);
                self.float_operation(shape, OPCODE_FLOAT_MOVE_LOW, None, out, first, result);
            }
            _ => self.a.xmm_op(OPCODE_MOVDQA, out, result),
        }
    }

    /// The predicates only VEX encodes, from the eight legacy ones, which differ in what they
    /// give for a NaN and in whether a quiet one raises invalid. Returns the register the result
    /// is in, whose elements above a scalar one are anything.
    fn emulated_compare(
        &mut self,
        shape: FloatShape,
        predicate: u8,
        first: u8,
        second: u8,
    ) -> u8 {
        const RESULT: u8 = 2;
        const OTHER: u8 = 3;
        const ORDERED_ELEMENTS: u8 = 4;
        const OPPOSITE_SIGNALING: u8 = 0x10;
        let compare = |this: &mut Self, out: u8, a: u8, b: u8, predicate: u8| {
            this.a.xmm_op(OPCODE_MOVDQA, out, a);
            this.a.float_compare(shape, out, b, predicate);
        };
        let relation = predicate & 0xf;
        let opposite = predicate & OPPOSITE_SIGNALING != 0;
        // The orderings: the legacy predicate, whether it takes the operands swapped, and
        // whether it holds for a NaN.
        let ordering = match relation {
            0x1 => Some((LESS, false, false)),
            0x2 => Some((LESS_EQUAL, false, false)),
            0x5 => Some((NOT_LESS, false, true)),
            0x6 => Some((NOT_LESS_EQUAL, false, true)),
            0x9 => Some((NOT_LESS_EQUAL, true, true)),
            0xa => Some((NOT_LESS, true, true)),
            0xd => Some((LESS_EQUAL, true, false)),
            0xe => Some((LESS, true, false)),
            _ => None,
        };
        if let Some((legacy, swapped, with_nan)) = ordering {
            let (a, b) = if swapped {
                (second, first)
            } else {
                (first, second)
            };
            if !opposite {
                compare(self, RESULT, a, b, legacy);
                return RESULT;
            }
            // Quiet: the flags come from the ordered test, and zeros in place of an unordered
            // pair raise nothing.
            const LEFT: u8 = RESULT;
            const RIGHT: u8 = OTHER;
            compare(self, ORDERED_ELEMENTS, first, second, ORDERED);
            for (sanitized, operand) in [(LEFT, a), (RIGHT, b)] {
                self.a.xmm_op(OPCODE_MOVDQA, sanitized, operand);
                self.a.xmm_op(OPCODE_PAND, sanitized, ORDERED_ELEMENTS);
            }
            self.a.float_compare(shape, LEFT, RIGHT, legacy);
            if with_nan {
                self.a.xmm_op(OPCODE_PCMPEQD, OTHER, OTHER);
                self.a.xmm_op(OPCODE_PXOR, OTHER, ORDERED_ELEMENTS);
                self.a.xmm_op(OPCODE_POR, RESULT, OTHER);
            } else {
                self.a.xmm_op(OPCODE_PAND, RESULT, ORDERED_ELEMENTS);
            }
            return RESULT;
        }
        if opposite {
            // Signaling: the result is a quiet one's, the flags those of an ordering.
            compare(self, OTHER, first, second, LESS);
        }
        match relation {
            // Equal or unordered; not equal and ordered.
            0x8 | 0xc => {
                let (test, nan, join) = if relation == 0x8 {
                    (EQUAL, UNORDERED, OPCODE_POR)
                } else {
                    (NOT_EQUAL, ORDERED, OPCODE_PAND)
                };
                compare(self, RESULT, first, second, test);
                compare(self, OTHER, first, second, nan);
                self.a.xmm_op(join, RESULT, OTHER);
            }
            // False and true, for their flags.
            0xb | 0xf => {
                compare(self, RESULT, first, second, UNORDERED);
                let constant = if relation == 0xb {
                    OPCODE_PXOR
                } else {
                    OPCODE_PCMPEQD
                };
                self.a.xmm_op(constant, RESULT, RESULT);
            }
            legacy => compare(self, RESULT, first, second, legacy),
        }
        RESULT
    }

    /// The operands of `lane` of a masked compare into an opmask, zero in the elements the mask
    /// in `mask` turns off, in xmm0 and xmm1.
    pub(super) fn mask_compare_operands(
        &mut self,
        mask: u8,
        element_log2: u32,
        lane: u32,
        (first, second): (u8, u8),
    ) -> (u8, u8) {
        self.select_masked_elements(mask, element_log2, lane);
        for (masked, operand) in [(MASKED_FIRST, first), (MASKED_SECOND, second)] {
            if masked != operand {
                self.a.xmm_op(OPCODE_MOVDQA, masked, operand);
            }
            self.a.xmm_op(OPCODE_PAND, masked, HOST_XMM_SELECT);
        }
        (MASKED_FIRST, MASKED_SECOND)
    }

    /// `host_compare` of whole lanes into xmm0, for a compare into an opmask.
    pub(super) fn mask_compare_lane(
        &mut self,
        double: bool,
        predicate: u8,
        first: u8,
        second: u8,
    ) {
        let shape = FloatShape::new(double, false);
        let second = Source::Register(second);
        self.host_compare(shape, predicate, HOST_XMM_DST, first, second);
    }

    /// `Gen::scalar_float` with the host armed.
    pub(super) fn host_scalar_float(
        &mut self,
        insn: &Insn,
        form: ScalarFloatForm,
        next: u64,
        insn_index: u32,
        rip: u64,
    ) {
        self.arm_float();
        let (slow, resume) = self.evex_entry(form.gate, insn_index, rip);
        // The compare touches only `Cpu`'s flags.
        self.uses_vector_cache = true;
        let double = form.double;
        let wide = form.integer_bytes == 8;
        let from_integer = form.op == ScalarFloatOp::FromInteger;
        let general = insn.rm & GENERAL_REGISTER_MASK;
        let source = if insn.md != MODRM_MOD_REGISTER {
            self.evex_memory(insn, form.memory_bytes(), false, false, next, slow);
            Source::Memory(mem_idx(ADDR, SCRATCH_B, 0, 0))
        } else if from_integer {
            Source::Register(pinned_host(general).unwrap_or_else(|| {
                self.read_reg(VALUE, general, false, form.integer_bytes as u8);
                VALUE
            }))
        } else {
            Source::Register(self.lane_source(vector_lane_offset(insn.rm, 0) as i32))
        };
        let mut live = false;
        match form.op {
            ScalarFloatOp::Compare { signaling } => {
                self.host_float_flags(insn, double, signaling, source);
                // The interpreter leaves the flags in `Cpu` only.
                let reload = self.a.label();
                self.slows.last_mut().unwrap().resume = reload;
                self.flag_reloads.push((reload, resume));
                live = true;
            }
            ScalarFloatOp::ToInteger { truncate } => {
                let opcode = if truncate {
                    OPCODE_CONVERT_TRUNCATE
                } else {
                    OPCODE_CONVERT_ROUND
                };
                let shape = FloatShape::new(double, true);
                match source {
                    Source::Register(source) => {
                        self.a.float_convert(shape, opcode, wide, VALUE, source)
                    }
                    Source::Memory(m) => self.a.float_op_mem(shape, opcode, wide, VALUE, m),
                }
                let bytes = form.integer_bytes as u8;
                self.write_reg(insn.reg & GENERAL_REGISTER_MASK, false, bytes, VALUE);
            }
            ScalarFloatOp::FromInteger | ScalarFloatOp::Widen | ScalarFloatOp::Narrow => {
                // Element 0 is the result; the rest of the lane is vvvv's (legacy: the
                // destination's own), which the host's instruction keeps too.
                let rest = if form.legacy() { insn.reg } else { insn.vex_v };
                let first = self.lane_source(vector_lane_offset(rest, 0) as i32);
                let destination = vector_lane_offset(insn.reg, 0) as i32;
                let out = self.lane_destination(destination);
                if from_integer {
                    if out != first {
                        self.a.xmm_op(OPCODE_MOVDQA, out, first);
                    }
                    let shape = FloatShape::new(double, true);
                    let opcode = OPCODE_CONVERT_FROM_INTEGER;
                    match source {
                        Source::Register(source) => {
                            self.a.float_convert(shape, opcode, wide, out, source)
                        }
                        Source::Memory(m) => self.a.float_op_mem(shape, opcode, wide, out, m),
                    }
                } else {
                    let shape = FloatShape::new(form.op == ScalarFloatOp::Narrow, true);
                    let opcode = OPCODE_FLOAT_CONVERT_PRECISION;
                    self.float_operation(shape, opcode, None, out, first, source);
                }
                self.lane_written(destination);
                if !form.legacy() {
                    self.zero_vector_lanes(insn.reg, 1);
                }
            }
        }
        self.a.bind(resume);
        self.live = live;
    }

    /// ucomis (comis if `signaling`): the host's flags become the guest's, and `Cpu::eflags` gets
    /// them with an `Eflags` record. SF, ZF, AF, PF and CF go there in one byte from `lahf`; OF,
    /// which the compare clears, has to go before it, while the host flags are free.
    fn host_float_flags(&mut self, insn: &Insn, double: bool, signaling: bool, second: Source) {
        const OVERFLOW_BYTE: i32 = 1;
        const OPCODE_FLOAT_COMPARE_ORDERED: u8 = 0x2f;
        let first = self.lane_source(vector_lane_offset(insn.reg, 0) as i32);
        self.a.and_m8_imm(
            mem(CPU, EFLAGS + OVERFLOW_BYTE),
            !(OF >> (8 * OVERFLOW_BYTE)) as u8,
        );
        let opcode = if signaling {
            OPCODE_FLOAT_COMPARE_ORDERED
        } else {
            OPCODE_FLOAT_COMPARE_UNORDERED
        };
        self.float_unary(FloatShape::new(double, false), opcode, first, second);
        self.a.store_flags_byte(mem(CPU, EFLAGS));
        self.a
            .st_imm8(mem(CPU, LAZY_OP), LazyFlagsOp::Eflags as u8);
    }

    /// `Gen::float_convert` with the host armed. Where the element width changes, a source lane
    /// feeds two result lanes or the other way around; the order of the loop keeps a destination
    /// that is also the source from being overwritten before its use.
    pub(super) fn host_float_convert(
        &mut self,
        insn: &Insn,
        form: ConvertForm,
        next: u64,
        insn_index: u32,
        rip: u64,
    ) {
        const HIGH_QUADWORD: u8 = 0b1110_1110;
        self.arm_float();
        let (slow, resume) = self.evex_entry(form.gate, insn_index, rip);
        let memory = insn.md != MODRM_MOD_REGISTER;
        let aligned = form.legacy() && form.source_bytes == XMM_SIZE as u32;
        if memory {
            self.evex_memory(insn, form.source_bytes, aligned, false, next, slow);
        }
        let (shape, opcode) = convert_instruction(form.op);
        let piece = |byte: u32| mem_idx(ADDR, SCRATCH_B, 0, byte as i32);
        let source_lane = |this: &mut Self, lane: u32| {
            if memory {
                this.packed_source(Source::Memory(piece(lane * XMM_SIZE as u32)), aligned)
            } else {
                Source::Register(this.lane_source(vector_lane_offset(insn.rm, lane) as i32))
            }
        };
        let result_lanes = form.destination_bytes.div_ceil(XMM_SIZE as u32);
        for step in 0..result_lanes {
            // Widening, lane n reads lane n / 2: from the top down no lane is written while a
            // later step still reads it. Narrowing, lane n reads 2n and 2n + 1.
            let lane = if form.op.widens() {
                result_lanes - 1 - step
            } else {
                step
            };
            let destination = vector_lane_offset(insn.reg, lane) as i32;
            if form.op.widens() {
                let source = if memory {
                    Source::Memory(piece(lane * XMM_HALF as u32))
                } else {
                    let source = self.lane_source(vector_lane_offset(insn.rm, lane / 2) as i32);
                    if lane % 2 == 1 {
                        self.a.pshufd(TEMPORARY, source, HIGH_QUADWORD);
                        Source::Register(TEMPORARY)
                    } else {
                        Source::Register(source)
                    }
                };
                let out = self.lane_destination(destination);
                self.float_unary(shape, opcode, out, source);
                self.lane_written(destination);
            } else if form.op.narrows() {
                let low = source_lane(self, lane * 2);
                self.float_unary(shape, opcode, RESULT, low);
                if (lane * 2 + 1) * (XMM_SIZE as u32) < form.source_bytes {
                    let high = source_lane(self, lane * 2 + 1);
                    self.float_unary(shape, opcode, TEMPORARY, high);
                    self.a.xmm_op(OPCODE_PUNPCKLQDQ, RESULT, TEMPORARY);
                }
                self.store_lane(RESULT, destination);
            } else {
                let source = source_lane(self, lane);
                let out = self.lane_destination(destination);
                self.float_unary(shape, opcode, out, source);
                self.lane_written(destination);
            }
        }
        if !form.legacy() {
            self.zero_vector_lanes(insn.reg, result_lanes);
        }
        self.a.bind(resume);
        self.live = false;
    }
}
