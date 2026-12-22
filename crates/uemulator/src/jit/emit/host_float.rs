//! Floating point on hosts with FEAT_AFP (`jit::host_has_afp`): one host instruction per x86 one
//! and 128-bit lane, with nothing checked before or after.
//!
//! With FPCR.AH set, Arm's results and cumulative exception flags are x86's for every operand:
//! which NaN comes out, min and max of zeros and NaNs, flush-to-zero before and after, tininess
//! after rounding, denormal operands (FPSR.IDC, which is MXCSR.DE), and a NaN's or invalid
//! operation's precedence over them. `diff_host_float.rs` holds each form to the interpreter's
//! software arithmetic. FPCR.NEP keeps the elements above a scalar result, as x86 does: from the
//! first source of a two-operand operation, the addend of a fused one and the destination of a
//! conversion or square root.
//!
//! What is left is the state. The flags pile up in FPSR while the host is armed
//! (`arch_a64::arm_float_stub`, which has the rule about Rust code) and reach `Cpu::mxcsr` when
//! anything could look. That works only while every exception is masked, since nothing here can
//! fault: with one unmasked the guest runs other blocks, compiled with `Gen::host_float` off
//! (`Cpu::code_tag`). A flag is raised even by an element whose result is thrown away, so
//! elements a write mask turns off are zeroed in the operands first.
//!
//! Lanes are computed straight into the destination's slot of the vector cache
//! (`Gen::lane_destination`), which is safe because nothing can stop an instruction or send it to
//! its slow path once its memory operand's page is known.

use super::*;

/// Results that are not the destination itself, and masked operands.
const RESULT: u32 = 4;
const MASKED_FIRST: u32 = 5;
const MASKED_SECOND: u32 = 6;
const MASKED_DESTINATION: u32 = 7;
/// The elements a write mask turns on (`Gen::select_masked_elements`).
const SELECT: u32 = VECTOR_TEMPORARY;

/// `size` of the vector forms, and the integer lane size and width, of singles or doubles.
fn lane_shape(double: bool) -> (u32, u32, u32) {
    if double { (1, 3, 64) } else { (0, 2, 32) }
}

impl Gen<'_> {
    /// Makes sure the host's floating point is armed. Clobbers x30 and, if it was not, x2..x6:
    /// call it before the instruction loads anything.
    pub(super) fn arm_float(&mut self) {
        if core::mem::replace(&mut self.float_armed, true) {
            return;
        }
        let (entry, resume) = (self.asm.label(), self.asm.label());
        self.asm.ldrb(FLUSH_SCRATCH, CPU, HOST_FLOAT_ARMED_OFFSET);
        self.asm.cbz(FLUSH_SCRATCH, entry, false);
        self.asm.bind(resume);
        self.float_gates.push((entry, resume));
    }

    /// A register to put a new element 0 for vector register `register` in, holding the low lane
    /// of `rest`, whose other elements it keeps. Not `source`, which the element is made from.
    fn begin_element(&mut self, rest: u8, register: u8, source: Option<u32>) -> u32 {
        let held = self.lane_source(vector_lane_offset(rest, 0) as u32);
        let destination = self.lane_destination(vector_lane_offset(register, 0) as u32);
        let work = if rest != register && source == Some(destination) {
            VECTOR_DST
        } else {
            destination
        };
        self.copy_vector(work, held);
        work
    }

    fn finish_element(&mut self, work: u32, register: u8) {
        self.store_lane(work, vector_lane_offset(register, 0) as u32);
    }

    /// `Gen::float_vector` and `Gen::scalar_arithmetic` with the host's floating point armed.
    pub(super) fn host_float_vector(
        &mut self,
        insn: &Insn,
        form: FloatForm,
        broadcast: bool,
        next_rip: u64,
        insn_index: u32,
        rip: u64,
    ) {
        let (slow, resume) = self.evex_entry(form.gate, insn_index, rip);
        self.arm_float();
        let memory = insn.md != MODRM_MOD_REGISTER;
        let element_log2 = form.element_log2();
        let masked = insn.evex_mask != 0;
        // An addend in memory that the product accumulates onto goes straight into the
        // destination's register: `SCRATCH_B` keeps its address.
        let addend_in_memory = memory
            && !broadcast
            && !masked
            && !form.scalar
            && matches!(
                form.op,
                FloatOp::Fused {
                    order: FusedOrder::Second,
                    ..
                }
            );
        // A comparison has v16..v21 for itself, and never a write mask on its elements.
        let targets = match form.op {
            _ if broadcast => [VECTOR_SRC; VECTOR_LANES as usize],
            FloatOp::Compare(_) => FOUR_RESULTS,
            _ => MEMORY_LANES,
        };
        let bytes = form.memory_bytes();
        let second = if addend_in_memory {
            let host =
                self.vector_memory(insn, bytes, form.aligned_memory(), false, next_rip, slow);
            self.finish_host_address(host);
            None
        } else if memory && broadcast {
            let bytes = form.bytes;
            Some(self.broadcast_or_vector_memory(
                insn,
                true,
                element_log2,
                bytes,
                targets,
                next_rip,
                slow,
            ))
        } else if memory {
            let host =
                self.vector_memory(insn, bytes, form.aligned_memory(), false, next_rip, slow);
            self.read_vector(host, bytes, &targets);
            Some(targets)
        } else {
            None
        };
        let lanes = form.bytes / XMM_SIZE;
        if form.scalar {
            self.host_float_scalar(insn, form, second);
        } else {
            if masked {
                self.begin_masked_write(insn, element_log2);
            }
            for lane in 0..lanes {
                if masked {
                    self.host_float_masked_lane(insn, form, second, lane);
                } else {
                    self.host_float_lane(insn, form, second, addend_in_memory, lane);
                }
            }
        }
        if addend_in_memory && self.ordered_memory {
            // An acquire, as for the other vector loads (see `ordered_memory`).
            self.asm.dmb_ishld();
        }
        if !form.legacy() {
            self.zero_vector_lanes(insn.reg, lanes);
        }
        self.asm.bind(resume);
        self.live = None;
    }

    fn host_float_lane(
        &mut self,
        insn: &Insn,
        form: FloatForm,
        second: Option<[u32; VECTOR_LANES as usize]>,
        addend_in_memory: bool,
        lane: u32,
    ) {
        let (size, ..) = lane_shape(form.double);
        let destination = vector_lane_offset(insn.reg, lane) as u32;
        let first = vector_lane_offset(form.first(insn), lane) as u32;
        let a = if form.op == FloatOp::SquareRoot {
            VECTOR_DST
        } else {
            self.lane_source(first)
        };
        if let FloatOp::Fused {
            order,
            negate_product,
            negate_addend,
        } = form.op
        {
            let held = self.lane_source(destination);
            if addend_in_memory {
                let out = self.fresh_lane_destination(destination);
                self.asm.ldr_q(out, SCRATCH_B, lane * XMM_SIZE);
                self.fused_lane(size, out, [a, held, out], negate_product, negate_addend);
                return;
            }
            let b = self.second_operand_lane(insn, second, lane);
            let operands = fused_operands(order, held, a, b);
            let [multiplicand, multiplier, addend] = operands;
            let factor = multiplicand == held || multiplier == held;
            // In place, unless negating the addend there would change a factor first.
            let out = if addend == held && !(factor && negate_addend) {
                self.lane_destination(destination)
            } else {
                self.fresh_lane_destination(destination)
            };
            self.fused_lane(size, out, operands, negate_product, negate_addend);
            return;
        }
        let b = self.second_operand_lane(insn, second, lane);
        let out = self.lane_destination(destination);
        self.host_float_operation(insn, form, out, a, b);
    }

    /// `out` = `form` of `a` and `b` (the source of a square root), any of them the same register.
    fn host_float_operation(&mut self, insn: &Insn, form: FloatForm, out: u32, a: u32, b: u32) {
        let (size, ..) = lane_shape(form.double);
        let base = match form.op {
            FloatOp::Add => VEC_FADD,
            FloatOp::Subtract => VEC_FSUB,
            FloatOp::Multiply => VEC_FMUL,
            FloatOp::Divide => VEC_FDIV,
            FloatOp::Minimum => VEC_FMIN,
            FloatOp::Maximum => VEC_FMAX,
            FloatOp::SquareRoot => {
                self.asm.vec_unary(VEC_FSQRT, size, out, b);
                return;
            }
            FloatOp::Compare(_) => {
                self.host_compare(insn.imm as u8, form.double, false, out, a, b);
                return;
            }
            FloatOp::Fused { .. } => unreachable!("fused_lane does those"),
        };
        self.asm.vec_op(base, size, out, a, b);
    }

    /// `out` = multiplicand * multiplier + addend of `operands`, `out` either the addend or
    /// neither factor.
    fn fused_lane(
        &mut self,
        size: u32,
        out: u32,
        operands: [u32; 3],
        negate_product: bool,
        negate_addend: bool,
    ) {
        let [multiplicand, multiplier, addend] = operands;
        if negate_addend {
            // Not of a NaN: FPCR.AH has `fneg` leave its sign, which is what x86 returns.
            self.asm.vec_unary(VEC_FNEG, size, out, addend);
        } else {
            self.copy_vector(out, addend);
        }
        let accumulate = if negate_product { VEC_FMLS } else { VEC_FMLA };
        self.asm
            .vec_op(accumulate, size, out, multiplicand, multiplier);
    }

    /// `host_float_lane` under a write mask (`begin_masked_write` came first).
    fn host_float_masked_lane(
        &mut self,
        insn: &Insn,
        form: FloatForm,
        second: Option<[u32; VECTOR_LANES as usize]>,
        lane: u32,
    ) {
        let (size, ..) = lane_shape(form.double);
        self.select_masked_elements(SELECT, form.element_log2(), lane);
        let destination = vector_lane_offset(insn.reg, lane) as u32;
        if form.op != FloatOp::SquareRoot {
            let a = self.lane_source(vector_lane_offset(form.first(insn), lane) as u32);
            self.asm.vec_op(VEC_AND, 0, MASKED_FIRST, a, SELECT);
        }
        let b = self.second_operand_lane(insn, second, lane);
        self.asm.vec_op(VEC_AND, 0, MASKED_SECOND, b, SELECT);
        match form.op {
            FloatOp::Fused {
                order,
                negate_product,
                negate_addend,
            } => {
                let held = self.lane_source(destination);
                self.asm
                    .vec_op(VEC_AND, 0, MASKED_DESTINATION, held, SELECT);
                let operands =
                    fused_operands(order, MASKED_DESTINATION, MASKED_FIRST, MASKED_SECOND);
                self.fused_lane(size, RESULT, operands, negate_product, negate_addend);
            }
            op => {
                if op == FloatOp::Divide {
                    // 0 / 0 is invalid: all ones is a quiet NaN, which raises nothing.
                    self.asm
                        .vec_op(VEC_ORN, 0, MASKED_SECOND, MASKED_SECOND, SELECT);
                }
                self.host_float_operation(insn, form, RESULT, MASKED_FIRST, MASKED_SECOND);
            }
        }
        if insn.evex_zeroing {
            self.asm.vec_op(VEC_AND, 0, RESULT, RESULT, SELECT);
            self.store_lane(RESULT, destination);
        } else {
            let merged = self.lane_in_place(destination);
            self.asm.vec_op(VEC_BIT, 0, merged, RESULT, SELECT);
        }
    }

    /// The scalar forms, a memory operand in the first register of `second`.
    fn host_float_scalar(
        &mut self,
        insn: &Insn,
        form: FloatForm,
        second: Option<[u32; VECTOR_LANES as usize]>,
    ) {
        let double = form.double;
        let lane = |register: u8| vector_lane_offset(register, 0) as u32;
        let first = form.first(insn);
        let b = self.second_operand_lane(insn, second, 0);
        let base = match form.op {
            FloatOp::Add => FP_ADD,
            FloatOp::Subtract => FP_SUB,
            FloatOp::Multiply => FP_MUL,
            FloatOp::Divide => FP_DIV,
            FloatOp::Minimum => FP_MIN,
            FloatOp::Maximum => FP_MAX,
            FloatOp::SquareRoot => {
                let work = self.begin_element(first, insn.reg, Some(b));
                self.asm.float_scalar(FP_SQRT, double, work, b, 0);
                self.finish_element(work, insn.reg);
                return;
            }
            FloatOp::Compare(_) => {
                let a = self.lane_source(lane(first));
                self.host_compare(insn.imm as u8, double, true, RESULT, a, b);
                let work = self.begin_element(first, insn.reg, None);
                self.asm.insert_low_element(work, RESULT, double);
                self.finish_element(work, insn.reg);
                return;
            }
            FloatOp::Fused {
                order,
                negate_product,
                negate_addend,
            } => {
                let a = self.lane_source(lane(first));
                let held = self.lane_source(lane(insn.reg));
                let [multiplicand, multiplier, addend] = fused_operands(order, held, a, b);
                let base = match (negate_product, negate_addend) {
                    (false, false) => FP_MADD,
                    (true, false) => FP_MSUB,
                    (true, true) => FP_NMADD,
                    (false, true) => FP_NMSUB,
                };
                // The elements above are the addend's, x86's the destination's. A lane known to be
                // zero is in a register it shares, so neither way writes to `held` itself.
                if addend == held {
                    let out = self.lane_destination(lane(insn.reg));
                    self.asm
                        .float_fused(base, double, out, multiplicand, multiplier, addend);
                } else {
                    self.asm
                        .float_fused(base, double, RESULT, multiplicand, multiplier, addend);
                    let out = self.lane_in_place(lane(insn.reg));
                    self.asm.insert_low_element(out, RESULT, double);
                }
                return;
            }
        };
        let a = self.lane_source(lane(first));
        let out = self.lane_destination(lane(insn.reg));
        self.asm.float_scalar(base, double, out, a, b);
    }

    /// `out` = `predicate` (the 32 of vcmpps; cmpps has the first 8) of `a` against `b`, all ones
    /// per element where it holds, raising what x86 raises: invalid for any NaN if the predicate
    /// is a signaling one, else for a signaling NaN only. `scalar`: element 0 alone, the others
    /// of `out` undefined. `out` may be an operand. Clobbers v16..v21.
    ///
    /// `fcmeq` is quiet, `fcmgt` and `fcmge` are signaling, and each is false for a NaN. A
    /// predicate that is not one of them, or its negation, takes the flags from one of them and
    /// the unordered elements from integer compares.
    pub(super) fn host_compare(
        &mut self,
        predicate: u8,
        double: bool,
        scalar: bool,
        out: u32,
        a: u32,
        b: u32,
    ) {
        const FLAGS_ONLY: u32 = 16;
        const ORDERED: u32 = 17;
        const LEFT: u32 = 18;
        const RIGHT: u32 = 19;
        const RELATION: u32 = 21;
        const OPPOSITE_SIGNALING: u8 = 0x10;
        const FALSE: u8 = 0xb;
        const TRUE: u8 = 0xf;
        #[derive(Clone, Copy)]
        enum Test {
            Equal,
            AtLeast,
            Greater,
        }
        let test = |this: &mut Self, test: Test, out: u32, a: u32, b: u32| {
            let (vector, element) = match test {
                Test::Equal => (VEC_FCMEQ, FP_CMEQ),
                Test::AtLeast => (VEC_FCMGE, FP_CMGE),
                Test::Greater => (VEC_FCMGT, FP_CMGT),
            };
            if scalar {
                this.asm.float_scalar(element, double, out, a, b);
            } else {
                this.asm.vec_op(vector, lane_shape(double).0, out, a, b);
            }
        };
        let relation = predicate & 0xf;
        let ordering = matches!(relation & 3, 1 | 2);
        let signaling = ordering != (predicate & OPPOSITE_SIGNALING != 0);
        // The test that raises the flags of a predicate that tests something else.
        let raising = if signaling {
            Test::AtLeast
        } else {
            Test::Equal
        };
        if relation & 3 == 3 {
            if a == b && !matches!(relation, FALSE | TRUE) {
                // cmpordps and cmpunordps of a register with itself, the usual isnan.
                test(self, raising, out, a, b);
            } else {
                test(self, raising, FLAGS_ONLY, a, b);
                match relation {
                    FALSE | TRUE => self.asm.vec_zero(out),
                    _ => self.ordered_elements(double, out, a, b),
                }
            }
            // Unordered (3) and true.
            if matches!(relation, 3 | TRUE) {
                self.asm.vec_unary(VEC_NOT, 0, out, out);
            }
            return;
        }
        if ordering {
            // (x > y or x >= y, with a on the left), then whether the predicate is its negation:
            // lt, le, nlt, nle, nge, ngt, ge, gt.
            let (kind, a_first, negated) = match relation {
                0x1 => (Test::Greater, false, false),
                0x2 => (Test::AtLeast, false, false),
                0x5 => (Test::Greater, false, true),
                0x6 => (Test::AtLeast, false, true),
                0x9 => (Test::AtLeast, true, true),
                0xa => (Test::Greater, true, true),
                0xd => (Test::AtLeast, true, false),
                _ => (Test::Greater, true, false),
            };
            let (mut left, mut right) = if a_first { (a, b) } else { (b, a) };
            if !signaling {
                test(self, Test::Equal, FLAGS_ONLY, a, b);
                // Zeros in place of an unordered pair raise nothing.
                self.ordered_elements(double, ORDERED, a, b);
                self.asm.vec_op(VEC_AND, 0, LEFT, left, ORDERED);
                self.asm.vec_op(VEC_AND, 0, RIGHT, right, ORDERED);
                (left, right) = (LEFT, RIGHT);
            }
            test(self, kind, out, left, right);
            if !signaling {
                self.asm.vec_op(VEC_AND, 0, out, out, ORDERED);
            }
            if negated {
                self.asm.vec_unary(VEC_NOT, 0, out, out);
            }
            return;
        }
        if signaling {
            test(self, Test::AtLeast, FLAGS_ONLY, a, b);
        }
        match relation {
            // Equal and ordered, not equal or unordered.
            0x0 => test(self, Test::Equal, out, a, b),
            0x4 => {
                test(self, Test::Equal, out, a, b);
                self.asm.vec_unary(VEC_NOT, 0, out, out);
            }
            // Equal or unordered (8), not equal and ordered (c).
            _ => {
                test(self, Test::Equal, RELATION, a, b);
                self.ordered_elements(double, ORDERED, a, b);
                self.asm.vec_op(VEC_BIC, 0, out, ORDERED, RELATION);
                if relation == 0x8 {
                    self.asm.vec_unary(VEC_NOT, 0, out, out);
                }
            }
        }
    }

    /// `out` = all ones in the elements where neither `a` nor `b` is a NaN, raising nothing.
    /// Clobbers v18..v20; `out` may be an operand.
    fn ordered_elements(&mut self, double: bool, out: u32, a: u32, b: u32) {
        const INFINITY: u32 = 20;
        let (_, integer_size, lane_bits) = lane_shape(double);
        let infinity = if double {
            DOUBLE_INFINITY_DOUBLED
        } else {
            SINGLE_INFINITY_DOUBLED as u64 * 0x1_0000_0001
        };
        let literal = self.asm.literal_pair(infinity, infinity);
        self.asm.ldr_q_literal(INFINITY, literal);
        // Shifting out the sign leaves the NaNs above infinity.
        for (shifted, operand) in [(18, a), (19, b)] {
            self.asm.vec_shl(shifted, operand, lane_bits, 1);
            self.asm
                .vec_op(VEC_CMHS, integer_size, shifted, INFINITY, shifted);
        }
        self.asm.vec_op(VEC_AND, 0, out, 18, 19);
    }

    /// The operands of `lane` of a masked compare into an opmask, zero in the elements the mask
    /// turns off (`begin_masked_write` came first): in v0 and v2, since the results so far and
    /// the memory operand are in `FOUR_RESULTS`.
    pub(super) fn mask_compare_operands(
        &mut self,
        element_log2: u32,
        lane: u32,
        (a, b): (u32, u32),
    ) -> (u32, u32) {
        self.select_masked_elements(SELECT, element_log2, lane);
        self.asm.vec_op(VEC_AND, 0, VECTOR_DST, a, SELECT);
        self.asm.vec_op(VEC_AND, 0, SELECT, b, SELECT);
        (VECTOR_DST, SELECT)
    }

    /// `Gen::scalar_float` with the host's floating point armed.
    pub(super) fn host_scalar_float(
        &mut self,
        insn: &Insn,
        form: ScalarFloatForm,
        next_rip: u64,
        insn_index: u32,
        rip: u64,
    ) {
        const RECORD_SIZE_BYTES: u64 = 8;
        let (slow, resume) = self.evex_entry(form.gate, insn_index, rip);
        self.arm_float();
        let memory = insn.md != MODRM_MOD_REGISTER;
        let double = form.double;
        let wide = form.integer_bytes == 8;
        let lane = |register: u8| vector_lane_offset(register, 0) as u32;
        let from_integer = form.op == ScalarFloatOp::FromInteger;
        if memory && from_integer {
            let host = self.vector_memory(insn, form.memory_bytes(), false, false, next_rip, slow);
            self.finish_host_address(host);
        } else if memory {
            let host = self.vector_memory(insn, form.memory_bytes(), false, false, next_rip, slow);
            self.read_vector(host, form.memory_bytes(), &[VECTOR_SRC]);
        }
        // A general register for cvtsi2ss/sd, else a vector one.
        let source = match (form.op, memory) {
            (ScalarFloatOp::FromInteger, false) => pinned_host(insn.rm & GENERAL_REGISTER_MASK),
            (ScalarFloatOp::FromInteger, true) => {
                if wide {
                    self.asm.ldr(VALUE, SCRATCH_B, 0);
                } else {
                    self.asm.ldr_w(VALUE, SCRATCH_B, 0);
                }
                VALUE
            }
            (_, false) => self.lane_source(lane(insn.rm)),
            (_, true) => VECTOR_SRC,
        };
        if memory && from_integer && self.ordered_memory {
            // An acquire (see `ordered_memory`).
            self.asm.dmb_ishld();
        }
        let mut live = None;
        match form.op {
            ScalarFloatOp::Compare { signaling } => {
                let first = self.lane_source(lane(insn.reg));
                if signaling {
                    self.asm.fcmpe_scalar(first, source, double);
                } else {
                    self.asm.fcmp_scalar(first, source, double);
                }
                self.asm.mrs_nzcv(VALUE);
                self.asm.str(VALUE, CPU, LAZY_DST_OFFSET);
                self.asm.mov_imm(
                    VALUE,
                    LazyFlagsOp::HostCompare as u64 | RECORD_SIZE_BYTES << LAZY_SIZE_SHIFT,
                );
                self.asm.strh(VALUE, CPU, LAZY_OP_OFFSET);
                live = Some(LiveFlags {
                    kind: FlagKind::HostCompare,
                });
                self.assumptions.float_compare = true;
            }
            ScalarFloatOp::ToInteger { truncate } => {
                // An integer the register cannot hold comes out of the first as the most
                // negative one, x86's "integer indefinite", with invalid raised; the second
                // is then exact.
                self.asm
                    .frint_to_width(RESULT, source, double, wide, truncate);
                self.define_gpr(insn.reg & GENERAL_REGISTER_MASK, |asm, rd| {
                    asm.float_to_signed(rd, RESULT, double, wide, true)
                });
            }
            ScalarFloatOp::FromInteger | ScalarFloatOp::Widen | ScalarFloatOp::Narrow => {
                // Element 0 is the result; the rest of the lane is vvvv's (legacy: the
                // destination's own).
                let rest = if form.legacy() { insn.reg } else { insn.vex_v };
                let vector = (form.op != ScalarFloatOp::FromInteger).then_some(source);
                let work = self.begin_element(rest, insn.reg, vector);
                match form.op {
                    ScalarFloatOp::FromInteger => self.asm.scvtf(work, source, double, wide),
                    ScalarFloatOp::Widen => self.asm.fcvt_scalar(work, source, true),
                    _ => self.asm.fcvt_scalar(work, source, false),
                }
                self.finish_element(work, insn.reg);
                if !form.legacy() {
                    self.zero_vector_lanes(insn.reg, 1);
                }
            }
        }
        self.asm.bind(resume);
        self.live = live;
    }

    /// `Gen::float_convert` with the host's floating point armed. Where the element width
    /// changes, a source lane feeds two result lanes or the other way around; the order of the
    /// loop keeps a destination that is also the source from being overwritten before its use.
    pub(super) fn host_float_convert(
        &mut self,
        insn: &Insn,
        form: ConvertForm,
        next_rip: u64,
        insn_index: u32,
        rip: u64,
    ) {
        const SINGLE_LANES: u32 = 0;
        const DOUBLE_LANES: u32 = 1;
        const DWORD_ELEMENTS: u32 = 2;
        let (slow, resume) = self.evex_entry(form.gate, insn_index, rip);
        self.arm_float();
        let memory = insn.md != MODRM_MOD_REGISTER;
        if memory {
            let aligned = form.legacy() && form.source_bytes == XMM_SIZE;
            let host = self.vector_memory(insn, form.source_bytes, aligned, false, next_rip, slow);
            self.read_vector(host, form.source_bytes, &MEMORY_LANES);
        }
        let source_lane = |this: &mut Self, lane: u32| {
            if memory {
                MEMORY_LANES[lane as usize]
            } else {
                this.lane_source(vector_lane_offset(insn.rm, lane) as u32)
            }
        };
        let result_lanes = form.destination_bytes.div_ceil(XMM_SIZE);
        let widens = matches!(form.op, ConvertOp::IntToDouble | ConvertOp::SingleToDouble);
        for step in 0..result_lanes {
            // Widening, lane n reads lane n / 2: from the top down no lane is written while a
            // later step still reads it. Narrowing, lane n reads 2n and 2n + 1.
            let lane = if widens {
                result_lanes - 1 - step
            } else {
                step
            };
            let destination = vector_lane_offset(insn.reg, lane) as u32;
            match form.op {
                ConvertOp::IntToSingle => {
                    let source = source_lane(self, lane);
                    let out = self.lane_destination(destination);
                    self.asm.vec_unary(VEC_SCVTF, SINGLE_LANES, out, source);
                }
                ConvertOp::SingleToInt { truncate } => {
                    let source = source_lane(self, lane);
                    let out = self.lane_destination(destination);
                    // As for the scalar conversion.
                    let round = if truncate { VEC_FRINT32Z } else { VEC_FRINT32X };
                    self.asm.vec_unary(round, SINGLE_LANES, out, source);
                    self.asm.vec_unary(VEC_FCVTZS, SINGLE_LANES, out, out);
                }
                ConvertOp::IntToDouble | ConvertOp::SingleToDouble => {
                    let upper = if lane % 2 == 1 { VEC_UPPER_HALF } else { 0 };
                    let source = source_lane(self, lane / 2);
                    let out = self.lane_destination(destination);
                    if form.op == ConvertOp::IntToDouble {
                        self.asm.vec_unary(VEC_SXTL_DWORDS | upper, 0, out, source);
                        self.asm.vec_unary(VEC_SCVTF, DOUBLE_LANES, out, out);
                    } else {
                        self.asm.vec_unary(VEC_FCVTL | upper, 0, out, source);
                    }
                }
                ConvertOp::DoubleToSingle | ConvertOp::DoubleToInt { .. } => {
                    // The first source lane into the low half (the high half zeroed), the
                    // second, if the source has one, into the high half.
                    for half in 0..2 {
                        let index = lane * 2 + half;
                        if index * XMM_SIZE >= form.source_bytes {
                            break;
                        }
                        let source = source_lane(self, index);
                        let upper = if half == 1 { VEC_UPPER_HALF } else { 0 };
                        if let ConvertOp::DoubleToInt { truncate } = form.op {
                            let round = if truncate { VEC_FRINT32Z } else { VEC_FRINT32X };
                            self.asm
                                .vec_unary(round, DOUBLE_LANES, VECTOR_TEMPORARY, source);
                            self.asm.vec_unary(
                                VEC_FCVTZS,
                                DOUBLE_LANES,
                                VECTOR_TEMPORARY,
                                VECTOR_TEMPORARY,
                            );
                            self.asm.vec_unary(
                                VEC_XTN | upper,
                                DWORD_ELEMENTS,
                                RESULT,
                                VECTOR_TEMPORARY,
                            );
                        } else {
                            self.asm.vec_unary(VEC_FCVTN | upper, 0, RESULT, source);
                        }
                    }
                    self.store_lane(RESULT, destination);
                }
            }
        }
        if !form.legacy() {
            self.zero_vector_lanes(insn.reg, result_lanes);
        }
        self.asm.bind(resume);
        self.live = None;
    }
}

/// The multiplicand, multiplier and addend of an FMA whose operands are `destination`, `second`
/// (vvvv) and `third` (ModRM.rm). The order of the factors matters: it decides which NaN wins.
fn fused_operands(order: FusedOrder, destination: u32, second: u32, third: u32) -> [u32; 3] {
    match order {
        FusedOrder::First => [destination, third, second],
        FusedOrder::Second => [second, destination, third],
        FusedOrder::Third => [second, third, destination],
    }
}
