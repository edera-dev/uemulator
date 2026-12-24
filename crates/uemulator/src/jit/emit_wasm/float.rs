//! The floating-point arithmetic of `vector::FloatForm` on wasm SIMD: sqrt, add, mul, sub, min,
//! div, max, the compares and the fused multiply-adds, packed and scalar.
//!
//! wasm's arithmetic gives the soft engine's bits inside the host-exact domain of
//! `docs/plans/31-host-fpu.md`: zero or normal operands and results that are normal and above the
//! smallest normal, or exact zeros, under the MXCSR of `MXCSR_HOST_EXACT`. Every lane is computed
//! into `VECTOR_RESULTS` and checked before any is written, in two stages. The first is a few
//! instructions that also refuse zeros, and passes nearly always; only what it refuses gets the
//! exact check, and only what that refuses the interpreter.
//!
//! The vector cache remembers which lanes are known to be ordinary (`OrdinaryLanes`), because a
//! result is an operand of the next instruction, and `Gen::mxcsr_exact` that MXCSR was checked.
//! The interpreter's path must keep both true: it leaves the block when its result is not
//! ordinary or MXCSR is not exact (`Gen::leave_unless_ordinary`).

use super::*;
use crate::jit::vector::FusedOrder;

/// Elements of a cached lane known to be neither denormal nor NaN, as bits. Element 0 alone
/// (`scalar`) follows from every element. (An infinite operand needs no check of its own: see
/// `Gen::push_quickly_accepted`.)
#[derive(Clone, Copy, Default, PartialEq, Eq, Debug)]
pub(super) struct OrdinaryLanes(u8);

impl OrdinaryLanes {
    fn of(double: bool, scalar: bool) -> OrdinaryLanes {
        const SCALAR_SINGLE: u8 = 1 << 0;
        const PACKED_SINGLE: u8 = 1 << 1;
        const SCALAR_DOUBLE: u8 = 1 << 2;
        const PACKED_DOUBLE: u8 = 1 << 3;
        OrdinaryLanes(match (double, scalar) {
            (false, true) => SCALAR_SINGLE,
            (false, false) => SCALAR_SINGLE | PACKED_SINGLE,
            (true, true) => SCALAR_DOUBLE,
            (true, false) => SCALAR_DOUBLE | PACKED_DOUBLE,
        })
    }

    fn holds(self, double: bool, scalar: bool) -> bool {
        self.meet(OrdinaryLanes::of(double, scalar)) == OrdinaryLanes::of(double, scalar)
    }

    pub fn meet(self, other: OrdinaryLanes) -> OrdinaryLanes {
        OrdinaryLanes(self.0 & other.0)
    }
}

/// Where an operand of a `FloatForm` comes from.
#[derive(Clone, Copy, PartialEq)]
enum Operand {
    Register(u8),
    /// The memory at `SLOT`, read once: another vCPU may change it between two reads.
    Memory,
    /// The element `load_broadcast` read.
    Broadcast,
}

/// How a fused multiply-add is computed (`probe_fused` in `wasm.rs`).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum FusedHost {
    /// relaxed_madd rounds once here. The specification lets an engine choose, but only once:
    /// every relaxed_madd of a run does what the probe's did.
    Relaxed,
    /// It rounds twice, or is not there.
    Emulated,
}

/// Memory operand lanes, for the exact check to read again.
const MEMORY_OPERANDS: u32 = VECTOR_EXTRA_FIRST;
/// The addend of an FMA, its sign applied.
const VECTOR_THIRD: u32 = MEMORY_OPERANDS + VECTOR_LANES;
/// Working locals of the emulated FMAs.
const WORK: u32 = VECTOR_THIRD + 1;
const _: () = assert!(WORK + 9 <= VECTOR_EXTRA_FIRST + VECTOR_EXTRA_LOCALS);

const LOW_QUADWORDS: [u8; 16] = [0, 1, 2, 3, 4, 5, 6, 7, 16, 17, 18, 19, 20, 21, 22, 23];
const HIGH_QUADWORD_DOWN: [u8; 16] = [8, 9, 10, 11, 12, 13, 14, 15, 8, 9, 10, 11, 12, 13, 14, 15];

/// `value` in both quadwords or all four dwords of a v128.
fn splat(double: bool, value: u64) -> u128 {
    if double {
        value as u128 * (1 | 1 << u64::BITS)
    } else {
        value as u128 * 0x0000_0001_0000_0001_0000_0001_0000_0001
    }
}

/// Bit patterns of the smallest normal number and of infinity.
fn normal_range(double: bool) -> (u64, u64) {
    if double {
        (DOUBLE_MIN_NORMAL_DOUBLED >> 1, DOUBLE_INFINITY_DOUBLED >> 1)
    } else {
        (
            (SINGLE_MIN_NORMAL_DOUBLED >> 1) as u64,
            (SINGLE_INFINITY_DOUBLED >> 1) as u64,
        )
    }
}

/// The bits of 2^exponent.
fn power_of_two(double: bool, exponent: i64) -> u64 {
    if double {
        ((DOUBLE_EXPONENT_BIAS as i64 + exponent) as u64) << DOUBLE_MANTISSA_BITS
    } else {
        ((SINGLE_EXPONENT_BIAS as i64 + exponent) as u64) << SINGLE_MANTISSA_BITS
    }
}

/// An addend at least this large makes a zero result of an FMA an exact cancellation: the exact
/// sum is a multiple of the last bit of the product, which is about as large, so were it not
/// zero it would be normal. Far below it, it could be an underflow.
const SINGLE_CANCELLATION_EXPONENT: i64 = -60;
const DOUBLE_CANCELLATION_EXPONENT: i64 = -800;
/// Operands of the emulated double FMA are zero or between 2^-400 and 2^400: then no error term
/// of `emulated_fused_double` underflows, no split overflows, and a zero result is exact.
const EMULATED_MIN_EXPONENT: i64 = -400;
const EMULATED_MAX_EXPONENT: i64 = 400;

/// Whether `form` is computed and first checked on the engine's scalar instructions, whose
/// constants and compares cost less than a vector's. There is no scalar fused multiply-add.
fn on_scalar_unit(form: &FloatForm) -> bool {
    form.scalar
        && matches!(
            form.op,
            FloatOp::Add
                | FloatOp::Subtract
                | FloatOp::Multiply
                | FloatOp::Divide
                | FloatOp::SquareRoot
        )
}

impl Gen<'_> {
    /// See the module's comment. min and max are an ordered compare and a bitselect, x86's "first
    /// < second ? first : second" (a NaN or two zeros give the second), never wasm's min/max,
    /// whose NaN and signed-zero rules differ. A scalar form checks element 0 alone; the rest
    /// of its lane is the first operand's (an FMA's: the destination's).
    pub(super) fn float_vector(
        &mut self,
        insn: &Insn,
        form: FloatForm,
        broadcast: bool,
        next: u64,
        index: usize,
        rip: u64,
    ) {
        let double = form.double;
        let rounds = form.op.rounds();
        let lanes = form.bytes / LANE_BYTES;
        self.vector_locals = true;
        self.extra_vector_locals = true;
        self.uses_vector_cache = true;
        // The blocks of `begin_access` for a register operand too: the checks go to its slow side.
        let mut has_slow_side = true;
        if insn.md == MODRM_MOD_REGISTER {
            self.begin_access(BLOCK_VOID);
            has_slow_side = self.vector_gate(Some(form.gate));
            if has_slow_side {
                self.require();
            }
        } else {
            // a broadcast reads one element, which EVEX never needs aligned
            let bytes = if broadcast {
                1 << form.element_log2()
            } else {
                form.memory_bytes()
            };
            let aligned = form.aligned_memory() && !broadcast;
            self.begin_vector_access(insn, bytes, aligned, false, Some(form.gate), next);
        }
        let slow = self.c.depth();
        self.load_broadcast(insn, broadcast, form.element_log2());
        let second = match (insn.md, broadcast) {
            (MODRM_MOD_REGISTER, _) => Operand::Register(insn.rm),
            (_, true) => Operand::Broadcast,
            _ => Operand::Memory,
        };
        let first = Operand::Register(form.first(insn));
        // (local, operand), in the roles x, y and z of an FMA
        let operands: Vec<(u32, Operand)> = match form.op {
            FloatOp::Fused { order, .. } => {
                let destination = Operand::Register(insn.reg);
                let [x, y, z] = match order {
                    FusedOrder::First => [destination, second, first],
                    FusedOrder::Second => [first, destination, second],
                    FusedOrder::Third => [first, second, destination],
                };
                vec![(VECTOR_FIRST, x), (VECTOR_SECOND, y), (VECTOR_THIRD, z)]
            }
            FloatOp::SquareRoot => vec![(VECTOR_SECOND, second)],
            _ => vec![(VECTOR_FIRST, first), (VECTOR_SECOND, second)],
        };

        let checks_mxcsr = rounds && !self.mxcsr_exact;
        let mut checked = false;
        let packed_lanes = if on_scalar_unit(&form) { 0 } else { lanes };
        for lane in 0..packed_lanes {
            for &(local, operand) in &operands {
                self.push_operand(operand, &form, lane, true);
                self.c.local_set(local);
            }
            self.apply_fused_signs(form.op, double);
            self.compute(form.op, double, false);
            let result = VECTOR_RESULTS + lane;
            self.c.local_set(result);
            let unknown: Vec<u32> = operands
                .iter()
                .filter(|(_, operand)| !self.known_ordinary(*operand, &form, lane))
                .map(|&(local, _)| local)
                .collect();
            if self.push_quickly_accepted(form.op, double, result, &unknown) {
                if checked {
                    self.c.simd(simd::V128_AND);
                }
                checked = true;
            }
        }
        if on_scalar_unit(&form) {
            self.compute_scalar(insn, &form, &operands);
            checked = true;
        }
        if checked {
            if on_scalar_unit(&form) {
                // the condition is there already
            } else if form.scalar {
                self.c.extract_lane(simd::I32X4_EXTRACT_LANE, 0);
            } else {
                self.c.simd(if double {
                    simd::I64X2_ALL_TRUE
                } else {
                    simd::I32X4_ALL_TRUE
                });
            }
            if checks_mxcsr {
                self.push_mxcsr_is(MXCSR_HOST_EXACT_BITS);
                self.c.op(op::I32_AND);
            }
            self.c.op(op::I32_EQZ).hint(false).begin_if(BLOCK_VOID);
            let arm = self.c.count_arm("exact float check");
            self.refuse_exactly(&form, &operands, lanes, slow);
            if checks_mxcsr {
                self.push_mxcsr_is(MXCSR_HOST_EXACT_BITS);
                self.c.op(op::I32_EQZ).begin_if(BLOCK_VOID);
                self.finish_exact_result(insn, &form, &operands, slow, index, next);
                self.end();
            }
            self.c.resume_count(arm);
            self.end();
        }

        let ordinary = match form.op {
            FloatOp::Compare(_) => OrdinaryLanes::default(),
            _ if insn.evex_mask != 0 => OrdinaryLanes::default(),
            _ => OrdinaryLanes::of(double, form.scalar),
        };
        self.commit_float(insn, &form);
        if ordinary != OrdinaryLanes::default() {
            for lane in 0..lanes {
                self.vector_cache
                    .set_ordinary(vector_lane_offset(insn.reg, lane) as u32, ordinary);
            }
        }
        self.slow_side();
        if has_slow_side || checked {
            self.helper_in_branch(index, rip);
            let checked_lanes = if ordinary != OrdinaryLanes::default() {
                lanes
            } else {
                0
            };
            self.leave_unless_ordinary(insn.reg, &form, checked_lanes, checks_mxcsr, index, next);
        }
        self.mxcsr_exact |= rounds;
        self.end();
    }

    /// An `on_scalar_unit` form: the destination's new lane into `VECTOR_RESULTS`, and pushes an
    /// i32 that is 1 when the first check accepts it, as `push_quickly_accepted` does (the lowest
    /// binade of normal results it leaves to the second, for cheaper constants).
    fn compute_scalar(&mut self, insn: &Insn, form: &FloatForm, operands: &[(u32, Operand)]) {
        let double = form.double;
        let (extract, replace) = if double {
            (simd::F64X2_EXTRACT_LANE, simd::F64X2_REPLACE_LANE)
        } else {
            (simd::F32X4_EXTRACT_LANE, simd::F32X4_REPLACE_LANE)
        };
        for &(local, operand) in operands {
            self.push_operand(operand, form, 0, true);
            self.c.local_set(local);
        }
        self.push_register_lane(form.first(insn), 0);
        for &(local, _) in operands {
            self.c.local_get(local).extract_lane(extract, 0);
        }
        self.c
            .op(match (form.op, double) {
                (FloatOp::Add, false) => op::F32_ADD,
                (FloatOp::Add, true) => op::F64_ADD,
                (FloatOp::Subtract, false) => op::F32_SUB,
                (FloatOp::Subtract, true) => op::F64_SUB,
                (FloatOp::Multiply, false) => op::F32_MUL,
                (FloatOp::Multiply, true) => op::F64_MUL,
                (FloatOp::Divide, false) => op::F32_DIV,
                (FloatOp::Divide, true) => op::F64_DIV,
                (_, false) => op::F32_SQRT,
                (_, true) => op::F64_SQRT,
            })
            .extract_lane(replace, 0)
            .local_set(VECTOR_RESULTS);
        // Doubled bit patterns, without the sign: 2 <= exponent field < all ones.
        let binade = |exponent: u64| {
            if double {
                (exponent << (DOUBLE_MANTISSA_BITS + 1)) as i64
            } else {
                (exponent << (SINGLE_MANTISSA_BITS + 1)) as i64
            }
        };
        let special = if double {
            2 * DOUBLE_EXPONENT_BIAS + 1
        } else {
            2 * SINGLE_EXPONENT_BIAS + 1
        };
        self.push_doubled_element(VECTOR_RESULTS, double);
        self.push_scalar_constant(binade(2), double);
        self.c.op(if double { op::I64_SUB } else { op::I32_SUB });
        self.push_scalar_constant(binade(special - 2), double);
        self.c.op(if double { op::I64_LT_U } else { op::I32_LT_U });
        for &(local, operand) in operands {
            if !self.known_ordinary(operand, form, 0) {
                self.push_doubled_element(local, double);
                self.push_scalar_constant(binade(1), double);
                self.c
                    .op(if double { op::I64_GE_U } else { op::I32_GE_U })
                    .op(op::I32_AND);
            }
        }
    }

    /// Pushes the bits of element 0 of `local` shifted left by one, an i64 or i32.
    fn push_doubled_element(&mut self, local: u32, double: bool) {
        self.c.local_get(local);
        if double {
            self.c
                .extract_lane(simd::I64X2_EXTRACT_LANE, 0)
                .i64_const(1)
                .op(op::I64_SHL);
        } else {
            self.c
                .extract_lane(simd::I32X4_EXTRACT_LANE, 0)
                .i32_const(1)
                .op(op::I32_SHL);
        }
    }

    fn push_scalar_constant(&mut self, value: i64, double: bool) {
        if double {
            self.c.i64_const(value);
        } else {
            self.c.i32_const(value as i32);
        }
    }

    /// Writes `VECTOR_RESULTS` to the destination of `form`.
    fn commit_float(&mut self, insn: &Insn, form: &FloatForm) {
        let merged = match form.op {
            FloatOp::Fused { .. } => insn.reg,
            _ => form.first(insn),
        };
        if form.scalar && !on_scalar_unit(form) {
            // element 0 of the result, the rest of the operand the form merges into
            let element = 1u8 << form.element_log2();
            self.c.local_get(VECTOR_RESULTS);
            self.push_register_lane(merged, 0);
            self.c
                .shuffle(core::array::from_fn(|byte| {
                    let byte = byte as u8;
                    if byte < element {
                        byte
                    } else {
                        LANE_BYTES as u8 + byte
                    }
                }))
                .local_set(VECTOR_RESULTS);
        }
        let lanes = form.bytes / LANE_BYTES;
        self.commit_results(insn, form.element_log2(), lanes, form.legacy());
    }

    /// For an MXCSR other than `MXCSR_HOST_EXACT`, usually because nothing inexact has set the
    /// precision flag yet, as in a guest that computes with whole numbers (awk, JavaScript):
    /// an exact result raises nothing under any mask, so finishes the instruction if every
    /// element is exact, else branches to `slow`. It then leaves the block, whose rest takes MXCSR
    /// as checked. `refuse_exactly` has accepted the domain.
    fn finish_exact_result(
        &mut self,
        insn: &Insn,
        form: &FloatForm,
        operands: &[(u32, Operand)],
        slow: u32,
        index: usize,
        next: u64,
    ) {
        let branch_to_slow = self.c.depth() - slow;
        let residual = self.addrs.fused == FusedHost::Relaxed;
        let provable = match form.op {
            FloatOp::Add | FloatOp::Subtract => true,
            FloatOp::Multiply | FloatOp::Divide | FloatOp::SquareRoot => residual,
            _ => false,
        };
        if !provable || form.bytes != LANE_BYTES {
            self.c.br(branch_to_slow);
            return;
        }
        // Rounding decides the sign of a zero difference, which is exact.
        self.push_mxcsr_is(MXCSR_ROUNDING_CONTROL);
        self.c.op(op::I32_EQZ).br_if(branch_to_slow);
        for &(local, operand) in operands {
            self.push_operand(operand, form, 0, false);
            self.c.local_set(local);
        }
        self.push_inexact(form);
        self.push_any(form);
        self.c.br_if(branch_to_slow);
        let cache = self.vector_cache;
        self.commit_float(insn, form);
        self.vector_cache = cache;
        // Not `flush_flags`: the main path still lacks the record.
        self.materialize_flags();
        self.store_rip(next);
        self.chain_exit(index as u32 + 1);
    }

    /// Pushes a mask of the elements of `VECTOR_RESULTS` that are not the exact sum, difference,
    /// product, quotient or root of the operands in `VECTOR_FIRST` and `VECTOR_SECOND`, or may
    /// not be: a rounding error that could underflow counts as one.
    fn push_inexact(&mut self, form: &FloatForm) {
        const PART: u32 = WORK;
        /// The error of a product (of a quotient and the divisor, of a root and itself) of at
        /// least 2^exponent is a multiple of the smallest denormal.
        const SINGLE_ERROR_EXPONENT: i64 = -100;
        const DOUBLE_ERROR_EXPONENT: i64 = -960;
        let double = form.double;
        let result = VECTOR_RESULTS;
        let pick = |single, double_op| if double { double_op } else { single };
        let not_equal = pick(simd::F32X4_NE, simd::F64X2_NE);
        if matches!(form.op, FloatOp::Add | FloatOp::Subtract) {
            if form.op == FloatOp::Subtract {
                self.c
                    .local_get(VECTOR_SECOND)
                    .simd(pick(simd::F32X4_NEG, simd::F64X2_NEG))
                    .local_set(VECTOR_SECOND);
            }
            self.push_sum_error_of(double, VECTOR_FIRST, VECTOR_SECOND, result, PART);
            self.c.v128_const(0).simd(not_equal);
            return;
        }
        // factor * other against the number it should be
        let (factor, other, exact) = match form.op {
            FloatOp::Multiply => (VECTOR_FIRST, VECTOR_SECOND, result),
            FloatOp::Divide => (result, VECTOR_SECOND, VECTOR_FIRST),
            _ => (result, result, VECTOR_SECOND),
        };
        self.c
            .local_get(factor)
            .local_get(other)
            .local_get(exact)
            .simd(pick(simd::F32X4_RELAXED_NMADD, simd::F64X2_RELAXED_NMADD))
            .v128_const(0)
            .simd(not_equal);
        let bound = if double {
            DOUBLE_ERROR_EXPONENT
        } else {
            SINGLE_ERROR_EXPONENT
        };
        self.push_magnitude(exact, double);
        self.c
            .v128_const(splat(double, power_of_two(double, bound)))
            .simd(pick(simd::I32X4_LT_S, simd::I64X2_LT_S))
            .local_get(exact)
            .v128_const(0)
            .simd(not_equal)
            .simd(simd::V128_AND)
            .simd(simd::V128_OR);
    }

    /// Pushes lane `lane` of `operand`. With `keep`, a register goes through the vector cache and
    /// memory is read and kept; without, on a path that is only sometimes taken, nothing the
    /// translation remembers may change, and memory is what was kept.
    fn push_operand(&mut self, operand: Operand, form: &FloatForm, lane: u32, keep: bool) {
        match operand {
            Operand::Register(register) if keep => self.push_register_lane(register, lane),
            Operand::Register(register) => {
                let offset = vector_lane_offset(register, lane) as u32;
                match self.vector_cache.slot_of(offset) {
                    Some(slot) => self.c.local_get(VECTOR_CACHE_FIRST + slot as u32),
                    None => self.c.local_get(CPU).simd_mem(simd::V128_LOAD, offset),
                };
            }
            Operand::Broadcast => {
                self.c.local_get(VECTOR_MEMORY);
            }
            Operand::Memory if keep => {
                let load = match (form.scalar, form.double) {
                    (false, _) => simd::V128_LOAD,
                    (true, false) => simd::V128_LOAD32_ZERO,
                    (true, true) => simd::V128_LOAD64_ZERO,
                };
                self.c
                    .local_get(SLOT)
                    .simd_mem(load, lane * LANE_BYTES)
                    .local_tee(MEMORY_OPERANDS + lane);
            }
            Operand::Memory => {
                self.c.local_get(MEMORY_OPERANDS + lane);
            }
        }
    }

    fn known_ordinary(&self, operand: Operand, form: &FloatForm, lane: u32) -> bool {
        match operand {
            Operand::Register(register) => self
                .vector_cache
                .ordinary(vector_lane_offset(register, lane) as u32)
                .holds(form.double, form.scalar),
            _ => false,
        }
    }

    /// Whether element 0 of `register` is known to be ordinary (`OrdinaryLanes`).
    pub(super) fn element_is_ordinary(&self, register: u8, double: bool) -> bool {
        self.vector_cache
            .ordinary(vector_lane_offset(register, 0) as u32)
            .holds(double, true)
    }

    /// Records that, on every path here, just after the lane was stored.
    pub(super) fn set_element_ordinary(&mut self, register: u8, double: bool) {
        self.vector_cache.set_ordinary(
            vector_lane_offset(register, 0) as u32,
            OrdinaryLanes::of(double, true),
        );
    }

    /// Negates the addend of an fmsub in place, and the first factor of an fnmadd where the
    /// product cannot be subtracted instead.
    fn apply_fused_signs(&mut self, operation: FloatOp, double: bool) {
        let FloatOp::Fused {
            negate_product,
            negate_addend,
            ..
        } = operation
        else {
            return;
        };
        let negate = if double {
            simd::F64X2_NEG
        } else {
            simd::F32X4_NEG
        };
        let emulated = self.addrs.fused == FusedHost::Emulated;
        for (local, negated) in [
            (VECTOR_FIRST, negate_product && emulated),
            (VECTOR_THIRD, negate_addend),
        ] {
            if negated {
                self.c.local_get(local).simd(negate).local_set(local);
            }
        }
    }

    /// Pushes the result of `operation` on `VECTOR_FIRST`, `VECTOR_SECOND` and `VECTOR_THIRD`.
    /// `exactly` matters to the emulated single FMA alone (`emulated_fused_single`).
    fn compute(&mut self, operation: FloatOp, double: bool, exactly: bool) {
        let arithmetic = |single, double_op| if double { double_op } else { single };
        match operation {
            FloatOp::SquareRoot => {
                self.c
                    .local_get(VECTOR_SECOND)
                    .simd(arithmetic(simd::F32X4_SQRT, simd::F64X2_SQRT));
            }
            FloatOp::Minimum | FloatOp::Maximum => {
                let compare = if operation == FloatOp::Minimum {
                    arithmetic(simd::F32X4_LT, simd::F64X2_LT)
                } else {
                    arithmetic(simd::F32X4_GT, simd::F64X2_GT)
                };
                self.c
                    .local_get(VECTOR_FIRST)
                    .local_get(VECTOR_SECOND)
                    .local_get(VECTOR_FIRST)
                    .local_get(VECTOR_SECOND)
                    .simd(compare)
                    .simd(simd::V128_BITSELECT);
            }
            // NaN operands are refused, so the ordered compares are x86's predicates
            FloatOp::Compare(relation) => self.float_compare(relation, double),
            FloatOp::Fused { negate_product, .. } => {
                match (self.addrs.fused, double) {
                    (FusedHost::Relaxed, _) => {
                        self.c
                            .local_get(VECTOR_FIRST)
                            .local_get(VECTOR_SECOND)
                            .local_get(VECTOR_THIRD)
                            .simd(if negate_product {
                                arithmetic(simd::F32X4_RELAXED_NMADD, simd::F64X2_RELAXED_NMADD)
                            } else {
                                arithmetic(simd::F32X4_RELAXED_MADD, simd::F64X2_RELAXED_MADD)
                            });
                    }
                    (FusedHost::Emulated, false) => self.emulated_fused_single(exactly),
                    (FusedHost::Emulated, true) => self.emulated_fused_double(),
                };
            }
            FloatOp::Add | FloatOp::Subtract | FloatOp::Multiply | FloatOp::Divide => {
                let opcode = match operation {
                    FloatOp::Add => arithmetic(simd::F32X4_ADD, simd::F64X2_ADD),
                    FloatOp::Subtract => arithmetic(simd::F32X4_SUB, simd::F64X2_SUB),
                    FloatOp::Multiply => arithmetic(simd::F32X4_MUL, simd::F64X2_MUL),
                    _ => arithmetic(simd::F32X4_DIV, simd::F64X2_DIV),
                };
                self.c
                    .local_get(VECTOR_FIRST)
                    .local_get(VECTOR_SECOND)
                    .simd(opcode);
            }
        }
    }

    /// Pushes a mask that is all ones in the elements the first check accepts: `unknown` (the
    /// operands not known to be ordinary) and the result normal, by their bits without the sign,
    /// which order like integers. A NaN or infinite operand of a rounding operation is accepted
    /// here only where it also makes the result one, or a zero, which the result's own bounds
    /// refuse. Pushes nothing and returns false when nothing needs a check.
    fn push_quickly_accepted(
        &mut self,
        operation: FloatOp,
        double: bool,
        result: u32,
        unknown: &[u32],
    ) -> bool {
        let rounds = operation.rounds();
        let (min_normal, infinity) = normal_range(double);
        let greater = if double {
            simd::I64X2_GT_S
        } else {
            simd::I32X4_GT_S
        };
        let less = if double {
            simd::I64X2_LT_S
        } else {
            simd::I32X4_LT_S
        };
        let emulated_double = double
            && matches!(operation, FloatOp::Fused { .. })
            && self.addrs.fused == FusedHost::Emulated;
        let (at_least, at_most, below, above) = if emulated_double {
            // the bounds are the operands' own; the result needs none
            let bounds = [
                power_of_two(double, EMULATED_MIN_EXPONENT),
                power_of_two(double, EMULATED_MAX_EXPONENT),
            ];
            let operands = vec![VECTOR_FIRST, VECTOR_SECOND, VECTOR_THIRD];
            (operands.clone(), operands, bounds[0], bounds[1])
        } else if rounds {
            let mut lower = unknown.to_vec();
            lower.push(result);
            (lower, vec![result], min_normal, infinity)
        } else {
            // no result to give a NaN away, and the smallest normal is fine
            (
                unknown.to_vec(),
                unknown.to_vec(),
                min_normal - 1,
                infinity + 1,
            )
        };
        if at_least.is_empty() {
            return false;
        }
        self.push_smallest_magnitude(&at_least, double);
        self.c.v128_const(splat(double, below)).simd(greater);
        for local in at_most {
            self.push_magnitude(local, double);
            self.c
                .v128_const(splat(double, above))
                .simd(less)
                .simd(simd::V128_AND);
        }
        if matches!(operation, FloatOp::Fused { .. })
            && !double
            && self.addrs.fused == FusedHost::Emulated
        {
            // `emulated_fused_single` left the elements it may have rounded twice
            self.c.local_get(WORK).simd(simd::V128_ANDNOT);
        }
        true
    }

    fn push_magnitude(&mut self, local: u32, double: bool) {
        self.c.local_get(local).simd(if double {
            simd::F64X2_ABS
        } else {
            simd::F32X4_ABS
        });
    }

    /// Pushes the smallest magnitude of `locals`, element by element: as integers for singles, and
    /// with pmin for doubles, which wasm has no integer minimum for. There a NaN can hide a
    /// denormal, but the upper bounds refuse a NaN.
    fn push_smallest_magnitude(&mut self, locals: &[u32], double: bool) {
        for (position, &local) in locals.iter().enumerate() {
            self.push_magnitude(local, double);
            if position > 0 {
                self.c.simd(if double {
                    simd::F64X2_PMIN
                } else {
                    simd::I32X4_MIN_S
                });
            }
        }
    }

    /// The second check, on every lane, of what the first refused: branches to `slow` unless every
    /// element is right after all, because of an exact zero.
    fn refuse_exactly(
        &mut self,
        form: &FloatForm,
        operands: &[(u32, Operand)],
        lanes: u32,
        slow: u32,
    ) {
        let double = form.double;
        let rounds = form.op.rounds();
        let fused = matches!(form.op, FloatOp::Fused { .. });
        let emulated = fused && self.addrs.fused == FusedHost::Emulated;
        self.c.v128_const(0).local_set(VECTOR_REFUSED);
        for lane in 0..lanes {
            for &(local, operand) in operands {
                self.push_operand(operand, form, lane, false);
                self.c.local_set(local);
            }
            let result = VECTOR_RESULTS + lane;
            if emulated && double {
                for local in [VECTOR_FIRST, VECTOR_SECOND, VECTOR_THIRD] {
                    self.refuse_outside_emulated_band(local);
                }
                // the split makes the sign of a zero product wrong
                self.apply_fused_signs(form.op, double);
                self.c
                    .local_get(VECTOR_FIRST)
                    .local_get(VECTOR_SECOND)
                    .simd(simd::F64X2_MUL)
                    .local_get(VECTOR_THIRD)
                    .simd(simd::F64X2_ADD)
                    .local_get(result)
                    .local_get(VECTOR_FIRST)
                    .v128_const(0)
                    .simd(simd::F64X2_EQ)
                    .local_get(VECTOR_SECOND)
                    .v128_const(0)
                    .simd(simd::F64X2_EQ)
                    .simd(simd::V128_OR)
                    .simd(simd::V128_BITSELECT)
                    .local_set(result);
                continue;
            }
            if emulated {
                self.apply_fused_signs(form.op, double);
                self.compute(form.op, double, true);
                self.c.local_set(result);
            }
            for &(local, _) in operands {
                self.refuse_outside_domain(local, double, rounds);
            }
            match form.op {
                FloatOp::Add | FloatOp::Subtract | FloatOp::SquareRoot => {
                    self.refuse_result_outside_domain(result, double, &[result]);
                }
                FloatOp::Multiply => {
                    self.refuse_result_outside_domain(
                        result,
                        double,
                        &[VECTOR_FIRST, VECTOR_SECOND],
                    );
                }
                FloatOp::Divide => {
                    self.refuse_result_outside_domain(result, double, &[VECTOR_FIRST]);
                }
                FloatOp::Fused { .. } => {
                    // `VECTOR_THIRD` becomes zero where a zero result is exact
                    self.mark_exact_fused_zeros(double);
                    self.refuse_result_outside_domain(result, double, &[VECTOR_THIRD]);
                }
                FloatOp::Minimum | FloatOp::Maximum | FloatOp::Compare(_) => {}
            }
        }
        self.c.local_get(VECTOR_REFUSED);
        self.push_any(form);
        let label = self.c.depth() - slow;
        self.c.br_if(label);
    }

    /// Turns the mask on the stack into an i32 that is not zero when any element of `form` is set,
    /// for a scalar one element 0.
    fn push_any(&mut self, form: &FloatForm) {
        if form.scalar {
            self.c.extract_lane(simd::I32X4_EXTRACT_LANE, 0);
        } else {
            self.c.simd(simd::V128_ANY_TRUE);
        }
    }

    /// ORs into `VECTOR_REFUSED` the doubles of `local` that are neither zero nor between the
    /// bounds of the emulated FMA.
    fn refuse_outside_emulated_band(&mut self, local: u32) {
        let (low, high) = (
            power_of_two(true, EMULATED_MIN_EXPONENT),
            power_of_two(true, EMULATED_MAX_EXPONENT),
        );
        self.c.local_get(VECTOR_REFUSED);
        self.push_magnitude(local, true);
        self.c.v128_const(splat(true, high)).simd(simd::I64X2_GT_S);
        self.push_magnitude(local, true);
        self.c.v128_const(splat(true, low)).simd(simd::I64X2_LT_S);
        self.push_magnitude(local, true);
        self.c
            .v128_const(0)
            .simd(simd::I64X2_NE)
            .simd(simd::V128_AND)
            .simd(simd::V128_OR)
            .simd(simd::V128_OR)
            .local_set(VECTOR_REFUSED);
    }

    /// Makes `VECTOR_THIRD`, an FMA's addend, zero exactly where a zero result is an exact one:
    /// where the product and the addend are both zero, and where the addend is large enough that
    /// only a cancellation can give zero (`SINGLE_CANCELLATION_EXPONENT`).
    fn mark_exact_fused_zeros(&mut self, double: bool) {
        let (equal, less) = if double {
            (simd::I64X2_EQ, simd::I64X2_LT_S)
        } else {
            (simd::I32X4_EQ, simd::I32X4_LT_S)
        };
        let bound = if double {
            DOUBLE_CANCELLATION_EXPONENT
        } else {
            SINGLE_CANCELLATION_EXPONENT
        };
        // not exact: |z| < bound and not (z == 0 and (x == 0 or y == 0))
        self.push_magnitude(VECTOR_THIRD, double);
        self.c
            .v128_const(splat(double, power_of_two(double, bound)))
            .simd(less);
        for local in [VECTOR_FIRST, VECTOR_SECOND] {
            self.push_magnitude(local, double);
            self.c.v128_const(0).simd(equal);
        }
        self.c.simd(simd::V128_OR);
        self.push_magnitude(VECTOR_THIRD, double);
        self.c
            .v128_const(0)
            .simd(equal)
            .simd(simd::V128_AND)
            .simd(simd::V128_ANDNOT)
            .local_set(VECTOR_THIRD);
    }

    /// `first op second` into `result`, all locals.
    fn work(&mut self, opcode: u32, first: u32, second: u32, result: u32) {
        self.c
            .local_get(first)
            .local_get(second)
            .simd(opcode)
            .local_set(result);
    }

    /// Pushes the rounding error of `sum = first + second` (doubles): Knuth's TwoSum. Clobbers
    /// `part`.
    fn push_sum_error(&mut self, first: u32, second: u32, sum: u32, part: u32) {
        self.push_sum_error_of(true, first, second, sum, part);
    }

    /// `push_sum_error`, for singles unless `double`.
    fn push_sum_error_of(&mut self, double: bool, first: u32, second: u32, sum: u32, part: u32) {
        let (add, subtract) = if double {
            (simd::F64X2_ADD, simd::F64X2_SUB)
        } else {
            (simd::F32X4_ADD, simd::F32X4_SUB)
        };
        self.work(subtract, sum, first, part);
        self.c
            .local_get(first)
            .local_get(sum)
            .local_get(part)
            .simd(subtract)
            .simd(subtract)
            .local_get(second)
            .local_get(part)
            .simd(subtract)
            .simd(add);
    }

    /// Pushes `sum`, the rounded sum of two doubles whose error is `error`, rounded to odd
    /// instead: where the error is not zero and the sum is even, one ulp toward the error.
    fn push_rounded_to_odd(&mut self, sum: u32, error: u32) {
        const SIGN: i32 = 63;
        let one = splat(true, 1);
        // +1 where the signs agree (away from zero), else -1
        self.c
            .local_get(sum)
            .local_get(sum)
            .local_get(error)
            .simd(simd::V128_XOR)
            .i32_const(SIGN)
            .simd(simd::I64X2_SHR_S)
            .v128_const(one)
            .simd(simd::V128_OR);
        self.c
            .local_get(error)
            .v128_const(0)
            .simd(simd::F64X2_NE)
            .simd(simd::V128_AND);
        self.c
            .local_get(sum)
            .v128_const(one)
            .simd(simd::V128_AND)
            .v128_const(one)
            .simd(simd::I64X2_NE)
            .simd(simd::V128_AND)
            .simd(simd::I64X2_ADD);
    }

    /// Pushes `VECTOR_FIRST * VECTOR_SECOND + VECTOR_THIRD` in singles, rounded once: the product
    /// is exact in doubles, and the sum rounded to a double and then to a single is wrong only
    /// where the double fell halfway between two singles without being the exact sum. Without
    /// `exactly` `WORK` is left a mask of those elements; with it the sum is rounded to odd first,
    /// which is right everywhere (`cpu::sse::host::fused_single`).
    fn emulated_fused_single(&mut self, exactly: bool) {
        const SUM: u32 = WORK + 1;
        const PRODUCT: u32 = WORK + 2;
        const ADDEND: u32 = WORK + 3;
        const PART: u32 = WORK + 4;
        /// The bits of a double's significand a single has not, and the value of a tie.
        const DROPPED: u64 = (1 << (DOUBLE_MANTISSA_BITS - SINGLE_MANTISSA_BITS)) - 1;
        const HALFWAY: u64 = 1 << (DOUBLE_MANTISSA_BITS - SINGLE_MANTISSA_BITS - 1);
        for high in [false, true] {
            let widen = |generator: &mut Self, local: u32| {
                generator.c.local_get(local);
                if high {
                    generator.c.local_get(local).shuffle(HIGH_QUADWORD_DOWN);
                }
                generator.c.simd(simd::F64X2_PROMOTE_LOW_F32X4);
            };
            widen(self, VECTOR_FIRST);
            widen(self, VECTOR_SECOND);
            self.c.simd(simd::F64X2_MUL).local_set(PRODUCT);
            widen(self, VECTOR_THIRD);
            self.c.local_set(ADDEND);
            self.work(simd::F64X2_ADD, PRODUCT, ADDEND, SUM);
            if exactly {
                self.push_sum_error(PRODUCT, ADDEND, SUM, PART);
                self.c.local_set(PART);
                self.push_rounded_to_odd(SUM, PART);
                self.c.simd(simd::F32X4_DEMOTE_F64X2_ZERO);
            } else {
                self.c
                    .local_get(SUM)
                    .v128_const(splat(true, DROPPED))
                    .simd(simd::V128_AND)
                    .v128_const(splat(true, HALFWAY))
                    .simd(simd::I64X2_EQ)
                    .local_set(if high { ADDEND } else { PART });
                self.c.local_get(SUM).simd(simd::F32X4_DEMOTE_F64X2_ZERO);
            }
        }
        self.c.shuffle(LOW_QUADWORDS);
        if !exactly {
            // the even dwords of both, which are the elements' own places
            self.c
                .local_get(PART)
                .local_get(ADDEND)
                .shuffle([0, 1, 2, 3, 8, 9, 10, 11, 16, 17, 18, 19, 24, 25, 26, 27])
                .local_set(WORK);
        }
    }

    /// Pushes `VECTOR_FIRST * VECTOR_SECOND + VECTOR_THIRD` in doubles, rounded once, for operands
    /// inside `EMULATED_MIN_EXPONENT`: `cpu::sse::host::emulated_fused_double`, which says why.
    fn emulated_fused_double(&mut self) {
        const SPLITTER: u32 = WORK;
        const FIRST_HIGH: u32 = WORK + 1;
        const FIRST_LOW: u32 = WORK + 2;
        const SECOND_HIGH: u32 = WORK + 3;
        const SECOND_LOW: u32 = WORK + 4;
        const PRODUCT: u32 = WORK + 5;
        const ERROR: u32 = WORK + 6;
        const LOW: u32 = WORK + 7;
        const PART: u32 = WORK + 8;
        let splitter = splat(true, (((1u64 << 27) + 1) as f64).to_bits());
        self.c.v128_const(splitter).local_set(SPLITTER);
        for (value, high, low) in [
            (VECTOR_FIRST, FIRST_HIGH, FIRST_LOW),
            (VECTOR_SECOND, SECOND_HIGH, SECOND_LOW),
        ] {
            self.work(simd::F64X2_MUL, SPLITTER, value, PART);
            self.c
                .local_get(PART)
                .local_get(PART)
                .local_get(value)
                .simd(simd::F64X2_SUB)
                .simd(simd::F64X2_SUB)
                .local_set(high);
            self.work(simd::F64X2_SUB, value, high, low);
        }
        self.work(simd::F64X2_MUL, VECTOR_FIRST, VECTOR_SECOND, PRODUCT);
        self.c
            .local_get(FIRST_LOW)
            .local_get(SECOND_LOW)
            .simd(simd::F64X2_MUL)
            .local_get(PRODUCT);
        for (first, second) in [
            (FIRST_HIGH, SECOND_HIGH),
            (FIRST_LOW, SECOND_HIGH),
            (FIRST_HIGH, SECOND_LOW),
        ] {
            self.c
                .local_get(first)
                .local_get(second)
                .simd(simd::F64X2_MUL)
                .simd(simd::F64X2_SUB);
        }
        self.c.simd(simd::F64X2_SUB).local_set(ERROR);
        // the split halves are done with
        const HIGH: u32 = FIRST_HIGH;
        const LOW_ERROR: u32 = FIRST_LOW;
        const HIGH_ERROR: u32 = SECOND_HIGH;
        const REST: u32 = SECOND_LOW;
        self.work(simd::F64X2_ADD, VECTOR_THIRD, ERROR, LOW);
        self.push_sum_error(VECTOR_THIRD, ERROR, LOW, PART);
        self.c.local_set(LOW_ERROR);
        self.work(simd::F64X2_ADD, PRODUCT, LOW, HIGH);
        self.push_sum_error(PRODUCT, LOW, HIGH, PART);
        self.c.local_set(HIGH_ERROR);
        self.work(simd::F64X2_ADD, LOW_ERROR, HIGH_ERROR, REST);
        self.push_sum_error(LOW_ERROR, HIGH_ERROR, REST, PART);
        self.c.local_set(PART);
        self.c.local_get(HIGH);
        self.push_rounded_to_odd(REST, PART);
        self.c.simd(simd::F64X2_ADD);
    }

    /// After the interpreter ran a float instruction on its slow path: leaves the block unless
    /// what the fast path would have established holds here too, for the block goes on without
    /// checking it again: `lanes` lanes of `register` ordinary, and with `checks_mxcsr` MXCSR as
    /// in `mxcsr_exact`. Only right after `helper_in_branch`, which has put the flags in `Cpu`,
    /// where `chain_exit` needs them; float arithmetic leaves them alone.
    fn leave_unless_ordinary(
        &mut self,
        register: u8,
        form: &FloatForm,
        lanes: u32,
        checks_mxcsr: bool,
        index: usize,
        next: u64,
    ) {
        if lanes == 0 && !checks_mxcsr {
            return;
        }
        let double = form.double;
        let (min_normal, infinity) = normal_range(double);
        let (greater, less, not_equal) = if double {
            (simd::I64X2_GT_S, simd::I64X2_LT_S, simd::I64X2_NE)
        } else {
            (simd::I32X4_GT_S, simd::I32X4_LT_S, simd::I32X4_NE)
        };
        for lane in 0..lanes {
            self.push_operand(Operand::Register(register), form, lane, false);
            self.c.local_set(VECTOR_SECOND);
            self.push_magnitude(VECTOR_SECOND, double);
            self.c.v128_const(splat(double, infinity)).simd(greater);
            self.push_magnitude(VECTOR_SECOND, double);
            self.c.v128_const(splat(double, min_normal)).simd(less);
            self.push_magnitude(VECTOR_SECOND, double);
            self.c
                .v128_const(0)
                .simd(not_equal)
                .simd(simd::V128_AND)
                .simd(simd::V128_OR);
            if lane > 0 {
                self.c.simd(simd::V128_OR);
            }
        }
        if lanes > 0 {
            self.push_any(form);
        }
        if checks_mxcsr {
            self.push_mxcsr_is(MXCSR_HOST_EXACT_BITS);
            self.c.op(op::I32_EQZ);
            if lanes > 0 {
                self.c.op(op::I32_OR);
            }
        }
        self.c.hint(false).begin_if(BLOCK_VOID);
        // `helper_exec` leaves `Cpu::rip` at the instruction for some forms
        self.store_rip(next);
        self.chain_exit(index as u32 + 1);
        self.end();
    }
}
