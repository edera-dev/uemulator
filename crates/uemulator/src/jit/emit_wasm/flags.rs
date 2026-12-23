//! The arithmetic flags inside a WebAssembly block: which locals say what they are, how a
//! condition is worked out from them, and when they go to `Cpu`'s lazy record.
//!
//! A flag writer leaves its operands and result in locals and says which operation it was
//! (`Producer`). Nothing else is computed until something asks: a condition, or a path that
//! leaves the block or calls out, which needs the record in `Cpu` (`Gen::materialize_flags`).
//! Most flags are replaced before either, and then cost nothing: the engine drops the locals.

use super::*;
use crate::cpu::flags::{AF, PF, SF};

/// The locals a `Producer` is described in. Two sets: a shift by CL whose count is zero leaves the
/// flags as they were, so what they were is kept in `PREVIOUS` (`FlagState::previous`).
#[derive(Clone, Copy)]
struct Bank {
    lhs: u32,
    rhs: u32,
    res: u32,
    carry_in: u32,
    carry: u32,
    overflow: u32,
    /// The masked count of a `ShiftByCount`.
    count: u32,
}

const CURRENT: Bank = Bank {
    lhs: LHS,
    rhs: RHS,
    res: RES,
    carry_in: CARRY,
    carry: SPLIT_CARRY,
    overflow: SPLIT_OVERFLOW,
    count: COUNT,
};

const PREVIOUS: Bank = Bank {
    lhs: PREVIOUS_FIRST,
    rhs: PREVIOUS_FIRST + 1,
    res: PREVIOUS_FIRST + 2,
    carry_in: PREVIOUS_FIRST + 3,
    carry: PREVIOUS_FIRST + 4,
    overflow: PREVIOUS_FIRST + 5,
    // `Gen::keep_previous_flags` stores a shift by CL.
    count: COUNT,
};

/// Where an instruction with a memory destination has its operands until its store is done
/// (`NewFlags`).
const OPERANDS: Bank = Bank {
    lhs: VALUE,
    rhs: SCRATCH,
    res: SCRATCH_B,
    carry_in: NEXT_CARRY,
    ..CURRENT
};
/// Locals of one `Bank`, `count` aside.
pub(super) const BANK_LOCALS: u32 = 6;

/// `helper_set_rotate_flags`'s word: CF, OF, and the two bits that say to leave one alone.
const PACKED_OVERFLOW_SHIFT: i64 = 1;

/// Which operation the flag locals describe. All operands and results are zero-extended from
/// the operand size.
#[derive(Clone, Copy, PartialEq, Debug)]
pub(super) enum FlagKind {
    /// `LHS + RHS = RES`
    Add,
    /// `LHS - RHS = RES`
    Sub,
    /// `LHS - RHS`, with the difference in no local.
    Compare,
    /// `LHS + RHS + CARRY = RES`
    Adc,
    /// `LHS - RHS - CARRY = RES`
    Sbb,
    /// SF, ZF and PF from `RES`; CF, OF and AF clear.
    Logic,
    /// `LHS + RHS = RES` with `RHS` 1. CF is the one from before: in `CARRY`, or still in
    /// `Cpu`'s record (`carry_in_cpu`), which nothing has stored over.
    Inc { carry_in_cpu: bool },
    /// As `Inc`, subtracting.
    Dec { carry_in_cpu: bool },
    /// `LHS` shifted by this count (1 up to the width, exclusive) gives `RES`.
    Shift(ShiftKind, u8),
    /// The same by the masked count in `COUNT`, not zero (`FlagState::previous`).
    ShiftByCount(ShiftKind),
    /// The truncated signed product of `LHS` and `RHS` is `RES`.
    Product,
    /// `RES` is the low half of a product and `LHS` the high one.
    WideProduct { signed: bool },
    /// SF, ZF and PF from `RES`, CF and OF from bits 0 and 1 of `RHS`: `LazyFlagsOp::SzpCfOf`.
    Word,
    /// `RES` has the flags themselves, where EFLAGS has them, and nothing else.
    Eflags,
}

impl FlagKind {
    /// Whether `CARRY` is one of its operands.
    pub(super) fn takes_carry(self) -> bool {
        matches!(
            self,
            FlagKind::Adc
                | FlagKind::Sbb
                | FlagKind::Inc {
                    carry_in_cpu: false
                }
                | FlagKind::Dec {
                    carry_in_cpu: false
                }
        )
    }
}

#[derive(Clone, Copy, PartialEq, Debug)]
pub(super) struct Producer {
    kind: FlagKind,
    size: u8,
}

impl Producer {
    fn carry_in_cpu(self) -> bool {
        matches!(
            self.kind,
            FlagKind::Inc { carry_in_cpu: true } | FlagKind::Dec { carry_in_cpu: true }
        )
    }
}

/// The flags as one `Bank` has them.
#[derive(Clone, Copy, Default, PartialEq, Debug)]
struct FlagSet {
    /// `None`: `Cpu`'s record has them.
    producer: Option<Producer>,
    /// `Bank::carry` (0 or 1) has replaced the producer's CF, `Bank::overflow` its OF: a bit
    /// test, a rotate, or a chain of adcx and adox.
    split_carry: bool,
    split_overflow: bool,
}

impl FlagSet {
    fn carry_known(&self) -> bool {
        self.split_carry
            || self
                .producer
                .is_some_and(|producer| !producer.carry_in_cpu())
    }

    fn overflow_known(&self) -> bool {
        self.split_overflow || self.producer.is_some()
    }

    /// Whether the locals answer condition code `cc`.
    fn serves(&self, cc: u8) -> bool {
        let pair = cc >> 1;
        let reads_carry = matches!(pair, 1 | 3);
        let reads_overflow = matches!(pair, 0 | 6 | 7);
        let reads_result = pair > 1;
        (!reads_carry || self.carry_known())
            && (!reads_overflow || self.overflow_known())
            && (!reads_result || self.producer.is_some())
    }

    /// Whether every flag that condition code `cc` reads is still the one in `Cpu`'s record, so
    /// it can be read past what the locals have since changed.
    fn leaves_in_cpu(&self, cc: u8) -> bool {
        let pair = cc >> 1;
        let carry_in_cpu = !self.carry_known();
        let rest_in_cpu = self.producer.is_none();
        match pair {
            0 | 6 | 7 => rest_in_cpu && !self.split_overflow,
            1 => carry_in_cpu,
            3 => rest_in_cpu && carry_in_cpu,
            _ => rest_in_cpu,
        }
    }

    fn in_cpu(&self) -> bool {
        *self == FlagSet::default()
    }
}

/// Where the guest's arithmetic flags are at this point of the block.
#[derive(Clone, Copy, PartialEq, Debug)]
pub(super) struct FlagState {
    flags: FlagSet,
    /// A shift by CL wrote `flags`, which hold when `COUNT` is not zero. When it is, the flags
    /// are these, in the `PREVIOUS` locals. The splits of `flags` hold either way: they came
    /// after the shift.
    previous: Option<FlagSet>,
    /// `Cpu`'s record says the same, so no path needs to store it. When false, the record is
    /// what `flags` is made of where it refers to `Cpu`, or something older: storing twice is
    /// harmless, since storing changes no flag that a local or `Cpu` still answers for.
    stored: bool,
}

impl Default for FlagState {
    fn default() -> Self {
        FlagState {
            flags: FlagSet::default(),
            previous: None,
            stored: true,
        }
    }
}

impl FlagState {
    /// What a join may go on with, or `None` when the ways in disagree and each has to store.
    pub(super) fn meet(self, other: FlagState) -> Option<FlagState> {
        (self.flags == other.flags && self.previous == other.previous).then_some(FlagState {
            stored: self.stored && other.stored,
            ..self
        })
    }
}

/// The flags an instruction makes, described before its store, which may fault and must then leave
/// the flags from before it: the operands are in the `OPERANDS` locals, and the flag locals still
/// hold the older flags. When the store is done, `Gen::accept_new_flags` moves them over, or, if
/// the block has to end there, `Gen::store_new_flags` puts them in `Cpu`.
#[derive(Clone, Copy)]
pub(super) enum NewFlags {
    /// The instruction leaves them alone, or nothing will look at them.
    Unchanged,
    /// All of them, unless local `count` is zero.
    Made {
        kind: FlagKind,
        size: u8,
        count: Option<u32>,
    },
    /// Only CF, 0 or 1 in this local.
    Carry(u32),
    /// Only CF and OF, 0 or 1 in these locals, unless local `count` is zero.
    Rotated {
        carry: u32,
        overflow: u32,
        count: Option<u32>,
    },
}

impl NewFlags {
    pub(super) fn made(kind: FlagKind, size: u8) -> Self {
        NewFlags::Made {
            kind,
            size,
            count: None,
        }
    }
}

/// How `Gen::signed_compare` orders two operands.
#[derive(Clone, Copy)]
enum Order {
    Less,
    LessOrEqual,
}

/// The second operand of a signed comparison.
#[derive(Clone, Copy)]
enum Against {
    Local(u32),
    Zero,
}

impl Gen<'_> {
    /// Every flag is what `kind` says from here on; its operands are in the locals already.
    pub(super) fn set_flags(&mut self, kind: FlagKind, size: u8) {
        if !self.flags.stored {
            self.flag_records_skipped += 1;
        }
        self.flags = FlagState {
            flags: FlagSet {
                producer: Some(Producer { kind, size }),
                ..FlagSet::default()
            },
            previous: None,
            stored: false,
        };
    }

    /// The flags are in `Cpu` and nowhere else: after an instruction that wrote them there.
    /// Forgets whatever was not stored.
    pub(super) fn flags_in_cpu(&mut self) {
        self.flags = FlagState::default();
    }

    /// Puts the i64 0 or 1 on the stack in as the new CF, leaving the others.
    pub(super) fn split_carry(&mut self) {
        self.c.local_set(SPLIT_CARRY);
        self.flags.flags.split_carry = true;
        self.flags.stored = false;
    }

    /// `split_carry` for OF.
    pub(super) fn split_overflow(&mut self) {
        self.c.local_set(SPLIT_OVERFLOW);
        self.flags.flags.split_overflow = true;
        self.flags.stored = false;
    }

    /// Before a shift by CL overwrites the flag locals: moves what they say to the `PREVIOUS`
    /// ones, for a count of zero. The caller sets its own flags with `set_counted_flags`.
    pub(super) fn keep_previous_flags(&mut self) -> PreviousFlags {
        if self.flags.previous.is_some() {
            // Only one level is kept.
            self.flush_flags();
            self.flags_in_cpu();
        }
        let set = self.flags.flags;
        let mut copy = |used: bool, from: u32, to: u32| {
            if used {
                self.c.local_get(from).local_set(to);
            }
        };
        copy(set.producer.is_some(), CURRENT.lhs, PREVIOUS.lhs);
        copy(set.producer.is_some(), CURRENT.rhs, PREVIOUS.rhs);
        copy(set.producer.is_some(), CURRENT.res, PREVIOUS.res);
        copy(set.producer.is_some(), CURRENT.carry_in, PREVIOUS.carry_in);
        copy(set.split_carry, CURRENT.carry, PREVIOUS.carry);
        copy(set.split_overflow, CURRENT.overflow, PREVIOUS.overflow);
        PreviousFlags {
            set,
            stored: self.flags.stored,
        }
    }

    /// The flags are what `kind` says if `COUNT` is not zero, else `previous`.
    pub(super) fn set_counted_flags(&mut self, kind: FlagKind, size: u8, previous: PreviousFlags) {
        // The record of `previous`, if not stored, is still wanted.
        self.flags.stored = true;
        self.set_flags(kind, size);
        self.flags.previous = Some(if previous.stored {
            FlagSet::default()
        } else {
            previous.set
        });
    }

    /// Puts `new` in `Cpu`, which has the older flags already, on a path that leaves the block
    /// after the store. Changes neither the flag locals nor the generator's state.
    pub(super) fn store_new_flags(&mut self, new: NewFlags) {
        let outer = self.c.enter_role(Role::FlagRecord);
        let (set, bank, count) = match new {
            NewFlags::Unchanged => return self.c.leave_role(outer),
            NewFlags::Made { kind, size, count } => (
                FlagSet {
                    producer: Some(Producer { kind, size }),
                    ..FlagSet::default()
                },
                Bank {
                    count: count.unwrap_or(COUNT),
                    ..OPERANDS
                },
                count,
            ),
            NewFlags::Carry(carry) => (
                FlagSet {
                    split_carry: true,
                    ..FlagSet::default()
                },
                Bank { carry, ..OPERANDS },
                None,
            ),
            NewFlags::Rotated {
                carry,
                overflow,
                count,
            } => (
                FlagSet {
                    producer: None,
                    split_carry: true,
                    split_overflow: true,
                },
                Bank {
                    carry,
                    overflow,
                    ..OPERANDS
                },
                count,
            ),
        };
        if let Some(count) = count {
            self.push_is_set(count);
            self.c.begin_if(BLOCK_VOID);
        }
        self.store_set(set, bank);
        if count.is_some() {
            self.end();
        }
        self.c.leave_role(outer);
    }

    /// Goes on with `new` as the flags.
    pub(super) fn accept_new_flags(&mut self, new: NewFlags) {
        match new {
            NewFlags::Unchanged => {}
            NewFlags::Made { kind, size, count } => {
                let previous = count.is_some().then(|| self.keep_previous_flags());
                self.c.local_get(OPERANDS.lhs).local_set(LHS);
                self.c.local_get(OPERANDS.rhs).local_set(RHS);
                self.c.local_get(OPERANDS.res).local_set(RES);
                if kind.takes_carry() {
                    self.c.local_get(OPERANDS.carry_in).local_set(CARRY);
                }
                let Some((count, previous)) = count.zip(previous) else {
                    self.set_flags(kind, size);
                    return;
                };
                self.c.local_get(count).local_set(COUNT);
                self.set_counted_flags(kind, size, previous);
            }
            NewFlags::Carry(carry) => {
                self.c.local_get(carry);
                self.split_carry();
            }
            NewFlags::Rotated {
                carry,
                overflow,
                count: None,
            } => {
                self.c.local_get(carry);
                self.split_carry();
                self.c.local_get(overflow);
                self.split_overflow();
            }
            NewFlags::Rotated { count: Some(_), .. } if !self.carry_and_overflow_known() => {
                self.flush_flags();
                self.store_new_flags(new);
                self.flags_in_cpu();
            }
            // The old CF and OF for a count of zero, both read before either is replaced: OF
            // may be made from CF.
            NewFlags::Rotated {
                carry,
                overflow,
                count: Some(count),
            } => {
                self.c.local_get(overflow);
                self.push_overflow_in();
                self.push_is_set(count);
                self.c.op(op::SELECT).local_set(overflow);
                self.c.local_get(carry);
                self.push_carry_in();
                self.push_is_set(count);
                self.c.op(op::SELECT);
                self.split_carry();
                self.c.local_get(overflow);
                self.split_overflow();
            }
        }
    }

    /// Stores the record if `Cpu` lacks it, here where every path from now on has it.
    pub(super) fn flush_flags(&mut self) {
        self.materialize_flags();
        self.flags.stored = true;
    }

    /// Stores the record on a path that leaves the block or calls out (inside a branch, like a
    /// slow-path access or a side exit); the path that does not still lacks it. Clobbers only
    /// `FLAG_TEMP` and `FLAG_TEMP_B`, so it can go between any two steps of a lowering, as long as
    /// that has not changed the flag locals yet.
    pub(super) fn materialize_flags(&mut self) {
        self.store_flags(self.flags);
    }

    /// `materialize_flags` for the state another way into a join left with.
    pub(super) fn store_flags(&mut self, state: FlagState) {
        if state.stored {
            return;
        }
        let outer = self.c.enter_role(Role::FlagRecord);
        self.store_state(state);
        self.c.leave_role(outer);
    }

    fn store_state(&mut self, state: FlagState) {
        let Some(previous) = state.previous else {
            self.store_set(state.flags, CURRENT);
            return;
        };
        self.push_count_is_set();
        self.c.begin_if(BLOCK_VOID);
        let shift = FlagSet {
            producer: state.flags.producer,
            ..FlagSet::default()
        };
        self.store_set(shift, CURRENT);
        if !previous.in_cpu() {
            self.c.op(op::ELSE);
            self.store_set(previous, PREVIOUS);
        }
        self.end();
        // The splits, on top of what is in `Cpu` now.
        self.store_set(
            FlagSet {
                producer: None,
                ..state.flags
            },
            CURRENT,
        );
    }

    fn push_count_is_set(&mut self) {
        self.push_is_set(COUNT);
    }

    fn push_is_set(&mut self, local: u32) {
        self.c.local_get(local).i64_const(0).op(op::I64_NE);
    }

    fn store_set(&mut self, set: FlagSet, bank: Bank) {
        let split = set.split_carry || set.split_overflow;
        let Some(producer) = set.producer else {
            if split {
                self.merge_splits(set, bank);
            }
            return;
        };
        let size = producer.size;
        match producer.kind {
            FlagKind::Eflags => {
                let mut kept = ARITH;
                for (replaced, flag) in [(set.split_carry, CF), (set.split_overflow, OF)] {
                    if replaced {
                        kept &= !flag;
                    }
                }
                self.c
                    .local_get(CPU)
                    .local_get(CPU)
                    .mem(op::I64_LOAD, EFLAGS)
                    .i64_const(!ARITH as i64)
                    .op(op::I64_AND)
                    .local_get(bank.res);
                if kept != ARITH {
                    self.c.i64_const(kept as i64).op(op::I64_AND);
                }
                self.c.op(op::I64_OR);
                for (replaced, flag, local) in [
                    (set.split_carry, CF, bank.carry),
                    (set.split_overflow, OF, bank.overflow),
                ] {
                    if replaced {
                        self.c
                            .local_get(local)
                            .i64_const(flag.trailing_zeros() as i64)
                            .op(op::I64_SHL)
                            .op(op::I64_OR);
                    }
                }
                self.c.mem(op::I64_STORE, EFLAGS);
                // The size above the op stays: `flags::compute` wants a real one for any record.
                self.c
                    .local_get(CPU)
                    .i64_const(LazyFlagsOp::Eflags as i64)
                    .mem(op::I64_STORE8, LAZY_OP);
            }
            FlagKind::Logic if !split => {
                self.store_record_header(LazyFlagsOp::Logic, size);
                self.store_record_field(LAZY_DST, bank.res);
            }
            // No AF, so `SzpCfOf` can say it whole, whatever has replaced CF and OF.
            FlagKind::Logic
            | FlagKind::Shift(..)
            | FlagKind::ShiftByCount(_)
            | FlagKind::Product
            | FlagKind::WideProduct { .. }
            | FlagKind::Word => {
                self.store_record_header(LazyFlagsOp::SzpCfOf, size);
                self.store_record_field(LAZY_DST, bank.res);
                self.c.local_get(CPU);
                if producer.kind == FlagKind::Word && !split {
                    self.c.local_get(bank.rhs);
                } else {
                    self.push_packed(set, bank);
                }
                self.c.mem(op::I64_STORE, LAZY_SRC);
            }
            FlagKind::Add
            | FlagKind::Sub
            | FlagKind::Compare
            | FlagKind::Adc
            | FlagKind::Sbb
            | FlagKind::Inc { .. }
            | FlagKind::Dec { .. } => {
                let mut second = bank.rhs;
                let lazy = match producer.kind {
                    FlagKind::Add => LazyFlagsOp::Add,
                    FlagKind::Sub | FlagKind::Compare => LazyFlagsOp::Sub,
                    FlagKind::Adc => LazyFlagsOp::Adc,
                    FlagKind::Sbb => LazyFlagsOp::Sbb,
                    FlagKind::Inc { .. } => LazyFlagsOp::Inc,
                    _ => LazyFlagsOp::Dec,
                };
                if matches!(lazy, LazyFlagsOp::Inc | LazyFlagsOp::Dec) {
                    second = bank.carry_in;
                    if producer.carry_in_cpu() {
                        // Before the record that has it is overwritten.
                        second = FLAG_TEMP;
                        self.push_cpu_condition(CONDITION_BELOW);
                        self.c.op(op::I64_EXTEND_I32_U).local_set(FLAG_TEMP);
                    }
                }
                self.store_record_header(lazy, size);
                self.c.local_get(CPU);
                self.push_result(producer, bank);
                self.c.mem(op::I64_STORE, LAZY_DST);
                self.store_record_field(LAZY_SRC, second);
                if matches!(lazy, LazyFlagsOp::Adc | LazyFlagsOp::Sbb) {
                    self.store_record_field(LAZY_SRC2, bank.carry_in);
                }
                if split {
                    self.merge_splits(set, bank);
                }
            }
        }
    }

    /// `lazy_op` and `lazy_size` are adjacent bytes, written with one 16-bit store.
    fn store_record_header(&mut self, lazy: LazyFlagsOp, size: u8) {
        self.c
            .local_get(CPU)
            .i32_const((lazy as u32 | (size as u32) << LAZY_SIZE_SHIFT) as i32)
            .mem(op::I32_STORE16, LAZY_OP);
    }

    fn store_record_field(&mut self, field: u32, local: u32) {
        self.c
            .local_get(CPU)
            .local_get(local)
            .mem(op::I64_STORE, field);
    }

    /// Stores a record at once: result in `RES`, second operand in local `src`. For lowerings that
    /// do not leave their flags in locals; they follow with `flags_in_cpu`.
    pub(super) fn store_lazy(&mut self, lazy: LazyFlagsOp, size: u8, src: u32) {
        let outer = self.c.enter_role(Role::FlagRecord);
        self.store_record_header(lazy, size);
        self.store_record_field(LAZY_DST, RES);
        self.store_record_field(LAZY_SRC, src);
        self.c.leave_role(outer);
    }

    /// Replaces CF and OF, as far as `set` has them split, in the record `Cpu` has.
    fn merge_splits(&mut self, set: FlagSet, bank: Bank) {
        let mut kept = 0;
        self.c.local_get(CPU);
        if set.split_carry {
            self.c.local_get(bank.carry);
        } else {
            kept |= ROTATE_KEEPS_CF;
        }
        if set.split_overflow {
            self.c
                .local_get(bank.overflow)
                .i64_const(PACKED_OVERFLOW_SHIFT)
                .op(op::I64_SHL);
            if set.split_carry {
                self.c.op(op::I64_OR);
            }
        } else {
            kept |= ROTATE_KEEPS_OF;
        }
        if kept != 0 {
            self.c.i64_const(kept as i64).op(op::I64_OR);
        }
        self.c
            .call_import(import::ROTATE_FLAGS, &self.addrs.calls)
            .op(op::DROP);
    }

    /// Pushes CF in bit 0 and OF in bit 1, both of which the locals must know.
    fn push_packed(&mut self, set: FlagSet, bank: Bank) {
        self.push_carry(set, bank);
        self.c.op(op::I64_EXTEND_I32_U);
        self.push_overflow(set, bank);
        self.c
            .op(op::I64_EXTEND_I32_U)
            .i64_const(PACKED_OVERFLOW_SHIFT)
            .op(op::I64_SHL)
            .op(op::I64_OR);
    }

    /// Pushes a condition of the flags `Cpu`'s record has, as an i32 0 or 1.
    fn push_cpu_condition(&mut self, cc: u8) {
        self.count_transition(Transition::LazyCondition);
        self.c
            .local_get(CPU)
            .i64_const(cc as i64)
            .call_import(import::COND, &self.addrs.calls)
            .op(op::I32_WRAP_I64);
    }

    /// Whether CF is still what `Cpu`'s record says, though the locals may have newer other flags.
    fn carry_is_in_cpu(&self) -> bool {
        self.flags.previous.is_none() && !self.flags.flags.carry_known()
    }

    /// Prepares the CF that an inc or dec keeps, before anything of it is computed: returns
    /// whether it stays in `Cpu`, having otherwise put it in local `into`.
    pub(super) fn kept_carry(&mut self, into: u32) -> bool {
        if self.carry_is_in_cpu() {
            return true;
        }
        self.push_carry_in();
        self.c.local_set(into);
        false
    }

    /// Pushes CF as an i64 0 or 1.
    pub(super) fn push_carry_in(&mut self) {
        self.condition(CONDITION_BELOW);
        self.c.op(op::I64_EXTEND_I32_U);
    }

    /// `push_carry_in` for OF.
    pub(super) fn push_overflow_in(&mut self) {
        const CONDITION_OVERFLOW: u8 = 0;
        self.condition(CONDITION_OVERFLOW);
        self.c.op(op::I64_EXTEND_I32_U);
    }

    /// Whether CF and OF can be had without a call.
    pub(super) fn carry_and_overflow_known(&self) -> bool {
        let known = |set: &FlagSet| set.carry_known() && set.overflow_known();
        known(&self.flags.flags) && self.flags.previous.as_ref().is_none_or(known)
    }

    /// Leaves 1 or 0 on the stack (i32) according to guest condition code `cc`: from the flag
    /// locals when they know, else from `helper_cond` over the lazy record. Changes no flag
    /// local. It may run a call, so nothing the caller has in `FLAG_TEMP`s survives it.
    pub(super) fn condition(&mut self, cc: u8) {
        let outer = self.c.enter_role(Role::FlagRead);
        self.read_condition(cc & 15);
        self.c.leave_role(outer);
    }

    fn read_condition(&mut self, cc: u8) {
        let FlagState {
            flags, previous, ..
        } = self.flags;
        let Some(previous) = previous else {
            if flags.serves(cc) {
                self.push_condition(flags, CURRENT, cc);
            } else {
                if !flags.leaves_in_cpu(cc) {
                    self.flush_flags();
                }
                self.push_cpu_condition(cc);
            }
            return;
        };
        // The splits came after the shift: they hold whatever the count was.
        if flags.split_carry || flags.split_overflow {
            let only_splits = FlagSet {
                producer: None,
                ..flags
            };
            if only_splits.serves(cc) {
                self.push_condition(only_splits, CURRENT, cc);
            } else {
                self.flush_flags();
                self.push_cpu_condition(cc);
            }
            return;
        }
        self.push_count_is_set();
        self.c.begin_if(BLOCK_I32);
        self.push_condition(flags, CURRENT, cc);
        self.c.op(op::ELSE);
        if previous.serves(cc) {
            self.push_condition(previous, PREVIOUS, cc);
        } else {
            self.store_set(previous, PREVIOUS);
            self.push_cpu_condition(cc);
        }
        self.end();
    }

    /// Condition code `cc` of flags that serve it (`FlagSet::serves`).
    fn push_condition(&mut self, set: FlagSet, bank: Bank, cc: u8) {
        let kind = set.producer.map(|producer| producer.kind);
        let size = set.producer.map_or(8, |producer| producer.size);
        let subtraction = matches!(
            kind,
            Some(FlagKind::Sub | FlagKind::Compare | FlagKind::Dec { .. })
        );
        match cc >> 1 {
            0 => self.push_overflow(set, bank),
            1 => self.push_carry(set, bank),
            2 => self.push_zero(set, bank),
            3 => {
                // be: CF or ZF. After a subtraction that is a <= b unsigned.
                if matches!(kind, Some(FlagKind::Sub | FlagKind::Compare)) && !set.split_carry {
                    self.c
                        .local_get(bank.lhs)
                        .local_get(bank.rhs)
                        .op(op::I64_LE_U);
                } else if kind == Some(FlagKind::Logic) && !set.split_carry {
                    self.push_zero(set, bank);
                } else {
                    self.push_carry(set, bank);
                    self.push_zero(set, bank);
                    self.c.op(op::I32_OR);
                }
            }
            4 => self.push_sign(set, bank),
            5 => self.push_parity(set, bank),
            // l: SF != OF; le: that or ZF. After a subtraction they are signed comparisons of
            // the operands, and where OF is clear of the result with zero.
            pair => {
                let order = if pair == 6 {
                    Order::Less
                } else {
                    Order::LessOrEqual
                };
                if subtraction && !set.split_overflow {
                    self.signed_compare(bank.lhs, Against::Local(bank.rhs), size, order);
                } else if kind == Some(FlagKind::Logic) && !set.split_overflow {
                    self.signed_compare(bank.res, Against::Zero, size, order);
                } else {
                    self.push_sign(set, bank);
                    self.push_overflow(set, bank);
                    self.c.op(op::I32_XOR);
                    if pair == 7 {
                        self.push_zero(set, bank);
                        self.c.op(op::I32_OR);
                    }
                }
            }
        }
        if cc & 1 != 0 {
            self.c.op(op::I32_EQZ);
        }
    }

    /// Compares two operands of `size` bytes as signed numbers.
    fn signed_compare(&mut self, left: u32, right: Against, size: u8, order: Order) {
        let wide = size == 8;
        let mut push = |operand: Against| match operand {
            Against::Zero if wide => {
                self.c.i64_const(0);
            }
            Against::Zero => {
                self.c.i32_const(0);
            }
            Against::Local(local) => {
                self.c.local_get(local);
                if !wide {
                    self.c.op(op::I32_WRAP_I64);
                }
                match size {
                    1 => {
                        self.c.op(op::I32_EXTEND8_S);
                    }
                    2 => {
                        self.c.op(op::I32_EXTEND16_S);
                    }
                    _ => {}
                }
            }
        };
        push(Against::Local(left));
        push(right);
        self.c.op(match (order, wide) {
            (Order::Less, true) => op::I64_LT_S,
            (Order::Less, false) => op::I32_LT_S,
            (Order::LessOrEqual, true) => op::I64_LE_S,
            (Order::LessOrEqual, false) => op::I32_LE_S,
        });
    }

    /// The result, zero-extended.
    fn push_result(&mut self, producer: Producer, bank: Bank) {
        if producer.kind == FlagKind::Compare {
            self.push_arithmetic(producer.size, bank.lhs, bank.rhs, Arithmetic::Sub);
        } else {
            self.c.local_get(bank.res);
        }
    }

    /// Pushes a sum or difference of two zero-extended operands, truncated to `size` bytes.
    pub(super) fn push_arithmetic(
        &mut self,
        size: u8,
        first: u32,
        second: u32,
        operation: Arithmetic,
    ) {
        let (wide, narrow) = match operation {
            Arithmetic::Add => (op::I64_ADD, op::I32_ADD),
            Arithmetic::Sub => (op::I64_SUB, op::I32_SUB),
        };
        if size == 4 {
            // One host instruction, which clears the upper half too, where an i64 one needs a
            // second to do it.
            self.c
                .local_get(first)
                .op(op::I32_WRAP_I64)
                .local_get(second)
                .op(op::I32_WRAP_I64)
                .op(narrow)
                .op(op::I64_EXTEND_I32_U);
        } else {
            self.c.local_get(first).local_get(second).op(wide);
            self.mask_to(size);
        }
    }

    /// Pushes flag `flag` of a `FlagKind::Eflags` producer as an i32 0 or 1.
    fn push_eflags_bit(&mut self, bank: Bank, flag: u64) {
        self.c
            .local_get(bank.res)
            .i64_const(flag as i64)
            .op(op::I64_AND)
            .i64_const(0)
            .op(op::I64_NE);
    }

    fn push_zero(&mut self, set: FlagSet, bank: Bank) {
        match set.producer.expect("`serves` asked").kind {
            FlagKind::Eflags => self.push_eflags_bit(bank, ZF),
            FlagKind::Compare => {
                self.c
                    .local_get(bank.lhs)
                    .local_get(bank.rhs)
                    .op(op::I64_EQ);
            }
            _ => {
                self.c.local_get(bank.res).op(op::I64_EQZ);
            }
        }
    }

    fn push_sign(&mut self, set: FlagSet, bank: Bank) {
        let producer = set.producer.expect("`serves` asked");
        match producer.kind {
            FlagKind::Eflags => self.push_eflags_bit(bank, SF),
            FlagKind::Compare => {
                self.push_result(producer, bank);
                self.c.local_set(FLAG_TEMP);
                self.signed_compare(FLAG_TEMP, Against::Zero, producer.size, Order::Less);
            }
            _ => self.signed_compare(bank.res, Against::Zero, producer.size, Order::Less),
        }
    }

    fn push_parity(&mut self, set: FlagSet, bank: Bank) {
        let producer = set.producer.expect("`serves` asked");
        if producer.kind == FlagKind::Eflags {
            self.push_eflags_bit(bank, PF);
            return;
        }
        self.push_result(producer, bank);
        self.c
            .i64_const(PARITY_BYTE_MASK)
            .op(op::I64_AND)
            .op(op::I64_POPCNT)
            .i64_const(1)
            .op(op::I64_AND)
            .op(op::I64_EQZ);
    }

    /// Pushes bit `bit` of local `value` as an i32 0 or 1.
    fn push_bit(&mut self, value: u32, bit: i64) {
        self.c.local_get(value);
        if bit != 0 {
            self.c.i64_const(bit).op(op::I64_SHR_U);
        }
        self.c.op(op::I32_WRAP_I64).i32_const(1).op(op::I32_AND);
    }

    fn push_carry(&mut self, set: FlagSet, bank: Bank) {
        if set.split_carry {
            self.c.local_get(bank.carry).op(op::I32_WRAP_I64);
            return;
        }
        let producer = set.producer.expect("`serves` asked");
        let size = producer.size;
        let bits = 8 * size as i64;
        match producer.kind {
            FlagKind::Eflags => self.push_eflags_bit(bank, CF),
            FlagKind::Sub | FlagKind::Compare => {
                self.c
                    .local_get(bank.lhs)
                    .local_get(bank.rhs)
                    .op(op::I64_LT_U);
            }
            FlagKind::Add => {
                self.c
                    .local_get(bank.res)
                    .local_get(bank.lhs)
                    .op(op::I64_LT_U);
            }
            // The carry-in wraps the sum again only from all ones, and the two never both wrap.
            FlagKind::Adc if size == 8 => {
                self.c
                    .local_get(bank.lhs)
                    .local_get(bank.rhs)
                    .op(op::I64_ADD)
                    .local_tee(FLAG_TEMP)
                    .local_get(bank.lhs)
                    .op(op::I64_LT_U)
                    .local_get(bank.res)
                    .local_get(FLAG_TEMP)
                    .op(op::I64_LT_U)
                    .op(op::I32_OR);
            }
            FlagKind::Sbb if size == 8 => {
                self.c
                    .local_get(bank.lhs)
                    .local_get(bank.rhs)
                    .op(op::I64_LT_U)
                    .local_get(bank.lhs)
                    .local_get(bank.rhs)
                    .op(op::I64_SUB)
                    .local_get(bank.carry_in)
                    .op(op::I64_LT_U)
                    .op(op::I32_OR);
            }
            // Zero-extended operands add and subtract exactly in 64 bits.
            FlagKind::Adc => {
                self.c
                    .local_get(bank.lhs)
                    .local_get(bank.rhs)
                    .op(op::I64_ADD)
                    .local_get(bank.carry_in)
                    .op(op::I64_ADD)
                    .i64_const(bits)
                    .op(op::I64_SHR_U)
                    .op(op::I32_WRAP_I64);
            }
            FlagKind::Sbb => {
                self.c
                    .local_get(bank.lhs)
                    .local_get(bank.rhs)
                    .local_get(bank.carry_in)
                    .op(op::I64_ADD)
                    .op(op::I64_LT_U);
            }
            FlagKind::Logic => {
                self.c.i32_const(0);
            }
            FlagKind::Inc { carry_in_cpu } | FlagKind::Dec { carry_in_cpu } => {
                debug_assert!(!carry_in_cpu, "`serves` asked");
                self.c.local_get(bank.carry_in).op(op::I32_WRAP_I64);
            }
            FlagKind::Word => self.push_bit(bank.rhs, 0),
            // shl's CF is bit `bits - count` of the operand, shr's and sar's bit `count - 1`.
            FlagKind::Shift(ShiftKind::Shl, count) => self.push_bit(bank.lhs, bits - count as i64),
            FlagKind::Shift(_, count) => self.push_bit(bank.lhs, count as i64 - 1),
            // A count of an 8- or 16-bit operand is masked to five bits, so it can pass the
            // width. The bit asked for is then above the zero-extended operand (`bits - count` is
            // negative, which wasm takes modulo 64), where the interpreter has 0 too, and for
            // sar the sign.
            FlagKind::ShiftByCount(kind) => {
                self.c.local_get(bank.lhs);
                if kind == ShiftKind::Sar
                    && let Some(extend) = sign_extend_opcode(size)
                {
                    self.c.op(extend);
                }
                if kind == ShiftKind::Shl {
                    self.c.i64_const(bits).local_get(bank.count).op(op::I64_SUB);
                } else {
                    self.c.local_get(bank.count).i64_const(1).op(op::I64_SUB);
                }
                self.c
                    .op(op::I64_SHR_U)
                    .op(op::I32_WRAP_I64)
                    .i32_const(1)
                    .op(op::I32_AND);
            }
            // The product does not fit.
            FlagKind::Product if size == 8 => {
                self.mul_high(true, bank.lhs, bank.rhs, [FLAG_TEMP, FLAG_TEMP_B]);
                self.c
                    .local_get(bank.res)
                    .i64_const(SIGN_FILL_SHIFT)
                    .op(op::I64_SHR_S)
                    .op(op::I64_NE);
            }
            FlagKind::Product => {
                self.c
                    .local_get(bank.lhs)
                    .op(op::I64_EXTEND32_S)
                    .local_get(bank.rhs)
                    .op(op::I64_EXTEND32_S)
                    .op(op::I64_MUL)
                    .local_get(bank.res)
                    .op(op::I64_EXTEND32_S)
                    .op(op::I64_NE);
            }
            FlagKind::WideProduct { signed: false } => {
                self.c.local_get(bank.lhs).i64_const(0).op(op::I64_NE);
            }
            FlagKind::WideProduct { signed: true } => {
                self.c.local_get(bank.lhs).local_get(bank.res);
                if size == 4 {
                    self.c
                        .op(op::I64_EXTEND32_S)
                        .i64_const(LIMB_BITS)
                        .op(op::I64_SHR_U);
                } else {
                    self.c.i64_const(SIGN_FILL_SHIFT).op(op::I64_SHR_S);
                }
                self.c.op(op::I64_NE);
            }
        }
    }

    fn push_overflow(&mut self, set: FlagSet, bank: Bank) {
        if set.split_overflow {
            self.c.local_get(bank.overflow).op(op::I32_WRAP_I64);
            return;
        }
        let producer = set.producer.expect("`serves` asked");
        let size = producer.size;
        let top_bit = 8 * size as i64 - 1;
        // Only the producer's own CF: `set`'s may be split.
        let unsplit = FlagSet {
            split_carry: false,
            ..set
        };
        match producer.kind {
            FlagKind::Eflags => self.push_eflags_bit(bank, OF),
            FlagKind::Sub | FlagKind::Compare | FlagKind::Sbb => {
                // the sign of (a ^ b) & (a ^ result)
                self.c
                    .local_get(bank.lhs)
                    .local_get(bank.rhs)
                    .op(op::I64_XOR)
                    .local_get(bank.lhs);
                self.push_result(producer, bank);
                self.c.op(op::I64_XOR).op(op::I64_AND).local_set(FLAG_TEMP);
                self.push_bit(FLAG_TEMP, top_bit);
            }
            FlagKind::Add | FlagKind::Adc => {
                // the sign of (a ^ result) & (b ^ result)
                self.c
                    .local_get(bank.lhs)
                    .local_get(bank.res)
                    .op(op::I64_XOR)
                    .local_get(bank.rhs)
                    .local_get(bank.res)
                    .op(op::I64_XOR)
                    .op(op::I64_AND)
                    .local_set(FLAG_TEMP);
                self.push_bit(FLAG_TEMP, top_bit);
            }
            FlagKind::Inc { .. } => {
                self.c
                    .local_get(bank.res)
                    .i64_const(sign_bit(size))
                    .op(op::I64_EQ);
            }
            FlagKind::Dec { .. } => {
                self.c
                    .local_get(bank.lhs)
                    .i64_const(sign_bit(size))
                    .op(op::I64_EQ);
            }
            FlagKind::Logic
            | FlagKind::Shift(ShiftKind::Sar, _)
            | FlagKind::ShiftByCount(ShiftKind::Sar) => {
                self.c.i32_const(0);
            }
            FlagKind::Word => self.push_bit(bank.rhs, SHIFT_OF_BIT),
            // As `Cpu::shift_rotate` has it for every count: shl the result's top bit xor CF,
            // shr the operand's top bit.
            FlagKind::Shift(ShiftKind::Shl, _) | FlagKind::ShiftByCount(ShiftKind::Shl) => {
                self.push_bit(bank.res, top_bit);
                self.push_carry(unsplit, bank);
                self.c.op(op::I32_XOR);
            }
            FlagKind::Shift(ShiftKind::Shr, _) | FlagKind::ShiftByCount(ShiftKind::Shr) => {
                self.push_bit(bank.lhs, top_bit);
            }
            FlagKind::Product | FlagKind::WideProduct { .. } => self.push_carry(unsplit, bank),
        }
    }

    /// Loads the flag locals from the record the interpreter has just made of the same kind of
    /// instruction, on the slow path of a lowering whose fast path leaves `kind`: both then go
    /// on with the same state. A record of another kind (nothing makes one today) leaves the
    /// block after instruction `index`, at `next`.
    pub(super) fn reload_flags(&mut self, kind: FlagKind, size: u8, index: u32, next: u64) {
        let lazy = match kind {
            FlagKind::Add => LazyFlagsOp::Add,
            FlagKind::Sub | FlagKind::Compare => LazyFlagsOp::Sub,
            FlagKind::Logic => LazyFlagsOp::Logic,
            FlagKind::Inc { .. } => LazyFlagsOp::Inc,
            FlagKind::Dec { .. } => LazyFlagsOp::Dec,
            FlagKind::Eflags => LazyFlagsOp::Eflags,
            _ => unreachable!("the interpreter makes no such record"),
        };
        self.leave_unless_record_is(lazy, index, next);
        let field = |generator: &mut Self, field: u32| {
            generator.c.local_get(CPU).mem(op::I64_LOAD, field);
        };
        match kind {
            FlagKind::Eflags => {
                field(self, EFLAGS);
                self.c
                    .i64_const(ARITH as i64)
                    .op(op::I64_AND)
                    .local_set(RES);
                return;
            }
            FlagKind::Inc { .. } | FlagKind::Dec { .. } => {
                self.c.i64_const(1).local_set(RHS);
                field(self, LAZY_SRC);
                self.c.local_set(CARRY);
            }
            _ => {
                field(self, LAZY_SRC);
                self.c.local_set(RHS);
            }
        }
        field(self, LAZY_DST);
        self.c.local_set(RES);
        // The first operand, from the other two.
        let undo = if matches!(kind, FlagKind::Add | FlagKind::Inc { .. }) {
            Arithmetic::Sub
        } else {
            Arithmetic::Add
        };
        self.push_arithmetic(size, RES, RHS, undo);
        self.c.local_set(LHS);
    }

    /// `reload_flags` for a slow path whose instruction only replaced CF, in `Cpu::eflags`: puts
    /// it, 0 or 1, in local `into`.
    pub(super) fn reload_carry(&mut self, into: u32, index: u32, next: u64) {
        self.leave_unless_record_is(LazyFlagsOp::Eflags, index, next);
        self.c
            .local_get(CPU)
            .mem(op::I64_LOAD, EFLAGS)
            .i64_const(CF as i64)
            .op(op::I64_AND)
            .local_set(into);
    }

    fn leave_unless_record_is(&mut self, lazy: LazyFlagsOp, index: u32, next: u64) {
        self.c
            .local_get(CPU)
            .mem(op::I32_LOAD8_U, LAZY_OP)
            .i32_const(lazy as i32)
            .op(op::I32_NE)
            .begin_if(BLOCK_VOID);
        self.store_rip(next);
        self.exit_ok(index + 1);
        self.end();
    }
}

/// `Gen::push_arithmetic`'s operations.
#[derive(Clone, Copy)]
pub(super) enum Arithmetic {
    Add,
    Sub,
}

impl Arithmetic {
    /// What an inc, or a dec when `decrement`, does with 1.
    pub(super) fn by_one(decrement: bool) -> Self {
        if decrement {
            Arithmetic::Sub
        } else {
            Arithmetic::Add
        }
    }
}

/// What `Gen::keep_previous_flags` put away.
pub(super) struct PreviousFlags {
    set: FlagSet,
    stored: bool,
}

const _: () = assert!(
    ARITH == (CF | PF | AF | ZF | SF | OF),
    "`FlagKind::Eflags` holds them all"
);
