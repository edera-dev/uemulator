import X86.Step
import Std.Tactic.BVDecide

/-!
What a conditional jump after a compare decides, for all inputs. The SDM names the conditions
("below", "less") and defines them by flags; that the two agree is a theorem.
-/

namespace X86.Alu
open X86

/-- The conditions after `cmp a, b`, as comparisons of `a` and `b`. -/
def CompareDecides (w : Nat) : Prop :=
  ∀ (f : Flags) (a b : BitVec w),
    let after := (sub f a b false).2
    Condition.holds .e after = some (a == b)
    ∧ Condition.holds .b after = some (a.ult b)
    ∧ Condition.holds .be after = some (a.ule b)
    ∧ Condition.holds .a after = some (b.ult a)
    ∧ Condition.holds .l after = some (a.slt b)
    ∧ Condition.holds .le after = some (a.sle b)
    ∧ Condition.holds .g after = some (b.slt a)
    ∧ Condition.holds .ge after = some (b.sle a)

theorem compare_decides_8 : CompareDecides 8 := by
  intro f a b
  simp only [Condition.holds, sub, withResult, isZero, ofBool, Option.bind_eq_bind,
    Option.bind_some, Option.pure_def, Option.some.injEq]
  bv_decide

theorem compare_decides_16 : CompareDecides 16 := by
  intro f a b
  simp only [Condition.holds, sub, withResult, isZero, ofBool, Option.bind_eq_bind,
    Option.bind_some, Option.pure_def, Option.some.injEq]
  bv_decide

theorem compare_decides_32 : CompareDecides 32 := by
  intro f a b
  simp only [Condition.holds, sub, withResult, isZero, ofBool, Option.bind_eq_bind,
    Option.bind_some, Option.pure_def, Option.some.injEq]
  bv_decide

theorem compare_decides_64 : CompareDecides 64 := by
  intro f a b
  simp only [Condition.holds, sub, withResult, isZero, ofBool, Option.bind_eq_bind,
    Option.bind_some, Option.pure_def, Option.some.injEq]
  bv_decide

/-- No condition of a jump after a compare depends on an undefined flag, but one after a `test`
or an `and` can: AF is never part of a condition, so none does. -/
theorem logic_defines_conditions {w : Nat} (f : Flags) (r : BitVec w) (c : Condition) :
    ((Condition.holds c (logic f r).2).isSome) = true := by
  cases c <;> rfl

/-- A shift by two or more leaves OF open, and with it the signed conditions. -/
theorem shift_leaves_signed_open (f : Flags) (a : BitVec 64) :
    Condition.holds .l (shl f a 2).2 = none := by
  rfl

end X86.Alu
