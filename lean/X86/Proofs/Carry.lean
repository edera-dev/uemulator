import X86.Step
import Std.Tactic.BVDecide

/-!
The flag formulas of `Alu.add` and `Alu.sub` against definitions a reader can check by eye, for
all inputs. The corpus says the formulas are what a processor computes, at the inputs it was given;
these say what the formulas mean at every other one.

`bv_decide` reduces each statement to SAT and checks the solver's certificate with a verified
checker, run as compiled code: the proofs depend on the axiom `Lean.ofReduceBool`.
-/

namespace X86.Alu
open X86

/-- `k` holds the carry into each bit of `a + b + carry`: the carry in at bit 0, and at each bit
above it the majority of the three bits below. This is a ripple-carry adder. -/
def IsCarryChain {w : Nat} (a b k : BitVec w) (carry : Bool) : Prop :=
  k = (a &&& b ||| a &&& k ||| b &&& k) <<< 1 ||| ofBool carry

/-- The carry out of the top bit. -/
def carryOut {w : Nat} (a b k : BitVec w) : Bool := (a &&& b ||| a &&& k ||| b &&& k).msb

/-- What the SDM says of an addition's flags, in terms of carries: CF is the carry out of the top
bit, AF the one out of bit 3, and OF whether the carries into and out of the top bit differ. -/
def AddIsCarryChain (w : Nat) : Prop :=
  ∀ (f : Flags) (a b k : BitVec w) (carry : Bool), IsCarryChain a b k carry →
    (add f a b carry).1 = a ^^^ b ^^^ k
    ∧ (add f a b carry).2.cf = some (carryOut a b k)
    ∧ (add f a b carry).2.af = some (k.getLsbD 4)
    ∧ (add f a b carry).2.of = some (k.msb ^^ carryOut a b k)

theorem add_is_carry_chain_8 : AddIsCarryChain 8 := by
  intro f a b k carry
  simp only [IsCarryChain, carryOut, add, withResult, ofBool, Option.some.injEq]
  bv_decide

theorem add_is_carry_chain_16 : AddIsCarryChain 16 := by
  intro f a b k carry
  simp only [IsCarryChain, carryOut, add, withResult, ofBool, Option.some.injEq]
  bv_decide

theorem add_is_carry_chain_32 : AddIsCarryChain 32 := by
  intro f a b k carry
  simp only [IsCarryChain, carryOut, add, withResult, ofBool, Option.some.injEq]
  bv_decide

theorem add_is_carry_chain_64 : AddIsCarryChain 64 := by
  intro f a b k carry
  simp only [IsCarryChain, carryOut, add, withResult, ofBool, Option.some.injEq]
  bv_decide

/-- The chain exists, so the theorems above are about something. -/
theorem carry_chain_exists (a b : BitVec 64) (carry : Bool) :
    IsCarryChain a b (a ^^^ b ^^^ (a + b + ofBool carry)) carry := by
  simp only [IsCarryChain, ofBool]
  bv_decide

/-- A subtraction is an addition of the complement, with the carries read as borrows. -/
theorem sub_is_add_complement (f : Flags) (a b : BitVec 64) (borrow : Bool) :
    (sub f a b borrow).1 = (add f a (~~~b) !borrow).1
    ∧ (sub f a b borrow).2.cf = (add f a (~~~b) !borrow).2.cf.map (!·)
    ∧ (sub f a b borrow).2.af = (add f a (~~~b) !borrow).2.af.map (!·)
    ∧ (sub f a b borrow).2.of = (add f a (~~~b) !borrow).2.of := by
  simp only [sub, add, withResult, ofBool, Option.map_some, Option.some.injEq]
  bv_decide

/-- add then adc is one addition of twice the width: result, CF and OF. -/
theorem add_adc_is_wide_add (f g : Flags) (aHigh aLow bHigh bLow : BitVec 64) (carry : Bool)
    (h : (add f aLow bLow false).2.cf = some carry) :
    (add g aHigh bHigh carry).1 ++ (add f aLow bLow false).1
      = (aHigh ++ aLow) + (bHigh ++ bLow)
    ∧ (add g aHigh bHigh carry).2.cf = (add g (aHigh ++ aLow) (bHigh ++ bLow) false).2.cf
    ∧ (add g aHigh bHigh carry).2.of = (add g (aHigh ++ aLow) (bHigh ++ bLow) false).2.of := by
  simp only [add, withResult, ofBool, Option.some.injEq] at h ⊢
  subst h
  bv_decide

end X86.Alu
