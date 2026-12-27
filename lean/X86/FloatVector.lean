import X86.Float

/-! The floating-point operations as the vector instructions name them, one element at a time. -/

namespace X86.Fp

/-- Whether a multiply-add adds or subtracts its addend. -/
inductive Addend where
  | plus | minus
  /-- fmaddsub: subtracted in the even elements. -/
  | evenMinus
  /-- fmsubadd. -/
  | oddMinus
deriving DecidableEq, Repr

/-- The orders of a multiply-add's operands: 132 multiplies the first by the third and adds the
second. They also give the order in which a NaN is looked for. -/
inductive FmaOrder where
  | o132 | o213 | o231
deriving DecidableEq, Repr

/-- An operation on the elements of the same number. The ones with a single source take `b`. -/
inductive Op where
  | add | sub | mul | div
  /-- addsubps: subtracts in the even elements. -/
  | addSub
  | minimum | maximum
  | sqrt
  /-- All ones where the predicate holds. -/
  | compare (code : Nat)
  /-- roundps and its immediate; in vrndscaleps's its high digit keeps that many fraction bits. -/
  | round (imm : Nat)
  /-- vreduceps, vgetexpps, vgetmantps, vscalefps, vrangeps and vfixupimmps. -/
  | reduce (imm : Nat)
  | exponent
  | significand (imm : Nat)
  | scale
  | range (imm : Nat)
  | fixUp (imm : Nat)
  | fma (order : FmaOrder) (negateProduct : Bool) (addend : Addend)
deriving DecidableEq, Repr

/-- The rounding an immediate asks for: its own, or MXCSR's. -/
def immediateRounding (c : Control) (imm : Nat) : Rounding :=
  if imm.testBit 2 then c.rounding else .ofCode imm

/-- Element `index` of the result, from the elements of the destination and the two sources. -/
def Op.eval (op : Op) (f : Format) (c : Control) (index : Nat) (d a b : BitVec f.width) :
    Outcome f.width :=
  match op with
  | .add => Fp.add f c a b
  | .sub => Fp.sub f c a b
  | .mul => Fp.mul f c a b
  | .div => Fp.div f c a b
  | .addSub => if index % 2 = 0 then Fp.sub f c a b else Fp.add f c a b
  | .minimum => Fp.minimum f c false a b
  | .maximum => Fp.minimum f c true a b
  | .sqrt => Fp.sqrt f c b
  | .compare code =>
    let (o, exceptions) := Fp.compare f c (predicateSignals code) a b
    { value := if predicate code o then -1 else 0, exceptions }
  | .round imm => roundToPlaces f c (immediateRounding c imm) (imm.testBit 3) (imm >>> 4) b
  | .reduce imm => Fp.reduce f c (immediateRounding c imm) (imm.testBit 3) (imm >>> 4) b
  | .exponent => Fp.exponentOf f c b
  | .significand imm => Fp.significandOf f c imm b
  | .scale => Fp.scale f c a b
  | .range imm => Fp.range f c imm a b
  | .fixUp imm => Fp.fixUp f c imm d a b.toNat
  | .fma order negateProduct addend =>
    let negateAddend := match addend with
      | .plus => false | .minus => true
      | .evenMinus => index % 2 = 0 | .oddMinus => index % 2 = 1
    match order with
    | .o132 => Fp.fma f c negateProduct negateAddend d b a
    | .o213 => Fp.fma f c negateProduct negateAddend a d b
    | .o231 => Fp.fma f c negateProduct negateAddend a b d

/-- What a conversion converts. -/
inductive Element where
  | float (f : Format)
  | integer (signed : Bool) (bits : Nat)
deriving DecidableEq, Repr

def Element.bits : Element → Nat
  | .float f => f.width
  | .integer _ bits => bits

/-- An element in the low end of 64 bits, to another there. -/
def convertElement (source target : Element) (c : Control) (a : BitVec 64) : Outcome 64 :=
  let widen {w : Nat} (r : Outcome w) : Outcome 64 := { r with value := r.value.setWidth 64 }
  match source, target with
  | .float f, .float to =>
    -- the conversions of halves have no use for DAZ and FZ, nor report a denormal half
    let fromHalf := f = half
    let c := { c with denormalsAreZero := c.denormalsAreZero && !fromHalf
                      flushToZero := c.flushToZero && to ≠ half }
    let r := convert f to c (a.setWidth _)
    widen { r with exceptions := if fromHalf then r.exceptions &&& ~~~denormal else r.exceptions }
  | .float f, .integer isSigned n => widen (toInteger f c c.rounding isSigned n (a.setWidth _))
  | .integer isSigned n, .float to =>
    let a := a.setWidth n
    widen (ofInteger to c (if isSigned then a.toInt else a.toNat))
  | .integer _ _, .integer _ _ => { value := a }

end X86.Fp
