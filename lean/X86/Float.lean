/-!
IEEE 754 arithmetic on binary16, binary32 and binary64 as the SSE and AVX instructions do it, on
bit patterns and not on Lean's `Float`.

A finite operand is taken apart into an integer times a power of two, the operation is done exactly
on integers, and `round` is the only place that rounds: that is the standard's own definition of a
correctly rounded result. Quotients and square roots, which have no finite form, are cut off below
the bits rounding looks at, with one more bit that says whether anything was lost.

What x86 adds is which NaN comes out, the MXCSR controls and the exception flags (SDM vol. 1,
4.8, 4.9 and 11.5).
-/

namespace X86.Fp

structure Format where
  exponentBits : Nat
  fractionBits : Nat
deriving DecidableEq, Repr

def half : Format := ⟨5, 10⟩
def single : Format := ⟨8, 23⟩
def double : Format := ⟨11, 52⟩

namespace Format

abbrev width (f : Format) : Nat := 1 + f.exponentBits + f.fractionBits
def bias (f : Format) : Int := 2 ^ (f.exponentBits - 1) - 1
/-- The exponent of the smallest normal number, and of the denormals below it. -/
def minExponent (f : Format) : Int := 1 - f.bias
/-- The pattern of +infinity; a larger magnitude is a NaN. -/
def infinity (f : Format) : Nat := (2 ^ f.exponentBits - 1) <<< f.fractionBits
def signBit (f : Format) : Nat := 1 <<< (f.exponentBits + f.fractionBits)
def quietBit (f : Format) : Nat := 1 <<< (f.fractionBits - 1)

end Format

/-- Exception flags, in MXCSR's order. -/
abbrev Exceptions := BitVec 6

def invalid : Exceptions := 0x01
def denormal : Exceptions := 0x02
def divideByZero : Exceptions := 0x04
def overflow : Exceptions := 0x08
def underflow : Exceptions := 0x10
def inexact : Exceptions := 0x20

/-- `flag` if the condition holds. -/
def flagIf (condition : Bool) (flag : Exceptions) : Exceptions := if condition then flag else 0

/-- The rounding modes in the order of MXCSR.RC. -/
inductive Rounding where
  | nearest | down | up | towardZero
deriving DecidableEq, Repr

def Rounding.ofCode (code : Nat) : Rounding :=
  match code % 4 with
  | 0 => .nearest | 1 => .down | 2 => .up | _ => .towardZero

/-- What an operation takes from MXCSR. -/
structure Control where
  rounding : Rounding
  /-- DAZ: denormal operands count as zeros. -/
  denormalsAreZero : Bool
  /-- FZ: denormal results become zeros. It has no effect with the underflow exception unmasked. -/
  flushToZero : Bool
  /-- The exceptions whose masks are set. -/
  masked : Exceptions
deriving Repr

def Control.ofMxcsr (mxcsr : BitVec 32) : Control :=
  { rounding := .ofCode (mxcsr.toNat >>> 13), denormalsAreZero := mxcsr.getLsbD 6
    flushToZero := mxcsr.getLsbD 15, masked := (mxcsr >>> 7).setWidth 6 }

/-- A result with the exceptions of making it. -/
structure Outcome (w : Nat) where
  value : BitVec w
  exceptions : Exceptions := 0

/-- What a bit pattern stands for. A finite value is `±significand * 2^exponent`. -/
inductive Value where
  | nan (quiet : Bool)
  | infinite (negative : Bool)
  | finite (negative : Bool) (significand : Nat) (exponent : Int)

variable (f : Format)

def magnitude (a : BitVec f.width) : Nat := a.toNat % f.signBit
def isNegative (a : BitVec f.width) : Bool := a.toNat ≥ f.signBit
def isNaN (a : BitVec f.width) : Bool := magnitude f a > f.infinity
def isQuiet (a : BitVec f.width) : Bool := a.toNat &&& f.quietBit ≠ 0
def isSignalling (a : BitVec f.width) : Bool := isNaN f a && !isQuiet f a
def isZero (a : BitVec f.width) : Bool := magnitude f a = 0
def isDenormal (a : BitVec f.width) : Bool :=
  let m := magnitude f a
  m ≠ 0 && m < 1 <<< f.fractionBits

def valueOf (a : BitVec f.width) : Value :=
  let m := magnitude f a
  let negative := isNegative f a
  if m > f.infinity then .nan (isQuiet f a)
  else if m = f.infinity then .infinite negative
  else
    let biased := m >>> f.fractionBits
    let fraction := m % 1 <<< f.fractionBits
    if biased = 0 then .finite negative fraction (f.minExponent - f.fractionBits)
    else .finite negative (fraction + 1 <<< f.fractionBits)
      (f.minExponent - f.fractionBits + (biased - 1 : Nat))

/-- A magnitude's pattern with a sign. -/
def signed (negative : Bool) (magnitude : Nat) : BitVec f.width :=
  BitVec.ofNat _ (magnitude + if negative then f.signBit else 0)

def zero (negative : Bool) : BitVec f.width := signed f negative 0
def infinite (negative : Bool) : BitVec f.width := signed f negative f.infinity
/-- The NaN of an invalid operation, "real indefinite": negative and quiet, with no payload. -/
def defaultNaN : BitVec f.width := signed f true (f.infinity + f.quietBit)
def quieted (a : BitVec f.width) : BitVec f.width := a ||| BitVec.ofNat _ f.quietBit

/-- An operand as the operation sees it: under DAZ a denormal is a zero of its sign. -/
def operand (c : Control) (a : BitVec f.width) : BitVec f.width :=
  if c.denormalsAreZero && isDenormal f a then zero f (isNegative f a) else a

/-- `significand * 2^-places` as an integer, and whether that is not exact. -/
def roundToInteger (mode : Rounding) (negative : Bool) (significand : Nat) (places : Int) :
    Nat × Bool :=
  if places ≤ 0 then (significand <<< (-places).toNat, false)
  else
    let unit := 1 <<< places.toNat
    let below := significand >>> places.toNat
    let rest := significand % unit
    if rest = 0 then (below, false)
    else
      let up := match mode with
        | .nearest => 2 * rest > unit || (2 * rest = unit && below % 2 = 1)
        | .down => negative
        | .up => !negative
        | .towardZero => false
      (if up then below + 1 else below, true)

/-- What a result too large for the format becomes. -/
def overflowed (mode : Rounding) (negative : Bool) : BitVec f.width :=
  let toInfinity := match mode with
    | .nearest => true
    | .down => negative
    | .up => !negative
    | .towardZero => false
  signed f negative (if toInfinity then f.infinity else f.infinity - 1)

/-- The format's number for `±significand * 2^exponent`, whose significand is not zero.

With an exception unmasked the value does not matter, as it is not written, but the flags do: they
are then those of a result with an unbounded exponent (SDM vol. 1, 4.9.1.4 and 4.9.1.5). -/
def round (c : Control) (negative : Bool) (significand : Nat) (exponent : Int) :
    Outcome f.width :=
  -- 2^top ≤ value < 2^(top + 1)
  let top := exponent + significand.log2
  let fraction : Int := f.fractionBits
  let unit := max top f.minExponent - fraction
  let (rounded, lost) := roundToInteger c.rounding negative significand (unit - exponent)
  -- adding the significand, implicit bit and all, carries into the exponent where it has to
  let pattern := (unit - (f.minExponent - fraction)).toNat <<< f.fractionBits + rounded
  if pattern ≥ f.infinity then
    { value := overflowed f c.rounding negative
      exceptions := overflow ||| flagIf (lost || c.masked &&& overflow ≠ 0) inexact }
  else if top < f.minExponent then
    let (wide, wideLost) :=
      roundToInteger c.rounding negative significand (top - fraction - exponent)
    -- tininess is judged after rounding, as if the exponent had no lower bound
    let tiny := top + 1 < f.minExponent || wide < 2 <<< f.fractionBits
    if !tiny then { value := signed f negative pattern, exceptions := flagIf lost inexact }
    else if c.masked &&& underflow = 0 then
      { value := signed f negative pattern, exceptions := underflow ||| flagIf wideLost inexact }
    else if c.flushToZero then { value := zero f negative, exceptions := underflow ||| inexact }
    else { value := signed f negative pattern, exceptions := flagIf lost (underflow ||| inexact) }
  else { value := signed f negative pattern, exceptions := flagIf lost inexact }

/-- An integer times a power of two; `whenZero` is the sign of a zero. -/
def roundInt (c : Control) (whenZero : Bool) (n : Int) (exponent : Int) : Outcome f.width :=
  if n = 0 then { value := zero f whenZero } else round f c (n < 0) n.natAbs exponent

/-- The first NaN of the operands, quieted, and nothing for the denormal flag: a NaN operand comes
before it. -/
def propagate (operands : List (BitVec f.width)) : Option (Outcome f.width) :=
  (operands.find? (isNaN f)).map fun nan =>
    { value := quieted f nan, exceptions := flagIf (operands.any (isSignalling f)) invalid }

def invalidResult : Outcome f.width := { value := defaultNaN f, exceptions := invalid }

/-- An operation without a NaN or an invalid operand, which reports denormal ones. -/
def withDenormals (operands : List (BitVec f.width)) (r : Outcome f.width) : Outcome f.width :=
  { r with exceptions := r.exceptions ||| flagIf (operands.any (isDenormal f)) denormal }

def signedInt (negative : Bool) (n : Nat) : Int := if negative then -(n : Int) else n

/-- The exact sum of two finite values. -/
def exactSum (n : Bool) (m : Nat) (e : Int) (n' : Bool) (m' : Nat) (e' : Int) : Int × Int :=
  let low := min e e'
  (signedInt n (m <<< (e - low).toNat) + signedInt n' (m' <<< (e' - low).toNat), low)

/-- The sign of an exact zero sum. -/
def zeroSign (c : Control) (n n' : Bool) : Bool :=
  if n = n' then n else c.rounding = .down

def add (c : Control) (a b : BitVec f.width) : Outcome f.width :=
  let a := operand f c a
  let b := operand f c b
  match propagate f [a, b] with
  | some r => r
  | none =>
    match valueOf f a, valueOf f b with
    | .infinite n, .infinite n' =>
      if n = n' then { value := a } else invalidResult f
    | .infinite _, _ => withDenormals f [b] { value := a }
    | _, .infinite _ => withDenormals f [a] { value := b }
    | .finite n m e, .finite n' m' e' =>
      let (sum, exponent) := exactSum n m e n' m' e'
      withDenormals f [a, b] (roundInt f c (zeroSign c n n') sum exponent)
    | _, _ => invalidResult f

def negate (a : BitVec f.width) : BitVec f.width := a ^^^ BitVec.ofNat _ f.signBit

/-- A NaN operand comes out with its own sign. -/
def sub (c : Control) (a b : BitVec f.width) : Outcome f.width :=
  match propagate f [a, b] with
  | some r => r
  | none => add f c a (negate f b)

def mul (c : Control) (a b : BitVec f.width) : Outcome f.width :=
  let a := operand f c a
  let b := operand f c b
  let negative := isNegative f a != isNegative f b
  match propagate f [a, b] with
  | some r => r
  | none =>
    match valueOf f a, valueOf f b with
    | .finite _ m e, .finite _ m' e' =>
      withDenormals f [a, b] <|
        if m * m' = 0 then { value := zero f negative } else round f c negative (m * m') (e + e')
    | _, _ =>
      if isZero f a || isZero f b then invalidResult f
      else withDenormals f [a, b] { value := infinite f negative }

/-- Bits a cut-off quotient or root needs beyond the fraction, for `round` to see where it is. -/
def guardBits : Nat := 3

/-- `n` with a last bit that says that there is something below it. -/
def sticky (n : Nat) (more : Bool) : Nat := 2 * n + if more then 1 else 0

def div (c : Control) (a b : BitVec f.width) : Outcome f.width :=
  let a := operand f c a
  let b := operand f c b
  let negative := isNegative f a != isNegative f b
  match propagate f [a, b] with
  | some r => r
  | none =>
    match valueOf f a, valueOf f b with
    | .infinite _, .infinite _ => invalidResult f
    | .infinite _, _ => withDenormals f [b] { value := infinite f negative }
    | _, .infinite _ => withDenormals f [a] { value := zero f negative }
    | .finite _ m e, .finite _ m' e' =>
      if m' = 0 then
        if m = 0 then invalidResult f
        -- the division by zero comes before a denormal dividend
        else { value := infinite f negative, exceptions := divideByZero }
      else withDenormals f [a, b] <|
        if m = 0 then { value := zero f negative }
        else
          let shift := f.fractionBits + guardBits + m'.log2
          let scaled := m <<< shift
          round f c negative (sticky (scaled / m') (scaled % m' ≠ 0)) (e - e' - shift - 1)
    | _, _ => invalidResult f

/-- The largest number whose square is at most `n`, found bit by bit from the top. -/
def squareRoot (n : Nat) : Nat :=
  Nat.fold (n.log2 / 2 + 1) (init := 0) fun i _ root =>
    let next := root + 1 <<< (n.log2 / 2 - i)
    if next * next ≤ n then next else root

def sqrt (c : Control) (a : BitVec f.width) : Outcome f.width :=
  let a := operand f c a
  match propagate f [a] with
  | some r => r
  | none =>
    match valueOf f a with
    | .finite negative m e =>
      if m = 0 then { value := a }
      else if negative then invalidResult f
      else
        -- an even exponent
        let (m, e) := if e % 2 = 0 then (m, e) else (2 * m, e - 1)
        let shift := f.fractionBits + guardBits
        let scaled := m <<< (2 * shift)
        let root := squareRoot scaled
        withDenormals f [a] (round f c false (sticky root (root * root ≠ scaled)) (e / 2 - shift - 1))
    | _ => if isNegative f a then invalidResult f else { value := a }

/-- `±(a * b) ± d`, rounded once. The signs do not touch a NaN operand. -/
def fma (c : Control) (negateProduct negateAddend : Bool) (a b d : BitVec f.width) :
    Outcome f.width :=
  let a := operand f c a
  let b := operand f c b
  let d := operand f c d
  match propagate f [a, b, d] with
  | some r => r
  | none =>
    let negative := (isNegative f a != isNegative f b) != negateProduct
    let addend := if negateAddend then negate f d else d
    match valueOf f a, valueOf f b, valueOf f addend with
    | .finite _ m e, .finite _ m' e', .finite n'' m'' e'' =>
      let (sum, exponent) := exactSum negative (m * m') (e + e') n'' m'' e''
      withDenormals f [a, b, d] (roundInt f c (zeroSign c negative n'') sum exponent)
    | .finite _ _ _, .finite _ _ _, _ => withDenormals f [a, b] { value := addend }
    | _, _, third =>
      if isZero f a || isZero f b then invalidResult f
      else match third with
        | .infinite n'' => if n'' = negative then withDenormals f [a, b] { value := addend }
                           else invalidResult f
        | _ => withDenormals f [a, b, d] { value := infinite f negative }

/-! ### Comparisons -/

inductive Order where
  | less | equal | greater | unordered
deriving DecidableEq, Repr

/-- How `a` stands to `b`; the two zeros are equal. -/
def order (a b : BitVec f.width) : Order :=
  if isNaN f a || isNaN f b then .unordered
  else
    let key (x : BitVec f.width) := signedInt (isNegative f x) (magnitude f x)
    if key a < key b then .less else if key a = key b then .equal else .greater

/-- The order after DAZ, with the exceptions: a comparison that signals takes any NaN as
invalid, a quiet one only a signalling NaN. -/
def compare (c : Control) (signals : Bool) (a b : BitVec f.width) : Order × Exceptions :=
  let a := operand f c a
  let b := operand f c b
  let o := order f a b
  if o = .unordered then (o, flagIf (signals || isSignalling f a || isSignalling f b) invalid)
  else (o, flagIf (isDenormal f a || isDenormal f b) denormal)

/-- The 32 predicates of vcmpps, whose first 8 are cmpps's. -/
def predicate (code : Nat) : Order → Bool :=
  let holds (less equal greater unordered : Bool) : Order → Bool
    | .less => less | .equal => equal | .greater => greater | .unordered => unordered
  match code % 16 with
  | 0x0 => holds false true false false   -- eq
  | 0x1 => holds true false false false   -- lt
  | 0x2 => holds true true false false    -- le
  | 0x3 => holds false false false true   -- unord
  | 0x4 => holds true false true true     -- neq
  | 0x5 => holds false true true true     -- nlt
  | 0x6 => holds false false true true    -- nle
  | 0x7 => holds true true true false     -- ord
  | 0x8 => holds false true false true    -- eq_u
  | 0x9 => holds true false false true    -- nge
  | 0xa => holds true true false true     -- ngt
  | 0xb => holds false false false false
  | 0xc => holds true false true false    -- neq_o
  | 0xd => holds false true true false    -- ge
  | 0xe => holds false false true false   -- gt
  | _ => holds true true true true

/-- Whether a predicate signals on a quiet NaN; the upper 16 swap it. -/
def predicateSignals (code : Nat) : Bool :=
  let ordering := match code % 16 with
    | 0x1 | 0x2 | 0x5 | 0x6 | 0x9 | 0xa | 0xd | 0xe => true
    | _ => false
  ordering != code.testBit 4

/-- minps and maxps, which are not IEEE's: `a < b ? a : b`, so `b` comes out, as it is, for a NaN in
either and for two zeros. -/
def minimum (c : Control) (largest : Bool) (a b : BitVec f.width) : Outcome f.width :=
  let (o, exceptions) := compare f c true a b
  { value := operand f c (if o = (if largest then .greater else .less) then a else b), exceptions }

/-! ### Conversions and rounding to integers -/

/-- roundps, and vrndscaleps with a number of fraction bits to keep. The precision exception is
optional, and a denormal operand is not reported. -/
def roundToPlaces (c : Control) (mode : Rounding) (quietly : Bool) (places : Nat)
    (a : BitVec f.width) : Outcome f.width :=
  let a := operand f c a
  match propagate f [a] with
  | some r => r
  | none =>
    match valueOf f a with
    | .finite negative m e =>
      let (n, lost) := roundToInteger mode negative m (-places - e)
      let value := if !lost then a
        else if n = 0 then zero f negative
        else (round f { c with flushToZero := false } negative n (-places)).value
      { value, exceptions := flagIf (lost && !quietly) inexact }
    | _ => { value := a }

/-- vreduceps: what `roundToPlaces` takes away. -/
def reduce (c : Control) (mode : Rounding) (quietly : Bool) (places : Nat) (a : BitVec f.width) :
    Outcome f.width :=
  let a := operand f c a
  match propagate f [a] with
  | some r => r
  | none =>
    match valueOf f a with
    | .finite negative m e =>
      let (n, _) := roundToInteger mode negative m (-places - e)
      let (rest, exponent) := exactSum negative m e (!negative) n (-places)
      -- it cannot raise underflow, so FZ works with that unmasked too
      let c := { c with rounding := mode, masked := c.masked ||| underflow }
      let r := roundInt f c (mode = .down) rest exponent
      -- the difference is seldom inexact, and nothing else is reported of it
      { r with exceptions := if quietly then 0 else r.exceptions &&& inexact }
    | _ => { value := zero f false }

/-- vgetexpps: the exponent as a number of the format. -/
def exponentOf (c : Control) (a : BitVec f.width) : Outcome f.width :=
  let a := operand f c a
  match propagate f [a] with
  | some r => r
  | none =>
    match valueOf f a with
    | .finite _ m e =>
      if m = 0 then { value := infinite f true }
      else withDenormals f [a] (roundInt f c false (e + m.log2) 0)
    | _ => { value := infinite f false }

/-- vgetmantps: the significand, scaled into the interval of bits 1:0, with the sign of bits 3:2. -/
def significandOf (c : Control) (imm : Nat) (a : BitVec f.width) : Outcome f.width :=
  let a := operand f c a
  match propagate f [a] with
  | some r => r
  | none =>
    let negative := isNegative f a && !imm.testBit 2
    -- a zero is taken before the invalid sign, an infinity after it
    let refused := isNegative f a && imm.testBit 3
    match valueOf f a with
    | .finite _ m e =>
      if m = 0 then { value := (round f c negative 1 0).value }
      else if refused then invalidResult f
      else
        let top := m.log2
        let halved := match imm % 4 with
          | 0 => false
          | 1 => (e + top) % 2 = 1
          | 2 => true
          | _ => 2 * m ≥ 3 * 2 ^ top
        withDenormals f [a] (round f c negative m (-top - if halved then 1 else 0))
    | _ => if refused then invalidResult f else { value := (round f c negative 1 0).value }

/-- vscalefps: `a * 2^floor(b)`. -/
def scale (c : Control) (a b : BitVec f.width) : Outcome f.width :=
  let a := operand f c a
  let b := operand f c b
  let signalling := flagIf (isSignalling f a || isSignalling f b) invalid
  match valueOf f a, valueOf f b with
  | .nan true, .infinite negative => { value := if negative then zero f false else infinite f false }
  | .infinite _, .infinite true => invalidResult f
  | .finite n m _, .infinite negative =>
    if m = 0 ∧ !negative then invalidResult f
    else withDenormals f [a] { value := if negative then zero f n else infinite f n }
  | _, .nan _ | .nan _, _ =>
    { value := quieted f (if isNaN f a then a else b), exceptions := signalling }
  | .infinite _, _ => { value := a }
  | .finite n m e, .finite n' m' e' =>
    if m = 0 then { value := a }
    else
      let by' := signedInt n' (roundToInteger .down n' m' (-e')).1
      -- far enough out of range either way
      let limit : Int := 2 ^ (f.exponentBits + 2)
      withDenormals f [a] (round f c n m (e + max (-limit) (min limit by')))

/-- vrangeps: the smaller or larger operand, by value or by magnitude, and a choice of signs. -/
def range (c : Control) (imm : Nat) (a b : BitVec f.width) : Outcome f.width :=
  let a := operand f c a
  let b := operand f c b
  let withSign (r : BitVec f.width) : BitVec f.width :=
    let negative := match imm >>> 2 &&& 3 with
      | 0 => isNegative f a | 1 => isNegative f r | 2 => false | _ => true
    signed f negative (magnitude f r)
  if isSignalling f a then { value := quieted f a, exceptions := invalid }
  else if isSignalling f b then { value := quieted f b, exceptions := invalid }
  else if isNaN f a then { value := withSign (if isNaN f b then a else b) }
  else if isNaN f b then { value := withSign a }
  else
    let key (x : BitVec f.width) :=
      if imm.testBit 1 then (magnitude f x : Int) else signedInt (isNegative f x) (magnitude f x)
    let largest := imm.testBit 0
    let (x, y) := (key a, key b)
    -- of two that are equal, the negative one is the smaller
    let firstIsSmaller := x < y || (x = y && isNegative f a)
    withDenormals f [a, b] { value := withSign (if firstIsSmaller != largest then a else b) }

/-- The classes of vfpclassps, a bit each. -/
def classOf (c : Control) (a : BitVec f.width) : Nat :=
  let a := operand f c a
  match valueOf f a with
  | .nan quiet => if quiet then 0x01 else 0x80
  | .infinite negative => if negative then 0x10 else 0x08
  | .finite negative m _ =>
    if m = 0 then (if negative then 0x04 else 0x02)
    else (if isDenormal f a then 0x20 else 0) ||| (if negative then 0x40 else 0)

/-- vfixupimmps: the class of `a` picks one of eight responses in `table`. -/
def fixUp (c : Control) (imm : Nat) (d a : BitVec f.width) (table : Nat) : Outcome f.width :=
  let a := operand f c a
  let one := f.bias.toNat <<< f.fractionBits
  let token := match valueOf f a with
    | .nan true => 0
    | .nan false => 1
    | .infinite negative => if negative then 4 else 5
    | .finite negative m _ =>
      if m = 0 then 2 else if a.toNat = one then 3 else if negative then 6 else 7
  let exceptions := match token with
    | 1 => flagIf (imm.testBit 4) invalid
    | 2 => flagIf (imm.testBit 0) divideByZero ||| flagIf (imm.testBit 1) invalid
    | 3 => flagIf (imm.testBit 2) divideByZero ||| flagIf (imm.testBit 3) invalid
    | 4 => flagIf (imm.testBit 5) invalid
    | 5 => flagIf (imm.testBit 7) invalid
    | 6 => flagIf (imm.testBit 6) invalid
    | _ => 0
  let nearest := { c with rounding := .nearest }
  let value := match table >>> (4 * token) % 16 with
    | 0x0 => d
    | 0x1 => a
    -- the quiet NaN of a number is what setting its bits makes of it
    | 0x2 => a ||| signed f false (f.infinity + f.quietBit)
    | 0x3 => defaultNaN f
    | 0x4 => infinite f true
    | 0x5 => infinite f false
    | 0x6 => infinite f (isNegative f a)
    | 0x7 => zero f true
    | 0x8 => zero f false
    | 0x9 => signed f true one
    | 0xa => signed f false one
    | 0xb => (round f nearest false 1 (-1)).value
    | 0xc => (round f nearest false 90 0).value
    -- pi / 2 with more bits than a double has
    | 0xd => (round f nearest false 0x3243f6a8885a308d313198a2e037073 (-121)).value
    | 0xe => signed f false (f.infinity - 1)
    | _ => signed f true (f.infinity - 1)
  { value, exceptions }

/-- To an integer of `n` bits. One that does not fit is 80..00h, or all ones if unsigned. -/
def toInteger (c : Control) (mode : Rounding) (isSigned : Bool) (n : Nat) (a : BitVec f.width) :
    Outcome n :=
  let outside : Outcome n :=
    { value := if isSigned then BitVec.twoPow n (n - 1) else -1, exceptions := invalid }
  match valueOf f (operand f c a) with
  | .finite negative m e =>
    let (r, lost) := roundToInteger mode negative m (-e)
    let r := signedInt negative r
    let (low, high) : Int × Int := if isSigned then (-(2 ^ (n - 1)), 2 ^ (n - 1)) else (0, 2 ^ n)
    if low ≤ r ∧ r < high then { value := BitVec.ofInt n r, exceptions := flagIf lost inexact }
    else outside
  | _ => outside

def ofInteger (c : Control) (n : Int) : Outcome f.width := roundInt f c false n 0

/-- To another format. A NaN keeps its sign and the top of its payload. -/
def convert (to : Format) (c : Control) (a : BitVec f.width) : Outcome to.width :=
  let a := operand f c a
  match valueOf f a with
  | .nan quiet =>
    let payload := magnitude f a % 1 <<< f.fractionBits
    let payload := payload <<< to.fractionBits >>> f.fractionBits
    { value := signed to (isNegative f a) (to.infinity + (payload ||| to.quietBit))
      exceptions := flagIf (!quiet) invalid }
  | .infinite negative => { value := infinite to negative }
  | .finite negative m e =>
    let r := if m = 0 then { value := zero to negative } else round to c negative m e
    { r with exceptions := r.exceptions ||| flagIf (isDenormal f a) denormal }

end X86.Fp
