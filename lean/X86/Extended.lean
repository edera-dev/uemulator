import X86.Float

/-!
The x87's arithmetic on its 80-bit format (SDM vol. 1, 4.8, 8.2 and 8.5).

It differs from the vector formats' (`Float.lean`) in four ways: the integer bit is written out,
so there are encodings that stand for nothing; the control word has a precision, to which sums,
products, quotients and roots are rounded; another NaN comes out of two; and an overflow or
underflow that is not masked gives a result with its exponent moved into range.
-/

namespace X86

/-- Sign, 15 bits of exponent, and 64 of significand with the integer bit on top. -/
abbrev Extended := BitVec 80

namespace Extended

open Fp (Exceptions Rounding Order invalid denormal divideByZero overflow underflow inexact flagIf)

def bias : Int := 16383
def minExponent : Int := 1 - bias
def maxExponent : Int := bias
def specialExponent : Nat := 0x7fff
def integerBit : Nat := 1 <<< 63
def quietBit : Nat := 1 <<< 62
/-- What an unmasked overflow or underflow moves the exponent by. -/
def wrap : Int := 24576

/-- What an operation takes from the control word. -/
structure Control where
  rounding : Rounding
  /-- Bits of a significand: 24, 53 or 64. -/
  precision : Nat
  masked : Exceptions

/-- The reserved precision 1 is what the processors measured do with it: 64 bits. -/
def Control.ofWord (control : BitVec 16) : Control :=
  { rounding := .ofCode (control.toNat >>> 10)
    precision := match control.toNat >>> 8 % 4 with | 0 => 24 | 2 => 53 | _ => 64
    masked := control.setWidth 6 }

/-- A result, the exceptions of making it, and whether rounding made it larger, for C1. -/
structure Outcome (w : Nat) where
  value : BitVec w
  exceptions : Exceptions := 0
  up : Bool := false

inductive Value where
  /-- Unnormals, pseudo-infinities and pseudo-NaNs, which only the 8087 and 80287 took. -/
  | unsupported
  | nan (quiet : Bool)
  | infinite (negative : Bool)
  | finite (negative : Bool) (significand : Nat) (exponent : Int)

def pack (negative : Bool) (exponent significand : Nat) : Extended :=
  BitVec.ofNat 80 (((if negative then 0x8000 else 0) + exponent) <<< 64 + significand)

def isNegative (a : Extended) : Bool := a.msb
def exponentField (a : Extended) : Nat := (a.toNat >>> 64) % 0x8000
def significand (a : Extended) : Nat := a.toNat % 2 ^ 64

/-- Exponent field 0 weighs as much as 1, with the integer bit set (a pseudo-denormal) or not. -/
def valueOf (a : Extended) : Value :=
  let e := exponentField a
  let m := significand a
  if e ≠ 0 ∧ m < integerBit then .unsupported
  else if e = specialExponent then
    if m = integerBit then .infinite (isNegative a) else .nan (m &&& quietBit ≠ 0)
  else .finite (isNegative a) m ((max e 1 : Nat) - bias - 63)

def isDenormal (a : Extended) : Bool := exponentField a = 0 && significand a ≠ 0

def zero (negative : Bool) : Extended := pack negative 0 0
def infinite (negative : Bool) : Extended := pack negative specialExponent integerBit
/-- The NaN of an invalid operation. -/
def indefinite : Extended := pack true specialExponent (integerBit + quietBit)
def quieted (a : Extended) : Extended := a ||| BitVec.ofNat 80 quietBit
def negate (a : Extended) : Extended := a ^^^ BitVec.twoPow 80 79

/-- `±m * 2^e` in the register format, which has to have it. `m` may be 2^64, of a number rounded up to
a power of two. -/
def ofParts (negative : Bool) (m : Nat) (e : Int) : Extended :=
  if m = 0 then zero negative
  else
    let field := e + m.log2 + bias
    if field ≥ 1 then pack negative field.toNat (m <<< (63 - m.log2) >>> (m.log2 - 63))
    else pack negative 0 (m <<< (e - (minExponent - 63)).toNat)

def ofInt (n : Int) : Extended := ofParts (n < 0) n.natAbs 0

/-! ### Rounding -/

/-- `m * 2^-places` as an integer, whether something was lost, and whether it grew. -/
def cut (mode : Rounding) (negative : Bool) (m : Nat) (places : Int) : Nat × Bool × Bool :=
  let (n, lost) := Fp.roundToInteger mode negative m places
  (n, lost, lost && n ≠ m >>> places.toNat)

/-- A rounded magnitude: `n * 2^unit`, infinity, or the format's largest number. -/
inductive Rounded where
  | finite (n : Nat) (unit : Int)
  | infinite
  | largest

/-- `±m * 2^e`, whose `m` is not zero, in a format with `bits` bits of significand and normal
exponents from `low` to `high`. Tininess is judged after rounding. A result of a register wraps where
an exception is not masked; one of fscale that is still out of range is infinity or zero then,
whatever the rounding. -/
def round (low high : Int) (bits : Nat) (wraps : Bool) (c : Control) (negative : Bool) (m : Nat)
    (e : Int) : Rounded × Exceptions × Bool :=
  let top := e + m.log2
  -- as if there were no bounds on the exponent
  let unit := top - (bits - 1 : Nat)
  let (n, lost, up) := cut c.rounding negative m (unit - e)
  let after := if n = 2 ^ bits then top + 1 else top
  let wrapped (flag : Exceptions) (unit : Int) : Rounded × Exceptions × Bool :=
    (.finite n unit, flag ||| flagIf lost inexact, up)
  if after > high then
    if wraps && c.masked &&& overflow = 0 then
      if after - wrap ≤ high then wrapped overflow (unit - wrap)
      else (.infinite, overflow ||| inexact, true)
    else
      let toInfinity := match c.rounding with
        | .nearest => true | .down => negative | .up => !negative | .towardZero => false
      (if toInfinity then .infinite else .largest, overflow ||| inexact, toInfinity)
  else if after < low && wraps && c.masked &&& underflow = 0 then
    if top + wrap ≥ low then wrapped underflow (unit + wrap)
    else (.finite 0 unit, underflow ||| inexact, false)
  else
    let unit := max top low - (bits - 1 : Nat)
    let (n, lost, up) := cut c.rounding negative m (unit - e)
    let tiny := after < low && (lost || c.masked &&& underflow = 0)
    (.finite n unit, flagIf lost inexact ||| flagIf tiny underflow, up)

/-- Rounds to a register, to `bits` bits. -/
def roundTo (bits : Nat) (c : Control) (negative : Bool) (m : Nat) (e : Int) : Outcome 80 :=
  let (rounded, exceptions, up) := round minExponent maxExponent bits true c negative m e
  let value := match rounded with
    | .finite n unit => ofParts negative n unit
    | .infinite => infinite negative
    | .largest => pack negative (specialExponent - 1) (2 ^ 64 - 2 ^ (64 - bits))
  { value, exceptions, up }

/-! ### Operations

They are given for numbers and infinities; `operate` has the rest. -/

def invalidResult : Outcome 80 := { value := indefinite, exceptions := invalid }

/-- A quiet NaN comes before a signalling one, then the larger significand, then the positive. -/
def choose (a b : Extended) : Extended :=
  match valueOf a, valueOf b with
  | .nan quiet, .nan quiet' =>
    if quiet ≠ quiet' then (if quiet then a else b)
    else if significand a > significand b then a
    else if significand a < significand b then b
    else if isNegative a then b else a
  | .nan _, _ => a
  | _, _ => b

/-- An operation on numbers and infinities made one on all operands. `loadedDenormal` says that an
operand was denormal in memory, which the register format may not show. A denormal operand is not
reported with an invalid one or a division by zero. -/
def operate (loadedDenormal : Bool) (operands : List Extended) (f : Unit → Outcome 80) :
    Outcome 80 :=
  let values := operands.map valueOf
  if values.any (· matches .unsupported) then invalidResult
  else if values.any (· matches .nan _) then
    { value := quieted (operands.foldl choose (operands.headD 0))
      exceptions := flagIf (values.any (· matches .nan false)) invalid }
  else
    let r := f ()
    if r.exceptions &&& (invalid ||| divideByZero) ≠ 0 then r
    else { r with exceptions := r.exceptions |||
                    flagIf (loadedDenormal || operands.any isDenormal) denormal }

inductive ArithmeticOp where
  | add | mul | sub | div
deriving DecidableEq, Repr

def add (c : Control) (a b : Extended) : Outcome 80 :=
  match valueOf a, valueOf b with
  | .infinite n, .infinite n' => if n = n' then { value := a } else invalidResult
  | .infinite _, _ => { value := a }
  | _, .infinite _ => { value := b }
  | .finite n m e, .finite n' m' e' =>
    let (sum, exponent) := Fp.exactSum n m e n' m' e'
    if sum = 0 then
      { value := zero (if m = 0 ∧ m' = 0 ∧ n = n' then n else c.rounding = .down) }
    else roundTo c.precision c (sum < 0) sum.natAbs exponent
  | _, _ => invalidResult

def mul (c : Control) (a b : Extended) : Outcome 80 :=
  let negative := isNegative a != isNegative b
  match valueOf a, valueOf b with
  | .finite _ m e, .finite _ m' e' =>
    if m * m' = 0 then { value := zero negative }
    else roundTo c.precision c negative (m * m') (e + e')
  | .finite _ 0 _, _ | _, .finite _ 0 _ => invalidResult
  | _, _ => { value := infinite negative }

/-- A quotient's or root's bits that `round` needs beyond the 64 it may keep. -/
def guardedBits : Nat := 67

def div (c : Control) (a b : Extended) : Outcome 80 :=
  let negative := isNegative a != isNegative b
  match valueOf a, valueOf b with
  | .infinite _, .infinite _ | .finite _ 0 _, .finite _ 0 _ => invalidResult
  | .infinite _, _ => { value := infinite negative }
  | _, .infinite _ => { value := zero negative }
  | .finite _ m e, .finite _ m' e' =>
    if m' = 0 then { value := infinite negative, exceptions := divideByZero }
    else if m = 0 then { value := zero negative }
    else
      let shift := guardedBits + m'.log2
      let scaled := m <<< shift
      roundTo c.precision c negative (Fp.sticky (scaled / m') (scaled % m' ≠ 0))
        (e - e' - (shift + 1 : Nat))
  | _, _ => invalidResult

/-- `a op b` with every operand. -/
def arithmetic (c : Control) (op : ArithmeticOp) (loadedDenormal : Bool) (a b : Extended) :
    Outcome 80 :=
  operate loadedDenormal [a, b] fun () =>
    match op with
    | .add => add c a b
    | .sub => add c a (negate b)
    | .mul => mul c a b
    | .div => div c a b

def sqrt (c : Control) (a : Extended) : Outcome 80 :=
  operate false [a] fun () =>
    match valueOf a with
    | .finite negative m e =>
      if m = 0 then { value := a }
      else if negative then invalidResult
      else
        let (m, e) := if e % 2 = 0 then (m, e) else (2 * m, e - 1)
        let scaled := m <<< (2 * guardedBits)
        let root := Fp.squareRoot scaled
        roundTo c.precision c false (Fp.sticky root (root * root ≠ scaled))
          (e / 2 - (guardedBits + 1 : Nat))
    | _ => if isNegative a then invalidResult else { value := a }

/-- frndint, which the precision does not touch. -/
def roundToIntegral (c : Control) (a : Extended) : Outcome 80 :=
  operate false [a] fun () =>
    match valueOf a with
    | .finite negative m e =>
      let (n, lost, up) := cut c.rounding negative m (-e)
      if lost then { value := ofParts negative n 0, exceptions := inexact, up } else { value := a }
    | _ => { value := a }

/-- Every exponent this far out is one that overflows or underflows. -/
def scaleLimit : Nat := 0x10000

/-- fscale: `a` times two to the integer part of `b`. -/
def scale (c : Control) (a b : Extended) : Outcome 80 :=
  operate false [a, b] fun () =>
    match valueOf a, valueOf b with
    | .finite _ 0 _, .infinite false | .infinite _, .infinite true => invalidResult
    | .finite _ 0 _, _ | .infinite _, _ => { value := a }
    | _, .infinite negative => { value := if negative then zero a.msb else infinite a.msb }
    | .finite negative m e, .finite negative' m' e' =>
      let count := min scaleLimit (Fp.roundToInteger .towardZero false m' (-e')).1
      roundTo 64 c negative m (e + Fp.signedInt negative' count)
    | _, _ => invalidResult

/-- fxtract: the exponent, and the significand between 1 and 2 with the sign. -/
def extract (a : Extended) : Outcome 80 × Extended :=
  let exponent := operate false [a] fun () =>
    match valueOf a with
    | .finite _ m e =>
      if m = 0 then { value := infinite true, exceptions := divideByZero }
      else { value := ofInt (e + m.log2) }
    | _ => { value := infinite false }
  let significand := match valueOf a with
    | .finite negative m _ => ofParts negative m (-(m.log2 : Int))
    | .infinite _ => a
    | _ => exponent.value
  (exponent, significand)

/-- How far apart the exponents of fprem's operands have to be for it to take more than one step,
of a size that is up to the processor. -/
def partialRemainder : Int := 64

/-- fprem, or fprem1 with a quotient rounded to nearest: the remainder with the quotient, or `none`
for a step that is not the last. The remainder is exact. -/
def remainder (nearest : Bool) (a b : Extended) : Option (Outcome 80 × Nat) :=
  let whole (r : Outcome 80) := some (r, 0)
  match valueOf a, valueOf b with
  | .finite negative m e, .finite _ m' e' =>
    if m' = 0 then whole (operate false [a, b] fun () => invalidResult)
    else if m = 0 then whole (operate false [a, b] fun () => { value := a })
    else if e + m.log2 - (e' + m'.log2) ≥ partialRemainder then none
    else
      let low := min e e'
      let (n, d) := (m <<< (e - low).toNat, m' <<< (e' - low).toNat)
      let (q, rest) := (n / d, n % d)
      let (q, rest, negative') :=
        if nearest && (2 * rest > d || (2 * rest = d && q % 2 = 1)) then (q + 1, d - rest, !negative)
        else (q, rest, negative)
      let value := ofParts (if rest = 0 then negative else negative') rest low
      some (operate false [a, b] fun () => { value }, q)
  | .infinite _, _ => whole (operate false [a, b] fun () => invalidResult)
  -- a pseudo-denormal comes out as the normal number it is
  | .finite negative m e, .infinite _ =>
    whole (operate false [a, b] fun () => { value := ofParts negative m e })
  | _, _ => whole (operate false [a, b] fun () => { value := a })

/-- The order and what comparing raises: a quiet comparison takes only a signalling NaN or an
encoding that is no number as invalid. -/
def compare (quiet loadedDenormal : Bool) (a b : Extended) : Order × Exceptions :=
  match valueOf a, valueOf b with
  | .unsupported, _ | _, .unsupported => (.unordered, invalid)
  | .nan q, .nan q' => (.unordered, flagIf (!quiet || !q || !q') invalid)
  | .nan q, _ | _, .nan q => (.unordered, flagIf (!quiet || !q) invalid)
  | a', b' =>
    let ofSign (n : Int) : Order := if n < 0 then .less else if n = 0 then .equal else .greater
    let side (n : Bool) : Int := if n then -1 else 1
    let order := match a', b' with
      | .infinite n, .infinite n' => ofSign (side n - side n')
      | .infinite n, _ => ofSign (side n)
      | _, .infinite n => ofSign (-side n)
      | .finite n m e, .finite n' m' e' => ofSign (Fp.exactSum n m e (!n') m' e').1
      | _, _ => .unordered
    (order, flagIf (loadedDenormal || isDenormal a || isDenormal b) denormal)

/-! ### Conversions -/

/-- A single or double as a register has it, exactly, and whether it was denormal. -/
def ofFloat (f : Fp.Format) (a : BitVec f.width) : Extended × Bool :=
  let negative := Fp.isNegative f a
  match Fp.valueOf f a with
  | .nan _ => (pack negative specialExponent
      (integerBit + (Fp.magnitude f a % 1 <<< f.fractionBits) <<< (63 - f.fractionBits)), false)
  | .infinite _ => (infinite negative, false)
  | .finite _ m e => (ofParts negative m e, Fp.isDenormal f a)

/-- fld of a single or double. -/
def load (f : Fp.Format) (a : BitVec f.width) : Outcome 80 :=
  let (value, isDenormal) := ofFloat f a
  if Fp.isSignalling f a then { value := quieted value, exceptions := invalid }
  else { value, exceptions := flagIf isDenormal denormal }

/-- fst of a single or double. A denormal in the register is not reported. -/
def store (f : Fp.Format) (c : Control) (a : Extended) : Outcome f.width :=
  match valueOf a with
  | .unsupported => { value := Fp.defaultNaN f, exceptions := invalid }
  | .nan quiet =>
    { value := Fp.signed f (isNegative a)
        (f.infinity + (significand (quieted a) - integerBit) >>> (63 - f.fractionBits))
      exceptions := flagIf (!quiet) invalid }
  | .infinite negative => { value := Fp.infinite f negative }
  | .finite negative 0 _ => { value := Fp.zero f negative }
  | .finite negative m e =>
    let (rounded, exceptions, up) :=
      round f.minExponent f.bias (f.fractionBits + 1) false c negative m e
    let exactly : Fp.Control :=
      { rounding := .nearest, denormalsAreZero := false, flushToZero := false, masked := -1 }
    let value := match rounded with
      | .finite 0 _ => Fp.zero f negative
      | .finite n unit => (Fp.round f exactly negative n unit).value
      | .infinite => Fp.infinite f negative
      | .largest => Fp.signed f negative (f.infinity - 1)
    { value, exceptions, up }

/-- fist: a signed integer of `w` bits, and the smallest one for what does not fit. -/
def toInteger (mode : Rounding) (w : Nat) (a : Extended) : Outcome w :=
  let bad : Outcome w := { value := BitVec.intMin w, exceptions := invalid }
  match valueOf a with
  | .finite negative m e =>
    let (n, lost, up) := cut mode negative m (-e)
    if n > 2 ^ (w - 1) - (if negative then 0 else 1) then bad
    else { value := BitVec.ofInt w (Fp.signedInt negative n), exceptions := flagIf lost inexact, up }
  | _ => bad

/-- Eighteen decimal digits, two to a byte. -/
def digits : Nat → Nat → Nat
  | 0, _ => 0
  | count + 1, n => n % 10 + 16 * digits count (n / 10)

def decimalDigits : Nat := 18
/-- What fbstp stores for what does not fit. -/
def decimalIndefinite : BitVec 80 := 0xffffc000000000000000

def toDecimal (mode : Rounding) (a : Extended) : Outcome 80 :=
  let bad : Outcome 80 := { value := decimalIndefinite, exceptions := invalid }
  match valueOf a with
  | .finite negative m e =>
    let (n, lost, up) := cut mode negative m (-e)
    if n ≥ 10 ^ decimalDigits then bad
    else { value := BitVec.ofNat 80 (digits decimalDigits n + if negative then 0x80 <<< 72 else 0)
           exceptions := flagIf lost inexact, up }
  | _ => bad

/-- fbld's operand, unless one of its digits is none. -/
def ofDecimal (a : BitVec 80) : Option Extended := do
  let n ← (List.range decimalDigits).foldrM (init := 0) fun i n =>
    let digit := a.toNat >>> (4 * i) % 16
    if digit > 9 then none else some (10 * n + digit)
  return ofParts a.msb n 0

/-! ### Functions that no format has exactly -/

/-- What is certain of fsin and the others. -/
inductive Approximation where
  /-- The result, and the second one of the functions that push one. -/
  | known (r : Outcome 80) (second : Extended)
  /-- Results that are up to the processor in their last bits (SDM vol. 1, 8.3.10), and with them
  C1 and the `possible` exceptions. -/
  | open (certain : Exceptions) (possible : Exceptions := underflow ||| inexact)
  /-- An operand the function does not take, which it leaves as it is. -/
  | outOfRange (exceptions : Exceptions)

/-- Whether a number is `2^n` or more in magnitude. -/
def atLeast (n : Int) (m : Nat) (e : Int) : Bool := m ≠ 0 && e + m.log2 ≥ n

def one : Extended := ofInt 1

/-- fsin, fcos, fsincos and fptan of `x`; `atZero` is what they are of a zero. -/
def trigonometric (x : Extended) (atZero second : Extended) : Approximation :=
  match valueOf x with
  | .finite _ m e =>
    if m = 0 then .known { value := atZero } second
    else if atLeast 63 m e then .outOfRange 0
    else .open (inexact ||| flagIf (isDenormal x) denormal)
  | _ =>
    let r := operate false [x] fun () => invalidResult
    .known r r.value

/-- f2xm1. -/
def powerLessOne (x : Extended) : Approximation :=
  match valueOf x with
  | .finite _ m _ =>
    if m = 0 then .known { value := x } x else .open (flagIf (isDenormal x) denormal)
  | .infinite negative => .known { value := if negative then negate one else x } x
  | _ => .known (operate false [x] fun () => invalidResult) x

/-- fpatan: the angle of the point (x, y). -/
def arctangent (x y : Extended) : Approximation :=
  let zeroAngle : Approximation :=
    .known (operate false [x, y] fun () => { value := zero (isNegative y) }) x
  let angle : Approximation := .open (inexact ||| flagIf (isDenormal x || isDenormal y) denormal)
  match valueOf x, valueOf y with
  | .finite _ _ _, .finite _ m' _ => if m' = 0 && !isNegative x then zeroAngle else angle
  | .infinite negative, .finite _ _ _ => if negative then angle else zeroAngle
  | .finite _ _ _, .infinite _ | .infinite _, .infinite _ => angle
  | _, _ => .known (operate false [x, y] fun () => invalidResult) x

/-- The exceptions of y times a logarithm, which is below 2^15 in magnitude. -/
def productExceptions (y : Extended) : Exceptions :=
  underflow ||| inexact ||| flagIf (exponentField y + 15 ≥ specialExponent) overflow

/-- fyl2x: y times the binary logarithm of x. -/
def timesLogarithm (x y : Extended) : Approximation :=
  let known (f : Outcome 80) : Approximation := .known (operate false [x, y] fun () => f) x
  let n' := isNegative y
  match valueOf x, valueOf y with
  | .finite _ 0 _, .finite _ 0 _ | .infinite _, .finite _ 0 _ => known invalidResult
  | .finite _ 0 _, .infinite _ => known { value := infinite (!n') }
  | .finite _ 0 _, .finite _ _ _ =>
    known { value := infinite (!n'), exceptions := divideByZero }
  | .finite negative m e, y' =>
    if negative then known invalidResult
    else
      let isOne := decide (m = 1 <<< m.log2 ∧ e + m.log2 = 0)
      let below := decide (e + m.log2 < 0)
      match y' with
      | .infinite _ => known (if isOne then invalidResult else { value := infinite (n' != below) })
      | .finite _ 0 _ => known { value := zero (n' != below) }
      | .finite _ _ _ =>
        if isOne then known { value := zero n' }
        else .open (flagIf (isDenormal x || isDenormal y) denormal) (productExceptions y)
      | _ => known invalidResult
  | .infinite negative, .finite _ _ _ | .infinite negative, .infinite _ =>
    known (if negative then invalidResult else { value := infinite n' })
  | _, _ => known invalidResult

/-- fyl2xp1: y times the binary logarithm of x + 1. -/
def timesLogarithmPlusOne (x y : Extended) : Approximation :=
  let known (f : Outcome 80) : Approximation := .known (operate false [x, y] fun () => f) x
  let negative := isNegative x != isNegative y
  match valueOf x, valueOf y with
  | .infinite _, .finite _ 0 _ | .finite _ 0 _, .infinite _ => known invalidResult
  | .infinite n, .finite _ _ _ | .infinite n, .infinite _ =>
    known (if n then invalidResult else { value := infinite negative })
  | .finite _ _ _, .infinite _ => known { value := infinite negative }
  | .finite _ m _, .finite _ m' _ =>
    if m = 0 ∨ m' = 0 then known { value := zero negative }
    else .open (flagIf (isDenormal x || isDenormal y) denormal) (productExceptions y)
  | _, _ => known invalidResult

/-! ### Constants -/

/-- fld1, fldl2t, fldl2e, fldpi, fldlg2, fldln2 and fldz in the order of their encodings: the
leading 128 bits of the significand and the weight of the last. They are rounded as the control word
says, and nothing is reported of that. -/
def constant (mode : Rounding) (index : Nat) : Extended :=
  let (m, e) : Nat × Int := match index with
    | 0 => (1, 0)
    | 1 => (0xd49a784bcd1b8afe492bf6ff4dafdb4c, 1 - 127)
    | 2 => (0xb8aa3b295c17f0bbbe87fed0691d3e88, 0 - 127)
    | 3 => (0xc90fdaa22168c234c4c6628b80dc1cd1, 1 - 127)
    | 4 => (0x9a209a84fbcff7988f8959ac0b7c9178, -2 - 127)
    | 5 => (0xb17217f7d1cf79abc9e3b39803f2f6af, -1 - 127)
    | _ => (0, 0)
  if m = 0 then zero false
  else (roundTo 64 { rounding := mode, precision := 64, masked := -1 } false m e).value

/-- The classes fxam and the tag word tell apart. -/
inductive Class where
  | unsupported | nan | normal | infinity | zero | denormal
deriving DecidableEq, Repr

def classOf (a : Extended) : Class :=
  if isDenormal a then .denormal
  else match valueOf a with
    | .unsupported => .unsupported
    | .nan _ => .nan
    | .infinite _ => .infinity
    | .finite _ m _ => if m = 0 then .zero else .normal

end Extended

end X86
