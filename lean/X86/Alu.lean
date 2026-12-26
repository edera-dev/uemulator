import X86.Flags

/-!
The integer operations as functions of bit vectors: a result and the flags after it, with no
registers, memory or encoding. Everything a proof about arithmetic needs is here.

Flags are SDM vol. 1 appendix A and the instruction pages of SDM vol. 2, and undefined (`none`)
where either the SDM or the APM says so.
-/

namespace X86.Alu
open X86

variable {w : Nat}

/-- PF: whether the low byte has an even number of ones. -/
def parity (r : BitVec w) : Bool :=
  !(r.getLsbD 0 ^^ r.getLsbD 1 ^^ r.getLsbD 2 ^^ r.getLsbD 3
    ^^ r.getLsbD 4 ^^ r.getLsbD 5 ^^ r.getLsbD 6 ^^ r.getLsbD 7)

def isZero (r : BitVec w) : Bool := r == 0#w

/-- SF, ZF and PF of a result. -/
def withResult (f : Flags) (r : BitVec w) : Flags :=
  { f with sf := some r.msb, zf := some (isZero r), pf := some (parity r) }

def ofBool (c : Bool) : BitVec w := (BitVec.ofBool c).setWidth w

/-- `a + b + carry`, the sum add, adc, inc, xadd, adcx and adox share. -/
def add (f : Flags) (a b : BitVec w) (carry : Bool) : BitVec w × Flags :=
  let wide : BitVec (w + 1) := a.setWidth (w + 1) + b.setWidth (w + 1) + ofBool carry
  let r := a + b + ofBool carry
  (r, withResult { f with
    cf := some wide.msb
    of := some (a.msb == b.msb && r.msb != a.msb)
    af := some ((a ^^^ b ^^^ r).getLsbD 4) } r)

/-- `a - b - borrow`: sub, sbb, cmp, dec, neg and cmpxchg. -/
def sub (f : Flags) (a b : BitVec w) (borrow : Bool) : BitVec w × Flags :=
  let wide : BitVec (w + 1) := a.setWidth (w + 1) - b.setWidth (w + 1) - ofBool borrow
  let r := a - b - ofBool borrow
  (r, withResult { f with
    cf := some wide.msb
    of := some (a.msb != b.msb && r.msb != a.msb)
    af := some ((a ^^^ b ^^^ r).getLsbD 4) } r)

/-- The flags of and, or, xor and test. -/
def logic (f : Flags) (r : BitVec w) : BitVec w × Flags :=
  (r, withResult { f with cf := some false, of := some false, af := none } r)

/-- inc and dec keep CF. -/
def inc (f : Flags) (a : BitVec w) : BitVec w × Flags :=
  let (r, f') := add f a 1#w false
  (r, { f' with cf := f.cf })

def dec (f : Flags) (a : BitVec w) : BitVec w × Flags :=
  let (r, f') := sub f a 1#w false
  (r, { f' with cf := f.cf })

def neg (f : Flags) (a : BitVec w) : BitVec w × Flags := sub f 0#w a false

/-- The count a shift uses: 5 bits of it, 6 for a 64-bit operand. -/
def maskCount (w : Nat) (count : BitVec 8) : Nat :=
  if w = 64 then (count &&& 63#8).toNat else (count &&& 31#8).toNat

/-- `value` if the masked count is one, which is the only count OF is defined for. -/
def ifOne (count : Nat) (value : Bool) : Flag := if count = 1 then some value else none

/-- `count` is masked. A count of zero changes nothing. CF is undefined once every bit is out. -/
def shl (f : Flags) (a : BitVec w) (count : Nat) : BitVec w × Flags :=
  if count = 0 then (a, f) else
  let r := a <<< count
  let out := if count < w then some (a.getLsbD (w - count)) else none
  (r, withResult { f with cf := out, of := ifOne count (r.msb ^^ a.msb), af := none } r)

def shr (f : Flags) (a : BitVec w) (count : Nat) : BitVec w × Flags :=
  if count = 0 then (a, f) else
  let r := a >>> count
  let out := if count < w then some (a.getLsbD (count - 1)) else none
  (r, withResult { f with cf := out, of := ifOne count a.msb, af := none } r)

def sar (f : Flags) (a : BitVec w) (count : Nat) : BitVec w × Flags :=
  if count = 0 then (a, f) else
  let r := a.sshiftRight count
  let out := if count < w then a.getLsbD (count - 1) else a.msb
  (r, withResult { f with cf := some out, of := ifOne count false, af := none } r)

/-- The rotates touch CF and OF alone. A count that is a multiple of the width still sets CF. -/
def rol (f : Flags) (a : BitVec w) (count : Nat) : BitVec w × Flags :=
  if count = 0 then (a, f) else
  let r := a.rotateLeft (count % w)
  (r, { f with cf := some (r.getLsbD 0), of := ifOne count (r.msb ^^ r.getLsbD 0) })

def ror (f : Flags) (a : BitVec w) (count : Nat) : BitVec w × Flags :=
  if count = 0 then (a, f) else
  let r := a.rotateRight (count % w)
  (r, { f with cf := some r.msb, of := ifOne count (r.msb ^^ r.getLsbD (w - 2)) })

/-- rcl and rcr rotate CF along as bit `w`. -/
def rcl (f : Flags) (a : BitVec w) (carry : Bool) (count : Nat) : BitVec w × Flags :=
  if count = 0 then (a, f) else
  let wide := (BitVec.cons carry a).rotateLeft (count % (w + 1))
  let r := wide.setWidth w
  (r, { f with cf := some wide.msb, of := ifOne count (r.msb ^^ wide.msb) })

def rcr (f : Flags) (a : BitVec w) (carry : Bool) (count : Nat) : BitVec w × Flags :=
  if count = 0 then (a, f) else
  let wide := (BitVec.cons carry a).rotateRight (count % (w + 1))
  let r := wide.setWidth w
  (r, { f with cf := some wide.msb, of := ifOne count (r.msb ^^ r.getLsbD (w - 2)) })

/-- shld and shrd. The result and every flag are undefined for a count above the width. -/
def shld (f : Flags) (a b : BitVec w) (count : Nat) : Option (BitVec w × Flags) :=
  if count = 0 then some (a, f) else if count > w then none else
  let r := ((a ++ b) <<< count).extractLsb' w w
  some (r, withResult { f with
    cf := some (a.getLsbD (w - count)), of := ifOne count (r.msb ^^ a.msb), af := none } r)

def shrd (f : Flags) (a b : BitVec w) (count : Nat) : Option (BitVec w × Flags) :=
  if count = 0 then some (a, f) else if count > w then none else
  let r := ((b ++ a) >>> count).setWidth w
  some (r, withResult { f with
    cf := some (a.getLsbD (count - 1)), of := ifOne count (r.msb ^^ a.msb), af := none } r)

/-- Multiplies define CF and OF alone: whether the high half is more than an extension. -/
def mulFlags (f : Flags) (overflow : Bool) : Flags :=
  { f with cf := some overflow, of := some overflow, sf := none, zf := none, af := none, pf := none }

/-- The high and low halves of the unsigned product. -/
def mul (f : Flags) (a b : BitVec w) : BitVec w × BitVec w × Flags :=
  let p : BitVec (w + w) := a.setWidth (w + w) * b.setWidth (w + w)
  let high := p.extractLsb' w w
  (high, p.setWidth w, mulFlags f (high != 0#w))

def imul (f : Flags) (a b : BitVec w) : BitVec w × BitVec w × Flags :=
  let p : BitVec (w + w) := a.signExtend (w + w) * b.signExtend (w + w)
  let low := p.setWidth w
  (p.extractLsb' w w, low, mulFlags f (low.signExtend (w + w) != p))

def undefinedFlags (f : Flags) : Flags :=
  { f with cf := none, of := none, sf := none, zf := none, af := none, pf := none }

/-- The quotient and remainder, or `none` for the #DE of a zero divisor or a quotient that does
not fit. -/
def div (high low divisor : BitVec w) : Option (BitVec w × BitVec w) :=
  let n : BitVec (w + w) := high ++ low
  let d : BitVec (w + w) := divisor.setWidth (w + w)
  if divisor = 0#w ∨ n / d ≥ BitVec.twoPow (w + w) w then none
  else some ((n / d).setWidth w, (n % d).setWidth w)

def idiv (high low divisor : BitVec w) : Option (BitVec w × BitVec w) :=
  let n := (high ++ low).toInt
  let d := divisor.toInt
  let q := n.tdiv d
  if d = 0 ∨ q < -(2 ^ (w - 1) : Int) ∨ q ≥ (2 ^ (w - 1) : Int) then none
  else some (BitVec.ofInt w q, BitVec.ofInt w (n.tmod d))

/-- bt, bts, btr and btc: only CF is defined, and ZF is kept. -/
def bitFlags (f : Flags) (bit : Bool) : Flags :=
  { f with cf := some bit, of := none, sf := none, af := none, pf := none }

/-- The index of the lowest set bit, or `w`. -/
def trailingZeros (a : BitVec w) : Nat :=
  go w 0
where
  go : Nat → Nat → Nat
    | 0, at' => at'
    | n + 1, at' => if a.getLsbD at' then at' else go n (at' + 1)

/-- The number of zeros above the highest set bit, or `w`. -/
def leadingZeros (a : BitVec w) : Nat :=
  go w
where
  go : Nat → Nat
    | 0 => w
    | n + 1 => if a.getLsbD n then w - 1 - n else go n

def populationCount (a : BitVec w) : Nat :=
  (List.range w).foldl (fun count i => count + (a.getLsbD i).toNat) 0

/-- lzcnt and tzcnt: CF is a zero source, ZF a zero result. -/
def countFlags (f : Flags) (source result : BitVec w) : Flags :=
  { f with cf := some (isZero source), zf := some (isZero result)
           of := none, sf := none, af := none, pf := none }

/-- The flags the BMI1 instructions share. -/
def bmiFlags (f : Flags) (carry : Bool) (r : BitVec w) : Flags :=
  { f with cf := some carry, of := some false, zf := some (isZero r), sf := some r.msb
           af := none, pf := none }

/-- Bits of `a`, from the lowest, put where `mask` has ones. -/
def deposit (a mask : BitVec w) : BitVec w :=
  ((List.range w).foldl (fun (r, taken) i =>
    if mask.getLsbD i then
      (if a.getLsbD taken then r ||| BitVec.twoPow w i else r, taken + 1)
    else (r, taken)) (0#w, 0)).1

def extract (a mask : BitVec w) : BitVec w :=
  ((List.range w).foldl (fun (r, taken) i =>
    if mask.getLsbD i then
      (if a.getLsbD i then r ||| BitVec.twoPow w taken else r, taken + 1)
    else (r, taken)) (0#w, 0)).1

/-- The bytes in the other order: `n` bytes of `a`. -/
def swapBytes (a : BitVec w) : BitVec w :=
  (List.range (w / 8)).foldl
    (fun r i => r <<< 8 ||| ((a >>> (8 * i)).setWidth 8).setWidth w) 0#w

/-- One byte of CRC-32C, reflected (polynomial 0x1edc6f41). -/
def crc32Byte (crc : BitVec 32) (byte : BitVec 8) : BitVec 32 :=
  (List.range 8).foldl
    (fun c _ => if c.getLsbD 0 then c >>> 1 ^^^ 0x82f63b78#32 else c >>> 1)
    (crc ^^^ byte.setWidth 32)

/-- daa and das on al: the result and the flags. The low digit's borrow in das counts as CF though
no digit above it is adjusted. -/
def decimalAdjust (f : Flags) (subtract : Bool) (al : BitVec 8) (carry half : Bool) :
    BitVec 8 × Flags :=
  let low := (al &&& 0xf).toNat > 9 || half
  let high := al.toNat > 0x99 || carry
  let by' : BitVec 8 := (if low then 6 else 0) + (if high then 0x60 else 0)
  let r := if subtract then al - by' else al + by'
  let borrowed := subtract && low && al.toNat < 6
  (r, withResult { f with cf := some (high || borrowed), af := some low, of := none } r)

/-- aaa and aas on ax. -/
def asciiAdjust (f : Flags) (subtract : Bool) (ax : BitVec 16) (half : Bool) : BitVec 16 × Flags :=
  let adjust := (ax &&& 0xf).toNat > 9 || half
  let r := if !adjust then ax else if subtract then ax - 0x106 else ax + 0x106
  (r &&& 0xff0f, { f with cf := some adjust, af := some adjust
                          of := none, sf := none, zf := none, pf := none })

end X86.Alu
