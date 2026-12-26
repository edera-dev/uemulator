import X86.Flags

/-!
The integer, logic and shuffle operations of SSE2 to SSE4.2 and AVX2 as functions of bit vectors,
with no registers, memory or encoding. AVX2 applies nearly all of them to each 128-bit lane by
itself, so that is what most are defined on.
-/

namespace X86.Vec

abbrev Lane := BitVec 128

/-- Element `i` of `n` bits. -/
def element (n : Nat) (a : BitVec w) (i : Nat) : BitVec n := a.extractLsb' (i * n) n

/-- The vector whose element `i` is `f i`; elements past the width are dropped. -/
def build (w n count : Nat) (f : Nat → BitVec n) : BitVec w :=
  (List.range count).foldl (fun r i => r ||| (f i).setWidth w <<< (i * n)) 0#w

def mapElements (n : Nat) (f : BitVec n → BitVec n) (a : BitVec w) : BitVec w :=
  build w n (w / n) fun i => f (element n a i)

def zipElements (n : Nat) (f : BitVec n → BitVec n → BitVec n) (a b : BitVec w) : BitVec w :=
  build w n (w / n) fun i => f (element n a i) (element n b i)

/-- `v` limited to what `n` bits hold, signed or unsigned. -/
def saturate (signed : Bool) (n : Nat) (v : Int) : BitVec n :=
  let (low, high) : Int × Int := if signed then (-(2 ^ (n - 1)), 2 ^ (n - 1) - 1) else (0, 2 ^ n - 1)
  BitVec.ofInt n (max low (min high v))

/-- An element as a number. -/
def value (signed : Bool) (a : BitVec n) : Int := if signed then a.toInt else a.toNat

def allOnes (c : Bool) : BitVec n := if c then -1 else 0

inductive ShiftKind where
  | left | logical | arithmetic
deriving DecidableEq, Repr

/-- An element shifted by a count of any size: one of the width or more clears it, or fills it with
its sign. -/
def shift (kind : ShiftKind) (a : BitVec n) (count : Nat) : BitVec n :=
  match kind with
  | .left => if count < n then a <<< count else 0
  | .logical => if count < n then a >>> count else 0
  | .arithmetic => a.sshiftRight (min count (n - 1))

/-- An operation on one lane. `n` is an element's width in bits. -/
inductive Op where
  | and | andn | or | xor
  | add (n : Nat)
  | sub (n : Nat)
  | addSaturated (signed : Bool) (n : Nat)
  | subSaturated (signed : Bool) (n : Nat)
  | mulLow (n : Nat)
  /-- The high half of a 16-bit product. -/
  | mulHigh (signed : Bool)
  /-- pmulhrsw. -/
  | mulRound
  /-- The even 32-bit elements, to 64-bit products. -/
  | mulWide (signed : Bool)
  | maddWords
  | maddBytes
  | sumOfDifferences
  /-- mpsadbw, with the immediate's bits for each lane. -/
  | slidingDifferences (imm : Nat)
  | average (n : Nat)
  | min (signed : Bool) (n : Nat)
  | max (signed : Bool) (n : Nat)
  | equal (n : Nat)
  | greater (n : Nat)
  | horizontalAdd (n : Nat)
  | horizontalSub (n : Nat)
  | horizontalAddSaturated
  | horizontalSubSaturated
  | sign (n : Nat)
  | abs (n : Nat)
  | minimumPosition
  | interleaveLow (n : Nat)
  | interleaveHigh (n : Nat)
  /-- Signed elements of `n` bits to ones of half that. -/
  | pack (signed : Bool) (n : Nat)
  | shuffleBytes
  | alignRight (imm : Nat)
  /-- pshufd and vpermilps by an immediate. -/
  | shuffleDwords (imm : Nat)
  /-- vpermilpd by an immediate: two bits of it a lane. -/
  | shuffleQwords (imm : Nat)
  | shuffleLowWords (imm : Nat)
  | shuffleHighWords (imm : Nat)
  /-- shufps. -/
  | selectSingles (imm : Nat)
  /-- shufpd: two bits of the immediate a lane. -/
  | selectDoubles (imm : Nat)
  /-- vpermilps and vpermilpd by a vector. -/
  | permuteSingles
  | permuteDoubles
  /-- The immediate goes on through the lanes, but for pblendw, which has eight elements in each. -/
  | blend (n imm : Nat)
  | duplicateEvenSingles
  | duplicateOddSingles
  | duplicateEvenDoubles
  | shiftAll (kind : ShiftKind) (n count : Nat)
  | shiftBytes (left : Bool) (count : Nat)
  | shiftEach (kind : ShiftKind) (n : Nat)
deriving DecidableEq, Repr

def interleave (n first : Nat) (a b : Lane) : Lane :=
  build 128 n (128 / n) fun i => element n (if i % 2 = 0 then a else b) (first + i / 2)

/-- `f` of each pair of neighbours in `a`, then in `b`. -/
def horizontal (n : Nat) (f : BitVec n → BitVec n → BitVec n) (a b : Lane) : Lane :=
  let half := 64 / n
  build 128 n (2 * half) fun i =>
    let source := if i < half then a else b
    let j := i % half
    f (element n source (2 * j)) (element n source (2 * j + 1))

def absoluteDifference (a b : BitVec 8) : Nat :=
  if a.toNat ≥ b.toNat then a.toNat - b.toNat else b.toNat - a.toNat

/-- `lane` is which of the vector's lanes this is, for the immediates that differ between them. -/
def Op.eval (op : Op) (lane : Nat) (a b : Lane) : Lane :=
  match op with
  | .and => a &&& b
  | .andn => ~~~a &&& b
  | .or => a ||| b
  | .xor => a ^^^ b
  | .add n => zipElements n (· + ·) a b
  | .sub n => zipElements n (· - ·) a b
  | .addSaturated s n => zipElements n (fun x y => saturate s n (value s x + value s y)) a b
  | .subSaturated s n => zipElements n (fun x y => saturate s n (value s x - value s y)) a b
  | .mulLow n => zipElements n (· * ·) a b
  | .mulHigh s =>
    zipElements 16 (fun x y => BitVec.ofInt 16 (value s x * value s y / 65536)) a b
  | .mulRound =>
    zipElements 16 (fun x y => BitVec.ofInt 16 ((x.toInt * y.toInt / 16384 + 1) / 2)) a b
  | .mulWide s => zipElements 64
    (fun x y => BitVec.ofInt 64 (value s (x.setWidth 32) * value s (y.setWidth 32))) a b
  | .maddWords => build 128 32 4 fun i =>
    let product (j : Nat) := (element 16 a j).toInt * (element 16 b j).toInt
    BitVec.ofInt 32 (product (2 * i) + product (2 * i + 1))
  | .maddBytes => build 128 16 8 fun i =>
    let product (j : Nat) := ((element 8 a j).toNat : Int) * (element 8 b j).toInt
    saturate true 16 (product (2 * i) + product (2 * i + 1))
  | .sumOfDifferences => build 128 64 2 fun i =>
    BitVec.ofNat 64 <| (List.range 8).foldl
      (fun sum j => sum + absoluteDifference (element 8 a (8 * i + j)) (element 8 b (8 * i + j))) 0
  | .slidingDifferences imm =>
    let imm := imm >>> (3 * lane)
    let first := 4 * (imm >>> 2 &&& 1)
    let block := 4 * (imm &&& 3)
    build 128 16 8 fun i => BitVec.ofNat 16 <| (List.range 4).foldl
      (fun sum j => sum + absoluteDifference (element 8 a (first + i + j)) (element 8 b (block + j))) 0
  | .average n => zipElements n (fun x y => BitVec.ofNat n ((x.toNat + y.toNat + 1) / 2)) a b
  | .min s n => zipElements n (fun x y => if value s x < value s y then x else y) a b
  | .max s n => zipElements n (fun x y => if value s x > value s y then x else y) a b
  | .equal n => zipElements n (fun x y => allOnes (x == y)) a b
  | .greater n => zipElements n (fun x y => allOnes (y.slt x)) a b
  | .horizontalAdd n => horizontal n (· + ·) a b
  | .horizontalSub n => horizontal n (· - ·) a b
  | .horizontalAddSaturated => horizontal 16 (fun x y => saturate true 16 (x.toInt + y.toInt)) a b
  | .horizontalSubSaturated => horizontal 16 (fun x y => saturate true 16 (x.toInt - y.toInt)) a b
  | .sign n => zipElements n (fun x y => if y = 0 then 0 else if y.msb then -x else x) a b
  | .abs n => mapElements n (fun x => if x.msb then -x else x) b
  | .minimumPosition =>
    let (best, at') := (List.range 8).foldl (fun (best, at') i =>
      if (element 16 b i).toNat < best then ((element 16 b i).toNat, i) else (best, at'))
      ((element 16 b 0).toNat, 0)
    BitVec.ofNat 128 (best + at' <<< 16)
  | .interleaveLow n => interleave n 0 a b
  | .interleaveHigh n => interleave n (64 / n) a b
  | .pack s n =>
    let count := 128 / n
    build 128 (n / 2) (2 * count) fun i =>
      saturate s (n / 2) (element n (if i < count then a else b) (i % count)).toInt
  | .shuffleBytes => mapElements 8
    (fun x => if x.msb then 0 else element 8 a (x.toNat &&& 15)) b
  | .alignRight imm => ((a ++ b : BitVec 256) >>> (8 * imm)).setWidth 128
  | .shuffleDwords imm => build 128 32 4 fun i => element 32 b (imm >>> (2 * i) &&& 3)
  | .shuffleQwords imm => build 128 64 2 fun i => element 64 b (imm >>> (2 * lane + i) &&& 1)
  | .shuffleLowWords imm => build 128 16 8 fun i =>
    element 16 b (if i < 4 then imm >>> (2 * i) &&& 3 else i)
  | .shuffleHighWords imm => build 128 16 8 fun i =>
    element 16 b (if i < 4 then i else 4 + (imm >>> (2 * (i - 4)) &&& 3))
  | .selectSingles imm => build 128 32 4 fun i =>
    element 32 (if i < 2 then a else b) (imm >>> (2 * i) &&& 3)
  | .selectDoubles imm => build 128 64 2 fun i =>
    element 64 (if i = 0 then a else b) (imm >>> (2 * lane + i) &&& 1)
  | .permuteSingles => mapElements 32 (fun x => element 32 a (x.toNat &&& 3)) b
  | .permuteDoubles => mapElements 64 (fun x => element 64 a (x.toNat >>> 1 &&& 1)) b
  | .blend n imm =>
    let first := if n = 16 then 0 else lane * (128 / n)
    build 128 n (128 / n) fun i => element n (if imm.testBit (first + i) then b else a) i
  | .duplicateEvenSingles => build 128 32 4 fun i => element 32 b (i / 2 * 2)
  | .duplicateOddSingles => build 128 32 4 fun i => element 32 b (i / 2 * 2 + 1)
  | .duplicateEvenDoubles => build 128 64 2 fun _ => element 64 b 0
  | .shiftAll kind n count => mapElements n (shift kind · count) b
  | .shiftBytes left count => if left then b <<< (8 * count) else b >>> (8 * count)
  | .shiftEach kind n => zipElements n (fun x y => shift kind x y.toNat) a b

/-- `op` on each lane of a 256-bit vector. -/
def Op.eval256 (op : Op) (a b : BitVec 256) : BitVec 256 :=
  op.eval 1 (element 128 a 1) (element 128 b 1) ++ op.eval 0 (element 128 a 0) (element 128 b 0)

/-- Each element of `b` whose sign is set in `mask`, and `a` elsewhere. -/
def blendBySign (n : Nat) (a b mask : BitVec w) : BitVec w :=
  build w n (w / n) fun i => element n (if (element n mask i).msb then b else a) i

/-- The signs of the first `count` elements, as pmovmskb gathers them. -/
def signs (n count : Nat) (a : BitVec w) : BitVec 64 :=
  build 64 1 count fun i => BitVec.ofBool (element n a i).msb

/-- vperm2f128: a lane chosen among the four, or zero. -/
def chooseLane (a b : BitVec 256) (control : Nat) : Lane :=
  if control.testBit 3 then 0
  else element 128 (if control.testBit 1 then b else a) (control &&& 1)

end X86.Vec
