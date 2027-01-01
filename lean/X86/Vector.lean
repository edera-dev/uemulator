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

def rotate (left : Bool) (a : BitVec n) (count : Nat) : BitVec n :=
  if left then a.rotateLeft (count % n) else a.rotateRight (count % n)

def onesIn (a : BitVec n) : Nat := (List.range n).foldl (fun c i => c + (a.getLsbD i).toNat) 0
def zerosAbove (a : BitVec n) : Nat := if a = 0 then n else n - 1 - a.toNat.log2

/-! ### The field of 256 elements of AES and GFNI, whose polynomial is 11Bh -/

def fieldMultiply (a b : BitVec 8) : BitVec 8 :=
  ((List.range 8).foldl (init := (0#8, a)) fun (sum, a) i =>
    (if b.getLsbD i then sum ^^^ a else sum, a <<< 1 ^^^ if a.msb then 0x1b else 0)).1

/-- The inverse, or 0 for 0: a^254. -/
def fieldPower (a : BitVec 8) : Nat → BitVec 8
  | 0 => 1
  | n + 1 => fieldMultiply a (fieldPower a n)

def fieldInverses : Array (BitVec 8) := Array.ofFn (n := 256) fun a => fieldPower (.ofNat 8 a) 254
def fieldInverse (a : BitVec 8) : BitVec 8 := fieldInverses[a.toNat]!

/-- A bit matrix times a bit vector. The matrix's last byte is the row of bit 0. -/
def bitMatrix (rows : BitVec 64) (x : BitVec 8) : BitVec 8 :=
  build 8 1 8 fun i => BitVec.ofBool (onesIn (element 8 rows (7 - i) &&& x) % 2 = 1)

def substitution (x : BitVec 8) : BitVec 8 := bitMatrix 0xf1e3c78f1f3e7cf8 (fieldInverse x) ^^^ 0x63
def substitutions : Array (BitVec 8) := Array.ofFn (n := 256) fun a => substitution (.ofNat 8 a)
/-- The substitution undone: a search, as it is a permutation. -/
def inverseSubstitutions : Array (BitVec 8) := Array.ofFn (n := 256) fun a =>
  BitVec.ofNat 8 ((substitutions.idxOf? (.ofNat 8 a)).getD 0)

def carrylessMultiply (a b : BitVec 64) : BitVec 128 :=
  (List.range 64).foldl (init := 0#128) fun r i =>
    if b.getLsbD i then r ^^^ a.setWidth 128 <<< i else r

/-! ### SHA -/

/-- The four words of a lane, the lowest first. -/
def words (a : Lane) : BitVec 32 × BitVec 32 × BitVec 32 × BitVec 32 :=
  (element 32 a 0, element 32 a 1, element 32 a 2, element 32 a 3)

/-- A lane of four words, the highest first, as the SDM writes the SHA instructions. -/
def ofWords (a b c d : BitVec 32) : Lane := a ++ b ++ c ++ d

def choose (a b c : BitVec 32) : BitVec 32 := (a &&& b) ^^^ (~~~a &&& c)
def majority (a b c : BitVec 32) : BitVec 32 := (a &&& b) ^^^ (a &&& c) ^^^ (b &&& c)

/-- sha1rnds4. `imm` has the function and the constant of the round. -/
def sha1Rounds (imm : Nat) (a b : Lane) : Lane := Id.run do
  let (f, k) : (BitVec 32 → BitVec 32 → BitVec 32 → BitVec 32) × BitVec 32 := match imm % 4 with
    | 0 => (choose, 0x5a827999)
    | 1 => (fun b c d => b ^^^ c ^^^ d, 0x6ed9eba1)
    | 2 => (majority, 0x8f1bbcdc)
    | _ => (fun b c d => b ^^^ c ^^^ d, 0xca62c1d6)
  let (w3, w2, w1, w0) := words b
  let mut (d, c, b, a) := words a
  -- the first word already has e added
  let mut e : BitVec 32 := 0
  for w in [w0, w1, w2, w3] do
    (a, b, c, d, e) := (f b c d + a.rotateLeft 5 + w + e + k, a, b.rotateLeft 30, c, d)
  return ofWords a b c d

def sha1NextE (a b : Lane) : Lane :=
  let (b0, b1, b2, b3) := words b
  ofWords (b3 + (element 32 a 3).rotateLeft 30) b2 b1 b0

def sha1Message1 (a b : Lane) : Lane :=
  let (w3, w2, w1, w0) := words a
  let (_, _, w5, w4) := words b
  ofWords (w2 ^^^ w0) (w3 ^^^ w1) (w4 ^^^ w2) (w5 ^^^ w3)

def sha1Message2 (a b : Lane) : Lane :=
  let (a0, a1, a2, a3) := words a
  let (w15, w14, w13, _) := words b
  let w16 := (a3 ^^^ w13).rotateLeft 1
  ofWords w16 ((a2 ^^^ w14).rotateLeft 1) ((a1 ^^^ w15).rotateLeft 1) ((a0 ^^^ w16).rotateLeft 1)

/-- sha256rnds2, whose two round words are in the low half of `key`. -/
def sha256Rounds (a b key : Lane) : Lane := Id.run do
  let mut (h, g, d, c) := words a
  let mut (f, e, b, a) := words b
  for w in [element 32 key 0, element 32 key 1] do
    let t := h + choose e f g + w
      + (e.rotateRight 6 ^^^ e.rotateRight 11 ^^^ e.rotateRight 25)
    let s := majority a b c + (a.rotateRight 2 ^^^ a.rotateRight 13 ^^^ a.rotateRight 22)
    (a, b, c, d, e, f, g, h) := (t + s, a, b, c, d + t, e, f, g)
  return ofWords a b e f

def sha256Sigma0 (x : BitVec 32) : BitVec 32 := x.rotateRight 7 ^^^ x.rotateRight 18 ^^^ x >>> 3
def sha256Sigma1 (x : BitVec 32) : BitVec 32 := x.rotateRight 17 ^^^ x.rotateRight 19 ^^^ x >>> 10

def sha256Message1 (a b : Lane) : Lane :=
  let (w0, w1, w2, w3) := words a
  ofWords (w3 + sha256Sigma0 (element 32 b 0)) (w2 + sha256Sigma0 w3) (w1 + sha256Sigma0 w2)
    (w0 + sha256Sigma0 w1)

def sha256Message2 (a b : Lane) : Lane :=
  let (a0, a1, a2, a3) := words a
  let w16 := a0 + sha256Sigma1 (element 32 b 2)
  let w17 := a1 + sha256Sigma1 (element 32 b 3)
  ofWords (a3 + sha256Sigma1 w17) (a2 + sha256Sigma1 w16) w17 w16

/-! ### pcmpestri and its like -/

structure StringResult where
  /-- A bit for each element of `b`. -/
  bits : Nat
  /-- Elements of each string before its end. -/
  lengthA : Nat
  lengthB : Nat

/-- Elements of `n` bits before the first zero. -/
def implicitLength (n : Nat) (a : Lane) : Nat :=
  (List.range (128 / n)).takeWhile (fun i => element n a i ≠ 0) |>.length

/-- Compares two strings of the given lengths as the immediate says (SDM vol. 2, 4.1): what it makes
of a pair with an element past an end is part of each way of comparing. -/
def compareStrings (imm lengthA lengthB : Nat) (a b : Lane) : StringResult :=
  let n := if imm.testBit 0 then 16 else 8
  let count := 128 / n
  let lengthA := min lengthA count
  let lengthB := min lengthB count
  let value (x : BitVec n) : Int := if imm.testBit 1 then x.toInt else x.toNat
  let same (i j : Nat) : Bool := element n a i = element n b j
  let any (count : Nat) (p : Nat → Bool) : Bool := (List.range count).any p
  let all (count : Nat) (p : Nat → Bool) : Bool := (List.range count).all p
  let holds (j : Nat) : Bool := match imm >>> 2 % 4 with
    -- equal to any of a's
    | 0 => j < lengthB && any lengthA (same · j)
    -- in any of the ranges a has the ends of
    | 1 => j < lengthB && any (lengthA / 2) fun i =>
      value (element n a (2 * i)) ≤ value (element n b j)
        && value (element n b j) ≤ value (element n a (2 * i + 1))
    -- equal in place, as two ends are
    | 2 => if j < lengthA ∧ j < lengthB then same j j else j ≥ lengthA && j ≥ lengthB
    -- where a is a part of b, or may go on past the lane
    | _ => all (min lengthA (count - j)) fun i => j + i < lengthB && same i (j + i)
  let bits := (List.range count).foldl (fun r j =>
    let negated := imm.testBit 4 && (!imm.testBit 5 || j < lengthB)
    if holds j != negated then r + 2 ^ j else r) 0
  { bits, lengthA, lengthB }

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
  | rotateAll (left : Bool) (n count : Nat)
  | rotateEach (left : Bool) (n : Nat)
  | popcount (n : Nat)
  | leadingZeros (n : Nat)
  /-- pclmulqdq: bits 0 and 4 of the immediate choose the halves. -/
  | carryless (imm : Nat)
  /-- aesenc and aesdec, and their last rounds; the round key is `b`. -/
  | aesRound (inverse last : Bool)
  | aesInverseMix
  | aesKey (constant : Nat)
  | fieldMultiply
  /-- gf2p8affineqb and gf2p8affineinvqb: `b` has a matrix for each 8 bytes. -/
  | fieldAffine (inverse : Bool) (constant : Nat)
  /-- vpmultishiftqb. -/
  | multishift
  /-- vdbpsadbw. -/
  | shuffledDifferences (imm : Nat)
  | sha1Rounds (imm : Nat)
  | sha1NextE | sha1Message1 | sha1Message2 | sha256Message1 | sha256Message2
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

/-- pshufd. -/
def Lane.shuffled (imm : Nat) (b : Lane) : Lane :=
  build 128 32 4 fun i => element 32 b (imm >>> (2 * i) &&& 3)

/-- The state's bytes are in columns of 4; row `r` moves by `r` columns. -/
def shiftRows (inverse : Bool) (a : Lane) : Lane :=
  build 128 8 16 fun i => element 8 a ((if inverse then i + 16 * 4 - 4 * (i % 4) else i + 4 * (i % 4)) % 16)

/-- Each column times the matrix whose first row is `row`, and each next row that one rotated. -/
def mixColumns (row : List Nat) (a : Lane) : Lane :=
  build 128 8 16 fun i => (List.range 4).foldl (init := 0#8) fun sum j =>
    sum ^^^ fieldMultiply (element 8 a (i / 4 * 4 + j)) (.ofNat 8 (row[(j + 4 - i % 4) % 4]?.getD 0))

def aesMix : List Nat := [2, 3, 1, 1]
def aesUnmix : List Nat := [14, 11, 13, 9]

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
  | .rotateAll left n count => mapElements n (rotate left · count) b
  | .rotateEach left n => zipElements n (fun x y => rotate left x y.toNat) a b
  | .popcount n => mapElements n (fun x => BitVec.ofNat n (onesIn x)) b
  | .leadingZeros n => mapElements n (fun x => BitVec.ofNat n (zerosAbove x)) b
  | .carryless imm =>
    carrylessMultiply (element 64 a (imm % 2)) (element 64 b (imm >>> 4 % 2))
  | .aesRound inverse last =>
    let table := if inverse then inverseSubstitutions else substitutions
    let state := mapElements 8 (fun x => table[x.toNat]!) (shiftRows inverse a)
    (if last then state else mixColumns (if inverse then aesUnmix else aesMix) state) ^^^ b
  | .aesInverseMix => mixColumns aesUnmix b
  | .aesKey constant =>
    let word (i : Nat) : BitVec 32 :=
      mapElements 8 (fun x => substitutions[x.toNat]!) (element 32 b i)
    build 128 32 4 fun i =>
      let x := word (i / 2 * 2 + 1)
      if i % 2 = 0 then x else x.rotateRight 8 ^^^ BitVec.ofNat 32 constant
  | .sha1Rounds imm => Vec.sha1Rounds imm a b
  | .sha1NextE => Vec.sha1NextE a b
  | .sha1Message1 => Vec.sha1Message1 a b
  | .sha1Message2 => Vec.sha1Message2 a b
  | .sha256Message1 => Vec.sha256Message1 a b
  | .sha256Message2 => Vec.sha256Message2 a b
  | .fieldMultiply => zipElements 8 Vec.fieldMultiply a b
  | .fieldAffine inverse constant => build 128 8 16 fun i =>
    let x := element 8 a i
    bitMatrix (element 64 b (i / 8)) (if inverse then fieldInverse x else x) ^^^ .ofNat 8 constant
  | .multishift => build 128 8 16 fun i =>
    ((element 64 b (i / 8)).rotateRight ((element 8 a i).toNat % 64)).setWidth 8
  | .shuffledDifferences imm =>
    let b := (Lane.shuffled imm b)
    build 128 16 8 fun i =>
      -- the sums for a word start at the byte of `b` with its number, and at `a`'s 4-byte blocks
      let block := i / 4 * 8 + (if i % 4 < 2 then 0 else 4)
      BitVec.ofNat 16 <| (List.range 4).foldl (init := 0) fun sum j =>
        sum + absoluteDifference (element 8 a (block + j)) (element 8 b (i / 4 * 8 + i % 4 + j))

/-- `op` on each of the first `lanes` lanes. -/
def Op.evalLanes (op : Op) (lanes : Nat) (a b : BitVec w) : BitVec w :=
  build w 128 lanes fun i => op.eval i (element 128 a i) (element 128 b i)

/-- The high `n` bits of `high:low` shifted left, or the low ones of it shifted right. -/
def funnel (left : Bool) (high low : BitVec n) (count : Nat) : BitVec n :=
  let both : BitVec (n + n) := high ++ low
  if left then ((both <<< (count % n)) >>> n).setWidth n else (both >>> (count % n)).setWidth n

/-- An operation whose destination is a source too, on the elements of the same number. -/
inductive Ternary where
  /-- vpternlog: a truth table, looked up with a bit of each. -/
  | logic (table : Nat)
  /-- vpshldv and vpshrdv, whose counts are the elements of `b`. -/
  | funnelEach (left : Bool) (n : Nat)
  /-- vpshld and vpshrd, which do not read the destination. -/
  | funnelAll (left : Bool) (n count : Nat)
  /-- vpdpbusd: unsigned bytes of `a` by signed ones of `b`. -/
  | dotBytes (saturated : Bool)
  | dotWords (saturated : Bool)
  /-- vpmadd52: the low or the high 52 bits of the product. -/
  | multiplyAdd52 (high : Bool)
deriving DecidableEq, Repr

def Ternary.eval (op : Ternary) (count : Nat) (d a b : BitVec w) : BitVec w :=
  let elements (n : Nat) (f : BitVec n → BitVec n → BitVec n → BitVec n) :=
    build w n (count / n) fun i => f (element n d i) (element n a i) (element n b i)
  let accumulate (saturated : Bool) (sum : Int) : BitVec 32 :=
    if saturated then saturate true 32 sum else BitVec.ofInt 32 sum
  match op with
  | .logic table =>
    let term (i : Nat) : BitVec w :=
      if table.testBit i then
        (if i.testBit 2 then d else ~~~d) &&& (if i.testBit 1 then a else ~~~a)
          &&& (if i.testBit 0 then b else ~~~b)
      else 0
    (List.range 8).foldl (fun r i => r ||| term i) 0
  | .funnelEach true n => elements n fun d a b => funnel true d a b.toNat
  | .funnelEach false n => elements n fun d a b => funnel false a d b.toNat
  | .funnelAll true n c => elements n fun _ a b => funnel true a b c
  | .funnelAll false n c => elements n fun _ a b => funnel false b a c
  | .dotBytes s => elements 32 fun d a b =>
    let product (i : Nat) : Int := (element 8 a i).toNat * (element 8 b i).toInt
    accumulate s (d.toInt + product 0 + product 1 + product 2 + product 3)
  | .dotWords s => elements 32 fun d a b =>
    let product (i : Nat) := (element 16 a i).toInt * (element 16 b i).toInt
    accumulate s (d.toInt + product 0 + product 1)
  | .multiplyAdd52 high => elements 64 fun d a b =>
    let product := (a.toNat % 2 ^ 52) * (b.toNat % 2 ^ 52)
    d + BitVec.ofNat 64 (if high then product >>> 52 else product % 2 ^ 52)

/-- Integer comparisons, in the order of vpcmp's immediate. -/
def comparison (code : Nat) (isSigned : Bool) (a b : BitVec n) : Bool :=
  let (x, y) := (value isSigned a, value isSigned b)
  match code % 8 with
  | 0 => x = y | 1 => x < y | 2 => x ≤ y | 3 => false
  | 4 => x ≠ y | 5 => x ≥ y | 6 => x > y | _ => true

/-- How vpmov narrows an element. -/
inductive Narrowing where
  | truncate | signed | unsigned
deriving DecidableEq, Repr

def narrow (kind : Narrowing) (m : Nat) (a : BitVec n) : BitVec m :=
  match kind with
  | .truncate => a.setWidth m
  | .signed => saturate true m a.toInt
  | .unsigned => saturate false m a.toNat

/-- An operation on MMX registers: that on the low half of a lane, but for those that take elements
from both ends of it. -/
def Op.eval64 (op : Op) (a b : BitVec 64) : BitVec 64 :=
  let both : Lane := b ++ a
  let low (r : Lane) : BitVec 64 := r.setWidth 64
  match op with
  | .horizontalAdd _ | .horizontalSub _ | .horizontalAddSaturated | .horizontalSubSaturated
  | .pack .. => low (op.eval 0 both both)
  | .interleaveHigh n => element 64 (Op.eval (.interleaveLow n) 0 (a.setWidth 128) (b.setWidth 128)) 1
  | .shuffleBytes => low (op.eval 0 (a.setWidth 128) ((b &&& 0x8787878787878787).setWidth 128))
  | .alignRight imm => low ((a ++ b : Lane) >>> (8 * imm))
  | _ => low (op.eval 0 (a.setWidth 128) (b.setWidth 128))

/-- Each element of `b` whose sign is set in `mask`, and `a` elsewhere. -/
def blendBySign (n : Nat) (a b mask : BitVec w) : BitVec w :=
  build w n (w / n) fun i => element n (if (element n mask i).msb then b else a) i

/-- The signs of the first `count` elements, as pmovmskb gathers them. -/
def signs (n count : Nat) (a : BitVec w) : BitVec 64 :=
  build 64 1 count fun i => BitVec.ofBool (element n a i).msb

/-- vperm2f128: a lane chosen among the four, or zero. -/
def chooseLane (a b : BitVec w) (control : Nat) : Lane :=
  if control.testBit 3 then 0
  else element 128 (if control.testBit 1 then b else a) (control &&& 1)

end X86.Vec
