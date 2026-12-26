/-!
The generator a case's starting state comes from: splitmix64, and the two biased distributions
drawn from it. `docs/spec/hardware-corpus-format.md` specifies them ("The starting state").

splitmix64 is a counter: the state after `n` draws is `seed + n * gamma`. So a value and the number
of draws it takes are two functions of the state before it, and neither allocates a pair.
-/

namespace HwCorpus

def gamma : UInt64 := 0x9e3779b97f4a7c15

/-- The output of a draw that moved the state to `state`. -/
@[inline] def mix (state : UInt64) : UInt64 :=
  let z := (state ^^^ (state >>> 30)) * 0xbf58476d1ce4e5b9
  let z := (z ^^^ (z >>> 27)) * 0x94d049bb133111eb
  z ^^^ (z >>> 31)

/-- The `n`th draw (from 1) of a generator in `state`. -/
@[inline] def draw (state n : UInt64) : UInt64 := mix (state + n * gamma)

@[inline] def advance (state n : UInt64) : UInt64 := state + n * gamma

def boundaries : Array UInt64 := #[
  0x7f, 0x80, 0xff, 0x7fff, 0x8000, 0xffff, 0x7fffffff, 0x80000000,
  0xffffffff, 0x7fffffffffffffff, 0x8000000000000000, 0x100000000,
  0xffffffff00000000, 0x8000000000000001, 0x8080808080808080, 0x0101010101010101]

def singles : Array UInt64 := #[
  0x00000000, 0x80000000, 0x3f800000, 0xbf800000, 0x3fc00000, 0x3dcccccd, 0x40400000, 0xc0200000,
  0x501502f9, 0x2edbe6ff, 0x7f800000, 0xff800000, 0x7fc00000, 0x7f800001, 0x00000001, 0x7f7fffff,
  0x4b800001, 0x3f000000, 0x477fe000, 0xf149f2ca, 0x00800000, 0x807fffff, 0x47f12065, 0x4f000000,
  0xcf000001, 0x3eaaaaab, 0x40e00000, 0x437f8000, 0xbf400000, 0x7e967699, 0x4f800000, 0xffc00001]

def doubles : Array UInt64 := #[
  0x0000000000000000, 0x8000000000000000, 0x3ff0000000000000, 0xbff8000000000000,
  0x3fb999999999999a, 0x7ff0000000000000, 0xfff0000000000000, 0x7ff8000000000000,
  0x7ff0000000000001, 0x0000000000000001, 0x7fefffffffffffff, 0x41e0000000000000,
  0xc3e0000000000000, 0x4415af1d78b58c40, 0x3fd5555555555555, 0x0010000000000000]

@[inline] def pickFrom (table : Array UInt64) (draw : UInt64) : UInt64 :=
  table[(draw % table.size.toUInt64).toNat]!

/-- An integer biased to boundaries: general registers, and one lane in eight. -/
def interesting (state : UInt64) : UInt64 :=
  match draw state 1 % 16 with
  | 0 => 0
  | 1 => 1
  | 2 => 0xffffffffffffffff
  | 3 => draw state 2 &&& 0xff
  | 4 => draw state 2 &&& 0xffff
  | 5 => draw state 2 &&& 0xffffffff
  | 6 => pickFrom boundaries (draw state 2)
  | 7 => pickFrom boundaries (draw state 2) + draw state 3 % 3 - 1
  | 8 => draw state 2 % 512 - 256
  | _ => draw state 2

/-- How many draws `interesting` takes. -/
def interestingDraws (state : UInt64) : UInt64 :=
  match draw state 1 % 16 with
  | 0 | 1 | 2 => 1
  | 7 => 3
  | _ => 2

/-- A 64-bit lane of a vector register or of scratch. -/
def lane (state : UInt64) : UInt64 :=
  match draw state 1 % 8 with
  | 4 => pickFrom singles (draw state 2) ||| pickFrom singles (draw state 3) <<< 32
  | 5 => pickFrom doubles (draw state 2)
  | 6 => draw state 2 &&& 0x00ff00ff00ff00ff
  | 7 => interesting (advance state 1)
  | _ => draw state 2

/-- How many draws `lane` takes. -/
def laneDraws (state : UInt64) : UInt64 :=
  match draw state 1 % 8 with
  | 4 => 3
  | 7 => 1 + interestingDraws (advance state 1)
  | _ => 2

def fnvBasis : UInt64 := 0xcbf29ce484222325
def fnvPrime : UInt64 := 0x100000001b3

@[inline] def fnvStep (hash : UInt64) (byte : UInt8) : UInt64 :=
  (hash ^^^ byte.toUInt64) * fnvPrime

/-- FNV-1a over `bytes[start, stop)`, continuing from `hash`. -/
def fnvRange (bytes : ByteArray) (start stop : Nat) (hash : UInt64) : UInt64 :=
  if h : start < stop ∧ start < bytes.size then
    fnvRange bytes (start + 1) stop (fnvStep hash bytes[start])
  else hash
termination_by stop - start

/-- FNV-1a over `count` zero bytes: each only multiplies by the prime. -/
partial def fnvZeros (count : Nat) (hash : UInt64) : UInt64 :=
  go count fnvPrime hash
where
  go (n : Nat) (power hash : UInt64) : UInt64 :=
    if n = 0 then hash
    else go (n / 2) (power * power) (if n % 2 = 1 then hash * power else hash)

def fnv (bytes : ByteArray) : UInt64 := fnvRange bytes 0 bytes.size fnvBasis

end HwCorpus
