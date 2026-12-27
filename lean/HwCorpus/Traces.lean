import HwCorpus.Format

/-!
Single-step traces: what each instruction of a case changed on the processor
(`docs/spec/hardware-corpus-format.md`, "Single-step traces"). Nothing here knows any instruction
semantics.
-/

namespace HwCorpus

/-! SHA-256, by which a trace names the case it is of. -/
namespace Sha256

def constants : Array UInt32 := #[
  0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
  0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
  0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
  0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
  0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
  0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
  0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
  0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2]

def initial : Array UInt32 := #[0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f,
  0x9b05688c, 0x1f83d9ab, 0x5be0cd19]

def rotate (x : UInt32) (n : UInt32) : UInt32 := x >>> n ||| x <<< (32 - n)

/-- The big-endian word at `at'`. -/
def word (bytes : ByteArray) (at' : Nat) : UInt32 :=
  Nat.fold 4 (fun i _ w => w <<< 8 ||| (bytes.get! (at' + i)).toUInt32) 0

def compress (hash : Array UInt32) (bytes : ByteArray) (block : Nat) : Array UInt32 := Id.run do
  let mut w := Array.mkEmpty 64
  for i in [0:16] do w := w.push (word bytes (block + 4 * i))
  for i in [16:64] do
    let a := w[i - 15]!
    let b := w[i - 2]!
    w := w.push (w[i - 16]! + (rotate a 7 ^^^ rotate a 18 ^^^ a >>> 3) + w[i - 7]!
      + (rotate b 17 ^^^ rotate b 19 ^^^ b >>> 10))
  let mut (a, b, c, d) := (hash[0]!, hash[1]!, hash[2]!, hash[3]!)
  let mut (e, f, g, h) := (hash[4]!, hash[5]!, hash[6]!, hash[7]!)
  for i in [0:64] do
    let first := h + (rotate e 6 ^^^ rotate e 11 ^^^ rotate e 25) + ((e &&& f) ^^^ (~~~e &&& g))
      + constants[i]! + w[i]!
    let second := (rotate a 2 ^^^ rotate a 13 ^^^ rotate a 22) + ((a &&& b) ^^^ (a &&& c) ^^^ (b &&& c))
    (h, g, f, e) := (g, f, e, d + first)
    (d, c, b, a) := (c, b, a, first + second)
  return Array.zipWith (· + ·) hash #[a, b, c, d, e, f, g, h]

def digest (message : ByteArray) : Array UInt32 := Id.run do
  let zeros := (119 - message.size % 64) % 64
  let mut bytes := message.push 0x80
  for _ in [0:zeros] do bytes := bytes.push 0
  for i in [0:8] do bytes := bytes.push ((message.size * 8) >>> (56 - 8 * i)).toUInt8
  let mut hash := initial
  for block in [0:bytes.size / 64] do hash := compress hash bytes (64 * block)
  return hash

end Sha256

/-- What a trace says of the case it is of, so that one made anew is not taken for it: the first
eight bytes, as a little-endian number, of the hash of all the case starts from. -/
def Case.fingerprint (case : Case) (blob : ByteArray) : UInt64 := Id.run do
  let little (bytes : ByteArray) (count value : Nat) : ByteArray :=
    Nat.fold count (fun i _ bytes => bytes.push (value >>> (8 * i)).toUInt8) bytes
  let mut bytes := little (little blob 4 case.entry) 8 case.seed.toNat
  bytes := bytes.push case.overrides.size.toUInt8
  for { register, value } in case.overrides do bytes := little (bytes.push register) 8 value.toNat
  let hash := Sha256.digest bytes
  let swapped (w : UInt32) : UInt64 :=
    (w >>> 24 ||| (w >>> 8 &&& (0xff00 : UInt32)) ||| (w <<< 8 &&& (0xff0000 : UInt32)) ||| w <<< 24).toUInt64
  return swapped hash[0]! ||| swapped hash[1]! <<< 32

/-- How a trace ended. -/
inductive TraceEnd where
  /-- It has all that was kept of the case, and the case goes on. -/
  | cut
  /-- Before the case's final hlt. -/
  | halted
  | fault
deriving BEq, Repr

structure Trace where
  category : String
  case : Nat
  fingerprint : UInt64
  ending : TraceEnd
  records : Nat
  /-- Where the records are in the file. -/
  start : Nat
  size : Nat

structure TraceFault where
  vector : UInt8
  errorCode : UInt64
  /-- Only for a page fault. -/
  cr2 : Option UInt64

/-- What one trap of the processor found changed. Differences are to be added to the state before
it, or exclusive-ored; the rest are the new values. -/
structure Record where
  /-- The sum of several steps, which says nothing about any one of them. -/
  skip : Bool
  rip : UInt64
  gpr : Array (Option UInt64)
  rflagsChanged : UInt64
  memory : Array (Nat × ByteArray)
  mxcsrChanged : UInt64
  opmask : Array (Option UInt64)
  /-- By register, the new 8-byte lanes. -/
  zmm : Array (Option (Array (Option UInt64)))
  /-- Control, status and abridged tag word, and the changed registers by physical number. -/
  x87 : Option (UInt16 × UInt16 × UInt8 × Array (Option ByteArray))
  selectors : Array (Option UInt16)
  /-- RFLAGS bits in the low half, FSW bits from bit 16 on. -/
  undefined : Nat
  fault : Option TraceFault

namespace Record
/-- The bit of `undefined` that says the whole result is up to the processor, and only where it
goes on is not. -/
def resultUndefined : Nat := 31
end Record

namespace Reader

/-- Seven bits a byte, lowest first; the last byte has bit 7 clear. -/
def varint : Reader UInt64 := do
  let mut value : Nat := 0
  for i in [0:10] do
    let byte ← u8
    value := value ||| (byte &&& 0x7f).toNat <<< (7 * i)
    if byte < 0x80 then
      if value ≥ 2 ^ 64 then fail "a number of more than 64 bits"
      return value.toUInt64
  fail "a number of more than 64 bits"

/-- A difference, whose sign is in its lowest bit: 2n for n and 2n - 1 for -n. -/
def signedVarint : Reader UInt64 := do
  let value ← varint
  return if value &&& 1 = 0 then value >>> 1 else ~~~(value >>> 1)

end Reader

open Reader

def readRecord : Reader Record := do
  let parts ← u8
  if parts &&& 0x80 ≠ 0 then fail s!"record parts {parts}"
  let has (bit : Nat) : Bool := parts.toNat.testBit bit
  let rip ← signedVarint
  let gpr ← present (← if has 1 then varint else pure 0) 16 signedVarint
  let rflagsChanged ← if has 2 then varint else pure 0
  let memory ← repeated (← if has 3 then varint else pure 0).toNat do
    return ((← varint).toNat, ← take (← varint).toNat)
  let more ← if has 4 then u8 else pure 0
  if more > 0x1f then fail s!"extended state parts {more}"
  let hasMore (bit : Nat) : Bool := more.toNat.testBit bit
  let mxcsrChanged ← if hasMore 0 then varint else pure 0
  let opmask ← present (← if hasMore 1 then u8 else pure 0).toUInt64 8 varint
  let zmm ← present (← if hasMore 2 then varint else pure 0) 32 do
    present (← u8).toUInt64 8 u64
  let x87 ← if hasMore 3 then
      pure (some (← u16, ← u16, ← u8, ← present (← u8).toUInt64 8 (take 10)))
    else pure none
  let selectors ← present (← if hasMore 4 then u8 else pure 0).toUInt64 6 u16
  let undefined ← if has 5 then varint else pure 0
  let fault ← if has 6 then do
      let vector ← u8
      pure (some { vector, errorCode := ← varint
                   cr2 := ← if vector = pageFaultVector then some <$> varint else pure none })
    else pure none
  return { skip := has 0, rip, gpr, rflagsChanged, memory, mxcsrChanged, opmask, zmm, x87
           selectors, undefined := undefined.toNat, fault }

def readTraces : Reader (Array Trace) := do
  if (← take 4) != "HWT1".toUTF8 then fail "not an HWT1 file"
  let categories ← repeated (← u8).toNat do text (← u8).toNat
  let traces ← repeated (← nat32) do
    let number := (← u8).toNat
    let some category := categories[number]? | fail s!"no category {number}"
    let case ← nat32
    let fingerprint ← u64
    let ending ← match ← u8 with
      | 0 => pure TraceEnd.cut
      | 1 => pure .halted
      | 2 => pure .fault
      | other => fail s!"end {other}"
    let records ← nat32
    let size ← nat32
    let start ← get
    if start + size > (← read).size then fail "the file ends early"
    set (start + size)
    return { category, case, fingerprint, ending, records, start, size }
  if (← get) ≠ (← read).size then fail "trailing bytes"
  return traces

def parseTraces (file : ByteArray) : Except String (Array Trace) :=
  match readTraces.run file |>.run 0 with
  | .ok traces _ => .ok traces
  | .error message _ => .error message

def Trace.parse (t : Trace) (file : ByteArray) : Except String (Array Record) :=
  let all : Reader (Array Record) := do
    let records ← repeated t.records readRecord
    if (← get) ≠ t.start + t.size then fail "the records have another length"
    return records
  match all.run file |>.run t.start with
  | .ok records _ => .ok records
  | .error message _ => .error message

end HwCorpus
