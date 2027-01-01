import HwCorpus.Derive

/-! The reader of `HWC1` files (`docs/spec/hardware-corpus-format.md`). -/

namespace HwCorpus

structure X87 where
  fcw : UInt16
  fsw : UInt16
  ftw : UInt8
  /-- ST(0) to ST(7), 10 bytes each, in stack order. -/
  st : ByteArray

/-- Bytes of a region that differ from what the case started with (short equal gaps included). -/
structure Run where
  offset : Nat
  bytes : ByteArray
deriving Inhabited

structure Region where
  base : Nat
  size : Nat
  /-- FNV-1a of the whole region at the end. -/
  hash : UInt64
  /-- `none` when too much changed to list. In ascending order and disjoint. -/
  runs : Option (Array Run)

inductive StopKind where
  | halted
  | fault
deriving BEq, Repr

/-- What the processor left behind. An absent register kept its starting value. -/
structure Expected where
  stop : StopKind
  vector : UInt8
  errorCode : UInt32
  rip : UInt64
  gpr : Array (Option UInt64)
  rflags : UInt64
  mxcsr : UInt32
  x87 : Option X87
  zmm : Array (Option ByteArray)
  opmask : Array (Option UInt64)
  regions : Array Region
  /-- Only for a page fault. -/
  cr2 : Option UInt64
  /-- Selectors of cs, ss, ds, es, fs and gs, and the bases of fs and gs: only for a case that starts
  with segments of its own. -/
  segments : Option (Array UInt16 × Array UInt64)

structure Case where
  name : String
  source : String
  blob : Nat
  entry : Nat
  seed : UInt64
  overrides : Array Override
  /-- RFLAGS bits to compare in the low half, x87 status bits to ignore in the high half. -/
  flagsMask : UInt32
  expected : Expected

structure Corpus where
  blobs : Array ByteArray
  cases : Array Case

/-- A cursor over a file; an error names the offset. -/
abbrev Reader := ReaderT ByteArray (EStateM String Nat)

namespace Reader

def fail {α} (message : String) : Reader α := do throw s!"offset {← get}: {message}"

def take (size : Nat) : Reader ByteArray := do
  let bytes ← read
  let start ← get
  if start + size > bytes.size then fail "the file ends early"
  set (start + size)
  return bytes.extract start (start + size)

/-- A little-endian number of `size` bytes, at most 8. -/
def number (size : Nat) : Reader UInt64 := do
  let bytes ← read
  let start ← get
  if start + size > bytes.size then fail "the file ends early"
  set (start + size)
  let mut value : UInt64 := 0
  for i in [0:size] do
    value := value ||| (bytes.get! (start + i)).toUInt64 <<< (8 * i).toUInt64
  return value

def u8 : Reader UInt8 := return (← number 1).toUInt8
def u16 : Reader UInt16 := return (← number 2).toUInt16
def u32 : Reader UInt32 := return (← number 4).toUInt32
def u64 : Reader UInt64 := number 8
def nat32 : Reader Nat := return (← number 4).toNat

def text (size : Nat) : Reader String := do
  match String.fromUTF8? (← take size) with
  | some text => return text
  | none => fail "not UTF-8"

def repeated {α} (count : Nat) (item : Reader α) : Reader (Array α) := do
  let mut items := Array.mkEmpty count
  for _ in [0:count] do
    items := items.push (← item)
  return items

/-- One `item` for each of the low `count` bits of `mask` that is set. -/
def present {α} (mask : UInt64) (count : Nat) (item : Reader α) : Reader (Array (Option α)) := do
  let mut items := Array.mkEmpty count
  for i in [0:count] do
    if mask >>> i.toUInt64 &&& 1 = 1 then items := items.push (some (← item))
    else items := items.push none
  return items

end Reader

open Reader

def pageFaultVector : UInt8 := 14
/-- The run count of a region whose runs were left out. -/
def runsOmitted : Nat := 0xffffffff

def readRegion : Reader Region := do
  let base := (← u64).toNat
  let size ← nat32
  let hash ← u64
  let count ← nat32
  if count = runsOmitted then return { base, size, hash, runs := none }
  let mut runs := #[]
  let mut last := 0
  for _ in [0:count] do
    let offset ← nat32
    let bytes ← take (← u16).toNat
    if offset < last || offset + bytes.size > size then fail "a run out of order or bounds"
    last := offset + bytes.size
    runs := runs.push { offset, bytes }
  return { base, size, hash, runs := some runs }

def readExpected (segmented : Bool) : Reader Expected := do
  let stop ← match ← u8 with
    | 0 => pure .halted
    | 1 => pure .fault
    | other => fail s!"stop kind {other}"
  let vector ← u8
  let errorCode ← u32
  let rip ← u64
  let gpr ← present (← u16).toUInt64 16 u64
  let rflags ← u64
  let mxcsr ← u32
  let x87 ← match ← u8 with
    | 0 => pure none
    | 1 => do pure (some { fcw := ← u16, fsw := ← u16, ftw := ← u8, st := ← take 80 })
    | other => fail s!"x87 flag {other}"
  let zmm ← present (← u32).toUInt64 32 (take 64)
  let opmask ← present (← u8).toUInt64 8 u64
  let regions ← repeated (← u8).toNat readRegion
  let cr2 ← if stop == .fault && vector == pageFaultVector then some <$> u64 else pure none
  let segments ← if segmented then pure (some (← repeated 6 u16, ← repeated 2 u64)) else pure none
  return { stop, vector, errorCode, rip, gpr, rflags, mxcsr, x87, zmm, opmask, regions, cr2, segments }

def readCase (blobs : Nat) : Reader Case := do
  let name ← text (← u16).toNat
  let source ← text (← nat32)
  let blob ← nat32
  if blob ≥ blobs then fail s!"{name}: no blob {blob}"
  let entry ← nat32
  let seed ← u64
  let overrides ← repeated (← u8).toNat do return { register := ← u8, value := ← u64 }
  let flagsMask ← u32
  let size ← nat32
  let start ← get
  let expected ← readExpected (overrides.any (·.register == segmentsRegister))
  if (← get) ≠ start + size then fail s!"{name}: the record is not {size} bytes"
  return { name, source, blob, entry, seed, overrides, flagsMask, expected }

def magic : ByteArray := "HWC1".toUTF8

def isCorpus (bytes : ByteArray) : Bool := bytes.extract 0 4 == magic

def readCorpus : Reader Corpus := do
  if (← take 4) != magic then fail "not an HWC1 file"
  let blobs ← repeated (← nat32) do take (← nat32)
  let cases ← repeated (← nat32) (readCase blobs.size)
  if (← get) ≠ (← read).size then fail "trailing bytes"
  return { blobs, cases }

def Corpus.parse (bytes : ByteArray) : Except String Corpus :=
  match readCorpus.run bytes |>.run 0 with
  | .ok corpus _ => .ok corpus
  | .error message _ => .error message

/-- The opcode maps (`opcodes_*.bin`): LEB128 numbers `outcome | length << 2`. Returns how many
encodings have each of the outcomes undefined, defined and not compared. -/
def opcodeMapCounts (bytes : ByteArray) : Except String (Array Nat) := do
  let mut counts := #[0, 0, 0]
  let mut value := 0
  let mut shift := 0
  for byte in bytes do
    value := value ||| (byte &&& 0x7f).toNat <<< shift
    shift := shift + 7
    if byte < 0x80 then
      let outcome := value % 4
      if outcome > 2 then throw s!"outcome {outcome}"
      counts := counts.modify outcome (· + value / 4)
      value := 0
      shift := 0
  if shift ≠ 0 then throw "the last number is cut off"
  return counts

end HwCorpus
