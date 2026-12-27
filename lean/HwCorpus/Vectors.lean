import HwCorpus.Format

/-!
The vector forms: one instruction, several starting states and what each became
(`docs/spec/hardware-corpus-format.md`, "Vector forms"). Nothing here knows any instruction
semantics.
-/

namespace HwCorpus

/-! ## The starting state -/

/-- The generator's state is the `StateM` state. -/
abbrev Draws := StateM UInt64

namespace Draws

def next : Draws UInt64 := modifyGet fun s => (draw s 1, advance s 1)
def integer : Draws UInt64 := modifyGet fun s => (interesting s, advance s (interestingDraws s))

/-- `count` lanes of `width` bytes, each from four bits of a draw, which is new every 16 lanes. -/
def nibbles (count width : Nat) (value : Nat → UInt64) : Draws ByteArray := do
  let mut bytes := .emptyWithCapacity 64
  let mut bits := 0
  for i in [0:count] do
    if i % 16 = 0 then bits ← next
    bytes := pushLow bytes (value (bits >>> (4 * (i % 16)).toUInt64 &&& 15).toNat) width
  return bytes
where
  pushLow (bytes : ByteArray) (v : UInt64) (width : Nat) : ByteArray :=
    Nat.fold width (fun i _ bytes => bytes.push (v >>> (8 * i).toUInt64).toUInt8) bytes

def eight (item : Draws UInt64) : Draws ByteArray := do
  let mut bytes := .emptyWithCapacity 64
  for _ in [0:8] do bytes := pushU64 bytes (← item)
  return bytes

def bytePatterns : Array UInt64 := #[
  0x00, 0x01, 0x02, 0x07, 0x08, 0x0f, 0x10, 0x3f, 0x40, 0x7e, 0x7f, 0x80, 0x81, 0xaa, 0xfe, 0xff]
def wordPatterns : Array UInt64 := #[
  0x0000, 0x0001, 0x000f, 0x0010, 0x007f, 0x0080, 0x00ff, 0x0100,
  0x7ffe, 0x7fff, 0x8000, 0x8001, 0xff7f, 0xff80, 0xfffe, 0xffff]
def dwordPatterns : Array UInt64 := #[
  0x00000000, 0x00000001, 0x0000001f, 0x00000020, 0x00007fff, 0x00008000, 0x0000ffff, 0x00010000,
  0x7ffffffe, 0x7fffffff, 0x80000000, 0x80000001, 0xffff7fff, 0xffff8000, 0xfffffffe, 0xffffffff]

/-- `count` indices for a gather or scatter around the window, as 64-bit two's complement. -/
def indices (count : Nat) : Draws (Array UInt64) := do
  let mut found := #[]
  for i in [0:count] do
    let d ← next
    found := found.push <|
      if d &&& 3 = 0 ∧ i ≠ 0 then found[(d >>> 2).toNat % i]! else (d >>> 2) % 112 - 56
  return found

/-- An opmask register. -/
def mask : Draws UInt64 := do
  match (← next) % 8 with
  | 0 => return 0
  | 1 => return 0xffffffffffffffff
  | 2 => return 1 <<< ((← next) % 64)
  | 3 => return (← next) &&& (← next)
  | 4 => return (← next) ||| (← next)
  | 5 => return (← next) &&& 0xff
  | _ => next

def ordinaryShapes : UInt64 := 12

/-- 64 bytes of one of the shapes. -/
def fill (pool : Array UInt64) (shape : Nat) : Draws ByteArray := do
  let pushLow := nibbles.pushLow
  match shape with
  | 0 => eight next
  | 1 => nibbles 64 1 (bytePatterns[·]!)
  | 2 => nibbles 32 2 (wordPatterns[·]!)
  | 3 => nibbles 16 4 (dwordPatterns[·]!)
  | 4 => eight integer
  | 5 =>
    let width := 1 <<< ((← next) % 4).toNat
    let mut bytes := .empty
    for _ in [0:64 / width] do
      bytes := pushLow bytes ((← next) % (16 * width + 3).toUInt64) width
    return bytes
  | 6 =>
    let which := (← next) % 8
    let width : UInt64 := 8 <<< ((← next) % 4)
    let low : UInt64 ← if which < 3 then pure ((← next) % width)
      else if which < 7 then pure (width + (← next) % 3 - 1)
      else integer
    let mut bytes := pushU64 .empty low
    for _ in [0:7] do bytes := pushU64 bytes (← next)
    return bytes
  | 7 =>
    let width := 1 <<< ((← next) % 4).toNat
    let mut bytes := .empty
    let mut bits := 0
    for i in [0:64 / width] do
      if i % 32 = 0 then bits ← next
      bytes := pushLow bytes pool[(bits >>> (2 * (i % 32)).toUInt64 &&& 3).toNat]! width
    return bytes
  | 8 =>
    let bytes ← eight next
    let keep := (← next) &&& (← next)
    return Nat.fold 64 (fun i _ kept =>
      kept.push (if keep.toNat.testBit i then bytes.get! i else 0)) .empty
  | 9 => nibbles 64 1 fun n => if n = 15 then 0 else (0x61 + n % 4).toUInt64
  | 10 =>
    let d ← next
    return ByteArray.mk (.replicate 64 (if d &&& 1 = 1 then 0xff else 0))
  | 11 =>
    let v ← integer
    eight (pure v)
  | 12 => return (← indices 16).foldl (fun bytes v => pushLow bytes v 4) .empty
  | 13 => return (← indices 8).foldl pushU64 .empty
  | _ =>
    let low ← indices 8
    let mut bytes := .empty
    for v in low do bytes := pushU64 bytes (v &&& (0xffffffff : UInt64) ||| (← next) <<< 32)
    return bytes

end Draws

def windowBase : Nat := 0x404e00
def windowBytes : Nat := 1024

structure VectorState where
  gpr : Array UInt64
  rflags : UInt64
  mxcsr : UInt32
  opmask : Array UInt64
  zmm : Array ByteArray
  window : ByteArray
  /-- The abridged tag word and the registers, both by physical number. -/
  x87Tags : UInt8
  x87Status : UInt16
  x87 : Array ByteArray

open Draws in
def VectorState.derive (x87Drawn : Bool) (shaped : Option (Nat × Nat)) : Draws VectorState := do
  let mut pool := #[]
  for _ in [0:4] do pool := pool.push (← integer)
  let mut gpr := #[]
  for _ in [0:16] do gpr := gpr.push (← integer)
  let rflags := (← next) &&& arithmeticFlags
  let d ← next
  let mxcsr : UInt32 := if d &&& 1 = 1 then 0x1f80 else (d >>> 16 &&& 0xffff).toUInt32
  let mut opmask := #[]
  for _ in [0:8] do opmask := opmask.push (← mask)
  let mut zmm := #[]
  for i in [0:zmmCount] do
    let drawn := ((← next) % ordinaryShapes).toNat
    zmm := zmm.push (← fill pool (match shaped with
      | some (register, shape) => if register = i then shape else drawn
      | none => drawn))
  let mut window := .emptyWithCapacity windowBytes
  for _ in [0:windowBytes / 64] do
    window := window ++ (← fill pool ((← next) % ordinaryShapes).toNat)
  let mut x87Tags : UInt8 := 0
  let mut x87Status : UInt16 := 0
  let mut x87 := .replicate 8 (ByteArray.mk (.replicate 10 0))
  if x87Drawn then
    x87Status := (((← next) % 8) <<< 11).toUInt16
    x87Tags := (← next).toUInt8
    x87 := #[]
    for _ in [0:8] do
      let mantissa := (← fill pool ((← next) % ordinaryShapes).toNat).extract 0 8
      x87 := x87.push (nibbles.pushLow mantissa (← next) 2)
  return { gpr, rflags, mxcsr, opmask, zmm, window, x87Tags, x87Status, x87 }

/-- What `vector_runner --derive-hash` prints. -/
def pinnedVectorHash : UInt64 := 0xa69041d8d545a738

/-- FNV-1a of 64 states: the general and vector registers, the window, the masks and the first 160
bytes of the FXSAVE image. -/
def deriveVectorHash : UInt64 := Id.run do
  let mut bytes := .empty
  for seed in [0:64] do
    let s := (VectorState.derive true (some (seed % 32, 12 + seed % 3))).run seed.toUInt64 |>.1
    bytes := s.gpr.foldl pushU64 bytes
    bytes := s.zmm.foldl (· ++ ·) bytes
    bytes := s.opmask.foldl pushU64 (bytes ++ s.window)
    bytes := pushU64 bytes ((0x37f : UInt64) ||| s.x87Status.toUInt64 <<< 16 ||| s.x87Tags.toUInt64 <<< 32)
    bytes := pushU64 (pushU64 (pushU64 bytes 0) 0) s.mxcsr.toUInt64
    for i in [0:8] do
      bytes := bytes ++ s.x87[((s.x87Status >>> 11).toNat + i) % 8]! ++ ByteArray.mk (.replicate 6 0)
  return fnv bytes

/-! ## The file -/

/-- How much of a vector register changed. -/
inductive VectorChange where
  /-- The low bytes, with the rest zero or as before. -/
  | low (bytes : ByteArray) (zeroed : Bool)
  /-- The new doublewords. -/
  | doublewords (lanes : Array (Option UInt32))

structure VectorResult where
  /-- `none` when it completed. -/
  fault : Option UInt8
  vectors : Array (Nat × VectorChange)
  opmask : Array (Nat × UInt64)
  gpr : Array (Nat × UInt64)
  rflags : Option UInt64
  /-- By offset in the window. -/
  memory : Array (Nat × ByteArray)
  x87 : Option (UInt16 × UInt16 × UInt8 × Array (Option ByteArray))

structure VectorRow where
  code : ByteArray
  compat : Bool
  x87Drawn : Bool
  registers : Array (Nat × UInt64)
  shaped : Option (Nat × Nat)
  seed : UInt32
  results : Array VectorResult

structure VectorSection where
  name : String
  rows : Nat
  /-- Where the rows are in the file. -/
  start : Nat
  size : Nat

open Reader

def smallSize : Reader Nat := do
  let code ← u8
  if code > 7 then fail s!"size {code}"
  return if code = 0 then 0 else 1 <<< (code.toNat - 1)

def registerNumber (count : Nat) : Reader Nat := do
  let register := (← u8).toNat
  if register ≥ count then fail s!"register {register}"
  return register

def smallRegister (count : Nat) : Reader (Nat × UInt64) := do
  let register ← registerNumber count
  let size ← smallSize
  if size > 8 then fail s!"a register of {size} bytes"
  return (register, ← number size)

def readVectorResult : Reader VectorResult := do
  let fault ← match ← u8 with
    | 0xff => pure none
    | vector => pure (some vector)
  let parts ← u8
  if parts > 0x3f then fail s!"result parts {parts}"
  let has (bit : Nat) : Bool := parts.toNat.testBit bit
  let list {α} (bit : Nat) (item : Reader α) : Reader (Array α) := do
    repeated (← if has bit then u8 else pure 0).toNat item
  let vectors ← list 0 do
    let register ← registerNumber zmmCount
    let form ← u8
    let change ← if form = 0x10 then do
        pure (VectorChange.doublewords (← present (← u16).toUInt64 16 u32))
      else if form < 0x10 then do
        let code := form &&& 7
        pure (.low (← take (if code = 0 then 0 else 1 <<< (code.toNat - 1))) (form &&& 8 ≠ 0))
      else fail s!"vector form {form}"
    return (register, change)
  let opmask ← list 1 (smallRegister 8)
  let gpr ← list 2 (smallRegister 16)
  let rflags ← if has 3 then do pure (some (← u16).toUInt64) else pure none
  if rflags.getD 0 &&& ~~~arithmeticFlags ≠ 0 then fail "flags that are not arithmetic"
  let memory ← list 4 do
    let offset := (← u16).toNat
    let bytes ← take (← u8).toNat
    if offset + bytes.size > windowBytes then fail "a run outside the window"
    return (offset, bytes)
  let x87 ← if has 5 then
      pure (some (← u16, ← u16, ← u8, ← present (← u8).toUInt64 8 (take 10)))
    else pure none
  return { fault, vectors, opmask, gpr, rflags, memory, x87 }

def readVectorRow : Reader VectorRow := do
  let code ← take (← u8).toNat
  let flags ← u8
  if flags > 0x1f then fail s!"row flags {flags}"
  let registers ← repeated (flags >>> 2 &&& 3).toNat do
    let register ← registerNumber 16
    let value ← u32
    pure (register, (value.toBitVec.signExtend 64).toNat.toUInt64)
  let shaped ← if flags &&& 0x10 ≠ 0 then do
      let register ← registerNumber zmmCount
      let shape := (← u8).toNat
      if shape > 14 then fail s!"shape {shape}"
      pure (some (register, shape))
    else pure none
  let seed ← u32
  let results ← repeated (← u8).toNat readVectorResult
  return { code, compat := flags &&& 1 ≠ 0, x87Drawn := flags &&& 2 ≠ 0, registers, shaped, seed
           results }

def vectorMagic : ByteArray := "HWV1".toUTF8
def isVectors (bytes : ByteArray) : Bool := bytes.extract 0 4 == vectorMagic

def readVectorSections : Reader (Array VectorSection) := do
  if (← take 4) != vectorMagic then fail "not an HWV1 file"
  let _processor ← take 3
  let sections ← repeated (← u16).toNat do
    let name ← text (← u8).toNat
    let rows ← nat32
    let size ← nat32
    let start ← get
    if start + size > (← read).size then fail "the file ends early"
    set (start + size)
    return { name, rows, start, size }
  if (← get) ≠ (← read).size then fail "trailing bytes"
  return sections

def parseVectorSections (file : ByteArray) : Except String (Array VectorSection) :=
  match readVectorSections.run file |>.run 0 with
  | .ok sections _ => .ok sections
  | .error message _ => .error message

def VectorSection.parse (s : VectorSection) (file : ByteArray) : Except String (Array VectorRow) :=
  let all : Reader (Array VectorRow) := do
    let rows ← repeated s.rows readVectorRow
    if (← get) ≠ s.start + s.size then fail "the rows have another length"
    return rows
  match all.run file |>.run s.start with
  | .ok rows _ => .ok rows
  | .error message _ => .error s!"{s.name}: {message}"

end HwCorpus
