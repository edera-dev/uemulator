import HwCorpus.Traces

/-!
The integer forms: one instruction with many inputs, of which only the changes are stored
(`docs/spec/hardware-corpus-format.md`, "Integer forms"). Nothing here knows any instruction
semantics.
-/

namespace HwCorpus

/-- Numbers of `width` bytes that a column takes its values from. -/
structure IntegerTable where
  width : Nat
  bytes : ByteArray
deriving Inhabited

/-- A target is a register, 16 for RFLAGS, or 17 and up for a cell. -/
structure IntegerColumn where
  target : Nat
  table : Nat
  stride : Nat

structure IntegerForm where
  group : String
  long : Bool
  code : ByteArray
  seed : UInt32
  firstRow : Nat
  rows : Nat
  /-- What is defined after a row that does not say so itself. -/
  mask : UInt16
  /-- Address and size of the memory that a row chooses. -/
  cells : Array (Nat × Nat)
  columns : Array IntegerColumn
  record : ByteArray
deriving Inhabited

structure IntegerFile where
  memorySeed : UInt32
  tables : Array IntegerTable
  forms : Array IntegerForm

/-- The starting state of a row. -/
structure IntegerInput where
  gpr : Array UInt64
  rflags : UInt64
  cells : Array UInt64

structure IntegerRow where
  mask : UInt16
  fault : Option TraceFault
  rip : UInt64
  rflags : UInt64
  gpr : Array UInt64
  memory : Array (Nat × ByteArray)

namespace IntegerRow

/-- In a mask: the registers and memory are defined. RFLAGS keeps this bit set. -/
def results : Nat := 1
/-- And bits 63:32 of rcx, rsi and rdi. -/
def upperHalves : Nat := 5

end IntegerRow

/-! ### The memory of the recorder's process -/

def integerScratch : Nat := 0x400000
def integerScratchBytes : Nat := 0x10000
def integerDrawnBytes : Nat := 0xf000
def integerStack : Nat := 0x7ff000
def integerStackBytes : Nat := 0x2000

/-- `count` bytes of `interesting` numbers, and the generator after them. -/
def interestingBytes (count : Nat) (seed : UInt64) : ByteArray × UInt64 :=
  Nat.fold (count / 8) (fun _ _ (bytes, s) =>
    (pushU64 bytes (interesting s), advance s (interestingDraws s))) (.emptyWithCapacity count, seed)

/-- Scratch and the stack, as every row finds them. -/
def IntegerFile.memory (file : IntegerFile) : ByteArray × ByteArray :=
  let (scratch, s) := interestingBytes integerDrawnBytes (file.memorySeed.toUInt64 <<< 32 ||| 0xff)
  (scratch, (interestingBytes integerStackBytes s).1)

/-! ### Parsing -/

open Reader

def isIntegers (file : ByteArray) : Bool := file.extract 0 4 = "HWI1".toUTF8

def readIntegers : Reader IntegerFile := do
  if (← take 4) ≠ "HWI1".toUTF8 then fail "not a file of integer forms"
  discard <| take 16
  let memorySeed ← u32
  let tables ← repeated (← nat32) do
    let width := (← u8).toNat
    if width = 0 ∨ width > 8 then fail s!"a table of {width} bytes"
    let count := (← u16).toNat
    if count = 0 then fail "an empty table"
    return { width, bytes := ← take (width * count) : IntegerTable }
  let groups ← repeated (← nat32) do text (← u8).toNat
  let forms ← repeated (← nat32) do
    let group ← u16
    let some group := groups[group.toNat]? | fail s!"group {group}"
    let long ← match ← u8 with
      | 1 => pure true
      | 2 => pure false
      | mode => fail s!"mode {mode}"
    let code ← take (← u8).toNat
    let seed ← u32
    let firstRow ← nat32
    let rows := (← u16).toNat
    let mask ← u16
    let cells ← repeated (← u8).toNat do return (← nat32, (← u8).toNat)
    let columns ← repeated (← u8).toNat do
      let (target, table, stride) := ((← u8).toNat, (← u16).toNat, (← u16).toNat)
      if target ≥ 17 + cells.size ∨ table ≥ tables.size ∨ stride = 0 then fail "a bad column"
      return { target, table, stride : IntegerColumn }
    return { group, long, code, seed, firstRow, rows, mask, cells, columns
             record := ← take (← nat32) }
  if (← get) ≠ (← read).size then fail "trailing bytes"
  return { memorySeed, tables, forms }

def parseIntegers (file : ByteArray) : Except String IntegerFile :=
  match readIntegers.run file |>.run 0 with
  | .ok file _ => .ok file
  | .error message _ => .error message

def IntegerTable.at (t : IntegerTable) (index : Nat) : UInt64 :=
  let start := index % (t.bytes.size / t.width) * t.width
  Nat.fold t.width (fun i _ n => n <<< 8 ||| (t.bytes.get! (start + t.width - 1 - i)).toUInt64) 0

def IntegerForm.input (form : IntegerForm) (tables : Array IntegerTable) (row : Nat) :
    IntegerInput := Id.run do
  let state (target : Nat) : UInt64 :=
    form.seed.toUInt64 <<< 32 ||| row.toUInt64 <<< 8 ||| target.toUInt64
  let mut gpr := (Array.range 16).map (interesting <| state ·)
  let mut rflags := draw (state 16) 1 &&& 0x8d5
  let mut cells := (Array.range form.cells.size).map fun i => interesting (state (17 + i))
  gpr := gpr.set! 4 0x800000
  for column in form.columns do
    let value := tables[column.table]!.at (row / column.stride)
    if column.target < 16 then gpr := gpr.set! column.target value
    else if column.target = 16 then rflags := value
    else cells := cells.set! (column.target - 17) value
  unless form.long do gpr := gpr.map (· &&& 0xffffffff)
  return { gpr, rflags := rflags ||| 0x202, cells }

def readIntegerRow (form : IntegerForm) (input : IntegerInput) : Reader IntegerRow := do
  let header := (← u8).toNat
  let mask ← if header.testBit 7 then u16 else pure form.mask
  let fault ← if header.testBit 5 then do
      let vector ← u8
      pure (some { vector, errorCode := ← varint
                   cr2 := ← if vector = pageFaultVector then some <$> varint else pure none })
    else pure none
  let expected := codeBase.toUInt64 + if fault.isSome then 0 else form.code.size.toUInt64
  let rip := expected ^^^ (← if header.testBit 4 then varint else pure 0)
  let rflags := input.rflags ^^^ (← if header.testBit 3 then varint else pure 0)
  let count ← if header % 8 = 7 then (·.toNat) <$> u8 else pure (header % 8)
  let mut gpr := input.gpr
  for _ in [0:count] do
    let register := (← u8).toNat
    if register ≥ 16 then fail s!"register {register}"
    let bytes := (← u8).toNat
    for i in [0:8] do
      if bytes.testBit i then
        let shift := (8 * i).toUInt64
        let value := (← u8).toUInt64
        gpr := gpr.modify register fun old => old &&& ~~~((0xff : UInt64) <<< shift) ||| value <<< shift
  let memory ← if header.testBit 6 then repeated (← u8).toNat do
      let address := integerScratch + (← varint).toNat
      return (address, ← take (← varint).toNat)
    else pure #[]
  return { mask, fault, rip, rflags, gpr, memory }

/-- Every input of a form with what became of it. -/
def IntegerForm.parse (form : IntegerForm) (tables : Array IntegerTable) :
    Except String (Array (Nat × IntegerInput × IntegerRow)) :=
  let all : Reader (Array (Nat × IntegerInput × IntegerRow)) := do
    let mut rows := #[]
    for i in [0:form.rows] do
      let row := form.firstRow + i
      let input := form.input tables row
      rows := rows.push (row, input, ← readIntegerRow form input)
    if (← get) ≠ form.record.size then fail "the rows have another length"
    return rows
  match all.run form.record |>.run 0 with
  | .ok rows _ => .ok rows
  | .error message _ => .error message

end HwCorpus
