import HwCorpus.Traces

/-!
Floating-point operations as tables (`float_arithmetic.bin` and the others;
`docs/spec/hardware-corpus-format.md`, "HWO1"): a function's result and flags for every operand in
every mode, with the forms that computed it. Nothing here knows any instruction semantics.
-/

namespace HwCorpus

/-- The operands of every case, a column each. -/
structure OperandSet where
  sizes : Array Nat
  columns : Array ByteArray
  cases : Nat
deriving Inhabited

def littleEndian (bytes : ByteArray) (start size : Nat) : Nat :=
  Nat.fold size (fun i _ n => n <<< 8 ||| (bytes.get! (start + size - 1 - i)).toNat) 0

def OperandSet.value (set : OperandSet) (operand case : Nat) : Nat :=
  let size := set.sizes[operand]!
  littleEndian set.columns[operand]! (case * size) size

structure OperationForm where
  name : String
  code : ByteArray
  lanes : Nat
  /-- An embedded rounding mode, or 0xff. -/
  rounding : UInt8
  /-- With `{er}` or `{sae}`, which leave the flags alone. -/
  quiet : Bool
deriving Inhabited

structure UnmaskedCase where
  /-- Lane `n` holds the case `start + n * stride`. -/
  start : Nat
  stride : Nat
  mode : Nat
  masks : Nat
  /-- The flags afterwards, and bit 6 if the instruction raised #XM. -/
  status : Nat

/-- Cases of one form with exceptions unmasked. -/
structure UnmaskedGroup where
  form : Nat
  /-- The destination: 0 zmm0, 1 k1, 2 rax, 3 RFLAGS. -/
  sink : Nat
  /-- The operand the destination holds before, or 0xff. -/
  preloaded : Nat
  code : ByteArray
  cases : Array UnmaskedCase

inductive StatusKind where
  | none | mxcsr | x87
deriving DecidableEq

structure Operation where
  name : String
  operands : OperandSet
  resultBytes : Nat
  status : StatusKind
  compared : UInt16
  modes : Array Nat
  forms : Array OperationForm
  /-- By mode and case. -/
  results : Array (Array Nat)
  flags : Array (Array UInt16)
  unmasked : Array UnmaskedGroup

/-- The mode whose results a form has under the control word of `mode`. -/
def Operation.expectedMode (t : Operation) (form : OperationForm) (mode : Nat) : Nat :=
  if form.rounding = 0xff then mode
  else
    let word := (t.modes[mode]! ||| 3 <<< 13) ^^^ (3 - form.rounding.toNat) <<< 13
    (t.modes.findIdx? (· = word)).getD t.modes.size

/-- What a value takes in an array. -/
def slotOf (bytes : Nat) : Nat := if bytes = 10 then 16 else bytes

/-- A file, its tables not yet parsed. -/
structure OperationFile where
  sets : Array ByteArray
  tables : Array (String × ByteArray)

open Reader

def isOperations (file : ByteArray) : Bool := file.extract 0 4 = "HWO1".toUTF8

def readOperationFile : Reader OperationFile := do
  if (← take 4) ≠ "HWO1".toUTF8 then fail "not a file of operations"
  let sets ← repeated (← u16).toNat do take (← nat32)
  let tables ← repeated (← u16).toNat do return (← text (← u8).toNat, ← take (← nat32))
  if (← get) ≠ (← read).size then fail "trailing bytes"
  return { sets, tables }

def readOperandSet : Reader OperandSet := do
  let sizes ← repeated (← u8).toNat do return (← u8).toNat
  let mut lists := #[]
  for size in sizes do
    let count := (← u16).toNat
    lists := lists.push (← take (size * count), count)
  let product := lists.foldl (fun n (_, count) => n * count) 1
  let mut columns := #[]
  -- the last operand changes fastest
  let mut period := product
  for ((list, count), size) in lists.zip sizes do
    period := period / max count 1
    let mut column := ByteArray.emptyWithCapacity (product * size)
    for case in [0:product] do
      let at' := case / period % count * size
      column := column ++ list.extract at' (at' + size)
    columns := columns.push column
  let explicit ← nat32
  for _ in [0:explicit] do
    for (size, i) in sizes.zipIdx do
      let value ← take size
      columns := columns.modify i (· ++ value)
  if (← get) ≠ (← read).size then fail "trailing bytes"
  return { sizes, columns, cases := product + explicit }

/-- A varint of any size. -/
partial def bigVarint (shift : Nat := 0) : Reader Nat := do
  let byte := (← u8).toNat
  let low := (byte % 128) <<< shift
  if byte < 128 then return low else return low ||| (← bigVarint (shift + 7))

def readOperation (name : String) (sets : Array OperandSet) : Reader Operation := do
  let some operands := sets[(← u16).toNat]? | fail "a bad operand set"
  let resultBytes := (← u8).toNat
  let status ← match ← u8 with
    | 0 => pure StatusKind.none
    | 1 => pure .mxcsr
    | 2 => pure .x87
    | n => fail s!"status {n}"
  let compared ← u16
  let modes ← repeated (← u8).toNat nat32
  let forms ← repeated (← u16).toNat do
    return { name := ← text (← u8).toNat, code := ← take (← u16).toNat, lanes := (← u8).toNat
             rounding := ← u8, quiet := (← u8) ≠ 0 : OperationForm }
  let mut results : Array (Array Nat) := #[]
  let mut flags : Array (Array UInt16) := #[]
  for _ in modes do
    let (reference, kind) := ((← u8).toNat, ← u8)
    let mut value := (results[reference]?).getD (.replicate operands.cases 0)
    let mut flag := (flags[reference]?).getD (.replicate operands.cases 0)
    let (entries, length) := (← nat32, ← nat32)
    let stop := (← get) + length
    let mut case := 0
    for _ in [0:entries] do
      case := case + (← bigVarint)
      if case ≥ operands.cases then fail s!"case {case}"
      if kind = 0 then
        let change ← bigVarint
        flag := flag.modify case (· ^^^ change.toUInt16)
        value := value.set! case (littleEndian (← take resultBytes) 0 resultBytes)
      else
        let token ← bigVarint
        let by' := token / 2
        let size := 2 ^ (8 * resultBytes)
        value := value.modify case fun old =>
          if by' % 2 = 0 then (old + by' / 2) % size else (old + size - (by' + 1) / 2 % size) % size
        if token % 2 = 1 then
          let change ← bigVarint
          flag := flag.modify case (· ^^^ change.toUInt16)
      case := case + 1
    if (← get) ≠ stop then fail "a stream of another length"
    results := results.push value
    flags := flags.push flag
  let unmasked ← repeated (← u16).toNat do
    let (form, sink, preloaded) := ((← u16).toNat, (← u8).toNat, (← u8).toNat)
    let code ← take (← u16).toNat
    let cases ← repeated (← u16).toNat do
      return { start := (← u16).toNat, stride := (← u16).toNat, mode := (← u8).toNat
               masks := (← u8).toNat, status := (← u8).toNat : UnmaskedCase }
    return { form, sink, preloaded, code, cases : UnmaskedGroup }
  if (← get) ≠ (← read).size then fail "trailing bytes"
  return { name, operands, resultBytes, status, compared, modes, forms, results, flags, unmasked }

def runReader {α} (reader : Reader α) (bytes : ByteArray) : Except String α :=
  match reader.run bytes |>.run 0 with
  | .ok value _ => .ok value
  | .error message _ => .error message

end HwCorpus
