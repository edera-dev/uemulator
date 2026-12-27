import HwCorpus.Traces

/-!
x87 instructions on whole register stacks (`float_images.bin`, `float_wrapped.bin`;
`docs/spec/hardware-corpus-format.md`, "HWX1"). Nothing here knows any instruction semantics.
-/

namespace HwCorpus

def extendedBytes : Nat := 10

/-- The x87 as an fnsave image shows it, the registers by physical number, with the memory operand
and the flags. -/
structure StackImage where
  status : UInt16
  /-- The full tag word, two bits to a register. -/
  tags : UInt16
  registers : Array ByteArray
  memory : ByteArray
  /-- OF, then the byte that lahf stores. -/
  flags : ByteArray

structure StackCase where
  control : UInt16
  before : StackImage
  after : StackImage

structure StackGroup where
  name : String
  /-- The status bits and those of lahf's byte that are compared: usually, after an invalid operation
  or with a quiet NaN in ST(0), and after an exception that stopped the instruction. -/
  compared : Array (UInt16 × UInt8)
  /-- The recorder's loop: `stackPrologue`, the instruction, fnsave and more. -/
  code : ByteArray
  cases : Array StackCase

/-- `frstor [rsi]` and `cmp r9, r9`. -/
def stackPrologue : ByteArray := ⟨#[0xdd, 0x26, 0x4d, 0x39, 0xc9]⟩

namespace StackImage

def top (i : StackImage) : Nat := i.status.toNat >>> 11 % 8

def quietNanOnTop (i : StackImage) : Bool :=
  let r := i.registers[i.top]!
  r.get! 9 ||| 0x80 = 0xff && r.get! 8 = 0xff && r.get! 7 ≥ 0xc0

end StackImage

/-- What is compared after a case. -/
def StackGroup.comparedIn (g : StackGroup) (c : StackCase) : UInt16 × UInt8 :=
  let raised := c.after.status
  if raised &&& ~~~c.control &&& 7 ≠ 0 then g.compared[2]!
  else if raised &&& 1 ≠ 0 || c.after.quietNanOnTop then g.compared[1]!
  else g.compared[0]!

open Reader

def isStacks (file : ByteArray) : Bool := file.extract 0 4 = "HWX1".toUTF8

def readStacks : Reader (Array StackGroup) := do
  if (← take 4) ≠ "HWX1".toUTF8 then fail "not a file of x87 register stacks"
  let list : Reader (Array ByteArray) := do repeated (← u16).toNat (take extendedBytes)
  let (values, operands) := (← list, ← list)
  let value (n : UInt8) : Reader ByteArray := do
    let some v := values[n.toNat]? | fail s!"value {n}"
    return v
  let groups ← repeated (← u16).toNat do
    let name ← text (← u8).toNat
    let compared ← repeated 3 do return (← u16, ← u8)
    let (length, count) := ((← u16).toNat, (← u16).toNat)
    let code ← take length
    if code.extract 0 stackPrologue.size ≠ stackPrologue then fail s!"{name} has another loop"
    let cases ← repeated count do
      let (control, status, used) := (← u16, ← u16, ← u8)
      let registers ← repeated 8 do value (← u8)
      let some memory := operands[(← u8).toNat]? | fail "a bad memory operand"
      let tags := (List.range 8).foldl (init := 0) fun tags n =>
        if used.toNat.testBit n then tags else tags ||| 3 <<< (2 * n)
      let before := { status, tags := tags.toUInt16, registers, memory, flags := .empty }
      let (status, tags, changed) := (← u16, ← u16, ← u8)
      let mut registers := registers
      for n in [0:8] do
        if changed.toNat.testBit n then
          let new ← match ← u8 with
            | 0xff => take extendedBytes
            | index => value index
          registers := registers.set! n new
      let flags ← take 2
      let memory ← if (← u8) ≠ 0 then take extendedBytes else pure memory
      return { control, before, after := { status, tags, registers, memory, flags } : StackCase }
    return { name, compared, code, cases : StackGroup }
  if (← get) ≠ (← read).size then fail "trailing bytes"
  return groups

def parseStacks (file : ByteArray) : Except String (Array StackGroup) :=
  match readStacks.run file |>.run 0 with
  | .ok groups _ => .ok groups
  | .error message _ => .error message

end HwCorpus
