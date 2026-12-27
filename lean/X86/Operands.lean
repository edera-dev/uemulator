import X86.Insn

/-! Reading and writing operands, for every kind of instruction. -/

namespace X86

variable {M : Type} [Memory M]

/-- Truncates an address to the address size. -/
def Width.truncate (w : Width) (a : BitVec 64) : BitVec 64 := (a.setWidth w.bits).setWidth 64

/-- The offset a memory operand names, without a segment base. -/
def offsetOf (m : MemOperand) : Exec M Address := do
  let s ← get
  let part (r : Option Reg) : BitVec 64 := match r with
    | some r => s.reg r
    | none => 0
  let base := if m.ripRelative then s.rip else part m.base
  return m.addressWidth.truncate (base + part m.index <<< m.scale + m.displacement)

/-- An operand based on rsp or rbp goes through SS by default. -/
def MemOperand.through (m : MemOperand) (mode : CodeMode) : Through :=
  match m.segment with
  | some .ss => .stack
  | some _ => .data
  | none =>
    if m.base = some .rsp ∨ m.base = some .rbp then .stack
    -- with no base register the default is DS in either mode
    else match mode with | .long64 | .compat32 => .data

/-- The segment's part of an address. The recorder's process has flat segments and a GS base of
zero; its FS base was its thread pointer, which the corpus does not record. -/
def throughSegment (segment : Option Segment) (writes : Bool) : Exec M Unit := do
  match segment, (← get).mode with
  | some .fs, .long64 => notModelled "fs base"
  -- null selectors
  | some .fs, .compat32 | some .gs, .compat32 => raise (.protection 0)
  -- a code segment is not writable
  | some .cs, .compat32 => if writes then raise (.protection 0)
  | _, _ => pure ()

def addressOf (m : MemOperand) (writes : Bool) : Exec M (Through × Address) := do
  let a ← offsetOf m
  throughSegment m.segment writes
  return (m.through (← get).mode, a)

def readOperand (w : Width) : Operand → Exec M (BitVec w.bits)
  | .reg r => getReg w r
  | .high r => return (((← get).reg r) >>> 8).setWidth _
  | .imm v => return v.setWidth _
  | .mem m => do
    let (through, a) ← addressOf m false
    load through w a

def writeRegister (w : Width) (dst : Operand) (value : BitVec w.bits) : Exec M Unit := do
  match dst with
  | .reg r => setReg w r value
  | .high r =>
    let old := (← get).reg r
    setReg .b64 r (old &&& ~~~0xff00#64 ||| (value.setWidth 8).setWidth 64 <<< 8)
  | _ => notModelled "write to an immediate"

def writeOperand (w : Width) (dst : Operand) (value : BitVec w.bits) : Exec M Unit := do
  match dst with
  | .mem m =>
    let (through, a) ← addressOf m true
    store through w a value
  | _ => writeRegister w dst value

/-- Reads an operand that will be written, and gives the write. Memory is checked for the write
first: a read-modify-write that faults reports a write. -/
def modifyOperand (w : Width) (dst : Operand) :
    Exec M (BitVec w.bits × (BitVec w.bits → Exec M Unit)) := do
  match dst with
  | .mem m =>
    let (through, a) ← addressOf m true
    checkAccess through .write a w.bytes
    return (← load through w a, store through w a)
  | _ => return (← readOperand w dst, writeRegister w dst)

/-! ### The stack -/

def stackAddress (a : BitVec 64) : Exec M Address :=
  return match (← get).mode with
    | .long64 => a
    | .compat32 => Width.b32.truncate a

def setRsp (value : BitVec 64) : Exec M Unit := do setReg .b64 .rsp (← stackAddress value)

def pushValue (w : Width) (value : BitVec w.bits) : Exec M Unit := do
  let a ← stackAddress ((← get).reg .rsp - BitVec.ofNat 64 w.bytes)
  store .stack w a value
  setRsp a

def popValue (w : Width) : Exec M (BitVec w.bits) := do
  let a ← stackAddress ((← get).reg .rsp)
  let value ← load .stack w a
  setRsp (a + BitVec.ofNat 64 w.bytes)
  return value

/-- A misaligned operand is #GP before its pages are looked at. -/
def vectorAddress (m : MemOperand) (access : Access) (count : Nat) (aligned : Bool) :
    Exec M Address := do
  let (through, a) ← addressOf m (access = .write)
  if aligned ∧ a.toNat % count ≠ 0 then raise (.protection 0)
  checkAccess through access a count
  return a

def condition (c : Condition) : Exec M Bool := do
  known (c.holds (← getFlags)) "flags"

end X86
