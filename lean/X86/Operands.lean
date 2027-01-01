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

/-- An operand based on rsp or rbp goes through ss, any other through ds. -/
def MemOperand.through (m : MemOperand) : Segment :=
  m.segment.getD (if m.base = some .rsp ∨ m.base = some .rbp then .ss else .ds)

/-- An operand's segment and offset. -/
def addressOf (m : MemOperand) : Exec M (Segment × Address) := do return (m.through, ← offsetOf m)

def readOperand (w : Width) : Operand → Exec M (BitVec w.bits)
  | .reg r => getReg w r
  | .high r => return (((← get).reg r) >>> 8).setWidth _
  | .imm v => return v.setWidth _
  | .mem m => do
    let (through, a) ← addressOf m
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
    let (through, a) ← addressOf m
    store through w a value
  | _ => writeRegister w dst value

/-- Reads an operand that will be written, and gives the write. Memory is checked for the write
first: a read-modify-write that faults reports a write. -/
def modifyOperand (w : Width) (dst : Operand) :
    Exec M (BitVec w.bits × (BitVec w.bits → Exec M Unit)) := do
  match dst with
  | .mem m =>
    let (through, a) ← addressOf m
    discard <| checkAccess through .write a w.bytes
    return (← load through w a, store through w a)
  | _ => return (← readOperand w dst, writeRegister w dst)

/-! ### The stack -/

/-- How much of rsp is the stack pointer. -/
def State.stackWidth (s : State M) : Width :=
  if s.mode = .long64 then .b64 else if (s.segment .ss).big then .b32 else .b16

def stackAddress (a : BitVec 64) : Exec M Address := return (← get).stackWidth.truncate a

/-- A 16-bit stack pointer leaves the rest of rsp alone. -/
def setRsp (value : BitVec 64) : Exec M Unit := do
  setReg (← get).stackWidth .rsp (value.setWidth _)

def pushValue (w : Width) (value : BitVec w.bits) : Exec M Unit := do
  let a ← stackAddress ((← get).reg .rsp - BitVec.ofNat 64 w.bytes)
  store .ss w a value
  setRsp a

def popValue (w : Width) : Exec M (BitVec w.bits) := do
  let a ← stackAddress ((← get).reg .rsp)
  let value ← load .ss w a
  setRsp (a + BitVec.ofNat 64 w.bytes)
  return value

/-- What alignment checks ask of an operand of `count` bytes. Packed ones of 16 bytes and more are
exempt, and an 80-bit number is taken for a significand and the rest. -/
def checkedAlignment (count : Nat) : Nat :=
  if count ≥ 16 then 1 else if count = 10 then 8 else count

/-- The linear address of an operand. A misaligned one is #GP before its pages are looked at, if it
has to be aligned, and otherwise #AC with alignment checks. -/
def vectorAddress (m : MemOperand) (access : Access) (count : Nat) (aligned : Bool)
    (alignment : Nat := checkedAlignment count) : Exec M Address := do
  let (segment, offset) ← addressOf m
  let a ← linearAddress segment access offset count
  if aligned ∧ a.toNat % count ≠ 0 then raise (.protection 0)
  checkAlignment a alignment
  checkPages access a count
  return a

/-- The alignment check of an operand of `size` bytes that may not be accessed as a whole. -/
def checkOperand (m : MemOperand) (access : Access) (size : Nat) : Exec M Unit := do
  if (← get).flags.ac then
    let (segment, offset) ← addressOf m
    checkAlignment (← linearAddress segment access offset size) size

/-- A masked operand of `count` elements of `n` bits is checked whichever are selected, if it is
packed and shorter than 16 bytes. -/
def checkMaskedAlignment (m : MemOperand) (access : Access) (n count : Nat) : Exec M Unit := do
  if count > 1 && n * count < 128 then checkOperand m access (n * count / 8)

/-! ### Control flow -/

/-- A branch target cut to the width of rip that the operand size gives it, which has to be in the
code segment. A target outside the canonical range is #GP at the branch, as the SDM has it (AMD's
processors fault on fetching from it instead). -/
def branchTarget (w : Width) (target : BitVec 64) : Exec M Address := do
  let target := w.truncate target
  let s ← get
  let inside := if s.mode = .long64 then canonical target else (s.segment .cs).contains target 1
  if !inside then raise (.protection 0)
  return target

/-- The target of a call. One outside the segment is #GP, and the processors measured have by then
written the return address below the stack pointer, which stays. -/
def callTarget (w : Width) (target : BitVec 64) : Exec M Address := do
  if (← get).mode = .long64 then branchTarget w target
  else afterEffect "a call out of the code segment" (branchTarget w target)

def branch (w : Width) (target : BitVec 64) : Exec M Unit := do
  let target ← branchTarget w target
  modify ({ · with rip := target })

def branchBy (w : Width) (offset : BitVec 64) : Exec M Unit := do
  branch w ((← get).rip + offset)

/-! ### Flags -/

def Flags.setLow (f : Flags) (v : BitVec 64) : Flags :=
  { f with cf := some (v.getLsbD 0), pf := some (v.getLsbD 2), af := some (v.getLsbD 4)
           zf := some (v.getLsbD 6), sf := some (v.getLsbD 7) }

/-- TF: ring 3 may set it, and nothing here models what it does. -/
def unmodelledFlags : BitVec 64 := 0x100#64

/-- RFLAGS from the stack, as ring 3 may change it: IF and IOPL stay, without a word. -/
def loadFlags (w : Width) (value : BitVec 64) : Exec M Unit := do
  if value &&& unmodelledFlags &&& (if w = .b16 then 0xffff else -1) ≠ 0 then
    notModelled "popf of a system flag"
  let f ← getFlags
  setFlags { f.setLow value with
    of := some (value.getLsbD 11), df := value.getLsbD 10, nt := value.getLsbD 14
    id := if w = .b16 then f.id else value.getLsbD 21, ac := if w = .b16 then f.ac else value.getLsbD 18 }

def condition (c : Condition) : Exec M Bool := do
  known (c.holds (← getFlags)) "flags"

end X86
