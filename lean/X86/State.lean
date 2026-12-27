import X86.Alu
import X86.Float

/-!
The state a program in ring 3 can see, and the ways a step can end.

Memory is a class: the replay instance (`HwCorpus/Replay.lean`) is a map of the recorder's
process, and a proof can use any other, a plain function from addresses to bytes included.
-/

namespace X86

abbrev Address := BitVec 64
abbrev Reg := Fin 16
/-- A vector register; the modelled instructions name the first 16. -/
abbrev VecReg := Fin 32

namespace Reg
def rax : Reg := 0
def rcx : Reg := 1
def rdx : Reg := 2
def rbx : Reg := 3
def rsp : Reg := 4
def rbp : Reg := 5
def rsi : Reg := 6
def rdi : Reg := 7
def r11 : Reg := 11
end Reg

inductive CodeMode where
  | long64
  | compat32
deriving DecidableEq, Repr, Inhabited

inductive Access where
  | read | write | fetch
deriving DecidableEq, Repr

/-- What the page tables say about an access to a byte. -/
inductive Permission where
  | allowed
  | notPresent
  | protection
deriving DecidableEq, Repr

class Memory (M : Type) where
  permission : M → Address → Access → Permission
  read : M → Address → BitVec 8
  write : M → Address → BitVec 8 → M

inductive Exception where
  | divide
  | breakpoint
  | invalidOpcode
  | stack (code : BitVec 32)
  | protection (code : BitVec 32)
  | page (code : BitVec 32) (address : Address)
  /-- #XM: a SIMD floating-point exception MXCSR does not mask, with the flags it leaves there. -/
  | floatingPoint (flags : Fp.Exceptions)
  /-- #MF: an x87 exception from an earlier instruction, which the control word does not mask. -/
  | x87
deriving DecidableEq, Repr

/-- Why an instruction does not complete. -/
inductive Stop where
  | exception (e : Exception)
  /-- The model does not have this instruction or this use of it. -/
  | notModelled (what : String)
  /-- The manuals leave the result open: it depends on an undefined flag, or is undefined. -/
  | unspecified (what : String)
deriving Repr

/-- Where the last x87 instruction and its operand were. -/
structure X87Pointers where
  instruction : Address := 0
  /-- The low three bits of the first opcode byte and the ModRM byte. -/
  opcode : BitVec 11 := 0
  data : Address := 0

structure X87 where
  control : BitVec 16
  status : BitVec 16
  /-- The registers that are not empty, by their numbers and not from the top of the stack. -/
  valid : BitVec 8
  registers : Vector (BitVec 80) 8
  /-- `none` if they are not known: a recorded transition does not have them. -/
  pointers : Option X87Pointers := some {}
  /-- Bits of the status word that the manuals leave open. Those here are what they were before. -/
  openStatus : BitVec 16 := 0
  /-- Registers with a result that the manuals do not give to the last bit. -/
  openRegisters : BitVec 8 := 0

/-- What the manuals leave to the processor and the model has to be told. These are the processors
the corpus was recorded on. -/
structure Processor where
  /-- CPUID.7.0:EBX bit 6: the last x87 opcode and operand address are recorded only by an
  instruction with an exception that is not masked. -/
  pointersAtExceptions : Bool := true
  /-- CPUID.7.0:EBX bit 13: the selectors of the x87 pointers are stored as zero. -/
  noPointerSelectors : Bool := true
  /-- C0, C2 and C3 stay as they are where the manuals call them undefined. That is not documented,
  but measured. -/
  keepsConditionCodes : Bool := true
  /-- A state component in its initial configuration is always reported as not in use, which the
  manuals only allow. Measured as well. -/
  tracksInitialState : Bool := true
  /-- MXCSR_MASK: the bits of MXCSR there are. -/
  mxcsrMask : BitVec 32 := 0xffff
  /-- The state components the operating system has enabled. -/
  xcr0 : BitVec 64 := 0x600e7

structure State (M : Type) where
  gpr : Vector (BitVec 64) 16
  /-- zmm0 to zmm31, whose low parts are the xmm and ymm registers. -/
  vec : Vector (BitVec 512) 32
  /-- During an instruction, the address of the next one. -/
  rip : Address
  flags : Flags
  mxcsr : BitVec 32
  /-- k0 to k7. -/
  opmask : Vector (BitVec 64) 8
  x87 : X87
  mode : CodeMode
  mem : M
  processor : Processor := {}
  /-- Between the iterations of a repeated cmps or scas, the flags from before it: a fault gives
  these back (SDM vol. 2, REP). -/
  resume : Option Flags := none

/-- An instruction's effect. A stop drops the state, so a fault cannot leave half of one. -/
abbrev Exec (M : Type) := StateT (State M) (Except Stop)

variable {M : Type}

def raise {α} (e : Exception) : Exec M α := throw (.exception e)
def notModelled {α} (what : String) : Exec M α := throw (.notModelled what)
def unspecified {α} (what : String) : Exec M α := throw (.unspecified what)

def State.reg (s : State M) (r : Reg) : BitVec 64 := s.gpr[r]

/-- A write of 8 or 16 bits keeps the rest of the register, one of 32 clears its high half. -/
def merge (width : Width) (old : BitVec 64) (value : BitVec width.bits) : BitVec 64 :=
  match width, value with
  | .b8, v => old &&& ~~~0xff#64 ||| v.setWidth 64
  | .b16, v => old &&& ~~~0xffff#64 ||| v.setWidth 64
  | .b32, v => v.setWidth 64
  | .b64, v => v

def State.setReg (s : State M) (width : Width) (r : Reg) (value : BitVec width.bits) : State M :=
  { s with gpr := s.gpr.set r (merge width s.gpr[r] value) }

def getReg (width : Width) (r : Reg) : Exec M (BitVec width.bits) :=
  return ((← get).reg r).setWidth _

def setReg (width : Width) (r : Reg) (value : BitVec width.bits) : Exec M Unit :=
  modify (·.setReg width r value)

/-- `count` bytes of memory, which `checkAccess` has allowed. -/
def readVector [Memory M] (m : M) (a : Address) (count : Nat) : BitVec 512 :=
  (List.range count).foldl
    (fun r i => r ||| (Memory.read m (a + BitVec.ofNat 64 i)).setWidth 512 <<< (8 * i)) 0

def writeVector [Memory M] (m : M) (a : Address) (value : BitVec 512) (count : Nat) : M :=
  (List.range count).foldl
    (fun m i => Memory.write m (a + BitVec.ofNat 64 i) (value.extractLsb' (8 * i) 8)) m

def getFlags : Exec M Flags := return (← get).flags
def setFlags (f : Flags) : Exec M Unit := modify ({ · with flags := f })

/-- A flag that is about to be used. -/
def known {α} (flag : Option α) (what : String) : Exec M α :=
  match flag with
  | some value => pure value
  | none => unspecified s!"reads undefined {what}"

/-- 48-bit linear addresses: the recorder's kernel ran without 5-level paging. -/
def canonical (a : Address) : Bool := (a.setWidth 48).signExtend 64 == a

/-- The page-fault error code of a ring-3 access. -/
def pageFaultCode (access : Access) (present : Bool) : BitVec 32 :=
  4#32 ||| (if present then 1#32 else 0#32)
    ||| (match access with | .read => 0#32 | .write => 2#32 | .fetch => 16#32)

def pageMask : BitVec 64 := 0xfff#64

/-- Which segment an access goes through, as far as faults care: a non-canonical stack address
is #SS, any other #GP. -/
inductive Through where
  | stack
  | data
deriving DecidableEq, Repr

/-- Checks `size` bytes (at least 1, at most a page) at `a` before any of them is touched. -/
def checkAccess [Memory M] (through : Through) (access : Access) (a : Address) (size : Nat) :
    Exec M Unit := do
  let s ← get
  let last := a + BitVec.ofNat 64 (size - 1)
  let outside : Exec M Unit :=
    raise (match through with | .stack => .stack 0 | .data => .protection 0)
  match s.mode with
  | .long64 => if !canonical a || !canonical last then outside
  -- flat segments: an operand may not run past 4 GiB
  | .compat32 => if last.ult a || (0xffffffff#64).ult last then outside
  let check (at' : Address) : Exec M Unit :=
    match Memory.permission s.mem at' access with
    | .allowed => pure ()
    | .notPresent => raise (.page (pageFaultCode access false) at')
    | .protection => raise (.page (pageFaultCode access true) at')
  check a
  let lastPage := last &&& ~~~pageMask
  if lastPage != a &&& ~~~pageMask then check lastPage

/-- `count` bytes, little-endian. -/
def readBytes [Memory M] (m : M) (a : Address) : (count : Nat) → BitVec 64
  | 0 => 0#64
  | n + 1 => readBytes m (a + 1) n <<< 8 ||| (Memory.read m a).setWidth 64

def writeBytes [Memory M] (m : M) (a : Address) (value : BitVec 64) : (count : Nat) → M
  | 0 => m
  | n + 1 => writeBytes (Memory.write m a (value.setWidth 8)) (a + 1) (value >>> 8) n

def load [Memory M] (through : Through) (width : Width) (a : Address) :
    Exec M (BitVec width.bits) := do
  checkAccess through .read a width.bytes
  return (readBytes (← get).mem a width.bytes).setWidth _

def store [Memory M] (through : Through) (width : Width) (a : Address)
    (value : BitVec width.bits) : Exec M Unit := do
  checkAccess through .write a width.bytes
  modify fun s => { s with mem := writeBytes s.mem a (value.setWidth 64) width.bytes }

end X86
