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
  /-- 16-bit protected mode, which is compatibility mode with other defaults. -/
  | compat16
deriving DecidableEq, Repr, Inhabited

/-- In the order of their encodings. -/
inductive Segment where
  | es | cs | ss | ds | fs | gs
deriving DecidableEq, Repr, Inhabited

def Segment.index : Segment → Fin 6
  | .es => 0 | .cs => 1 | .ss => 2 | .ds => 3 | .fs => 4 | .gs => 5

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
  | overflow
  | bound
  | invalidOpcode
  | segmentNotPresent (code : BitVec 32)
  | stack (code : BitVec 32)
  | protection (code : BitVec 32)
  | page (code : BitVec 32) (address : Address)
  /-- #AC, whose error code is 0. -/
  | alignment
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

/-! ### Segments (SDM vol. 3, 3.4 and 5.1) -/

/-- What a segment may be used for. -/
inductive SegmentKind where
  /-- A null selector was loaded. -/
  | null
  | data (writable expandsDown : Bool)
  | code (readable conforming : Bool)
deriving DecidableEq, Repr

/-- A segment register: the selector and what was read from its descriptor when it was loaded. -/
structure SegmentRegister where
  selector : BitVec 16
  base : Address := 0
  /-- `false` for a base that a recording does not have. -/
  baseKnown : Bool := true
  /-- The last offset, or before the first of a segment that expands down. -/
  limit : BitVec 32 := 0
  kind : SegmentKind := .null
  /-- D or B: 32-bit code, a 32-bit stack pointer, or an expand-down segment that ends at 4 GiB. -/
  big : Bool := false

/-- Whether `count` bytes at `offset` are in the segment. -/
def SegmentRegister.contains (r : SegmentRegister) (offset : Address) (count : Nat) : Bool :=
  let first := offset.toNat
  let last := first + count - 1
  match r.kind with
  | .data _ true => first > r.limit.toNat && last ≤ (if r.big then 0xffffffff else 0xffff)
  | _ => last ≤ r.limit.toNat

def SegmentRegister.allows (r : SegmentRegister) (access : Access) : Bool :=
  match r.kind, access with
  | .data _ _, .read | .data true _, .write | .code true _, .read | .code _ _, .fetch => true
  | _, _ => false

/-- The descriptor tables, by index. A program sees them only through the instructions that load or
ask about a selector. -/
structure DescriptorTables where
  global : Array (BitVec 64) := #[]
  localTable : Array (BitVec 64) := #[]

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
  /-- Loading a null selector into fs or gs in 64-bit code makes the base zero. -/
  nullClearsBase : Bool := true
  /-- A push or pop of a segment register uses only the low word of a wider slot. -/
  selectorsUseOneWord : Bool := true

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
  /-- es, cs, ss, ds, fs and gs. -/
  segments : Vector SegmentRegister 6
  mem : M
  tables : DescriptorTables := {}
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

/-- A part of an instruction that comes after another one has taken effect. If it faults, what the
first has done is there on some processors and is not on others. -/
def afterEffect {α} (what : String) (x : Exec M α) : Exec M α := fun s =>
  match x s with
  | .error (.exception _) => .error (.unspecified what)
  | r => r

def State.segment (s : State M) (segment : Segment) : SegmentRegister := s.segments[segment.index]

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

/-- The exception of an access outside its segment or the canonical addresses. -/
def outsideSegment (segment : Segment) : Exception :=
  if segment = .ss then .stack 0 else .protection 0

/-- Bits 31:0 of an address, which is all that is left of one outside 64-bit code. -/
def lowHalf (a : Address) : Address := (a.setWidth 32).setWidth 64

/-- The linear address of `size` bytes (at least 1) at `offset` in a segment, which has to allow the
access. -/
def linearAddress (segment : Segment) (access : Access) (offset : Address) (size : Nat) :
    Exec M Address := do
  let s ← get
  let r := s.segment segment
  let outside : Exec M Unit := raise (outsideSegment segment)
  match s.mode with
  | .long64 =>
    -- only fs and gs have a base
    let a ← if segment = .fs || segment = .gs then do
        if !r.baseKnown then notModelled "fs base"
        pure (r.base + offset)
      else pure offset
    if !canonical a || !canonical (a + BitVec.ofNat 64 (size - 1)) then outside
    return a
  | _ =>
    if !r.allows access then raise (.protection 0)
    if !r.contains offset size then outside
    let a := lowHalf (r.base + offset)
    if a.toNat + size > 2 ^ 32 then notModelled "an operand across the end of the linear addresses"
    return a

/-- Whether the page tables allow all of `size` bytes at `a`, at most a page. -/
def checkPages [Memory M] (access : Access) (a : Address) (size : Nat) : Exec M Unit := do
  let s ← get
  let check (at' : Address) : Exec M Unit :=
    match Memory.permission s.mem at' access with
    | .allowed => pure ()
    | .notPresent => raise (.page (pageFaultCode access false) at')
    | .protection => raise (.page (pageFaultCode access true) at')
  check a
  let lastPage := (a + BitVec.ofNat 64 (size - 1)) &&& ~~~pageMask
  if lastPage != a &&& ~~~pageMask then check lastPage

/-- #AC for a misaligned address, if it is asked for. It comes after the checks of the segment and
before those of the pages. -/
def checkAlignment (a : Address) (alignment : Nat) : Exec M Unit := do
  if (← get).flags.ac ∧ a.toNat % alignment ≠ 0 then raise .alignment

/-- Without alignment checks, whatever AC says. -/
def exemptFromAlignment {α} (accesses : Exec M α) : Exec M α := do
  let checked := (← get).flags.ac
  modify fun s => { s with flags := { s.flags with ac := false } }
  let result ← accesses
  modify fun s => { s with flags := { s.flags with ac := checked } }
  return result

/-- Checks an access of one operand before any of its bytes is touched, and gives its linear
address. -/
def checkAccess [Memory M] (segment : Segment) (access : Access) (offset : Address) (size : Nat)
    (alignment : Nat := size) : Exec M Address := do
  let a ← linearAddress segment access offset size
  checkAlignment a alignment
  checkPages access a size
  return a

/-- `count` bytes, little-endian. -/
def readBytes [Memory M] (m : M) (a : Address) : (count : Nat) → BitVec 64
  | 0 => 0#64
  | n + 1 => readBytes m (a + 1) n <<< 8 ||| (Memory.read m a).setWidth 64

def writeBytes [Memory M] (m : M) (a : Address) (value : BitVec 64) : (count : Nat) → M
  | 0 => m
  | n + 1 => writeBytes (Memory.write m a (value.setWidth 8)) (a + 1) (value >>> 8) n

def load [Memory M] (segment : Segment) (width : Width) (offset : Address) :
    Exec M (BitVec width.bits) := do
  let a ← checkAccess segment .read offset width.bytes
  return (readBytes (← get).mem a width.bytes).setWidth _

def store [Memory M] (segment : Segment) (width : Width) (offset : Address)
    (value : BitVec width.bits) : Exec M Unit := do
  let a ← checkAccess segment .write offset width.bytes
  modify fun s => { s with mem := writeBytes s.mem a (value.setWidth 64) width.bytes }

end X86
