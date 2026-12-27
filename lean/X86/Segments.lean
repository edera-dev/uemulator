import X86.Operands

/-!
Segment registers, descriptors and far transfers in ring 3 (SDM vol. 3, chapter 5, and the
instructions' own pages). The tables hold what a program could load; gates and transfers between
rings are not here.
-/

namespace X86

variable {M : Type} [Memory M]

/-! ### Descriptors (SDM vol. 3, 3.4.5) -/

namespace Descriptor

def base (d : BitVec 64) : Address :=
  (d.extractLsb' 56 8 ++ d.extractLsb' 16 24 : BitVec 32).setWidth 64
/-- The limit in bytes. -/
def limit (d : BitVec 64) : BitVec 32 :=
  let n := (d.extractLsb' 48 4 ++ d.extractLsb' 0 16 : BitVec 20)
  if d.getLsbD 55 then (n ++ 0xfff#12 : BitVec 32) else n.setWidth 32
def type (d : BitVec 64) : Nat := (d.extractLsb' 40 4).toNat
def isSystem (d : BitVec 64) : Bool := !d.getLsbD 44
def privilege (d : BitVec 64) : Nat := (d.extractLsb' 45 2).toNat
def isPresent (d : BitVec 64) : Bool := d.getLsbD 47
def isLong (d : BitVec 64) : Bool := d.getLsbD 53
def big (d : BitVec 64) : Bool := d.getLsbD 54

/-- What a code or data segment is for. -/
def kind (d : BitVec 64) : SegmentKind :=
  let bit (i : Nat) := (type d).testBit i
  if bit 3 then .code (bit 1) (bit 2) else .data (bit 1) (bit 2)

/-- The register once a descriptor is loaded. -/
def loaded (selector : BitVec 16) (d : BitVec 64) : SegmentRegister :=
  { selector, base := base d, limit := limit d, kind := kind d, big := big d }

/-- The mode of the code in a segment, on a processor in long mode. -/
def mode (d : BitVec 64) : CodeMode :=
  if isLong d then .long64 else if big d then .compat32 else .compat16

end Descriptor

def isNull (selector : BitVec 16) : Bool := selector &&& ~~~3 = 0
def requestedPrivilege (selector : BitVec 16) : Nat := (selector &&& 3).toNat
/-- The error code that names a selector. -/
def selectorCode (selector : BitVec 16) : BitVec 32 := (selector &&& ~~~3).setWidth 32

/-- The descriptor a selector names, if it is not past the end of its table. -/
def DescriptorTables.find? (tables : DescriptorTables) (selector : BitVec 16) : Option (BitVec 64) :=
  let table := if selector.getLsbD 2 then tables.localTable else tables.global
  table[(selector >>> 3).toNat]?

/-- The model's code always runs here. -/
def currentPrivilege : Nat := 3

def setSegment (segment : Segment) (register : SegmentRegister) : Exec M Unit :=
  modify fun s => { s with segments := s.segments.set segment.index register }

/-! ### Loads -/

/-- A descriptor whose use faults with its selector, unless it is there. -/
def descriptorOf (selector : BitVec 16) : Exec M (BitVec 64) := do
  let some d := (← get).tables.find? selector | raise (.protection (selectorCode selector))
  return d

/-- mov, pop and the far pointer loads: ds, es, fs, gs and ss. -/
def loadSegment (segment : Segment) (selector : BitVec 16) : Exec M Unit := do
  if isNull selector then
    if segment = .ss then raise (.protection 0)
    let s ← get
    let old := s.segment segment
    let keeps := s.mode = .long64 && !s.processor.nullClearsBase
    setSegment segment
      { selector, base := if keeps then old.base else 0, baseKnown := !keeps || old.baseKnown }
  else
    let d ← descriptorOf selector
    let refused : Exec M Unit := raise (.protection (selectorCode selector))
    if Descriptor.isSystem d then refused
    if segment = .ss then
      if requestedPrivilege selector ≠ currentPrivilege || Descriptor.privilege d ≠ currentPrivilege
          || !(Descriptor.kind d matches .data true _) then refused
      if !Descriptor.isPresent d then raise (.stack (selectorCode selector))
    else
      let conforming := Descriptor.kind d matches .code _ true
      if Descriptor.kind d matches .code false _ then refused
      if !conforming && Descriptor.privilege d < max (requestedPrivilege selector) currentPrivilege then
        refused
      if !Descriptor.isPresent d then raise (.segmentNotPresent (selectorCode selector))
    setSegment segment (Descriptor.loaded selector d)

/-- Pushes a selector in a slot of the operand's width. -/
def pushSelector (w : Width) (selector : BitVec 16) : Exec M Unit := do
  let s ← get
  let a ← stackAddress (s.reg .rsp - BitVec.ofNat 64 w.bytes)
  if s.processor.selectorsUseOneWord then store .ss .b16 a selector
  else store .ss w a (selector.setWidth _)
  setRsp a

def popSelector (w : Width) : Exec M (BitVec 16) := do
  let s ← get
  let a ← stackAddress (s.reg .rsp)
  let selector ← if s.processor.selectorsUseOneWord then load .ss .b16 a
    else return (← load .ss w a).setWidth 16
  setRsp (a + BitVec.ofNat 64 w.bytes)
  return selector

/-! ### Far transfers -/

inductive Transfer where
  | jump | call | return
deriving DecidableEq, Repr

/-- The code segment a far transfer goes to, and rip in it: the offset cut to `w`, which has to be
inside. -/
def farTarget (transfer : Transfer) (w : Width) (selector : BitVec 16) (offset : BitVec 64) :
    Exec M (SegmentRegister × CodeMode × Address) := do
  if isNull selector then raise (.protection 0)
  let refused : Exec M Unit := raise (.protection (selectorCode selector))
  let d ← descriptorOf selector
  if Descriptor.isSystem d then
    if transfer ≠ .return && Descriptor.type d = 0xc then notModelled "a call gate"
    refused
  let .code _ conforming := Descriptor.kind d | raise (.protection (selectorCode selector))
  let (rpl, dpl) := (requestedPrivilege selector, Descriptor.privilege d)
  match transfer with
  | .return =>
    -- to an outer ring, which there is none of
    if rpl < currentPrivilege || (if conforming then dpl > rpl else dpl ≠ rpl) then refused
  | _ =>
    if if conforming then dpl > currentPrivilege else rpl > currentPrivilege || dpl ≠ currentPrivilege
      then refused
  if Descriptor.isLong d && Descriptor.big d then refused
  if !Descriptor.isPresent d then raise (.segmentNotPresent (selectorCode selector))
  let mode := Descriptor.mode d
  let register := Descriptor.loaded (selector &&& ~~~3 ||| BitVec.ofNat 16 currentPrivilege) d
  let target := w.truncate offset
  if !(if mode = .long64 then canonical target else register.contains target 1) then
    raise (.protection 0)
  return (register, mode, target)

def enterCode (target : SegmentRegister × CodeMode × Address) : Exec M Unit := do
  setSegment .cs target.1
  modify ({ · with mode := target.2.1, rip := target.2.2 })

def farJump (w : Width) (selector : BitVec 16) (offset : BitVec 64) : Exec M Unit := do
  enterCode (← farTarget .jump w selector offset)

def farCall (w : Width) (selector : BitVec 16) (offset : BitVec 64) : Exec M Unit := do
  let s ← get
  let target ← farTarget .call w selector offset
  if target.2.1 = .long64 && s.mode ≠ .long64 && (s.segment .ss).base ≠ 0 then
    unspecified "whether a far call into 64-bit code pushes with the base of ss"
  -- unlike push, it needs room for all of the slot
  pushValue w ((s.segment .cs).selector.setWidth _)
  afterEffect "what a far call has pushed that faults" <| pushValue w (s.rip.setWidth _)
  enterCode target

def farReturn (w : Width) (release : BitVec 64) : Exec M Unit := do
  let offset ← popValue w
  let selector ← popSelector w
  let target ← farTarget .return w selector (offset.setWidth 64)
  setRsp ((← get).reg .rsp + release)
  enterCode target

/-! ### Questions about a selector -/

/-- The descriptor that lar, lsl, verr and verw see: one this ring could use, of a kind that has the
answer. -/
def visibleDescriptor (selector : BitVec 16) : Exec M (Option (BitVec 64)) := do
  if isNull selector then return none
  let some d := (← get).tables.find? selector | return none
  if Descriptor.isSystem d then
    if Descriptor.privilege d < max (requestedPrivilege selector) currentPrivilege then return none
    -- a gate or a system segment, which user code of the systems measured never sees
    if Descriptor.type d ≠ 0 then notModelled "a system descriptor"
    return none
  let conforming := Descriptor.kind d matches .code _ true
  if !conforming && Descriptor.privilege d < max (requestedPrivilege selector) currentPrivilege then
    return none
  return some d

def setZero (value : Bool) : Exec M Unit := do setFlags { (← getFlags) with zf := some value }

def execSegment (insn : SegmentInsn) : Exec M Unit := do
  match insn with
  | .store w dst segment =>
    let selector := ((← get).segment segment).selector
    match dst with
    | .mem _ => writeOperand .b16 dst selector
    | _ => writeOperand w dst (selector.setWidth _)
  | .load segment src => loadSegment segment (← readOperand .b16 src)
  | .push w segment => pushSelector w ((← get).segment segment).selector
  | .pop w segment => loadSegment segment (← popSelector w)
  | .loadPointer w segment dst m =>
    let (offset, selector) ← readFarPointer w m
    loadSegment segment selector
    setReg w dst offset
  | .farBranch call w selector offset =>
    if call then farCall w selector offset else farJump w selector offset
  | .farIndirect call w m =>
    let (offset, selector) ← readFarPointer w m
    if call then farCall w selector (offset.setWidth 64) else farJump w selector (offset.setWidth 64)
  | .farReturn w release => farReturn w release
  | .interruptReturn w =>
    if (← getFlags).nt then raise (.protection 0)
    let long := (← get).mode = .long64
    let offset ← popValue w
    let selector ← popSelector w
    let image ← popValue w
    -- an unusable cs is found before the rest of the frame is read
    let target ← farTarget .return w selector (offset.setWidth 64)
    let stack ← if long then do
        let pointer ← popValue w
        let selector ← popSelector w
        pure (some (pointer, selector))
      else pure none
    if let some (pointer, selector) := stack then
      loadSegment .ss selector
      setReg .b64 .rsp (pointer.setWidth _)
    enterCode target
    loadFlags w (image.setWidth 64)
  | .accessRights w dst src =>
    match ← visibleDescriptor (← readOperand .b16 src) with
    | some d => setReg w dst (((d >>> 32) &&& 0xffff00).setWidth _); setZero true
    | none => setZero false
  | .limitOf w dst src =>
    match ← visibleDescriptor (← readOperand .b16 src) with
    | some d => setReg w dst ((Descriptor.limit d).setWidth _); setZero true
    | none => setZero false
  | .verify write src =>
    let answer := match ← visibleDescriptor (← readOperand .b16 src) with
      | some d => match Descriptor.kind d with
        | .data writable _ => !write || writable
        | .code readable _ => !write && readable
        | .null => false
      | none => false
    setZero answer
  | .adjustPrivilege dst src =>
    let rpl := (← readOperand .b16 src) &&& 3
    -- a read, and a write only if there is something to change
    let old ← readOperand .b16 dst
    let lower := old &&& 3 < rpl
    if lower then writeOperand .b16 dst (old &&& ~~~3 ||| rpl)
    setZero lower
  | .readBase w segment dst =>
    let r := (← get).segment segment
    if !r.baseKnown then notModelled "fs base"
    setReg w dst (r.base.setWidth _)
  | .writeBase w segment src =>
    let value := (← getReg w src).setWidth 64
    if !canonical value then raise (.protection 0)
    setSegment segment { (← get).segment segment with base := value, baseKnown := true }
where
  readFarPointer (w : Width) (m : MemOperand) : Exec M (BitVec w.bits × BitVec 16) := do
    let (segment, a) ← addressOf m
    discard <| checkAccess segment .read a (w.bytes + 2) (alignment := w.bytes)
    return (← load segment w a, ← load segment .b16 (a + BitVec.ofNat 64 w.bytes))

end X86
