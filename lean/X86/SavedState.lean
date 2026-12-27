import X86.X87

/-!
fxsave, fxrstor and the xsave family (SDM vol. 1, 10.5 and chapter 13).

The state is in components: 0 is the x87's, 1 the xmm registers, 2 the upper halves of the ymm
registers, 5 the opmasks, 6 the upper halves of zmm0 to zmm15, and 7 the registers zmm16 to zmm31.
The first two are in the 512 bytes that fxsave has too, with a header after them.
-/

namespace X86

variable {M : Type} [Memory M]

namespace SavedState

def legacyBytes : Nat := 512
def headerBytes : Nat := 64
def initialMxcsr : BitVec 32 := 0x1f80
def x87Component : BitVec 64 := 1
def sseComponent : BitVec 64 := 2
def avxComponent : BitVec 64 := 4
/-- Component 7 is of registers that only 64-bit code can name. -/
def longOnly : BitVec 64 := 0x80
def modelled : BitVec 64 := 0xe7
/-- XCOMP_BV's bit for the format that xsavec writes. -/
def compactedBit : Nat := 63

/-- Components after the header: number, place in the standard format, and bytes. -/
def extended : List (Nat × Nat × Nat) := [(2, 576, 256), (5, 1088, 64), (6, 1152, 512), (7, 1664, 1024)]

end SavedState

open SavedState

/-- Registers that an image has: outside 64-bit code only those that have a name there. -/
def savedRegisters (s : State M) : Nat := if s.mode = .long64 then 16 else 8

/-- `count` elements of `n` bytes. -/
def packed (count n : Nat) (element : Nat → Nat) : Nat :=
  (List.range count).foldr (fun i image => element i + image <<< (8 * n)) 0

def vecRegister (s : State M) (i : Nat) : BitVec 512 := s.vec[Fin.ofNat 32 i]

/-- Replaces `n` bits of a register from bit `first` on. -/
def replaceBits (old : BitVec 512) (first n value : Nat) : BitVec 512 :=
  let mask := (BitVec.twoPow 512 n - 1) <<< first
  old &&& ~~~mask ||| BitVec.ofNat 512 value <<< first &&& mask

/-- The bytes of a component after the header, and how many. -/
def componentImage (s : State M) : Nat → Nat × Nat
  | 2 => (packed (savedRegisters s) 16 fun i => ((vecRegister s i).extractLsb' 128 128).toNat,
      16 * savedRegisters s)
  | 5 => (packed 8 8 fun i => (s.opmask[Fin.ofNat 8 i]).toNat, 64)
  | 6 => (packed (savedRegisters s) 32 fun i => ((vecRegister s i).extractLsb' 256 256).toNat,
      32 * savedRegisters s)
  | _ => if s.mode = .long64 then (packed 16 64 fun i => (vecRegister s (16 + i)).toNat, 1024) else (0, 0)

/-- The state with a component from the bytes of an image. -/
def withComponent (s : State M) (component image : Nat) : State M :=
  let vectors (first count : Nat) (f : Nat → BitVec 512 → BitVec 512) : State M :=
    { s with vec := (List.range count).foldl (init := s.vec) fun vec i =>
        let r := Fin.ofNat 32 (first + i)
        vec.set r (f i vec[r]) }
  match component with
  | 2 => vectors 0 (savedRegisters s) fun i old => replaceBits old 128 128 (image >>> (128 * i))
  | 5 => { s with opmask := Vector.ofFn fun i => BitVec.ofNat 64 (image >>> (64 * i.val)) }
  | 6 => vectors 0 (savedRegisters s) fun i old => replaceBits old 256 256 (image >>> (256 * i))
  | _ => if s.mode = .long64 then vectors 16 16 fun i _ => BitVec.ofNat 512 (image >>> (512 * i)) else s

/-! ### The first 512 bytes -/

/-- The x87 part's first 24 bytes, before the registers. -/
def legacyHead (wide : Bool) : Exec M Nat := do
  let x := (← get).x87
  let status ← knownStatus
  let pointers ← knownPointers
  let address (a : Address) := if wide then a.toNat else a.toNat % 2 ^ 32
  return x.control.toNat + status.toNat <<< 16 + x.valid.toNat <<< 32
    + pointers.opcode.toNat <<< 48 + address pointers.instruction <<< 64
    + address pointers.data <<< 128

def writeAt (a : Address) (offset count value : Nat) : Exec M Unit :=
  modify fun s => { s with mem := writeNat s.mem (a + BitVec.ofNat 64 offset) count value }

def saveX87 (wide : Bool) (a : Address) : Exec M Unit := do
  let x := (← get).x87
  if x.openRegisters ≠ 0 then unspecified "x87 approximation"
  writeAt a 0 24 (← legacyHead wide)
  writeAt a 32 128 (stackImage x 16)

def saveMxcsr (a : Address) : Exec M Unit := do
  let s ← get
  writeAt a 24 8 (s.mxcsr.toNat + s.processor.mxcsrMask.toNat <<< 32)

def saveXmm (a : Address) : Exec M Unit := do
  let s ← get
  writeAt a 160 (16 * savedRegisters s)
    (packed (savedRegisters s) 16 fun i => (vecRegister s i).toNat % 2 ^ 128)

def loadX87 (wide : Bool) (image : Nat) : Exec M Unit := do
  if !(← get).processor.noPointerSelectors then notModelled "x87 pointer selectors"
  let address (n : Nat) : Address := BitVec.ofNat 64 (if wide then n else n % 2 ^ 32)
  modifyX87 fun x =>
    { control := controlWord image, status := BitVec.ofNat 16 (image >>> 16)
      valid := BitVec.ofNat 8 (image >>> 32), registers := x.registers
      pointers := some { opcode := BitVec.ofNat 11 (image >>> 48)
                         instruction := address (image >>> 64), data := address (image >>> 128) } }
  loadStackImage (image >>> 256) 16
  modifyX87 X87.summarize

def loadXmm (image : Nat) : Exec M Unit := modify fun s =>
  { s with vec := (List.range (savedRegisters s)).foldl (init := s.vec) fun vec i =>
      let r := Fin.ofNat 32 i
      vec.set r (replaceBits vec[r] 0 128 (image >>> (8 * 160 + 128 * i))) }

/-- An image's address: misaligned is #GP before anything else is looked at. -/
def stateAddress (m : MemOperand) (access : Access) (alignment count : Nat) :
    Exec M Address := do
  let (segment, offset) ← addressOf m
  let a ← linearAddress segment access offset count
  if a.toNat % alignment ≠ 0 then raise (.protection 0)
  checkPages access a count
  return a

/-- The address of a component further on. -/
def componentAddress (m : MemOperand) (access : Access) (offset count : Nat) : Exec M Address := do
  let (segment, start) ← addressOf m
  checkAccess segment access (start + BitVec.ofNat 64 offset) count (alignment := 1)

def readAt (a : Address) (offset count : Nat) : Exec M Nat :=
  return readNat (← get).mem (a + BitVec.ofNat 64 offset) count

def fxrstor (wide : Bool) (m : MemOperand) : Exec M Unit := do
  let a ← stateAddress m .read 16 legacyBytes
  let image ← readAt a 0 legacyBytes
  let mxcsr := BitVec.ofNat 32 (image >>> (8 * 24))
  if mxcsr &&& ~~~(← get).processor.mxcsrMask ≠ 0 then raise (.protection 0)
  loadX87 wide image
  loadXmm image
  modify ({ · with mxcsr })

/-! ### xsave -/

/-- The components that are not in their initial configuration. -/
def inUse (s : State M) : Exec M (BitVec 64) := do
  let registers := List.range 16
  let x := s.x87
  let sameX87 := x.control = 0x37f && x.status = 0 && x.openStatus = 0 && x.valid = 0
    && x.openRegisters = 0 && x.registers.all (· = 0)
  let samePointers ← if !sameX87 then pure false else do
    let p ← knownPointers
    pure (p.instruction = 0 && p.data = 0 && p.opcode = 0)
  let bit (i : Nat) (used : Bool) : BitVec 64 := if used then BitVec.twoPow 64 i else 0
  let some' (first n : Nat) :=
    registers.any fun i => (vecRegister s i).extractLsb' first n ≠ 0
  return bit 0 (!samePointers)
    ||| bit 1 (s.mxcsr ≠ initialMxcsr || some' 0 128)
    ||| bit 2 (some' 128 128) ||| bit 5 (s.opmask.any (· ≠ 0)) ||| bit 6 (some' 256 256)
    ||| bit 7 (s.mode = .long64 && registers.any fun i => vecRegister s (16 + i) ≠ 0)

/-- The components that edx:eax asks for and there are. -/
def requested : Exec M (BitVec 64) := do
  let s ← get
  let asked := (s.reg .rdx).setWidth 32 ++ (s.reg .rax).setWidth 32
  let r := asked &&& s.processor.xcr0
  if r &&& ~~~modelled ≠ 0 then notModelled "xsave of another component"
  return r

/-- Where the components after the header are in the compacted format. -/
def compactedOffset (components : BitVec 64) (component : Nat) : Nat :=
  extended.foldl (init := legacyBytes + headerBytes) fun offset (i, _, size) =>
    if i < component && components.getLsbD i then offset + size else offset

inductive SaveKind where
  | all
  /-- What is not in use is left out. -/
  | optimized
  | compacted
deriving DecidableEq

def xsave (kind : SaveKind) (wide : Bool) (m : MemOperand) : Exec M Unit := do
  let s ← get
  let r ← requested
  let used ← inUse s
  if !s.processor.tracksInitialState && r &&& ~~~used ≠ 0 then
    unspecified "whether a component is in use"
  let used := r &&& used
  let a ← stateAddress m .write headerBytes (legacyBytes + headerBytes)
  let saved := if kind = .all then r else used
  if saved &&& x87Component ≠ 0 then saveX87 wide a
  if kind = .compacted then
    if saved &&& sseComponent ≠ 0 then saveMxcsr a
  else if r &&& (sseComponent ||| avxComponent) ≠ 0 then saveMxcsr a
  if saved &&& sseComponent ≠ 0 then saveXmm a
  for (i, offset, _) in extended do
    if saved.getLsbD i then
      let offset := if kind = .compacted then compactedOffset r i else offset
      let (image, count) := componentImage s i
      if count ≠ 0 then
        discard <| componentAddress m .write offset count
        writeAt a offset count image
  if kind = .compacted then
    writeAt a legacyBytes 16 (used.toNat + (r.toNat + 1 <<< compactedBit) <<< 64)
  else
    let old ← readAt a legacyBytes 8
    writeAt a legacyBytes 8 (BitVec.ofNat 64 old &&& ~~~r ||| used).toNat

def xrstor (wide : Bool) (m : MemOperand) : Exec M Unit := do
  let s ← get
  let r ← requested
  let a ← stateAddress m .read headerBytes (legacyBytes + headerBytes)
  let present := BitVec.ofNat 64 (← readAt a legacyBytes 8)
  let layout := BitVec.ofNat 64 (← readAt a (legacyBytes + 8) 8)
  let compacted := layout.getLsbD compactedBit
  let components := if compacted then layout &&& ~~~BitVec.twoPow 64 compactedBit
    else s.processor.xcr0
  -- the standard format has one more word that has to be zero, the compacted one all of the header
  let reserved ← readAt a (legacyBytes + 16) (if compacted then 48 else 8)
  if !compacted && layout ≠ 0 || components &&& ~~~s.processor.xcr0 ≠ 0
      || present &&& ~~~components ≠ 0 || reserved ≠ 0 then raise (.protection 0)
  let image ← readAt a 0 legacyBytes
  let loadsMxcsr := if compacted then r &&& present &&& sseComponent ≠ 0
    else r &&& (sseComponent ||| avxComponent) ≠ 0
  if loadsMxcsr then
    let mxcsr := BitVec.ofNat 32 (image >>> (8 * 24))
    if mxcsr &&& ~~~s.processor.mxcsrMask ≠ 0 then
      -- one of the processors measured has loaded the x87 registers by then
      if r &&& x87Component ≠ 0 then unspecified "x87 state after an xrstor that faults"
      raise (.protection 0)
    modify ({ · with mxcsr })
  else if compacted && r &&& sseComponent ≠ 0 then modify ({ · with mxcsr := initialMxcsr })
  if r &&& x87Component ≠ 0 then
    if present &&& x87Component ≠ 0 then loadX87 wide image
    else modifyX87 fun x => { x with registers := .replicate 8 0, openRegisters := 0 }.initialized
  if r &&& sseComponent ≠ 0 then loadXmm (if present &&& sseComponent ≠ 0 then image else 0)
  for (i, offset, _) in extended do
    if r.getLsbD i then
      let offset := if compacted then compactedOffset components i else offset
      let count := (componentImage s i).2
      if present.getLsbD i && count ≠ 0 then
        discard <| componentAddress m .read offset count
        let image ← readAt a offset count
        modify (withComponent · i image)
      else modify (withComponent · i 0)

def execState (insn : StateInsn) : Exec M Unit := do
  match insn with
  | .fxsave wide m =>
    let a ← stateAddress m .write 16 legacyBytes
    saveX87 wide a
    saveMxcsr a
    saveXmm a
  | .fxrstor wide m => fxrstor wide m
  | .xsave wide m => xsave .all wide m
  | .xsaveopt wide m => xsave .optimized wide m
  | .xsavec wide m => xsave .compacted wide m
  | .xrstor wide m => xrstor wide m
  | .flushLine m => discard <| stateAddress m .read 1 1
  | .xgetbv =>
    let s ← get
    let value ← match (s.reg .rcx).setWidth 32 with
      | 0#32 => pure s.processor.xcr0
      | 1#32 => do
        let used ← inUse s
        let enabled := s.processor.xcr0 &&& modelled
        if !s.processor.tracksInitialState && enabled &&& ~~~used ≠ 0 then
          unspecified "whether a component is in use"
        -- the components that are not modelled are never used
        pure (enabled &&& used)
      | _ => raise (.protection 0)
    setReg .b64 .rax (value.setWidth 32).toNat
    setReg .b64 .rdx (value >>> 32)

end X86
