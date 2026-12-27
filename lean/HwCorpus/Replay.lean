import HwCorpus.Integrity
import X86.Step
import Std.Data.TreeMap

/-!
Running the model on a recorded case and comparing everything the processor left behind with it.
Nothing here knows any instruction semantics.
-/

namespace HwCorpus
open X86

/-- The recorder's process below 4 GiB: scratch, the stack and the code, all starting as the case
says, with the bytes the model wrote laid over them. -/
structure ProcessMemory where
  scratch : ByteArray
  code : ByteArray
  written : Std.TreeMap Nat UInt8 compare := {}
  /-- Whether any of it is code, so that fetching rarely has to look. -/
  codeWritten : Bool := false
  /-- Where the code is mapped a second time, or 0. -/
  codeAlias : Nat := 0

namespace ProcessMemory

def stackStart : Nat := 0x700000
def stackEnd : Nat := 0x810000
def codeStart : Nat := 0x1000000
def codeEnd : Nat := 0x1200000

@[inline] def inside (a start stop : Nat) : Bool := start ≤ a && a < stop

/-- The address of the same byte in the first mapping of the code. -/
def resolve (m : ProcessMemory) (a : Nat) : Nat :=
  if m.codeAlias ≠ 0 && inside a m.codeAlias (m.codeAlias + (codeEnd - codeStart)) then
    a - m.codeAlias + codeStart
  else a

/-- What a byte held when the case started. -/
def original (m : ProcessMemory) (a : Nat) : UInt8 :=
  if inside a scratchBase (scratchBase + m.scratch.size) then m.scratch.get! (a - scratchBase)
  else if inside a codeBase (codeBase + m.code.size) then m.code.get! (a - codeBase)
  else 0

def byte (m : ProcessMemory) (a : Nat) : UInt8 :=
  if a ≥ codeStart && !m.codeWritten then m.original a else m.written.getD a (m.original a)

/-- Linux reports every fault in the kernel's half as a protection violation, so that a process
cannot tell what is mapped there. -/
def permission (a : Nat) (access : Access) : Permission :=
  if inside a codeStart codeEnd then .allowed
  else if inside a scratchBase (scratchBase + scratchBytes) || inside a stackStart stackEnd then
    if access = .fetch then .protection else .allowed
  else if a ≥ 0x8000000000000000 then .protection
  else .notPresent

instance : Memory ProcessMemory where
  permission m a access := permission (m.resolve a.toNat) access
  read m a := (m.byte (m.resolve a.toNat)).toBitVec
  write m a value :=
    let a := m.resolve a.toNat
    { m with written := m.written.insert a ⟨value⟩
             codeWritten := m.codeWritten || a ≥ codeStart }

end ProcessMemory

/-- The status flags with their RFLAGS bits. -/
def statusFlags : List (String × Nat × (Flags → Flag)) :=
  [("CF", 0, Flags.cf), ("PF", 2, Flags.pf), ("AF", 4, Flags.af), ("ZF", 6, Flags.zf),
   ("SF", 7, Flags.sf), ("OF", 11, Flags.of)]
def directionBit : Nat := 10
def nestedTaskBit : Nat := 14
def identificationBit : Nat := 21
def alignmentCheckBit : Nat := 18

/-- The 64 bytes at `offset`. -/
def vectorAt (bytes : ByteArray) (offset : Nat) : BitVec 512 :=
  BitVec.ofNat 512 <| Nat.fold 64 (fun i _ n => n * 256 + (bytes.get! (offset + 63 - i)).toNat) 0

/-- What fninit leaves, but for a control word the case may choose. -/
def freshX87 (control : Nat) : X86.X87 :=
  { control := .ofNat 16 control, status := 0, valid := 0, registers := .replicate 8 0 }

/-! ### Linux's segments -/

def codeSelector32 : BitVec 16 := 0x23
def dataSelector : BitVec 16 := 0x2b
def codeSelector64 : BitVec 16 := 0x33

/-- The descriptors user code can find in Linux's GDT; those of the kernel and of the thread-local
storage, which no case uses, matter only in that they cannot be loaded. -/
def linuxTable : Array (BitVec 64) := #[
  0, 0x00cf9b000000ffff, 0x00af9b000000ffff, 0x00cf93000000ffff,
  0x00cffb000000ffff, 0x00cff3000000ffff, 0x00affb000000ffff, 0,
  -- the task state segment and the LDT, of two entries each
  0x00008b0000000000, 0, 0x0000820000000000, 0, 0, 0, 0, 0x0040f50000000000]

/-- The selectors a process starts with, in the order es, cs, ss, ds, fs, gs. -/
def startSelectors : X86.CodeMode → Array (BitVec 16)
  | .long64 => #[0, codeSelector64, dataSelector, 0, 0, 0]
  | _ => #[dataSelector, codeSelector32, dataSelector, dataSelector, 0, 0]

/-- Segment registers loaded with `selectors`. The base of a null fs is the recorder's thread
pointer, which is not recorded. -/
def loadedSegments (tables : DescriptorTables) (selectors : Array (BitVec 16)) :
    Vector SegmentRegister 6 := Vector.ofFn fun i =>
  let selector := selectors[i.toNat]!
  if isNull selector then { selector, baseKnown := i ≠ Segment.fs.index }
  else match tables.find? selector with
    | some d => Descriptor.loaded selector d
    | none => { selector }

def ordinaryTables : DescriptorTables := { global := linuxTable }

/-- The selectors and tables of a case that starts with segments of its own. -/
def ownSegments (segments : Array UInt64) : Array (BitVec 16) × DescriptorTables :=
  let part (word i : Nat) : BitVec 16 := (segments[word]! >>> (16 * i).toUInt64).toUInt16.toBitVec
  (#[part 0 3, part 0 0, part 0 1, part 0 2, part 1 0, part 1 1],
   { global := linuxTable, localTable := (segments.extract 2 10).map (·.toBitVec) })

def initialState (initial : Initial) (blob : ByteArray) (entry : Nat) : State ProcessMemory :=
  let bit (i : Nat) : Flag := some (initial.rflags >>> i.toUInt64 &&& 1 = 1)
  let mode : X86.CodeMode := match initial.mode with | .long64 => .long64 | .compat32 => .compat32
  let (selectors, tables) := if initial.segments.isEmpty then (startSelectors mode, ordinaryTables)
    else ownSegments initial.segments
  let segments := loadedSegments tables selectors
  let cs := segments[Segment.cs.index]
  let mode := (tables.find? cs.selector).elim mode Descriptor.mode
  { gpr := Vector.ofFn fun i => (initial.gpr[i.toNat]!).toBitVec
    vec := Vector.ofFn fun i => vectorAt initial.zmm (64 * i.toNat)
    rip := lowHalf (BitVec.ofNat 64 (codeBase + entry) - (if mode = .long64 then 0 else cs.base))
    flags := { cf := bit 0, pf := bit 2, af := bit 4, zf := bit 6, sf := bit 7, of := bit 11
               df := false }
    mxcsr := initial.mxcsr.toBitVec
    opmask := Vector.ofFn fun i => (initial.opmask[i.toNat]!).toBitVec
    x87 := freshX87 (initial.fcw.toNat)
    mode, segments, tables
    mem := { scratch := initial.scratch, code := blob
             codeAlias := (initial.codeAlias.getD 0).toNat } }

inductive Verdict where
  | passed
  | failed (differences : Array String)
  | notModelled (what : String)
  | unspecified (what : String)
  /-- The model was stopped after the allowed number of steps. -/
  | tooLong

structure Outcome where
  verdict : Verdict
  steps : Nat
  /-- Flags the case says to compare and the model says are undefined at the end. -/
  disputed : Array String := #[]
  /-- Flags the case leaves out and the model defines. They are compared all the same. -/
  extra : Array String := #[]

/-- How a run ended. -/
inductive Final where
  | exception (e : Exception) (s : State ProcessMemory) (steps : Nat)
  | stopped (verdict : Verdict) (steps : Nat)

def run (fuel : Nat) (s : State ProcessMemory) (steps : Nat := 0) : Final :=
  match fuel with
  | 0 => .stopped .tooLong steps
  | fuel + 1 =>
    match step s with
    | .next s => run fuel s (steps + 1)
    | .exception e s => .exception e s steps
    | .notModelled what => .stopped (.notModelled what) steps
    | .unspecified what => .stopped (.unspecified what) steps

def vectorOf : Exception → Nat × BitVec 32
  | .divide => (0, 0)
  | .breakpoint => (3, 0)
  | .invalidOpcode => (6, 0)
  | .overflow => (4, 0)
  | .bound => (5, 0)
  | .segmentNotPresent code => (11, code)
  | .stack code => (12, code)
  | .protection code => (13, code)
  | .page code _ => (14, code)
  | .floatingPoint _ => (19, 0)
  | .alignment => (17, 0)
  | .x87 => (16, 0)

def hltOpcode : UInt8 := 0xf4

def hex (n : Nat) : String := "0x" ++ (Nat.toDigits 16 n).asString

/-- The final contents of the recorded regions, against the bytes the model wrote. -/
def memoryDifferences (m : ProcessMemory) (regions : Array Region) : Array String := Id.run do
  let mut found := #[]
  for region in regions do
    match region.runs with
    | none =>
      let hash := Nat.fold region.size (fun i _ hash => fnvStep hash (m.byte (region.base + i)))
        fnvBasis
      if hash ≠ region.hash then found := found.push s!"memory at {hex region.base}: hash"
    | some runs =>
      -- first what the processor changed, then what only the model did
      for { offset, bytes } in runs do
        for i in [0:bytes.size] do
          let a := region.base + offset + i
          if m.byte a ≠ bytes.get! i then
            found := found.push
              s!"memory {hex a}: hardware {hex (bytes.get! i).toNat}, model {hex (m.byte a).toNat}"
  for (a, value) in m.written do
    if value ≠ m.original a then
      for region in regions do
        if a ≥ region.base && a < region.base + region.size then
          if let some runs := region.runs then
            let offset := a - region.base
            unless runs.any fun run => run.offset ≤ offset && offset < run.offset + run.bytes.size do
              found := found.push s!"memory {hex a}: unchanged on hardware, model {hex value.toNat}"
  return found

/-- Everything but what the model says the manuals leave open, whatever the case's own mask. -/
def x87Differences (start : X86.X87) (expected : Option X87) (s : X86.X87) : Array String := Id.run do
  let top := s.status.toNat >>> 11 % 8
  -- the corpus has the registers from the top of the stack
  let register (i : Nat) := (s.registers[(top + i) % 8]!).toNat
  let (control, status, valid, st) := match expected with
    | some x => (x.fcw.toNat, x.fsw.toNat, x.ftw.toNat, fun i =>
      Nat.fold 10 (fun j _ n => n * 256 + (x.st.get! (10 * i + 9 - j)).toNat) 0)
    | none => (start.control.toNat, start.status.toNat, start.valid.toNat, fun _ => 0)
  let known (status : Nat) : Nat := (BitVec.ofNat 16 status &&& ~~~s.openStatus).toNat
  let mut found := #[]
  for (name, want, have') in [("fcw", control, s.control.toNat),
      ("fsw", known status, known s.status.toNat), ("x87 tags", valid, s.valid.toNat)]
      ++ ((List.range 8).filter fun (i : Nat) => !s.openRegisters.getLsbD (s.number i)).map
        fun i => (s!"st{i}", st i, register i) do
    if want ≠ have' then found := found.push s!"{name}: hardware {hex want}, model {hex have'}"
  return found

def compare (case : Case) (initial : Initial) (e : Exception) (s : State ProcessMemory) :
    Array String × Array String × Array String := Id.run do
  let x := case.expected
  let mut found := #[]
  let (vector, code) := vectorOf e
  -- The recorder reports the #GP of a hlt as the end, with rip after it.
  let halted := vector = 13 && s.mem.byte s.codeWindow.1.toNat = hltOpcode
  let rip := if halted then s.rip + 1 else s.rip
  let hardware := match x.stop with | .halted => "hlt" | .fault => s!"vector {x.vector}"
  let model := if halted then "hlt" else s!"vector {vector}"
  if hardware ≠ model then found := found.push s!"stop: hardware {hardware}, model {model}"
  else if !halted then
    if x.errorCode.toNat ≠ code.toNat then
      found := found.push s!"error code: hardware {hex x.errorCode.toNat}, model {hex code.toNat}"
    if let .page _ address := e then
      if x.cr2 ≠ some ⟨address⟩ then
        found := found.push
          s!"cr2: hardware {hex (x.cr2.getD 0).toNat}, model {hex address.toNat}"
  if x.rip.toNat ≠ rip.toNat then
    found := found.push s!"rip: hardware {hex x.rip.toNat}, model {hex rip.toNat}"
  for i in [0:16] do
    let want := (x.gpr[i]!).getD initial.gpr[i]!
    let have' := s.reg (Fin.ofNat 16 i)
    let bits := (initial.comparedBits i).toNat
    if want.toNat &&& bits ≠ have'.toNat &&& bits then
      found := found.push s!"register {i}: hardware {hex want.toNat}, model {hex have'.toNat}"
  let mut disputed := #[]
  let mut extra := #[]
  for (name, bit, flag) in statusFlags do
    let compared := case.flagsMask.toNat.testBit bit
    let want := x.rflags.toNat.testBit bit
    match flag s.flags with
    | some value =>
      if !compared then extra := extra.push (if halted then name else name ++ " after a fault,")
      if value ≠ want then
        found := found.push s!"{name}{if compared then "" else " (not in the mask)"}: hardware {want}, model {value}"
    | none => if compared then disputed := disputed.push name
  if s.flags.df ≠ x.rflags.toNat.testBit directionBit then found := found.push "DF"
  if s.flags.nt ≠ x.rflags.toNat.testBit nestedTaskBit then found := found.push "NT"
  if s.flags.id ≠ x.rflags.toNat.testBit identificationBit then found := found.push "ID"
  if s.flags.ac ≠ x.rflags.toNat.testBit alignmentCheckBit then found := found.push "AC"
  -- The model has none of this state, so an instruction it knows must not have changed it.
  if x.mxcsr.toBitVec ≠ s.mxcsr then
    found := found.push s!"mxcsr: hardware {hex x.mxcsr.toNat}, model {hex s.mxcsr.toNat}"
  found := found ++ x87Differences (freshX87 initial.fcw.toNat) x.x87 s.x87
  for i in [0:8] do
    let want := (x.opmask[i]!).getD initial.opmask[i]!
    let have' := s.opmask[Fin.ofNat 8 i]
    if want.toBitVec ≠ have' then
      found := found.push s!"k{i}: hardware {hex want.toNat}, model {hex have'.toNat}"
  for i in [0:zmmCount] do
    let want := match x.zmm[i]! with
      | some bytes => vectorAt bytes 0
      | none => vectorAt initial.zmm (64 * i)
    let have' := s.vec[Fin.ofNat 32 i]
    if want ≠ have' then
      found := found.push s!"zmm{i}: hardware {hex want.toNat}, model {hex have'.toNat}"
  found := found ++ memoryDifferences s.mem x.regions
  if let some (selectors, bases) := x.segments then
    for (segment, i) in [Segment.cs, .ss, .ds, .es, .fs, .gs].zipIdx do
      let (want, have') := (selectors[i]!.toBitVec, (s.segment segment).selector)
      -- the return from the fault that ends a case may take the last bits of a null selector
      if want ≠ have' && !(isNull want && isNull have') then
        found := found.push s!"selector {i}: hardware {hex want.toNat}, model {hex have'.toNat}"
    for (segment, i) in [Segment.fs, .gs].zipIdx do
      let r := s.segment segment
      if r.baseKnown && r.base ≠ bases[i]!.toBitVec then
        found := found.push s!"base {i}: hardware {hex bases[i]!.toNat}, model {hex r.base.toNat}"
  return (found, disputed, extra)

/-- How the source of a case starts whose result the manuals leave open, before the reason. -/
def notCompared : String := "# not compared: "

def Case.check (case : Case) (initial : Initial) (blob : ByteArray) (fuel : Nat) : Outcome :=
  match run fuel (initialState initial blob case.entry) with
  | .stopped verdict steps => { verdict, steps }
  | .exception e s steps =>
    let (differences, disputed, extra) := HwCorpus.compare case initial e s
    { verdict := if differences.isEmpty then .passed
        else if case.source.startsWith notCompared then
          .unspecified ((case.source.drop notCompared.length).takeWhile (· ≠ '\n'))
        else .failed differences
      steps, disputed, extra }

end HwCorpus
