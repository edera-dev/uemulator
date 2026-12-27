import HwCorpus.Traces
import HwCorpus.Replay

/-!
Running the model on recorded transitions. Every step starts from the processor's state and not
from the model's last one, so each is a check of its own.
-/

namespace HwCorpus
open X86

/-- What the processor had at one point of a trace. -/
structure Hardware where
  gpr : Array UInt64
  rip : UInt64
  rflags : UInt64
  mxcsr : UInt32
  x87 : X86.X87
  zmm : Array (BitVec 512)
  opmask : Array UInt64
  /-- es, cs, ss, ds, fs, gs. -/
  selectors : Array UInt16
  mem : ProcessMemory

namespace Hardware

/-- The state before a trace's first step. -/
def start (initial : Initial) (blob : ByteArray) (entry : Nat) : Hardware :=
  let s := initialState initial blob entry
  { gpr := initial.gpr, rip := ⟨s.rip⟩, rflags := initial.rflags, mxcsr := initial.mxcsr
    x87 := s.x87, zmm := s.vec.toArray, opmask := initial.opmask, mem := s.mem
    selectors := (startSelectors s.mode).map (⟨·⟩) }

def bytesToBits (width : Nat) (bytes : ByteArray) : BitVec width :=
  .ofNat width <| Nat.fold bytes.size (fun i _ n => n * 256 + (bytes.get! (bytes.size - 1 - i)).toNat) 0

def apply (h : Hardware) (r : Record) : Hardware := Id.run do
  let replace {α} (old : Array α) (new : Array (Option α)) : Array α :=
    Array.zipWith (fun old new => new.getD old) old new
  let mut mem := h.mem
  for (address, bytes) in r.memory do
    for i in [0:bytes.size] do
      mem := Memory.write mem (.ofNat 64 (address + i)) (bytes.get! i).toBitVec
  let zmm := Array.zipWith (fun old lanes => match lanes with
    | none => old
    | some lanes => Nat.fold 8 (fun i _ (v : BitVec 512) => match lanes[i]! with
      | none => v
      | some new => v &&& ~~~(0xffffffffffffffff#512 <<< (64 * i))
          ||| new.toBitVec.setWidth 512 <<< (64 * i)) old) h.zmm r.zmm
  let x87 : X86.X87 := match r.x87 with
    | none => h.x87
    | some (control, status, valid, registers) =>
      { control := control.toBitVec, status := status.toBitVec, valid := valid.toBitVec
        registers := Vector.ofFn fun i => match registers[i.toNat]! with
          | none => h.x87.registers[i]
          | some bytes => bytesToBits 80 bytes }
  return { gpr := Array.zipWith (fun old change => old + change.getD 0) h.gpr r.gpr
           rip := h.rip + r.rip
           rflags := h.rflags ^^^ r.rflagsChanged
           mxcsr := h.mxcsr ^^^ r.mxcsrChanged.toUInt32
           opmask := replace h.opmask r.opmask
           selectors := replace h.selectors r.selectors
           -- nothing recorded says where the last x87 instruction was
           zmm, x87 := { x87 with pointers := none }, mem }

def mode (h : Hardware) : CodeMode :=
  if h.selectors[1]!.toBitVec = codeSelector32 then .compat32 else .long64

end Hardware

/-- Memory that lists what one instruction wrote, newest first, over what was there before. -/
structure StepMemory where
  before : ProcessMemory
  writes : List (Nat × BitVec 8) := []

instance : Memory StepMemory where
  permission m a access := Memory.permission m.before a access
  read m a := match m.writes.lookup (m.before.resolve a.toNat) with
    | some value => value
    | none => Memory.read m.before a
  write m a value := { m with writes := (m.before.resolve a.toNat, value) :: m.writes }

/-- The model's state in `h`, over any memory. -/
def Hardware.state (h : Hardware) {M : Type} (mem : M) : State M :=
  let bit (i : Nat) : Bool := h.rflags.toNat.testBit i
  { gpr := Vector.ofFn fun i => (h.gpr[i.toNat]!).toBitVec
    vec := Vector.ofFn fun i => h.zmm[i.toNat]!
    rip := h.rip.toBitVec
    flags := { cf := some (bit 0), pf := some (bit 2), af := some (bit 4), zf := some (bit 6)
               sf := some (bit 7), of := some (bit 11), df := bit directionBit, nt := bit nestedTaskBit, id := bit identificationBit, ac := bit alignmentCheckBit }
    mxcsr := h.mxcsr.toBitVec
    opmask := Vector.ofFn fun i => (h.opmask[i.toNat]!).toBitVec
    x87 := h.x87, mode := h.mode, mem, tables := ordinaryTables
    segments := loadedSegments ordinaryTables (h.selectors.map (·.toBitVec)) }

inductive StepVerdict where
  | passed
  | failed (differences : Array String)
  | notModelled (what : String)
  | unspecified (what : String)

/-- AC, which a program can change and the model does not have. -/
def otherFlags : Nat := 0x40000

/-- What cr2 holds after a page fault. -/
def faultAddress : Exception → Option Nat
  | .page _ address => some address.toNat
  | _ => none

/-- A vector, an error code and cr2. -/
def describeStop : Option (Nat × Nat × Option Nat) → String
  | none => "none"
  | some (vector, code, none) => s!"vector {vector}, error code {hex code}"
  | some (vector, code, some address) =>
    s!"vector {vector}, error code {hex code}, cr2 {hex address}"

/-- What the model has after a step against what the processor has. The second list is of flags the
corpus defines and the model does not. -/
def compareStep (before after : Hardware) (r : Record) (e : Option Exception)
    (s : State StepMemory) : Array String × Array String := Id.run do
  let mut found := #[]
  let hardware := r.fault.map fun f => (f.vector.toNat, f.errorCode.toNat, f.cr2.map (·.toNat))
  let model := e.map fun e => ((vectorOf e).1, (vectorOf e).2.toNat, faultAddress e)
  if hardware ≠ model then
    found := found.push s!"stop: hardware {describeStop hardware}, model {describeStop model}"
  if after.rip.toBitVec ≠ s.rip then
    found := found.push s!"rip: hardware {hex after.rip.toNat}, model {hex s.rip.toNat}"
  if r.undefined.testBit Record.resultUndefined then return (found, #[])
  for i in [0:16] do
    let want := after.gpr[i]!.toBitVec
    let have' := s.reg (Fin.ofNat 16 i)
    if want ≠ have' then
      found := found.push s!"register {i}: hardware {hex want.toNat}, model {hex have'.toNat}"
  let mut disputed := #[]
  for (name, bit, flag) in statusFlags do
    unless r.undefined.testBit bit do
      match flag s.flags with
      | some value =>
        let want := after.rflags.toNat.testBit bit
        if value ≠ want then found := found.push s!"{name}: hardware {want}, model {value}"
      | none => disputed := disputed.push name
  if s.flags.df ≠ after.rflags.toNat.testBit directionBit then found := found.push "DF"
  if (before.rflags ^^^ after.rflags).toNat &&& otherFlags ≠ 0 then
    found := found.push "a flag the model does not have changed"
  if s.flags.nt ≠ after.rflags.toNat.testBit nestedTaskBit then found := found.push "NT"
  if s.flags.id ≠ after.rflags.toNat.testBit identificationBit then found := found.push "ID"
  if s.flags.ac ≠ after.rflags.toNat.testBit alignmentCheckBit then found := found.push "AC"
  for i in [0:6] do
    let (want, have') := (after.selectors[i]!.toBitVec, (s.segments[Fin.ofNat 6 i]).selector)
    -- the return from the trap may take the last bits of a null selector
    if want ≠ have' && !(isNull want && isNull have') then
      found := found.push s!"selector {i}: hardware {hex want.toNat}, model {hex have'.toNat}"
  let number (name : String) (want have' : Nat) : Array String :=
    if want = have' then #[] else #[s!"{name}: hardware {hex want}, model {hex have'}"]
  found := found ++ number "mxcsr" after.mxcsr.toNat s.mxcsr.toNat
  found := found ++ number "fcw" after.x87.control.toNat s.x87.control.toNat
  let status (x : X86.X87) : Nat := (x.status &&& ~~~s.x87.openStatus).toNat
  found := found ++ number "fsw" (status after.x87) (status s.x87)
  found := found ++ number "x87 tags" after.x87.valid.toNat s.x87.valid.toNat
  for i in [0:8] do
    unless s.x87.openRegisters.getLsbD i do
      found := found ++
        number s!"x87 register {i}" (after.x87.registers[i]!).toNat (s.x87.registers[i]!).toNat
    found := found ++ number s!"k{i}" (after.opmask[i]!).toNat (s.opmask[i]!).toNat
  for i in [0:32] do
    found := found ++ number s!"zmm{i}" (after.zmm[i]!).toNat (s.vec[i]!).toNat
  -- where either wrote; `after` and the model's memory both lie over the same bytes elsewhere
  let written := r.memory.toList.flatMap fun (address, bytes) =>
    (List.range bytes.size).map fun i => after.mem.resolve (address + i)
  for a in written ++ s.mem.writes.map (·.1) do
    let want := after.mem.byte a
    let have' := Memory.read s.mem (.ofNat 64 a)
    if want.toBitVec ≠ have' then found := found ++ number s!"memory {hex a}" want.toNat have'.toNat
  return (found, disputed)

structure TraceOutcome where
  passed : Nat := 0
  failed : Nat := 0
  unspecified : Nat := 0
  notModelled : Nat := 0
  skips : Nat := 0
  /-- 1 if the trace was also compared with the end of its case. -/
  ends : Nat := 0
  reasons : Array String := #[]
  /-- Flags the corpus defines and the model does not, with the instruction's bytes. -/
  disputed : Array String := #[]
  messages : Array String := #[]

def pushfOpcode : UInt8 := 0x9c

def bytesAt (m : ProcessMemory) (a count : Nat) : String :=
  String.join ((List.range count).map fun i => Decode.hex2 (m.byte (a + i)).toNat)

def modelStep (before after : Hardware) (r : Record) : StepVerdict × Array String := Id.run do
  let compared (e : Option Exception) (s : State StepMemory) : StepVerdict × Array String :=
    let (found, disputed) := compareStep before after r e s
    (if found.isEmpty then .passed else .failed found, disputed)
  let mut s := before.state { before := before.mem : StepMemory }
  -- the trap that ends a step comes two instructions after a load of ss
  for _ in [0:2] do
    let (address, window) := s.codeWindow
    let insn := match decode s.mode (fetchable s.mem address window) with
      | .ok (insn, _) => some insn
      | .error _ => none
    -- pushf stores TF, which every step starts with and the model does not have
    if insn matches some (.pushf _) then return (.notModelled "pushf with TF set", #[])
    match step s with
    | .next after => s := after
    | .exception e faulted => return compared (some e) faulted
    | .notModelled what => return (.notModelled what, #[])
    | .unspecified what => return (.unspecified what, #[])
    if !insn.any (·.holdsTraps) then break
  return compared none s

/-- Every kept step of a trace on the model. A trace that ends where its case did has to add up to
the state the case ended in at full speed, which checks the recorder alone. -/
def Trace.replay (t : Trace) (file : ByteArray) (case : Case) (blob : ByteArray) : TraceOutcome :=
  Id.run do
  let name := s!"{t.category}/{case.name}"
  let broken (message : String) : TraceOutcome := { failed := 1, messages := #[s!"{name}: {message}"] }
  if case.fingerprint blob ≠ t.fingerprint then return broken "not the case that was traced"
  let (initial, records) ← match Initial.derive case.seed case.overrides, t.parse file with
    | .ok initial, .ok records => pure (initial, records)
    | .error message, _ | _, .error message => return broken message
  let mut out : TraceOutcome := {}
  let mut h := Hardware.start initial blob case.entry
  let mut storesTrapFlag := false
  for (r, number) in records.zipIdx do
    let after := h.apply r
    if r.skip then out := { out with skips := out.skips + 1 }
    else
      let (verdict, disputed) := modelStep h after r
      let code := bytesAt h.mem h.rip.toNat maxInsnBytes
      for flag in disputed do
        out := { out with disputed := out.disputed.push s!"{flag} {code}" }
      match verdict with
      | .passed => out := { out with passed := out.passed + 1 }
      | .failed found =>
        let lines := "\n    ".intercalate (found.toList.take 12)
        let message := s!"{name}, record {number}, {hex h.rip.toNat}: {code}\n    {lines}"
        out := { out with failed := out.failed + 1, messages := out.messages.push message }
      | .notModelled what =>
        out := { out with notModelled := out.notModelled + 1, reasons := out.reasons.push what }
      | .unspecified what =>
        out := { out with unspecified := out.unspecified + 1
                          reasons := out.reasons.push s!"unspecified: {what}" }
    -- its last byte, as the trap of a load of ss comes after the instruction behind it
    if after.rip - h.rip ≤ 2 * maxInsnBytes.toUInt64 && h.mem.byte (after.rip - 1).toNat = pushfOpcode
    then storesTrapFlag := true
    h := after
  if t.ending == .halted && case.expected.stop == .halted && !storesTrapFlag then
    let (found, _, _) := HwCorpus.compare case initial (.protection 0) (h.state h.mem)
    out := { out with ends := 1 }
    unless found.isEmpty do
      let lines := "\n    ".intercalate found.toList
      let message := s!"{name}: the trace and its case, both of the processor:\n    {lines}"
      out := { out with failed := out.failed + 1, messages := out.messages.push message }
  return out

end HwCorpus
