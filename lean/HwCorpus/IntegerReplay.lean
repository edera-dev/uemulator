import HwCorpus.Integers
import HwCorpus.VectorReplay

/-! Running the model on the integer forms. -/

namespace HwCorpus
open X86

/-- The recorder's process below 4 GiB, whose code pages are full of hlt, under what a row put into
it and the model wrote. -/
structure IntegerMemory where
  scratch : ByteArray
  stack : ByteArray
  code : ByteArray
  written : Std.TreeMap Nat UInt8 Ord.compare := {}

namespace IntegerMemory

def codeStart : Nat := 0x1000000
def codeEnd : Nat := 0x1004000
/-- Linux reports every fault from here on as a protection violation. -/
def processEnd : Nat := 0x7ffffffff000

def original (m : IntegerMemory) (a : Nat) : UInt8 :=
  if a ≥ codeStart then
    if codeBase ≤ a && a < codeBase + m.code.size then m.code.get! (a - codeBase) else hltOpcode
  else if a ≥ integerStack then m.stack.get! (a - integerStack)
  else if a < integerScratch + m.scratch.size then m.scratch.get! (a - integerScratch)
  else 0

def byte (m : IntegerMemory) (a : Nat) : UInt8 := m.written.getD a (m.original a)

instance : Memory IntegerMemory where
  permission _ a access :=
    let a := a.toNat
    let inside (start size : Nat) := start ≤ a && a < start + size
    if inside codeStart (codeEnd - codeStart) then .allowed
    else if inside integerScratch integerScratchBytes || inside integerStack integerStackBytes then
      if access = .fetch then .protection else .allowed
    else if a ≥ processEnd then .protection
    else .notPresent
  read m a := (m.byte a.toNat).toBitVec
  write m a value := { m with written := m.written.insert a.toNat ⟨value⟩ }

def writeAll (m : IntegerMemory) (a : Nat) (bytes : ByteArray) : IntegerMemory :=
  { m with written := Nat.fold bytes.size (fun i h written => written.insert (a + i) bytes[i]) m.written }

end IntegerMemory

def integerState (long : Bool) (input : IntegerInput) (mem : IntegerMemory) : State IntegerMemory :=
  let other : UInt16 := if long then 0 else ⟨dataSelector⟩
  let h : Hardware :=
    { gpr := input.gpr, rip := codeBase.toUInt64, rflags := input.rflags, mxcsr := 0x1f80
      x87 := freshX87 0x37f, zmm := .replicate 32 0, opmask := .replicate 8 0
      selectors := #[other, ⟨if long then codeSelector64 else codeSelector32⟩, ⟨dataSelector⟩, other,
        0, 0]
      mem := { scratch := .empty, code := .empty } }
  h.state mem

/-- As many steps as a repeated string instruction takes to cross all that is mapped, and more. -/
def integerFuel : Nat := 2 ^ 17

def runIntegers (fuel : Nat) (s : State IntegerMemory) : StepVerdict ⊕ Exception × State IntegerMemory :=
  match fuel with
  | 0 => .inl (.failed #["it does not end"])
  | fuel + 1 => match step s with
    | .next s => runIntegers fuel s
    | .exception e s => .inr (e, s)
    | .notModelled what => .inl (.notModelled what)
    | .unspecified what => .inl (.unspecified what)

/-- The differences, and the flags that the row defines and the model does not. Flags the model
defines are compared whatever the row's mask says. -/
def IntegerRow.compare (row : IntegerRow) (start : IntegerMemory) (e : Exception)
    (s : State IntegerMemory) : StepVerdict × Array String := Id.run do
  let (vector, code) := vectorOf e
  let halted := vector = 13 && s.mem.byte s.rip.toNat = hltOpcode
  let model := if halted then none else some (vector, code.toNat, faultAddress e)
  let hardware := row.fault.map fun f => (f.vector.toNat, f.errorCode.toNat, f.cr2.map (·.toNat))
  let mut found := #[]
  if hardware ≠ model then
    found := found.push s!"stop: hardware {describeStop hardware}, model {describeStop model}"
  if row.rip.toBitVec ≠ s.rip then
    found := found.push s!"rip: hardware {hex row.rip.toNat}, model {hex s.rip.toNat}"
  let mut disputed := #[]
  for (name, bit, flag) in statusFlags do
    match flag s.flags with
    | some value =>
      let want := row.rflags.toNat.testBit bit
      if value ≠ want then found := found.push s!"{name}: hardware {want}, model {value}"
    | none => if row.fault.isSome || row.mask.toNat.testBit bit then disputed := disputed.push name
  let modelled := [(directionBit, s.flags.df), (nestedTaskBit, s.flags.nt), (identificationBit, s.flags.id),
    (alignmentCheckBit, s.flags.ac)]
  for (bit, value) in modelled do
    if row.rflags.toNat.testBit bit ≠ value then found := found.push s!"flag {bit}"
  let status := statusFlags.foldl (fun n (_, bit, _) => n ||| 1 <<< bit) 0
  let known := modelled.foldl (fun n (bit, _) => n ||| 1 <<< bit) status
  if row.rflags.toNat ||| known ≠ 0x202 ||| known then
    found := found.push "a flag the model does not have is set"
  let mut open' := #[]
  for i in [0:16] do
    let (want, have') := (row.gpr[i]!.toBitVec, s.reg (Fin.ofNat 16 i))
    if want ≠ have' then
      let message := s!"register {i}: hardware {hex want.toNat}, model {hex have'.toNat}"
      let lowOnly := !row.mask.toNat.testBit IntegerRow.upperHalves && [1, 6, 7].contains i
      if lowOnly && lowHalf want = lowHalf have' then open' := open'.push message
      else found := found.push message
  let after := row.memory.foldl (fun m (a, bytes) => m.writeAll a bytes) start
  for (a, _) in s.mem.written.toList ++ after.written.toList do
    if s.mem.byte a ≠ after.byte a then
      found := found.push s!"memory {hex a}: hardware {hex (after.byte a).toNat}, model {hex (s.mem.byte a).toNat}"
  if !row.mask.toNat.testBit IntegerRow.results && !found.isEmpty then
    return (.unspecified "a result the corpus does not compare", disputed)
  if !found.isEmpty then return (.failed found, disputed)
  if !open'.isEmpty then return (.unspecified "upper halves the corpus does not compare", disputed)
  return (.passed, disputed)

def IntegerForm.replay (form : IntegerForm) (tables : Array IntegerTable)
    (memory : ByteArray × ByteArray) : VectorOutcome := Id.run do
  let name := s!"{form.group}{if form.long then "" else "_32"}"
  let code := String.join (form.code.toList.map (Decode.hex2 ·.toNat))
  let rows ← match form.parse tables with
    | .ok rows => pure rows
    | .error message => return { cases := 1, failed := 1, messages := #[s!"{name} {code}: {message}"] }
  let base : IntegerMemory := { scratch := memory.1, stack := memory.2, code := form.code }
  let mut out : VectorOutcome := {}
  for (number, input, row) in rows do
    let start := (form.cells.zip input.cells).foldl
      (fun m ((a, size), value) => m.writeAll a ((pushU64 .empty value).extract 0 size)) base
    let (verdict, disputed) := match runIntegers integerFuel (integerState form.long input start) with
      | .inl verdict => (verdict, #[])
      | .inr (e, s) => row.compare start e s
    out := out.count s!"{name} {code}, seed {hex form.seed.toNat}, row {number}" name verdict disputed
  return out

end HwCorpus
