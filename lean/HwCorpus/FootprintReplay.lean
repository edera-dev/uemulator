import HwCorpus.Footprints
import HwCorpus.VectorReplay

/-! Running the model on the footprints and fault priorities. -/

namespace HwCorpus
open X86

/-- The recorder's process while an operand slides: the window, whose pages have the sweep's
protections, over the process of the other cases. -/
structure FootprintMemory where
  window : ByteArray
  layout : ByteArray
  code : ByteArray
  codeStart : Nat
  written : Std.TreeMap Nat UInt8 Ord.compare := {}

namespace FootprintMemory

def original (m : FootprintMemory) (a : Nat) : UInt8 :=
  if m.codeStart ≤ a && a < m.codeStart + m.code.size then m.code.get! (a - m.codeStart)
  else if a ≥ ProcessMemory.codeStart then hltOpcode
  else if footprintWindow ≤ a && a < footprintWindow + m.window.size then
    m.window.get! (a - footprintWindow)
  else 0

def byte (m : FootprintMemory) (a : Nat) : UInt8 := m.written.getD a (m.original a)

def writeAll (m : FootprintMemory) (a : Nat) (bytes : ByteArray) : FootprintMemory :=
  { m with written := Nat.fold bytes.size (fun i h written => written.insert (a + i) bytes[i]) m.written }

instance : Memory FootprintMemory where
  permission m a access :=
    let a := a.toNat
    if footprintWindow ≤ a && a < footprintWindow + footprintWindowBytes then
      match m.layout.get! ((a - footprintWindow) / pageBytes), access with
      | 0, _ => .notPresent
      | _, .fetch | 1, .write => .protection
      | _, _ => .allowed
    else ProcessMemory.permission a access
  read m a := (m.byte a.toNat).toBitVec
  write m a value := { m with written := m.written.insert a.toNat ⟨value⟩ }

end FootprintMemory

def trapBit : Nat := 8

/-- A starting state: the general one, RFLAGS as the recorder takes them, and the mode. -/
structure FootprintStart where
  hardware : Hardware
  compat : Bool

def FootprintStart.set (start : FootprintStart) (o : Override) : FootprintStart :=
  let h := start.hardware
  let with' (h : Hardware) := { start with hardware := h }
  let register := o.register.toNat
  if register < 16 then with' { h with gpr := h.gpr.set! register o.value }
  else if register ≥ 64 then
    let shift := 64 * ((register - 64) % 8)
    with' { h with zmm := h.zmm.modify ((register - 64) / 8) fun old =>
      old &&& ~~~(0xffffffffffffffff#512 <<< shift) ||| o.value.toBitVec.setWidth 512 <<< shift }
  else if 30 ≤ register && register < 38 then
    with' { h with opmask := h.opmask.set! (register - 30) o.value }
  else match register with
    | 16 => with' { h with rflags := o.value ||| 0x202 }
    | 17 => with' { h with mxcsr := o.value.toUInt32 }
    | 18 => with' { h with x87 := { h.x87 with control := o.value.toUInt16.toBitVec } }
    | 19 => { start with compat := o.value = 2 }
    | 38 => with' { h with x87 := { h.x87 with status := o.value.toUInt16.toBitVec } }
    | 39 => with' { h with x87 := { h.x87 with valid := o.value.toUInt8.toBitVec } }
    | _ => start

def footprintBase (file : FootprintFile) : Except String FootprintStart := do
  let seeded ← Initial.derive 1
  let hardware : Hardware :=
    { gpr := seeded.gpr, rip := 0, rflags := 0x202, mxcsr := 0x1f80, x87 := freshX87 0x37f
      zmm := (Array.range 32).map fun i => vectorAt seeded.zmm (64 * i), opmask := seeded.opmask
      selectors := .replicate 6 0, mem := { scratch := .empty, code := .empty } }
  return file.base.foldl (·.set ·) { hardware, compat := false }

/-- A form with what does not change from one position to the next. -/
structure FootprintRun where
  form : FootprintForm
  window : ByteArray
  address : Nat

def FootprintRun.memory (run : FootprintRun) (layout : ByteArray) : FootprintMemory :=
  { window := run.window, layout, code := run.form.code, codeStart := run.address }

def FootprintRun.state (run : FootprintRun) (start : FootprintStart) (mem : FootprintMemory) :
    State FootprintMemory :=
  let data : UInt16 := ⟨dataSelector⟩
  let other : UInt16 := if start.compat then data else 0
  let code : UInt16 := ⟨if start.compat then codeSelector32 else codeSelector64⟩
  { start.hardware with
    rip := run.address.toUInt64
    selectors := #[other, code, data, other, 0, 0] }.state mem

/-- More iterations than any string instruction of the file has. -/
def footprintFuel : Nat := 256

/-- Runs to a fault, and with TF set to the trap after the first instruction. The hlt behind the
instruction is one. -/
def runFootprint (trap : Bool) (fuel : Nat) (s : State FootprintMemory) :
    StepVerdict ⊕ (Nat × Nat × Option Nat) × State FootprintMemory :=
  match fuel with
  | 0 => .inl (.failed #["it does not end"])
  | fuel + 1 => match step s with
    | .next s => if trap then .inr ((1, 0, none), s) else runFootprint trap fuel s
    | .exception e s => .inr (((vectorOf e).1, (vectorOf e).2.toNat, faultAddress e), s)
    | .notModelled what => .inl (.notModelled what)
    | .unspecified what => .inl (.unspecified what)

/-- What had changed when the fault was taken. -/
def FootprintFault.differences (f : FootprintFault) (start : Hardware) (before : FootprintMemory)
    (s : State FootprintMemory) : Array String := Id.run do
  let mut found := #[]
  for i in [0:16] do
    let want := (f.gpr[i]!.getD start.gpr[i]!).toBitVec
    let have' := s.reg (Fin.ofNat 16 i)
    if want ≠ have' then
      found := found.push s!"register {i}: hardware {hex want.toNat}, model {hex have'.toNat}"
  let rflags := match f.rflags with
    | some new => new.toNat
    | none => start.rflags.toNat
  for (name, bit, flag) in statusFlags do
    if let some value := flag s.flags then
      if value ≠ rflags.testBit bit then found := found.push s!"{name}: model {value}"
  if s.flags.df ≠ rflags.testBit directionBit then found := found.push "DF"
  if s.flags.ac ≠ rflags.testBit alignmentCheckBit then found := found.push "AC"
  if (rflags ^^^ start.rflags.toNat).testBit trapBit then found := found.push "TF changed"
  let number (name : String) (want have' : Nat) : Array String :=
    if want = have' then #[] else #[s!"{name}: hardware {hex want}, model {hex have'}"]
  found := found ++ number "mxcsr" (f.mxcsr.getD start.mxcsr).toNat s.mxcsr.toNat
  let (control, status, valid, registers) := match f.x87 with
    | some (control, status, valid, registers) =>
      (control.toNat, status.toBitVec, valid.toNat, registers.map (Hardware.bytesToBits 80))
    | none => (start.x87.control.toNat, start.x87.status, start.x87.valid.toNat,
        (Array.range 8).map fun i : Nat => start.x87.get i)
  found := found ++ number "fcw" control s.x87.control.toNat
  let shown := ~~~s.x87.openStatus
  found := found ++ number "fsw" (status &&& shown).toNat (s.x87.status &&& shown).toNat
  found := found ++ number "x87 tags" valid s.x87.valid.toNat
  for i in [0:8] do
    unless s.x87.openRegisters.getLsbD (s.x87.number i) do
      found := found ++ number s!"st{i}" registers[i]!.toNat (s.x87.get i).toNat
  for i in [0:32] do
    let want := match f.zmm[i]! with
      | some bytes => vectorAt bytes 0
      | none => start.zmm[i]!
    found := found ++ number s!"zmm{i}" want.toNat (s.vec[Fin.ofNat 32 i]).toNat
  for i in [0:8] do
    found := found ++ number s!"k{i}" (f.opmask[i]!.getD start.opmask[i]!).toNat
      (s.opmask[Fin.ofNat 8 i]).toNat
  let after := f.memory.foldl (init := before) fun (m : FootprintMemory) (offset, bytes) =>
    m.writeAll (footprintWindow + offset) bytes
  for (a, _) in s.mem.written.toList ++ after.written.toList do
    if footprintWindow ≤ a && a < footprintWindow + footprintWindowBytes
        && s.mem.byte a ≠ after.byte a then
      found := found.push
        s!"memory {hex a}: hardware {hex (after.byte a).toNat}, model {hex (s.mem.byte a).toNat}"
  return found

/-- One position of a sweep. -/
def FootprintRun.check (run : FootprintRun) (start : FootprintStart) (layout : ByteArray)
    (slide : UInt64) (expected : Option FootprintFault) (ignored : UInt8) : StepVerdict :=
  let mem := run.memory layout
  let trap := start.hardware.rflags.toNat.testBit trapBit
  match runFootprint trap footprintFuel (run.state start mem) with
  | .inl verdict => verdict
  | .inr (model, s) =>
    let next := run.address + run.form.code.size
    let completed := !trap && model.1 = 13 && s.rip.toNat = next
    match expected with
    | none => if completed then .passed
      else .failed #[s!"hardware completed, model {describeStop model} at {hex s.rip.toNat}"]
    | some f =>
      let ignores (bit : Nat) := ignored.toNat.testBit bit
      let cr2 := match f.cr2 with
        | .none => none
        | .fromSlide offset => some (slide + offset).toNat
        | .fromBoundary offset => some (footprintBoundary.toUInt64 + offset).toNat
        | .absolute address => some address.toNat
      let hardware := (f.vector.toNat, f.errorCode.toNat, cr2)
      let agree := !completed && model.1 = hardware.1 && model.2.1 = hardware.2.1
        && (ignores Ignored.cr2 || model.2.2 = cr2)
      if !agree then
        let model := if completed then "completed" else describeStop model
        .failed #[s!"hardware {describeStop hardware}, model {model}"]
      else
        let rip := match f.rip with
          | .atInstruction => run.address
          | .afterInstruction => next
          | .elsewhere rip => rip.toNat
        let found := if rip = s.rip.toNat then #[]
          else #[s!"rip: hardware {hex rip}, model {hex s.rip.toNat}"]
        let found := if ignores Ignored.state then found
          else found ++ f.differences start.hardware mem s
        if found.isEmpty then .passed else .failed found

/-- The bytes of the window that change, over two runs from complementary contents. -/
def FootprintRun.writes (run : FootprintRun) (start : FootprintStart) : Except StepVerdict (Array Bool) := do
  let layout := ByteArray.mk (.replicate windowPages 2)
  let mut changed := Array.replicate footprintWindowBytes false
  for window in [run.window, ⟨run.window.data.map (~~~ ·)⟩] do
    let run := { run with window }
    match runFootprint false footprintFuel (run.state start (run.memory layout)) with
    | .inl verdict => throw verdict
    | .inr (_, s) =>
      for (a, _) in s.mem.written.toList do
        if footprintWindow ≤ a && a < footprintWindow + footprintWindowBytes
            && s.mem.byte a ≠ s.mem.original a then
          changed := changed.set! (a - footprintWindow) true
  return changed

/-- Which positions of `count` with one outcome are replayed: the ends, where the extent of an access
shows, and with alignment checks the powers of two between them. -/
def chosenPositions (every checksAlignment : Bool) (count : Nat) : List Nat :=
  if every || count ≤ 1 then List.range count
  else 0 :: (count - 1) ::
    if checksAlignment then
      ((List.range count.log2).map (2 ^ ·)).filter (· < count - 1)
    else []

def FootprintForm.replay (form : FootprintForm) (file : FootprintFile) (base : FootprintStart)
    (group : String) (slot : Nat) (window : ByteArray) (every : Bool) : VectorOutcome := Id.run do
  let run : FootprintRun :=
    { form, window := if form.zeroed then ByteArray.mk (.replicate footprintWindowBytes 0) else window
      address := codeBase + slot * slotBytes }
  let start := form.overrides.foldl (·.set ·) base
  let code := String.join (form.code.toList.map (Decode.hex2 ·.toNat))
  let title := s!"{group}/{form.name}: {form.source} [{code}]"
  let mut out : VectorOutcome := {}
  for result in form.profile do
    let sweep := file.sweeps[result.sweep]!
    let swept := sweep.overrides.foldl (·.set ·) start
    let checksAlignment := swept.hardware.rflags.toNat.testBit alignmentCheckBit
    let mut first := 0
    for (count, outcome) in result.runs do
      for chosen in chosenPositions every checksAlignment count do
        let position := first + chosen
        let (state, slide) := if sweep.slide = Sweep.noSlide then
            (sweep.positions[position]!.foldl (·.set ·) swept, 0)
          else
            let slide := sweep.value position
            (swept.set { register := sweep.slide, value := slide }, slide)
        let verdict := if result.ignored.toNat.testBit Ignored.all then
            .unspecified s!"not compared: {result.reason}"
          else run.check state sweep.layout slide file.outcomes[outcome]! result.ignored
        out := out.count s!"{title} layout {sweep.layout.toList} position {position}, {hex slide.toNat}"
          group verdict #[]
      first := first + count
  -- the register that slides in the first sweep that has one
  let slide := form.profile.toList.map (file.sweeps[·.sweep]!.slide) |>.find? (· ≠ Sweep.noSlide)
  if let some slide := slide then
    if !form.ignored.toNat.testBit Ignored.written then
      let start := start.set { register := slide, value := footprintBoundary.toUInt64 }
      let verdict := match run.writes start with
        | .error verdict => verdict
        | .ok changed => Id.run do
          let mut want := Array.replicate footprintWindowBytes false
          for (offset, length) in form.written do
            for i in [0:length] do
              want := want.set! ((footprintBoundary.toUInt64 + offset).toNat + i - footprintWindow) true
          let wrong := (List.range footprintWindowBytes).filter fun i => want[i]! ≠ changed[i]!
          if wrong.isEmpty then .passed
          else .failed #[s!"written or not, other than on hardware: {(wrong.take 8).map (hex <| footprintWindow + ·)}"]
      out := out.count s!"{title} bytes written" group verdict #[]
  return out

end HwCorpus
