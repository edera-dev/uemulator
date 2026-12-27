import HwCorpus.Vectors
import HwCorpus.TraceReplay

/-! Running the model on the vector forms: each is one step, compared as the step of a trace is. -/

namespace HwCorpus
open X86

/-- Scratch from its start up to the window. -/
def beforeWindow : ByteArray := ByteArray.mk (.replicate (windowBase - scratchBase) 0)

def VectorRow.start (row : VectorRow) (state : Nat) : Hardware :=
  let s := (VectorState.derive row.x87Drawn row.shaped).run (row.seed.toUInt64 + state.toUInt64) |>.1
  let gpr := row.registers.foldl (fun gpr (register, value) => gpr.set! register value) s.gpr
  let gpr := if row.compat then gpr.map (· &&& 0xffffffff) else gpr
  let selectors := ⟨dataSelector⟩
  { gpr, rip := codeBase.toUInt64, rflags := s.rflags, mxcsr := s.mxcsr
    x87 := { control := 0x37f, status := s.x87Status.toBitVec, valid := s.x87Tags.toBitVec
             registers := Vector.ofFn fun i => Hardware.bytesToBits 80 s.x87[i.toNat]! }
    zmm := s.zmm.map (vectorAt · 0), opmask := s.opmask
    selectors := #[selectors, ⟨if row.compat then codeSelector32 else codeSelector64⟩,
      selectors, selectors, 0, 0]
    mem := { scratch := beforeWindow ++ s.window, code := row.code } }

def VectorChange.apply (old : BitVec 512) : VectorChange → BitVec 512
  | .low bytes zeroed =>
    let new := Hardware.bytesToBits 512 bytes
    if zeroed then new else (old >>> (8 * bytes.size)) <<< (8 * bytes.size) ||| new
  | .doublewords lanes => Nat.fold 16 (fun i _ (v : BitVec 512) => match lanes[i]! with
    | none => v
    | some new => v &&& ~~~(0xffffffff#512 <<< (32 * i)) ||| new.toBitVec.setWidth 512 <<< (32 * i)) old

/-- What a result says, as a trace's record and the state after it. -/
def VectorResult.record (r : VectorResult) (codeSize : Nat) (h : Hardware) : Record × Hardware :=
  let set {α} (old : Array α) (new : Array (Nat × α)) : Array α :=
    new.foldl (fun all (register, value) => all.set! register value) old
  let record : Record :=
    { skip := false, rip := if r.fault.isSome then 0 else codeSize.toUInt64
      gpr := .replicate 16 none
      rflagsChanged := (r.rflags.getD h.rflags) ^^^ h.rflags
      memory := r.memory.map fun (offset, bytes) => (windowBase + offset, bytes)
      mxcsrChanged := 0, opmask := .replicate 8 none, zmm := .replicate 32 none, x87 := r.x87
      selectors := .replicate 6 none, undefined := 0
      fault := r.fault.map fun vector => { vector, errorCode := 0, cr2 := none } }
  let after := h.apply record
  (record, { after with
    gpr := set h.gpr r.gpr, opmask := set h.opmask r.opmask
    zmm := set h.zmm (r.vectors.map fun (register, change) => (register, change.apply h.zmm[register]!)) })

structure VectorOutcome where
  cases : Nat := 0
  passed : Nat := 0
  failed : Nat := 0
  unspecified : Nat := 0
  notModelled : Nat := 0
  reasons : Array String := #[]
  disputed : Array String := #[]
  messages : Array String := #[]

def VectorOutcome.add (a b : VectorOutcome) : VectorOutcome :=
  { cases := a.cases + b.cases, passed := a.passed + b.passed, failed := a.failed + b.failed
    unspecified := a.unspecified + b.unspecified, notModelled := a.notModelled + b.notModelled
    reasons := a.reasons ++ b.reasons, disputed := a.disputed ++ b.disputed
    messages := a.messages ++ b.messages }

/-- Counts one case. `what` is what a flag the model does not define is listed under. -/
def VectorOutcome.count (out : VectorOutcome) (title : Thunk String) (what : String)
    (verdict : StepVerdict) (disputed : Array String) : VectorOutcome :=
  let out := { out with
    cases := out.cases + 1, disputed := out.disputed ++ disputed.map (s!"{·} {what}") }
  match verdict with
  | .passed => { out with passed := out.passed + 1 }
  | .failed found =>
    let lines := "\n    ".intercalate (found.toList.take 12)
    { out with failed := out.failed + 1, messages := out.messages.push s!"{title.get}\n    {lines}" }
  | .notModelled what =>
    { out with notModelled := out.notModelled + 1, reasons := out.reasons.push what }
  | .unspecified what =>
    { out with unspecified := out.unspecified + 1, reasons := out.reasons.push s!"unspecified: {what}" }

def VectorRow.replay (row : VectorRow) (name : String) : VectorOutcome := Id.run do
  let mut out : VectorOutcome := {}
  for (result, state) in row.results.zipIdx do
    let before := row.start state
    let (record, after) := result.record row.code.size before
    let (verdict, disputed) := modelStep before after record
    let code := bytesAt before.mem codeBase row.code.size
    let title := s!"{name}, seed {row.seed}, state {state}, {if row.compat then 32 else 64}-bit {code}"
    out := out.count title name verdict disputed
  return out

end HwCorpus
