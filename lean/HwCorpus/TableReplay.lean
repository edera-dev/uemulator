import HwCorpus.Tables
import HwCorpus.Replay

/-!
Running the model over the operation tables. The instruction is decoded once and executed for each
set of inputs; with the results at hand every output is compared, and without them a whole block's
outputs have to hash to what the processor's did.
-/

namespace HwCorpus
open X86

/-- What the registers r14 and r15 (esi and edi) point at. -/
def inputBuffer : Nat := scratchBase
def outputBuffer : Nat := scratchBase + 0x1000

/-- A state with nothing in it: the status flags are unknown to the model. -/
def blankState : State ProcessMemory :=
  { gpr := .replicate 16 0, vec := .replicate 32 0, rip := BitVec.ofNat 64 codeBase
    flags := { cf := none, pf := none, af := none, zf := none, sf := none, of := none, df := false }
    mxcsr := 0x1f80, opmask := .replicate 8 0, x87 := freshX87 0x37f, mode := .long64
    segments := loadedSegments ordinaryTables (startSelectors .long64)
    mem := { scratch := .empty, code := .empty } }

/-- The state every execution starts from, but for its inputs. The status flags are only known if the
table has them as an input: the recorder's loop leaves its own in them, which show where an
instruction does not write them, as on a fault. -/
def tableState (t : Table) : State ProcessMemory :=
  let input := BitVec.ofNat 64 inputBuffer
  let output := BitVec.ofNat 64 outputBuffer
  { blankState with
    gpr := match t.mode with
      | .long64 => (blankState.gpr.set 14 input).set 15 output
      | .compat32 => (blankState.gpr.set 6 input).set 7 output
    -- every operand has been pushed
    x87 := blankState.x87.setTop (8 - (t.inputs.filter (·.place matches .stack _)).size)
    mode := match t.mode with | .long64 => .long64 | .compat32 => .compat32
    segments := match t.mode with
      | .long64 => blankState.segments
      | .compat32 => loadedSegments ordinaryTables (startSelectors .compat32) }

/-- An input's value put where it goes, or the place if the model has no such state. -/
def placeInput (s : State ProcessMemory) (place : Place) (value : Nat) (bytes : Nat) :
    Except String (State ProcessMemory) := do
  match place with
  | .general n _ => return { s with gpr := s.gpr.set! n (BitVec.ofNat 64 value) }
  | .high n => return { s with gpr := s.gpr.set! n (s.gpr[n]! ||| BitVec.ofNat 64 (value * 256)) }
  | .vector n => return { s with vec := s.vec.set! n (BitVec.ofNat 512 value) }
  | .rflags =>
    let v := BitVec.ofNat 64 value
    return { s with flags := { (s.flags.setLow v) with
      of := some (v.getLsbD 11), df := v.getLsbD directionBit } }
  | .mxcsr => return { s with mxcsr := BitVec.ofNat 32 value }
  | .memory output offset =>
    let a := BitVec.ofNat 64 ((if output then outputBuffer else inputBuffer) + offset)
    return { s with mem := writeVector s.mem a (BitVec.ofNat 512 value) bytes }
  | .mask n => return { s with opmask := s.opmask.set! n (BitVec.ofNat 64 value) }
  | .stack n => return { s with x87 := s.x87.set n (some (BitVec.ofNat 80 value)) }
  | .fcw => return { s with x87 := { s.x87 with control := controlWord value } }
  | .fsw => throw "an input that is a status word"
  | .fault => throw "an input that is a fault"

/-- The flags as RFLAGS bits, and the bits the manuals leave undefined. -/
def flagBits (f : Flags) : Nat × Nat :=
  statusFlags.foldl (init := (2 ||| 0x200 ||| (if f.df then 1 <<< directionBit else 0), 0))
    fun (value, undefined) (_, bit, flag) =>
      match flag f with
      | some true => (value ||| 1 <<< bit, undefined)
      | some false => (value, undefined)
      | none => (value, undefined ||| 1 <<< bit)

/-- An output's whole place at the end, and its undefined bits. `fault` is what the last
instruction raised. -/
def readOutput (s : State ProcessMemory) (fault : Nat) (place : Place) (bytes : Nat) :
    Except String (Nat × Nat) := do
  match place with
  | .general n _ => return ((s.gpr[n]!).toNat, 0)
  | .high n => return ((s.gpr[n]!).toNat / 256, 0)
  | .vector n => return ((s.vec[n]!).toNat, 0)
  | .rflags => return flagBits s.flags
  | .mxcsr => return (s.mxcsr.toNat, 0)
  | .memory output offset =>
    let a := BitVec.ofNat 64 ((if output then outputBuffer else inputBuffer) + offset)
    return ((readVector s.mem a bytes).toNat, 0)
  | .fault => return (fault, 0)
  | .mask n => return ((s.opmask[n]!).toNat, 0)
  -- fstp of an empty register
  | .stack n =>
    if s.x87.isEmpty n then return (Extended.indefinite.toNat, 0)
    return ((s.x87.get n).toNat,
      if s.x87.openRegisters.getLsbD (s.x87.number n) then 2 ^ 80 - 1 else 0)
  | .fsw => return (s.x87.status.toNat, s.x87.openStatus.toNat)
  | .fcw => return (s.x87.control.toNat, 0)

/-- What came of a run of executions. -/
structure TableOutcome where
  /-- Executions compared, one by one or through a hash. -/
  executions : Nat := 0
  unspecified : Nat := 0
  failures : Nat := 0
  messages : Array String := #[]
  notModelled : Option String := none
  /-- Compared bits that the model says are undefined. -/
  disputed : Nat := 0

def TableOutcome.add (a b : TableOutcome) : TableOutcome :=
  { executions := a.executions + b.executions, unspecified := a.unspecified + b.unspecified
    failures := a.failures + b.failures, messages := (a.messages ++ b.messages).extract 0 4
    notModelled := a.notModelled <|> b.notModelled, disputed := a.disputed ||| b.disputed }

/-- The state execution `g` starts from. -/
def Table.start (t : Table) (base : State ProcessMemory) (g : Nat) :
    Except String (State ProcessMemory) :=
  let first := g * t.lanes
  t.inputs.foldlM (init := base) fun s input =>
    if input.once then placeInput s input.place (input.value first) input.width
    else
      let value := Nat.fold t.lanes (init := 0) fun i _ v =>
        v <<< (8 * input.width) ||| input.value (first + t.lanes - 1 - i)
      placeInput s input.place value (input.width * t.lanes)

/-- One execution's outputs before masking, each whole, with its undefined bits. `none` if the
manuals leave the outcome open. -/
def Table.outcome (t : Table) (insn : Insn) (size : Nat) (base : State ProcessMemory) (g : Nat) :
    Except String (Option (Array (Nat × Nat))) := do
  let s ← t.start base g
  let outputs (s : State ProcessMemory) (fault : Nat) :=
    t.outputs.mapM fun o => readOutput s fault o.place (o.width * t.elements o)
  match execute s insn size with
  | .next s => return some (← outputs s 0)
  | .exception e s =>
    unless t.outputs.any (·.place = .fault) do throw s!"an exception, vector {(vectorOf e).1}"
    return some (← outputs s (0x80 + (vectorOf e).1))
  | .notModelled what => throw what
  | .unspecified _ => return none

/-- `value` of element `e`. -/
def elementOf (whole width e : Nat) : Nat := whole >>> (8 * width * e) % 2 ^ (8 * width)

def Table.describe (t : Table) (g e : Nat) (o : Output) (want have' : Nat) : String :=
  let inputs := t.inputs.map fun i =>
    s!"{hex (i.value (g * t.lanes + if i.once then 0 else e))}"
  s!"input {g * t.lanes + e} ({" ".intercalate inputs.toList}) {repr o.place}: hardware {hex want}, model {hex have'}"

/-- Compares executions `first` to `first + count - 1` with the kept results. -/
def Table.compareRows (t : Table) (insn : Insn) (size : Nat) (planes : ByteArray)
    (rows : Array Nat) : TableOutcome := Id.run do
  let base := tableState t
  let mut out : TableOutcome := {}
  for g in rows do
    match t.outcome insn size base g with
    | .error what => return { out with notModelled := some what }
    | .ok none => out := { out with unspecified := out.unspecified + 1 }
    | .ok (some values) =>
      let mut wrong := false
      for h : i in [0:t.outputs.size] do
        let o := t.outputs[i]
        let (whole, undefined) := values[i]!
        for e in [0:t.elements o] do
          let have' := elementOf whole o.width e
          let want := t.result planes o g e
          out := { out with disputed := out.disputed ||| (undefined &&& o.mask) }
          -- a defined flag is compared also where the mask drops it
          let mask := if o.place = .rflags then (o.mask ||| arithmeticFlags.toNat) else o.mask
          let mask := mask ^^^ (mask &&& undefined)
          if (want ^^^ have') &&& mask ≠ 0 then
            wrong := true
            if out.messages.size < 4 then
              out := { out with messages := out.messages.push (t.describe g e o want have') }
      out := { out with executions := out.executions + 1
                        failures := out.failures + if wrong then 1 else 0 }
  return out

/-- Runs a whole block and compares its hash. -/
def Table.compareBlock (t : Table) (insn : Insn) (size : Nat) (data : ByteArray) (block : Nat) :
    TableOutcome := Id.run do
  let base := tableState t
  let mut hash : BlockHash := {}
  let mut disputed := 0
  for i in [0:t.blockExecutions] do
    match t.outcome insn size base (block * t.blockExecutions + i) with
    | .error what => return { notModelled := some what }
    | .ok none => return { unspecified := t.blockExecutions }
    | .ok (some values) =>
      for h : i in [0:t.outputs.size] do
        let o := t.outputs[i]
        let (whole, undefined) := values[i]!
        disputed := disputed ||| (undefined &&& o.mask)
        for e in [0:t.elements o] do
          hash := hash.push (elementOf whole o.width e &&& o.mask) o.width
  let want := t.blockHash data block
  if hash.finish = want then return { executions := t.blockExecutions, disputed }
  return { executions := t.blockExecutions, failures := t.blockExecutions, disputed
           messages := #[s!"block {block}: another hash"] }

end HwCorpus
