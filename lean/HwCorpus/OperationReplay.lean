import HwCorpus.Operations
import HwCorpus.IntegerReplay

/-!
Running the model on the floating-point operations: the recorder's loop for each form, decoded once
and run for a vector at a time.
-/

namespace HwCorpus
open X86

/-! ### Where the loop finds its arrays -/

def operandArrays : Nat := 0x100000
def resultArray : Nat := 0x200000
def statusArray : Nat := 0x300000
def controlWordAt : Nat := 0x400000
/-- Between the arrays of two operands. -/
def arrayStride : Nat := 0x1000

/-- One vector of each operand, the control word and the code, under what the model wrote. -/
structure OperationMemory where
  operands : Array ByteArray
  control : Nat
  code : ByteArray
  written : List (Nat × BitVec 8) := []

namespace OperationMemory

def byte (m : OperationMemory) (a : Nat) : BitVec 8 :=
  match m.written.lookup a with
  | some value => value
  | none =>
    if a ≥ codeBase then ⟨Fin.ofNat _ (m.code[a - codeBase]?.getD hltOpcode).toNat⟩
    else if a ≥ controlWordAt then .ofNat 8 (m.control >>> (8 * (a - controlWordAt)))
    else if a ≥ operandArrays && a < resultArray then
      let offset := a - operandArrays
      .ofNat 8 ((m.operands[offset / arrayStride]?.bind (·[offset % arrayStride]?)).getD 0).toNat
    else 0

instance : Memory OperationMemory where
  permission _ a _ :=
    let a := a.toNat
    if a ≥ operandArrays && a < controlWordAt + arrayStride || a ≥ codeBase && a < codeBase + 0x1000 then .allowed
    else .notPresent
  read m a := m.byte a.toNat
  write m a value := { m with written := (a.toNat, value) :: m.written }

def number (m : OperationMemory) (a size : Nat) : Nat :=
  Nat.fold size (fun i _ n => n <<< 8 ||| (m.byte (a + size - 1 - i)).toNat) 0

end OperationMemory

/-- The registers as the recorder's loops take them, pointing at the vector's own arrays. -/
def operationState (code : ByteArray) (operands : Array ByteArray) (control : Nat) :
    State OperationMemory :=
  let s := integerState true { gpr := .replicate 16 0, rflags := 0x246, cells := #[] }
    { scratch := .empty, stack := .empty, code := .empty }
  let point (k : Nat) := BitVec.ofNat 64 (operandArrays + k * arrayStride)
  { s with
    gpr := s.gpr |>.set 6 (point 0) |>.set 2 (point 1) |>.set 1 (point 2)
      |>.set 8 (BitVec.ofNat 64 controlWordAt) |>.set 9 1
      |>.set 7 (BitVec.ofNat 64 resultArray)
      |>.set 3 (BitVec.ofNat 64 statusArray)
    mem := { operands, control, code } }

/-- The instructions up to the jump back, if the model has them all. -/
def decodeLoop (code : ByteArray) : Except String (List (Insn × Nat)) :=
  let bytes := code.toList
  let jumpAndHalt := 3
  let rec go (fuel at' : Nat) : Except String (List (Insn × Nat)) :=
    match fuel with
    | 0 => throw "a loop without end"
    | fuel + 1 =>
      if at' + jumpAndHalt ≥ bytes.length then return []
      else match decode .long64 ((bytes.drop at').take maxInsnBytes) with
        | .ok (insn, size) => return (insn, size) :: (← go fuel (at' + size))
        | .error (.notModelled what) => throw what
        | .error _ => throw "bytes that are no instruction"
  go bytes.length 0

/-- The state at the end and the bits of the status word that were open when it was stored: the
others and the result are still to be compared. -/
def runLoop (opened : Nat := 0) :
    List (Insn × Nat) → State OperationMemory → StepVerdict ⊕ Nat × State OperationMemory
  | [], s => .inr (opened, s)
  | (insn, size) :: rest, s =>
    let stores := insn matches .x87 _ (.storeStatus _)
    let opened := if stores then opened ||| s.x87.openStatus.toNat else opened
    let s := if stores then { s with x87 := { s.x87 with openStatus := 0 } } else s
    match execute s insn size with
    | .next s => runLoop opened rest s
    | .exception e _ => .inl (.failed #[s!"model vector {(vectorOf e).1}"])
    | .notModelled what => .inl (.notModelled what)
    | .unspecified what => .inl (.unspecified what)

/-- The arrays of a vector that holds `cases`. -/
def Operation.vectorOf (t : Operation) (cases : List Nat) : Array ByteArray :=
  (t.operands.sizes.zip t.operands.columns).map fun (size, column) =>
    cases.foldl (init := .empty) fun bytes case =>
      bytes ++ column.extract (case * size) (case * size + size)
        ++ ByteArray.mk (.replicate (slotOf size - size) 0)

def Operation.describe (t : Operation) (case : Nat) : String :=
  " ".intercalate ((List.range t.operands.sizes.size).map fun k => hex (t.operands.value k case))

def Operation.statusBits (t : Operation) : Nat := match t.status with
  | .none => 0
  | .mxcsr => 0x3f &&& t.compared.toNat
  | .x87 => 0xc7ff &&& t.compared.toNat

def Operation.checkVector (t : Operation) (form : OperationForm) (loop : List (Insn × Nat))
    (mode : Nat) (cases : List Nat) : StepVerdict := Id.run do
  let expected := t.expectedMode form mode
  let some results := t.results[expected]? | return .failed #["no mode has its rounding"]
  match runLoop 0 loop (operationState form.code (t.vectorOf cases) t.modes[mode]!) with
  | .inl verdict => return verdict
  | .inr (opened, s) =>
    let mut found := #[]
    for (case, lane) in cases.zipIdx do
      let have' := s.mem.number (resultArray + lane * slotOf t.resultBytes) t.resultBytes
      if results[case]! ≠ have' then
        found := found.push s!"{t.describe case}: hardware {hex results[case]!}, model {hex have'}"
    let want := if form.quiet then 0
      else cases.foldl (fun (all : UInt16) case => all ||| t.flags[expected]![case]!) 0
    let have' := s.mem.number statusArray 4
    if (want.toNat ^^^ have') &&& t.statusBits &&& (0xffff ^^^ opened) ≠ 0 then
      found := found.push s!"{t.describe cases.head!} and on: status {hex want.toNat}, model {hex have'}"
    return if found.isEmpty then .passed else .failed found

/-- Runs to the hlt or to #XM, after which the state is that of its handler. -/
def runUnmasked (fuel : Nat) (s : State OperationMemory) :
    StepVerdict ⊕ Bool × State OperationMemory :=
  match fuel with
  | 0 => .inl (.failed #["it does not end"])
  | fuel + 1 =>
    if s.mem.byte s.rip.toNat = hltOpcode.toBitVec then .inr (false, s)
    else match step s with
      | .next s => runUnmasked fuel s
      | .exception (.floatingPoint _) s => .inr (true, s)
      | .exception e _ => .inl (.failed #[s!"model vector {(vectorOf e).1}"])
      | .notModelled what => .inl (.notModelled what)
      | .unspecified what => .inl (.unspecified what)

def UnmaskedGroup.check (g : UnmaskedGroup) (t : Operation) (c : UnmaskedCase) : StepVerdict := Id.run do
  let some form := t.forms[g.form]? | return .failed #["no such form"]
  let cases := (List.range form.lanes).map fun lane => (c.start + lane * c.stride) % t.operands.cases
  let control := t.modes[c.mode]! &&& (0xffff ^^^ 0x1f80) ||| c.masks <<< 7
  let start := operationState g.code (t.vectorOf cases) control
  let pattern (bytes : Nat) : Nat := Nat.fold bytes (fun _ _ n => n <<< 8 ||| 0xa5) 0
  let zeroAndParity := 0x46
  let start := { start with
    vec := start.vec.set 0 (.ofNat 512 (pattern 64)), opmask := start.opmask.set 1 (.ofNat 64 (pattern 8))
    gpr := start.gpr.set 0 (.ofNat 64 (pattern 8)) }
  match runUnmasked 32 start with
  | .inl verdict => return verdict
  | .inr (faulted, s) =>
    let mut found := #[]
    let status := s.mxcsr.toNat &&& 0x3f ||| if faulted then 0x40 else 0
    if status ≠ c.status then
      found := found.push s!"status {hex c.status}, model {hex status}"
    let joined (values : List Nat) (size : Nat) : Nat := values.foldr (fun v n => n <<< (8 * size) ||| v) 0
    let (want, bytes) := if c.status.testBit 6 then match g.sink with
        | 0 => (match t.operands.sizes[g.preloaded]? with
          | none => pattern 64
          | some size => joined (cases.map (t.operands.value g.preloaded)) size, 64)
        | 1 | 2 => (pattern 8, 8)
        | _ => (zeroAndParity <<< 8, 2)
      else
        let results := cases.map (t.results[t.expectedMode form c.mode]![·]!)
        if g.sink = 1 then
          (results.zipIdx.foldl (fun n (r, lane) => if r = 0 then n else n ||| 1 <<< lane) 0, 8)
        else (joined results t.resultBytes, t.resultBytes * cases.length)
    let have' ← match g.sink with
      | 0 => pure (s.vec[0]).toNat
      | 1 => pure (s.opmask[1]).toNat
      | 2 => pure (s.gpr[0]).toNat
      | _ =>
        let (value, undefined) := flagBits' s.flags
        if undefined then return .unspecified "flags"
        pure value
    if want ≠ have' % 2 ^ (8 * bytes) then
      found := found.push s!"hardware {hex want}, model {hex (have' % 2 ^ (8 * bytes))}"
    if found.isEmpty then return .passed
    else return .failed (found.push s!"of {" | ".intercalate (cases.map t.describe)}")
where
  /-- OF, then the byte that lahf stores, and whether one is undefined. -/
  flagBits' (f : Flags) : Nat × Bool :=
    statusFlags.foldl (init := (0x200, false)) fun (value, undefined) (name, bit, flag) =>
      match flag f with
      | none => (value, true)
      | some false => (value, undefined)
      | some true => (value ||| (if name = "OF" then 1 else 1 <<< (bit + 8)), undefined)

/-- Every form in some modes, the first in all, or all in all. -/
def Operation.replay (t : Operation) (full : Bool) : VectorOutcome := Id.run do
  let mut out : VectorOutcome := {}
  for (form, index) in t.forms.zipIdx do
    match decodeLoop form.code with
    | .error what =>
      out := out.count s!"{t.name} {form.name}" t.name (.notModelled what) #[]
    | .ok loop =>
      for (word, mode) in t.modes.zipIdx do
        if full || index = 0 || (index + mode) % 8 = 0 then
          for vector in [0:(t.operands.cases + form.lanes - 1) / form.lanes] do
            let cases := (List.range form.lanes).map fun lane =>
              (vector * form.lanes + lane) % t.operands.cases
            out := out.count (s!"{t.name} {form.name}, control {hex word}") t.name
              (t.checkVector form loop mode cases) #[]
  for g in t.unmasked do
    for c in g.cases do
      out := out.count
        s!"{t.name} {(t.forms[g.form]?.map (·.name)).getD ""}, unmasked, mode {c.mode}, masks {hex c.masks}"
        t.name (g.check t c) #[]
  return out

end HwCorpus
