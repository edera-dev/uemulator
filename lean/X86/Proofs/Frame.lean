import X86.Step

/-!
What an instruction leaves alone. `Keeps p x` is about any part `p` of the state and is proved by
going through the instruction's definition, so it holds of every operand, mode and state.
-/

namespace X86

variable {M : Type}

/-- `x`, if it completes, leaves `p` of the state as it was. -/
def Keeps {α β : Type} (p : State M → β) (x : Exec M α) : Prop :=
  ∀ s a after, x.run s = .ok (a, after) → p after = p s

namespace Keeps

variable {α β γ : Type} {p : State M → β}

theorem pure (a : α) : Keeps p (pure a : Exec M α) := by
  intro s a' after h
  cases h
  rfl

theorem throw (e : Stop) : Keeps p (throw e : Exec M α) := by
  intro s a after h
  cases h

theorem raise (e : Exception) : Keeps p (raise e : Exec M α) := throw _
theorem notModelled (what : String) : Keeps p (notModelled what : Exec M α) := throw _
theorem unspecified (what : String) : Keeps p (unspecified what : Exec M α) := throw _

theorem get : Keeps p (get : Exec M (State M)) := by
  intro s a after h
  cases h
  rfl

theorem bind {x : Exec M α} {f : α → Exec M γ} (hx : Keeps p x) (hf : ∀ a, Keeps p (f a)) :
    Keeps p (x >>= f) := by
  intro s c after h
  simp only [StateT.run, Bind.bind, StateT.bind, Except.bind] at h
  split at h
  · cases h
  · rename_i r heq
    exact (hf r.1 r.2 c after h).trans (hx s r.1 r.2 heq)

theorem map {x : Exec M α} {f : α → γ} (hx : Keeps p x) : Keeps p (f <$> x) := by
  intro s c after h
  simp only [StateT.run, Functor.map, StateT.map, Bind.bind, Except.bind] at h
  split at h
  · cases h
  · rename_i r heq
    cases h
    exact hx s r.1 r.2 heq

theorem discard {x : Exec M α} (hx : Keeps p x) : Keeps p (discard x) := map hx

theorem modify {f : State M → State M} (h : ∀ s, p (f s) = p s) :
    Keeps p (modify f : Exec M PUnit) := by
  intro s a after h'
  cases h'
  exact h s

theorem set {s' : State M} (h : ∀ s, p s' = p s) : Keeps p (set s' : Exec M PUnit) := by
  intro s a after h'
  cases h'
  exact h s

theorem afterEffect (what : String) {x : Exec M α} (hx : Keeps p x) :
    Keeps p (afterEffect what x) := by
  intro s a after h
  simp only [StateT.run, X86.afterEffect] at h
  split at h
  · cases h
  · exact hx s a after h

theorem forIn (l : List α) (b : γ) {f : α → γ → Exec M (ForInStep γ)}
    (hf : ∀ a b, Keeps p (f a b)) : Keeps p (forIn l b f) := by
  induction l generalizing b with
  | nil => rw [List.forIn_nil]; exact pure b
  | cons a l ih =>
    rw [List.forIn_cons]
    refine bind (hf a b) fun step => ?_
    cases step with
    | done b => exact pure b
    | yield b => exact ih b

end Keeps

-- so that `intro` takes a continuation's argument and not the state
attribute [irreducible] Keeps

/-- One step of taking an instruction's definition apart. Each function it may call adds a rule. -/
syntax "keeps_step" : tactic
macro_rules | `(tactic| keeps_step) => `(tactic| with_reducible apply_assumption)
macro_rules | `(tactic| keeps_step) => `(tactic| split)
macro_rules | `(tactic| keeps_step) => `(tactic| dsimp only)
macro_rules | `(tactic| keeps_step) => `(tactic| intro _)
macro_rules | `(tactic| keeps_step) => `(tactic| with_reducible refine Keeps.map ?_)
macro_rules | `(tactic| keeps_step) => `(tactic| with_reducible refine Keeps.discard ?_)
macro_rules | `(tactic| keeps_step) => `(tactic| with_reducible refine Keeps.bind ?_ ?_)
macro_rules | `(tactic| keeps_step) => `(tactic| with_reducible refine Keeps.afterEffect _ ?_)
macro_rules | `(tactic| keeps_step) => `(tactic| with_reducible refine Keeps.forIn _ _ ?_)
macro_rules | `(tactic| keeps_step) => `(tactic| with_reducible first
  | assumption
  | exact Keeps.pure _
  | exact Keeps.get
  | exact Keeps.raise _
  | exact Keeps.notModelled _
  | exact Keeps.unspecified _
  | exact Keeps.throw _)

macro "keeps" : tactic => `(tactic| repeat' keeps_step)

/-- `p` is of nothing the integer instructions may change: the general registers, rip, the flags,
memory, and where a repeated instruction is. -/
structure BesideInteger {β : Type} (p : State M → β) : Prop where
  same : ∀ s gpr rip flags mem resume,
    p { s with gpr := gpr, rip := rip, flags := flags, mem := mem, resume := resume } = p s

macro_rules | `(tactic| keeps_step) => `(tactic|
  with_reducible (refine Keeps.modify ?_; intro _; exact BesideInteger.same (by assumption) ..))

-- the section names the memory for the lemmas that need it
set_option linter.unusedSectionVars false

section
variable [Memory M] {β : Type} {p : State M → β}

theorem keeps_known {α : Type} (flag : Option α) (what : String) :
    Keeps p (known flag what : Exec M α) := by unfold known; keeps
macro_rules | `(tactic| keeps_step) => `(tactic| with_reducible exact keeps_known ..)

theorem keeps_offsetOf (m : MemOperand) :
    Keeps p (offsetOf m : Exec M Address) := by unfold offsetOf; keeps
macro_rules | `(tactic| keeps_step) => `(tactic| with_reducible exact keeps_offsetOf ..)

theorem keeps_addressOf (m : MemOperand) :
    Keeps p (addressOf m : Exec M _) := by unfold addressOf; keeps
macro_rules | `(tactic| keeps_step) => `(tactic| with_reducible exact keeps_addressOf ..)

theorem keeps_linearAddress (segment : Segment) (access : Access) (a : Address) (size : Nat) :
    Keeps p (linearAddress segment access a size : Exec M Address) := by unfold linearAddress; keeps
macro_rules | `(tactic| keeps_step) => `(tactic| with_reducible exact keeps_linearAddress ..)

theorem keeps_checkPages (access : Access) (a : Address) (size : Nat) :
    Keeps p (checkPages access a size : Exec M Unit) := by unfold checkPages; keeps
macro_rules | `(tactic| keeps_step) => `(tactic| with_reducible exact keeps_checkPages ..)

theorem keeps_checkAlignment (a : Address) (alignment : Nat) :
    Keeps p (checkAlignment a alignment : Exec M Unit) := by unfold checkAlignment; keeps
macro_rules | `(tactic| keeps_step) => `(tactic| with_reducible exact keeps_checkAlignment ..)

theorem keeps_checkAccess (segment : Segment) (access : Access) (a : Address) (size : Nat)
    (alignment : Nat := size) :
    Keeps p (checkAccess segment access a size alignment : Exec M Address) := by unfold checkAccess; keeps
macro_rules | `(tactic| keeps_step) => `(tactic| with_reducible exact keeps_checkAccess ..)

theorem keeps_getReg (w : Width) (r : Reg) :
    Keeps p (getReg w r : Exec M _) := by unfold getReg; keeps
macro_rules | `(tactic| keeps_step) => `(tactic| with_reducible exact keeps_getReg ..)

theorem keeps_getFlags :
    Keeps p (getFlags : Exec M _) := by unfold getFlags; keeps
macro_rules | `(tactic| keeps_step) => `(tactic| with_reducible exact keeps_getFlags)

theorem keeps_condition (c : Condition) :
    Keeps p (condition c : Exec M _) := by unfold condition; keeps
macro_rules | `(tactic| keeps_step) => `(tactic| with_reducible exact keeps_condition ..)

theorem keeps_lowFlags (f : Flags) :
    Keeps p (lowFlags f : Exec M _) := by unfold lowFlags; keeps
macro_rules | `(tactic| keeps_step) => `(tactic| with_reducible exact keeps_lowFlags ..)

theorem keeps_stackAddress (a : BitVec 64) :
    Keeps p (stackAddress a : Exec M _) := by unfold stackAddress; keeps
macro_rules | `(tactic| keeps_step) => `(tactic| with_reducible exact keeps_stackAddress ..)

theorem keeps_load (segment : Segment) (w : Width) (a : Address) :
    Keeps p (load segment w a : Exec M _) := by unfold load; keeps
macro_rules | `(tactic| keeps_step) => `(tactic| with_reducible exact keeps_load ..)

theorem keeps_readOperand (w : Width) (src : Operand) :
    Keeps p (readOperand w src : Exec M _) := by unfold readOperand; keeps
macro_rules | `(tactic| keeps_step) => `(tactic| with_reducible exact keeps_readOperand ..)

theorem keeps_aluCompute (op : AluOp) {n : Nat} (f : Flags) (a b : BitVec n) :
    Keeps p (aluCompute op f a b : Exec M _) := by unfold aluCompute; keeps
macro_rules | `(tactic| keeps_step) => `(tactic| with_reducible exact keeps_aluCompute ..)

theorem keeps_shiftCompute (op : ShiftOp) {n : Nat} (f : Flags) (a : BitVec n) (count : Nat) :
    Keeps p (shiftCompute op f a count : Exec M _) := by unfold shiftCompute; keeps
macro_rules | `(tactic| keeps_step) => `(tactic| with_reducible exact keeps_shiftCompute ..)

theorem keeps_setReg (h : BesideInteger p) (w : Width) (r : Reg) (value : BitVec w.bits) :
    Keeps p (setReg w r value : Exec M Unit) := by unfold setReg State.setReg; keeps
macro_rules | `(tactic| keeps_step) => `(tactic| with_reducible exact keeps_setReg ‹_› ..)

theorem keeps_setFlags (h : BesideInteger p) (f : Flags) :
    Keeps p (setFlags f : Exec M Unit) := by unfold setFlags; keeps
macro_rules | `(tactic| keeps_step) => `(tactic| with_reducible exact keeps_setFlags ‹_› ..)

theorem keeps_store (h : BesideInteger p) (segment : Segment) (w : Width) (a : Address)
    (value : BitVec w.bits) :
    Keeps p (store segment w a value : Exec M Unit) := by unfold store; keeps
macro_rules | `(tactic| keeps_step) => `(tactic| with_reducible exact keeps_store ‹_› ..)

theorem keeps_writeRegister (h : BesideInteger p) (w : Width) (dst : Operand)
    (value : BitVec w.bits) :
    Keeps p (writeRegister w dst value : Exec M Unit) := by unfold writeRegister; keeps
macro_rules | `(tactic| keeps_step) => `(tactic|
  with_reducible exact keeps_writeRegister ‹_› ..)

theorem keeps_writeOperand (h : BesideInteger p) (w : Width) (dst : Operand)
    (value : BitVec w.bits) :
    Keeps p (writeOperand w dst value : Exec M Unit) := by unfold writeOperand; keeps
macro_rules | `(tactic| keeps_step) => `(tactic| with_reducible exact keeps_writeOperand ‹_› ..)

/-- The write `modifyOperand` gives back is to be used, so this is about what follows it. -/
theorem keeps_modifyOperand (h : BesideInteger p) {γ : Type} (w : Width) (dst : Operand)
    (f : BitVec w.bits × (BitVec w.bits → Exec M Unit) → Exec M γ)
    (hf : ∀ a write, (∀ value, Keeps p (write value)) → Keeps p (f (a, write))) :
    Keeps p (modifyOperand w dst >>= f) := by
  unfold modifyOperand
  split
  · simp only [bind_assoc, pure_bind]
    keeps
  · simp only [bind_assoc, pure_bind]
    keeps
macro_rules | `(tactic| keeps_step) => `(tactic|
  with_reducible refine keeps_modifyOperand ‹_› _ _ _ ?_)

theorem keeps_setRsp (h : BesideInteger p) (value : BitVec 64) :
    Keeps p (setRsp value : Exec M Unit) := by unfold setRsp; keeps
macro_rules | `(tactic| keeps_step) => `(tactic| with_reducible exact keeps_setRsp ‹_› ..)

theorem keeps_pushValue (h : BesideInteger p) (w : Width) (value : BitVec w.bits) :
    Keeps p (pushValue w value : Exec M Unit) := by unfold pushValue; keeps
macro_rules | `(tactic| keeps_step) => `(tactic| with_reducible exact keeps_pushValue ‹_› ..)

theorem keeps_popValue (h : BesideInteger p) (w : Width) :
    Keeps p (popValue w : Exec M _) := by unfold popValue; keeps
macro_rules | `(tactic| keeps_step) => `(tactic| with_reducible exact keeps_popValue ‹_› ..)

theorem keeps_vectorAddress (m : MemOperand) (access : Access) (count : Nat) (aligned : Bool)
    (alignment : Nat) :
    Keeps p (vectorAddress m access count aligned alignment : Exec M Address) := by
  unfold vectorAddress; keeps
macro_rules | `(tactic| keeps_step) => `(tactic| with_reducible exact keeps_vectorAddress ..)

theorem keeps_checkOperand (m : MemOperand) (access : Access) (size : Nat) :
    Keeps p (checkOperand m access size : Exec M Unit) := by unfold checkOperand; keeps
macro_rules | `(tactic| keeps_step) => `(tactic| with_reducible exact keeps_checkOperand ..)

theorem keeps_branchTarget (w : Width) (target : BitVec 64) :
    Keeps p (branchTarget w target : Exec M Address) := by unfold branchTarget; keeps
macro_rules | `(tactic| keeps_step) => `(tactic| with_reducible exact keeps_branchTarget ..)

theorem keeps_callTarget (w : Width) (target : BitVec 64) :
    Keeps p (callTarget w target : Exec M Address) := by unfold callTarget; keeps
macro_rules | `(tactic| keeps_step) => `(tactic| with_reducible exact keeps_callTarget ..)

theorem keeps_loadFlags (h : BesideInteger p) (w : Width) (value : BitVec 64) :
    Keeps p (loadFlags w value : Exec M Unit) := by unfold loadFlags; keeps
macro_rules | `(tactic| keeps_step) => `(tactic| with_reducible exact keeps_loadFlags ‹_› ..)

theorem keeps_branch (h : BesideInteger p) (w : Width) (target : BitVec 64) :
    Keeps p (branch w target : Exec M Unit) := by unfold branch; keeps
macro_rules | `(tactic| keeps_step) => `(tactic| with_reducible exact keeps_branch ‹_› ..)

theorem keeps_branchBy (h : BesideInteger p) (w : Width) (offset : BitVec 64) :
    Keeps p (branchBy w offset : Exec M Unit) := by unfold branchBy; keeps
macro_rules | `(tactic| keeps_step) => `(tactic| with_reducible exact keeps_branchBy ‹_› ..)

theorem keeps_execWide (h : BesideInteger p) (op : WideOp) (w : Width) (src : Operand) :
    Keeps p (execWide op w src : Exec M Unit) := by unfold execWide; keeps
macro_rules | `(tactic| keeps_step) => `(tactic| with_reducible exact keeps_execWide ‹_› ..)

theorem keeps_execBit (h : BesideInteger p) (op : BitOp) (w : Width) (dst src : Operand) :
    Keeps p (execBit op w dst src : Exec M Unit) := by unfold execBit; keeps
macro_rules | `(tactic| keeps_step) => `(tactic| with_reducible exact keeps_execBit ‹_› ..)

theorem keeps_execScan (h : BesideInteger p) (op : ScanOp) (w : Width) (dst : Reg) (src : Operand) :
    Keeps p (execScan op w dst src : Exec M Unit) := by unfold execScan; keeps
macro_rules | `(tactic| keeps_step) => `(tactic| with_reducible exact keeps_execScan ‹_› ..)

theorem keeps_execBmi (h : BesideInteger p) (op : Bmi) (w : Width) (dst : Reg) (a b : Operand) :
    Keeps p (execBmi op w dst a b : Exec M Unit) := by unfold execBmi; keeps
macro_rules | `(tactic| keeps_step) => `(tactic| with_reducible exact keeps_execBmi ‹_› ..)

theorem keeps_execString (h : BesideInteger p) (start : Address) (op : StringOp) (rep : Repeat)
    (w aw : Width)
    (segment : Option Segment) :
    Keeps p (execString start op rep w aw segment : Exec M Unit) := by unfold execString; keeps
macro_rules | `(tactic| keeps_step) => `(tactic| with_reducible exact keeps_execString ‹_› ..)

theorem keeps_execBcd (h : BesideInteger p) (op : BcdOp) :
    Keeps p (execBcd op : Exec M Unit) := by unfold execBcd; keeps
macro_rules | `(tactic| keeps_step) => `(tactic| with_reducible exact keeps_execBcd ‹_› ..)

/-- Whether an instruction is one of the general registers, the flags and memory. -/
def Insn.isInteger : Insn → Bool
  | .vector .. | .mask _ | .mmx _ | .x87 .. | .state _ | .segment _ => false
  | _ => true

set_option maxHeartbeats 4000000 in
theorem keeps_exec (h : BesideInteger p) (start : Address) (insn : Insn)
    (integer : insn.isInteger) : Keeps p (exec start insn : Exec M Unit) := by
  cases insn <;> first | (cases integer; done) | (unfold exec; keeps)

/-- An integer instruction leaves the vector, mask and x87 registers, MXCSR, the segments and the code
mode as they were, whatever its operands. -/
theorem step_integer (s after : State M) (insn : Insn) (size : Nat)
    (decoded : decode s.mode (fetchable s.mem s.codeWindow.1 s.codeWindow.2) = .ok (insn, size))
    (integer : insn.isInteger) (completes : step s = .next after) :
    (after.vec, after.opmask, after.x87, after.mxcsr, after.segments, after.mode)
      = (s.vec, s.opmask, s.x87, s.mxcsr, s.segments, s.mode) := by
  let p (s : State M) := (s.vec, s.opmask, s.x87, s.mxcsr, s.segments, s.mode)
  have beside : BesideInteger p := ⟨fun _ _ _ _ _ _ => rfl⟩
  have kept := keeps_exec beside s.rip insn integer
  unfold Keeps at kept
  have performs (t : State M) : perform s.rip insn t = match (exec s.rip insn).run t with
      | .ok ((), after) => (after, none)
      | .error stop => (t, some stop) := by
    cases insn <;> first | (cases integer; done) | rfl
  simp only [step, decoded, execute, performs] at completes
  generalize hrun : (exec (M := M) s.rip insn).run _ = r at completes
  rcases r with stop | ⟨⟨⟩, done⟩
  · cases stop <;> cases completes
  · cases completes
    have := kept _ _ _ hrun
    split <;> exact this

end

end X86
