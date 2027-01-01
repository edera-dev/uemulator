import X86.Step

/-!
The step function on whole encodings: what one instruction does to a state, for every state. Such
a theorem is where a proof about a program starts, and a corpus case is an instance of it.
-/

namespace X86

/-- `add rax, rcx`, whatever bytes follow it. -/
theorem decode_add_rax_rcx (rest : List UInt8) :
    decode .long64 (0x48 :: 0x01 :: 0xc8 :: rest)
      = .ok (.alu .add .b64 (.reg .rax) (.reg .rcx), 3) := by
  have h : (0x48 :: 0x01 :: 0xc8 :: rest).length - rest.length = 3 := by
    simp only [List.length_cons]; omega
  show Except.ok (_, (0x48 :: 0x01 :: 0xc8 :: rest).length - rest.length) = _
  rw [h]
  rfl

theorem add_result {w : Nat} (f : Flags) (a b : BitVec w) : (Alu.add f a b false).1 = a + b := by
  simp [Alu.add, Alu.ofBool]

theorem step_add_rax_rcx {M : Type} [Memory M] (s : State M) (rest : List UInt8)
    (mode : s.mode = .long64)
    (fresh : s.resume = none)
    (code : fetchable s.mem s.rip maxInsnBytes = 0x48 :: 0x01 :: 0xc8 :: rest) :
    step s = .next { s with
      rip := s.rip + 3
      gpr := s.gpr.set 0 (s.gpr[0] + s.gpr[1])
      flags := (Alu.add s.flags s.gpr[0] s.gpr[1] false).2 } := by
  have window : s.codeWindow = (s.rip, maxInsnBytes) := by simp [State.codeWindow, mode]
  simp [step, window, execute, perform, add_result, fresh, code, mode, decode_add_rax_rcx, exec, readOperand, modifyOperand, writeRegister,
    getReg, setReg, getFlags, setFlags, aluCompute, State.reg, State.setReg, merge, Reg.rax, Reg.rcx,
    StateT.run, bind, StateT.bind, Except.bind, pure, StateT.pure, Except.pure, get, getThe,
    MonadStateOf.get, StateT.get, modify, modifyGet, MonadStateOf.modifyGet, StateT.modifyGet]

end X86
