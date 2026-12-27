import X86.Step

/-!
Facts about the model that hold whatever the instruction or the operands: how long an instruction
is, what a store leaves in memory, and that floating-point sums and products do not depend on the
order of the operands unless both are NaNs, where the first one's payload comes out.
-/

namespace X86

/-! ### Fetch and decode -/

theorem fetchable_length {M : Type} [Memory M] (m : M) (a : Address) (count : Nat) :
    (fetchable m a count).length ≤ count := by
  induction count generalizing a with
  | zero => simp [fetchable]
  | succ n ih =>
    unfold fetchable
    split
    · simpa using ih (a + 1)
    · simp

theorem decode_length {mode : CodeMode} {bytes : List UInt8} {insn : Insn} {size : Nat}
    (h : decode mode bytes = .ok (insn, size)) : size ≤ bytes.length := by
  simp only [decode, bind, Except.bind] at h
  split at h
  · cases h
  · cases h
    exact Nat.sub_le ..

theorem codeWindow_length {M : Type} (s : State M) : s.codeWindow.2 ≤ 15 := by
  unfold State.codeWindow
  split
  · exact Nat.le_refl 15
  · exact Nat.min_le_left ..

/-- No instruction `step` runs is longer than 15 bytes. -/
theorem step_length {M : Type} [Memory M] (s : State M) {insn : Insn} {size : Nat}
    (h : decode s.mode (fetchable s.mem s.codeWindow.1 s.codeWindow.2) = .ok (insn, size)) :
    size ≤ 15 :=
  Nat.le_trans (decode_length h) (Nat.le_trans (fetchable_length ..) (codeWindow_length s))

/-! ### Memory -/

/-- What makes a memory behave as one: a write changes the byte it is of, and no other. -/
class LawfulMemory (M : Type) [Memory M] : Prop where
  read_write : ∀ (m : M) (a b : Address) (value : BitVec 8),
    Memory.read (Memory.write m a value) b = if b = a then value else Memory.read m b

/-- The simplest memory there is: a byte for every address, all of it accessible. -/
instance : Memory (Address → BitVec 8) where
  permission _ _ _ := .allowed
  read m a := m a
  write m a value := fun b => if b = a then value else m b

instance : LawfulMemory (Address → BitVec 8) := ⟨fun _ _ _ _ => rfl⟩

/-- A store leaves every byte outside it alone. -/
theorem read_writeBytes_outside {M : Type} [Memory M] [LawfulMemory M] (m : M) (a b : Address)
    (value : BitVec 64) (count : Nat) (outside : ∀ i < count, b ≠ a + BitVec.ofNat 64 i) :
    Memory.read (writeBytes m a value count) b = Memory.read m b := by
  induction count generalizing m a value with
  | zero => rfl
  | succ n ih =>
    unfold writeBytes
    rw [ih, LawfulMemory.read_write, if_neg]
    · simpa using outside 0 (by omega)
    · intro i hi
      have := outside (i + 1) (by omega)
      intro h
      apply this
      rw [h, BitVec.add_assoc]
      congr 1
      apply BitVec.eq_of_toNat_eq
      simp [Nat.add_comm]

/-- The bytes of a store are those of its value. -/
theorem read_writeBytes_inside {M : Type} [Memory M] [LawfulMemory M] (m : M) (a : Address)
    (value : BitVec 64) (count i : Nat) (size : count ≤ 8) (hi : i < count) :
    Memory.read (writeBytes m a value count) (a + BitVec.ofNat 64 i)
      = (value >>> (8 * i)).setWidth 8 := by
  induction count generalizing m a value i with
  | zero => omega
  | succ n ih =>
    unfold writeBytes
    cases i with
    | zero =>
      rw [read_writeBytes_outside, LawfulMemory.read_write]
      · simp
      · intro i hi h
        have := congrArg BitVec.toNat h
        have one : BitVec.toNat (1 : BitVec 64) = 1 := rfl
        simp only [BitVec.toNat_add, BitVec.toNat_ofNat, one] at this
        omega
    | succ i =>
      have next : a + BitVec.ofNat 64 (i + 1) = a + 1 + BitVec.ofNat 64 i := by
        rw [BitVec.add_assoc]
        congr 1
        apply BitVec.eq_of_toNat_eq
        simp [Nat.add_comm]
      rw [next, ih _ _ _ _ (by omega) (by omega), ← BitVec.shiftRight_add]
      congr 2
      omega

/-! ### Floating point -/

namespace Fp

variable (f : Format)

theorem width_eq : 2 ^ f.width = f.signBit + f.signBit := by
  simp only [Format.signBit, Format.width, Nat.shiftLeft_eq, Nat.one_mul]
  rw [← Nat.mul_two, ← Nat.pow_succ]
  congr 1
  omega

theorem magnitude_zero (negative : Bool) : magnitude f (zero f negative) = 0 := by
  have positive : 0 < f.signBit := by
    simp [Format.signBit, Nat.shiftLeft_eq, Nat.pow_pos]
  unfold magnitude zero signed
  rw [BitVec.toNat_ofNat, width_eq]
  cases negative
  · simp
  · simp [Nat.mod_eq_of_lt (show f.signBit < f.signBit + f.signBit by omega)]

/-- DAZ makes no NaN of a number, nor the reverse. -/
theorem isNaN_operand (exponents : 0 < f.exponentBits) (c : Control) (a : BitVec f.width) :
    isNaN f (operand f c a) = isNaN f a := by
  unfold operand
  split
  · rename_i h
    simp only [Bool.and_eq_true, isDenormal, decide_eq_true_eq] at h
    simp only [isNaN, magnitude_zero, gt_iff_lt, decide_eq_decide]
    have : 1 <<< f.fractionBits ≤ f.infinity := by
      simp only [Format.infinity, Nat.shiftLeft_eq]
      exact Nat.mul_le_mul_right _ (Nat.le_sub_one_of_lt (Nat.one_lt_two_pow (by omega)))
    omega
  · rfl

theorem propagate_comm (a b : BitVec f.width) (h : ¬(isNaN f a ∧ isNaN f b)) :
    propagate f [a, b] = propagate f [b, a] := by
  unfold propagate
  cases ha : isNaN f a <;> cases hb : isNaN f b <;>
    simp_all [List.find?, Bool.or_comm]

theorem withDenormals_comm (a b : BitVec f.width) (r : Outcome f.width) :
    withDenormals f [a, b] r = withDenormals f [b, a] r := by
  simp [withDenormals, Bool.or_comm]

/-- A pattern is its sign and its magnitude. -/
theorem eq_of_magnitude {a b : BitVec f.width} (magnitudes : magnitude f a = magnitude f b)
    (signs : isNegative f a = isNegative f b) : a = b := by
  apply BitVec.eq_of_toNat_eq
  have ha := a.isLt
  have hb := b.isLt
  have rest (n : Nat) (h : n < f.signBit + f.signBit) :
      n % f.signBit = if n ≥ f.signBit then n - f.signBit else n := by
    split
    · rw [Nat.mod_eq_sub_mod (by omega), Nat.mod_eq_of_lt (by omega)]
    · rw [Nat.mod_eq_of_lt (by omega)]
  rw [width_eq] at ha hb
  simp only [magnitude, isNegative, rest _ ha, rest _ hb, decide_eq_decide] at magnitudes signs
  split at magnitudes <;> split at magnitudes <;> omega

theorem valueOf_infinite {a : BitVec f.width} {n : Bool} (h : valueOf f a = .infinite n) :
    magnitude f a = f.infinity ∧ isNegative f a = n := by
  simp only [valueOf] at h
  split at h
  · cases h
  · split at h
    · cases h
      exact ⟨by assumption, rfl⟩
    · split at h <;> cases h

/-- With two NaNs the result has the payload of the first. -/
theorem mul_comm (exponents : 0 < f.exponentBits) (c : Control) (a b : BitVec f.width)
    (h : ¬(isNaN f a ∧ isNaN f b)) : mul f c a b = mul f c b a := by
  rw [← isNaN_operand f exponents c a, ← isNaN_operand f exponents c b] at h
  unfold mul
  generalize operand f c a = a at *
  generalize operand f c b = b at *
  have sign : (isNegative f a != isNegative f b) = (isNegative f b != isNegative f a) := by
    cases isNegative f a <;> cases isNegative f b <;> rfl
  simp only [propagate_comm f a b h, withDenormals_comm f a b, sign, Bool.or_comm (isZero f a)]
  cases propagate f [b, a] with
  | some r => rfl
  | none =>
    cases valueOf f a <;> cases valueOf f b <;> try rfl
    simp only [Nat.mul_comm, Int.add_comm]

theorem add_comm (exponents : 0 < f.exponentBits) (c : Control) (a b : BitVec f.width)
    (h : ¬(isNaN f a ∧ isNaN f b)) : add f c a b = add f c b a := by
  rw [← isNaN_operand f exponents c a, ← isNaN_operand f exponents c b] at h
  unfold add
  generalize operand f c a = a at *
  generalize operand f c b = b at *
  simp only [propagate_comm f a b h, withDenormals_comm f a b]
  cases propagate f [b, a] with
  | some r => rfl
  | none =>
    cases ha : valueOf f a <;> cases hb : valueOf f b <;> try rfl
    · rename_i n n'
      obtain ⟨magnitude, sign⟩ := valueOf_infinite f ha
      obtain ⟨magnitude', sign'⟩ := valueOf_infinite f hb
      by_cases same : n = n'
      · have : a = b := eq_of_magnitude f (magnitude.trans magnitude'.symm) (by rw [sign, sign', same])
        simp [same, this]
      · simp [same, Ne.symm same]
    · rename_i n m e n' m' e'
      have sum : exactSum n m e n' m' e' = exactSum n' m' e' n m e := by
        simp only [exactSum, Int.min_comm e e', Int.add_comm]
      have zero : zeroSign c n n' = zeroSign c n' n := by
        unfold zeroSign
        cases n <;> cases n' <;> rfl
      simp only [sum, zero]

end Fp

end X86
