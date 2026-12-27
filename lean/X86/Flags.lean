/-! Operand widths and the status flags. -/

namespace X86

inductive Width where
  | b8 | b16 | b32 | b64
deriving DecidableEq, Repr, Inhabited

@[reducible] def Width.bytes : Width → Nat
  | .b8 => 1
  | .b16 => 2
  | .b32 => 4
  | .b64 => 8

@[reducible] def Width.bits : Width → Nat
  | .b8 => 8
  | .b16 => 16
  | .b32 => 32
  | .b64 => 64

/-- A status flag. `none` is a flag the manuals leave undefined: any value is allowed, and an
instruction that reads it has no specified result. -/
abbrev Flag := Option Bool

structure Flags where
  cf : Flag
  pf : Flag
  af : Flag
  zf : Flag
  sf : Flag
  of : Flag
  /-- The direction flag, which nothing leaves undefined. -/
  df : Bool
  /-- NT, with which iret would leave a task. -/
  nt : Bool := false
  /-- ID, which says by changing that there is cpuid. -/
  id : Bool := false
  /-- AC. The model's ring 3 has CR0.AM set, as Linux has it, so this turns on alignment checks. -/
  ac : Bool := false
deriving DecidableEq, Repr, Inhabited

inductive Condition where
  | o | no | b | ae | e | ne | be | a | s | ns | p | np | l | ge | le | g
deriving DecidableEq, Repr, Inhabited

/-- Condition codes in the order of their encodings. -/
def Condition.ofCode : Nat → Condition
  | 0 => .o | 1 => .no | 2 => .b | 3 => .ae | 4 => .e | 5 => .ne | 6 => .be | 7 => .a
  | 8 => .s | 9 => .ns | 10 => .p | 11 => .np | 12 => .l | 13 => .ge | 14 => .le | _ => .g

/-- Whether a condition holds; `none` if it depends on an undefined flag. -/
def Condition.holds (c : Condition) (f : Flags) : Option Bool :=
  match c with
  | .o => f.of
  | .no => return !(← f.of)
  | .b => f.cf
  | .ae => return !(← f.cf)
  | .e => f.zf
  | .ne => return !(← f.zf)
  | .be => return (← f.cf) || (← f.zf)
  | .a => return !((← f.cf) || (← f.zf))
  | .s => f.sf
  | .ns => return !(← f.sf)
  | .p => f.pf
  | .np => return !(← f.pf)
  | .l => return (← f.sf) != (← f.of)
  | .ge => return (← f.sf) == (← f.of)
  | .le => return (← f.zf) || (← f.sf) != (← f.of)
  | .g => return !((← f.zf) || (← f.sf) != (← f.of))

end X86
