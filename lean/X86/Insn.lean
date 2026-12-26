import X86.State

/-! Decoded instructions: what is left once prefixes, ModRM and SIB are read. -/

namespace X86

inductive Segment where
  | es | cs | ss | ds | fs | gs
deriving DecidableEq, Repr

structure MemOperand where
  base : Option Reg
  index : Option Reg
  /-- log2 of the scale. -/
  scale : Nat
  displacement : BitVec 64
  /-- Relative to the next instruction. -/
  ripRelative : Bool
  addressWidth : Width
  /-- A segment override. -/
  segment : Option Segment
deriving DecidableEq, Repr

inductive Operand where
  | reg (r : Reg)
  /-- ah, ch, dh, bh: bits 15:8 of registers 0 to 3. -/
  | high (r : Reg)
  | mem (m : MemOperand)
  | imm (value : BitVec 64)
deriving DecidableEq, Repr

def Operand.isMem : Operand → Bool
  | .mem _ => true
  | _ => false

inductive AluOp where
  | add | or | adc | sbb | and | sub | xor | cmp
deriving DecidableEq, Repr

/-- The group's operations in the order of their encodings. -/
def AluOp.ofCode : Nat → AluOp
  | 0 => .add | 1 => .or | 2 => .adc | 3 => .sbb | 4 => .and | 5 => .sub | 6 => .xor | _ => .cmp

inductive UnaryOp where
  | inc | dec | neg | not
deriving DecidableEq, Repr

inductive ShiftOp where
  | rol | ror | rcl | rcr | shl | shr | sar
deriving DecidableEq, Repr

/-- /6 is the undocumented alias of shl. -/
def ShiftOp.ofCode : Nat → ShiftOp
  | 0 => .rol | 1 => .ror | 2 => .rcl | 3 => .rcr | 5 => .shr | 7 => .sar | _ => .shl

inductive BitOp where
  | bt | bts | btr | btc
deriving DecidableEq, Repr

inductive ScanOp where
  | bsf | bsr | tzcnt | lzcnt | popcnt
deriving DecidableEq, Repr

inductive WideOp where
  | mul | imul | div | idiv
deriving DecidableEq, Repr

inductive Bmi where
  | andn | bextr | blsi | blsmsk | blsr | bzhi | pdep | pext | sarx | shlx | shrx
deriving DecidableEq, Repr

inductive StringOp where
  | movs | cmps | stos | lods | scas
deriving DecidableEq, Repr

inductive Repeat where
  | none | whileEqual | whileNotEqual
deriving DecidableEq, Repr

inductive LoopKind where
  | jcxz | loop | loope | loopne
deriving DecidableEq, Repr

inductive Insn where
  | alu (op : AluOp) (w : Width) (dst src : Operand)
  | test (w : Width) (a b : Operand)
  | unary (op : UnaryOp) (w : Width) (dst : Operand)
  /-- The count is an immediate, or cl. -/
  | shift (op : ShiftOp) (w : Width) (dst count : Operand)
  | doubleShift (left : Bool) (w : Width) (dst src count : Operand)
  | mov (w : Width) (dst src : Operand)
  /-- movzx and movsx (and movsxd). -/
  | extend (signed : Bool) (dstWidth srcWidth : Width) (dst src : Operand)
  | lea (w : Width) (dst : Reg) (m : MemOperand)
  | xchg (w : Width) (a b : Operand)
  | xadd (w : Width) (dst src : Operand)
  | cmpxchg (w : Width) (dst src : Operand)
  /-- The one-operand forms, on rdx:rax (ax for bytes). -/
  | wide (op : WideOp) (w : Width) (src : Operand)
  | imul (w : Width) (dst : Reg) (a b : Operand)
  | bit (op : BitOp) (w : Width) (dst src : Operand)
  | scan (op : ScanOp) (w : Width) (dst : Reg) (src : Operand)
  | bswap (w : Width) (r : Reg)
  | movbe (w : Width) (dst src : Operand)
  /-- cbw, cwde, cdqe: `w` is the width of the result. -/
  | signExtendAcc (w : Width)
  /-- cwd, cdq, cqo. -/
  | signIntoDx (w : Width)
  | push (w : Width) (src : Operand)
  | pop (w : Width) (dst : Operand)
  | pushf (w : Width)
  | popf (w : Width)
  | leave (w : Width)
  | enter (w : Width) (size : BitVec 64)
  | cmov (c : Condition) (w : Width) (dst : Reg) (src : Operand)
  | setcc (c : Condition) (dst : Operand)
  | jcc (c : Condition) (w : Width) (offset : BitVec 64)
  | jmpRelative (w : Width) (offset : BitVec 64)
  | jmpIndirect (w : Width) (target : Operand)
  | callRelative (w : Width) (offset : BitVec 64)
  | callIndirect (w : Width) (target : Operand)
  | ret (w : Width) (release : BitVec 64)
  | loop (kind : LoopKind) (w addressWidth : Width) (offset : BitVec 64)
  | carry (set : Option Bool)
  | direction (set : Bool)
  | lahf
  | sahf
  | bmi (op : Bmi) (w : Width) (dst : Reg) (a b : Operand)
  /-- mulx: the unsigned product of rdx and `src`. -/
  | mulx (w : Width) (high low : Reg) (src : Operand)
  | rorx (w : Width) (dst : Reg) (src : Operand) (count : Nat)
  /-- adcx (CF) or adox (OF). -/
  | addCarryOnly (overflow : Bool) (w : Width) (dst : Reg) (src : Operand)
  | crc32 (w : Width) (dst : Reg) (src : Operand)
  | string (op : StringOp) (rep : Repeat) (w addressWidth : Width) (segment : Option Segment)
  | xlat (addressWidth : Width) (segment : Option Segment)
  | nop
  | hlt
  | int3
  | ud2
deriving Repr

end X86
