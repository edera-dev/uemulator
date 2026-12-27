import X86.State
import X86.Vector
import X86.FloatVector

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

inductive BcdOp where
  | daa | das | aaa | aas
  | aam (base : BitVec 8)
  | aad (base : BitVec 8)
deriving DecidableEq, Repr

inductive VecOperand where
  | reg (r : VecReg)
  | mem (m : MemOperand)
deriving DecidableEq, Repr

/-- How an instruction with a vector operand is encoded, which decides three things: a VEX one
clears its destination above the result and a legacy one leaves that alone; only a legacy one needs
its memory operand aligned; and only VEX has 32-byte vectors. -/
structure VecForm where
  vex : Bool
  bytes : Nat
deriving DecidableEq, Repr

inductive VecInsn where
  /-- An operation on each lane. The ones with a single source take it from `b`. -/
  | lanes (op : Vec.Op) (dst a : VecReg) (b : VecOperand)
  /-- A shift of every element by the low 64 bits of a vector. -/
  | shift (kind : Vec.ShiftKind) (n : Nat) (dst a : VecReg) (count : VecOperand)
  /-- pmovsx and pmovzx. -/
  | extend (signed : Bool) (fromBits toBits : Nat) (dst : VecReg) (src : VecOperand)
  /-- `count` bytes into the low end of a register, zero above. -/
  | load (count : Nat) (aligned : Bool) (dst : VecReg) (src : VecOperand)
  /-- `count` bytes from element `first` of that size. To a register they are zero-extended. -/
  | store (count : Nat) (aligned : Bool) (first : Nat) (dst : VecOperand) (src : VecReg)
  /-- Element `to` of `n` bits of `a` replaced by element `from'` of `src` (0 in memory). -/
  | insert (n to from' : Nat) (dst a : VecReg) (src : VecOperand)
  /-- insertps, whose immediate then clears elements. -/
  | insertSingle (imm : Nat) (dst a : VecReg) (src : VecOperand)
  /-- movd, movq and pinsr from a general register or memory; movd clears the rest. -/
  | fromGeneral (w : Width) (dst : VecReg) (src : Operand)
  | insertGeneral (w : Width) (to : Nat) (dst a : VecReg) (src : Operand)
  /-- movd, movq and pextr. -/
  | toGeneral (w : Width) (first : Nat) (dst : Operand) (src : VecReg)
  | signs (n : Nat) (dst : Reg) (src : VecReg)
  /-- ptest, or vtestps and vtestpd, which look at the signs alone. -/
  | test (signsOf : Option Nat) (a : VecReg) (b : VecOperand)
  | blendBySign (n : Nat) (dst a : VecReg) (b : VecOperand) (mask : VecReg)
  | broadcast (n : Nat) (dst : VecReg) (src : VecOperand)
  /-- vpermq and vpermpd. -/
  | permuteQwords (imm : Nat) (dst : VecReg) (src : VecOperand)
  /-- vpermd and vpermps: the indexes are in `a`. -/
  | permuteDwords (dst a : VecReg) (b : VecOperand)
  | permuteLanes (imm : Nat) (dst a : VecReg) (b : VecOperand)
  /-- vpmaskmov and vmaskmovp. An element that is not selected cannot fault. -/
  | maskedLoad (n : Nat) (dst mask : VecReg) (src : MemOperand)
  | maskedStore (n : Nat) (dst : MemOperand) (mask src : VecReg)
  /-- An operation on every element, or on the lowest one with the rest of the lane from `a`. -/
  | float (op : Fp.Op) (f : Fp.Format) (scalar : Bool) (dst a : VecReg) (b : VecOperand)
  /-- haddps and hsubps. -/
  | floatHorizontal (subtract : Bool) (f : Fp.Format) (dst a : VecReg) (b : VecOperand)
  /-- dpps and dppd. -/
  | dotProduct (f : Fp.Format) (imm : Nat) (dst a : VecReg) (b : VecOperand)
  /-- comiss, whose flags are an unsigned comparison's, and ucomiss. -/
  | floatFlags (signals : Bool) (f : Fp.Format) (a : VecReg) (b : VecOperand)
  /-- `rounding` overrides MXCSR's. -/
  | convert (source target : Fp.Element) (rounding : Option Fp.Rounding) (dst : VecOperand)
      (src : VecOperand)
  /-- cvtss2sd and cvtsd2ss. -/
  | convertScalar (source target : Fp.Format) (dst a : VecReg) (b : VecOperand)
  | fromInteger (target : Fp.Format) (w : Width) (dst a : VecReg) (src : Operand)
  | toInteger (source : Fp.Format) (w : Width) (rounding : Option Fp.Rounding) (dst : Reg)
      (src : VecOperand)
  /-- vzeroupper, or vzeroall. -/
  | zero (all : Bool)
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
  /-- Decimal adjustments, which 64-bit code does not have. -/
  | bcd (op : BcdOp)
  | vector (form : VecForm) (insn : VecInsn)
  | nop
  | hlt
  | int3
  | ud2
deriving Repr

end X86
