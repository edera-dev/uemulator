import X86.Insn

/-!
Bytes to an instruction, for 64-bit code and 32-bit compatibility-mode code. SDM vol. 2 chapter 2
and appendix A.

An opcode outside the modelled subset is `notModelled`, never #UD: only what the manuals say is
invalid is `undefined`.
-/

namespace X86

inductive DecodeStop where
  /-- The bytes end before the instruction does. -/
  | needMore
  /-- #UD. -/
  | undefined
  | notModelled (what : String)
deriving DecidableEq, Repr

/-- The bytes not read yet. -/
abbrev Dec := StateT (List UInt8) (Except DecodeStop)

namespace Decode

def undefined {α} : Dec α := throw .undefined
def unmodelled {α} (what : String) : Dec α := throw (.notModelled what)

def byte : Dec Nat := do
  match ← get with
  | [] => throw .needMore
  | b :: rest => set rest; return b.toNat

def little : (count : Nat) → Dec Nat
  | 0 => return 0
  | n + 1 => do
    let low ← byte
    return low + 256 * (← little n)

/-- `count` bytes, sign-extended. -/
def signed (count : Nat) : Dec (BitVec 64) := do
  return (BitVec.ofNat (8 * count) (← little count)).signExtend 64

inductive RepPrefix where
  | none | repne | rep
deriving DecidableEq, Repr

structure Prefixes where
  operandSize : Bool := false
  addressSize : Bool := false
  lock : Bool := false
  rep : RepPrefix := .none
  segment : Option Segment := none
  rex : Option Nat := none
deriving Repr

def Prefixes.rexBit (p : Prefixes) (bit : Nat) : Nat := (p.rex.getD 0) >>> bit &&& 1
def Prefixes.wide (p : Prefixes) : Bool := p.rexBit 3 = 1

/-- The prefixes and the opcode byte after them. A REX prefix counts only right before the
opcode; in 64-bit code the es, cs, ss and ds overrides do nothing. -/
def prefixes (mode : CodeMode) : (limit : Nat) → Prefixes → Dec (Prefixes × Nat)
  | 0, _ => throw .needMore
  | n + 1, p => do
    let b ← byte
    let continue' (q : Prefixes) := prefixes mode n { q with rex := none }
    let override (s : Segment) :=
      continue' (if mode = .long64 then p else { p with segment := some s })
    match b with
    | 0x66 => continue' { p with operandSize := true }
    | 0x67 => continue' { p with addressSize := true }
    | 0xf0 => continue' { p with lock := true }
    | 0xf2 => continue' { p with rep := .repne }
    | 0xf3 => continue' { p with rep := .rep }
    | 0x26 => override .es
    | 0x2e => override .cs
    | 0x36 => override .ss
    | 0x3e => override .ds
    | 0x64 => continue' { p with segment := some .fs }
    | 0x65 => continue' { p with segment := some .gs }
    | _ =>
      if mode = .long64 ∧ b >>> 4 = 4 then prefixes mode n { p with rex := some b }
      else return (p, b)

def reg4 (n : Nat) : Reg := Fin.ofNat 16 n

/-- A general register operand; without REX, byte registers 4 to 7 are ah, ch, dh, bh. -/
def gpr (hasRex : Bool) (w : Width) (n : Nat) : Operand :=
  if w = .b8 ∧ !hasRex ∧ 4 ≤ n ∧ n < 8 then .high (reg4 (n - 4)) else .reg (reg4 n)

/-- ModRM, with the extensions of REX or VEX applied. -/
structure ModRM where
  /-- ModRM.reg without its extension: the opcode extension of a group. -/
  digit : Nat
  reg : Nat
  /-- The register number, or the memory operand. -/
  rm : Nat ⊕ MemOperand

/-- The base and index registers of 16-bit addressing. -/
def address16 : Nat → Option Reg × Option Reg
  | 0 => (some .rbx, some .rsi)
  | 1 => (some .rbx, some .rdi)
  | 2 => (some .rbp, some .rsi)
  | 3 => (some .rbp, some .rdi)
  | 4 => (some .rsi, none)
  | 5 => (some .rdi, none)
  | 6 => (some .rbp, none)
  | _ => (some .rbx, none)

def modrm (mode : CodeMode) (p : Prefixes) (r x b : Nat) : Dec ModRM := do
  let m ← byte
  let mod := m >>> 6
  let digit := m >>> 3 &&& 7
  let low := m &&& 7
  let reg := digit + 8 * r
  if mod = 3 then return { digit, reg, rm := .inl (low + 8 * b) }
  let addressWidth : Width := match mode, p.addressSize with
    | .long64, false => .b64
    | .long64, true => .b32
    | .compat32, false => .b32
    | .compat32, true => .b16
  let operand (base index : Option Reg) (scale : Nat) (displacement : BitVec 64)
      (ripRelative : Bool := false) : ModRM :=
    { digit, reg, rm := .inr { base, index, scale, displacement, ripRelative, addressWidth
                               segment := p.segment } }
  if addressWidth = .b16 then
    if mod = 0 ∧ low = 6 then return operand none none 0 (← signed 2)
    let displacement ← if mod = 1 then signed 1 else if mod = 2 then signed 2 else pure 0
    let (base, index) := address16 low
    return operand base index 0 displacement
  let short := if mod = 1 then signed 1 else if mod = 2 then signed 4 else pure 0
  if low = 4 then
    let sib ← byte
    let indexNumber := (sib >>> 3 &&& 7) + 8 * x
    let index := if indexNumber = 4 then none else some (reg4 indexNumber)
    if sib &&& 7 = 5 ∧ mod = 0 then
      return operand none index (sib >>> 6) (← signed 4)
    return operand (some (reg4 ((sib &&& 7) + 8 * b))) index (sib >>> 6) (← short)
  if low = 5 ∧ mod = 0 then
    return operand none none 0 (← signed 4) (ripRelative := mode = .long64)
  return operand (some (reg4 (low + 8 * b))) none 0 (← short)

/-- What the prefixes make of the default sizes, for a legacy opcode. -/
structure Context where
  mode : CodeMode
  p : Prefixes

namespace Context

/-- The width of an operand that is not a byte: REX.W wins over 66. -/
def operandWidth (c : Context) : Width :=
  if c.p.wide then .b64 else if c.p.operandSize then .b16 else .b32

/-- For push, pop, near branches and the rest of what defaults to 64 bits in 64-bit code. -/
def stackWidth (c : Context) : Width :=
  if c.p.operandSize ∧ !c.p.wide then .b16 else if c.mode = .long64 then .b64 else .b32

def addressWidth (c : Context) : Width :=
  match c.mode, c.p.addressSize with
  | .long64, false => .b64
  | .long64, true => .b32
  | .compat32, false => .b32
  | .compat32, true => .b16

def width (c : Context) (op : Nat) : Width := if op &&& 1 = 0 then .b8 else c.operandWidth
def hasRex (c : Context) : Bool := c.p.rex.isSome

def modrm (c : Context) : Dec ModRM :=
  Decode.modrm c.mode c.p (c.p.rexBit 2) (c.p.rexBit 1) (c.p.rexBit 0)

def reg (c : Context) (w : Width) (m : ModRM) : Operand := gpr c.hasRex w m.reg

def rm (c : Context) (w : Width) (m : ModRM) : Operand :=
  match m.rm with
  | .inl n => gpr c.hasRex w n
  | .inr mem => .mem mem

/-- The register the low bits of an opcode name. -/
def opcodeReg (c : Context) (op : Nat) : Nat := (op &&& 7) + 8 * c.p.rexBit 0

/-- An immediate of the operand's width, but at most 4 bytes. -/
def immediate (_ : Context) (w : Width) : Dec Operand :=
  return .imm (← signed (min w.bytes 4))

/-- The width of a near branch. In 64-bit code Intel ignores 66 and AMD truncates rip to 16 bits. -/
def branchWidth (c : Context) : Dec Width := do
  if c.p.operandSize ∧ c.mode = .long64 ∧ !c.p.wide then unmodelled "66 on a near branch"
  return c.stackWidth

def branchOffset (_ : Context) (w : Width) : Dec (BitVec 64) :=
  signed (if w = .b16 then 2 else 4)

end Context

open Context

def memOnly (operand : Operand) : Dec MemOperand :=
  match operand with
  | .mem m => return m
  | _ => undefined

def hex2 (n : Nat) : String :=
  let digits := (Nat.toDigits 16 n).asString
  if n < 16 then "0" ++ digits else digits

/-- Group 3: F6 and F7. -/
def group3 (c : Context) (op : Nat) : Dec Insn := do
  let w := c.width op
  let m ← c.modrm
  let rm := c.rm w m
  match m.digit with
  | 0 | 1 => return .test w rm (← c.immediate w)
  | 2 => return .unary .not w rm
  | 3 => return .unary .neg w rm
  | 4 => return .wide .mul w rm
  | 5 => return .wide .imul w rm
  | 6 => return .wide .div w rm
  | _ => return .wide .idiv w rm

def group5 (c : Context) (op : Nat) : Dec Insn := do
  let w := c.width op
  let m ← c.modrm
  match m.digit with
  | 0 => return .unary .inc w (c.rm w m)
  | 1 => return .unary .dec w (c.rm w m)
  | 2 =>
    if op = 0xfe then undefined
    let w ← c.branchWidth
    return .callIndirect w (c.rm w m)
  | 4 =>
    if op = 0xfe then undefined
    let w ← c.branchWidth
    return .jmpIndirect w (c.rm w m)
  | 6 => if op = 0xfe then undefined else return .push c.stackWidth (c.rm c.stackWidth m)
  | 7 => undefined
  | _ => if op = 0xfe then undefined else unmodelled "far branch"

def stringRepeat (c : Context) : Repeat :=
  match c.p.rep with
  | .none => .none
  | .rep => .whileEqual
  | .repne => .whileNotEqual

/-- The one-byte map. -/
def oneByte (c : Context) (op : Nat) : Dec Insn := do
  let long := c.mode = .long64
  let w := c.width op
  let acc := Operand.reg .rax
  let string (kind : StringOp) : Dec Insn :=
    return .string kind (stringRepeat c) w c.addressWidth c.p.segment
  if op < 0x40 then
    let kind := AluOp.ofCode (op >>> 3)
    match op &&& 7 with
    | 0 | 1 => let m ← c.modrm; return .alu kind w (c.rm w m) (c.reg w m)
    | 2 | 3 => let m ← c.modrm; return .alu kind w (c.reg w m) (c.rm w m)
    | 4 | 5 => return .alu kind w acc (← c.immediate w)
    | _ => if long then undefined else match op with
      | 0x27 => return .bcd .daa
      | 0x2f => return .bcd .das
      | 0x37 => return .bcd .aaa
      | 0x3f => return .bcd .aas
      | _ => unmodelled "segment push or pop"
  else if op < 0x50 then
    -- 64-bit code has REX here
    let w := c.operandWidth
    return .unary (if op < 0x48 then .inc else .dec) w (.reg (reg4 (op &&& 7)))
  else if op < 0x58 then return .push c.stackWidth (.reg (reg4 (c.opcodeReg op)))
  else if op < 0x60 then return .pop c.stackWidth (.reg (reg4 (c.opcodeReg op)))
  else if 0x70 ≤ op ∧ op < 0x80 then
    let w ← c.branchWidth
    return .jcc (.ofCode (op &&& 15)) w (← signed 1)
  else if 0x91 ≤ op ∧ op < 0x98 then
    return .xchg c.operandWidth acc (.reg (reg4 (c.opcodeReg op)))
  else if 0xb0 ≤ op ∧ op < 0xb8 then
    return .mov .b8 (gpr c.hasRex .b8 (c.opcodeReg op)) (← c.immediate .b8)
  else if 0xb8 ≤ op ∧ op < 0xc0 then
    -- the only instruction with an immediate of 8 bytes
    let w := c.operandWidth
    return .mov w (.reg (reg4 (c.opcodeReg op))) (.imm (← signed w.bytes))
  else match op with
  | 0x62 => if long then unmodelled "evex" else
    let m ← c.modrm
    if m.rm matches .inl _ then unmodelled "evex" else unmodelled "bound"
  | 0x63 =>
    if !long then unmodelled "arpl"
    let m ← c.modrm
    let from' := if c.operandWidth = .b16 then Width.b16 else .b32
    return .extend true c.operandWidth from' (c.reg c.operandWidth m) (c.rm from' m)
  | 0x68 => let i ← c.immediate c.operandWidth; return .push c.stackWidth i
  | 0x6a => return .push c.stackWidth (.imm (← signed 1))
  | 0x69 =>
    let w := c.operandWidth
    let m ← c.modrm
    return .imul w (reg4 m.reg) (c.rm w m) (← c.immediate w)
  | 0x6b =>
    let w := c.operandWidth
    let m ← c.modrm
    return .imul w (reg4 m.reg) (c.rm w m) (.imm (← signed 1))
  | 0x80 | 0x81 | 0x82 | 0x83 =>
    if op = 0x82 ∧ long then undefined
    let m ← c.modrm
    let i ← if op = 0x81 then c.immediate w else .imm <$> signed 1
    return .alu (.ofCode m.digit) w (c.rm w m) i
  | 0x84 | 0x85 => let m ← c.modrm; return .test w (c.rm w m) (c.reg w m)
  | 0x86 | 0x87 => let m ← c.modrm; return .xchg w (c.rm w m) (c.reg w m)
  | 0x88 | 0x89 => let m ← c.modrm; return .mov w (c.rm w m) (c.reg w m)
  | 0x8a | 0x8b => let m ← c.modrm; return .mov w (c.reg w m) (c.rm w m)
  | 0x8d =>
    let w := c.operandWidth
    let m ← c.modrm
    return .lea w (reg4 m.reg) (← memOnly (c.rm w m))
  | 0x8f =>
    let m ← c.modrm
    if m.digit ≠ 0 then unmodelled "xop"
    return .pop c.stackWidth (c.rm c.stackWidth m)
  | 0x90 =>
    if c.p.rep = .rep then return .nop
    if c.p.rexBit 0 = 1 then return .xchg c.operandWidth acc (.reg (reg4 8))
    return .nop
  | 0x98 => return .signExtendAcc c.operandWidth
  | 0x99 => return .signIntoDx c.operandWidth
  | 0x9c => return .pushf c.stackWidth
  | 0x9d => return .popf c.stackWidth
  | 0x9e => return .sahf
  | 0x9f => return .lahf
  | 0xa0 | 0xa1 | 0xa2 | 0xa3 =>
    let displacement := BitVec.ofNat 64 (← little c.addressWidth.bytes)
    let m := Operand.mem { base := none, index := none, scale := 0, displacement
                           ripRelative := false, addressWidth := c.addressWidth
                           segment := c.p.segment }
    return if op < 0xa2 then .mov w acc m else .mov w m acc
  | 0xa4 | 0xa5 => string .movs
  | 0xa6 | 0xa7 => string .cmps
  | 0xa8 | 0xa9 => return .test w acc (← c.immediate w)
  | 0xaa | 0xab => string .stos
  | 0xac | 0xad => string .lods
  | 0xae | 0xaf => string .scas
  | 0xc0 | 0xc1 =>
    let m ← c.modrm
    return .shift (.ofCode m.digit) w (c.rm w m) (.imm (← signed 1))
  | 0xd0 | 0xd1 => let m ← c.modrm; return .shift (.ofCode m.digit) w (c.rm w m) (.imm 1)
  | 0xd2 | 0xd3 => let m ← c.modrm; return .shift (.ofCode m.digit) w (c.rm w m) (.reg .rcx)
  | 0xc2 => let w ← c.branchWidth; return .ret w (BitVec.ofNat 64 (← little 2))
  | 0xc3 => let w ← c.branchWidth; return .ret w 0
  | 0xc6 | 0xc7 =>
    let m ← c.modrm
    if m.digit ≠ 0 then unmodelled "group 11"
    return .mov w (c.rm w m) (← c.immediate w)
  | 0xc8 =>
    let size ← little 2
    if (← byte) &&& 31 ≠ 0 then unmodelled "enter with a nesting level"
    return .enter c.stackWidth (BitVec.ofNat 64 size)
  | 0xc9 => return .leave c.stackWidth
  | 0xcc => return .int3
  | 0xd4 => if long then undefined else return .bcd (.aam (BitVec.ofNat 8 (← byte)))
  | 0xd5 => if long then undefined else return .bcd (.aad (BitVec.ofNat 8 (← byte)))
  | 0xd7 => return .xlat c.addressWidth c.p.segment
  | 0xe0 | 0xe1 | 0xe2 | 0xe3 =>
    let kind := match op with
      | 0xe0 => LoopKind.loopne | 0xe1 => .loope | 0xe2 => .loop | _ => .jcxz
    let w ← c.branchWidth
    return .loop kind w c.addressWidth (← signed 1)
  | 0xe8 => let w ← c.branchWidth; return .callRelative w (← c.branchOffset w)
  | 0xe9 => let w ← c.branchWidth; return .jmpRelative w (← c.branchOffset w)
  | 0xeb => let w ← c.branchWidth; return .jmpRelative w (← signed 1)
  | 0xf4 => return .hlt
  | 0xf5 => return .carry none
  | 0xf8 => return .carry (some false)
  | 0xf9 => return .carry (some true)
  | 0xfc => return .direction false
  | 0xfd => return .direction true
  | 0xf6 | 0xf7 => group3 c op
  | 0xfe | 0xff => group5 c op
  | _ => unmodelled s!"opcode {hex2 op}"

/-! ### Vector instructions -/

/-- What a legacy or VEX encoding of a vector instruction says before its ModRM. -/
structure VecContext where
  c : Context
  /-- The mandatory prefix as VEX numbers it: none, 66, F3, F2. -/
  pp : Nat
  vex : Bool := false
  /-- VEX.L: 32-byte vectors. -/
  long : Bool := false
  /-- W. Outside 64-bit code it still chooses among vector instructions, but no general register
  is 64 bits wide. -/
  wide : Bool := false
  /-- The first source of a VEX instruction, and whether vvvv is all ones, as it must be in one
  that has no use for it. -/
  source : Nat := 0
  sourceUnused : Bool := true
  /-- The extensions of ModRM's registers. -/
  extension : Nat × Nat × Nat

namespace VecContext

def modrm (v : VecContext) : Dec ModRM :=
  Decode.modrm v.c.mode v.c.p v.extension.1 v.extension.2.1 v.extension.2.2

def form (v : VecContext) : VecForm := { vex := v.vex, bytes := if v.long then 32 else 16 }

def generalWidth (v : VecContext) : Width :=
  if v.wide ∧ v.c.mode = .long64 then .b64 else .b32

end VecContext

def vecReg (n : Nat) : VecReg := Fin.ofNat 32 n

def vecRm (m : ModRM) : VecOperand :=
  match m.rm with
  | .inl n => .reg (vecReg n)
  | .inr mem => .mem mem

def generalRm (m : ModRM) : Operand :=
  match m.rm with
  | .inl n => .reg (reg4 n)
  | .inr mem => .mem mem

/-- The lane operations with two sources and no immediate, by map, prefix and opcode. -/
def laneOp : (map pp op : Nat) → Option Vec.Op
  | 1, 0, 0x14 => some (.interleaveLow 32)
  | 1, 1, 0x14 => some (.interleaveLow 64)
  | 1, 0, 0x15 => some (.interleaveHigh 32)
  | 1, 1, 0x15 => some (.interleaveHigh 64)
  | 1, 0, 0x54 | 1, 1, 0x54 | 1, 1, 0xdb => some .and
  | 1, 0, 0x55 | 1, 1, 0x55 | 1, 1, 0xdf => some .andn
  | 1, 0, 0x56 | 1, 1, 0x56 | 1, 1, 0xeb => some .or
  | 1, 0, 0x57 | 1, 1, 0x57 | 1, 1, 0xef => some .xor
  | 1, 1, 0x60 => some (.interleaveLow 8)
  | 1, 1, 0x61 => some (.interleaveLow 16)
  | 1, 1, 0x62 => some (.interleaveLow 32)
  | 1, 1, 0x63 => some (.pack true 16)
  | 1, 1, 0x64 => some (.greater 8)
  | 1, 1, 0x65 => some (.greater 16)
  | 1, 1, 0x66 => some (.greater 32)
  | 1, 1, 0x67 => some (.pack false 16)
  | 1, 1, 0x68 => some (.interleaveHigh 8)
  | 1, 1, 0x69 => some (.interleaveHigh 16)
  | 1, 1, 0x6a => some (.interleaveHigh 32)
  | 1, 1, 0x6b => some (.pack true 32)
  | 1, 1, 0x6c => some (.interleaveLow 64)
  | 1, 1, 0x6d => some (.interleaveHigh 64)
  | 1, 1, 0x74 => some (.equal 8)
  | 1, 1, 0x75 => some (.equal 16)
  | 1, 1, 0x76 => some (.equal 32)
  | 1, 1, 0xd4 => some (.add 64)
  | 1, 1, 0xd5 => some (.mulLow 16)
  | 1, 1, 0xd8 => some (.subSaturated false 8)
  | 1, 1, 0xd9 => some (.subSaturated false 16)
  | 1, 1, 0xda => some (.min false 8)
  | 1, 1, 0xdc => some (.addSaturated false 8)
  | 1, 1, 0xdd => some (.addSaturated false 16)
  | 1, 1, 0xde => some (.max false 8)
  | 1, 1, 0xe0 => some (.average 8)
  | 1, 1, 0xe3 => some (.average 16)
  | 1, 1, 0xe4 => some (.mulHigh false)
  | 1, 1, 0xe5 => some (.mulHigh true)
  | 1, 1, 0xe8 => some (.subSaturated true 8)
  | 1, 1, 0xe9 => some (.subSaturated true 16)
  | 1, 1, 0xea => some (.min true 16)
  | 1, 1, 0xec => some (.addSaturated true 8)
  | 1, 1, 0xed => some (.addSaturated true 16)
  | 1, 1, 0xee => some (.max true 16)
  | 1, 1, 0xf4 => some (.mulWide false)
  | 1, 1, 0xf5 => some .maddWords
  | 1, 1, 0xf6 => some .sumOfDifferences
  | 1, 1, 0xf8 => some (.sub 8)
  | 1, 1, 0xf9 => some (.sub 16)
  | 1, 1, 0xfa => some (.sub 32)
  | 1, 1, 0xfb => some (.sub 64)
  | 1, 1, 0xfc => some (.add 8)
  | 1, 1, 0xfd => some (.add 16)
  | 1, 1, 0xfe => some (.add 32)
  | 2, 1, 0x00 => some .shuffleBytes
  | 2, 1, 0x01 => some (.horizontalAdd 16)
  | 2, 1, 0x02 => some (.horizontalAdd 32)
  | 2, 1, 0x03 => some .horizontalAddSaturated
  | 2, 1, 0x04 => some .maddBytes
  | 2, 1, 0x05 => some (.horizontalSub 16)
  | 2, 1, 0x06 => some (.horizontalSub 32)
  | 2, 1, 0x07 => some .horizontalSubSaturated
  | 2, 1, 0x08 => some (.sign 8)
  | 2, 1, 0x09 => some (.sign 16)
  | 2, 1, 0x0a => some (.sign 32)
  | 2, 1, 0x0b => some .mulRound
  | 2, 1, 0x28 => some (.mulWide true)
  | 2, 1, 0x29 => some (.equal 64)
  | 2, 1, 0x2b => some (.pack false 32)
  | 2, 1, 0x37 => some (.greater 64)
  | 2, 1, 0x38 => some (.min true 8)
  | 2, 1, 0x39 => some (.min true 32)
  | 2, 1, 0x3a => some (.min false 16)
  | 2, 1, 0x3b => some (.min false 32)
  | 2, 1, 0x3c => some (.max true 8)
  | 2, 1, 0x3d => some (.max true 32)
  | 2, 1, 0x3e => some (.max false 16)
  | 2, 1, 0x3f => some (.max false 32)
  | 2, 1, 0x40 => some (.mulLow 32)
  | _, _, _ => none

/-- The lane operations with one source and no immediate. -/
def unaryLaneOp : (map pp op : Nat) → Option Vec.Op
  | 1, 2, 0x12 => some .duplicateEvenSingles
  | 1, 2, 0x16 => some .duplicateOddSingles
  | 2, 1, 0x1c => some (.abs 8)
  | 2, 1, 0x1d => some (.abs 16)
  | 2, 1, 0x1e => some (.abs 32)
  | 2, 1, 0x41 => some .minimumPosition
  | _, _, _ => none

/-- The element widths of pmovsx and pmovzx, by the low bits of their opcodes. -/
def extension : Nat → Option (Nat × Nat)
  | 0 => some (8, 16) | 1 => some (8, 32) | 2 => some (8, 64)
  | 3 => some (16, 32) | 4 => some (16, 64) | 5 => some (32, 64)
  | _ => none

/-- psrlw, psrad, psllq and the rest: the kind of shift and the element's width. -/
def shiftByVector : Nat → Option (Vec.ShiftKind × Nat)
  | 0xd1 => some (.logical, 16) | 0xd2 => some (.logical, 32) | 0xd3 => some (.logical, 64)
  | 0xe1 => some (.arithmetic, 16) | 0xe2 => some (.arithmetic, 32)
  | 0xf1 => some (.left, 16) | 0xf2 => some (.left, 32) | 0xf3 => some (.left, 64)
  | _ => none

/-- Groups 12 to 14. -/
def shiftGroup (op digit count : Nat) : Option Vec.Op :=
  let n := if op = 0x71 then 16 else if op = 0x72 then 32 else 64
  match op, digit with
  | _, 2 => some (.shiftAll .logical n count)
  | 0x71, 4 | 0x72, 4 => some (.shiftAll .arithmetic n count)
  | _, 6 => some (.shiftAll .left n count)
  | 0x73, 3 => some (.shiftBytes false count)
  | 0x73, 7 => some (.shiftBytes true count)
  | _, _ => none

/-- The operations of the 0F map that have packed and scalar forms in both precisions. -/
def floatOp : Nat → Option Fp.Op
  | 0x51 => some .sqrt | 0x58 => some .add | 0x59 => some .mul | 0x5c => some .sub
  | 0x5d => some .minimum | 0x5e => some .div | 0x5f => some .maximum
  | _ => none

/-- The low digit of a multiply-add's opcode: whether the product is negated, what happens to the
addend, and whether it is scalar. -/
def fmaOp : Nat → Option (Bool × Fp.Addend × Bool)
  | 0x6 => some (false, .evenMinus, false) | 0x7 => some (false, .oddMinus, false)
  | 0x8 => some (false, .plus, false) | 0x9 => some (false, .plus, true)
  | 0xa => some (false, .minus, false) | 0xb => some (false, .minus, true)
  | 0xc => some (true, .plus, false) | 0xd => some (true, .plus, true)
  | 0xe => some (true, .minus, false) | 0xf => some (true, .minus, true)
  | _ => none

/-- Floating-point arithmetic, comparisons and conversions, or `none` for another opcode. -/
def float (v : VecContext) (map op : Nat) (name : String) : Dec (Option Insn) := do
  let packed (insn : VecInsn) : Dec (Option Insn) := return some (.vector v.form insn)
  -- a scalar instruction ignores VEX.L
  let scalar (insn : VecInsn) : Dec (Option Insn) :=
    return some (.vector { v.form with bytes := 16 } insn)
  let twoOperands : Dec Unit := if v.vex ∧ !v.sourceUnused then undefined else pure ()
  let first (m : ModRM) : VecReg := if v.vex then vecReg v.source else vecReg m.reg
  let f := if v.pp % 2 = 0 then Fp.single else Fp.double
  let isScalar := v.pp ≥ 2
  let arithmetic (op : Fp.Op) (f : Fp.Format) (isScalar : Bool) (m : ModRM) : Dec (Option Insn) :=
    let insn := VecInsn.float op f isScalar (vecReg m.reg) (first m) (vecRm m)
    if isScalar then scalar insn else packed insn
  if map = 1 then
    if let some operation := floatOp op then
      if op = 0x51 ∧ !isScalar then twoOperands
      return ← arithmetic operation f isScalar (← v.modrm)
  if map = 2 ∧ v.pp = 1 ∧ v.vex ∧ (op >>> 4 = 9 ∨ op >>> 4 = 0xa ∨ op >>> 4 = 0xb) then
    if let some (negateProduct, addend, isScalar) := fmaOp (op &&& 15) then
      let order := if op >>> 4 = 9 then Fp.FmaOrder.o132 else if op >>> 4 = 0xa then .o213 else .o231
      return ← arithmetic (.fma order negateProduct addend)
        (if v.wide then Fp.double else Fp.single) isScalar (← v.modrm)
  let int32 := Fp.Element.integer true 32
  let toVector (source target : Fp.Element) (rounding : Option Fp.Rounding := none) :
      Dec (Option Insn) := do
    twoOperands
    let m ← v.modrm
    packed (.convert source target rounding (.reg (vecReg m.reg)) (vecRm m))
  match map, v.pp, op with
  | 1, _, 0xc2 =>
    let m ← v.modrm
    let code := (← byte) % (if v.vex then 32 else 8)
    arithmetic (.compare code) f isScalar m
  | 1, 1, 0xd0 | 1, 3, 0xd0 =>
    arithmetic .addSub (if v.pp = 1 then Fp.double else Fp.single) false (← v.modrm)
  | 1, 1, 0x7c | 1, 3, 0x7c | 1, 1, 0x7d | 1, 3, 0x7d =>
    let m ← v.modrm
    packed (.floatHorizontal (op = 0x7d) (if v.pp = 1 then Fp.double else Fp.single) (vecReg m.reg)
      (first m) (vecRm m))
  | 1, 0, 0x2e | 1, 1, 0x2e | 1, 0, 0x2f | 1, 1, 0x2f =>
    twoOperands
    let m ← v.modrm
    scalar (.floatFlags (op = 0x2f) f (vecReg m.reg) (vecRm m))
  | 1, 0, 0x5a => toVector (.float Fp.single) (.float Fp.double)
  | 1, 1, 0x5a => toVector (.float Fp.double) (.float Fp.single)
  | 1, _, 0x5a =>
    let m ← v.modrm
    scalar (.convertScalar f (if v.pp = 2 then Fp.double else Fp.single) (vecReg m.reg) (first m)
      (vecRm m))
  | 1, 0, 0x5b => toVector int32 (.float Fp.single)
  | 1, 1, 0x5b => toVector (.float Fp.single) int32
  | 1, 2, 0x5b => toVector (.float Fp.single) int32 (some .towardZero)
  | 1, 1, 0xe6 => toVector (.float Fp.double) int32 (some .towardZero)
  | 1, 2, 0xe6 => toVector int32 (.float Fp.double)
  | 1, 3, 0xe6 => toVector (.float Fp.double) int32
  | 1, 2, 0x2a | 1, 3, 0x2a =>
    let m ← v.modrm
    scalar (.fromInteger f v.generalWidth (vecReg m.reg) (first m) (generalRm m))
  | 1, 2, 0x2c | 1, 3, 0x2c | 1, 2, 0x2d | 1, 3, 0x2d =>
    twoOperands
    let m ← v.modrm
    scalar (.toInteger f v.generalWidth (if op = 0x2c then some .towardZero else none) (reg4 m.reg)
      (vecRm m))
  | 2, 1, 0x13 =>
    if !v.vex then unmodelled name
    if v.wide then undefined
    toVector (.float Fp.half) (.float Fp.single)
  | 3, 1, 0x1d =>
    if !v.vex then unmodelled name
    if v.wide then undefined
    twoOperands
    let m ← v.modrm
    let imm ← byte
    packed (.convert (.float Fp.single) (.float Fp.half)
      (if imm.testBit 2 then none else some (.ofCode imm)) (vecRm m) (.reg (vecReg m.reg)))
  | 3, 1, 0x08 | 3, 1, 0x09 | 3, 1, 0x0a | 3, 1, 0x0b =>
    let isScalar := op ≥ 0x0a
    if !isScalar then twoOperands
    let m ← v.modrm
    arithmetic (.round (← byte)) (if op % 2 = 0 then Fp.single else Fp.double) isScalar m
  | 3, 1, 0x40 | 3, 1, 0x41 =>
    if op = 0x41 ∧ v.long then undefined
    let m ← v.modrm
    packed (.dotProduct (if op = 0x40 then Fp.single else Fp.double) (← byte) (vecReg m.reg)
      (first m) (vecRm m))
  | _, _, _ => return none

/-- The vector instructions of maps 0F (1), 0F38 (2) and 0F3A (3), legacy and VEX. The mandatory
prefix of a legacy one is not checked against #UD: another prefix is another instruction, or not
modelled. -/
def vector (v : VecContext) (map op : Nat) : Dec Insn := do
  let name := if v.vex then s!"vex {map} {hex2 op}"
    else s!"opcode 0f{["", "", "38", "3a"][map]!}{hex2 op}"
  -- movss and movsd ignore VEX.L
  let form := if map = 1 ∧ (op = 0x10 ∨ op = 0x11) ∧ v.pp ≥ 2 then { v.form with bytes := 16 } else v.form
  let done (insn : VecInsn) : Dec Insn := return .vector form insn
  -- VEX.vvvv has to be all ones where it names nothing
  let twoOperands : Dec Unit := if v.vex ∧ !v.sourceUnused then undefined else pure ()
  let only128 : Dec Unit := if v.long then undefined else pure ()
  let only256 : Dec Unit := if v.long then pure () else undefined
  let wideIs (w : Bool) : Dec Unit := if v.wide = w then pure () else undefined
  let first (m : ModRM) : VecReg := if v.vex then vecReg v.source else vecReg m.reg
  let isMem (m : ModRM) : Bool := m.rm matches .inr _
  let vecMemOnly (m : ModRM) : Dec MemOperand :=
    match m.rm with | .inr mem => return mem | .inl _ => undefined
  let regOnly (m : ModRM) : Dec Nat := match m.rm with | .inl n => return n | .inr _ => undefined
  let bytes := v.form.bytes
  if let some lanes := laneOp map v.pp op then
    let m ← v.modrm
    return ← done (.lanes lanes (vecReg m.reg) (first m) (vecRm m))
  if let some lanes := unaryLaneOp map v.pp op then
    twoOperands
    if op = 0x41 then only128
    let m ← v.modrm
    return ← done (.lanes lanes (vecReg m.reg) (vecReg m.reg) (vecRm m))
  if map = 1 ∧ v.pp = 1 then
    if let some (kind, n) := shiftByVector op then
      let m ← v.modrm
      return ← done (.shift kind n (vecReg m.reg) (first m) (vecRm m))
  if map = 2 ∧ v.pp = 1 ∧ (op >>> 4 = 2 ∨ op >>> 4 = 3) then
    if let some (narrow, broad) := extension (op &&& 15) then
      twoOperands
      let m ← v.modrm
      return ← done (.extend (op >>> 4 = 2) narrow broad (vecReg m.reg) (vecRm m))
  if let some decoded ← float v map op name then return decoded
  match map, v.pp, op with
  -- movups, movupd, movaps, movapd, movdqa and movdqu
  | 1, 0, 0x10 | 1, 1, 0x10 | 1, 0, 0x28 | 1, 1, 0x28 | 1, 1, 0x6f | 1, 2, 0x6f =>
    twoOperands
    let m ← v.modrm
    done (.load bytes (op = 0x28 ∨ op = 0x6f ∧ v.pp = 1) (vecReg m.reg) (vecRm m))
  | 1, 0, 0x11 | 1, 1, 0x11 | 1, 0, 0x29 | 1, 1, 0x29 | 1, 1, 0x7f | 1, 2, 0x7f =>
    twoOperands
    let m ← v.modrm
    done (.store bytes (op = 0x29 ∨ op = 0x7f ∧ v.pp = 1) 0 (vecRm m) (vecReg m.reg))
  -- movntps, movntpd, movntdq; movntdqa, lddqu
  | 1, 0, 0x2b | 1, 1, 0x2b | 1, 1, 0xe7 =>
    twoOperands
    let m ← v.modrm
    done (.store bytes true 0 (.mem (← vecMemOnly m)) (vecReg m.reg))
  | 2, 1, 0x2a | 1, 3, 0xf0 =>
    twoOperands
    let m ← v.modrm
    done (.load bytes (op = 0x2a) (vecReg m.reg) (.mem (← vecMemOnly m)))
  -- movss and movsd: a load clears the rest of the lane, a move between registers keeps it
  | 1, 2, 0x10 | 1, 3, 0x10 | 1, 2, 0x11 | 1, 3, 0x11 =>
    let m ← v.modrm
    let n := if v.pp = 2 then 32 else 64
    match m.rm, op with
    | .inr mem, 0x10 => twoOperands; done (.load (n / 8) false (vecReg m.reg) (.mem mem))
    | .inr mem, _ => twoOperands; done (.store (n / 8) false 0 (.mem mem) (vecReg m.reg))
    | .inl rm, 0x10 => done (.insert n 0 0 (vecReg m.reg) (first m) (.reg (vecReg rm)))
    | .inl rm, _ =>
      let a := if v.vex then vecReg v.source else vecReg rm
      done (.insert n 0 0 (vecReg rm) a (.reg (vecReg m.reg)))
  -- movlps, movhps, movlpd, movhpd; between registers movhlps and movlhps
  | 1, 0, 0x12 | 1, 1, 0x12 | 1, 0, 0x16 | 1, 1, 0x16 =>
    only128
    let m ← v.modrm
    if v.pp = 1 ∧ !isMem m then undefined
    let high := op = 0x16
    done (.insert 64 (if high then 1 else 0) (if high ∨ isMem m then 0 else 1)
      (vecReg m.reg) (first m) (vecRm m))
  | 1, 0, 0x13 | 1, 1, 0x13 | 1, 0, 0x17 | 1, 1, 0x17 =>
    only128
    twoOperands
    let m ← v.modrm
    done (.store 8 false (if op = 0x17 then 1 else 0) (.mem (← vecMemOnly m)) (vecReg m.reg))
  | 1, 3, 0x12 =>
    -- movddup reads only 8 bytes for a 16-byte vector
    twoOperands
    let m ← v.modrm
    if v.long then done (.lanes .duplicateEvenDoubles (vecReg m.reg) (vecReg m.reg) (vecRm m))
    else done (.broadcast 64 (vecReg m.reg) (vecRm m))
  | 1, 0, 0x50 | 1, 1, 0x50 | 1, 1, 0xd7 =>
    twoOperands
    let m ← v.modrm
    let n := if op = 0xd7 then 8 else if v.pp = 0 then 32 else 64
    done (.signs n (reg4 m.reg) (vecReg (← regOnly m)))
  -- movd and movq
  | 1, 1, 0x6e =>
    twoOperands
    only128
    let m ← v.modrm
    done (.fromGeneral v.generalWidth (vecReg m.reg) (generalRm m))
  | 1, 1, 0x7e =>
    twoOperands
    only128
    let m ← v.modrm
    done (.toGeneral v.generalWidth 0 (generalRm m) (vecReg m.reg))
  | 1, 2, 0x7e =>
    twoOperands
    only128
    let m ← v.modrm
    done (.load 8 false (vecReg m.reg) (vecRm m))
  | 1, 1, 0xd6 =>
    twoOperands
    only128
    let m ← v.modrm
    done (.store 8 false 0 (vecRm m) (vecReg m.reg))
  | 1, 1, 0x70 | 1, 2, 0x70 | 1, 3, 0x70 =>
    twoOperands
    let m ← v.modrm
    let imm ← byte
    let kind := if v.pp = 1 then Vec.Op.shuffleDwords imm
      else if v.pp = 2 then .shuffleHighWords imm else .shuffleLowWords imm
    done (.lanes kind (vecReg m.reg) (vecReg m.reg) (vecRm m))
  | 1, 1, 0x71 | 1, 1, 0x72 | 1, 1, 0x73 =>
    let m ← v.modrm
    let rm := vecReg (← regOnly m)
    let imm ← byte
    let some kind := shiftGroup op m.digit imm | undefined
    done (.lanes kind (if v.vex then vecReg v.source else rm) rm (.reg rm))
  | 1, 0, 0x77 =>
    if !v.vex then unmodelled "emms"
    twoOperands
    done (.zero v.long)
  | 1, 0, 0xc6 | 1, 1, 0xc6 =>
    let m ← v.modrm
    let imm ← byte
    done (.lanes (if v.pp = 0 then .selectSingles imm else .selectDoubles imm)
      (vecReg m.reg) (first m) (vecRm m))
  | 1, 1, 0xc4 =>
    only128
    let m ← v.modrm
    done (.insertGeneral .b16 ((← byte) &&& 7) (vecReg m.reg) (first m) (generalRm m))
  | 1, 1, 0xc5 =>
    only128
    twoOperands
    let m ← v.modrm
    let rm := vecReg (← regOnly m)
    done (.toGeneral .b16 ((← byte) &&& 7) (.reg (reg4 m.reg)) rm)
  | 2, 1, 0x10 | 2, 1, 0x14 | 2, 1, 0x15 =>
    if v.vex then unmodelled name
    let m ← v.modrm
    let n := if op = 0x10 then 8 else if op = 0x14 then 32 else 64
    done (.blendBySign n (vecReg m.reg) (vecReg m.reg) (vecRm m) (vecReg 0))
  | 2, 1, 0x17 | 2, 1, 0x0e | 2, 1, 0x0f =>
    if !v.vex ∧ op ≠ 0x17 then undefined
    twoOperands
    if op ≠ 0x17 then wideIs false
    let m ← v.modrm
    done (.test (if op = 0x17 then none else if op = 0x0e then some 32 else some 64)
      (vecReg m.reg) (vecRm m))
  | 3, 1, 0x0c | 3, 1, 0x0d | 3, 1, 0x0e | 3, 1, 0x0f =>
    let m ← v.modrm
    let imm ← byte
    let kind : Vec.Op := match op with
      | 0x0c => .blend 32 imm | 0x0d => .blend 64 imm | 0x0e => .blend 16 imm
      | _ => .alignRight imm
    done (.lanes kind (vecReg m.reg) (first m) (vecRm m))
  | 3, 1, 0x42 =>
    let m ← v.modrm
    done (.lanes (.slidingDifferences (← byte)) (vecReg m.reg) (first m) (vecRm m))
  | 3, 1, 0x14 | 3, 1, 0x15 | 3, 1, 0x16 | 3, 1, 0x17 =>
    only128
    twoOperands
    let m ← v.modrm
    let w := match op with
      | 0x14 => Width.b8 | 0x15 => .b16 | 0x16 => v.generalWidth | _ => .b32
    done (.toGeneral w ((← byte) % (16 / w.bytes)) (generalRm m) (vecReg m.reg))
  | 3, 1, 0x20 | 3, 1, 0x22 =>
    only128
    let m ← v.modrm
    let w := if op = 0x20 then Width.b8 else v.generalWidth
    done (.insertGeneral w ((← byte) % (16 / w.bytes)) (vecReg m.reg) (first m) (generalRm m))
  | 3, 1, 0x21 =>
    only128
    let m ← v.modrm
    done (.insertSingle (← byte) (vecReg m.reg) (first m) (vecRm m))
  | _, _, _ => if v.vex then vexOnly name done twoOperands only256 wideIs else unmodelled name
where
  /-- What has no legacy encoding: AVX2's and AVX's own. -/
  vexOnly (name : String) (done : VecInsn → Dec Insn) (twoOperands only256 : Dec Unit)
      (wideIs : Bool → Dec Unit) : Dec Insn := do
    let source := vecReg v.source
    let memory (m : ModRM) : Dec MemOperand :=
      match m.rm with | .inr mem => return mem | .inl _ => undefined
    match map, v.pp, op with
    | 2, 1, 0x0c | 2, 1, 0x0d =>
      wideIs false
      let m ← v.modrm
      let kind := if op = 0x0c then Vec.Op.permuteSingles else .permuteDoubles
      done (.lanes kind (vecReg m.reg) source (vecRm m))
    | 2, 1, 0x16 | 2, 1, 0x36 =>
      only256
      wideIs false
      let m ← v.modrm
      done (.permuteDwords (vecReg m.reg) source (vecRm m))
    | 2, 1, 0x18 | 2, 1, 0x58 | 2, 1, 0x19 | 2, 1, 0x59 | 2, 1, 0x1a | 2, 1, 0x5a | 2, 1, 0x78
    | 2, 1, 0x79 =>
      twoOperands
      wideIs false
      let n := match op with
        | 0x18 | 0x58 => 32 | 0x19 | 0x59 => 64 | 0x78 => 8 | 0x79 => 16 | _ => 128
      if op = 0x19 ∨ n = 128 then only256
      let m ← v.modrm
      if n = 128 then discard (memory m)
      done (.broadcast n (vecReg m.reg) (vecRm m))
    | 2, 1, 0x45 | 2, 1, 0x46 | 2, 1, 0x47 =>
      if op = 0x46 then wideIs false
      let m ← v.modrm
      let kind := if op = 0x45 then Vec.ShiftKind.logical else if op = 0x46 then .arithmetic else .left
      done (.lanes (.shiftEach kind (if v.wide then 64 else 32)) (vecReg m.reg) source (vecRm m))
    | 2, 1, 0x2c | 2, 1, 0x2d | 2, 1, 0x8c =>
      if op ≠ 0x8c then wideIs false
      let m ← v.modrm
      let n := if op = 0x2d ∨ v.wide then 64 else 32
      done (.maskedLoad n (vecReg m.reg) source (← memory m))
    | 2, 1, 0x2e | 2, 1, 0x2f | 2, 1, 0x8e =>
      if op ≠ 0x8e then wideIs false
      let m ← v.modrm
      let n := if op = 0x2f ∨ v.wide then 64 else 32
      done (.maskedStore n (← memory m) source (vecReg m.reg))
    | 3, 1, 0x00 | 3, 1, 0x01 =>
      only256
      wideIs true
      twoOperands
      let m ← v.modrm
      done (.permuteQwords (← byte) (vecReg m.reg) (vecRm m))
    | 3, 1, 0x02 =>
      wideIs false
      let m ← v.modrm
      done (.lanes (.blend 32 (← byte)) (vecReg m.reg) source (vecRm m))
    | 3, 1, 0x04 =>
      wideIs false
      twoOperands
      let m ← v.modrm
      done (.lanes (.shuffleDwords (← byte)) (vecReg m.reg) (vecReg m.reg) (vecRm m))
    | 3, 1, 0x05 =>
      wideIs false
      twoOperands
      let m ← v.modrm
      done (.lanes (.shuffleQwords (← byte)) (vecReg m.reg) (vecReg m.reg) (vecRm m))
    | 3, 1, 0x06 | 3, 1, 0x46 =>
      only256
      wideIs false
      let m ← v.modrm
      done (.permuteLanes (← byte) (vecReg m.reg) source (vecRm m))
    | 3, 1, 0x18 | 3, 1, 0x38 =>
      only256
      wideIs false
      let m ← v.modrm
      done (.insert 128 ((← byte) &&& 1) 0 (vecReg m.reg) source (vecRm m))
    | 3, 1, 0x19 | 3, 1, 0x39 =>
      only256
      wideIs false
      twoOperands
      let m ← v.modrm
      done (.store 16 false ((← byte) &&& 1) (vecRm m) (vecReg m.reg))
    | 3, 1, 0x4a | 3, 1, 0x4b | 3, 1, 0x4c =>
      wideIs false
      let m ← v.modrm
      let selector := (← byte) >>> 4 &&& (if v.c.mode = .long64 then 15 else 7)
      let n := if op = 0x4a then 32 else if op = 0x4b then 64 else 8
      done (.blendBySign n (vecReg m.reg) source (vecRm m) (vecReg selector))
    | _, _, _ => unmodelled name

def legacyVector (c : Context) (map op : Nat) : Dec Insn :=
  let pp := match c.p.rep, c.p.operandSize with
    | .rep, _ => 2 | .repne, _ => 3 | .none, true => 1 | .none, false => 0
  vector { c, pp, wide := c.p.wide
           extension := (c.p.rexBit 2, c.p.rexBit 1, c.p.rexBit 0) } map op

/-- The 0F map. -/
def twoByte (c : Context) (op : Nat) : Dec Insn := do
  let w := c.operandWidth
  let scan (kind : ScanOp) : Dec Insn := do
    let m ← c.modrm
    return .scan kind w (reg4 m.reg) (c.rm w m)
  if 0x40 ≤ op ∧ op < 0x50 then
    let m ← c.modrm
    return .cmov (.ofCode (op &&& 15)) w (reg4 m.reg) (c.rm w m)
  else if 0x80 ≤ op ∧ op < 0x90 then
    let w ← c.branchWidth
    return .jcc (.ofCode (op &&& 15)) w (← c.branchOffset w)
  else if 0x90 ≤ op ∧ op < 0xa0 then
    let m ← c.modrm
    return .setcc (.ofCode (op &&& 15)) (c.rm .b8 m)
  else if 0xc8 ≤ op ∧ op < 0xd0 then return .bswap w (reg4 (c.opcodeReg op))
  else match op with
  | 0x0b => return .ud2
  -- prefetches, the reserved NOPs, endbr, and rdssp without a shadow stack
  | 0x0d | 0x18 | 0x19 | 0x1a | 0x1b | 0x1c | 0x1d | 0x1e | 0x1f => let _ ← c.modrm; return .nop
  | 0xa3 => let m ← c.modrm; return .bit .bt w (c.rm w m) (c.reg w m)
  | 0xab => let m ← c.modrm; return .bit .bts w (c.rm w m) (c.reg w m)
  | 0xb3 => let m ← c.modrm; return .bit .btr w (c.rm w m) (c.reg w m)
  | 0xbb => let m ← c.modrm; return .bit .btc w (c.rm w m) (c.reg w m)
  | 0xba =>
    let m ← c.modrm
    let op ← match m.digit with
      | 4 => pure BitOp.bt | 5 => pure .bts | 6 => pure .btr | 7 => pure .btc
      | _ => undefined
    return .bit op w (c.rm w m) (.imm (← signed 1))
  | 0xa4 | 0xac =>
    let m ← c.modrm
    return .doubleShift (op = 0xa4) w (c.rm w m) (c.reg w m) (.imm (← signed 1))
  | 0xa5 | 0xad =>
    let m ← c.modrm
    return .doubleShift (op = 0xa5) w (c.rm w m) (c.reg w m) (.reg .rcx)
  | 0xaf => let m ← c.modrm; return .imul w (reg4 m.reg) (c.reg w m) (c.rm w m)
  | 0xb0 | 0xb1 =>
    let w := c.width op
    let m ← c.modrm
    return .cmpxchg w (c.rm w m) (c.reg w m)
  | 0xc0 | 0xc1 =>
    let w := c.width op
    let m ← c.modrm
    return .xadd w (c.rm w m) (c.reg w m)
  | 0xb6 | 0xb7 | 0xbe | 0xbf =>
    let from' := if op &&& 1 = 0 then Width.b8 else .b16
    let m ← c.modrm
    return .extend (op ≥ 0xbe) w from' (c.reg w m) (c.rm from' m)
  | 0xb8 => if c.p.rep = .rep then scan .popcnt else unmodelled "opcode 0fb8"
  | 0xbc => scan (if c.p.rep = .rep then .tzcnt else .bsf)
  | 0xbd => scan (if c.p.rep = .rep then .lzcnt else .bsr)
  | 0xc3 =>
    -- movnti: only between memory and a general register, without a mandatory prefix
    if c.p.rep ≠ .none ∨ c.p.operandSize then undefined
    let m ← c.modrm
    return .mov w (.mem (← memOnly (c.rm w m))) (c.reg w m)
  | _ => legacyVector c 1 op

/-- The general-register instructions of the 0F38 map. -/
def map38 (c : Context) (op : Nat) : Dec Insn := do
  match op with
  | 0xf0 | 0xf1 =>
    match c.p.rep with
    | .repne =>
      let source := if op = 0xf0 then Width.b8 else c.operandWidth
      let m ← c.modrm
      return .crc32 source (reg4 m.reg) (c.rm source m)
    | .rep => unmodelled "f3 0f38f0"
    | .none =>
      let w := c.operandWidth
      let m ← c.modrm
      let mem ← memOnly (c.rm w m)
      return if op = 0xf0 then .movbe w (c.reg w m) (.mem mem) else .movbe w (.mem mem) (c.reg w m)
  | 0xf6 =>
    let w := if c.p.wide then Width.b64 else .b32
    match c.p.rep, c.p.operandSize with
    | .rep, _ => let m ← c.modrm; return .addCarryOnly true w (reg4 m.reg) (c.rm w m)
    | .none, true => let m ← c.modrm; return .addCarryOnly false w (reg4 m.reg) (c.rm w m)
    | _, _ => unmodelled "opcode 0f38f6"
  | _ => legacyVector c 2 op

/-- The VEX-encoded general-register instructions. `three` tells C4 from C5. -/
def vex (mode : CodeMode) (p : Prefixes) (three : Bool) (first : Nat) : Dec Insn := do
  if p.lock ∨ p.operandSize ∨ p.rep ≠ .none ∨ p.rex.isSome then undefined
  let long := mode = .long64
  let second ← if three then byte else pure (first &&& 0x7f)
  let map := if three then first &&& 31 else 1
  let op ← byte
  let inverted (value bit : Nat) : Nat := if long then 1 - (value >>> bit &&& 1) else 0
  let (r, x, b) := (inverted first 7, if three then inverted first 6 else 0,
                    if three then inverted first 5 else 0)
  let vvvv := (15 - (second >>> 3 &&& 15)) &&& (if long then 15 else 7)
  let length := second >>> 2 &&& 1
  let pp := second &&& 3
  -- W is ignored outside 64-bit code
  let w := if long ∧ second >>> 7 = 1 then Width.b64 else .b32
  let name := s!"vex {map} {hex2 op}"
  let known := (map = 2 ∧ (op = 0xf2 ∨ op = 0xf3 ∨ op = 0xf5 ∨ op = 0xf6 ∨ op = 0xf7))
    ∨ (map = 3 ∧ op = 0xf0)
  if !known then
    if map = 0 ∨ map > 3 then unmodelled name
    return ← vector { c := { mode, p }, pp, vex := true, long := length = 1
                      wide := three ∧ second >>> 7 = 1, source := vvvv
                      sourceUnused := second >>> 3 &&& 15 = 15, extension := (r, x, b) } map op
  if length = 1 then undefined
  let m ← modrm mode p r x b
  let c : Context := { mode, p }
  let rm := c.rm w m
  let v := Operand.reg (reg4 vvvv)
  let dst := reg4 m.reg
  let vUnused := second >>> 3 &&& 15 = 15
  match map, op, pp with
  | 2, 0xf2, 0 => return .bmi .andn w dst v rm
  | 2, 0xf3, 0 => match m.digit with
    | 1 => return .bmi .blsr w (reg4 vvvv) rm rm
    | 2 => return .bmi .blsmsk w (reg4 vvvv) rm rm
    | 3 => return .bmi .blsi w (reg4 vvvv) rm rm
    | _ => undefined
  | 2, 0xf5, 0 => return .bmi .bzhi w dst rm v
  | 2, 0xf5, 2 => return .bmi .pext w dst v rm
  | 2, 0xf5, 3 => return .bmi .pdep w dst v rm
  | 2, 0xf6, 3 => return .mulx w dst (reg4 vvvv) rm
  | 2, 0xf7, 0 => return .bmi .bextr w dst rm v
  | 2, 0xf7, 1 => return .bmi .shlx w dst rm v
  | 2, 0xf7, 2 => return .bmi .sarx w dst rm v
  | 2, 0xf7, 3 => return .bmi .shrx w dst rm v
  | 3, 0xf0, 3 =>
    if !vUnused then undefined
    return .rorx w dst rm (← byte)
  | _, _, _ => undefined

/-- lock is #UD but on a read-modify-write of memory. -/
def lockable : Insn → Bool
  | .alu op _ dst _ => op ≠ .cmp ∧ dst.isMem
  | .unary _ _ dst => dst.isMem
  | .xchg _ a b => a.isMem ∨ b.isMem
  | .xadd _ dst _ | .cmpxchg _ dst _ => dst.isMem
  | .bit op _ dst _ => op ≠ .bt ∧ dst.isMem
  | _ => false

def insn (mode : CodeMode) : Dec Insn := do
  let (p, op) ← prefixes mode 15 {}
  let c : Context := { mode, p }
  let decoded ← match op with
    | 0x0f =>
      match ← byte with
      | 0x38 => map38 c (← byte)
      | 0x3a => legacyVector c 3 (← byte)
      | op => twoByte c op
    | 0xc4 | 0xc5 =>
      let first ← byte
      -- in 32-bit code les and lds, unless the next byte is a register-form ModRM
      if mode = .compat32 ∧ first < 0xc0 then unmodelled "les or lds"
      vex mode p (op = 0xc4) first
    | _ => oneByte c op
  if p.lock ∧ !lockable decoded then undefined
  return decoded

end Decode

/-- The instruction at the start of `bytes` and its length. -/
def decode (mode : CodeMode) (bytes : List UInt8) : Except DecodeStop (Insn × Nat) := do
  let (insn, rest) ← (Decode.insn mode).run bytes
  return (insn, bytes.length - rest.length)

end X86
