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
    | _ => if long then undefined else unmodelled "segment push, pop or BCD"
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
  | _ => unmodelled s!"opcode 0f{hex2 op}"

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
  | _ => unmodelled s!"opcode 0f38{hex2 op}"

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
  if !known then unmodelled name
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
      | 0x3a => let op ← byte; unmodelled s!"opcode 0f3a{hex2 op}"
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
