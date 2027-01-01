import X86.Insn

/-!
Bytes to an instruction, for 64-bit code and 32- and 16-bit code in protected mode. SDM vol. 2 chapter 2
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

def Prefixes.addressWidth (p : Prefixes) (mode : CodeMode) : Width :=
  match mode, p.addressSize with
  | .long64, false => .b64
  | .long64, true | .compat32, false | .compat16, true => .b32
  | .compat32, true | .compat16, false => .b16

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
  /-- Whether a SIB byte followed. -/
  sib : Bool := false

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

/-- ModRM, SIB and displacement, with the extensions of the three register numbers. `rmHigh` is
bit 4 of a register in rm, and `unit` what an EVEX instruction's 8-bit displacement counts in. -/
def modrm (mode : CodeMode) (p : Prefixes) (r x b : Nat) (rmHigh : Nat := 0) (unit : Nat := 1) :
    Dec ModRM := do
  let m ← byte
  let mod := m >>> 6
  let digit := m >>> 3 &&& 7
  let low := m &&& 7
  let reg := digit + 8 * r
  if mod = 3 then return { digit, reg, rm := .inl (low + 8 * b + 16 * rmHigh) }
  let addressWidth := p.addressWidth mode
  let operand (base index : Option Reg) (scale : Nat) (displacement : BitVec 64)
      (ripRelative : Bool := false) : ModRM :=
    { digit, reg, rm := .inr { base, index, scale, displacement, ripRelative, addressWidth
                               segment := p.segment } }
  let byteDisplacement : Dec (BitVec 64) := return (← signed 1) * BitVec.ofNat 64 unit
  if addressWidth = .b16 then
    if mod = 0 ∧ low = 6 then return operand none none 0 (← signed 2)
    let displacement ← if mod = 1 then byteDisplacement else if mod = 2 then signed 2 else pure 0
    let (base, index) := address16 low
    return operand base index 0 displacement
  let short := if mod = 1 then byteDisplacement else if mod = 2 then signed 4 else pure 0
  if low = 4 then
    let sib ← byte
    let indexNumber := (sib >>> 3 &&& 7) + 8 * x
    let index := if indexNumber = 4 then none else some (reg4 indexNumber)
    if sib &&& 7 = 5 ∧ mod = 0 then
      return { operand none index (sib >>> 6) (← signed 4) with sib := true }
    return { operand (some (reg4 ((sib &&& 7) + 8 * b))) index (sib >>> 6) (← short) with
             sib := true }
  if low = 5 ∧ mod = 0 then
    return operand none none 0 (← signed 4) (ripRelative := mode = .long64)
  return operand (some (reg4 (low + 8 * b))) none 0 (← short)

/-- What the prefixes make of the default sizes, for a legacy opcode. -/
structure Context where
  mode : CodeMode
  p : Prefixes

namespace Context

/-- Whether operands are words: 66 chooses what is not the default of the code segment. -/
def word (c : Context) : Bool := c.p.operandSize != (c.mode = .compat16 : Bool)

/-- The width of an operand that is not a byte: REX.W wins over 66. -/
def operandWidth (c : Context) : Width :=
  if c.p.wide then .b64 else if c.word then .b16 else .b32

/-- For push, pop, near branches and the rest of what defaults to 64 bits in 64-bit code. -/
def stackWidth (c : Context) : Width :=
  if c.word ∧ !c.p.wide then .b16 else if c.mode = .long64 then .b64 else .b32

def addressWidth (c : Context) : Width := c.p.addressWidth c.mode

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

/-- The segment registers by their encodings. -/
def segments : List Segment := [.es, .cs, .ss, .ds, .fs, .gs]

/-- lds and the others. -/
def farPointer (c : Context) (segment : Segment) : Dec Insn := do
  let w := c.operandWidth
  let m ← c.modrm
  let mem ← memOnly (c.rm w m)
  if w = .b64 then unmodelled "a far pointer of 80 bits"
  return .segment (.loadPointer w segment (reg4 m.reg) mem)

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
  | d =>
    if op = 0xfe then undefined
    let mem ← memOnly (c.rm w m)
    -- Intel's processors have an offset of 64 bits here and AMD's do not
    if w = .b64 then unmodelled "a far pointer of 80 bits"
    return .segment (.farIndirect (d = 3) w mem)

def stringRepeat (c : Context) : Repeat :=
  match c.p.rep with
  | .none => .none
  | .rep => .whileEqual
  | .repne => .whileNotEqual

/-- Opcodes d8 to df. -/
def x87 (c : Context) (op : Nat) : Dec Insn := do
  let modrmByte := match ← get with | b :: _ => b.toNat | [] => 0
  let m ← c.modrm
  let done (insn : X87Insn) : Dec Insn :=
    return .x87 (BitVec.ofNat 11 ((op &&& 7) <<< 8 + modrmByte)) insn
  let words := if c.word ∧ !c.p.wide then Width.b16 else .b32
  /- /0 to /7 but for the comparisons: add, mul, sub, subr, div, divr. The opcodes whose destination
  is not ST(0) have the last four the other way round. -/
  let arithmetic (digit : Nat) (dst : Fin 8) (src : X87Operand) (pop swapped : Bool) : Dec Insn :=
    let op : Extended.ArithmeticOp := match digit with
      | 0 => .add | 1 => .mul | 4 | 5 => .sub | _ => .div
    done (.arithmetic op (digit ≥ 4 && (digit % 2 = 1) != swapped) dst src pop)
  match m.rm with
  | .inr mem =>
    let source : X87Operand := match op with
      | 0xd8 | 0xd9 => .float Fp.single mem
      | 0xdc | 0xdd => .float Fp.double mem
      | 0xda | 0xdb => .integer .b32 mem
      | _ => .integer .b16 mem
    match op, m.digit with
    | 0xd8, 2 | 0xda, 2 | 0xdc, 2 | 0xde, 2 => done (.compare false source 0)
    | 0xd8, 3 | 0xda, 3 | 0xdc, 3 | 0xde, 3 => done (.compare false source 1)
    | 0xd8, d | 0xda, d | 0xdc, d | 0xde, d => arithmetic d 0 source false false
    | 0xd9, 0 | 0xdb, 0 | 0xdd, 0 | 0xdf, 0 => done (.load source)
    | 0xd9, 2 => done (.storeFloat Fp.single mem false)
    | 0xd9, 3 => done (.storeFloat Fp.single mem true)
    | 0xd9, 4 => done (.loadEnvironment words mem)
    | 0xd9, 5 => done (.loadControl mem)
    | 0xd9, 6 => done (.storeEnvironment words mem)
    | 0xd9, 7 => done (.storeControl mem)
    | 0xdb, 1 => done (.storeInteger .b32 true mem true)
    | 0xdb, 2 => done (.storeInteger .b32 false mem false)
    | 0xdb, 3 => done (.storeInteger .b32 false mem true)
    | 0xdb, 5 => done (.loadExtended mem)
    | 0xdb, 7 => done (.storeExtended mem)
    | 0xdd, 1 => done (.storeInteger .b64 true mem true)
    | 0xdd, 2 => done (.storeFloat Fp.double mem false)
    | 0xdd, 3 => done (.storeFloat Fp.double mem true)
    | 0xdd, 4 => done (.restore words mem)
    | 0xdd, 6 => done (.save words mem)
    | 0xdd, 7 => done (.storeStatus (.mem mem))
    | 0xdf, 1 => done (.storeInteger .b16 true mem true)
    | 0xdf, 2 => done (.storeInteger .b16 false mem false)
    | 0xdf, 3 => done (.storeInteger .b16 false mem true)
    | 0xdf, 4 => done (.loadDecimal mem)
    | 0xdf, 5 => done (.load (.integer .b64 mem))
    | 0xdf, 6 => done (.storeDecimal mem)
    | 0xdf, 7 => done (.storeInteger .b64 false mem true)
    | _, _ => undefined
  | .inl _ =>
    let i : Fin 8 := Fin.ofNat 8 modrmByte
    let st := X87Operand.st i
    -- dc /2 and /3, de /2, dd and df /1, and df /2 and /3 are aliases that no manual lists
    match op, m.digit with
    | 0xd8, 2 | 0xdc, 2 => done (.compare false st 0)
    | 0xd8, 3 | 0xdc, 3 | 0xde, 2 => done (.compare false st 1)
    | 0xd8, d => arithmetic d 0 st false false
    | 0xdc, d => arithmetic d i (.st 0) false true
    | 0xde, 3 => if i = 1 then done (.compare false st 2) else undefined
    | 0xde, d => arithmetic d i (.st 0) true true
    | 0xd9, 0 => done (.load st)
    | 0xd9, 1 | 0xdd, 1 | 0xdf, 1 => done (.exchange i)
    | 0xd9, 2 => if i = 0 then done .nop else undefined
    | 0xd9, 3 => done (.moveRegister i)
    | 0xd9, _ =>
      match modrmByte with
      | 0xe0 => done .changeSign
      | 0xe1 => done .absolute
      | 0xe4 => done (.compare false .zero 0)
      | 0xe5 => done .examine
      | 0xe8 | 0xe9 | 0xea | 0xeb | 0xec | 0xed | 0xee => done (.loadConstant i.val)
      | 0xf0 => done (.approximate .f2xm1)
      | 0xf1 => done (.approximate .yl2x)
      | 0xf2 => done (.approximate .tan)
      | 0xf3 => done (.approximate .atan)
      | 0xf4 => done .extract
      | 0xf5 => done (.remainder true)
      | 0xf6 => done (.moveTop false)
      | 0xf7 => done (.moveTop true)
      | 0xf8 => done (.remainder false)
      | 0xf9 => done (.approximate .yl2xp1)
      | 0xfa => done .sqrt
      | 0xfb => done (.approximate .sincos)
      | 0xfc => done .roundToIntegral
      | 0xfd => done .scale
      | 0xfe => done (.approximate .sin)
      | 0xff => done (.approximate .cos)
      | _ => undefined
    | 0xda, 5 => if i = 1 then done (.compare true st 2) else undefined
    | 0xda, d | 0xdb, d =>
      if d < 4 then
        let holds := match d with | 0 => Condition.b | 1 => .e | 2 => .be | _ => .p
        let fails := match d with | 0 => Condition.ae | 1 => .ne | 2 => .a | _ => .np
        done (.conditionalMove (if op = 0xda then holds else fails) i)
      else if op = 0xda then undefined
      else match modrmByte with
        | 0xe0 | 0xe1 | 0xe4 => done .obsolete
        | 0xe2 => done .clearExceptions
        | 0xe3 => done .initialize
        | _ => match d with
          | 5 => done (.compareFlags true i false)
          | 6 => done (.compareFlags false i false)
          | _ => undefined
    | 0xdd, 0 => done (.free i false)
    | 0xdd, 2 => done (.storeRegister i false)
    | 0xdd, 3 | 0xdf, 2 | 0xdf, 3 => done (.storeRegister i true)
    | 0xdd, 4 => done (.compare true st 0)
    | 0xdd, 5 => done (.compare true st 1)
    | 0xdf, 0 => done (.free i true)
    | 0xdf, 4 => if i = 0 then done (.storeStatus (.reg .rax)) else undefined
    | 0xdf, 5 => done (.compareFlags true i true)
    | 0xdf, 6 => done (.compareFlags false i true)
    | _, _ => undefined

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
      | 0x06 | 0x0e | 0x16 | 0x1e => return .segment (.push c.stackWidth (segments[op >>> 3]!))
      | 0x07 | 0x17 | 0x1f => return .segment (.pop c.stackWidth (segments[op >>> 3]!))
      | 0x27 => return .bcd .daa
      | 0x2f => return .bcd .das
      | 0x37 => return .bcd .aaa
      | 0x3f => return .bcd .aas
      | _ => unmodelled s!"opcode {hex2 op}"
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
  else if 0xd8 ≤ op ∧ op < 0xe0 then x87 c op
  else match op with
  | 0x60 => if long then undefined else return .pushAll c.stackWidth
  | 0x61 => if long then undefined else return .popAll c.stackWidth
  | 0x9a | 0xea =>
    if long then undefined
    let w := c.operandWidth
    let offset := BitVec.ofNat 64 (← little w.bytes)
    return .segment (.farBranch (op = 0x9a) w (BitVec.ofNat 16 (← little 2)) offset)
  | 0xca => return .segment (.farReturn c.operandWidth (BitVec.ofNat 64 (← little 2)))
  | 0xcb => return .segment (.farReturn c.operandWidth 0)
  | 0xce => if long then undefined else return .into
  | 0xcf => return .segment (.interruptReturn c.operandWidth)
  | 0x8c | 0x8e =>
    let m ← c.modrm
    let some segment := segments[m.digit]? | undefined
    if op = 0x8c then return .segment (.store c.operandWidth (c.rm c.operandWidth m) segment)
    if segment = .cs then undefined
    return .segment (.load segment (c.rm .b16 m))
  | 0x63 =>
    let m ← c.modrm
    if !long then return .segment (.adjustPrivilege (c.rm .b16 m) (c.reg .b16 m))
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
  | 0x9b => return .x87 0 .wait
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
    return .enter c.stackWidth (BitVec.ofNat 64 size) ((← byte) &&& 31)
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

/-- vpgather and vpscatter have a vector for an index, and nothing else in rm. -/
def vsib (v : VecContext) (rmHigh unit indexHigh : Nat) : Dec (ModRM × MemOperand × VecReg) := do
  let m ← Decode.modrm v.c.mode v.c.p v.extension.1 v.extension.2.1 v.extension.2.2 rmHigh unit
  match m.rm with
  | .inl _ => undefined
  | .inr mem =>
    if !m.sib then undefined
    -- the number that names no general register does name a vector one
    let index := match mem.index with | some r => r.val | none => 4
    return (m, { mem with index := none }, vecReg (index + 16 * indexHigh))

/-- [rdi], where maskmovq and maskmovdqu write. -/
def stringDestination (c : Context) : MemOperand :=
  { base := some .rdi, index := none, scale := 0, displacement := 0, ripRelative := false
    addressWidth := c.addressWidth, segment := c.p.segment }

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
    scalar (.fromInteger f true v.generalWidth (vecReg m.reg) (first m) (generalRm m))
  | 1, 2, 0x2c | 1, 3, 0x2c | 1, 2, 0x2d | 1, 3, 0x2d =>
    twoOperands
    let m ← v.modrm
    scalar (.toInteger f true v.generalWidth (if op = 0x2c then some .towardZero else none) (reg4 m.reg)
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
    arithmetic (.round ((← byte) % 16)) (if op % 2 = 0 then Fp.single else Fp.double) isScalar m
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
  | 3, 1, 0x60 | 3, 1, 0x61 | 3, 1, 0x62 | 3, 1, 0x63 =>
    only128
    twoOperands
    let m ← v.modrm
    done (.compareStrings (op % 2 = 0) (if op < 0x62 then some v.generalWidth else none) (← byte)
      (vecReg m.reg) (vecRm m))
  | 3, 0, 0xcc =>
    if v.vex then undefined
    let m ← v.modrm
    done (.lanes (.sha1Rounds (← byte)) (vecReg m.reg) (vecReg m.reg) (vecRm m))
  | 2, 0, 0xc8 | 2, 0, 0xc9 | 2, 0, 0xca | 2, 0, 0xcc | 2, 0, 0xcd =>
    if v.vex then undefined
    let m ← v.modrm
    let kind : Vec.Op := match op with
      | 0xc8 => .sha1NextE | 0xc9 => .sha1Message1 | 0xca => .sha1Message2
      | 0xcc => .sha256Message1 | _ => .sha256Message2
    done (.lanes kind (vecReg m.reg) (vecReg m.reg) (vecRm m))
  | 2, 0, 0xcb =>
    if v.vex then undefined
    let m ← v.modrm
    done (.sha256Rounds (vecReg m.reg) (vecRm m))
  | 1, 0, 0xae =>
    let m ← v.modrm
    match m.rm, m.digit with
    | .inr mem, 2 | .inr mem, 3 =>
      twoOperands
      only128
      done (if m.digit = 2 then .loadMxcsr (.mem mem) else .storeMxcsr (.mem mem))
    -- lfence, mfence and sfence, which one processor cannot see
    | .inl _, 5 | .inl _, 6 | .inl _, 7 => if v.vex then undefined else return .nop
    | .inr mem, 0 => if v.vex then undefined else return .state (.fxsave v.wide mem)
    | .inr mem, 1 => if v.vex then undefined else return .state (.fxrstor v.wide mem)
    | .inr mem, 4 => if v.vex then undefined else return .state (.xsave v.wide mem)
    | .inr mem, 5 => if v.vex then undefined else return .state (.xrstor v.wide mem)
    | .inr mem, 6 => if v.vex then undefined else return .state (.xsaveopt v.wide mem)
    | .inr mem, 7 => if v.vex then undefined else return .state (.flushLine mem)
    | _, _ => unmodelled name
  | 1, 2, 0xae =>
    let m ← v.modrm
    match m.rm, m.digit with
    | .inl r, d =>
      if v.vex then unmodelled name
      if d > 3 then unmodelled name
      if v.c.mode ≠ .long64 then undefined
      let segment := if d % 2 = 0 then Segment.fs else .gs
      let w := v.generalWidth
      return .segment (if d < 2 then .readBase w segment (reg4 r) else .writeBase w segment (reg4 r))
    | _, _ => unmodelled name
  | 1, 1, 0xae =>
    let m ← v.modrm
    match m.rm, m.digit with
    | .inr mem, 6 | .inr mem, 7 => if v.vex then undefined else return .state (.flushLine mem)
    | _, _ => unmodelled name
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
  | 2, 1, 0xdc | 2, 1, 0xdd | 2, 1, 0xde | 2, 1, 0xdf =>
    let m ← v.modrm
    done (.lanes (.aesRound (op ≥ 0xde) (op % 2 = 1)) (vecReg m.reg) (first m) (vecRm m))
  | 2, 1, 0xdb =>
    only128
    twoOperands
    let m ← v.modrm
    done (.lanes .aesInverseMix (vecReg m.reg) (vecReg m.reg) (vecRm m))
  | 3, 1, 0xdf =>
    only128
    twoOperands
    let m ← v.modrm
    done (.lanes (.aesKey (← byte)) (vecReg m.reg) (vecReg m.reg) (vecRm m))
  | 3, 1, 0x44 =>
    let m ← v.modrm
    done (.lanes (.carryless (← byte)) (vecReg m.reg) (first m) (vecRm m))
  | 2, 1, 0xcf =>
    if v.vex then wideIs false
    let m ← v.modrm
    done (.lanes .fieldMultiply (vecReg m.reg) (first m) (vecRm m))
  | 3, 1, 0xce | 3, 1, 0xcf =>
    if v.vex then wideIs true
    let m ← v.modrm
    done (.lanes (.fieldAffine (op = 0xcf) (← byte)) (vecReg m.reg) (first m) (vecRm m))
  | 1, 1, 0xf7 =>
    only128
    twoOperands
    let m ← v.modrm
    let rm := vecReg (← regOnly m)
    done (.maskedStore 8 (stringDestination v.c) rm (vecReg m.reg))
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
      done (.permuteElements 32 (vecReg m.reg) source (vecRm m))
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
    | 2, 1, 0x90 | 2, 1, 0x91 | 2, 1, 0x92 | 2, 1, 0x93 =>
      let (m, mem, index) ← vsib v 0 1 0
      let dst := vecReg m.reg
      if dst = index ∨ dst = source ∨ index = source then undefined
      done (.gather (if v.wide then 64 else 32) (if op % 2 = 0 then 32 else 64) false dst source mem
        index)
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

/-- The MMX instructions, or `none` for another opcode. Most are an SSE2 one without its prefix. -/
def mmx (c : Context) (pp map op : Nat) : Dec (Option Insn) := do
  let mmReg (n : Nat) : MmReg := Fin.ofNat 8 n
  let rm (m : ModRM) : MmOperand :=
    match m.rm with | .inl r => .reg (mmReg r) | .inr mem => .mem mem
  let done (insn : MmxInsn) : Dec (Option Insn) := return some (.mmx insn)
  let f := if pp = 0 then Fp.single else Fp.double
  match map, pp, op with
  | 1, 0, 0x2a | 1, 1, 0x2a =>
    let m ← c.modrm
    return ← done (.convertFrom f (vecReg m.reg) (rm m))
  | 1, 0, 0x2c | 1, 1, 0x2c | 1, 0, 0x2d | 1, 1, 0x2d =>
    let m ← c.modrm
    return ← done (.convertTo f (op = 0x2c) (mmReg m.reg) (vecRm m))
  | 1, 3, 0xd6 | 1, 2, 0xd6 =>
    let m ← c.modrm
    let .inl r := m.rm | undefined
    return ← done (if pp = 3 then .fromVector (mmReg m.reg) (vecReg r)
      else .toVector (vecReg m.reg) (mmReg r))
  | _, _, _ => pure ()
  if pp ≠ 0 then return none
  if map = 1 ∧ op = 0x77 then return ← done .empty
  if map = 1 ∧ op ≥ 0x60 ∧ op ≠ 0x6c ∧ op ≠ 0x6d ∨ map = 2 then
    if let some kind := laneOp map 1 op then
      if map = 2 ∧ op ≥ 0x20 then return none
      let m ← c.modrm
      let count := if kind matches .interleaveLow _ then 4 else 8
      return ← done (.op kind count (mmReg m.reg) (rm m))
    if let some kind := unaryLaneOp map 1 op then
      if op = 0x41 then return none
      let m ← c.modrm
      return ← done (.op kind 8 (mmReg m.reg) (rm m))
  if map = 1 then
    if let some (kind, n) := shiftByVector op then
      let m ← c.modrm
      return ← done (.shift kind n (mmReg m.reg) (rm m))
  let w := if c.p.wide then Width.b64 else .b32
  match map, op with
  | 1, 0x6e => let m ← c.modrm; done (.fromGeneral w (mmReg m.reg) (c.rm w m))
  | 1, 0x7e => let m ← c.modrm; done (.toGeneral w (c.rm w m) (mmReg m.reg))
  | 1, 0x6f => let m ← c.modrm; done (.move (.reg (mmReg m.reg)) (rm m))
  | 1, 0x7f => let m ← c.modrm; done (.move (rm m) (.reg (mmReg m.reg)))
  | 1, 0xe7 =>
    let m ← c.modrm
    done (.move (.mem (← memOnly (c.rm w m))) (.reg (mmReg m.reg)))
  | 1, 0x70 =>
    let m ← c.modrm
    done (.op (.shuffleLowWords (← byte)) 8 (mmReg m.reg) (rm m))
  | 1, 0x71 | 1, 0x72 | 1, 0x73 =>
    let m ← c.modrm
    let .reg r := rm m | undefined
    let imm ← byte
    let some kind := shiftGroup op m.digit imm | undefined
    if kind matches .shiftBytes .. then undefined
    done (.op kind 8 r (.reg r))
  | 1, 0xc4 =>
    let m ← c.modrm
    done (.insertWord ((← byte) % 4) (mmReg m.reg) (generalRm m))
  | 1, 0xc5 =>
    let m ← c.modrm
    let .reg r := rm m | undefined
    done (.extractWord ((← byte) % 4) (reg4 m.reg) r)
  | 1, 0xd7 =>
    let m ← c.modrm
    let .reg r := rm m | undefined
    done (.signs (reg4 m.reg) r)
  | 1, 0xf7 =>
    let m ← c.modrm
    let .reg r := rm m | undefined
    done (.maskedStore (stringDestination c) (mmReg m.reg) r)
  | 3, 0x0f =>
    let m ← c.modrm
    done (.op (.alignRight (← byte)) 8 (mmReg m.reg) (rm m))
  | _, _ => return none

def legacyVector (c : Context) (map op : Nat) : Dec Insn := do
  let pp := match c.p.rep, c.p.operandSize with
    | .rep, _ => 2 | .repne, _ => 3 | .none, true => 1 | .none, false => 0
  if let some decoded ← mmx c pp map op then return decoded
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
  | 0x00 =>
    let m ← c.modrm
    if m.digit = 4 ∨ m.digit = 5 then return .segment (.verify (m.digit = 5) (c.rm .b16 m))
    unmodelled "opcode 0f00"
  | 0x02 => let m ← c.modrm; return .segment (.accessRights w (reg4 m.reg) (c.rm .b16 m))
  | 0x03 => let m ← c.modrm; return .segment (.limitOf w (reg4 m.reg) (c.rm .b16 m))
  | 0xa0 => return .segment (.push c.stackWidth .fs)
  | 0xa1 => return .segment (.pop c.stackWidth .fs)
  | 0xa8 => return .segment (.push c.stackWidth .gs)
  | 0xa9 => return .segment (.pop c.stackWidth .gs)
  | 0xb2 => farPointer c .ss
  | 0xb4 => farPointer c .fs
  | 0xb5 => farPointer c .gs
  -- prefetches, the reserved NOPs, endbr, and rdssp without a shadow stack
  | 0x0d | 0x18 | 0x19 | 0x1a | 0x1b | 0x1c | 0x1d | 0x1e | 0x1f => let _ ← c.modrm; return .nop
  | 0x01 =>
    if c.p.operandSize ∨ c.p.rep ≠ .none then unmodelled "opcode 0f01"
    let b ← byte
    if b = 0xd0 then return .state .xgetbv
    unmodelled "opcode 0f01"
  | 0xc7 =>
    if c.p.operandSize ∨ c.p.rep ≠ .none then unmodelled "opcode 0fc7"
    let m ← c.modrm
    match m.digit, m.rm with
    | 1, .inr mem => return .cmpxchgPair (if c.p.wide then .b64 else .b32) mem
    | 4, .inr mem => return .state (.xsavec c.p.wide mem)
    | _, _ => unmodelled "opcode 0fc7"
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
    let w := if c.p.wide then Width.b64 else .b32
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

/-! ### EVEX -/

/-- What an EVEX prefix has that a VEX one does not. -/
structure EvexBits where
  zeroing : Bool
  /-- EVEX.b: broadcast with a memory operand, rounding or sae with a register. -/
  b : Bool
  /-- L'L: the vector length, or the rounding mode. -/
  length : Nat
  mask : Nat
  /-- EVEX.X, which is bit 4 of a register in ModRM.rm. -/
  rmHigh : Nat
  /-- EVEX.vvvv without V', which a gather uses for its index. -/
  vvvv : Nat

/-- The memory operand of an instruction, which is also what an 8-bit displacement counts in (SDM
vol. 2, 2.7.5). -/
inductive Tuple where
  /-- A vector, or one element of `n` bits broadcast. -/
  | full (n : Nat)
  | half (n : Nat)
  /-- `1 / k` of a vector, never broadcast. -/
  | part (k : Nat)
  | bytes (count : Nat)

/-- What EVEX.b means with a register operand. -/
inductive Embedded where
  | nothing | sae | rounding
deriving DecidableEq

/-- An operand size and W that go together: elements of 32 bits have W 0 and those of 64 W 1, and
narrower ones ignore it. -/
def elementTuple (n : Nat) : Tuple := if n ≥ 32 then .full n else .part 1

/-- Bits of the elements a lane operation is masked by, its memory operand, and whether elements
that are left out are not read. `none` for what EVEX does not have, or has in another form. -/
def evexLane : Vec.Op → Option (Nat × Tuple × Bool)
  | .interleaveLow n | .interleaveHigh n => some (n, elementTuple n, false)
  | .pack _ n => some (n / 2, elementTuple n, false)
  | .add n | .sub n | .min _ n | .max _ n | .mulLow n | .abs n | .addSaturated _ n
  | .subSaturated _ n | .average n | .shiftEach _ n | .rotateEach _ n | .popcount n
  | .leadingZeros n => some (n, elementTuple n, true)
  | .mulHigh _ | .mulRound => some (16, .part 1, true)
  | .mulWide _ => some (64, .full 64, true)
  | .maddWords => some (32, .part 1, false)
  | .maddBytes => some (16, .part 1, false)
  | .shuffleBytes => some (8, .part 1, false)
  | .permuteSingles => some (32, .full 32, false)
  | .permuteDoubles => some (64, .full 64, false)
  | _ => none

/-- The operations that EVEX has with one encoding for elements of 32 and, with W, 64 bits. -/
def evexByW (n : Nat) : (map pp op : Nat) → Option Vec.Op
  | 1, 1, 0xdb => some .and
  | 1, 1, 0xdf => some .andn
  | 1, 1, 0xeb => some .or
  | 1, 1, 0xef => some .xor
  | 2, 1, 0x39 => some (.min true n)
  | 2, 1, 0x3b => some (.min false n)
  | 2, 1, 0x3d => some (.max true n)
  | 2, 1, 0x3f => some (.max false n)
  | 2, 1, 0x40 => some (.mulLow n)
  | 2, 1, 0x14 => some (.rotateEach false n)
  | 2, 1, 0x15 => some (.rotateEach true n)
  | 2, 1, 0x45 => some (.shiftEach .logical n)
  | 2, 1, 0x46 => some (.shiftEach .arithmetic n)
  | 2, 1, 0x47 => some (.shiftEach .left n)
  | _, _, _ => none

/-- The lane operations only EVEX has with a fixed element. -/
def evexOnlyLane (wide : Bool) : (map pp op : Nat) → Option Vec.Op
  | 2, 1, 0x0c => if wide then none else some .permuteSingles
  | 2, 1, 0x0d => if wide then some .permuteDoubles else none
  | 2, 1, 0x10 => if wide then some (.shiftEach .logical 16) else none
  | 2, 1, 0x11 => if wide then some (.shiftEach .arithmetic 16) else none
  | 2, 1, 0x12 => if wide then some (.shiftEach .left 16) else none
  | _, _, _ => none

def evexUnaryLane (wide : Bool) : (map pp op : Nat) → Option Vec.Op
  | 2, 1, 0x1c => some (.abs 8)
  | 2, 1, 0x1d => some (.abs 16)
  | 2, 1, 0x1e => if wide then none else some (.abs 32)
  | 2, 1, 0x1f => if wide then some (.abs 64) else none
  | 2, 1, 0x44 => some (.leadingZeros (if wide then 64 else 32))
  | 2, 1, 0x54 => some (.popcount (if wide then 16 else 8))
  | 2, 1, 0x55 => some (.popcount (if wide then 64 else 32))
  | _, _, _ => none

/-- Vector instructions with an EVEX prefix. -/
def evexVector (v : VecContext) (e : EvexBits) (map op : Nat) : Dec Insn := do
  let name := s!"evex {map} {v.pp} {hex2 op}"
  let vectorBytes := 16 <<< e.length
  let n := if v.wide then 64 else 32
  let wideIs (w : Bool) : Dec Unit := if v.wide = w then pure () else undefined
  let twoOperands : Dec Unit := if v.sourceUnused then pure () else undefined
  let noMask : Dec Unit := if e.mask = 0 then pure () else undefined
  let noZeroing : Dec Unit := if e.zeroing then undefined else pure ()
  let only128 : Dec Unit := if e.length = 0 then pure () else undefined
  let over128 : Dec Unit := if e.length = 1 ∨ e.length = 2 then pure () else undefined
  let only512 : Dec Unit := if e.length = 2 then pure () else undefined
  let source := vecReg v.source
  let maskSource : MaskReg := Fin.ofNat 8 e.mask
  -- the operands, once it is known what the memory operand would be
  let operands (element : Nat) (tuple : Tuple) (suppress : Bool := true)
      (embedded : Embedded := .nothing) (scalar : Bool := false) :
      Dec (ModRM × VecOperand × VecForm) := do
    let scale := match tuple with
      | .full n => if e.b then n / 8 else vectorBytes
      | .half n => if e.b then n / 8 else vectorBytes / 2
      | .part k => vectorBytes / k
      | .bytes count => count
    let m ← Decode.modrm v.c.mode v.c.p v.extension.1 v.extension.2.1 v.extension.2.2 e.rmHigh scale
    let form : VecForm :=
      { vex := true, bytes := if scalar then 16 else vectorBytes, mask := maskSource
        zeroing := e.zeroing, element, suppress }
    if e.zeroing ∧ e.mask = 0 then undefined
    match m.rm with
    | .inl r =>
      if e.b then
        if embedded = .nothing then undefined
        return (m, .reg (vecReg r), { form with
          bytes := if scalar then 16 else 64, quiet := true
          rounding := if embedded = .rounding then some (.ofCode e.length) else none })
      if e.length = 3 then undefined
      return (m, .reg (vecReg r), form)
    | .inr mem =>
      if e.length = 3 then undefined
      if e.b then
        match tuple with
        | .full n | .half n => return (m, .broadcast n mem, form)
        | _ => undefined
      return (m, .mem mem, form)
  let memOnly (rm : VecOperand) : Dec MemOperand :=
    match rm with | .mem m => return m | _ => undefined
  let regOnly (rm : VecOperand) : Dec VecReg :=
    match rm with | .reg r => return r | _ => undefined
  let isMem (rm : VecOperand) : Bool := !(rm matches .reg _)
  let general (m : ModRM) : Operand := match m.rm with
    | .inl r => .reg (reg4 r) | .inr mem => .mem mem
  let wOf (n : Nat) : Dec Unit := if n = 32 then wideIs false else if n = 64 then wideIs true else pure ()
  -- operations of lanes
  let lane (kind : Vec.Op) (unary : Bool) : Dec Insn := do
    let some (element, tuple, suppress) := evexLane kind | undefined
    let (m, rm, form) ← operands element tuple suppress
    if unary then twoOperands
    let dst := vecReg m.reg
    return .vector form (.lanes kind dst (if unary then dst else source) rm)
  if map = 2 ∧ v.pp = 1 ∧ (op >>> 2 = 0x24 ∨ op >>> 2 = 0x28) then
    if e.mask = 0 ∨ e.zeroing ∨ e.b ∨ e.length = 3 ∨ e.vvvv ≠ 0 then undefined
    let (m, mem, index) ← vsib v 0 (n / 8) (v.source / 16)
    let form : VecForm := { vex := true, bytes := vectorBytes, mask := maskSource, element := n }
    let indexBits := if op % 2 = 0 then 32 else 64
    let register := vecReg m.reg
    if op ≥ 0xa0 then return .vector form (.scatter n indexBits mem index register)
    if register = index then undefined
    return .vector form (.gather n indexBits true register register mem index)
  if let some kind := evexUnaryLane v.wide map v.pp op then return ← lane kind true
  if let some kind := evexOnlyLane v.wide map v.pp op then return ← lane kind false
  if let some kind := evexByW n map v.pp op then
    if (evexLane kind).isSome then return ← lane kind false
    let (m, rm, form) ← operands n (.full n)
    return .vector form (.lanes kind (vecReg m.reg) source rm)
  if let some kind := laneOp map v.pp op then
    match kind with
    -- the logic operations left are those on floating-point elements
    | .and | .andn | .or | .xor =>
      wideIs (v.pp = 1)
      let (m, rm, form) ← operands n (.full n)
      return .vector form (.lanes kind (vecReg m.reg) source rm)
    | .equal n | .greater n =>
      wOf n
      let (m, rm, form) ← operands n (elementTuple n)
      noZeroing
      let code := if kind matches .equal _ then 0 else 6
      return .vector form (.compareToMask code true n (Fin.ofNat 8 m.digit) source rm)
    | .sumOfDifferences =>
      noMask
      let (m, rm, form) ← operands 8 (.part 1)
      return .vector form (.lanes kind (vecReg m.reg) source rm)
    | .interleaveLow n | .interleaveHigh n | .pack _ n | .add n | .sub n => wOf n; return ← lane kind false
    | .mulWide _ => wideIs true; return ← lane kind false
    | _ => return ← lane kind false
  -- floating point
  let f := if v.pp % 2 = 0 then Fp.single else Fp.double
  let isScalar := v.pp ≥ 2
  let floating (kind : Fp.Op) (f : Fp.Format) (scalar : Bool) (embedded : Embedded)
      (unary : Bool := false) (imm : Option (Nat → Fp.Op) := none) : Dec Insn := do
    wideIs (f = Fp.double)
    if unary ∧ !scalar then twoOperands
    let (m, rm, form) ← operands f.width (if scalar then .bytes (f.width / 8) else .full f.width)
      (embedded := embedded) (scalar := scalar)
    let kind ← match imm with
      | some make => return .vector form (.float (make (← byte)) f scalar (vecReg m.reg) source rm)
      | none => pure kind
    return .vector form (.float kind f scalar (vecReg m.reg) source rm)
  if map = 1 then
    if let some kind := floatOp op then
      return ← floating kind f isScalar
        (if kind = .minimum ∨ kind = .maximum then .sae else .rounding) (unary := op = 0x51)
  let byW := if v.wide then Fp.double else Fp.single
  if map = 2 ∧ v.pp = 1 ∧ (op >>> 4 = 9 ∨ op >>> 4 = 0xa ∨ op >>> 4 = 0xb) then
    if let some (negateProduct, addend, isScalar) := fmaOp (op &&& 15) then
      let order := if op >>> 4 = 9 then Fp.FmaOrder.o132 else if op >>> 4 = 0xa then .o213 else .o231
      return ← floating (.fma order negateProduct addend) byW isScalar .rounding
  let convert (from' to : Fp.Element) (embedded : Embedded) (truncating : Bool := false) :
      Dec Insn := do
    twoOperands
    let tuple : Tuple := if to.bits > from'.bits then .half from'.bits else .full from'.bits
    let (m, rm, form) ← operands to.bits tuple (embedded := embedded)
    return .vector form (.convert from' to (if truncating then some .towardZero else none)
      (.reg (vecReg m.reg)) rm)
  let int32 := Fp.Element.integer true 32
  let int64 := Fp.Element.integer true 64
  let uint32 := Fp.Element.integer false 32
  let uint64 := Fp.Element.integer false 64
  let (float32, float64) := (Fp.Element.float Fp.single, Fp.Element.float Fp.double)
  let floatByW := if v.wide then float64 else float32
  -- loads and stores of whole vectors
  let load (n : Nat) (aligned : Bool) : Dec Insn := do
    twoOperands
    let (m, rm, form) ← operands n (.part 1)
    return .vector form (.load form.bytes aligned (vecReg m.reg) rm)
  let store (n : Nat) (aligned : Bool) : Dec Insn := do
    twoOperands
    let (m, rm, form) ← operands n (.part 1)
    if isMem rm then noZeroing
    return .vector form (.store form.bytes aligned 0 rm (vecReg m.reg))
  match map, v.pp, op with
  | 1, 0, 0x10 | 1, 1, 0x10 | 1, 0, 0x28 | 1, 1, 0x28 => wideIs (v.pp = 1); load n (op = 0x28)
  | 1, 0, 0x11 | 1, 1, 0x11 | 1, 0, 0x29 | 1, 1, 0x29 => wideIs (v.pp = 1); store n (op = 0x29)
  | 1, 1, 0x6f | 1, 2, 0x6f => load n (v.pp = 1)
  | 1, 1, 0x7f | 1, 2, 0x7f => store n (v.pp = 1)
  | 1, 3, 0x6f => load (if v.wide then 16 else 8) false
  | 1, 3, 0x7f => store (if v.wide then 16 else 8) false
  | 1, 2, 0x10 | 1, 3, 0x10 | 1, 2, 0x11 | 1, 3, 0x11 =>
    wideIs (v.pp = 3)
    let (m, rm, form) ← operands n (.bytes (n / 8)) (scalar := true)
    match rm with
    | .reg r => return .vector form <|
      if op = 0x10 then .moveScalar n (vecReg m.reg) source r
      else .moveScalar n r source (vecReg m.reg)
    | _ =>
      twoOperands
      if op = 0x10 then return .vector form (.load (n / 8) false (vecReg m.reg) rm)
      noZeroing
      return .vector form (.store (n / 8) false 0 rm (vecReg m.reg))
  | 1, 2, 0x12 | 1, 2, 0x16 =>
    wideIs false
    twoOperands
    let (m, rm, form) ← operands 32 (.part 1) (suppress := false)
    return .vector form (.lanes (if op = 0x12 then .duplicateEvenSingles else .duplicateOddSingles)
      (vecReg m.reg) source rm)
  | 1, 3, 0x12 =>
    wideIs true
    twoOperands
    let (m, rm, form) ← operands 64 (if e.length = 0 then .bytes 8 else .part 1) (suppress := false)
    return .vector form <| if e.length = 0 then .broadcast 64 (vecReg m.reg) rm
      else .lanes .duplicateEvenDoubles (vecReg m.reg) source rm
  | 1, 0, 0x12 | 1, 1, 0x12 | 1, 0, 0x16 | 1, 1, 0x16 =>
    only128
    noMask
    wideIs (v.pp = 1)
    let (m, rm, form) ← operands 64 (.bytes 8)
    if v.pp = 1 ∧ !isMem rm then undefined
    let high := op = 0x16
    return .vector form (.insert 64 (if high then 1 else 0) (if high ∨ isMem rm then 0 else 1)
      (vecReg m.reg) source rm)
  | 1, 0, 0x13 | 1, 1, 0x13 | 1, 0, 0x17 | 1, 1, 0x17 =>
    only128
    noMask
    twoOperands
    wideIs (v.pp = 1)
    let (m, rm, form) ← operands 64 (.bytes 8)
    return .vector form
      (.store 8 false (if op = 0x17 then 1 else 0) (.mem (← memOnly rm)) (vecReg m.reg))
  | 1, 0, 0x2b | 1, 1, 0x2b | 1, 1, 0xe7 | 2, 1, 0x2a =>
    noMask
    twoOperands
    wideIs (op = 0x2b ∧ v.pp = 1)
    let (m, rm, form) ← operands n (.part 1)
    let mem := VecOperand.mem (← memOnly rm)
    return .vector form <| if op = 0x2a then .load form.bytes true (vecReg m.reg) mem
      else .store form.bytes true 0 mem (vecReg m.reg)
  | 1, 2, 0x2a | 1, 3, 0x2a | 1, 2, 0x7b | 1, 3, 0x7b =>
    noMask
    let w := v.generalWidth
    let (m, _, form) ← operands 32 (.bytes w.bytes) (embedded := .rounding) (scalar := true)
    return .vector form (.fromInteger f (op = 0x2a) w (vecReg m.reg) source (general m))
  | 1, 2, 0x2c | 1, 3, 0x2c | 1, 2, 0x2d | 1, 3, 0x2d | 1, 2, 0x78 | 1, 3, 0x78 | 1, 2, 0x79
  | 1, 3, 0x79 =>
    noMask
    twoOperands
    let truncating := op = 0x2c ∨ op = 0x78
    let (m, rm, form) ← operands 32 (.bytes (f.width / 8)) (scalar := true)
      (embedded := if truncating then .sae else .rounding)
    return .vector form (.toInteger f (op < 0x70) v.generalWidth
      (if truncating then some .towardZero else none) (reg4 m.reg) rm)
  | 1, 0, 0x2e | 1, 1, 0x2e | 1, 0, 0x2f | 1, 1, 0x2f =>
    noMask
    twoOperands
    wideIs (v.pp = 1)
    let (m, rm, form) ← operands 32 (.bytes (f.width / 8)) (embedded := .sae) (scalar := true)
    return .vector form (.floatFlags (op = 0x2f) f (vecReg m.reg) rm)
  | 1, 0, 0x5a => wideIs false; convert float32 float64 .sae
  | 1, 1, 0x5a => wideIs true; convert float64 float32 .rounding
  | 1, 2, 0x5a | 1, 3, 0x5a =>
    wideIs (v.pp = 3)
    let to := if v.pp = 2 then Fp.double else Fp.single
    let (m, rm, form) ← operands f.width (.bytes (f.width / 8)) (scalar := true)
      (embedded := if v.pp = 2 then .sae else .rounding)
    return .vector form (.convertScalar f to (vecReg m.reg) source rm)
  | 1, 0, 0x5b => convert (if v.wide then int64 else int32) float32 .rounding
  | 1, 1, 0x5b => wideIs false; convert float32 int32 .rounding
  | 1, 2, 0x5b => wideIs false; convert float32 int32 .sae true
  | 1, 0, 0x78 => convert floatByW uint32 .sae true
  | 1, 0, 0x79 => convert floatByW uint32 .rounding
  | 1, 1, 0x78 => convert floatByW uint64 .sae true
  | 1, 1, 0x79 => convert floatByW uint64 .rounding
  | 1, 1, 0x7a => convert floatByW int64 .sae true
  | 1, 1, 0x7b => convert floatByW int64 .rounding
  | 1, 2, 0x7a => convert (if v.wide then uint64 else uint32) float64 .rounding
  | 1, 3, 0x7a => convert (if v.wide then uint64 else uint32) float32 .rounding
  | 1, 1, 0xe6 => wideIs true; convert float64 int32 .sae true
  | 1, 2, 0xe6 => convert (if v.wide then int64 else int32) float64 .rounding
  | 1, 3, 0xe6 => wideIs true; convert float64 int32 .rounding
  | 1, _, 0xc2 =>
    wideIs (v.pp % 2 = 1)
    noZeroing
    let (m, rm, form) ← operands n (if isScalar then .bytes (n / 8) else .full n)
      (embedded := .sae) (scalar := isScalar)
    return .vector form
      (.floatToMask ((← byte) % 32) f isScalar (Fin.ofNat 8 m.digit) source rm)
  | 1, 0, 0xc6 | 1, 1, 0xc6 =>
    wideIs (v.pp = 1)
    let (m, rm, form) ← operands n (.full n) (suppress := false)
    let imm ← byte
    return .vector form (.lanes (if v.pp = 0 then .selectSingles imm else .selectDoubles imm)
      (vecReg m.reg) source rm)
  | 1, 1, 0x70 | 1, 2, 0x70 | 1, 3, 0x70 =>
    twoOperands
    if v.pp = 1 then wideIs false
    let element := if v.pp = 1 then 32 else 16
    let (m, rm, form) ← operands element (elementTuple element) (suppress := false)
    let imm ← byte
    let kind := if v.pp = 1 then Vec.Op.shuffleDwords imm
      else if v.pp = 2 then .shuffleHighWords imm else .shuffleLowWords imm
    return .vector form (.lanes kind (vecReg m.reg) source rm)
  | 1, 1, 0x71 | 1, 1, 0x72 | 1, 1, 0x73 =>
    let element := if op = 0x71 then 16 else n
    let (m, rm, form) ← operands element (elementTuple element)
    let imm ← byte
    let kind : Vec.Op ← match op, m.digit with
      | 0x71, 2 | 0x72, 2 | 0x73, 2 => pure (.shiftAll .logical element imm)
      | 0x71, 6 | 0x72, 6 | 0x73, 6 => pure (.shiftAll .left element imm)
      | 0x71, 4 | 0x72, 4 => pure (.shiftAll .arithmetic element imm)
      | 0x72, 0 => pure (.rotateAll false element imm)
      | 0x72, 1 => pure (.rotateAll true element imm)
      | 0x73, 3 | 0x73, 7 => pure (.shiftBytes (m.digit = 7) imm)
      | _, _ => undefined
    if op = 0x72 ∧ (m.digit = 2 ∨ m.digit = 6) then wideIs false
    if kind matches .shiftBytes .. then
      noMask
      if e.b then undefined
      -- without broadcast or mask, all that W could change is the displacement's unit
      return .vector form (.lanes kind source source rm)
    if op = 0x73 then wideIs true
    return .vector form (.lanes kind source source rm)
  | 1, 1, 0xd1 | 1, 1, 0xd2 | 1, 1, 0xd3 | 1, 1, 0xe1 | 1, 1, 0xe2 | 1, 1, 0xf1 | 1, 1, 0xf2
  | 1, 1, 0xf3 =>
    let some (kind, element) := shiftByVector op | undefined
    let element := if op = 0xe2 then n else element
    wOf element
    let (m, rm, form) ← operands element (.bytes 16) (suppress := false)
    return .vector form (.shift kind element (vecReg m.reg) source rm)
  | 1, 1, 0x6e =>
    only128
    noMask
    twoOperands
    let w := v.generalWidth
    let (m, _, form) ← operands 32 (.bytes w.bytes)
    return .vector form (.fromGeneral w (vecReg m.reg) (general m))
  | 1, 1, 0x7e =>
    only128
    noMask
    twoOperands
    let w := v.generalWidth
    let (m, _, form) ← operands 32 (.bytes w.bytes)
    return .vector form (.toGeneral w 0 (general m) (vecReg m.reg))
  | 1, 2, 0x7e =>
    only128
    noMask
    twoOperands
    wideIs true
    let (m, rm, form) ← operands 64 (.bytes 8)
    return .vector form (.load 8 false (vecReg m.reg) rm)
  | 1, 1, 0xd6 =>
    only128
    noMask
    twoOperands
    wideIs true
    let (m, rm, form) ← operands 64 (.bytes 8)
    return .vector form (.store 8 false 0 rm (vecReg m.reg))
  | 1, 1, 0xc4 | 3, 1, 0x20 | 3, 1, 0x22 =>
    only128
    noMask
    let w := if op = 0xc4 then Width.b16 else if op = 0x20 then .b8 else v.generalWidth
    let (m, _, form) ← operands 32 (.bytes w.bytes)
    return .vector form
      (.insertGeneral w ((← byte) % (16 / w.bytes)) (vecReg m.reg) source (general m))
  | 1, 1, 0xc5 =>
    only128
    noMask
    twoOperands
    let (m, rm, form) ← operands 16 (.bytes 2)
    let src ← regOnly rm
    return .vector form (.toGeneral .b16 ((← byte) % 8) (.reg (reg4 m.reg)) src)
  | 3, 1, 0x14 | 3, 1, 0x15 | 3, 1, 0x16 | 3, 1, 0x17 =>
    only128
    noMask
    twoOperands
    let w := match op with
      | 0x14 => Width.b8 | 0x15 => .b16 | 0x16 => v.generalWidth | _ => .b32
    let (m, _, form) ← operands 32 (.bytes w.bytes)
    return .vector form (.toGeneral w ((← byte) % (16 / w.bytes)) (general m) (vecReg m.reg))
  | 3, 1, 0x21 =>
    only128
    noMask
    wideIs false
    let (m, rm, form) ← operands 32 (.bytes 4)
    return .vector form (.insertSingle (← byte) (vecReg m.reg) source rm)
  -- vpmov between widths
  | 2, 1, 0x20 | 2, 1, 0x21 | 2, 1, 0x22 | 2, 1, 0x23 | 2, 1, 0x24 | 2, 1, 0x25
  | 2, 1, 0x30 | 2, 1, 0x31 | 2, 1, 0x32 | 2, 1, 0x33 | 2, 1, 0x34 | 2, 1, 0x35 =>
    twoOperands
    if op % 16 = 5 then wideIs false
    let some (narrow, broad) := extension (op % 16) | undefined
    let (m, rm, form) ← operands broad (.part (broad / narrow))
    return .vector form (.extend (op < 0x30) narrow broad (vecReg m.reg) rm)
  | 2, 2, 0x10 | 2, 2, 0x11 | 2, 2, 0x12 | 2, 2, 0x13 | 2, 2, 0x14 | 2, 2, 0x15
  | 2, 2, 0x20 | 2, 2, 0x21 | 2, 2, 0x22 | 2, 2, 0x23 | 2, 2, 0x24 | 2, 2, 0x25
  | 2, 2, 0x30 | 2, 2, 0x31 | 2, 2, 0x32 | 2, 2, 0x33 | 2, 2, 0x34 | 2, 2, 0x35 =>
    twoOperands
    wideIs false
    let some (narrow, broad) := extension (op % 16) | undefined
    let kind := if op < 0x20 then Vec.Narrowing.unsigned else if op < 0x30 then .signed else .truncate
    let (m, rm, form) ← operands narrow (.part (broad / narrow))
    if isMem rm then noZeroing
    return .vector form (.truncate kind broad narrow rm (vecReg m.reg))
  | 2, 1, 0x13 =>
    wideIs false
    twoOperands
    let (m, rm, form) ← operands 32 (.part 2) (embedded := .sae)
    return .vector form (.convert (.float Fp.half) float32 none (.reg (vecReg m.reg)) rm)
  | 3, 1, 0x1d =>
    wideIs false
    twoOperands
    let (m, rm, form) ← operands 16 (.part 2) (embedded := .sae)
    if isMem rm then noZeroing
    let imm ← byte
    return .vector form (.convert float32 (.float Fp.half)
      (if imm.testBit 2 then none else some (.ofCode imm)) rm (.reg (vecReg m.reg)))
  | 2, 1, 0x16 | 2, 1, 0x36 | 2, 1, 0x8d =>
    if op ≠ 0x8d then over128
    let element := if op = 0x8d then (if v.wide then 16 else 8) else n
    let (m, rm, form) ← operands element (elementTuple element) (suppress := false)
    return .vector form (.permuteElements element (vecReg m.reg) source rm)
  | 2, 1, 0x18 | 2, 1, 0x58 | 2, 1, 0x19 | 2, 1, 0x59 | 2, 1, 0x1a | 2, 1, 0x5a | 2, 1, 0x1b
  | 2, 1, 0x5b | 2, 1, 0x78 | 2, 1, 0x79 =>
    twoOperands
    let (width, element) := match op with
      | 0x18 | 0x58 => (32, 32) | 0x19 | 0x59 => (64, n) | 0x1a | 0x5a => (128, n)
      | 0x1b | 0x5b => (256, n) | 0x78 => (8, 8) | _ => (16, 16)
    if op = 0x18 ∨ op = 0x58 ∨ op = 0x78 ∨ op = 0x79 then wideIs false
    if op = 0x19 ∨ width = 128 then over128
    if width = 256 then only512
    let (m, rm, form) ← operands element (.bytes (width / 8))
    if width ≥ 128 then discard <| memOnly rm
    return .vector form (.broadcast width (vecReg m.reg) rm)
  | 2, 1, 0x7a | 2, 1, 0x7b | 2, 1, 0x7c =>
    twoOperands
    if op ≠ 0x7c then wideIs false
    let w := if op = 0x7a then Width.b8 else if op = 0x7b then .b16 else v.generalWidth
    let (m, rm, form) ← operands w.bits (.part 1)
    discard <| regOnly rm
    return .vector form (.broadcastGeneral w (vecReg m.reg) (reg4 (m.rm.elim id fun _ => 0)))
  | 2, 1, 0x26 | 2, 2, 0x26 | 2, 1, 0x27 | 2, 2, 0x27 =>
    noZeroing
    let element := if op = 0x27 then n else if v.wide then 16 else 8
    let (m, rm, form) ← operands element (elementTuple element)
    return .vector form (.testToMask (v.pp = 2) element (Fin.ofNat 8 m.digit) source rm)
  | 2, 2, 0x28 | 2, 2, 0x38 | 2, 2, 0x29 | 2, 2, 0x39 | 2, 2, 0x2a | 2, 2, 0x3a =>
    noMask
    twoOperands
    let element := if op < 0x30 then (if v.wide then 16 else 8) else n
    let (m, rm, form) ← operands element (.part 1)
    let src ← regOnly rm
    let mask : MaskReg := Fin.ofNat 8 src.val
    match op % 16 with
    | 8 => return .vector form (.expandMask element (vecReg m.reg) mask)
    | 9 => return .vector form (.signsToMask element (Fin.ofNat 8 m.digit) src)
    | _ =>
      wideIs (op = 0x2a)
      return .vector form
        (if op = 0x2a then .broadcastMask 8 64 (vecReg m.reg) mask
         else .broadcastMask 16 32 (vecReg m.reg) mask)
  | 2, 1, 0x2c => floating .scale byW false .rounding
  | 2, 1, 0x2d => floating .scale byW true .rounding
  | 2, 1, 0x42 => floating .exponent byW false .sae (unary := true)
  | 2, 1, 0x43 => floating .exponent byW true .sae
  | 3, 1, 0x08 | 3, 1, 0x09 | 3, 1, 0x0a | 3, 1, 0x0b =>
    floating .add (if op % 2 = 0 then Fp.single else Fp.double) (op ≥ 0x0a) .sae (unary := true)
      (imm := some .round)
  | 3, 1, 0x26 | 3, 1, 0x27 =>
    floating .add byW (op = 0x27) .sae (unary := true) (imm := some .significand)
  | 3, 1, 0x50 | 3, 1, 0x51 => floating .add byW (op = 0x51) .sae (imm := some .range)
  | 3, 1, 0x54 | 3, 1, 0x55 => floating .add byW (op = 0x55) .sae (imm := some .fixUp)
  | 3, 1, 0x56 | 3, 1, 0x57 =>
    floating .add byW (op = 0x57) .sae (unary := true) (imm := some .reduce)
  | 3, 1, 0x66 | 3, 1, 0x67 =>
    noZeroing
    twoOperands
    let isScalar := op = 0x67
    let (m, rm, form) ← operands n (if isScalar then .bytes (n / 8) else .full n) (scalar := isScalar)
    return .vector form (.classify (← byte) byW isScalar (Fin.ofNat 8 m.digit) rm)
  | 2, 1, 0x50 | 2, 1, 0x51 | 2, 1, 0x52 | 2, 1, 0x53 | 2, 1, 0xb4 | 2, 1, 0xb5 =>
    let element := if op ≥ 0xb4 then 64 else 32
    wOf element
    let kind : Vec.Ternary := match op with
      | 0x50 => .dotBytes false | 0x51 => .dotBytes true | 0x52 => .dotWords false
      | 0x53 => .dotWords true | 0xb4 => .multiplyAdd52 false | _ => .multiplyAdd52 true
    let (m, rm, form) ← operands element (.full element)
    return .vector form (.ternary kind (vecReg m.reg) source rm)
  | 2, 1, 0x70 | 2, 1, 0x71 | 2, 1, 0x72 | 2, 1, 0x73 | 3, 1, 0x70 | 3, 1, 0x71 | 3, 1, 0x72
  | 3, 1, 0x73 =>
    let element := if op % 2 = 0 then 16 else n
    if element = 16 then wideIs true
    let (m, rm, form) ← operands element (elementTuple element)
    let left := op < 0x72
    let kind ← if map = 2 then pure (Vec.Ternary.funnelEach left element)
      else pure (.funnelAll left element (← byte))
    return .vector form (.ternary kind (vecReg m.reg) source rm)
  | 3, 1, 0x25 =>
    let (m, rm, form) ← operands n (.full n)
    return .vector form (.ternary (.logic (← byte)) (vecReg m.reg) source rm)
  | 2, 1, 0x64 | 2, 1, 0x65 | 2, 1, 0x66 =>
    let element := if op = 0x66 then (if v.wide then 16 else 8) else n
    let (m, rm, form) ← operands element (elementTuple element)
    return .vector form (.blendByMask element (vecReg m.reg) source rm)
  | 2, 1, 0x62 | 2, 1, 0x88 | 2, 1, 0x89 | 2, 1, 0x63 | 2, 1, 0x8a | 2, 1, 0x8b =>
    twoOperands
    let element := if op < 0x80 then (if v.wide then 16 else 8) else n
    -- an 8-bit displacement counts elements
    if e.b then undefined
    let (m, rm, form) ← operands element (.bytes (element / 8))
    if op = 0x62 ∨ op = 0x88 ∨ op = 0x89 then
      return .vector form (.expand element (vecReg m.reg) rm)
    if isMem rm then noZeroing
    return .vector form (.compress element rm (vecReg m.reg))
  | 2, 1, 0x75 | 2, 1, 0x76 | 2, 1, 0x77 | 2, 1, 0x7d | 2, 1, 0x7e | 2, 1, 0x7f =>
    let element := if op % 8 = 5 then (if v.wide then 16 else 8) else n
    let (m, rm, form) ← operands element (elementTuple element) (suppress := false)
    return .vector form (.permuteTwo element (op < 0x78) (vecReg m.reg) source rm)
  | 2, 1, 0xc4 =>
    twoOperands
    let (m, rm, form) ← operands n (.full n) (suppress := false)
    return .vector form (.conflicts n (vecReg m.reg) rm)
  | 3, 1, 0x00 | 3, 1, 0x01 =>
    over128
    wideIs true
    twoOperands
    let (m, rm, form) ← operands 64 (.full 64) (suppress := false)
    return .vector form (.permuteQwords (← byte) (vecReg m.reg) rm)
  | 3, 1, 0x03 =>
    let (m, rm, form) ← operands n (.full n) (suppress := false)
    return .vector form (.alignElements n (← byte) (vecReg m.reg) source rm)
  | 3, 1, 0x04 | 3, 1, 0x05 =>
    twoOperands
    wideIs (op = 5)
    let (m, rm, form) ← operands n (.full n) (suppress := false)
    let imm ← byte
    return .vector form
      (.lanes (if op = 4 then .shuffleDwords imm else .shuffleQwords imm) (vecReg m.reg) source rm)
  | 3, 1, 0x0f =>
    let (m, rm, form) ← operands 8 (.part 1) (suppress := false)
    return .vector form (.lanes (.alignRight (← byte)) (vecReg m.reg) source rm)
  | 3, 1, 0x18 | 3, 1, 0x38 | 3, 1, 0x1a | 3, 1, 0x3a =>
    let width := if op % 16 = 8 then 128 else 256
    if width = 128 then over128 else only512
    let (m, rm, form) ← operands n (.bytes (width / 8)) (suppress := false)
    return .vector form (.insert width ((← byte) % (8 * form.bytes / width)) 0 (vecReg m.reg) source rm)
  | 3, 1, 0x19 | 3, 1, 0x39 | 3, 1, 0x1b | 3, 1, 0x3b =>
    let width := if op % 16 = 9 then 128 else 256
    if width = 128 then over128 else only512
    twoOperands
    let (m, rm, form) ← operands n (.bytes (width / 8)) (suppress := false)
    if isMem rm then noZeroing
    return .vector form
      (.store (width / 8) false ((← byte) % (8 * form.bytes / width)) rm (vecReg m.reg))
  | 3, 1, 0x1e | 3, 1, 0x1f | 3, 1, 0x3e | 3, 1, 0x3f =>
    noZeroing
    let element := if op < 0x20 then n else if v.wide then 16 else 8
    let (m, rm, form) ← operands element (elementTuple element)
    return .vector form
      (.compareToMask ((← byte) % 8) (op % 2 = 1) element (Fin.ofNat 8 m.digit) source rm)
  | 3, 1, 0x42 =>
    wideIs false
    let (m, rm, form) ← operands 16 (.part 1) (suppress := false)
    return .vector form (.lanes (.shuffledDifferences (← byte)) (vecReg m.reg) source rm)
  | 2, 1, 0x83 =>
    wideIs true
    let (m, rm, form) ← operands 8 (.full 64) (suppress := false)
    return .vector form (.lanes .multishift (vecReg m.reg) source rm)
  | 2, 1, 0x8f =>
    wideIs false
    noZeroing
    let (m, rm, form) ← operands 8 (.part 1)
    return .vector form (.bitsToMask (Fin.ofNat 8 m.digit) source rm)
  | 2, 1, 0xcf =>
    wideIs false
    let (m, rm, form) ← operands 8 (.part 1)
    return .vector form (.lanes .fieldMultiply (vecReg m.reg) source rm)
  | 3, 1, 0xce | 3, 1, 0xcf =>
    wideIs true
    let (m, rm, form) ← operands 8 (.full 64) (suppress := false)
    return .vector form (.lanes (.fieldAffine (op = 0xcf) (← byte)) (vecReg m.reg) source rm)
  | 2, 1, 0xdc | 2, 1, 0xdd | 2, 1, 0xde | 2, 1, 0xdf =>
    noMask
    let (m, rm, form) ← operands 8 (.part 1)
    return .vector form
      (.lanes (.aesRound (op ≥ 0xde) (op % 2 = 1)) (vecReg m.reg) source rm)
  | 3, 1, 0x44 =>
    noMask
    let (m, rm, form) ← operands 8 (.part 1)
    return .vector form (.lanes (.carryless (← byte)) (vecReg m.reg) source rm)
  | 3, 1, 0x23 | 3, 1, 0x43 =>
    over128
    let (m, rm, form) ← operands n (.full n) (suppress := false)
    return .vector form (.shuffleLanes (← byte) (vecReg m.reg) source rm)
  | _, _, _ => unmodelled name

/-- The prefix 62 and what follows. In 32-bit code `first` tells it from bound. -/
def evex (mode : CodeMode) (p : Prefixes) : Dec Insn := do
  let first ← byte
  if mode ≠ .long64 ∧ first < 0xc0 then unmodelled "bound"
  if p.lock ∨ p.operandSize ∨ p.rep ≠ .none ∨ p.rex.isSome then undefined
  let second ← byte
  let third ← byte
  let op ← byte
  let long := mode = .long64
  -- the extensions of register numbers are inverted, and mean nothing outside 64-bit code
  let inverted (value bit : Nat) : Nat := if long then 1 - (value >>> bit &&& 1) else 0
  let map := first &&& 7
  if first &&& 8 ≠ 0 ∨ second &&& 4 = 0 ∨ map = 0 then undefined
  let vvvv := (15 - (second >>> 3 &&& 15)) + 16 * (1 - (third >>> 3 &&& 1))
  let v : VecContext :=
    { c := { mode, p }, pp := second &&& 3, vex := true, wide := second >>> 7 = 1
      source := if long then vvvv else vvvv &&& 7, sourceUnused := vvvv = 0
      extension := (inverted first 7 + 2 * inverted first 4, inverted first 6, inverted first 5) }
  let e : EvexBits :=
    { zeroing := third >>> 7 = 1, b := third.testBit 4, length := third >>> 5 &&& 3
      mask := third &&& 7, rmHigh := inverted first 6, vvvv := vvvv % 16 }
  if map > 3 then unmodelled s!"evex {map} {v.pp} {hex2 op}"
  evexVector v e map op

/-- The VEX instructions on opmasks, or `none` for another opcode. -/
def opmask (v : VecContext) (map op : Nat) : Dec (Option Insn) := do
  let twoOperands : Dec Unit := if v.sourceUnused then pure () else undefined
  let reg (n : Nat) : MaskReg := Fin.ofNat 8 n
  -- B and X have no use for a mask register; R may not be set
  let rmReg (m : ModRM) : Dec MaskReg := match m.rm with | .inl r => return reg r | .inr _ => undefined
  let dst (m : ModRM) : Dec MaskReg := if m.reg > 7 then undefined else return reg m.reg
  let widthOf : Dec Width := match v.pp, v.wide with
    | 0, false => return .b16 | 1, false => return .b8 | 0, true => return .b64 | 1, true => return .b32
    | _, _ => undefined
  if map = 1 then
    match op with
    | 0x41 | 0x42 | 0x45 | 0x46 | 0x47 | 0x4a | 0x4b =>
      let w ← widthOf
      if !v.long ∨ v.source > 7 then undefined
      let m ← v.modrm
      let kind : MaskOp := match op with
        | 0x41 => .and | 0x42 => .andn | 0x45 => .or | 0x46 => .xnor | 0x47 => .xor | 0x4a => .add
        | _ => .unpack
      -- kunpckbw, wd and dq are named after their sources
      let bits ← if op ≠ 0x4b then pure w.bits else match v.pp, v.wide with
        | 1, false => pure 16 | 0, false => pure 32 | 0, true => pure 64 | _, _ => undefined
      return some (.mask (.binary kind bits (← dst m) (reg v.source) (← rmReg m)))
    | 0x44 | 0x98 | 0x99 =>
      let w ← widthOf
      twoOperands
      if v.long then undefined
      let m ← v.modrm
      let (a, b) := (← dst m, ← rmReg m)
      return some (.mask (if op = 0x44 then .not w.bits a b else .test (op = 0x99) w.bits a b))
    | 0x90 | 0x91 =>
      let w ← widthOf
      twoOperands
      if v.long then undefined
      let m ← v.modrm
      let k ← dst m
      match m.rm with
      | .inl r => if op = 0x91 then undefined else return some (.mask (.move w k (reg r)))
      | .inr mem => return some (.mask
        (if op = 0x90 then .fromGeneral w k (.mem mem) else .toGeneral w (.mem mem) k))
    | 0x92 | 0x93 =>
      let w ← match v.pp, v.wide with
        | 0, false => pure Width.b16 | 1, false => pure .b8
        | 3, wide => pure (if wide ∧ v.c.mode = .long64 then .b64 else .b32)
        | _, _ => undefined
      twoOperands
      if v.long then undefined
      let m ← v.modrm
      match m.rm with
      | .inr _ => undefined
      | .inl r =>
        if op = 0x92 then return some (.mask (.fromGeneral w (← dst m) (.reg (reg4 r))))
        return some (.mask (.toGeneral w (.reg (reg4 m.reg)) (reg r)))
    | _ => return none
  if map = 3 ∧ v.pp = 1 ∧ 0x30 ≤ op ∧ op ≤ 0x33 then
    twoOperands
    if v.long then undefined
    let w := match op % 2, v.wide with
      | 0, false => 8 | 0, true => 16 | _, false => 32 | _, true => 64
    let m ← v.modrm
    let (a, b) := (← dst m, ← rmReg m)
    return some (.mask (.shift (op ≥ 0x32) w (← byte) a b))
  return none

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
    let v : VecContext :=
      { c := { mode, p }, pp, vex := true, long := length = 1, wide := three ∧ second >>> 7 = 1
        source := vvvv, sourceUnused := second >>> 3 &&& 15 = 15, extension := (r, x, b) }
    if let some decoded ← opmask v map op then return decoded
    return ← vector v map op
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
  | .cmpxchgPair .. => true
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
      if mode ≠ .long64 ∧ first < 0xc0 then
        set (UInt8.ofNat first :: (← get))
        return ← farPointer c (if op = 0xc4 then .es else .ds)
      vex mode p (op = 0xc4) first
    | 0x62 =>
      if mode ≠ .long64 then
        if let b :: _ ← get then
          if b < 0xc0 then
            let w := c.operandWidth
            let m ← c.modrm
            return .bound w (reg4 m.reg) (← memOnly (c.rm w m))
      evex mode p
    | _ => oneByte c op
  if p.lock ∧ !lockable decoded then undefined
  return decoded

end Decode

/-- The instruction at the start of `bytes` and its length. -/
def decode (mode : CodeMode) (bytes : List UInt8) : Except DecodeStop (Insn × Nat) := do
  let (insn, rest) ← (Decode.insn mode).run bytes
  return (insn, bytes.length - rest.length)

end X86
