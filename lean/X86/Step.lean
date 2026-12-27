import X86.Decode

/-! One instruction: fetch, decode, execute. -/

namespace X86

variable {M : Type} [Memory M]

/-! ### Operands -/

/-- Truncates an address to the address size. -/
def Width.truncate (w : Width) (a : BitVec 64) : BitVec 64 := (a.setWidth w.bits).setWidth 64

/-- The offset a memory operand names, without a segment base. -/
def offsetOf (m : MemOperand) : Exec M Address := do
  let s ← get
  let part (r : Option Reg) : BitVec 64 := match r with
    | some r => s.reg r
    | none => 0
  let base := if m.ripRelative then s.rip else part m.base
  return m.addressWidth.truncate (base + part m.index <<< m.scale + m.displacement)

/-- An operand based on rsp or rbp goes through SS by default. -/
def MemOperand.through (m : MemOperand) (mode : CodeMode) : Through :=
  match m.segment with
  | some .ss => .stack
  | some _ => .data
  | none =>
    if m.base = some .rsp ∨ m.base = some .rbp then .stack
    -- with no base register the default is DS in either mode
    else match mode with | .long64 | .compat32 => .data

/-- The segment's part of an address. The recorder's process has flat segments and a GS base of
zero; its FS base was its thread pointer, which the corpus does not record. -/
def throughSegment (segment : Option Segment) (writes : Bool) : Exec M Unit := do
  match segment, (← get).mode with
  | some .fs, .long64 => notModelled "fs base"
  -- null selectors
  | some .fs, .compat32 | some .gs, .compat32 => raise (.protection 0)
  -- a code segment is not writable
  | some .cs, .compat32 => if writes then raise (.protection 0)
  | _, _ => pure ()

def addressOf (m : MemOperand) (writes : Bool) : Exec M (Through × Address) := do
  let a ← offsetOf m
  throughSegment m.segment writes
  return (m.through (← get).mode, a)

def readOperand (w : Width) : Operand → Exec M (BitVec w.bits)
  | .reg r => getReg w r
  | .high r => return (((← get).reg r) >>> 8).setWidth _
  | .imm v => return v.setWidth _
  | .mem m => do
    let (through, a) ← addressOf m false
    load through w a

def writeRegister (w : Width) (dst : Operand) (value : BitVec w.bits) : Exec M Unit := do
  match dst with
  | .reg r => setReg w r value
  | .high r =>
    let old := (← get).reg r
    setReg .b64 r (old &&& ~~~0xff00#64 ||| (value.setWidth 8).setWidth 64 <<< 8)
  | _ => notModelled "write to an immediate"

def writeOperand (w : Width) (dst : Operand) (value : BitVec w.bits) : Exec M Unit := do
  match dst with
  | .mem m =>
    let (through, a) ← addressOf m true
    store through w a value
  | _ => writeRegister w dst value

/-- Reads an operand that will be written, and gives the write. Memory is checked for the write
first: a read-modify-write that faults reports a write. -/
def modifyOperand (w : Width) (dst : Operand) :
    Exec M (BitVec w.bits × (BitVec w.bits → Exec M Unit)) := do
  match dst with
  | .mem m =>
    let (through, a) ← addressOf m true
    checkAccess through .write a w.bytes
    return (← load through w a, store through w a)
  | _ => return (← readOperand w dst, writeRegister w dst)

/-! ### The stack -/

def stackAddress (a : BitVec 64) : Exec M Address :=
  return match (← get).mode with
    | .long64 => a
    | .compat32 => Width.b32.truncate a

def setRsp (value : BitVec 64) : Exec M Unit := do setReg .b64 .rsp (← stackAddress value)

def pushValue (w : Width) (value : BitVec w.bits) : Exec M Unit := do
  let a ← stackAddress ((← get).reg .rsp - BitVec.ofNat 64 w.bytes)
  store .stack w a value
  setRsp a

def popValue (w : Width) : Exec M (BitVec w.bits) := do
  let a ← stackAddress ((← get).reg .rsp)
  let value ← load .stack w a
  setRsp (a + BitVec.ofNat 64 w.bytes)
  return value

/-! ### Control flow -/

/-- A near branch. A target outside the canonical range is #GP at the branch, as the SDM has it
(AMD's processors fault on fetching from it instead). -/
def branch (w : Width) (target : BitVec 64) : Exec M Unit := do
  let target := w.truncate target
  if !canonical target then raise (.protection 0)
  modify ({ · with rip := target })

def branchBy (w : Width) (offset : BitVec 64) : Exec M Unit := do
  branch w ((← get).rip + offset)

def condition (c : Condition) : Exec M Bool := do
  known (c.holds (← getFlags)) "flags"

/-! ### RFLAGS as a number -/

/-- What pushf stores besides the status flags: bit 1 and IF, which ring 3 cannot change. -/
def fixedFlags : BitVec 64 := 0x202#64

def bitAt (b : Bool) (i : Nat) : BitVec 64 := (BitVec.ofBool b).setWidth 64 <<< i

/-- The low byte, for lahf and pushf; undefined if a flag in it is. -/
def lowFlags (f : Flags) : Exec M (BitVec 64) := do
  return bitAt (← known f.cf "CF") 0 ||| bitAt (← known f.pf "PF") 2 ||| bitAt (← known f.af "AF") 4
    ||| bitAt (← known f.zf "ZF") 6 ||| bitAt (← known f.sf "SF") 7 ||| 2#64

def Flags.setLow (f : Flags) (v : BitVec 64) : Flags :=
  { f with cf := some (v.getLsbD 0), pf := some (v.getLsbD 2), af := some (v.getLsbD 4)
           zf := some (v.getLsbD 6), sf := some (v.getLsbD 7) }

/-- TF, NT, AC and ID: ring 3 may set them, and nothing here models what they do. -/
def unmodelledFlags : BitVec 64 := 0x244100#64

/-! ### Execution -/

def aluCompute (op : AluOp) {n : Nat} (f : Flags) (a b : BitVec n) :
    Exec M (BitVec n × Flags) := do
  match op with
  | .add => return Alu.add f a b false
  | .adc => return Alu.add f a b (← known f.cf "CF")
  | .sub | .cmp => return Alu.sub f a b false
  | .sbb => return Alu.sub f a b (← known f.cf "CF")
  | .and => return Alu.logic f (a &&& b)
  | .or => return Alu.logic f (a ||| b)
  | .xor => return Alu.logic f (a ^^^ b)

def shiftCompute (op : ShiftOp) {n : Nat} (f : Flags) (a : BitVec n) (count : Nat) :
    Exec M (BitVec n × Flags) := do
  match op with
  | .rol => return Alu.rol f a count
  | .ror => return Alu.ror f a count
  | .shl => return Alu.shl f a count
  | .shr => return Alu.shr f a count
  | .sar => return Alu.sar f a count
  | .rcl => if count = 0 then return (a, f) else return Alu.rcl f a (← known f.cf "CF") count
  | .rcr => if count = 0 then return (a, f) else return Alu.rcr f a (← known f.cf "CF") count

/-- The byte or word above the accumulator, and how to write both. -/
def highAccumulator (w : Width) : Operand := if w = .b8 then .high .rax else .reg .rdx

def execWide (op : WideOp) (w : Width) (src : Operand) : Exec M Unit := do
  let b ← readOperand w src
  let low ← getReg w .rax
  let f ← getFlags
  let both (h l : BitVec w.bits) : Exec M Unit := do
    writeRegister w (.reg .rax) l
    writeRegister w (highAccumulator w) h
  match op with
  | .mul => let (h, l, f) := Alu.mul f low b; both h l; setFlags f
  | .imul => let (h, l, f) := Alu.imul f low b; both h l; setFlags f
  | .div | .idiv =>
    let high ← readOperand w (highAccumulator w)
    match if op = .div then Alu.div high low b else Alu.idiv high low b with
    | none => raise .divide
    | some (q, r) => both r q; setFlags (Alu.undefinedFlags f)

/-- bt with a register offset reaches outside a memory operand: a signed bit offset. -/
def execBit (op : BitOp) (w : Width) (dst src : Operand) : Exec M Unit := do
  let offset ← readOperand w src
  let bit := offset.toNat % w.bits
  let dst := match dst, src with
    | .mem m, .reg _ =>
      let unit := (offset.signExtend 64).sshiftRight (Nat.log2 w.bits) <<< Nat.log2 w.bytes
      Operand.mem { m with displacement := m.displacement + unit }
    | _, _ => dst
  let update (a : BitVec w.bits) : BitVec w.bits := match op with
    | .bt => a
    | .bts => a ||| BitVec.twoPow _ bit
    | .btr => a &&& ~~~(BitVec.twoPow _ bit)
    | .btc => a ^^^ BitVec.twoPow _ bit
  let f ← getFlags
  if op = .bt then
    setFlags (Alu.bitFlags f ((← readOperand w dst).getLsbD bit))
  else
    let (a, write) ← modifyOperand w dst
    write (update a)
    setFlags (Alu.bitFlags f (a.getLsbD bit))

def execScan (op : ScanOp) (w : Width) (dst : Reg) (src : Operand) : Exec M Unit := do
  let a ← readOperand w src
  let f ← getFlags
  let result (n : Nat) := setReg w dst (BitVec.ofNat _ n)
  match op with
  | .bsf | .bsr =>
    -- The APM keeps the destination of a zero source; the SDM long called it undefined.
    if a = 0 then unspecified "bit scan of zero"
    result (if op = .bsf then Alu.trailingZeros a else w.bits - 1 - Alu.leadingZeros a)
    setFlags { Alu.undefinedFlags f with zf := some false }
  | .tzcnt =>
    result (Alu.trailingZeros a)
    setFlags (Alu.countFlags f a (BitVec.ofNat _ (Alu.trailingZeros a)))
  | .lzcnt =>
    result (Alu.leadingZeros a)
    setFlags (Alu.countFlags f a (BitVec.ofNat _ (Alu.leadingZeros a)))
  | .popcnt =>
    result (Alu.populationCount a)
    setFlags { f with cf := some false, of := some false, sf := some false, af := some false
                      pf := some false, zf := some (Alu.isZero a) }

def execBmi (op : Bmi) (w : Width) (dst : Reg) (a b : Operand) : Exec M Unit := do
  let x ← readOperand w a
  let y ← readOperand w b
  let f ← getFlags
  let count := y.toNat % w.bits
  match op with
  | .andn => let r := ~~~x &&& y; setReg w dst r; setFlags (Alu.bmiFlags f false r)
  | .blsi => let r := x &&& -x; setReg w dst r; setFlags (Alu.bmiFlags f (x != 0) r)
  | .blsmsk => let r := x ^^^ (x - 1); setReg w dst r; setFlags (Alu.bmiFlags f (x == 0) r)
  | .blsr => let r := x &&& (x - 1); setReg w dst r; setFlags (Alu.bmiFlags f (x == 0) r)
  | .bextr =>
    let start := y.toNat % 256
    let length := y.toNat / 256 % 256
    let r := (x >>> start) &&& (if length < w.bits then BitVec.twoPow _ length - 1 else -1)
    setReg w dst r
    setFlags { Alu.bmiFlags f false r with sf := none }
  | .bzhi =>
    let index := y.toNat % 256
    let r := if index < w.bits then x &&& (BitVec.twoPow _ index - 1) else x
    setReg w dst r
    setFlags (Alu.bmiFlags f (index ≥ w.bits) r)
  | .pdep => setReg w dst (Alu.deposit x y)
  | .pext => setReg w dst (Alu.extract x y)
  | .sarx => setReg w dst (x.sshiftRight count)
  | .shlx => setReg w dst (x <<< count)
  | .shrx => setReg w dst (x >>> count)

/-- One iteration of a string instruction. A repeated one leaves rip on itself until it is done,
which is how an interrupt between iterations sees it. -/
def execString (start : Address) (op : StringOp) (rep : Repeat) (w aw : Width)
    (segment : Option Segment) : Exec M Unit := do
  let s ← get
  let count := (s.reg .rcx).setWidth aw.bits
  if rep ≠ .none ∧ count = 0 then
    -- whether rcx, rsi and rdi then lose their upper halves is up to the processor
    if aw = .b32 ∧ s.mode = .long64 then unspecified "addr32 rep with a zero count"
    return
  let source := aw.truncate (s.reg .rsi)
  let destination := aw.truncate (s.reg .rdi)
  let sourceThrough := if segment = some .ss then Through.stack else .data
  let delta := (if s.flags.df then -(BitVec.ofNat aw.bits w.bytes) else BitVec.ofNat aw.bits w.bytes)
  let step (r : Reg) : Exec M Unit := do setReg aw r ((← getReg aw r) + delta)
  let compare (a b : BitVec w.bits) := setFlags (Alu.sub s.flags a b false).2
  match op with
  | .movs =>
    throughSegment segment false
    let value ← load sourceThrough w source
    store .data w destination value
    step .rsi
    step .rdi
  | .stos => store .data w destination (← getReg w .rax); step .rdi
  | .lods =>
    throughSegment segment false
    setReg w .rax (← load sourceThrough w source)
    step .rsi
  | .cmps =>
    throughSegment segment false
    let a ← load sourceThrough w source
    compare a (← load .data w destination)
    step .rsi
    step .rdi
  | .scas => compare (← getReg w .rax) (← load .data w destination); step .rdi
  if rep ≠ .none then
    let left := count - 1
    setReg aw .rcx left
    let zf := (← getFlags).zf = some true
    let compares := op = .cmps ∨ op = .scas
    let done := left = 0 ∨ (compares ∧ zf ≠ (rep = .whileEqual))
    if !done then
      let before := if compares then some (s.resume.getD s.flags) else none
      modify ({ · with rip := start, resume := before })

def execBcd (op : BcdOp) : Exec M Unit := do
  let f ← getFlags
  let al ← getReg .b8 .rax
  let ax ← getReg .b16 .rax
  -- aam and aad define only the flags of the result
  let binary (value : BitVec 8) : Flags := Alu.withResult { f with cf := none, of := none, af := none } value
  match op with
  | .daa | .das =>
    let (r, f) := Alu.decimalAdjust f (op = .das) al (← known f.cf "CF") (← known f.af "AF")
    setReg .b8 .rax r
    setFlags f
  | .aaa | .aas =>
    let (r, f) := Alu.asciiAdjust f (op = .aas) ax (← known f.af "AF")
    setReg .b16 .rax r
    setFlags f
  | .aam base =>
    if base = 0 then raise .divide
    setReg .b16 .rax ((al / base) ++ (al % base) : BitVec 16)
    setFlags (binary (al % base))
  | .aad base =>
    let r := al + (ax >>> 8).setWidth 8 * base
    setReg .b16 .rax (r.setWidth 16)
    setFlags (binary r)

/-! ### Vectors -/

def getVec (r : VecReg) : Exec M (BitVec 512) := return ((← get).vec[r]).setWidth 512

/-- Writes a result of the form's size. -/
def setVec (form : VecForm) (dst : VecReg) (value : BitVec 512) : Exec M Unit := do
  let s ← get
  let mask := BitVec.twoPow 512 (8 * form.bytes) - 1
  let above := if form.vex then 0 else s.vec[dst] &&& ~~~mask
  set { s with vec := s.vec.set dst (above ||| value.setWidth 512 &&& mask) }

/-- A misaligned operand is #GP before its pages are looked at. -/
def vectorAddress (m : MemOperand) (access : Access) (count : Nat) (aligned : Bool) :
    Exec M Address := do
  let (through, a) ← addressOf m (access = .write)
  if aligned ∧ a.toNat % count ≠ 0 then raise (.protection 0)
  checkAccess through access a count
  return a

def readVec (src : VecOperand) (count : Nat) (aligned : Bool) : Exec M (BitVec 512) := do
  match src with
  | .reg r => getVec r
  | .mem m =>
    let a ← vectorAddress m .read count aligned
    return readVector (← get).mem a count

def writeVecMemory (m : MemOperand) (count : Nat) (aligned : Bool) (value : BitVec 512) :
    Exec M Unit := do
  let a ← vectorAddress m .write count aligned
  modify fun s => { s with mem := writeVector s.mem a value count }

/-- Reports what the elements of an instruction raised. Invalid operands, denormals and divisions by
zero are found before any result is made, so where one of them is not masked, no other element's
result is, nor reported (SDM vol. 1, 11.5.3). -/
def reportFloat (found : List Fp.Exceptions) (earlier : Fp.Exceptions := 0) :
    Exec M Fp.Exceptions := do
  let s ← get
  let masked := (Fp.Control.ofMxcsr s.mxcsr).masked
  let all := found.foldl (· ||| ·) 0
  let before := all &&& (Fp.invalid ||| Fp.denormal ||| Fp.divideByZero)
  if before &&& ~~~masked ≠ 0 then raise (.floatingPoint (earlier ||| before))
  if all &&& ~~~masked ≠ 0 then raise (.floatingPoint (earlier ||| all))
  set { s with mxcsr := s.mxcsr ||| all.setWidth 32 }
  return earlier ||| all

/-- An operation's elements put together, and their exceptions reported. -/
def finishFloat {n : Nat} (elements : List (Nat × Fp.Outcome n)) : Exec M (BitVec 512) := do
  discard <| reportFloat (elements.map (·.2.exceptions))
  return elements.foldl (fun r (i, e) => r ||| e.value.setWidth 512 <<< (n * i)) 0

/-- `value` in the low `n` bits of the lane, the rest of it from `a`. -/
def lowElement (n : Nat) (a value : BitVec 512) : BitVec 512 :=
  let mask := BitVec.twoPow 512 n - 1
  a &&& ~~~mask ||| value &&& mask

def execVector (form : VecForm) (insn : VecInsn) : Exec M Unit := do
  let bits := 8 * form.bytes
  let put := setVec form
  let full (src : VecOperand) := readVec src form.bytes (!form.vex)
  match insn with
  | .lanes op dst a b => put dst (op.evalLanes (form.bytes / 16) (← getVec a) (← full b))
  | .shift kind n dst a count =>
    let count := (← readVec count 16 (!form.vex)).setWidth 64
    put dst (Vec.mapElements n (Vec.shift kind · count.toNat) (← getVec a))
  | .extend signed narrow broad dst src =>
    let source ← readVec src (form.bytes * narrow / broad) false
    put dst <| Vec.build 512 broad (bits / broad) fun i =>
      let e := Vec.element narrow source i
      if signed then e.signExtend broad else e.setWidth broad
  | .load count aligned dst src =>
    put dst ((← readVec src count aligned) &&& (BitVec.twoPow 512 (8 * count) - 1))
  | .store count aligned first dst src =>
    let value := (← getVec src) >>> (8 * count * first) &&& (BitVec.twoPow 512 (8 * count) - 1)
    match dst with
    -- vextracti128 has VEX.L for its source, and clears its destination above the lane as any
    | .reg r => put r value
    | .mem m => writeVecMemory m count aligned value
  | .insert n to from' dst a src =>
    let new := Vec.element n (← readVec src (n / 8) false) from'
    let old ← getVec a
    put dst (Vec.build 512 n (bits / n) fun i => if i = to then new else Vec.element n old i)
  | .insertSingle imm dst a src =>
    let from' := match src with | .reg _ => imm >>> 6 &&& 3 | .mem _ => 0
    let new := Vec.element 32 (← readVec src 4 false) from'
    let old ← getVec a
    put dst (Vec.build 512 32 4 fun i =>
      if imm.testBit i then 0 else if i = imm >>> 4 &&& 3 then new else Vec.element 32 old i)
  | .fromGeneral w dst src => put dst ((← readOperand w src).setWidth 512)
  | .insertGeneral w to dst a src =>
    let new ← readOperand w src
    let old ← getVec a
    put dst (Vec.build 512 w.bits (bits / w.bits) fun i =>
      if i = to then new else Vec.element w.bits old i)
  | .toGeneral w first dst src =>
    let value := Vec.element w.bits (← getVec src) first
    match dst with
    | .mem _ => writeOperand w dst value
    -- a register is written whole
    | _ => writeOperand .b64 dst (value.setWidth 64)
  | .signs n dst src => setReg .b64 dst (Vec.signs n (bits / n) (← getVec src))
  | .test signsOf a b =>
    let x ← getVec a
    let y ← full b
    let looked : BitVec 512 := match signsOf with
      | none => BitVec.twoPow 512 bits - 1
      | some n => Vec.build 512 n (bits / n) fun _ => BitVec.twoPow n (n - 1)
    let f ← getFlags
    setFlags { f with zf := some (x &&& y &&& looked == 0), cf := some (~~~x &&& y &&& looked == 0)
                      of := some false, af := some false, pf := some false, sf := some false }
  | .blendBySign n dst a b mask =>
    put dst (Vec.blendBySign n (← getVec a) (← full b) (← getVec mask))
  | .broadcast n dst src =>
    let e := Vec.element n (← readVec src (n / 8) false) 0
    put dst (Vec.build 512 n (bits / n) fun _ => e)
  | .permuteQwords imm dst src =>
    let source ← full src
    put dst (Vec.build 512 64 4 fun i => Vec.element 64 source (imm >>> (2 * i) &&& 3))
  | .permuteDwords dst a b =>
    let index ← getVec a
    let source ← full b
    put dst (Vec.build 512 32 8 fun i =>
      Vec.element 32 source ((Vec.element 32 index i).toNat &&& 7))
  | .permuteLanes imm dst a b =>
    let x ← getVec a
    let y ← full b
    put dst (Vec.build 512 128 2 fun i => Vec.chooseLane x y (imm >>> (4 * i)))
  | .maskedLoad n dst mask src =>
    let mask ← getVec mask
    let value ← (List.range (bits / n)).foldlM (init := 0#512) fun r i => do
      if !(Vec.element n mask i).msb then return r
      let a ← maskedAddress src .read n i
      return r ||| readVector (← get).mem a (n / 8) <<< (n * i)
    put dst value
  | .maskedStore n dst mask src =>
    let mask ← getVec mask
    let value ← getVec src
    let selected := (List.range (bits / n)).filter fun i => (Vec.element n mask i).msb
    -- every element is checked before any is written
    let addresses ← selected.mapM fun i => return (i, ← maskedAddress dst .write n i)
    for (i, a) in addresses do
      modify fun s => { s with mem := writeVector s.mem a (value >>> (n * i)) (n / 8) }
  | .float op f scalar dst a b =>
    let c := Fp.Control.ofMxcsr (← get).mxcsr
    let n := f.width
    let y ← readVec b (if scalar then n / 8 else form.bytes) (!form.vex && !scalar)
    let x ← getVec a
    let d ← getVec dst
    let r ← finishFloat <| (List.range (if scalar then 1 else bits / n)).map fun i =>
      (i, op.eval f c i (Vec.element _ d i) (Vec.element _ x i) (Vec.element _ y i))
    -- a scalar multiply-add leaves the rest of its destination, which is also an operand
    let rest := match op with | .fma .. => d | _ => x
    put dst (if scalar then lowElement n rest r else r)
  | .floatHorizontal subtract f dst a b =>
    let c := Fp.Control.ofMxcsr (← get).mxcsr
    let n := f.width
    let y ← full b
    let x ← getVec a
    let inHalf := 64 / n
    let r ← finishFloat <| (List.range (bits / n)).map fun i =>
      -- each lane has the sums of a's pairs and then those of b's
      let source := if i / inHalf % 2 = 0 then x else y
      let first := i / (2 * inHalf) * (2 * inHalf) + 2 * (i % inHalf)
      let compute := if subtract then Fp.sub f c else Fp.add f c
      (i, compute (Vec.element _ source first) (Vec.element _ source (first + 1)))
    put dst r
  | .dotProduct f imm dst a b =>
    let c := Fp.Control.ofMxcsr (← get).mxcsr
    let n := f.width
    let y ← full b
    let x ← getVec a
    let inLane := 128 / n
    let lanes := List.range (form.bytes / 16)
    let products := lanes.map fun lane => (List.range inLane).map fun i =>
      if imm.testBit (4 + i) then
        Fp.mul f c (Vec.element _ x (lane * inLane + i)) (Vec.element _ y (lane * inLane + i))
      else { value := Fp.zero f false }
    let mut raised ← reportFloat (products.flatten.map (·.exceptions))
    -- neighbours are added until one sum is left
    let mut sums := products
    for _ in [0:inLane.log2] do
      sums := sums.map (pairSums f c)
      raised ← reportFloat (sums.flatten.map (·.exceptions)) raised
    put dst (Vec.build 512 n (bits / n) fun i =>
      if imm.testBit (i % inLane) then
        match sums[i / inLane]? with
        | some (sum :: _) => sum.value
        | _ => 0
      else 0)
  | .floatFlags signals f a b =>
    let c := Fp.Control.ofMxcsr (← get).mxcsr
    let y ← readVec b (f.width / 8) false
    let x ← getVec a
    let (o, exceptions) := Fp.compare f c signals (Vec.element _ x 0) (Vec.element _ y 0)
    discard <| reportFloat [exceptions]
    let unordered := o = .unordered
    setFlags { (← getFlags) with
      zf := some (o = .equal || unordered), pf := some unordered, cf := some (o = .less || unordered)
      of := some false, sf := some false, af := some false }
  | .convert source target rounding dst src =>
    let c := withRounding (Fp.Control.ofMxcsr (← get).mxcsr) rounding
    let count := bits / max source.bits target.bits
    let bytes := count * source.bits / 8
    let x ← readVec src bytes (!form.vex && bytes = 16)
    let store ← match dst with
      | .reg r => pure (put r)
      | .mem m =>
        -- a page that cannot be written comes before a floating-point exception
        let a ← vectorAddress m .write (count * target.bits / 8) false
        pure fun value => modify fun s =>
          { s with mem := writeVector s.mem a value (count * target.bits / 8) }
    let elements := (List.range count).map fun i =>
      Fp.convertElement source target c ((Vec.element source.bits x i).setWidth 64)
    discard <| reportFloat (elements.map (·.exceptions))
    store (Vec.build 512 target.bits count fun i =>
      match elements[i]? with | some e => e.value.setWidth _ | none => 0)
  | .convertScalar source target dst a src =>
    let c := Fp.Control.ofMxcsr (← get).mxcsr
    let x ← readVec src (source.width / 8) false
    let r := Fp.convertElement (.float source) (.float target) c
      ((Vec.element source.width x 0).setWidth 64)
    discard <| reportFloat [r.exceptions]
    put dst (lowElement target.width (← getVec a) (r.value.setWidth 512))
  | .fromInteger target w dst a src =>
    let c := Fp.Control.ofMxcsr (← get).mxcsr
    let r := Fp.convertElement (.integer true w.bits) (.float target) c
      ((← readOperand w src).setWidth 64)
    discard <| reportFloat [r.exceptions]
    put dst (lowElement target.width (← getVec a) (r.value.setWidth 512))
  | .toInteger source w rounding dst src =>
    let c := withRounding (Fp.Control.ofMxcsr (← get).mxcsr) rounding
    let x ← readVec src (source.width / 8) false
    let r := Fp.convertElement (.float source) (.integer true w.bits) c
      ((Vec.element source.width x 0).setWidth 64)
    discard <| reportFloat [r.exceptions]
    setReg w dst (r.value.setWidth _)
  | .zero all =>
    modify fun s => { s with vec := Vector.ofFn fun i =>
      -- 32-bit code leaves alone the registers it cannot name
      if i.val ≥ (if s.mode = .long64 then 16 else 8) then s.vec[i] else if all then 0 else (s.vec[i].setWidth 128).setWidth 512 }
where
  withRounding (c : Fp.Control) : Option Fp.Rounding → Fp.Control
    | some rounding => { c with rounding }
    | none => c
  pairSums (f : Fp.Format) (c : Fp.Control) : List (Fp.Outcome f.width) → List (Fp.Outcome f.width)
    | a :: b :: rest => Fp.add f c a.value b.value :: pairSums f c rest
    | rest => rest
  maskedAddress (m : MemOperand) (access : Access) (n i : Nat) : Exec M Address :=
    vectorAddress { m with displacement := m.displacement + BitVec.ofNat 64 (n / 8 * i) } access
      (n / 8) false

/-- Runs one instruction. `start` is its address; the state's rip is already past it. -/
def exec (start : Address) : Insn → Exec M Unit
  | .alu op w dst src => do
    if op = .cmp then
      let a ← readOperand w dst
      let b ← readOperand w src
      let (_, f) ← aluCompute op (← getFlags) a b
      setFlags f
    else
      let b ← readOperand w src
      let (a, write) ← modifyOperand w dst
      let (r, f) ← aluCompute op (← getFlags) a b
      write r
      setFlags f
  | .test w a b => do
    let x ← readOperand w a
    let y ← readOperand w b
    setFlags (Alu.logic (← getFlags) (x &&& y)).2
  | .unary op w dst => do
    let (a, write) ← modifyOperand w dst
    let f ← getFlags
    let (r, f) := match op with
      | .inc => Alu.inc f a
      | .dec => Alu.dec f a
      | .neg => Alu.neg f a
      | .not => (~~~a, f)
    write r
    setFlags f
  | .shift op w dst count => do
    let count := Alu.maskCount w.bits (← readOperand .b8 count)
    let (a, write) ← modifyOperand w dst
    let (r, f) ← shiftCompute op (← getFlags) a count
    write r
    setFlags f
  | .doubleShift left w dst src count => do
    let count := Alu.maskCount w.bits (← readOperand .b8 count)
    let b ← readOperand w src
    let (a, write) ← modifyOperand w dst
    let f ← getFlags
    match if left then Alu.shld f a b count else Alu.shrd f a b count with
    | some (r, f) => write r; setFlags f
    | none => unspecified "double shift by more than the width"
  | .mov w dst src => do writeOperand w dst (← readOperand w src)
  | .extend signed dw sw dst src => do
    let a ← readOperand sw src
    writeOperand dw dst (if signed then a.signExtend _ else a.setWidth _)
  | .lea w dst m => do setReg w dst ((← offsetOf m).setWidth _)
  | .xchg w a b => do
    let (x, writeA) ← modifyOperand w a
    let (y, writeB) ← modifyOperand w b
    writeA y
    writeB x
  | .xadd w dst src => do
    let b ← readOperand w src
    let (a, write) ← modifyOperand w dst
    let (r, f) := Alu.add (← getFlags) a b false
    -- the source first, so that `xadd rax, rax` leaves the sum
    writeRegister w src a
    write r
    setFlags f
  | .cmpxchg w dst src => do
    let b ← readOperand w src
    let (a, write) ← modifyOperand w dst
    let acc ← getReg w .rax
    setFlags (Alu.sub (← getFlags) acc a false).2
    if acc = a then write b
    else
      -- memory is written back with what it held
      if dst.isMem then write a
      setReg w .rax a
  | .wide op w src => execWide op w src
  | .imul w dst a b => do
    let x ← readOperand w a
    let y ← readOperand w b
    let (_, r, f) := Alu.imul (← getFlags) x y
    setReg w dst r
    setFlags f
  | .bit op w dst src => execBit op w dst src
  | .scan op w dst src => execScan op w dst src
  | .bswap w r => do
    if w = .b16 then unspecified "bswap of 16 bits"
    setReg w r (Alu.swapBytes (← getReg w r))
  | .movbe w dst src => do writeOperand w dst (Alu.swapBytes (← readOperand w src))
  | .signExtendAcc w => do
    match w with
    | .b16 => setReg .b16 .rax ((← getReg .b8 .rax).signExtend _)
    | .b32 => setReg .b32 .rax ((← getReg .b16 .rax).signExtend _)
    | .b64 => setReg .b64 .rax ((← getReg .b32 .rax).signExtend _)
    | .b8 => notModelled "no such width"
  | .signIntoDx w => do setReg w .rdx (if (← getReg w .rax).msb then -1 else 0)
  | .push w src => do pushValue w (← readOperand w src)
  | .pop w dst => do
    -- an address based on rsp uses it after the pop
    let value ← popValue w
    writeOperand w dst value
  | .pushf w => do
    let f ← getFlags
    let value := (← lowFlags f) ||| bitAt f.df 10 ||| bitAt (← known f.of "OF") 11 ||| fixedFlags
    pushValue w (value.setWidth _)
  | .popf w => do
    let value := (← popValue w).setWidth 64
    if value &&& unmodelledFlags ≠ 0 then notModelled "popf of a system flag"
    setFlags { (← getFlags).setLow value with
      of := some (value.getLsbD 11), df := value.getLsbD 10 }
  | .leave w => do
    let frame := (← get).reg .rbp
    setRsp frame
    setReg w .rbp (← popValue w)
  | .enter w size => do
    pushValue w (← getReg w .rbp)
    let frame := (← get).reg .rsp
    setReg w .rbp (frame.setWidth _)
    let bottom ← stackAddress (frame - size)
    -- the new top has to be writable
    checkAccess .stack .write bottom 1
    setRsp bottom
  | .cmov c w dst src => do
    -- the source is read, and a 32-bit destination cleared above, whatever the condition
    let value ← readOperand w src
    if ← condition c then setReg w dst value else setReg w dst (← getReg w dst)
  | .setcc c dst => do
    writeOperand .b8 dst (if ← condition c then 1 else 0)
  | .jcc c w offset => do if ← condition c then branchBy w offset
  | .jmpRelative w offset => branchBy w offset
  | .jmpIndirect w target => do branch w ((← readOperand w target).setWidth 64)
  | .callRelative w offset => do
    let next := (← get).rip
    if !canonical (w.truncate (next + offset)) then raise (.protection 0)
    pushValue w (next.setWidth _)
    branch w (next + offset)
  | .callIndirect w target => do
    let destination := (← readOperand w target).setWidth 64
    -- The SDM raises #GP before the push, AMD's processors after it, and the recorded Intel one
    -- leaves the return address below an unchanged rsp.
    if !canonical destination then unspecified "call to a non-canonical address"
    pushValue w ((← get).rip.setWidth _)
    branch w destination
  | .ret w release => do
    branch w ((← popValue w).setWidth 64)
    setRsp ((← get).reg .rsp + release)
  | .loop kind w aw offset => do
    let count ← getReg aw .rcx
    let take ← match kind with
      | .jcxz => pure (count == 0)
      | .loop => pure (count - 1 != 0)
      | .loope => do pure ((← condition .e) && count - 1 != 0)
      | .loopne => do pure ((← condition .ne) && count - 1 != 0)
    if kind ≠ .jcxz then setReg aw .rcx (count - 1)
    if take then branchBy w offset
  | .carry set => do
    let f ← getFlags
    match set with
    | some value => setFlags { f with cf := some value }
    | none => setFlags { f with cf := some !(← known f.cf "CF") }
  | .direction set => modify fun s => { s with flags := { s.flags with df := set } }
  | .lahf => do writeRegister .b8 (.high .rax) ((← lowFlags (← getFlags)).setWidth _)
  | .sahf => do
    let ah ← readOperand .b8 (.high .rax)
    setFlags ((← getFlags).setLow (ah.setWidth 64))
  | .bmi op w dst a b => execBmi op w dst a b
  | .mulx w high low src => do
    let (h, l, _) := Alu.mul (← getFlags) (← getReg w .rdx) (← readOperand w src)
    -- the high half wins if both name one register
    setReg w low l
    setReg w high h
  | .rorx w dst src count => do
    setReg w dst ((← readOperand w src).rotateRight (count % w.bits))
  | .addCarryOnly overflow w dst src => do
    let f ← getFlags
    let carry ← if overflow then known f.of "OF" else known f.cf "CF"
    let (r, sum) := Alu.add f (← getReg w dst) (← readOperand w src) carry
    setReg w dst r
    setFlags (if overflow then { f with of := sum.cf } else { f with cf := sum.cf })
  | .crc32 w dst src => do
    let value := (← readOperand w src).setWidth 64
    let crc := (List.range w.bytes).foldl
      (fun crc i => Alu.crc32Byte crc ((value >>> (8 * i)).setWidth 8)) (← getReg .b32 dst)
    setReg .b32 dst crc
  | .string op rep w aw segment => execString start op rep w aw segment
  | .xlat aw segment => do
    let a := aw.truncate ((← get).reg .rbx + (← getReg .b8 .rax).setWidth 64)
    throughSegment segment false
    setReg .b8 .rax (← load .data .b8 a)
  | .bcd op => execBcd op
  | .vector form insn => execVector form insn
  | .nop => pure ()
  -- privileged; the recorder uses it to end a case
  | .hlt => raise (.protection 0)
  | .int3 => raise .breakpoint
  | .ud2 => raise .invalidOpcode

/-! ### Fetch -/

def maxInsnBytes : Nat := 15

/-- The bytes at `a` that can be fetched, at most `count`. -/
def fetchable (m : M) (a : Address) : (count : Nat) → List UInt8
  | 0 => []
  | n + 1 =>
    if canonical a ∧ Memory.permission m a .fetch = .allowed then
      ⟨(Memory.read m a)⟩ :: fetchable m (a + 1) n
    else []

/-- What an instruction that runs past the fetchable bytes raises. -/
def fetchFault (m : M) (a : Address) (available : Nat) : Exception :=
  let next := a + BitVec.ofNat 64 available
  if available ≥ maxInsnBytes ∨ !canonical next then .protection 0
  else .page (pageFaultCode .fetch (Memory.permission m next .fetch = .protection)) next

/-- What one step comes to. -/
inductive Result (M : Type) where
  | next (s : State M)
  /-- An exception, with the state its handler is entered with. -/
  | exception (e : Exception) (s : State M)
  /-- The model does not have this instruction or this use of it. -/
  | notModelled (what : String)
  /-- The manuals leave the result open. -/
  | unspecified (what : String)

/-- The state a handler sees: the one before the instruction, but for a trap, which comes after. -/
def atException (e : Exception) (s : State M) (next : Address) : State M :=
  match e with
  | .breakpoint => { s with rip := next, resume := none }
  | .floatingPoint raised =>
    { s with mxcsr := s.mxcsr ||| raised.setWidth 32, flags := s.resume.getD s.flags, resume := none }
  | _ => { s with flags := s.resume.getD s.flags, resume := none }

/-- Runs a decoded instruction of `size` bytes, to which rip points. -/
def execute (s : State M) (insn : Insn) (size : Nat) : Result M :=
  let next := s.rip + BitVec.ofNat 64 size
  let next := if s.mode = .compat32 then Width.b32.truncate next else next
  match (exec s.rip insn).run { s with rip := next } with
  -- a repeated cmps or scas goes on only while rip stays at it
  | .ok ((), after) => .next (if after.rip = s.rip then after else { after with resume := none })
  | .error (.exception e) => .exception e (atException e s next)
  | .error (.notModelled what) => .notModelled what
  | .error (.unspecified what) => .unspecified what

def step (s : State M) : Result M :=
  let bytes := fetchable s.mem s.rip maxInsnBytes
  let fault (e : Exception) := Result.exception e (atException e s s.rip)
  match decode s.mode bytes with
  | .error .needMore => fault (fetchFault s.mem s.rip bytes.length)
  | .error .undefined => fault .invalidOpcode
  | .error (.notModelled what) => .notModelled what
  | .ok (insn, size) => execute s insn size

end X86
