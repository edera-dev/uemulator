import X86.Decode
import X86.SavedState
import X86.Segments

/-! One instruction: fetch, decode, execute. -/

namespace X86

variable {M : Type} [Memory M]

/-! ### RFLAGS as a number -/

/-- What pushf stores besides the status flags: bit 1 and IF, which ring 3 cannot change. -/
def fixedFlags : BitVec 64 := 0x202#64

def bitAt (b : Bool) (i : Nat) : BitVec 64 := (BitVec.ofBool b).setWidth 64 <<< i

/-- The low byte, for lahf and pushf; undefined if a flag in it is. -/
def lowFlags (f : Flags) : Exec M (BitVec 64) := do
  return bitAt (← known f.cf "CF") 0 ||| bitAt (← known f.pf "PF") 2 ||| bitAt (← known f.af "AF") 4
    ||| bitAt (← known f.zf "ZF") 6 ||| bitAt (← known f.sf "SF") 7 ||| 2#64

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
  let from' := segment.getD .ds
  let delta := (if s.flags.df then -(BitVec.ofNat aw.bits w.bytes) else BitVec.ofNat aw.bits w.bytes)
  let step (r : Reg) : Exec M Unit := do setReg aw r ((← getReg aw r) + delta)
  let compare (a b : BitVec w.bits) := setFlags (Alu.sub s.flags a b false).2
  match op with
  | .movs =>
    let value ← load from' w source
    store .es w destination value
    step .rsi
    step .rdi
  | .stos => store .es w destination (← getReg w .rax); step .rdi
  | .lods =>
    setReg w .rax (← load from' w source)
    step .rsi
  | .cmps =>
    -- the manuals give no order; the processors measured report a fault at [rdi] first
    let b ← load .es w destination
    compare (← load from' w source) b
    step .rsi
    step .rdi
  | .scas => compare (← getReg w .rax) (← load .es w destination); step .rdi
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

def getVec (r : VecReg) : Exec M (BitVec 512) := return (← get).vec[r]

/-- Whether the write mask selects an element. -/
def VecForm.selects (form : VecForm) (s : State M) (i : Nat) : Bool :=
  form.mask = 0 || (s.opmask[form.mask]).getLsbD i

/-- Writes a result of the form's size through its write mask. -/
def setVec (form : VecForm) (dst : VecReg) (value : BitVec 512) : Exec M Unit := do
  let s ← get
  let bits := 8 * form.bytes
  let old := s.vec[dst]
  let value := if form.mask = 0 then value else
    Vec.build 512 form.element (bits / form.element) fun i =>
      if form.selects s i then Vec.element form.element value i
      else if form.zeroing then 0 else Vec.element form.element old i
  let mask := BitVec.twoPow 512 bits - 1
  let above := if form.vex then 0 else old &&& ~~~mask
  set { s with vec := s.vec.set dst (above ||| value &&& mask) }

/-- `value` in the low `n` bits of the lane, the rest of it from `a`. -/
def lowElement (n : Nat) (a value : BitVec 512) : BitVec 512 :=
  let mask := BitVec.twoPow 512 n - 1
  a &&& ~~~mask ||| value &&& mask

/-- Writes a scalar result of `n` bits, which alone is masked, and the rest of the lane. -/
def setScalar (form : VecForm) (n : Nat) (dst : VecReg) (rest value : BitVec 512) :
    Exec M Unit := do
  let s ← get
  let value := if form.selects s 0 then value else if form.zeroing then 0 else s.vec[dst]
  setVec { form with mask := 0, bytes := 16 } dst (lowElement n rest value)

def setMask (dst : MaskReg) (value : BitVec 64) : Exec M Unit :=
  modify fun s => { s with opmask := s.opmask.set dst value }

/-- Writes a bit for each of `count` elements, zero where the write mask leaves one out. -/
def setMaskFrom (form : VecForm) (dst : MaskReg) (count : Nat) (bit : Nat → Bool) :
    Exec M Unit := do
  let s ← get
  setMask dst <| Vec.build 64 1 count fun i => BitVec.ofBool (form.selects s i && bit i)

def elementAddress (m : MemOperand) (access : Access) (n i : Nat) : Exec M Address :=
  vectorAddress { m with displacement := m.displacement + BitVec.ofNat 64 (n / 8 * i) } access
    (n / 8) false (alignment := 1)

def readVec (src : VecOperand) (count : Nat) (aligned : Bool) : Exec M (BitVec 512) := do
  match src with
  | .reg r => getVec r
  | .broadcast n m =>
    let a ← vectorAddress m .read (n / 8) false
    let e := (readVector (← get).mem a (n / 8)).setWidth n
    return Vec.build 512 n (8 * count / n) fun _ => e
  | .mem m =>
    let a ← vectorAddress m .read count aligned
    return readVector (← get).mem a count

def writeVecMemory (m : MemOperand) (count : Nat) (aligned : Bool) (value : BitVec 512) :
    Exec M Unit := do
  let a ← vectorAddress m .write count aligned
  modify fun s => { s with mem := writeVector s.mem a value count }

/-- #GP if the operand is not aligned to its size, though some of it may not be accessed. -/
def alignedOperand (m : MemOperand) (access : Access) (size : Nat) : Exec M Unit := do
  let (segment, offset) ← addressOf m
  if (← linearAddress segment access offset 1).toNat % size ≠ 0 then raise (.protection 0)

def readSelected (m : MemOperand) (n : Nat) (selected : List Nat) : Exec M (BitVec 512) :=
  selected.foldlM (init := 0#512) fun r i => do
    let a ← elementAddress m .read n i
    return r ||| readVector (← get).mem a (n / 8) <<< (n * i)

/-- `count` elements of `n` bits, of which a form that suppresses faults reads the selected ones. -/
def readElements (form : VecForm) (src : VecOperand) (n count : Nat) (aligned : Bool) :
    Exec M (BitVec 512) := do
  if form.mask = 0 || !form.suppress then return ← readVec src (n * count / 8) aligned
  let s ← get
  let selected := (List.range count).filter (form.selects s)
  match src with
  | .reg _ => readVec src (n * count / 8) aligned
  | .broadcast .. => if selected.isEmpty then return 0 else readVec src (n * count / 8) false
  | .mem m =>
    checkMaskedAlignment m .read n count
    if aligned ∧ !selected.isEmpty then
      -- whichever elements they are, all of the operand has to be aligned
      alignedOperand m .read (n * count / 8)
    readSelected m n selected

/-- Writes the selected ones of `count` elements, none of them if one cannot be. A form that does not
suppress faults has them for the elements it leaves out too. -/
def writeElements (form : VecForm) (m : MemOperand) (n count : Nat) (aligned : Bool)
    (value : BitVec 512) : Exec M Unit := do
  if form.mask = 0 then return ← writeVecMemory m (n * count / 8) aligned value
  let s ← get
  let selected := (List.range count).filter (form.selects s)
  if !form.suppress then discard <| vectorAddress m .write (n * count / 8) false
  checkMaskedAlignment m .write n count
  if aligned ∧ !selected.isEmpty then
    alignedOperand m .write (n * count / 8)
  let addresses ← selected.mapM fun i => return (i, ← elementAddress m .write n i)
  for (i, a) in addresses do
    modify fun s => { s with mem := writeVector s.mem a (value >>> (n * i)) (n / 8) }

def floatControl (form : VecForm) : Exec M Fp.Control := do
  let c := Fp.Control.ofMxcsr (← get).mxcsr
  let c := if form.quiet || form.rounding.isSome then { c with masked := -1 } else c
  match form.rounding with
  | some rounding => return { c with rounding }
  | none => return c

/-- Reports what the elements of an instruction raised. Invalid operands, denormals and divisions by
zero are found before any result is made, so where one of them is not masked, no other element's
result is, nor reported (SDM vol. 1, 11.5.3). -/
def reportFloat (form : VecForm) (found : List Fp.Exceptions) (earlier : Fp.Exceptions := 0) :
    Exec M Fp.Exceptions := do
  if form.quiet || form.rounding.isSome then return 0
  let s ← get
  let masked := (Fp.Control.ofMxcsr s.mxcsr).masked
  let all := found.foldl (· ||| ·) 0
  let before := all &&& (Fp.invalid ||| Fp.denormal ||| Fp.divideByZero)
  if before &&& ~~~masked ≠ 0 then raise (.floatingPoint (earlier ||| before))
  if all &&& ~~~masked ≠ 0 then raise (.floatingPoint (earlier ||| all))
  set { s with mxcsr := s.mxcsr ||| all.setWidth 32 }
  return earlier ||| all

/-- An operation's elements put together, and their exceptions reported. -/
def finishFloat {n : Nat} (form : VecForm) (elements : List (Nat × Fp.Outcome n)) : Exec M (BitVec 512) := do
  discard <| reportFloat form (elements.map (·.2.exceptions))
  return elements.foldl (fun r (i, e) => r ||| e.value.setWidth 512 <<< (n * i)) 0

def execVector (form : VecForm) (insn : VecInsn) : Exec M Unit := do
  let bits := 8 * form.bytes
  let put := setVec form
  let full (src : VecOperand) := readElements form src form.element (bits / form.element) (!form.vex)
  match insn with
  | .lanes op dst a b => put dst (op.evalLanes (form.bytes / 16) (← getVec a) (← full b))
  | .shift kind n dst a count =>
    let count := (← readVec count 16 (!form.vex)).setWidth 64
    put dst (Vec.mapElements n (Vec.shift kind · count.toNat) (← getVec a))
  | .extend signed narrow broad dst src =>
    let source ← readElements form src narrow (bits / broad) false
    put dst <| Vec.build 512 broad (bits / broad) fun i =>
      let e := Vec.element narrow source i
      if signed then e.signExtend broad else e.setWidth broad
  | .load count aligned dst src =>
    let n := form.element
    let value ← readElements form src n (8 * count / n) aligned
    if count < form.bytes then setScalar form (8 * count) dst 0 value else put dst value
  | .store count aligned first dst src =>
    let value := (← getVec src) >>> (8 * count * first) &&& (BitVec.twoPow 512 (8 * count) - 1)
    match dst with
    -- what an extracted lane leaves of its destination is cleared, as by any VEX instruction
    | .reg r => setVec { form with bytes := if form.vex then max 16 count else form.bytes } r value
    | .mem m => writeElements form m form.element (8 * count / form.element) aligned value
    | .broadcast .. => raise .invalidOpcode
  | .insert n to from' dst a src =>
    let old ← getVec a
    -- a mask counts the elements of the result, so it cannot spare a read
    let new := Vec.element n (← readVec src (n / 8) false) from'
    put dst (Vec.build 512 n (bits / n) fun i => if i = to then new else Vec.element n old i)
  | .insertSingle imm dst a src =>
    let from' := match src with | .reg _ => imm >>> 6 &&& 3 | _ => 0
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
    let source ← match src with
      | .mem m =>
        -- a part of the operand is read if any element it goes to is selected
        let parts := n / form.element
        let s ← get
        if form.mask = 0 || !form.suppress then readVec src (n / 8) false
        else
          if n < 128 then checkOperand m .read (n / 8)
          readSelected m form.element <| (List.range parts).filter fun part =>
          (List.range (bits / form.element)).any fun i => i % parts = part && form.selects s i
      | _ => readVec src (n / 8) false
    let e := Vec.element n source 0
    -- an element narrower than the lane, as in vbroadcasti32x2, is masked by its parts
    put dst (Vec.build 512 n (bits / n) fun _ => e)
  | .permuteQwords imm dst src =>
    let source ← full src
    put dst (Vec.build 512 64 (bits / 64) fun i =>
      Vec.element 64 source (i / 4 * 4 + (imm >>> (2 * (i % 4)) &&& 3)))
  | .permuteElements n dst a b =>
    let index ← getVec a
    let source ← full b
    let count := bits / n
    put dst (Vec.build 512 n count fun i =>
      Vec.element n source ((Vec.element n index i).toNat % count))
  | .permuteLanes imm dst a b =>
    let x ← getVec a
    let y ← full b
    put dst (Vec.build 512 128 2 fun i => Vec.chooseLane x y (imm >>> (4 * i)))
  | .maskedLoad n dst mask src =>
    let mask ← getVec mask
    let value ← (List.range (bits / n)).foldlM (init := 0#512) fun r i => do
      if !(Vec.element n mask i).msb then return r
      let a ← elementAddress src .read n i
      return r ||| readVector (← get).mem a (n / 8) <<< (n * i)
    put dst value
  | .maskedStore n dst mask src =>
    let mask ← getVec mask
    let value ← getVec src
    let selected := (List.range (bits / n)).filter fun i => (Vec.element n mask i).msb
    -- maskmovdqu, unlike vmaskmov, is checked as two numbers
    if n = 8 then checkOperand dst .write 8
    -- every element is checked before any is written
    let addresses ← selected.mapM fun i => return (i, ← elementAddress dst .write n i)
    for (i, a) in addresses do
      modify fun s => { s with mem := writeVector s.mem a (value >>> (n * i)) (n / 8) }
  | .float op f scalar dst a b =>
    let c ← floatControl form
    let n := f.width
    let count := if scalar then 1 else bits / n
    let y ← readElements form b n count (!form.vex && !scalar)
    let x ← getVec a
    let d ← getVec dst
    let s ← get
    -- an element that is left out raises nothing
    let r ← finishFloat form <| ((List.range count).filter (form.selects s)).map fun i =>
      (i, op.eval f c i (Vec.element _ d i) (Vec.element _ x i) (Vec.element _ y i))
    -- a scalar multiply-add leaves the rest of its destination, which is also an operand
    let rest := match op with | .fma .. => d | _ => x
    if scalar then setScalar form n dst rest r else put dst r
  | .floatHorizontal subtract f dst a b =>
    let c ← floatControl form
    let n := f.width
    let y ← full b
    let x ← getVec a
    let inHalf := 64 / n
    let r ← finishFloat form <| (List.range (bits / n)).map fun i =>
      -- each lane has the sums of a's pairs and then those of b's
      let source := if i / inHalf % 2 = 0 then x else y
      let first := i / (2 * inHalf) * (2 * inHalf) + 2 * (i % inHalf)
      let compute := if subtract then Fp.sub f c else Fp.add f c
      (i, compute (Vec.element _ source first) (Vec.element _ source (first + 1)))
    put dst r
  | .dotProduct f imm dst a b =>
    let c ← floatControl form
    let n := f.width
    let y ← full b
    let x ← getVec a
    let inLane := 128 / n
    let lanes := List.range (form.bytes / 16)
    let products := lanes.map fun lane => (List.range inLane).map fun i =>
      if imm.testBit (4 + i) then
        Fp.mul f c (Vec.element _ x (lane * inLane + i)) (Vec.element _ y (lane * inLane + i))
      else { value := Fp.zero f false }
    let mut raised ← reportFloat form (products.flatten.map (·.exceptions))
    -- the products are added to shuffles of themselves, so every element has the same sum but, of
    -- several NaNs, the one that its own order puts first
    let mut sums := products
    for stage in [0:inLane.log2] do
      sums := sums.map (shuffledSums f c (2 ^ stage) (stage = 0 && inLane = 4))
      raised ← reportFloat form (sums.flatten.map (·.exceptions)) raised
    put dst (Vec.build 512 n (bits / n) fun i =>
      if imm.testBit (i % inLane) then
        match sums[i / inLane]? with
        | some sums => (sums[i % inLane]?.map (·.value)).getD 0
        | none => 0
      else 0)
  | .floatFlags signals f a b =>
    let c ← floatControl form
    let y ← readVec b (f.width / 8) false
    let x ← getVec a
    let (o, exceptions) := Fp.compare f c signals (Vec.element _ x 0) (Vec.element _ y 0)
    discard <| reportFloat form [exceptions]
    let unordered := o = .unordered
    setFlags { (← getFlags) with
      zf := some (o = .equal || unordered), pf := some unordered, cf := some (o = .less || unordered)
      of := some false, sf := some false, af := some false }
  | .convert source target rounding dst src =>
    let c := withRounding (← floatControl form) rounding
    let count := bits / max source.bits target.bits
    let bytes := count * source.bits / 8
    -- vcvtph2ps and vcvtps2ph are exempt also with 8 bytes
    let half := source = .float Fp.half || target = .float Fp.half
    let exempt {α} (accesses : Exec M α) := if half then exemptFromAlignment accesses else accesses
    let x ← exempt <| readElements form src source.bits count (!form.vex && bytes = 16)
    let store ← match dst with
      | .reg r =>
        -- a narrower result is masked by its own elements and clears what is above them
        pure (setVec { form with bytes := if form.vex then count * target.bits / 8 else form.bytes } r)
      | .mem m =>
        -- a page that cannot be written comes before a floating-point exception
        if form.mask = 0 then
          discard <| exempt <| vectorAddress m .write (count * target.bits / 8) false
        pure (exempt <| writeElements form m target.bits count false ·)
      | .broadcast .. => raise .invalidOpcode
    let s ← get
    let value ← finishFloat form <| ((List.range count).filter (form.selects s)).map fun i =>
      (i, narrowOutcome target.bits
        (Fp.convertElement source target c ((Vec.element source.bits x i).setWidth 64)))
    store value
  | .convertScalar source target dst a src =>
    let c ← floatControl form
    let x ← readElements form src source.width 1 false
    let s ← get
    let r ← finishFloat form <| ((List.range 1).filter (form.selects s)).map fun i =>
      (i, Fp.convertElement (.float source) (.float target) c
        ((Vec.element source.width x 0).setWidth 64))
    setScalar form target.width dst (← getVec a) r
  | .fromInteger target signed w dst a src =>
    let c ← floatControl form
    let r := Fp.convertElement (.integer signed w.bits) (.float target) c
      ((← readOperand w src).setWidth 64)
    discard <| reportFloat form [r.exceptions]
    setScalar form target.width dst (← getVec a) (r.value.setWidth 512)
  | .toInteger source signed w rounding dst src =>
    let c := withRounding (← floatControl form) rounding
    let x ← readVec src (source.width / 8) false
    let r := Fp.convertElement (.float source) (.integer signed w.bits) c
      ((Vec.element source.width x 0).setWidth 64)
    discard <| reportFloat form [r.exceptions]
    setReg w dst (r.value.setWidth _)
  | .ternary op dst a b =>
    put dst (op.eval bits (← getVec dst) (← getVec a) (← full b))
  | .permuteTwo n indexInDst dst a b =>
    let d ← getVec dst
    let x ← getVec a
    let y ← full b
    let (index, first) := if indexInDst then (d, x) else (x, d)
    let count := bits / n
    put dst (Vec.build 512 n count fun i =>
      let j := (Vec.element n index i).toNat % (2 * count)
      if j < count then Vec.element n first j else Vec.element n y (j - count))
  | .alignElements n shift dst a b =>
    let x ← getVec a
    let y ← full b
    let count := bits / n
    put dst (Vec.build 512 n count fun i =>
      let j := i + shift % count
      if j < count then Vec.element n y j else Vec.element n x (j - count))
  | .shuffleLanes imm dst a b =>
    let x ← getVec a
    let y ← full b
    let lanes := bits / 128
    let width := lanes.log2
    put dst (Vec.build 512 128 lanes fun i =>
      Vec.element 128 (if i < lanes / 2 then x else y) (imm >>> (width * i) % lanes))
  | .truncate kind broad narrow dst src =>
    let x ← getVec src
    let count := bits / broad
    let value := Vec.build 512 narrow count fun i => Vec.narrow kind narrow (Vec.element broad x i)
    match dst with
    | .reg r => setVec { form with bytes := count * narrow / 8 } r value
    | .mem m => writeElements form m narrow count false value
    | .broadcast .. => raise .invalidOpcode
  | .compress n dst src =>
    let x ← getVec src
    let s ← get
    let chosen := ((List.range (bits / n)).filter (form.selects s)).map (Vec.element n x)
    let value := Vec.build 512 n (bits / n) fun i => chosen[i]?.getD 0
    match dst with
    | .reg r =>
      let old := s.vec[r]
      setVec { form with mask := 0 } r <| Vec.build 512 n (bits / n) fun i =>
        if i < chosen.length || form.zeroing then Vec.element n value i else Vec.element n old i
    | .mem m => if chosen.length ≠ 0 then
        exemptFromAlignment <| writeVecMemory m (n / 8 * chosen.length) false value
    | .broadcast .. => raise .invalidOpcode
  | .expand n dst src =>
    let s ← get
    let positions := (List.range (bits / n)).filter (form.selects s)
    let x ← if positions.isEmpty then pure 0
      else exemptFromAlignment <| readVec src (n / 8 * positions.length) false
    put dst <| (List.range positions.length).foldl (init := 0#512) fun r i =>
      r ||| (Vec.element n x i).setWidth 512 <<< (n * (positions[i]?.getD 0))
  | .blendByMask n dst a b =>
    let x ← getVec a
    let y ← full b
    let s ← get
    setVec { form with mask := 0 } dst <| Vec.build 512 n (bits / n) fun i =>
      if form.selects s i then Vec.element n y i
      else if form.zeroing then 0 else Vec.element n x i
  | .conflicts n dst src =>
    let x ← full src
    put dst (Vec.build 512 n (bits / n) fun i =>
      Vec.build n 1 i fun j => BitVec.ofBool (Vec.element n x i == Vec.element n x j))
  | .broadcastGeneral w dst src =>
    let e ← getReg w src
    put dst (Vec.build 512 w.bits (bits / w.bits) fun _ => e)
  | .moveScalar n dst a src => setScalar form n dst (← getVec a) (← getVec src)
  | .broadcastMask narrow broad dst src =>
    let e := ((← get).opmask[src].setWidth narrow).setWidth broad
    put dst (Vec.build 512 broad (bits / broad) fun _ => e)
  | .expandMask n dst src =>
    let k := (← get).opmask[src]
    put dst (Vec.build 512 n (bits / n) fun i => Vec.allOnes (k.getLsbD i))
  | .signsToMask n dst src =>
    let x ← getVec src
    setMaskFrom form dst (bits / n) fun i => (Vec.element n x i).msb
  | .compareToMask code signed n dst a b =>
    let x ← getVec a
    let y ← full b
    setMaskFrom form dst (bits / n) fun i =>
      Vec.comparison code signed (Vec.element n x i) (Vec.element n y i)
  | .bitsToMask dst a b =>
    let x ← getVec a
    let y ← full b
    setMaskFrom form dst form.bytes fun i =>
      (Vec.element 64 x (i / 8)).getLsbD ((Vec.element 8 y i).toNat % 64)
  | .testToMask disjoint n dst a b =>
    let x ← getVec a
    let y ← full b
    setMaskFrom form dst (bits / n) fun i =>
      (Vec.element n x i &&& Vec.element n y i == 0) == disjoint
  | .floatToMask code f scalar dst a b =>
    let c ← floatControl form
    let n := f.width
    let count := if scalar then 1 else bits / n
    let y ← readElements form b n count false
    let x ← getVec a
    let compare (i : Nat) :=
      Fp.compare f c (Fp.predicateSignals code) (Vec.element _ x i) (Vec.element _ y i)
    let s ← get
    discard <| reportFloat form
      (((List.range count).filter (form.selects s)).map fun i => (compare i).2)
    setMaskFrom form dst count fun i => Fp.predicate code (compare i).1
  | .classify imm f scalar dst src =>
    let c ← floatControl form
    let count := if scalar then 1 else bits / f.width
    let x ← readElements form src f.width count false
    setMaskFrom form dst count fun i => Fp.classOf f c (Vec.element _ x i) &&& imm ≠ 0
  | .compareStrings mask explicit imm a b =>
    let x := (← getVec a).setWidth 128
    let y := (← readVec b 16 false).setWidth 128
    let n := if imm.testBit 0 then 16 else 8
    let length (r : Reg) (v : Vec.Lane) : Exec M Nat := match explicit with
      | some w => do return (← getReg w r).toInt.natAbs
      | none => return Vec.implicitLength n v
    let r := Vec.compareStrings imm (← length .rax x) (← length .rdx y) x y
    let count := 128 / n
    if mask then
      -- a bit or, with bit 6, a whole element for each
      setVec { form with bytes := 16 } 0 <| if imm.testBit 6 then
          Vec.build 512 n count fun i => if r.bits.testBit i then -1 else 0
        else BitVec.ofNat 512 r.bits
    else
      let index := if r.bits = 0 then count
        else if imm.testBit 6 then r.bits.log2
        else ((List.range count).find? r.bits.testBit).getD 0
      setReg .b32 .rcx (BitVec.ofNat 32 index)
    setFlags { cf := some (r.bits ≠ 0), zf := some (r.lengthB < count)
               sf := some (r.lengthA < count), of := some (r.bits.testBit 0)
               af := some false, pf := some false, df := (← getFlags).df }
  | .sha256Rounds dst b =>
    let x := (← getVec dst).setWidth 128
    let y := (← full b).setWidth 128
    put dst ((Vec.sha256Rounds x y ((← getVec 0).setWidth 128)).setWidth 512)
  | .loadMxcsr src =>
    let value ← readOperand .b32 src
    if value &&& ~~~(← get).processor.mxcsrMask ≠ 0 then raise (.protection 0)
    modify fun s => { s with mxcsr := value }
  | .storeMxcsr dst => writeOperand .b32 dst (← get).mxcsr
  -- `perform` has these
  | .gather .. | .scatter .. => notModelled "a gather or scatter inside an instruction"
  | .zero all =>
    modify fun s => { s with vec := Vector.ofFn fun i =>
      -- 32-bit code leaves alone the registers it cannot name
      if i.val ≥ (if s.mode = .long64 then 16 else 8) then s.vec[i] else if all then 0 else (s.vec[i].setWidth 128).setWidth 512 }
where
  withRounding (c : Fp.Control) : Option Fp.Rounding → Fp.Control
    | some rounding => { c with rounding }
    | none => c
  narrowOutcome (n : Nat) (r : Fp.Outcome 64) : Fp.Outcome n :=
    { r with value := r.value.setWidth n }
  /-- Each element and the one at `distance`, in this order or, `swapped`, the other. -/
  shuffledSums (f : Fp.Format) (c : Fp.Control) (distance : Nat) (swapped : Bool)
      (values : List (Fp.Outcome f.width)) : List (Fp.Outcome f.width) :=
    let value (i : Nat) := (values[i]?.map (·.value)).getD 0
    (List.range values.length).map fun i =>
      if swapped then Fp.add f c (value (i ^^^ distance)) (value i)
      else Fp.add f c (value i) (value (i ^^^ distance))

/-- An MMX instruction leaves the x87 stack with its top at register 0 and no register empty, or
with `emms` all of them (SDM vol. 1, 9.5). -/
def enterMmx (valid : BitVec 8 := -1) : Exec M Unit :=
  modify fun s => { s with x87 := { s.x87 with status := s.x87.status &&& ~~~0x3800, valid } }

def getMm (r : MmReg) : Exec M (BitVec 64) := return (← get).x87.registers[r].setWidth 64

/-- The exponent and sign of the x87 register become ones. -/
def setMm (r : MmReg) (value : BitVec 64) : Exec M Unit :=
  modify fun s => { s with x87 := { s.x87 with
    registers := s.x87.registers.set r (0xffff#16 ++ value) } }

def readMm (src : MmOperand) (count : Nat) : Exec M (BitVec 64) := do
  match src with
  | .reg r => getMm r
  | .mem m => return (readVector (← get).mem (← vectorAddress m .read count false) count).setWidth 64

def execMmx (insn : MmxInsn) : Exec M Unit := do
  -- a conversion from memory uses no MMX register, and so nothing of the x87
  unless insn matches .convertFrom _ _ (.mem _) do checkPending
  let form : VecForm := { vex := false, bytes := 16 }
  match insn with
  | .op op count dst src =>
    let b ← readMm src count
    setMm dst (op.eval64 (← getMm dst) b)
  | .shift kind n dst count =>
    let count ← readMm count 8
    setMm dst (Vec.mapElements n (Vec.shift kind · count.toNat) (← getMm dst))
  | .move dst src =>
    let value ← readMm src 8
    match dst with
    | .reg r => setMm r value
    | .mem m => writeVecMemory m 8 false (value.setWidth 512)
  | .fromGeneral w dst src => setMm dst ((← readOperand w src).setWidth 64)
  | .toGeneral w dst src => writeOperand w dst ((← getMm src).setWidth _)
  | .insertWord to dst src =>
    let new ← readOperand .b16 src
    let old ← getMm dst
    setMm dst (Vec.build 64 16 4 fun i => if i = to then new else Vec.element 16 old i)
  | .extractWord first dst src =>
    setReg .b64 dst ((Vec.element 16 (← getMm src) first).setWidth 64)
  | .signs dst src => setReg .b64 dst (Vec.signs 8 8 (← getMm src))
  | .fromVector dst src => setMm dst ((← getVec src).setWidth 64)
  | .toVector dst src => setVec form dst ((← getMm src).setWidth 512)
  | .convertTo source truncating dst src =>
    let c ← floatControl form
    let c := if truncating then { c with rounding := .towardZero } else c
    let x ← readVec src (source.width / 4) (source.width = 64)
    let value ← finishFloat form <| (List.range 2).map fun i =>
      (i, Fp.toInteger source c c.rounding true 32 (Vec.element _ x i))
    setMm dst (value.setWidth 64)
  | .convertFrom target dst src =>
    let c ← floatControl form
    let x ← readMm src 8
    let value ← finishFloat form <| (List.range 2).map fun i =>
      (i, Fp.ofInteger target c (Vec.element 32 x i).toInt)
    let old ← getVec dst
    setVec form dst (lowElement (2 * target.width) old value)
  | .maskedStore address src mask =>
    let value := (← getMm src).setWidth 512
    let mask ← getMm mask
    let selected := (List.range 8).filter fun i => (Vec.element 8 mask i).msb
    checkOperand address .write 8
    let addresses ← selected.mapM fun i => return (i, ← elementAddress address .write 8 i)
    for (i, a) in addresses do
      modify fun s => { s with mem := writeVector s.mem a (value >>> (8 * i)) 1 }
  | .empty => pure ()
  match insn with
  | .empty => enterMmx 0
  -- there is no MMX register to enter the state for
  | .convertFrom _ _ (.mem _) => pure ()
  | _ => enterMmx

def execMask (insn : MaskInsn) : Exec M Unit := do
  let s ← get
  let low (w : Nat) (k : MaskReg) : BitVec 64 := s.opmask[k] &&& (BitVec.ofNat 64 (2 ^ w - 1))
  let put (w : Nat) (dst : MaskReg) (value : BitVec 64) : Exec M Unit :=
    setMask dst (value &&& BitVec.ofNat 64 (2 ^ w - 1))
  match insn with
  | .binary op w dst a b =>
    let (x, y) := (low w a, low w b)
    put w dst <| match op with
      | .and => x &&& y | .andn => ~~~x &&& y | .or => x ||| y | .xnor => ~~~(x ^^^ y)
      | .xor => x ^^^ y | .add => x + y
      | .unpack => low (w / 2) a <<< (w / 2) ||| low (w / 2) b
  | .not w dst src => put w dst (~~~low w src)
  | .shift left w count dst src =>
    put w dst (if left then low w src <<< count else low w src >>> count)
  | .test both w a b =>
    let (x, y) := (low w a, low w b)
    let (zf, cf) := if both then (x &&& y == 0, ~~~x &&& y == 0)
      else (x ||| y == 0, x ||| y == BitVec.ofNat 64 (2 ^ w - 1))
    setFlags { (← getFlags) with
      zf := some zf, cf := some cf, of := some false, sf := some false, af := some false
      pf := some false }
  | .move w dst src => setMask dst (low w.bits src)
  | .fromGeneral w dst src => setMask dst ((← readOperand w src).setWidth 64)
  | .toGeneral w dst src =>
    match dst with
    | .mem _ => writeOperand w dst ((low w.bits src).setWidth _)
    | _ => writeOperand .b64 dst ((low w.bits src).setWidth _)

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
  | .cmpxchgPair w m => do
    let size := 2 * w.bytes
    -- only the wide one has to be aligned
    let a ← vectorAddress m .write size (w = .b64)
    let s ← get
    let old := (readVector s.mem a size).setWidth (2 * w.bits)
    let expected := (← getReg w .rdx).setWidth (2 * w.bits) <<< w.bits |||
      (← getReg w .rax).setWidth (2 * w.bits)
    let new := (← getReg w .rcx).setWidth (2 * w.bits) <<< w.bits |||
      (← getReg w .rbx).setWidth (2 * w.bits)
    let equal : Bool := old = expected
    modify fun s => { s with
      mem := writeVector s.mem a ((if equal then new else old).setWidth 512) size }
    setFlags { (← getFlags) with zf := some equal }
    if !equal then
      setReg w .rax (old.setWidth _)
      setReg w .rdx ((old >>> w.bits).setWidth _)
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
      ||| bitAt f.nt 14 ||| bitAt f.id 21 ||| bitAt f.ac 18
    pushValue w (value.setWidth _)
  | .popf w => do
    loadFlags w ((← popValue w).setWidth 64)
  | .leave w => do
    let frame := (← get).reg .rbp
    setRsp frame
    setReg w .rbp (← popValue w)
  | .enter w size level => do
    pushValue w (← getReg w .rbp)
    let frame := (← get).reg .rsp
    afterEffect "what an enter has pushed that faults" do
      if level > 0 then
        -- the frame pointers of the levels outside, then this one's
        for i in List.range (level - 1) do
          let a ← stackAddress ((← get).reg .rbp - BitVec.ofNat 64 ((i + 1) * w.bytes))
          pushValue w (← load .ss w a)
        pushValue w (frame.setWidth _)
      setReg w .rbp (frame.setWidth _)
      let bottom ← stackAddress ((← get).reg .rsp - size)
      -- the new top has to be writable
      discard <| checkAccess .ss .write bottom 1
      setRsp bottom
  | .pushAll w => do
    let old := (← get).reg .rsp
    pushValue w (← getReg w .rax)
    afterEffect "what a pusha has pushed that faults" do
      for r in [Reg.rcx, .rdx, .rbx, .rsp, .rbp, .rsi, .rdi] do
        let value ← getReg w r
        pushValue w (if r = .rsp then old.setWidth _ else value)
  | .popAll w => do
    setReg w .rdi (← popValue w)
    afterEffect "the registers a popa has loaded that faults" do
      for r in [Reg.rsi, .rbp, .rsp, .rbx, .rdx, .rcx, .rax] do
        let value ← popValue w
        if r ≠ .rsp then setReg w r value
  | .bound w index m => do
    let (segment, a) ← addressOf m
    let i ← getReg w index
    -- an index below the lower bound is #BR even where the upper one cannot be read
    if i.slt (← load segment w a) then raise .bound
    if (← load segment w (a + BitVec.ofNat 64 w.bytes)).slt i then raise .bound
  | .into => do if ← known (← getFlags).of "OF" then raise .overflow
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
    discard <| callTarget w (next + offset)
    pushValue w (next.setWidth _)
    branch w (next + offset)
  | .callIndirect w target => do
    let destination := (← readOperand w target).setWidth 64
    -- The SDM raises #GP before the push, AMD's processors after it, and the recorded Intel one
    -- leaves the return address below an unchanged rsp.
    if (← get).mode = .long64 && !canonical destination then
      unspecified "call to a non-canonical address"
    discard <| callTarget w destination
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
    setReg .b8 .rax (← load (segment.getD .ds) .b8 a)
  | .bcd op => execBcd op
  | .vector form insn => execVector form insn
  | .mask insn => execMask insn
  | .mmx insn => execMmx insn
  | .x87 opcode insn => execX87 start opcode insn
  | .state insn => execState insn
  | .segment insn => execSegment insn
  | .nop => pure ()
  -- privileged; the recorder uses it to end a case
  | .hlt => raise (.protection 0)
  | .int3 => raise .breakpoint
  | .ud2 => raise .invalidOpcode

/-! ### Gathers and scatters

They go through their elements from the lowest, and one that faults leaves what it has done, with
the mask saying what is left. So they are not of `Exec`, whose stops have no state. -/

/-- The state after the elements that went well, how many those are, and what stopped the next. -/
def perElement (one : Nat → Exec M Unit) : List Nat → State M → State M × Nat × Option Stop
  | [], s => (s, 0, none)
  | i :: rest, s =>
    match (one i).run s with
    | .ok ((), s) => let (s, done, stop) := perElement one rest s; (s, done + 1, stop)
    | .error stop => (s, 0, some stop)

/-- The address of element `i`, by `indexBits` bits of `indices`. -/
def indexedAddress (m : MemOperand) (access : Access) (n indexBits i : Nat)
    (indices : BitVec 512) : Exec M Address :=
  let index := (Vec.element indexBits indices i).signExtend 64
  vectorAddress { m with displacement := m.displacement + index <<< m.scale } access (n / 8) false
    (alignment := 1)

/-- Element `i` of `old` replaced. -/
def replaceElement (n i : Nat) (old value : BitVec 512) : BitVec 512 :=
  old &&& ~~~((BitVec.twoPow 512 n - 1) <<< (n * i)) ||| value <<< (n * i)

def lowBits (count : Nat) (value : BitVec 512) : BitVec 512 :=
  value &&& (BitVec.twoPow 512 count - 1)

def execGather (form : VecForm) (n indexBits : Nat) (opmask : Bool) (dst mask : VecReg)
    (src : MemOperand) (index : VecReg) (s : State M) : State M × Option Stop :=
  let count := 8 * form.bytes / max n indexBits
  let selects (i : Nat) : Bool :=
    if opmask then form.selects s i else (Vec.element n s.vec[mask] i).msb
  -- the mask register as the SDM has it: a sign for each element, and nothing above them
  let signs := Vec.build 512 n count fun i => if selects i then -1 else 0
  -- a fault leaves what the vector has above them, of which only all ones were measured
  let signs := signs |||
    (lowBits (8 * form.bytes) s.vec[mask] &&& ~~~lowBits (count * n) (BitVec.allOnes 512))
  let start := if opmask then s else { s with vec := s.vec.set mask signs }
  let (after, done, stop) := perElement (fun i => do
    let a ← indexedAddress src .read n indexBits i s.vec[index]
    modify fun s =>
      let value := replaceElement n i s.vec[dst] (readVector s.mem a (n / 8))
      if opmask then
        { s with vec := s.vec.set dst value
                 opmask := s.opmask.set form.mask
                   (s.opmask[form.mask] &&& ~~~BitVec.twoPow 64 i) }
      else { s with vec := (s.vec.set dst value).set mask (replaceElement n i s.vec[mask] 0) })
    ((List.range count).filter selects) start
  let clearedFrom (bits : Nat) := after.vec.set dst (lowBits bits after.vec[dst])
  match stop with
  -- once an element is done a fault has cleared the register above the vector, which can be longer
  -- than the result
  | some _ => (if done = 0 then after else { after with vec := clearedFrom (8 * form.bytes) }, stop)
  | none =>
    let cleared := clearedFrom (count * n)
    if opmask then ({ after with vec := cleared, opmask := after.opmask.set form.mask 0 }, none)
    else ({ after with vec := cleared.set mask 0 }, none)

def execScatter (form : VecForm) (n indexBits : Nat) (dst : MemOperand) (index src : VecReg)
    (s : State M) : State M × Option Stop :=
  let count := 8 * form.bytes / max n indexBits
  let (after, _, stop) := perElement (fun i => do
    let a ← indexedAddress dst .write n indexBits i s.vec[index]
    modify fun s => { s with
      mem := writeVector s.mem a (s.vec[src] >>> (n * i)) (n / 8)
      opmask := s.opmask.set form.mask (s.opmask[form.mask] &&& ~~~BitVec.twoPow 64 i) })
    ((List.range count).filter (form.selects s)) s
  if stop.isSome then (after, stop)
  else ({ after with opmask := after.opmask.set form.mask 0 }, none)

/-- An instruction at `start` on the state it leaves; one that stops has changed nothing, unless it
is made of elements. -/
def perform (start : Address) (insn : Insn) (s : State M) : State M × Option Stop :=
  match insn with
  | .vector form (.gather n indexBits opmask dst mask src index) =>
    execGather form n indexBits opmask dst mask src index s
  | .vector form (.scatter n indexBits dst index src) => execScatter form n indexBits dst index src s
  | .vector form (.convert source target rounding (.mem _) src) =>
    match (exec start insn).run s with
    | .ok ((), after) => (after, none)
    | .error stop =>
      -- the conversion has reported its exceptions when its store faults
      match (exec start (.vector form (.convert source target rounding (.reg 0) src))).run s, stop with
      | .ok ((), after), .exception _ => ({ s with mxcsr := after.mxcsr }, some stop)
      | _, _ => (s, some stop)
  | _ => match (exec start insn).run s with
    | .ok ((), after) => (after, none)
    | .error stop => (s, some stop)

/-! ### Fetch -/

def maxInsnBytes : Nat := 15

/-- The bytes at `a` that can be fetched, at most `count`. -/
def fetchable (m : M) (a : Address) : (count : Nat) → List UInt8
  | 0 => []
  | n + 1 =>
    if canonical a ∧ Memory.permission m a .fetch = .allowed then
      ⟨(Memory.read m a)⟩ :: fetchable m (a + 1) n
    else []

/-- Where the next instruction is, and how many bytes of it there may be before the end of the code
segment. -/
def State.codeWindow (s : State M) : Address × Nat :=
  match s.mode with
  | .long64 => (s.rip, maxInsnBytes)
  | _ =>
    let cs := s.segment .cs
    (lowHalf (cs.base + s.rip), min maxInsnBytes (cs.limit.toNat + 1 - s.rip.toNat))

/-- What an instruction that runs past the fetchable bytes raises. -/
def fetchFault (m : M) (a : Address) (window available : Nat) : Exception :=
  let next := a + BitVec.ofNat 64 available
  if available ≥ window ∨ !canonical next then .protection 0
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
  | .breakpoint | .overflow => { s with rip := next, resume := none }
  | .floatingPoint raised =>
    { s with mxcsr := s.mxcsr ||| raised.setWidth 32, flags := s.resume.getD s.flags, resume := none }
  | _ => { s with flags := s.resume.getD s.flags, resume := none }

/-- Runs a decoded instruction of `size` bytes, to which rip points. -/
def execute (s : State M) (insn : Insn) (size : Nat) : Result M :=
  let next := s.rip + BitVec.ofNat 64 size
  let next := if s.mode = .long64 then next else Width.b32.truncate next
  match perform s.rip insn { s with rip := next } with
  -- a repeated cmps or scas goes on only while rip stays at it
  | (after, none) => .next (if after.rip = s.rip then after else { after with resume := none })
  | (after, some (.exception e)) => .exception e (atException e { after with rip := s.rip } next)
  | (_, some (.notModelled what)) => .notModelled what
  | (_, some (.unspecified what)) => .unspecified what

def step (s : State M) : Result M :=
  let (a, window) := s.codeWindow
  let bytes := fetchable s.mem a window
  let fault (e : Exception) := Result.exception e (atException e s s.rip)
  match decode s.mode bytes with
  | .error .needMore => fault (fetchFault s.mem a window bytes.length)
  | .error .undefined => fault .invalidOpcode
  | .error (.notModelled what) => .notModelled what
  | .ok (insn, size) => execute s insn size

end X86
