import X86.Operands

/-!
The x87 instructions (SDM vol. 1, chapter 8): the register stack, the status word, and what each
instruction does with an exception, masked or not.

An exception that is not masked does not stop its instruction. It sets ES, and the next instruction
that waits raises #MF.
-/

namespace X86

variable {M : Type} [Memory M]

open Fp (Exceptions invalid denormal divideByZero overflow underflow inexact)

namespace Status

def stackFault : BitVec 16 := 0x0040
/-- ES, and B, which is a copy of it. -/
def errorSummary : BitVec 16 := 0x8080
def c0 : BitVec 16 := 0x0100
def c1 : BitVec 16 := 0x0200
def c2 : BitVec 16 := 0x0400
def c3 : BitVec 16 := 0x4000
def top : BitVec 16 := 0x3800

end Status

/-! ### The stack -/

namespace X87

/-- What fninit leaves. It does not touch the registers, only empties them. -/
def initialized (x : X87) : X87 :=
  { control := 0x37f, status := 0, valid := 0, registers := x.registers
    openRegisters := x.openRegisters }

def top (x : X87) : Nat := x.status.toNat >>> 11 % 8
/-- The number of ST(i), where ST(-1) is what a push fills. -/
def number (x : X87) (i : Int) : Fin 8 := Fin.ofNat 8 ((x.top + i) % 8).toNat
def isEmpty (x : X87) (i : Int) : Bool := !x.valid.getLsbD (x.number i)
def get (x : X87) (i : Int) : Extended := x.registers[x.number i]

def bitOf (n : Fin 8) : BitVec 8 := BitVec.twoPow 8 n

def setTop (x : X87) (top : Nat) : X87 :=
  { x with status := x.status &&& ~~~Status.top ||| BitVec.ofNat 16 ((top % 8) <<< 11) }

/-- `none` is a result that the manuals leave open. -/
def set (x : X87) (i : Int) (value : Option Extended) : X87 :=
  let n := x.number i
  { x with
    registers := x.registers.set n (value.getD 0)
    valid := x.valid ||| bitOf n
    openRegisters := match value with
      | some _ => x.openRegisters &&& ~~~bitOf n
      | none => x.openRegisters ||| bitOf n }

def push (x : X87) (value : Option Extended) : X87 := (x.set (-1) value).setTop (x.top + 7)
def free (x : X87) (i : Int) : X87 := { x with valid := x.valid &&& ~~~bitOf (x.number i) }
def pop (x : X87) : X87 := (x.free 0).setTop (x.top + 1)

/-- Bits of the status word that are certain now. -/
def setStatus (x : X87) (mask value : BitVec 16) : X87 :=
  { x with status := x.status &&& ~~~mask ||| value &&& mask, openStatus := x.openStatus &&& ~~~mask }

/-- ES and B say whether an exception flag is set that the control word does not mask. -/
def summarize (x : X87) : X87 :=
  let pending := x.status &&& ~~~x.control &&& 0x3f#16 ≠ 0
  x.setStatus Status.errorSummary (if pending then Status.errorSummary else 0)

/-- The two bits of a register in the full tag word: a number, zero, anything else, or empty. -/
def tag (x : X87) (n : Fin 8) : Nat :=
  if !x.valid.getLsbD n then 3
  else match Extended.classOf x.registers[n] with
    | .normal => 0
    | .zero => 1
    | _ => 2

def tagWord (x : X87) : Nat := (List.finRange 8).foldl (fun word n => word + x.tag n <<< (2 * n.val)) 0

end X87

def modifyX87 (f : X87 → X87) : Exec M Unit := modify fun s => { s with x87 := f s.x87 }

def x87Control : Exec M Extended.Control := return .ofWord (← get).x87.control

/-- The status word for an instruction that shows it. -/
def knownStatus : Exec M (BitVec 16) := do
  let x := (← get).x87
  if x.openStatus ≠ 0 then unspecified "x87 status bits"
  return x.status

/-- ST(i), or nothing if it is empty. -/
def stackOperand (i : Nat) : Exec M (Option Extended) := do
  let x := (← get).x87
  if x.isEmpty i then return none
  if x.openRegisters.getLsbD (x.number i) then unspecified "x87 approximation"
  return some (x.get i)

/-- Raised before an instruction that waits, for what an earlier one has done. -/
def checkPending : Exec M Unit := do
  if (← get).x87.status &&& Status.errorSummary ≠ 0 then raise .x87

/-- Bits of the status word that the manuals leave undefined and that no rule was found for. -/
def openStatusBits (mask : BitVec 16) : Exec M Unit :=
  modifyX87 fun x => { x with openStatus := x.openStatus ||| mask }

/-- C0, C2 and C3 (those in `mask`) after an instruction that leaves them undefined. -/
def forgetCodes (mask : BitVec 16 := Status.c0 ||| Status.c2 ||| Status.c3) : Exec M Unit :=
  modify fun s =>
    if s.processor.keepsConditionCodes then s
    else { s with x87 := { s.x87 with openStatus := s.x87.openStatus ||| mask } }

/-! ### Exceptions -/

/-- What an instruction reports. -/
structure X87Report where
  exceptions : Exceptions := 0
  stackFault : Bool := false
  /-- C1: that rounding made the result larger, or in a stack fault that it was an overflow.
  `none` leaves the bit alone. -/
  c1 : Option Bool := some false

def X87Report.ofOutcome {w : Nat} (r : Extended.Outcome w) : X87Report :=
  { exceptions := r.exceptions, c1 := some r.up }

def noExceptions : X87Report := { exceptions := 0 }
/-- An empty register as an operand. -/
def stackUnderflow : X87Report := { exceptions := invalid, stackFault := true }
/-- A push onto one that is not. -/
def stackOverflow : X87Report := { exceptions := invalid, stackFault := true, c1 := some true }

/-- The exceptions that are found before there is a result: without a mask there is none. -/
def beforeResult : Exceptions := invalid ||| denormal ||| divideByZero

def X87Report.unmasked (r : X87Report) (c : Extended.Control) : Exceptions :=
  r.exceptions &&& ~~~c.masked

def X87Report.proceeds (r : X87Report) (c : Extended.Control) : Bool :=
  r.unmasked c &&& beforeResult = 0

/-- A store does not happen after an unmasked overflow or underflow either. -/
def X87Report.stores (r : X87Report) (c : Extended.Control) : Bool :=
  r.unmasked c &&& (beforeResult ||| overflow ||| underflow) = 0

/-- What is left of a report if an exception stops the instruction: it has not rounded, and C1 only
says which stack fault there was. -/
def X87Report.beforeRounding (r : X87Report) (c : Extended.Control) : X87Report :=
  if r.proceeds c then r
  else { r with exceptions := r.exceptions &&& beforeResult
                c1 := if r.stackFault then r.c1 else r.c1.map fun _ => false }

def report (r : X87Report) : Exec M Unit := modifyX87 fun x =>
  let flags := r.exceptions.setWidth 16 ||| if r.stackFault then Status.stackFault else 0
  let x := x.setStatus flags flags
  let x := match r.c1 with
    | some up => x.setStatus Status.c1 (if up then Status.c1 else 0)
    | none => x
  x.summarize

/-- The pointers after an instruction that is not a control instruction. -/
def recordPointers (start : Address) (opcode : BitVec 11) (data : Option Address)
    (exceptionPending : Bool) : Exec M Unit := modify fun s =>
  let all := exceptionPending || !s.processor.pointersAtExceptions
  let known := s.x87.pointers.isSome || (all && data.isSome)
  let old := s.x87.pointers.getD {}
  let new := { old with instruction := start }
  let new := if all then { new with opcode, data := data.getD old.data } else new
  { s with x87 := { s.x87 with pointers := if known then some new else none } }

/-! ### Operands -/

/-- An operand with whether it was denormal in memory, and its address. -/
def readX87 (src : X87Operand) : Exec M (Option (Extended × Bool) × Option Address) := do
  match src with
  | .st i => return ((← stackOperand i).map (·, false), none)
  | .zero => return (some (Extended.zero false, false), none)
  | .float f m =>
    let a ← vectorAddress m .read (f.width / 8) false
    return (some (Extended.ofFloat f ((readVector (← get).mem a (f.width / 8)).setWidth _)),
      some (← offsetOf m))
  | .integer w m => return (some (Extended.ofInt (← readOperand w (.mem m)).toInt, false),
      some (← offsetOf m))

/-- The ten bytes of an 80-bit operand, and where they are. -/
def readTen (m : MemOperand) : Exec M (BitVec 80 × Option Address) := do
  let a ← vectorAddress m .read 10 false
  return ((readVector (← get).mem a 10).setWidth 80, some (← offsetOf m))

def writeX87 (m : MemOperand) {w : Nat} (value : BitVec w) : Exec M Unit := do
  let a ← if w = 80 then do
      -- a store of the significand and one of the rest, the first of which stays if the other faults
      let (segment, offset) ← addressOf m
      let a ← linearAddress segment .write offset 10
      checkAlignment a 8
      checkPages .write a 8
      afterEffect "a store of 80 bits that faults in the second part" <| checkPages .write (a + 8) 2
      pure a
    else vectorAddress m .write (w / 8) false
  modify fun s => { s with mem := writeVector s.mem a (value.setWidth 512) (w / 8) }

/-! ### Instructions -/

/-- Pushes a value unless the stack is full. A denormal operand does not stop a load, even without a
mask. -/
def pushResult (value : Extended) (r : X87Report) : Exec M X87Report := do
  let full := !(← get).x87.isEmpty (-1)
  -- an empty source is reported before the full stack
  let (value, r) := if full && !r.stackFault then (Extended.indefinite, stackOverflow) else (value, r)
  if r.unmasked (← x87Control) &&& invalid = 0 then modifyX87 (·.push (some value))
  forgetCodes
  return r

/-- Replaces ST(0) with a function of it. -/
def replaceTop (f : Extended.Control → Extended → Extended.Outcome 80) : Exec M X87Report := do
  let c ← x87Control
  let (value, r) := match ← stackOperand 0 with
    | some a => let o := f c a; (o.value, X87Report.ofOutcome o)
    | none => (Extended.indefinite, stackUnderflow)
  if r.proceeds c then modifyX87 (·.set 0 (some value))
  forgetCodes
  return r

/-- Stores what `f` makes of ST(0), or `missing` if it is empty. -/
def storeTop {w : Nat} (m : MemOperand) (pop : Bool) (missing : BitVec w)
    (f : Extended.Control → Extended → Extended.Outcome w) : Exec M X87Report := do
  let c ← x87Control
  let (value, r) := match ← stackOperand 0 with
    | some a => let o := f c a; (o.value, X87Report.ofOutcome o)
    | none => (missing, stackUnderflow)
  if r.stores c then
    writeX87 m value
    if pop then modifyX87 X87.pop
  forgetCodes
  -- nothing was rounded into memory, and only what kept it out is reported
  return if r.stores c then r
    else { r with exceptions := r.exceptions &&& ~~~Fp.inexact
                  c1 := r.c1.map (· && r.stackFault) }

/-- The order as C3, C2 and C0, which are where sahf has ZF, PF and CF. -/
def orderCodes : Fp.Order → BitVec 16
  | .unordered => Status.c3 ||| Status.c2 ||| Status.c0
  | .less => Status.c0
  | .equal => Status.c3
  | .greater => 0

def compareWith (quiet : Bool) (b : Option (Extended × Bool)) : Exec M (Fp.Order × X87Report) := do
  match ← stackOperand 0, b with
  | some a, some (b, loadedDenormal) =>
    let (order, exceptions) := Extended.compare quiet loadedDenormal a b
    return (order, { exceptions })
  | _, _ => return (.unordered, stackUnderflow)

/-- fsin and the others. A result that is up to the processor is left open, with the bits of the
status word that go with it. -/
def execApproximation (f : X87Function) : Exec M X87Report := do
  let c ← x87Control
  let binary := f matches .atan | .yl2x | .yl2xp1
  let pushes := f matches .sincos | .tan
  let ranged := f matches .sin | .cos | .sincos | .tan
  let x ← stackOperand 0
  let y ← if binary then stackOperand 1 else pure x
  let full := pushes && !(← get).x87.isEmpty (-1)
  let finish (value second : Option Extended) : Exec M Unit :=
    modifyX87 fun x87 =>
      if binary then (x87.set 1 value).pop
      else if pushes then (x87.set 0 value).push second
      else x87.set 0 value
  let codes (c2 : Bool) : Exec M Unit := do
    if ranged then
      modifyX87 (·.setStatus Status.c2 (if c2 then Status.c2 else 0))
      forgetCodes (Status.c0 ||| Status.c3)
    else forgetCodes
  let result : Extended.Approximation := match x, y with
    | some x, some y =>
      if full then .known { value := Extended.indefinite } Extended.indefinite
      else match f with
        | .f2xm1 => Extended.powerLessOne x
        | .sin => Extended.trigonometric x x Extended.one
        | .cos => Extended.trigonometric x Extended.one Extended.one
        | .sincos => Extended.trigonometric x x Extended.one
        | .tan => Extended.trigonometric x x Extended.one
        | .atan => Extended.arctangent x y
        | .yl2x => Extended.timesLogarithm x y
        | .yl2xp1 => Extended.timesLogarithmPlusOne x y
    | _, _ => .known { value := Extended.indefinite } Extended.indefinite
  match result with
  | .known o second =>
    let r := if x.isNone || y.isNone then stackUnderflow
      else if full then stackOverflow else .ofOutcome o
    if r.proceeds c then
      finish (some o.value) (some second)
      codes false
    return r
  | .outOfRange exceptions =>
    codes true
    return { exceptions }
  | .open certain possible =>
    let r : X87Report := { exceptions := certain &&& ~~~inexact }
    if !r.proceeds c then return r
    if ~~~c.masked &&& possible ≠ 0 then
      unspecified "unmasked exceptions of an x87 approximation"
    finish none none
    if f matches .tan then modifyX87 (·.set 0 (some Extended.one))
    codes false
    modifyX87 fun x87 =>
      let flags := (~~~certain &&& possible).setWidth 16 &&& ~~~x87.status
      { x87 with openStatus := x87.openStatus ||| flags ||| Status.c1 }
    return { exceptions := certain, c1 := none }

/-- The instructions whose place and operand the x87 records. -/
def execX87Operation (insn : X87Insn) : Exec M (X87Report × Option Address) := do
  let c ← x87Control
  let noAddress (r : X87Report) : X87Report × Option Address := (r, none)
  match insn with
  | .arithmetic op reversed dst src pop =>
    let (b, address) ← readX87 src
    let (value, r) := match ← stackOperand dst, b with
      | some a, some (b, loadedDenormal) =>
        let (a, b) := if reversed then (b, a) else (a, b)
        let o := Extended.arithmetic c op loadedDenormal a b
        (o.value, X87Report.ofOutcome o)
      | _, _ => (Extended.indefinite, stackUnderflow)
    if r.proceeds c then
      modifyX87 fun x => let x := x.set dst.val (some value); if pop then x.pop else x
    forgetCodes
    return (r, address)
  | .compare quiet src pops =>
    let (b, address) ← readX87 src
    let (order, r) ← compareWith quiet b
    if r.proceeds c then
      modifyX87 fun x =>
        let x := x.setStatus (Status.c0 ||| Status.c2 ||| Status.c3) (orderCodes order)
        pops.repeat X87.pop x
    -- the processors measured set them after some of the exceptions that stop it
    else openStatusBits (Status.c0 ||| Status.c2 ||| Status.c3)
    return (r, address)
  | .compareFlags quiet i pop =>
    let (order, r) ← compareWith quiet ((← stackOperand i).map (·, false))
    if r.proceeds c then
      let codes := orderCodes order
      setFlags { (← getFlags) with
        zf := some (codes &&& Status.c3 ≠ 0), pf := some (codes &&& Status.c2 ≠ 0)
        cf := some (codes &&& Status.c0 ≠ 0), of := some false, sf := some false, af := some false }
      if pop then modifyX87 X87.pop
    if r.stackFault then return noAddress r
    -- the manuals clear C1, and the processors measured leave it alone
    modifyX87 fun x => { x with openStatus := x.openStatus ||| Status.c1 }
    return noAddress { r with c1 := none }
  | .load src =>
    let (value, address) ← match src with
      | .float f m => do
        let a ← vectorAddress m .read (f.width / 8) false
        let o := Extended.load f ((readVector (← get).mem a (f.width / 8)).setWidth _)
        pure (some (o.value, X87Report.ofOutcome o), some (← offsetOf m))
      | _ => do
        let (value, address) ← readX87 src
        pure (value.map fun (value, _) => (value, noExceptions), address)
    let (value, r) := value.getD (Extended.indefinite, stackUnderflow)
    return (← pushResult value r, address)
  | .loadConstant index => return noAddress (← pushResult (Extended.constant c.rounding index) noExceptions)
  | .loadExtended m =>
    let (value, address) ← readTen m
    return (← pushResult value noExceptions, address)
  | .loadDecimal m =>
    let (value, address) ← readTen m
    let some value := Extended.ofDecimal value | unspecified "fbld of no decimal digit"
    return (← pushResult value noExceptions, address)
  | .storeExtended m =>
    return (← storeTop m true Extended.indefinite fun _ value => { value }, some (← offsetOf m))
  | .storeDecimal m =>
    let r ← storeTop m true Extended.decimalIndefinite fun c a => Extended.toDecimal c.rounding a
    return (r, some (← offsetOf m))
  | .storeFloat f m pop =>
    return (← storeTop m pop (Fp.defaultNaN f) (Extended.store f), some (← offsetOf m))
  | .storeInteger w truncating m pop =>
    let r ← storeTop m pop (BitVec.intMin w.bits) fun c a =>
      Extended.toInteger (if truncating then .towardZero else c.rounding) w.bits a
    return (r, some (← offsetOf m))
  | .storeRegister i pop =>
    let (value, r) := match ← stackOperand 0 with
      | some value => (value, noExceptions)
      | none => (Extended.indefinite, stackUnderflow)
    if r.proceeds c then
      modifyX87 fun x => let x := x.set i.val (some value); if pop then x.pop else x
    forgetCodes
    return noAddress r
  | .moveRegister i =>
    let value ← stackOperand 0
    modifyX87 fun x => (match value with | some _ => x.set i.val value | none => x.free i.val).pop
    forgetCodes
    return noAddress noExceptions
  | .exchange i =>
    let a ← stackOperand 0
    let b ← stackOperand i
    let r := if a.isNone || b.isNone then stackUnderflow else noExceptions
    if r.proceeds c then
      modifyX87 fun x =>
        (x.set 0 (some (b.getD Extended.indefinite))).set i.val (some (a.getD Extended.indefinite))
    forgetCodes
    return noAddress r
  | .conditionalMove condition' i =>
    let a ← stackOperand 0
    let b ← stackOperand i
    let moves ← condition condition'
    forgetCodes
    if a.isNone || b.isNone then
      if stackUnderflow.proceeds c then modifyX87 (·.set 0 (some Extended.indefinite))
      return noAddress stackUnderflow
    if moves then modifyX87 (·.set 0 b)
    return noAddress { c1 := none }
  -- these two are on the sign bit alone, of any encoding
  | .changeSign => return noAddress (← replaceTop fun _ a => { value := Extended.negate a })
  | .absolute => return noAddress (← replaceTop fun _ a =>
      { value := a &&& ~~~BitVec.twoPow 80 79 })
  | .sqrt => return noAddress (← replaceTop Extended.sqrt)
  | .roundToIntegral => return noAddress (← replaceTop Extended.roundToIntegral)
  | .scale =>
    let (value, r) := match ← stackOperand 0, ← stackOperand 1 with
      | some a, some b => let o := Extended.scale c a b; (o.value, X87Report.ofOutcome o)
      | _, _ => (Extended.indefinite, stackUnderflow)
    if r.proceeds c then modifyX87 (·.set 0 (some value))
    forgetCodes
    return noAddress r
  | .extract =>
    let a ← stackOperand 0
    let full := !(← get).x87.isEmpty (-1)
    let (exponent, significand, r) := match a, full with
      | some a, false =>
        let (o, significand) := Extended.extract a
        (o.value, significand, X87Report.ofOutcome o)
      | _, _ => (Extended.indefinite, Extended.indefinite,
          if a.isNone then stackUnderflow else stackOverflow)
    if r.proceeds c then
      modifyX87 fun x => (x.set 0 (some exponent)).push (some significand)
    forgetCodes
    return noAddress r
  | .remainder nearest =>
    match ← stackOperand 0, ← stackOperand 1 with
    | some a, some b =>
      match Extended.remainder nearest a b with
      | some (o, quotient) =>
        let r := X87Report.ofOutcome o
        if !r.proceeds c then return noAddress r
        if Extended.valueOf o.value matches .nan _ then
          -- there is no quotient to have bits
          modifyX87 fun x => (x.set 0 (some o.value)).setStatus Status.c2 0
          openStatusBits (Status.c0 ||| Status.c3)
          return noAddress r
        let bit (i : Nat) (code : BitVec 16) := if quotient.testBit i then code else 0
        modifyX87 fun x => (x.set 0 (some o.value)).setStatus
          (Status.c0 ||| Status.c2 ||| Status.c3) (bit 2 Status.c0 ||| bit 1 Status.c3)
        return noAddress { r with c1 := some (quotient.testBit 0) }
      | none =>
        -- C2 says that it is not done; how far it got is up to the processor
        let r : X87Report := { exceptions := Fp.flagIf (Extended.isDenormal a || Extended.isDenormal b)
                                 denormal, c1 := none }
        if !r.proceeds c then return noAddress { r with c1 := some false }
        modifyX87 fun x =>
          let x := (x.set 0 none).setStatus Status.c2 Status.c2
          { x with openStatus := x.openStatus ||| Status.c0 ||| Status.c1 ||| Status.c3 }
        return noAddress r
    | _, _ =>
      if stackUnderflow.proceeds c then
        modifyX87 fun x => (x.set 0 (some Extended.indefinite)).setStatus Status.c2 0
        openStatusBits (Status.c0 ||| Status.c3)
      return noAddress stackUnderflow
  | .examine =>
    let x := (← get).x87
    -- the sign is that of whatever an empty register has
    if x.openRegisters.getLsbD (x.number 0) then unspecified "x87 approximation"
    let codes := if x.isEmpty 0 then Status.c3 ||| Status.c0
      else match Extended.classOf (x.get 0) with
        | .unsupported => 0
        | .nan => Status.c0
        | .normal => Status.c2
        | .infinity => Status.c2 ||| Status.c0
        | .zero => Status.c3
        | .denormal => Status.c3 ||| Status.c2
    modifyX87 (·.setStatus (Status.c0 ||| Status.c2 ||| Status.c3) codes)
    return noAddress { c1 := some (Extended.isNegative (x.get 0)) }
  | .approximate f => return noAddress (← execApproximation f)
  | .free i pop =>
    modifyX87 fun x => let x := x.free i.val; if pop then x.pop else x
    forgetCodes
    openStatusBits Status.c1
    return noAddress { c1 := none }
  | .moveTop up =>
    modifyX87 fun x => x.setTop (x.top + if up then 1 else 7)
    forgetCodes
    return noAddress noExceptions
  | .nop => return noAddress { c1 := none }
  | _ => notModelled "a control instruction"

/-! ### The environment and the registers in memory -/

def readNat (m : M) (a : Address) (count : Nat) : Nat :=
  (List.range count).foldr
    (fun i n => 256 * n + (Memory.read m (a + BitVec.ofNat 64 i)).toNat) 0

def writeNat (m : M) (a : Address) (count value : Nat) : M :=
  (List.range count).foldl
    (fun m i => Memory.write m (a + BitVec.ofNat 64 i) (BitVec.ofNat 8 (value >>> (8 * i)))) m

def knownPointers : Exec M X87Pointers := do
  let s ← get
  if !s.processor.noPointerSelectors then notModelled "x87 pointer selectors"
  let some pointers := s.x87.pointers | unspecified "x87 pointers"
  return pointers

/-- The bits of the control word there are; bit 6 is always set. -/
def controlWord (value : Nat) : BitVec 16 := BitVec.ofNat 16 value &&& 0x1f3f ||| 0x40

def environmentWords : Nat := 7
def registerBytes : Nat := 80

/-- An image's bytes: the seven words, after which fnsave has the registers from ST(0). -/
def environmentImage (w : Width) : Exec M Nat := do
  let x := (← get).x87
  let status ← knownStatus
  let pointers ← knownPointers
  if x.openRegisters &&& x.valid ≠ 0 then unspecified "x87 approximation"
  -- the halves that the 32-bit format does not use are stored as ones
  let reserved := if w = .b16 then 0 else 0xffff0000
  let words := [reserved + x.control.toNat, reserved + status.toNat, reserved + x.tagWord,
    pointers.instruction.toNat, if w = .b16 then 0 else pointers.opcode.toNat <<< 16,
    pointers.data.toNat, reserved]
  return words.foldr (fun word image => word % 2 ^ w.bits + image <<< w.bits) 0

/-- An image of `count` bytes in memory, with its address. -/
def imageAddress (m : MemOperand) (access : Access) (count : Nat) : Exec M Address :=
  vectorAddress m access count false (alignment := if count % 4 = 0 then 4 else 2)

def loadEnvironmentImage (w : Width) (image : Nat) : Exec M Unit := do
  if !(← get).processor.noPointerSelectors then notModelled "x87 pointer selectors"
  let word (i : Nat) := image >>> (i * w.bits) % 2 ^ w.bits
  let tags := word 2
  modifyX87 fun x =>
    { control := controlWord (word 0), status := BitVec.ofNat 16 (word 1)
      -- of the tags only whether a register is empty counts
      valid := (List.finRange 8).foldl
        (fun valid n => if tags >>> (2 * n.val) % 4 = 3 then valid else valid ||| X87.bitOf n) 0
      registers := x.registers, openRegisters := x.openRegisters
      pointers := some
        { instruction := BitVec.ofNat 64 (word 3), data := BitVec.ofNat 64 (word 5)
          opcode := if w = .b16 then 0 else BitVec.ofNat 11 (word 4 >>> 16) } }
  modifyX87 X87.summarize

/-- The registers from ST(0), `stride` bytes apart. -/
def stackImage (x : X87) (stride : Nat) : Nat :=
  (List.range 8).foldr (fun (i : Nat) image => (x.get i).toNat + image <<< (8 * stride)) 0

def loadStackImage (image stride : Nat) : Exec M Unit := modifyX87 fun x =>
  { x with
    openRegisters := 0
    registers := (List.range 8).foldl (init := x.registers) fun registers (i : Nat) =>
      registers.set (x.number i) (BitVec.ofNat 80 (image >>> (8 * stride * i))) }

/-- The control instructions, which leave the pointers alone. -/
def execX87Control (insn : X87Insn) : Exec M Unit := do
  match insn with
  | .wait | .obsolete => pure ()
  | .clearExceptions =>
    modifyX87 fun x =>
      { x with status := x.status &&& 0x7f00, openStatus := x.openStatus &&& 0x7f00 }
  | .initialize => modifyX87 X87.initialized
  | .loadControl m =>
    let value ← readOperand .b16 (.mem m)
    modifyX87 fun x => { x with control := controlWord value.toNat }.summarize
  | .storeControl m => writeOperand .b16 (.mem m) (← get).x87.control
  | .storeStatus dst => writeOperand .b16 dst (← knownStatus)
  | .storeEnvironment w m =>
    let image ← environmentImage w
    let count := environmentWords * w.bytes
    let a ← imageAddress m .write count
    modify fun s => { s with mem := writeNat s.mem a count image }
    -- the image keeps the masks, and what was pending comes back with it
    modifyX87 fun x => { x with control := x.control ||| 0x3f }.summarize
  | .loadEnvironment w m =>
    let count := environmentWords * w.bytes
    let a ← imageAddress m .read count
    loadEnvironmentImage w (readNat (← get).mem a count)
  | .save w m =>
    let environment := environmentWords * w.bytes
    let image ← environmentImage w
    let x := (← get).x87
    if x.openRegisters ≠ 0 then unspecified "x87 approximation"
    let a ← imageAddress m .write (environment + registerBytes)
    modify fun s =>
      { s with mem := writeNat s.mem a (environment + registerBytes)
                 (image + stackImage x 10 <<< (8 * environment)) }
    modifyX87 X87.initialized
  | .restore w m =>
    let environment := environmentWords * w.bytes
    let a ← imageAddress m .read (environment + registerBytes)
    let image := readNat (← get).mem a (environment + registerBytes)
    loadEnvironmentImage w image
    loadStackImage (image >>> (8 * environment)) 10
  | _ => notModelled "not a control instruction"

/-- The instructions that do not wait, with their names' n. -/
def X87Insn.waits : X87Insn → Bool
  | .clearExceptions | .initialize | .obsolete | .storeControl _ | .storeStatus _
  | .storeEnvironment .. | .save .. => false
  | _ => true

def X87Insn.isControl : X87Insn → Bool
  | .wait | .loadControl _ | .loadEnvironment .. | .restore .. => true
  | insn => !insn.waits

def execX87 (start : Address) (opcode : BitVec 11) (insn : X87Insn) : Exec M Unit := do
  if insn.waits then checkPending
  if insn.isControl then return ← execX87Control insn
  let (r, address) ← execX87Operation insn
  report (r.beforeRounding (← x87Control))
  recordPointers start opcode address (r.unmasked (← x87Control) ≠ 0)

end X86
