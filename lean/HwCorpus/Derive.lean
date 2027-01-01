import HwCorpus.Rng

/-! The state a case starts from, derived from its seed and overrides. -/

namespace HwCorpus

def codeBase : Nat := 0x1000200
def scratchBase : Nat := 0x400000
def scratchBytes : Nat := 0x100000
/-- What the seed fills of scratch; the rest starts zero. -/
def seededBytes : Nat := 0x10000
def stackTop : Nat := 0x800000
def stackWindow : Nat := 0x10000

/-- The arithmetic flags, CF PF AF ZF SF OF: all of RFLAGS that a seed or an override sets. -/
def arithmeticFlags : UInt64 := 0x8d5
def zmmCount : Nat := 32
/-- The first of the overrides that give a case segments of its own, and how many there are. -/
def segmentsRegister : UInt8 := 20
def segmentsCount : UInt8 := 10
def rspIndex : Nat := 4

inductive Mode where
  /-- 64-bit code in ring 3. -/
  | long64
  /-- 32-bit code in ring 3, in a compatibility-mode segment. -/
  | compat32
deriving BEq, Repr, Inhabited

structure Override where
  register : UInt8
  value : UInt64
deriving Repr, Inhabited

structure Initial where
  gpr : Array UInt64
  /-- Only the arithmetic flags. -/
  rflags : UInt64
  /-- zmm0 to zmm31, 64 bytes each. -/
  zmm : ByteArray
  opmask : Array UInt64
  /-- The first `seededBytes` of scratch. -/
  scratch : ByteArray
  mxcsr : UInt32
  fcw : UInt16
  mode : Mode
  /-- Whether the case has a mode override. Without one it still ran in ring 3 when recorded. -/
  hasMode : Bool
  /-- A general register some of whose bits the manuals leave undefined, and those bits. -/
  undefinedRegister : Option UInt64 := none
  undefinedBits : UInt64 := 0
  /-- A bit per general register that another processor may answer differently. -/
  processorRegisters : UInt64 := 0
  /-- Where the code is mapped a second time. -/
  codeAlias : Option UInt64 := none
  /-- The segments of a case that has its own, or empty: selectors of cs, ss, ds and es, those of fs
  and gs, then the descriptors of the LDT. -/
  segments : Array UInt64 := #[]

@[inline] def pushU64 (bytes : ByteArray) (v : UInt64) : ByteArray :=
  bytes.push v.toUInt8 |>.push (v >>> 8).toUInt8 |>.push (v >>> 16).toUInt8
    |>.push (v >>> 24).toUInt8 |>.push (v >>> 32).toUInt8 |>.push (v >>> 40).toUInt8
    |>.push (v >>> 48).toUInt8 |>.push (v >>> 56).toUInt8

/-- Appends `count` lanes to `bytes`. -/
def pushLanes : (count : Nat) → (state : UInt64) → (bytes : ByteArray) → ByteArray
  | 0, _, bytes => bytes
  | n + 1, state, bytes =>
    pushLanes n (advance state (laneDraws state)) (pushU64 bytes (lane state))

def afterLanes : (count : Nat) → (state : UInt64) → UInt64
  | 0, state => state
  | n + 1, state => afterLanes n (advance state (laneDraws state))

/-- The state for `seed`. The order of the draws is the format's: 16 general registers, RFLAGS,
32 vector registers of 8 lanes, 8 opmasks, then scratch. rsp is drawn and then replaced. -/
def Initial.derive (seed : UInt64) (overrides : Array Override := #[]) : Except String Initial := do
  let mut state := seed
  let mut gpr := Array.mkEmpty 16
  for _ in [0:16] do
    gpr := gpr.push (interesting state)
    state := advance state (interestingDraws state)
  let mut rflags := draw state 1 &&& arithmeticFlags
  state := advance state 1
  let zmm := pushLanes (zmmCount * 8) state (.emptyWithCapacity (zmmCount * 64))
  state := afterLanes (zmmCount * 8) state
  let mut opmask := Array.mkEmpty 8
  for i in [0:8] do
    opmask := opmask.push (draw state (i.toUInt64 + 1))
  state := advance state 8
  let scratch := pushLanes (seededBytes / 8) state (.emptyWithCapacity seededBytes)
  gpr := gpr.set! rspIndex stackTop.toUInt64
  let mut result : Initial :=
    { gpr, rflags, zmm, opmask, scratch, mxcsr := 0x1f80, fcw := 0x37f, mode := .long64,
      hasMode := false }
  for { register, value } in overrides do
    if register < 16 then
      result := { result with gpr := result.gpr.set! register.toNat value }
    else if register ≥ segmentsRegister && register < segmentsRegister + segmentsCount then
      let all := if result.segments.isEmpty then .replicate segmentsCount.toNat 0 else result.segments
      result := { result with segments := all.set! (register - segmentsRegister).toNat value }
    else match register with
      | 16 => result := { result with rflags := value &&& arithmeticFlags }
      | 17 => result := { result with mxcsr := value.toUInt32 }
      | 18 => result := { result with fcw := value.toUInt16 }
      | 19 => match value with
        | 1 => result := { result with hasMode := true }
        | 2 => result := { result with hasMode := true, mode := .compat32 }
        | _ => throw s!"unknown mode {value}"
      | 40 => result := { result with undefinedRegister := some value }
      | 41 => result := { result with undefinedBits := value }
      | 42 => result := { result with processorRegisters := value }
      | 60 => result := { result with codeAlias := some value }
      | _ => throw s!"unknown override {register}"
  return result

/-- What `runner --derive-hash` prints: FNV-1a of the seeded scratch of seed 1. -/
def pinnedScratchHash : UInt64 := 0x3c68c24cc3ccbf68

def deriveHash : Except String UInt64 := do return fnv (← Initial.derive 1).scratch

/-- The bits of general register `i` at the end of a case that say something of any processor. -/
def Initial.comparedBits (initial : Initial) (i : Nat) : UInt64 :=
  if initial.processorRegisters >>> i.toUInt64 &&& 1 = 1 then 0
  else if initial.undefinedRegister = some i.toUInt64 then ~~~initial.undefinedBits
  else 0xffffffffffffffff

end HwCorpus
