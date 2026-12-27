import HwCorpus.Traces

/-!
The footprints (`footprint.bin`) and fault priorities (`priority.bin`): one instruction with its
operand at many addresses, among pages that are absent, read-only or writable. `write_file` in
`hack/hwcorpus/footprint_host.py` describes the format, `footprint.c` the outcomes. Nothing here
knows any instruction semantics.
-/

namespace HwCorpus

def windowPages : Nat := 8
def pageBytes : Nat := 0x1000
/-- The pages whose protections a sweep sets. -/
def footprintWindow : Nat := scratchBase + 0x40000
def footprintWindowBytes : Nat := windowPages * pageBytes
/-- The page boundary that operands slide across. -/
def footprintBoundary : Nat := footprintWindow + 2 * pageBytes
/-- Form `i` of a group has its code at `codeBase` and this many bytes times `i`. -/
def slotBytes : Nat := 32

structure Sweep where
  /-- Per page: 0 is absent, 1 read-only, 2 writable. -/
  layout : ByteArray
  overrides : Array Override
  /-- The register that varies, or `noSlide`. -/
  slide : UInt8
  start : UInt64
  /-- 0 doubles the start each time. -/
  step : UInt64
  count : Nat
  /-- The overrides of each position, if no register slides. -/
  positions : Array (Array Override)
deriving Inhabited

namespace Sweep

def noSlide : UInt8 := 0xff

def value (s : Sweep) (position : Nat) : UInt64 :=
  if s.step = 0 then s.start <<< position.toUInt64 else s.start + position.toUInt64 * s.step

end Sweep

inductive FaultRip where
  | atInstruction | afterInstruction | elsewhere (rip : UInt64)
deriving Inhabited

inductive FaultAddress where
  | none
  | fromSlide (offset : UInt64)
  | fromBoundary (offset : UInt64)
  | absolute (address : UInt64)
deriving Inhabited

/-- A fault with everything that had changed when it was taken. -/
structure FootprintFault where
  vector : UInt8
  errorCode : UInt32
  rip : FaultRip
  cr2 : FaultAddress
  gpr : Array (Option UInt64)
  rflags : Option UInt32
  mxcsr : Option UInt32
  /-- Control, status and abridged tag words and the registers from the top of the stack. -/
  x87 : Option (UInt16 × UInt16 × UInt8 × Array ByteArray)
  zmm : Array (Option ByteArray)
  opmask : Array (Option UInt64)
  /-- Offsets in the window. -/
  memory : Array (Nat × ByteArray)
deriving Inhabited

namespace Ignored
/-- What a result is recorded for and not held to: all of it, cr2, the state at the fault, or which
bytes are written. -/
def all : Nat := 0
def cr2 : Nat := 1
def state : Nat := 2
def written : Nat := 3
end Ignored

structure SweepResult where
  sweep : Nat
  ignored : UInt8
  reason : String
  /-- How many positions in a row have an outcome, by number. -/
  runs : Array (Nat × Nat)
deriving Inhabited

structure FootprintForm where
  name : String
  source : String
  code : ByteArray
  overrides : Array Override
  /-- Whether the window starts as zeros and not as the pattern. -/
  zeroed : Bool
  ignored : UInt8
  /-- Offsets from the sliding register, two's complement, with lengths. -/
  written : Array (UInt64 × Nat)
  profile : Array SweepResult

structure FootprintFile where
  base : Array Override
  sweeps : Array Sweep
  /-- `none` is that the instruction completed. -/
  outcomes : Array (Option FootprintFault)
  groups : Array (String × Array FootprintForm)

/-! ### Parsing -/

open Reader

def isFootprints (file : ByteArray) : Bool := file.extract 0 4 = "HWF1".toUTF8

namespace Reader

def count : Reader Nat := return (← varint).toNat

def table {α} (item : Reader α) : Reader (Array α) := do repeated (← count) item

def overrides : Reader (Array Override) := do
  repeated (← u8).toNat do return { register := ← u8, value := ← u64 }

end Reader

def readSweep : Reader Sweep := do
  let sweep := { layout := ← take windowPages, overrides := ← overrides, slide := ← u8
                 start := ← u64, step := ← u64, count := ← count, positions := ← table overrides }
  if sweep.slide = Sweep.noSlide ∧ sweep.positions.size ≠ sweep.count then
    fail "a sweep with another number of positions"
  return sweep

def readFootprintOutcome : Reader (Option FootprintFault) := do
  let size ← count
  let stop := (← get) + size
  let vector ← u8
  let outcome ← if vector = 0xff then pure none else do
    let errorCode ← u32
    let rip ← match ← u8 with
      | 0 => pure .atInstruction
      | 1 => pure .afterInstruction
      | 2 => pure (.elsewhere (← u64))
      | n => fail s!"rip {n}"
    let cr2 ← match ← u8 with
      | 0 => pure .none
      | 1 => pure (.fromSlide (← u64))
      | 2 => pure (.fromBoundary (← u64))
      | 3 => pure (.absolute (← u64))
      | n => fail s!"cr2 {n}"
    let gpr ← present (← u16).toUInt64 16 u64
    let changed ← u8
    if changed > 0x3f then fail s!"changed parts {changed}"
    let has (bit : Nat) : Bool := changed.toNat.testBit bit
    let rflags ← if has 0 then some <$> u32 else pure none
    let mxcsr ← if has 1 then some <$> u32 else pure none
    let x87 ← if has 2 then
        pure (some (← u16, ← u16, ← u8, ← repeated 8 (take 10)))
      else pure none
    let zmm ← present (← if has 3 then u32 else pure 0).toUInt64 32 (take 64)
    let opmask ← present (← if has 4 then u8 else pure 0).toUInt64 8 u64
    let memory ← repeated (← if has 5 then u16 else pure 0).toNat do
      return ((← u16).toNat, ← take (← u16).toNat)
    pure (some { vector, errorCode, rip, cr2, gpr, rflags, mxcsr, x87, zmm, opmask, memory })
  if (← get) ≠ stop then fail "an outcome of another length"
  return outcome

def readFootprints : Reader FootprintFile := do
  if (← take 4) ≠ "HWF1".toUTF8 then fail "not a footprint file"
  let reasons ← table do text (← count)
  let reason : Reader String := do
    let n ← count
    let some text := reasons[n]? | fail s!"reason {n}"
    return text
  let base ← overrides
  let sweeps ← table readSweep
  let outcomes ← table readFootprintOutcome
  let profiles ← table <| table do
    let sweep ← count
    let some positions := (·.count) <$> sweeps[sweep]? | fail s!"sweep {sweep}"
    let result : SweepResult :=
      { sweep, ignored := ← u8, reason := ← reason, runs := ← table do return (← count, ← count) }
    if (result.ignored = 0) ≠ (result.reason = "") then fail "an exception without a reason"
    if result.runs.foldl (· + ·.1) 0 ≠ positions then fail "a result with another number of positions"
    if result.runs.any (·.2 ≥ outcomes.size) then fail "an outcome that is not there"
    return result
  let written ← table <| table do return (← signedVarint, ← count)
  let groups ← table do
    let name ← text (← count)
    let forms ← table do
      let (name, source) := (← text (← count), ← text (← count))
      let code ← take (← count)
      let overrides ← overrides
      let (fill, ignored) := (← u8, ← u8)
      let _ ← reason
      let (w, p) := (← count, ← count)
      let some written := written[w]? | fail s!"written set {w}"
      let some profile := profiles[p]? | fail s!"profile {p}"
      return { name, source, code, overrides, zeroed := fill = 1, ignored, written, profile
               : FootprintForm }
    return (name, forms)
  if (← get) ≠ (← read).size then fail "trailing bytes"
  return { base, sweeps, outcomes, groups }

def parseFootprints (file : ByteArray) : Except String FootprintFile :=
  match readFootprints.run file |>.run 0 with
  | .ok file _ => .ok file
  | .error message _ => .error message

/-- What the window holds before a run: no zero byte, so that nothing divides by zero. -/
def footprintPattern : ByteArray :=
  Nat.fold (footprintWindowBytes / 8) (fun i _ bytes =>
    pushU64 bytes (draw 2 (i.toUInt64 + 1) ||| 0x0101010101010101))
    (.emptyWithCapacity footprintWindowBytes)

/-- What `footprint --pattern-hash` prints. -/
def pinnedPatternHash : UInt64 := 0x769eb4a867dc7e0d

end HwCorpus
