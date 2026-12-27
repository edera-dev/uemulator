import HwCorpus.TableReplay
import HwCorpus.TraceReplay

/-!
The x87 transcendentals of `approx.bin` (the format is described in
`crates/uemulator/src/cpu/hwcorpus/approx.rs`): operands with a processor's results. The model
leaves most values open, and is asked for what it says is certain: special values, exceptions, C2,
and what is on the stack.
-/

namespace HwCorpus
open X86

structure ApproximationGroup where
  name : String
  /-- Whether the manuals define the function at these operands. -/
  inRange : Bool
  control : UInt16
  /-- ST(0), ST(1), the status word, and ST(0) and ST(1) afterwards. -/
  records : Array (Extended × Extended × BitVec 16 × Array Extended)

namespace ApproximationGroup

def x87Functions : List (String × X87Function × Nat × Nat) :=
  [("f2xm1", .f2xm1, 1, 1), ("fyl2x", .yl2x, 2, 1), ("fptan", .tan, 1, 2), ("fpatan", .atan, 2, 1),
   ("fyl2xp1", .yl2xp1, 2, 1), ("fsincos", .sincos, 1, 2), ("fsin", .sin, 1, 1), ("fcos", .cos, 1, 1)]

def shape (name : String) : Option (X87Function × Nat × Nat) := x87Functions.lookup name

/-- The groups of x87 instructions; the reciprocals', of four or eight bytes, are passed over. -/
def readAll : Reader (Array ApproximationGroup) := do
  if (← Reader.text 4) ≠ "HWA1" then Reader.fail "not approximations"
  let mut found := #[]
  for _ in [0:← Reader.nat32] do
    let name ← Reader.text (← Reader.u8).toNat
    let flags ← Reader.u8
    let control ← Reader.u16
    let count ← Reader.nat32
    match shape name with
    | none => discard <| Reader.take (count * if name.endsWith "pd" then 16 else 8)
    | some (_, operands, results) =>
      let value : Reader Extended := return Hardware.bytesToBits 80 (← Reader.take 10)
      let records ← Reader.repeated count do
        let x ← value
        let y ← if operands = 2 then value else pure 0
        let status ← Reader.u16
        return (x, y, status.toBitVec, ← Reader.repeated results value)
      found := found.push { name, inRange := flags &&& 1 = 1, control, records }
  return found

def parse (bytes : ByteArray) : Except String (Array ApproximationGroup) :=
  match readAll.run bytes |>.run 0 with
  | .ok groups _ => .ok groups
  | .error message _ => .error message

/-- How one record differs from the model, and whether the model gives every value of it. -/
def difference (control : UInt16) (f : X87Function) (x y : Extended) (status : BitVec 16)
    (results : Array Extended) : Except String (Bool × Array String) := do
  let start : X86.X87 := (((freshX87 0x37f).push (some y)).push (some x))
  let s := { blankState with x87 := { start with control := controlWord control.toNat } }
  let after ← match execute s (.x87 0 (.approximate f)) 2 with
    | .next s => pure s.x87
    | .unspecified what | .notModelled what => throw what
    | .exception .. => throw "an exception"
  let mut found := #[]
  let certain (v : BitVec 16) := (v &&& ~~~after.openStatus).toNat
  if certain after.status ≠ certain status then
    found := found.push
      s!"status: hardware {hex status.toNat}, model {hex after.status.toNat}, open {hex after.openStatus.toNat}"
  let mut all := true
  -- an operand out of range has nothing pushed over it
  let count := if status &&& Status.c2 ≠ 0 then 1 else results.size
  for i in [0:count] do
    if after.openRegisters.getLsbD (after.number i) then all := false
    else if after.isEmpty i then found := found.push s!"st{i} is empty"
    else if after.get i ≠ results[i]! then
      found := found.push s!"st{i}: hardware {hex (results[i]!).toNat}, model {hex (after.get i).toNat}"
  return (all, found)

end ApproximationGroup

end HwCorpus
