import HwCorpus.Format
import X86.Decode

/-!
The opcode maps against the model's decoder: which encodings are no instruction. The maps list only
outcomes; the encodings are enumerated here as the format describes them
(`docs/spec/hardware-corpus-format.md`, "Opcode maps").
-/

namespace HwCorpus.OpcodeMap
open X86

/-- What follows an encoding, and is any immediate it takes. -/
def fill : List UInt8 := List.replicate 12 0xf4

def bit (value position : Nat) : Nat := value >>> position &&& 1
def inverted (value position : Nat) : Nat := 1 - bit value position

/-- Opcodes of map 0F38 whose memory operand has a vector for an index. -/
def vsib (op : Nat) : Bool := 0x90 ≤ op && op ≤ 0x93 || 0xa0 ≤ op && op ≤ 0xa3 || op = 0xc6 || op = 0xc7

/-- ModRM and what it needs, for `[r15 + 0x40]` or `[edi + 0x40]`. -/
def memoryForm (reg : Nat) (vectorIndex : Bool) : List UInt8 :=
  if vectorIndex then [(0x44 + 8 * (reg % 8)).toUInt8, 0x27, 0x40]
  else [(0x47 + 8 * (reg % 8)).toUInt8, 0x40]

def registerForm (reg rm : Nat) : List UInt8 := [(0xc0 + 8 * (reg % 8) + rm).toUInt8]

/-- Whether the whole ModRM byte selects the instruction. -/
def modrmSelects (map op : Nat) : Bool :=
  map = 0 && (0xd8 ≤ op && op ≤ 0xdf || op = 0xc6 || op = 0xc7)
    || map = 1 && (op = 0x01 || op = 0xae || op = 0x1e || op = 0xc7)

/-- Encodings the recorder left out: prefixes, escapes, and calls into its kernel or hypervisor. -/
def leftOut (long : Bool) (map op : Nat) : Bool :=
  map = 0 && ([0x26, 0x2e, 0x36, 0x3e, 0x64, 0x65, 0x66, 0x67, 0xf0, 0xf2, 0xf3, 0x0f, 0x62, 0xc4,
      0xc5].contains op || long && (0x40 ≤ op && op ≤ 0x4f || op = 0xd5))
    || map = 1 && [0x38, 0x3a, 0x05, 0x34].contains op

def hypercall (modrm : Nat) : Bool :=
  modrm ≤ 0xc7 || 0xcc ≤ modrm && modrm ≤ 0xcf || modrm = 0xd4 || modrm = 0xd9

def range (n : Nat) : List Nat := List.range n

/-- The encodings of one prefix, W and map of the legacy space, in order. -/
def legacyMap (long : Bool) (pre : List UInt8) (w map : Nat) : List (List UInt8) :=
  let escape : List UInt8 := [[], [0x0f], [0x0f, 0x38], [0x0f, 0x3a]][map]!
  let rex (b : Nat) : List UInt8 :=
    if long && w + b ≠ 0 then [(0x40 + 8 * w + b).toUInt8] else []
  (range 256).flatMap fun op => if leftOut long map op then [] else
    (range 8).flatMap fun reg =>
      (pre ++ rex 1 ++ escape ++ op.toUInt8 :: memoryForm reg false)
        :: (if modrmSelects map op then range 8 else [2]).filterMap fun rm =>
          if map = 1 && op = 0x01 && hypercall (0xc0 + 8 * reg + rm) then none
          else some (pre ++ rex 0 ++ escape ++ op.toUInt8 :: registerForm reg rm)

def vexOpcode (long : Bool) (map op : Nat) : List (List UInt8) :=
  (range 4).flatMap fun pp => (range 2).flatMap fun w => (range 2).flatMap fun length =>
    [false, true].flatMap fun memory => [0, 5].flatMap fun vvvv => (range 8).map fun reg =>
      let b := if memory && long then 1 else 0
      0xc4 :: (0xc0 + 32 * (1 - b) + map).toUInt8
        :: (128 * w + 8 * (15 - vvvv) + 4 * length + pp).toUInt8 :: op.toUInt8
        :: (if memory then memoryForm reg (map = 2 && vsib op) else registerForm reg 2)

def evexOpcode (long : Bool) (map op : Nat) : List (List UInt8) :=
  let group := map = 1 && 0x71 ≤ op && op ≤ 0x73 || map = 2 && (op = 0xc6 || op = 0xc7)
  (range 4).flatMap fun pp => (range 2).flatMap fun w => (range 4).flatMap fun length =>
    [false, true].flatMap fun memory => (range 2).flatMap fun broadcast => [0, 5].flatMap fun vvvv =>
      (if group then range 8 else [1]).flatMap fun reg =>
        (range 2).flatMap fun mask => (range 2).map fun zeroing =>
          let b := if memory && long then 1 else 0
          0x62 :: (0xd0 + 32 * (1 - b) + map).toUInt8
            :: (128 * w + 8 * (15 - vvvv) + 4 + pp).toUInt8
            :: (128 * zeroing + 32 * length + 16 * broadcast + 8 + mask).toUInt8 :: op.toUInt8
            :: (if memory then memoryForm reg (map = 2 && vsib op) else registerForm reg 2)

/-- A space in pieces, which together are its encodings in order. -/
def pieces (space : String) (long : Bool) : List (Unit → List (List UInt8)) :=
  match space with
  | "legacy" =>
    let prefixes : List (List UInt8) :=
      [[], [0x66], [0xf3], [0xf2], [0x66, 0xf3], [0x66, 0xf2], [0xf0]]
    prefixes.flatMap fun pre =>
      (range (if long then 2 else 1)).flatMap fun w => (range 4).map fun map () =>
        legacyMap long pre w map
  | "vex" => [1, 2, 3].flatMap fun map => (range 256).map fun op () => vexOpcode long map op
  | _ => [1, 2, 3, 5, 6].flatMap fun map => (range 256).map fun op () => evexOpcode long map op

/-- The outcomes of a map, undone from their runs: 0 no instruction, 1 one, 2 not compared. -/
def outcomes (bytes : ByteArray) : Except String (Array (Nat × Nat)) := do
  let mut runs := #[]
  let mut value := 0
  let mut shift := 0
  for byte in bytes do
    value := value ||| (byte &&& 0x7f).toNat <<< shift
    shift := shift + 7
    if byte < 0x80 then
      runs := runs.push (value % 4, value / 4)
      value := 0
      shift := 0
  if shift ≠ 0 then throw "the last number is cut off"
  return runs

structure Tally where
  agreed : Nat := 0
  notModelled : Nat := 0
  notCompared : Nat := 0
  /-- Encodings where the decoder and the processor differ. -/
  wrong : Array String := #[]

def Tally.add (t : Tally) (mode : CodeMode) (code : List UInt8) (outcome : Nat) : Tally :=
  if outcome = 2 then { t with notCompared := t.notCompared + 1 }
  else
    let wrong (what : String) : Tally :=
      { t with wrong := t.wrong.push s!"{String.join (code.map (Decode.hex2 ·.toNat))} {what}" }
    match decode mode (code ++ fill) with
    | .error (.notModelled _) => { t with notModelled := t.notModelled + 1 }
    | .error .needMore => wrong "needs more bytes"
    | .error .undefined =>
      if outcome = 0 then { t with agreed := t.agreed + 1 } else wrong "exists on hardware"
    | .ok (insn, _) =>
      if (outcome = 0) = (insn matches .ud2) then { t with agreed := t.agreed + 1 }
      else wrong "is no instruction on hardware"

/-- The decoder on a whole space, against the outcomes in `runs`. -/
def check (space : String) (long : Bool) (runs : Array (Nat × Nat)) : Tally := Id.run do
  let mode := if long then CodeMode.long64 else .compat32
  let mut t : Tally := {}
  let mut run := 0
  let mut used := 0
  for piece in pieces space long do
    for code in piece () do
      while run < runs.size && used = runs[run]!.2 do
        run := run + 1
        used := 0
      match runs[run]? with
      | none => return { t with wrong := t.wrong.push "more encodings than outcomes" }
      | some (outcome, _) =>
        t := t.add mode code outcome
        used := used + 1
  unless run + 1 = runs.size && used = runs[run]!.2 do
    t := { t with wrong := t.wrong.push "more outcomes than encodings" }
  return t

end HwCorpus.OpcodeMap
