import HwCorpus.Format
import Std.Data.TreeMap

/-!
Operation tables: one instruction over many inputs (`docs/spec/hardware-corpus-format.md`,
"Operation tables"). `tables.txt` says what each table enumerates and compares, `tables.bin` has
the hashes and, for most, the packed results. Nothing here knows any instruction semantics.
-/

namespace HwCorpus

/-- Where a table puts an input or finds an output. -/
inductive Place where
  /-- A general register, by number, and the number of its bits. -/
  | general (number width : Nat)
  /-- ah, ch, dh, bh, by the number of the register they are part of. -/
  | high (number : Nat)
  /-- An xmm, ymm or zmm register: elements side by side from bit 0. -/
  | vector (number : Nat)
  | mask (number : Nat)
  | stack (number : Nat)
  | rflags | mxcsr | fcw | fsw
  /-- Bytes in one of the two buffers. -/
  | memory (output : Bool) (offset : Nat)
  | fault
deriving DecidableEq, Repr

inductive Axis where
  | range (start step count : Nat)
  | list (values : Array Nat)

def Axis.count : Axis → Nat
  | .range _ _ count => count
  | .list values => values.size

def Axis.value (axis : Axis) (digit : Nat) : Nat :=
  match axis with
  | .range start step _ => start + step * digit
  | .list values => values[digit]!

structure Input where
  place : Place
  /-- Bytes of one element. -/
  width : Nat
  /-- One value for the whole execution, that of its first input. -/
  once : Bool
  /-- Each with the product of the counts of all axes before it. -/
  axes : Array (Nat × Axis)

/-- The operand's value in input number `n`. -/
def Input.value (input : Input) (n : Nat) : Nat :=
  let all := input.axes.foldl (fun v (below, axis) => v ||| axis.value (n / below % axis.count)) 0
  all % 2 ^ (8 * input.width)

structure Output where
  place : Place
  width : Nat
  once : Bool
  /-- The bits both vendors define. -/
  mask : Nat
  /-- Where its results start in the unpacked planes. -/
  offset : Nat := 0

structure Table where
  name : String
  source : String := ""
  code : List UInt8 := []
  mode : Mode := .long64
  lanes : Nat := 1
  inputs : Array Input := #[]
  outputs : Array Output := #[]
  total : Nat := 0
  block : Nat := 1
  hashes : Nat := 0
  /-- Where the packed results are and how long, if they were kept. -/
  results : Option (Nat × Nat) := none

namespace Table

def executions (t : Table) : Nat := t.total / t.lanes
def blocks (t : Table) : Nat := t.total / t.block
def blockExecutions (t : Table) : Nat := t.block / t.lanes

/-- How many elements of an output an execution has. -/
def elements (t : Table) (o : Output) : Nat := if o.once then 1 else t.lanes

/-- How large the unpacked results are. -/
def resultBytes (t : Table) : Nat :=
  t.outputs.foldl (fun n o => n + o.width * t.elements o * t.executions) 0

/-- What the hardware left in element `e` of an output of execution `g`. -/
def result (t : Table) (planes : ByteArray) (o : Output) (g e : Nat) : Nat :=
  let count := t.elements o * t.executions
  let at' := o.offset + g * t.elements o + e
  Nat.fold o.width (fun i _ v => v * 256 + (planes.get! (at' + (o.width - 1 - i) * count)).toNat) 0

end Table

/-! ### The text -/

def hexDigit (c : Char) : Except String Nat :=
  if '0' ≤ c ∧ c ≤ '9' then .ok (c.toNat - 48)
  else if 'a' ≤ c ∧ c ≤ 'f' then .ok (c.toNat - 87)
  else .error s!"not a hexadecimal digit: {c}"

def parseHex (s : String) : Except String Nat := do
  if s.isEmpty then throw "an empty number"
  s.toList.foldlM (fun v c => return v * 16 + (← hexDigit c)) 0

def parseDecimal (s : String) : Except String Nat :=
  match s.toNat? with
  | some n => .ok n
  | none => .error s!"not a number: {s}"

def parseBytes : List Char → Except String (List UInt8)
  | [] => .ok []
  | [_] => .error "half a byte"
  | high :: low :: rest => do
    return (16 * (← hexDigit high) + (← hexDigit low)).toUInt8 :: (← parseBytes rest)

def parsePlace (s : String) : Except String Place := do
  let unknown : Except String Place := .error s!"unknown place {s}"
  let numbered (rest : String) (make : Nat → Place) : Except String Place :=
    match rest.toNat? with | some n => .ok (make n) | none => unknown
  match s with
  | "rflags" => return .rflags
  | "mxcsr" => return .mxcsr
  | "fcw" => return .fcw
  | "fsw" => return .fsw
  | "fault" => return .fault
  | "ah" => return .high 0
  | "ch" => return .high 1
  | "dh" => return .high 2
  | "bh" => return .high 3
  | _ => pure ()
  for prefix' in ["xmm", "ymm", "zmm"] do
    if s.startsWith prefix' then return ← numbered (s.drop 3) .vector
  if s.startsWith "st" then return ← numbered (s.drop 2) .stack
  if s.startsWith "k" then return ← numbered (s.drop 1) .mask
  let letters := ["a", "c", "d", "b"]
  for i in [0:4] do
    let letter := letters[i]!
    if s = letter ++ "l" then return .general i 8
    if s = letter ++ "x" then return .general i 16
    if s = "e" ++ letter ++ "x" then return .general i 32
    if s = "r" ++ letter ++ "x" then return .general i 64
  if !s.startsWith "[" then unknown
  else
    let [base, offset] := ((s.drop 1).dropRight 1).splitOn "+" | unknown
    let output ← match base with
      | "r14" | "esi" => pure false
      | "r15" | "edi" => pure true
      | _ => throw s!"unknown place {s}"
    return .memory output (← parseDecimal offset)

def parseAxis (sets : Std.TreeMap String (Array Nat) compare) (s : String) : Except String Axis := do
  if s.startsWith "@" then
    match sets.get? (s.drop 1) with
    | some values => return .list values
    | none => throw s!"unknown list {s}"
  match s.splitOn ":" with
  | [start, step, count] => return .range (← parseHex start) (← parseHex step) (← parseDecimal count)
  | _ => throw s!"not an axis: {s}"

def parseOnce : String → Except String Bool
  | "once" => .ok true
  | "each" => .ok false
  | s => .error s!"neither once nor each: {s}"

def tableLine (sets : Std.TreeMap String (Array Nat) compare) (t : Table) (key rest : String) :
    Except String Table := do
  let words := rest.splitOn " "
  match key, words with
  | "asm", _ => return { t with source := rest }
  | "code", _ => return { t with code := ← parseBytes rest.toList }
  | "mode", ["64"] => return { t with mode := .long64 }
  | "mode", ["32"] => return { t with mode := .compat32 }
  | "lanes", [n] => return { t with lanes := ← parseDecimal n }
  | "in", place :: width :: once :: axes =>
    let mut below := t.inputs.foldl (fun n i => i.axes.foldl (fun n (_, a) => n * a.count) n) 1
    let mut placed := #[]
    for text in axes do
      let axis ← parseAxis sets text
      placed := placed.push (below, axis)
      below := below * axis.count
    let input : Input := { place := ← parsePlace place, width := ← parseDecimal width
                           once := ← parseOnce once, axes := placed }
    return { t with inputs := t.inputs.push input }
  | "out", [place, width, once, mask] =>
    let output : Output := { place := ← parsePlace place, width := ← parseDecimal width
                             once := ← parseOnce once, mask := ← parseHex mask }
    return { t with outputs := t.outputs.push output }
  | "inputs", [n] => return { t with total := ← parseDecimal n }
  | "block", [n] => return { t with block := ← parseDecimal n }
  | "hashes", [n] => return { t with hashes := ← parseDecimal n }
  | "results", [n, size] => return { t with results := some (← parseDecimal n, ← parseDecimal size) }
  -- why something is not compared; how the recorder ran it
  | "note", _ | "loop", _ => return t
  | _, _ => throw s!"unknown line {key} {rest}"

/-- Fills in the offsets, and checks that the numbers agree with one another. -/
def Table.complete (t : Table) (dataBytes : Nat) : Except String Table := do
  let product := t.inputs.foldl (fun n i => i.axes.foldl (fun n (_, a) => n * a.count) n) 1
  if product ≠ t.total then throw s!"{t.total} inputs, but the axes make {product}"
  if t.lanes = 0 ∨ t.block = 0 ∨ t.total % t.block ≠ 0 ∨ t.block % t.lanes ≠ 0 then
    throw "blocks or lanes do not divide the inputs"
  if t.hashes + 4 * t.blocks > dataBytes then throw "hashes past the end of tables.bin"
  if let some (at', size) := t.results then
    if at' + size > dataBytes then throw "results past the end of tables.bin"
  let mut offset := 0
  let mut outputs := #[]
  for o in t.outputs do
    outputs := outputs.push { o with offset }
    offset := offset + o.width * t.elements o * t.executions
  return { t with outputs }

def parseTables (text : String) (data : ByteArray) : Except String (Array Table) := do
  let mut sets : Std.TreeMap String (Array Nat) compare := {}
  let mut tables := #[]
  let mut current : Option Table := none
  let finish (t : Table) : Except String Table :=
    match t.complete data.size with
    | .ok t => .ok t
    | .error message => .error s!"{t.name}: {message}"
  for line in text.splitOn "\n" do
    if line.isEmpty then
      if let some t := current then tables := tables.push (← finish t)
      current := none
      continue
    let (key, rest) := match line.splitOn " " with
      | key :: words => (key, " ".intercalate words)
      | [] => ("", "")
    match current, key with
    | none, "host" => pure ()
    | none, "set" => match rest.splitOn " " with
      | name :: values => sets := sets.insert name (← values.toArray.mapM parseHex)
      | [] => throw "a set without a name"
    | none, "table" => current := some { name := rest }
    | none, _ => throw s!"outside a table: {line}"
    | some t, _ => match tableLine sets t key rest with
      | .ok t => current := some t
      | .error message => throw s!"{t.name}: {message}"
  if let some t := current then tables := tables.push (← finish t)
  return tables

/-! ### The data -/

/-- Undoes the packing: literal bytes, then a match, over and over, until a match of length 0. -/
partial def unpackResults (packed : ByteArray) (start stop size : Nat) : Except String ByteArray :=
  go start (.emptyWithCapacity size)
where
  number (at' : Nat) (shift value : Nat) : Nat × Nat :=
    let b := (packed.get! at').toNat
    let value := value + (b % 128) <<< shift
    if b < 128 ∨ at' ≥ stop then (value, at' + 1) else number (at' + 1) (shift + 7) value
  copy (out : ByteArray) (distance : Nat) : Nat → ByteArray
    | 0 => out
    | n + 1 => copy (out.push (out.get! (out.size - distance))) distance n
  go (at' : Nat) (out : ByteArray) : Except String ByteArray := do
    let (literals, at') := number at' 0 0
    let out := packed.copySlice at' out out.size literals
    let at' := at' + literals
    let (length, at') := number at' 0 0
    if length = 0 then
      if out.size ≠ size then throw s!"{out.size} bytes of results instead of {size}"
      return out
    let (distance, at') := number at' 0 0
    if distance = 0 ∨ distance > out.size ∨ at' > stop then throw "a match outside the results"
    go at' (copy out distance length)

/-- The hash of a block, over 64-bit words. -/
structure BlockHash where
  hash : UInt64 := 0xcbf29ce484222325
  word : UInt64 := 0
  /-- Bits of `word` that are filled. -/
  filled : UInt64 := 0

namespace BlockHash

@[inline] def step (hash word : UInt64) : UInt64 :=
  let mixed := (hash ^^^ word) * 0x9e3779b97f4a7c15
  mixed ^^^ (mixed >>> 32)

/-- Appends `bytes` (1 to 8) bytes of `value`, which has no more. -/
@[inline] def pushWord (s : BlockHash) (value : UInt64) (bytes : Nat) : BlockHash :=
  let bits := (8 * bytes).toUInt64
  let word := s.word ||| value <<< s.filled
  let filled := s.filled + bits
  if filled < 64 then { s with word, filled }
  else
    let over := filled - 64
    { hash := step s.hash word, filled := over
      word := if over = 0 then 0 else value >>> (bits - over) }

def push (s : BlockHash) (value : Nat) (bytes : Nat) : BlockHash :=
  if bytes ≤ 8 then s.pushWord value.toUInt64 bytes
  else (List.range ((bytes + 7) / 8)).foldl
    (fun s i => s.pushWord (value >>> (64 * i)).toUInt64 (min 8 (bytes - 8 * i))) s

def finish (s : BlockHash) : UInt32 :=
  (if s.filled = 0 then s.hash else step s.hash s.word).toUInt32

end BlockHash

/-- The recorded hash of a block. -/
def Table.blockHash (t : Table) (data : ByteArray) (block : Nat) : UInt32 :=
  Nat.fold 4 (fun i _ v => v <<< 8 ||| (data.get! (t.hashes + 4 * block + 3 - i)).toUInt32) 0

/-- The blocks whose recorded results do not have the recorded hash. -/
def Table.inconsistentBlocks (t : Table) (data planes : ByteArray) : List Nat :=
  (List.range t.blocks).filter fun block =>
    let hash := Nat.fold t.blockExecutions (init := ({} : BlockHash)) fun i _ hash =>
      let g := block * t.blockExecutions + i
      t.outputs.foldl (init := hash) fun hash o =>
        Nat.fold (t.elements o) (init := hash) fun e _ hash =>
          hash.push (t.result planes o g e &&& o.mask) o.width
    hash.finish ≠ t.blockHash data block

end HwCorpus
