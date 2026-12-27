import HwCorpus.Format

/-!
A check of a whole record that needs no model: the state derived from the seed, with the recorded
runs laid over it, must have the hash the recorder took of the real memory. It covers the
derivation of scratch, the order of the draws, the runs and the code of every case.
-/

namespace HwCorpus

/-- The starting contents of a region: some bytes, then zeros. -/
def initialRegion (initial : Initial) (blob : ByteArray) (region : Region) :
    Except String ByteArray :=
  if region.base = scratchBase ∧ region.size = scratchBytes then .ok initial.scratch
  else if region.base = codeBase ∧ region.size = blob.size then .ok blob
  else if region.base = stackTop - stackWindow ∧ region.size = stackWindow then .ok .empty
  else .error s!"unknown region {region.base}+{region.size}"

/-- FNV-1a over `[start, stop)` of `bytes` followed by zeros. -/
def fnvPadded (bytes : ByteArray) (start stop : Nat) (hash : UInt64) : UInt64 :=
  let hash := fnvRange bytes start stop hash
  fnvZeros (stop - max start bytes.size) hash

/-- The hash of a region that starts as `before` and has `runs` written over it. -/
def hashWithRuns (before : ByteArray) (size : Nat) (runs : Array Run) : UInt64 := Id.run do
  let mut hash := fnvBasis
  let mut position := 0
  for { offset, bytes } in runs do
    hash := fnvPadded before position offset hash
    hash := fnvRange bytes 0 bytes.size hash
    position := offset + bytes.size
  return fnvPadded before position size hash

/-- Every inconsistency of a case's record with its seed. A region without runs has nothing to
check here: only a model can say what its contents were. -/
def Case.inconsistencies (case : Case) (initial : Initial) (blob : ByteArray) : Array String :=
  Id.run do
    let mut found := #[]
    for region in case.expected.regions do
      match initialRegion initial blob region, region.runs with
      | .error message, _ => found := found.push message
      | .ok before, some runs =>
        if hashWithRuns before region.size runs ≠ region.hash then
          found := found.push s!"region {region.base}: the hash does not match the runs"
      | .ok _, none => pure ()
    for i in [0:16] do
      if case.expected.gpr[i]! == some initial.gpr[i]! then
        found := found.push s!"register {i} is listed as changed and is not"
    return found

end HwCorpus
