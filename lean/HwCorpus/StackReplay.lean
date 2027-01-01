import HwCorpus.Stacks
import HwCorpus.IntegerReplay

/-! Running the model on the x87 register stacks. -/

namespace HwCorpus
open X86

def stackOperand : Nat := integerScratch

/-- The state in front of the instruction, after the frstor and the cmp. -/
def StackGroup.start (g : StackGroup) (c : StackCase) : State IntegerMemory :=
  let empty (n : Nat) : Bool := c.before.tags.toNat >>> (2 * n) % 4 = 3
  let valid := (List.range 8).foldl (fun v n => if empty n then v else v ||| 1 <<< n) 0
  let x87 : X86.X87 :=
    { control := c.control.toBitVec, status := c.before.status.toBitVec, valid := .ofNat 8 valid
      registers := Vector.ofFn fun i => Hardware.bytesToBits 80 c.before.registers[i.toNat]! }
  let zeroAndParity : UInt64 := 0x44
  let s := integerState true
    { gpr := (Array.replicate 16 (0 : UInt64)).set! 2 stackOperand.toUInt64
      rflags := zeroAndParity ||| 0x202, cells := #[] }
    { scratch := c.before.memory, stack := .empty, code := g.code }
  { s with x87 := x87.summarize, rip := s.rip + BitVec.ofNat 64 stackPrologue.size }

/-- To the fnsave: the instruction, and for some a few before it that set the flags. -/
def toSave (s : State IntegerMemory) : Nat → Result IntegerMemory
  | 0 => .notModelled "a loop without fnsave"
  | fuel + 1 =>
    if s.mem.byte s.rip.toNat = 0xdd && s.mem.byte (s.rip.toNat + 1) = 0x37 then .next s
    else match step s with
      | .next s => toSave s fuel
      | other => other

def StackGroup.replay (g : StackGroup) : VectorOutcome := Id.run do
  let mut out : VectorOutcome := {}
  for (c, i) in g.cases.zipIdx do
    let (verdict, disputed) : StepVerdict × Array String := match toSave (g.start c) 8 with
      | .notModelled what => (.notModelled what, #[])
      | .unspecified what => (.unspecified what, #[])
      | .exception e _ => (.failed #[s!"model vector {(vectorOf e).1}"], #[])
      | .next s => Id.run do
        let mut found := #[]
        let mut disputed := #[]
        let (statusBits, flagBits) := g.comparedIn c
        let shown := statusBits.toBitVec &&& ~~~s.x87.openStatus
        let mut numbers := #[("fcw", c.control.toNat, s.x87.control.toNat),
          ("fsw", (c.after.status.toBitVec &&& shown).toNat, (s.x87.status &&& shown).toNat)]
        for n in [0:8] do
          let tag := c.after.tags.toNat >>> (2 * n) % 4
          let n' := Fin.ofNat 8 n
          if s.x87.openRegisters.getLsbD n then
            numbers := numbers.push (s!"r{n} empty", (tag / 3), if s.x87.tag n' = 3 then 1 else 0)
          else
            numbers := numbers.push (s!"tag of r{n}", tag, s.x87.tag n')
            numbers := numbers.push (s!"r{n}",
              (Hardware.bytesToBits 80 c.after.registers[n]!).toNat, (s.x87.registers[n']).toNat)
        for (a, _) in s.mem.written.toList do
          unless stackOperand ≤ a && a < stackOperand + extendedBytes do
            found := found.push s!"memory {hex a} written"
        let memory := ByteArray.mk ((Array.range extendedBytes).map fun j => s.mem.byte (stackOperand + j))
        numbers := numbers.push ("memory", (Hardware.bytesToBits 80 c.after.memory).toNat,
          (Hardware.bytesToBits 80 memory).toNat)
        for (name, bit, flag) in statusFlags do
          let (want, compared) := if name = "OF" then (c.after.flags.get! 0 != 0, true)
            else ((c.after.flags.get! 1).toNat.testBit bit, flagBits.toNat.testBit bit)
          match flag s.flags with
          | some value => if compared && value != want then found := found.push s!"{name}: model {value}"
          | none => if compared then disputed := disputed.push name
        for (name, want, have') in numbers do
          if want ≠ have' then found := found.push s!"{name}: hardware {hex want}, model {hex have'}"
        return (if found.isEmpty then .passed else .failed found, disputed)
    let state := s!"fcw {hex c.control.toNat} fsw {hex c.before.status.toNat} tags {hex c.before.tags.toNat}"
    let top := (Hardware.bytesToBits 80 c.before.registers[c.before.top]!).toNat
    out := out.count s!"{g.name}, case {i}: {state} st0 {hex top}" g.name verdict disputed
  return out

end HwCorpus
