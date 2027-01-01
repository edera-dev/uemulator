import HwCorpus
import X86

/-!
`hwcorpus counts DIR`: what each file of the corpus holds.
`hwcorpus check DIR [--fuel N] [--show N] [CATEGORY...]`: every record against its seed, and the
model on every case.
`hwcorpus tables DIR [--full] [--executions N] [--show N] [PREFIX...]`: the model on the operation
tables, about N executions of each, or all of those with fewer than 2^32 inputs. A table whose
results were not kept takes a whole block at least, and one whose blocks are too large for a quick
look runs only with `--full`.
`hwcorpus opcodes DIR [--show N]`: the model's decoder on every encoding of the opcode maps.
`hwcorpus traces DIR [--show N] [CATEGORY...]`: the model on every recorded transition.
`hwcorpus vectors DIR [--show N] [FILE...]`: the model on the vector forms.
`hwcorpus integers DIR [--show N] [GROUP...]`: the model on the integer forms.
`hwcorpus footprints FILE [--full] [--show N] [GROUP...]`: the model on `footprint.bin` or
`priority.bin`, where outcomes change or at every position.
`hwcorpus stacks DIR [--show N] [GROUP...]`: the model on the x87 register stacks.
`hwcorpus operations DIR [--full] [--show N] [PREFIX...]`: the model on the floating-point
operations, some control words for each form or all.
`hwcorpus transcendentals DIR [--show N]`: what the model has of fsin and the others.
-/

open HwCorpus

def usage : String :=
  "usage: hwcorpus counts DIR | hwcorpus check DIR [--fuel N] [--show N] [CATEGORY...]
       hwcorpus tables DIR [--full] [--executions N] [--show N] [PREFIX...]
       hwcorpus opcodes DIR [--show N]
       hwcorpus traces DIR [--show N] [CATEGORY...]
       hwcorpus vectors DIR [--show N] [FILE...]
       hwcorpus integers DIR [--show N] [GROUP...]
       hwcorpus footprints FILE [--full] [--show N] [GROUP...]
       hwcorpus stacks DIR [--show N] [GROUP...]
       hwcorpus operations DIR [--full] [--show N] [PREFIX...]
       hwcorpus transcendentals DIR [--show N]"

def corpusFiles (dir : System.FilePath) : IO (Array (String × ByteArray)) := do
  let entries := (← dir.readDir).filter (·.path.extension == some "bin")
  let entries := entries.qsort (·.fileName < ·.fileName)
  entries.mapM fun entry => return (entry.path.fileStem.getD "", ← IO.FS.readBinFile entry.path)

/-- The same lines as `coverage.py --counts`. -/
def counts (dir : System.FilePath) : IO UInt32 := do
  let mut total := 0
  let mut status : UInt32 := 0
  for (name, bytes) in ← corpusFiles dir do
    if isCorpus bytes then
      match Corpus.parse bytes with
      | .error message => IO.eprintln s!"{name}: {message}"; status := 1
      | .ok corpus =>
        let halted := corpus.cases.filter (·.expected.stop == .halted) |>.size
        total := total + corpus.cases.size
        IO.println s!"{name}: {corpus.cases.size} cases, {halted} halted, {corpus.cases.size - halted} faulted, {corpus.blobs.size} blobs"
    else if name.startsWith "opcodes_" then
      match opcodeMapCounts bytes with
      | .error message => IO.eprintln s!"{name}: {message}"; status := 1
      | .ok c => IO.println s!"{name}: {c[0]!} undefined, {c[1]!} defined, {c[2]!} not compared"
    else IO.println s!"{name}: another format"
  IO.println s!"total: {total} cases"
  return status

/-- Counts by a string, for the reasons a case was not checked. -/
abbrev Tally := Std.TreeMap String Nat compare

def Tally.count (t : Tally) (key : String) (n : Nat := 1) : Tally := t.insert key (t.getD key 0 + n)
def Tally.merge (a b : Tally) : Tally := b.foldl (fun t key n => t.count key n) a

structure Totals where
  cases : Nat := 0
  passed : Nat := 0
  failed : Nat := 0
  unspecified : Nat := 0
  notModelled : Nat := 0
  tooLong : Nat := 0
  /-- Cases whose record disagrees with its own seed. -/
  inconsistent : Nat := 0
  steps : Nat := 0
  reasons : Tally := {}
  disputed : Tally := {}
  extra : Tally := {}
  messages : Array String := #[]

def Totals.add (a b : Totals) : Totals :=
  { cases := a.cases + b.cases, passed := a.passed + b.passed, failed := a.failed + b.failed
    unspecified := a.unspecified + b.unspecified, notModelled := a.notModelled + b.notModelled
    tooLong := a.tooLong + b.tooLong, inconsistent := a.inconsistent + b.inconsistent
    steps := a.steps + b.steps, reasons := a.reasons.merge b.reasons
    disputed := a.disputed.merge b.disputed, extra := a.extra.merge b.extra
    messages := a.messages ++ b.messages }

/-- A case's name without its number: the form of instruction it tests. -/
def formOf (name : String) : String := "_".intercalate (name.splitOn "_").dropLast

def checkCase (category : String) (corpus : Corpus) (fuel : Nat) (t : Totals) (case : Case) :
    Totals := Id.run do
  let blob := corpus.blobs[case.blob]!
  let mut t := { t with cases := t.cases + 1 }
  match Initial.derive case.seed case.overrides with
  | .error message =>
    return { t with inconsistent := t.inconsistent + 1
                    messages := t.messages.push s!"{category}/{case.name}: {message}" }
  | .ok initial =>
    let wrong := case.inconsistencies initial blob
    unless wrong.isEmpty do
      t := { t with inconsistent := t.inconsistent + 1
                    messages := t.messages.push s!"{category}/{case.name}: {wrong}" }
    let outcome := case.check initial blob fuel
    t := { t with steps := t.steps + outcome.steps }
    for flag in outcome.disputed do
      t := { t with disputed := t.disputed.count s!"{flag} {category}/{formOf case.name}" }
    for flag in outcome.extra do
      t := { t with extra := t.extra.count s!"{flag} {category}/{formOf case.name}" }
    match outcome.verdict with
    | .passed => return { t with passed := t.passed + 1 }
    | .failed differences =>
      let lines := "\n    ".intercalate (differences.toList.take 12)
      let bytes := String.join ((blob.toList.take 24).map fun b => X86.Decode.hex2 b.toNat)
      return { t with failed := t.failed + 1
                      messages := t.messages.push
                        s!"{category}/{case.name} (seed {hex case.seed.toNat}, code {bytes}):\n  {case.source}\n    {lines}" }
    | .notModelled what =>
      return { t with notModelled := t.notModelled + 1, reasons := t.reasons.count what }
    | .unspecified what =>
      return { t with unspecified := t.unspecified + 1
                      reasons := t.reasons.count s!"unspecified: {what}" }
    | .tooLong => return { t with tooLong := t.tooLong + 1 }
where
  hex (n : Nat) : String := HwCorpus.hex n

/-- Cases a task takes. -/
def chunk : Nat := 64

def checkCorpus (category : String) (corpus : Corpus) (fuel : Nat) : Totals := Id.run do
  let mut tasks := #[]
  for i in [0:(corpus.cases.size + chunk - 1) / chunk] do
    tasks := tasks.push <| Task.spawn fun () =>
      (corpus.cases.extract (i * chunk) ((i + 1) * chunk)).foldl (checkCase category corpus fuel) {}
  return tasks.foldl (fun t task => t.add task.get) {}

def pad (width : Nat) (s : String) : String := s ++ "".pushn ' ' (width - s.length)
def padLeft (width : Nat) (s : String) : String := "".pushn ' ' (width - s.length) ++ s

def row (name : String) (columns : List String) : String :=
  pad 14 name ++ String.join (columns.map (padLeft 13))

def Totals.row (name : String) (t : Totals) : String :=
  _root_.row name ([t.cases, t.passed, t.failed, t.unspecified, t.notModelled, t.tooLong,
    t.inconsistent].map toString)

def largest (t : Tally) (count : Nat) : Array (String × Nat) :=
  (t.toArray.qsort (·.2 > ·.2)).extract 0 count

structure Options where
  /-- More steps than this and a case counts as too long. Every snippet halts well before; some of
  the compiled programs take millions. -/
  fuel : Nat := 10000
  show' : Nat := 20
  categories : List String := []
  /-- How much of an operation table to replay. -/
  executions : Nat := 2048
  full : Bool := false

def parseOptions : List String → Options → Except String Options
  | [], o => .ok o
  | "--fuel" :: n :: rest, o => match n.toNat? with
    | some n => parseOptions rest { o with fuel := n }
    | none => .error usage
  | "--full" :: rest, o => parseOptions rest { o with full := true }
  | "--executions" :: n :: rest, o => match n.toNat? with
    | some n => parseOptions rest { o with executions := n }
    | none => .error usage
  | "--show" :: n :: rest, o => match n.toNat? with
    | some n => parseOptions rest { o with show' := n }
    | none => .error usage
  | name :: rest, o =>
    if name.startsWith "-" then .error usage
    else parseOptions rest { o with categories := o.categories ++ [name] }

def check (dir : System.FilePath) (o : Options) : IO UInt32 := do
  match deriveHash with
  | .ok hash =>
    if hash ≠ pinnedScratchHash then
      IO.eprintln s!"the derivation gives {hex hash.toNat}, the recorder {hex pinnedScratchHash.toNat}"
      return 1
  | .error message => IO.eprintln message; return 1
  let mut all : Totals := {}
  IO.println (row "category" ["cases", "passed", "failed", "unspecified", "not modelled",
    "too long", "inconsistent"])
  for (name, bytes) in ← corpusFiles dir do
    if isCorpus bytes && (o.categories.isEmpty || o.categories.contains name) then
      match Corpus.parse bytes with
      | .error message => IO.eprintln s!"{name}: {message}"; return 1
      | .ok corpus =>
        let t := checkCorpus name corpus o.fuel
        IO.println (t.row name)
        (← IO.getStdout).flush
        all := all.add t
  if all.cases = 0 then IO.eprintln "no cases"; return 1
  IO.println (all.row "total")
  IO.println s!"{all.steps} instructions"
  let section' (title : String) (t : Tally) : IO Unit := do
    unless t.isEmpty do
      IO.println s!"\n{title}"
      for (key, n) in largest t o.show' do IO.println s!"{padLeft 7 (toString n)}  {key}"
  section' "why cases were not checked" all.reasons
  section' "flags compared by the corpus that the manuals leave undefined" all.disputed
  section' "defined flags the corpus masks out (compared here)" all.extra
  unless all.messages.isEmpty do
    IO.println s!"\n{all.messages.size} failures"
    for message in all.messages.toList.take o.show' do IO.println message
  return if all.failed = 0 ∧ all.inconsistent = 0 then 0 else 1

/-- `count` numbers below `total`, spread over it with the first and the last among them. Steps of a
size with no small factor do not always meet the same digits of the inputs. -/
def spread (total count : Nat) : Array Nat :=
  if total ≤ count then Array.range total
  else if count ≤ 1 then #[total / 2]
  else (Array.range count).map fun i => if i + 1 = count then total - 1 else i * total / count

def leftForFull : String := "left for --full"

/-- Executions in one block that a quick run still takes. -/
def quickBlock : Nat := 0x5000

/-- The model on one table: tasks of a part of it each. -/
def replayTable (t : Table) (data : ByteArray) (o : Options) : Task (Table × TableOutcome) :=
  let nothing (what : String) := Task.pure (t, { notModelled := some what })
  let executions := if o.full ∧ t.total < 2 ^ 32 then t.executions else o.executions
  let mode : X86.CodeMode := match t.mode with | .long64 => .long64 | .compat32 => .compat32
  match X86.decode mode t.code with
  | .error (.notModelled what) => nothing what
  | .error _ => nothing "bytes that do not decode"
  | .ok (insn, size) =>
    match t.results with
    | some (start, length) =>
      (Task.spawn fun () => unpackResults data start (start + length) t.resultBytes).bind fun
        | .error message => Task.pure (t, { failures := 1, messages := #[message] })
        | .ok planes =>
          let rows := spread t.executions executions
          join <| (Task.spawn fun () =>
              let blocks := t.inconsistentBlocks data planes
              if blocks.isEmpty then {}
              else { failures := blocks.length
                     messages := #[s!"blocks {blocks}: the results have another hash"] })
            :: (List.range ((rows.size + 4095) / 4096)).map fun i => Task.spawn fun () =>
              t.compareRows insn size planes (rows.extract (4096 * i) (4096 * (i + 1)))
    | none =>
      if !o.full ∧ t.blockExecutions > quickBlock then nothing leftForFull
      else join <| (spread t.blocks (max 1 (executions / t.blockExecutions))).toList.map fun block =>
        Task.spawn fun () => t.compareBlock insn size data block
where
  join (parts : List (Task TableOutcome)) : Task (Table × TableOutcome) :=
    (parts.foldl (fun all part => all.bind fun a => part.map a.add) (Task.pure {})).map (t, ·)

def tables (dir : System.FilePath) (o : Options) : IO UInt32 := do
  let data ← IO.FS.readBinFile (dir / "tables.bin")
  match parseTables (← IO.FS.readFile (dir / "tables.txt")) data with
  | .error message => IO.eprintln message; return 1
  | .ok all =>
    let chosen := all.filter fun t => o.categories.isEmpty || o.categories.any (t.name.startsWith ·)
    if chosen.isEmpty then IO.eprintln "no tables"; return 1
    let mut groups : Std.TreeMap String (Array Nat) compare := {}
    let mut reasons : Tally := {}
    let mut messages := #[]
    let mut disputed := #[]
    for task in chosen.map (replayTable · data o) do
      let (t, r) := task.get
      let full := r.executions + r.unspecified ≥ t.executions
      let row := match r.notModelled with
        | some _ => #[1, 0, 0, 0, 1, 0, 0]
        | none => #[1, if r.failures = 0 then 1 else 0, if r.failures = 0 then 0 else 1,
            if full then 1 else 0, 0, r.executions, r.unspecified]
      for key in [(t.name.splitOn "/").head!, "total"] do
        groups := groups.insert key (Array.zipWith (· + ·) (groups.getD key (Array.replicate 7 0)) row)
      if let some what := r.notModelled then reasons := reasons.count what
      if r.failures ≠ 0 then
        messages := messages.push s!"{t.name} ({t.source}): {r.failures}\n    {"\n    ".intercalate r.messages.toList}"
      if r.disputed ≠ 0 then disputed := disputed.push s!"{t.name} {hex r.disputed}"
    IO.println (row "tables" ["", "passed", "failed", "in full", "not run", "executions", "unspecified"])
    for (key, counts) in groups do IO.println (row key (counts.toList.map toString))
    unless reasons.isEmpty do
      IO.println "\nwhy tables were not run"
      for (key, n) in largest reasons o.show' do IO.println s!"{padLeft 7 (toString n)}  {key}"
    unless disputed.isEmpty do
      IO.println s!"\nbits compared by a table that the model leaves undefined\n    {"\n    ".intercalate disputed.toList}"
    unless messages.isEmpty do
      IO.println s!"\n{messages.size} failures"
      for message in messages.toList.take o.show' do IO.println message
    return if messages.isEmpty then 0 else 1

def traces (dir : System.FilePath) (o : Options) : IO UInt32 := do
  let file ← IO.FS.readBinFile (dir / "traces.bin")
  match parseTraces file with
  | .error message => IO.eprintln message; return 1
  | .ok all =>
    let mut groups : Std.TreeMap String (Array Trace) compare := {}
    for t in all do
      if o.categories.isEmpty || o.categories.contains t.category then
        groups := groups.insert t.category ((groups.getD t.category #[]).push t)
    if groups.isEmpty then IO.eprintln "no traces"; return 1
    let mut total := Array.replicate 8 0
    let mut reasons : Tally := {}
    let mut disputed : Tally := {}
    let mut messages := #[]
    IO.println (row "steps of" ["traces", "steps", "passed", "failed", "unspecified",
      "not modelled", "skips", "whole"])
    for (category, traces) in groups do
      match Corpus.parse (← IO.FS.readBinFile (dir / s!"{category}.bin")) with
      | .error message => IO.eprintln s!"{category}: {message}"; return 1
      | .ok corpus =>
        let mut counts := Array.replicate 8 0
        let tasks := traces.map fun t => Task.spawn fun () => match corpus.cases[t.case]? with
          | some case => t.replay file case corpus.blobs[case.blob]!
          | none => { failed := 1, messages := #[s!"{category}: no case {t.case}"] }
        for task in tasks do
          let r := task.get
          counts := Array.zipWith (· + ·) counts #[1, r.passed + r.failed + r.unspecified
            + r.notModelled, r.passed, r.failed, r.unspecified, r.notModelled, r.skips, r.ends]
          reasons := r.reasons.foldl (·.count ·) reasons
          disputed := r.disputed.foldl (·.count ·) disputed
          messages := messages ++ r.messages
        IO.println (row category (counts.toList.map toString))
        (← IO.getStdout).flush
        total := Array.zipWith (· + ·) total counts
    IO.println (row "total" (total.toList.map toString))
    for (title, t) in [("why steps were not checked", reasons),
        ("flags compared by the corpus that the manuals leave undefined", disputed)] do
      unless t.isEmpty do
        IO.println s!"\n{title}"
        for (key, n) in largest t o.show' do IO.println s!"{padLeft 7 (toString n)}  {key}"
    unless messages.isEmpty do
      IO.println s!"\n{messages.size} failures"
      for message in messages.toList.take o.show' do IO.println message
    return if messages.isEmpty then 0 else 1

/-- What the lines of totals leave out. -/
def report (total : VectorOutcome) (o : Options) : IO UInt32 := do
  for (title, keys) in [("why forms were not checked", total.reasons),
      ("flags the corpus has and the model leaves undefined", total.disputed)] do
    unless keys.isEmpty do
      IO.println s!"\n{title}"
      for (key, n) in largest (keys.foldl (·.count ·) {}) o.show' do
        IO.println s!"{padLeft 7 (toString n)}  {key}"
  unless total.messages.isEmpty do
    IO.println s!"\n{total.messages.size} failures"
    for message in total.messages.toList.take o.show' do IO.println message
  return if total.failed = 0 then 0 else 1

def vectors (dir : System.FilePath) (o : Options) : IO UInt32 := do
  if deriveVectorHash ≠ pinnedVectorHash then
    IO.eprintln s!"the derivation gives {hex deriveVectorHash.toNat}, the recorder {hex pinnedVectorHash.toNat}"
    return 1
  let mut total : VectorOutcome := {}
  let show' (name : String) (r : VectorOutcome) : IO Unit := do
    IO.println (row name ([r.cases, r.passed, r.failed, r.unspecified, r.notModelled].map toString))
    (← IO.getStdout).flush
  IO.println (row "vector forms" ["cases", "passed", "failed", "unspecified", "not modelled"])
  for (name, file) in ← corpusFiles dir do
    if isVectors file && (o.categories.isEmpty || o.categories.contains name) then
      match parseVectorSections file with
      | .error message => IO.eprintln s!"{name}: {message}"; return 1
      | .ok sections =>
        let mut tasks := #[]
        for s in sections do
          match s.parse file with
          | .error message => IO.eprintln s!"{name}: {message}"; return 1
          | .ok rows =>
            for i in [0:(rows.size + chunk - 1) / chunk] do
              tasks := tasks.push <| Task.spawn fun () =>
                (rows.extract (i * chunk) ((i + 1) * chunk)).foldl
                  (fun out row => out.add (row.replay s!"{name}/{s.name}")) ({} : VectorOutcome)
        let r := tasks.foldl (fun out task => out.add task.get) ({} : VectorOutcome)
        show' name r
        total := total.add r
  if total.cases = 0 then IO.eprintln "no vector forms"; return 1
  show' "total" total
  report total o

/-- Adds up what the tasks of each group found, a line to a group. -/
def reportGroups (title : String) (tasks : Array (String × Task VectorOutcome)) (o : Options) :
    IO UInt32 := do
  let mut total : VectorOutcome := {}
  let mut groups : Array (String × VectorOutcome) := #[]
  for (group, task) in tasks do
    let r := task.get
    total := total.add r
    groups := match groups.findIdx? (·.1 = group) with
      | some i => groups.modify i fun (name, all) => (name, all.add r)
      | none => groups.push (group, r)
  IO.println (row title ["runs", "passed", "failed", "unspecified", "not modelled"])
  for (name, r) in groups.push ("total", total) do
    IO.println (row name ([r.cases, r.passed, r.failed, r.unspecified, r.notModelled].map toString))
  if total.cases = 0 then IO.eprintln s!"no {title}"; return 1
  report total o

/-- The integer forms, a group to a line. -/
def integers (dir : System.FilePath) (o : Options) : IO UInt32 := do
  match parseIntegers (← IO.FS.readBinFile (dir / "integer.bin")) with
  | .error message => IO.eprintln message; return 1
  | .ok file =>
    let memory := file.memory
    let mut tasks : Array (String × Task VectorOutcome) := #[]
    let mut first := 0
    while first < file.forms.size do
      let group := file.forms[first]!.group
      let mut next := first
      while next < file.forms.size && next < first + chunk && file.forms[next]!.group = group do
        next := next + 1
      let forms := file.forms.extract first next
      if o.categories.isEmpty || o.categories.contains group then
        tasks := tasks.push (group, Task.spawn fun () =>
          forms.foldl (fun out form => out.add (form.replay file.tables memory)) {})
      first := next
    reportGroups "integer forms" tasks o

/-- The x87 register stacks, a line to a file. -/
def stacks (dir : System.FilePath) (o : Options) : IO UInt32 := do
  let mut tasks : Array (String × Task VectorOutcome) := #[]
  for (file, data) in ← corpusFiles dir do
    if isStacks data then
      match parseStacks data with
      | .error message => IO.eprintln s!"{file}: {message}"; return 1
      | .ok groups =>
        for g in groups do
          if o.categories.isEmpty || o.categories.contains g.name then
            tasks := tasks.push (file, Task.spawn fun () => g.replay)
  reportGroups "x87 stacks" tasks o

/-- The floating-point operations, a line to a file. -/
def operations (dir : System.FilePath) (o : Options) : IO UInt32 := do
  let mut tasks : Array (String × Task VectorOutcome) := #[]
  for (file, data) in ← corpusFiles dir do
    if isOperations data then
      let parsed := do
        let f ← runReader readOperationFile data
        return (f.tables, ← f.sets.mapM (runReader readOperandSet))
      match parsed with
      | .error message => IO.eprintln s!"{file}: {message}"; return 1
      | .ok (tables, sets) =>
        for (name, bytes) in tables do
          if o.categories.isEmpty || o.categories.any (name.startsWith ·) then
            tasks := tasks.push (file, Task.spawn fun () =>
              match runReader (readOperation name sets) bytes with
              | .ok t => t.replay o.full
              | .error message => { cases := 1, failed := 1, messages := #[s!"{name}: {message}"] })
  reportGroups "operations" tasks o

/-- The footprints or the fault priorities, a group to a line. `--full` replays every position, not
only where outcomes change. -/
def footprints (path : System.FilePath) (o : Options) : IO UInt32 := do
  if fnv footprintPattern ≠ pinnedPatternHash then
    IO.eprintln "the window's pattern is not the recorder's"; return 1
  match parseFootprints (← IO.FS.readBinFile path) with
  | .error message => IO.eprintln message; return 1
  | .ok file => match footprintBase file with
    | .error message => IO.eprintln message; return 1
    | .ok base =>
      let window := footprintPattern
      let mut tasks : Array (String × Task VectorOutcome) := #[]
      for (group, forms) in file.groups do
        if o.categories.isEmpty || o.categories.contains group then
          let mut first := 0
          while first < forms.size do
            let from' := first
            tasks := tasks.push (group, Task.spawn fun () =>
              (forms.extract from' (from' + chunk)).zipIdx.foldl (init := {}) fun out (form, i) =>
                out.add (form.replay file base group (from' + i) window o.full))
            first := first + chunk
      reportGroups "forms" tasks o

def opcodes (dir : System.FilePath) (o : Options) : IO UInt32 := do
  let mut tasks := #[]
  for space in ["legacy", "vex", "evex"] do
    for (long, bits) in [(true, "64"), (false, "32")] do
      let bytes ← IO.FS.readBinFile (dir / s!"opcodes_{space}{bits}.bin")
      match OpcodeMap.outcomes bytes with
      | .error message => IO.eprintln s!"{space}{bits}: {message}"; return 1
      | .ok runs =>
        tasks := tasks.push (space ++ bits, Task.spawn fun () => OpcodeMap.check space long runs)
  let mut messages := #[]
  IO.println (row "encodings" ["agreed", "wrong", "not modelled", "not compared"])
  for (name, task) in tasks do
    let t := task.get
    IO.println (row name ([t.agreed, t.wrong.size, t.notModelled, t.notCompared].map toString))
    messages := messages ++ t.wrong.map (s!"{name} {·}")
  for message in messages.toList.take o.show' do IO.println message
  return if messages.isEmpty then 0 else 1

/-- The x87 functions no format has exactly: whatever the model gives of a result has to be the
processor's. -/
def transcendentals (dir : System.FilePath) (o : Options) : IO UInt32 := do
  match ApproximationGroup.parse (← IO.FS.readBinFile (dir / "approx.bin")) with
  | .error message => IO.eprintln message; return 1
  | .ok groups =>
    let mut messages := #[]
    IO.println (row "function" ["records", "passed", "failed", "unspecified", "all known"])
    for (name, f, _) in ApproximationGroup.x87Functions do
      let mut (records, unspecified, failed, whole) := (0, 0, 0, 0)
      for g in groups do
        if g.name = name then
          for (x, y, status, results) in g.records do
            records := records + 1
            match ApproximationGroup.difference g.control f x y status results with
            | .error _ => unspecified := unspecified + 1
            | .ok (all, found) =>
              if all then whole := whole + 1
              unless found.isEmpty do
                failed := failed + 1
                messages := messages.push
                  s!"{name} fcw {hex g.control.toNat} {hex x.toNat} {hex y.toNat}: {", ".intercalate found.toList}"
      let passed := records - failed - unspecified
      IO.println (row name ([records, passed, failed, unspecified, whole].map toString))
    for message in messages.toList.take o.show' do IO.println message
    return if messages.isEmpty then 0 else 1

def main : List String → IO UInt32
  | ["counts", dir] => counts dir
  | "check" :: dir :: options => match parseOptions options {} with
    | .ok o => check dir o
    | .error message => do IO.eprintln message; return 2
  | "tables" :: dir :: options => match parseOptions options {} with
    | .ok o => tables dir o
    | .error message => do IO.eprintln message; return 2
  | "opcodes" :: dir :: options => match parseOptions options {} with
    | .ok o => opcodes dir o
    | .error message => do IO.eprintln message; return 2
  | "traces" :: dir :: options => match parseOptions options {} with
    | .ok o => traces dir o
    | .error message => do IO.eprintln message; return 2
  | "vectors" :: dir :: options => match parseOptions options {} with
    | .ok o => vectors dir o
    | .error message => do IO.eprintln message; return 2
  | "integers" :: dir :: options => match parseOptions options {} with
    | .ok o => integers dir o
    | .error message => do IO.eprintln message; return 2
  | "footprints" :: file :: options => match parseOptions options {} with
    | .ok o => footprints file o
    | .error message => do IO.eprintln message; return 2
  | "stacks" :: dir :: options => match parseOptions options {} with
    | .ok o => stacks dir o
    | .error message => do IO.eprintln message; return 2
  | "operations" :: dir :: options => match parseOptions options {} with
    | .ok o => operations dir o
    | .error message => do IO.eprintln message; return 2
  | "transcendentals" :: dir :: options => match parseOptions options {} with
    | .ok o => transcendentals dir o
    | .error message => do IO.eprintln message; return 2
  | _ => do IO.eprintln usage; return 2
