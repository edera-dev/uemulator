# hwcorpus

Records what a real x86 CPU does with generated instruction snippets and compiled C programs, and
writes the results out as unit tests (`crates/uemulator/src/cpu/hwcorpus/`) that replay each case
on the interpreter and the JIT. Design, categories, the bugs it found and the known failures:
`docs/plans/37-hardware-corpus.md`. The file format: `docs/spec/hardware-corpus-format.md`.

Needs an x86_64 Linux host with AVX-512 (F, BW, DQ, VL, VBMI, VBMI2, IFMA, VNNI,
VPOPCNTDQ), GFNI, VAES, VPCLMULQDQ, SHA, ADX and AVX-VNNI, plus clang, gcc and binutils.

    python3 hack/hwcorpus/gen.py              # every category
    python3 hack/hwcorpus/gen.py avx512 x87   # some
    python3 hack/hwcorpus/gen.py --tests-only # rewrite the .rs modules from the recorded data

`--tests-only` runs nothing on the host: use it after editing `known_failures.txt`. The
generators are deterministic (fixed seeds), so re-recording on another capable host gives the
same cases; only the expected records could differ, where the vendors do.

- `gen.py`: the driver. A category returns `Case`s (and, for programs, shared code blobs).
- `hwcorpus.py`: `Case`, `Flags` (which arithmetic flags are undefined and so not compared),
  the seeded `Rng`, the assembler (clang, one section per case; a case it rejects is dropped),
  the host runner, and the writers.
- `categories_int.py`, `categories_vec.py`, `categories_misc.py`, `categories_user.py`,
  `programs.py`: the generators, written from the SDM and the APM, not from the emulator's code.
  `categories_user.py` is ring 3 as Linux sets it up: faults, segments, addressing, state images.
- `opcode_space.py`: enumerates every legacy, VEX and EVEX encoding and asks the host which exist.
  `sweep.py` makes a case with random operands for each, `opcode_map.py` records which are #UD
  (`gen.py opcode_map`).
- `decode.py`, `decode_probe.c`: how long arbitrary byte strings are as instructions, and what
  becomes of them (`docs/plans/52-formal-corpus.md`, "Decoding"). It has its own hunting mode.
- `segments.py`, `code16.py`: segmentation and 16-bit code (`segment_state.py`, `segments.h`); `docs/plans/52-formal-corpus.md` describes them.
- `hunt.py`: records and replays any number of fresh cases without keeping them:

      python3 hack/hwcorpus/hunt.py sweep64 --seed 7 --repeats 20
- `tables.py`, `tables_spec.py`, `tables.c`: one instruction over all its inputs or a dense grid of
  them (`docs/spec/hardware-corpus-format.md`, "Tables"), kept as hashes and, where small, in full.
- `undefined.py`, `undefined_table.py`, `approx.py`, `host_only.py`, `provenance.py`: what the manuals
  leave undefined or approximate, what only the recording host has, and which host that is
  (`docs/plans/52-formal-corpus.md`). `provenance.json` says which processor recorded each data file.
- `crosshost.py`: replays the recorded cases on this host and says where it differs from the one that
  recorded them.
- `sequences.py`: random programs of 5 to 200 instructions, for how instructions work together; its
  parts are `sequences_generate.py` (the generator and its profiles), `sequences_forms.py` (what it
  asks the host about each vector and x87 encoding), `sequences_program.py` (linking, and which flags
  are undefined where) and `sequences_cases.py` (the cases hunting found). `sequences.py hunt`,
  `minimise` and `show`: `docs/plans/52-formal-corpus.md`, "Random sequences".
- `smc_categories.py`: self-modifying code and bytes that decode two ways (`hunt.py smc`).
- `litmus.py`: litmus tests of the memory ordering, on several processors at once. The tests are in
  `litmus_tests.py`, the x86-TSO model that says what they allow in `litmus_tso.py`, and
  `litmus_runner.c` with `litmus_driver.S` runs them. Not part of `gen.py`.
- `float_tables.py`, `float_operations.py`, `float_x87.py`, `float_values.py`, `float_runner.c`: floating-point
  operations as tables over operands and modes, `float_images.py`: x87 register stacks with exceptions
  unmasked (`--file float_wrapped`: overflow and underflow scaled), `float_sequences.py`: chains with sticky flags. `float_tables.py` and `float_images.py` have a `hunt` of their own.
- `runner.c`, `enter.S`: run a case natively and print its record. `runner --derive-hash` prints
  the hash `state_derivation_matches_the_recorder` checks, which pins the state derivation the
  Rust side duplicates.
- `compiled.py`: many more kernels (`programs/compiled/`, C and Rust) and random C programs
  (`compiled_random.py`) from gcc, clang and rustc with the options of `compiled_builds.py`.
  `compiled.py select` chooses what the `compiled64` and `compiled32` categories hold by what each
  build executes on this host (`compiled_trace.c`), and `compiled.py hunt` records and replays
  fresh programs without keeping them.
- `traces.py`, `trace.c`: single-step traces of the cases the other categories have, a transition
  per instruction (`data/traces.bin`; `docs/plans/52-formal-corpus.md`). `traces.py --full programs
  --cases 0:64` records and replays every step under `target/`, and `--show stepping/0` prints a
  trace. Run `traces.py` after regenerating a category it takes cases from.
- `trace_cases.py`: the categories made for it, `stepping` and `programs32`.
- `programs/kernels.c`: the freestanding C kernels. `programs/runtime32.c` is what the compilers
  call from 32-bit ones.
- `coverage.py`: which of the encodings the host has are reached by a case, by which categories and
  how often, why the rest are not, and which flags are never compared (`--missing` lists the forms;
  `--counts` only counts the cases of each file). Its tables are in `docs/plans/52-formal-corpus.md`.
- `lean.sh`: builds the Lean package in `lean/`, compares its reading of the corpus with the Python
  one and runs its model on every case. It needs a Lean toolchain (elan, `PATH` or `LEAN_HOME`).
- `vector.py`: integer, logic, permute, mask and memory-moving vector forms in a compact format of
  their own, recorded by `vector_runner.c`. Not part of `gen.py`:
  `vector.py record`, `check` and `hunt`; rows that found a bug are in `vector_found.txt`.
- `known_failures.txt`: cases that fail by design, turned into `#[ignore]` tests.

Run the tests with `cargo test --release -p uemulator --lib hwcorpus` (add `-- --ignored` for
the known failures). A failure prints the snippet, the starting value of every operand it names,
and each difference from the hardware, for the interpreter and the JIT separately.
