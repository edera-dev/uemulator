# hwcorpus

Records what a real x86 CPU does with generated instruction snippets and compiled C programs, and
writes the results out as unit tests (`crates/uemulator/src/cpu/hwcorpus/`) that replay each case
on the interpreter and the JIT. Design, categories, the bugs it found and the known failures:
`docs/plans/37-hardware-corpus.md`.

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
- `hunt.py`: records and replays any number of fresh cases without keeping them:

      python3 hack/hwcorpus/hunt.py sweep64 --seed 7 --repeats 20
- `runner.c`, `enter.S`: run a case natively and print its record. `runner --derive-hash` prints
  the hash `state_derivation_matches_the_recorder` checks, which pins the state derivation the
  Rust side duplicates.
- `traces.py`, `trace.c`: single-step traces of the cases the other categories have, a transition
  per instruction (`data/traces.bin`; `docs/plans/52-formal-corpus.md`). `traces.py --full programs
  --cases 0:64` records and replays every step under `target/`, and `--show stepping/0` prints a
  trace. Run `traces.py` after regenerating a category it takes cases from.
- `trace_cases.py`: the categories made for it, `stepping` and `programs32`.
- `programs/kernels.c`: the freestanding C kernels. `programs/runtime32.c` is what the compilers
  call from 32-bit ones.
- `known_failures.txt`: cases that fail by design, turned into `#[ignore]` tests.

Run the tests with `cargo test --release -p uemulator --lib hwcorpus` (add `-- --ignored` for
the known failures). A failure prints the snippet, the starting value of every operand it names,
and each difference from the hardware, for the interpreter and the JIT separately.
