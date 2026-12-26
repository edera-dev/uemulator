# The hardware corpus as an oracle for a formal model

**Status:** in progress.

Plan 37's corpus was built to find emulator bugs. This plan makes it exact and broad enough that a formal model of x86-64 in Lean can be checked against it: for every step a program can take in user mode, what the silicon did, with nothing left to the reader of the Rust code.

What a formal model needs that a regression corpus does not:

- **One instruction at a time.** A model is a step function, so a case should be one transition: state, bytes, state. A compiled program checked only at its end says little about which step is wrong.
- **Whole input spaces where they are small, dense grids where they are not.** An 8-bit add has 2^17 inputs; all of them can be recorded.
- **Decoding as a function.** From bytes to an instruction length, or to #UD or #GP, for arbitrary bytes and prefixes and not only for encodings somebody formed properly.
- **What is touched, not only what changes.** The bytes an instruction reads and writes, and which fault wins when several apply.
- **Undefined behaviour named as such.** A result the manuals leave open must be recorded, marked, and never mistaken for architecture.
- **The memory model.** What several processors may observe.
- **A format that can be read without the emulator.** Written down, exported, and read by a Lean program.

## Rules

- Every expectation comes from the host CPU. Nothing is computed by a model and nothing is edited by hand.
- A committed expectation is compared with the emulator unless the manuals of both vendors leave it open or the vendors differ; then the data still holds what the host did, and says that it is not compared and why.
- Provenance (vendor, family, model, stepping, microcode, CPUID features) goes with the data.
- Recording the same thing twice gives the same bytes. A case whose outcome varies between runs is dropped or recorded as varying, never kept by luck.
- An emulator bug the data finds is fixed, with the case as its test. One that cannot be fixed is listed in `known_failures.txt` with its reason.

## Parts

### Transitions: single-step traces

### Tables: exhaustive and grid inputs

### Decoding

### Segmentation and 16-bit code

### Footprints, alignment checks and fault priority

### Memory ordering and self-modifying code

### Undefined, vendor-specific and host-only behaviour

All of it comes from one Intel processor (`hack/hwcorpus/provenance.json`, written by `provenance.py`: family, model, stepping, microcode as the hypervisor shows it, and the CPUID leaves a result can depend on; `--check` says whether the host is the same one). Nothing here was measured on an AMD processor. What the manuals say is written down from memory, in `undefined_table.py`, which marks the rows it is not sure of.

**Undefined flags and results.** `hack/hwcorpus/undefined.json` has a row per mnemonic, operand size and condition on the count: what the SDM and the APM leave defined, unchanged or undefined, and for each undefined flag, C code or result the rule this processor follows, as a formula over the instruction's inputs. A rule is written only if it held for every sample, on operands with extra weight on the edges; every undefined item found had one, so none depends on anything but the instruction's own inputs and the old flags.

    python3 hack/hwcorpus/undefined.py check      # the table against the masks of the sweep and the other categories
    python3 hack/hwcorpus/undefined.py measure    # rewrite undefined.json from this host
    python3 hack/hwcorpus/undefined.py verify --seed 2 --samples 20000   # the rules, on fresh operands

`check` lists every place where a mask differs from the table, and fails on one that `undefined.py` does not explain. The other categories did not compare the CF of `sar` with a count of the size or more, which both manuals define; the `undefined` category does. The other way round, they compare the ZF of `bt` and its family, which the APM may call undefined, and a few flags of `shld` and `shrd` with a 16-bit operand and a count above 16.

The `undefined` category (1,145 cases) runs each row through the emulator and compares what is defined under exactly that condition. What is not compared is labelled in the case: the flags mask, override 40 (a general register) with 41 (its undefined bits), or 42 (a bit per general register that another processor may answer differently). The recorded state is always the host's.

**Approximations.** `approx.py` measures `rcpps`, `rsqrtps`, `vrcp14`, `vrsqrt14` and the eight x87 transcendental instructions against exact integer arithmetic (`approx_exact.py`). `approx.json` has the result: all 2^32 single precision inputs of the first four, 2^26 doubles of `vrcp14pd` and `vrsqrt14pd`, and random and edge operands of the x87 ones in every rounding mode. On this host `rcpps` is a function of the top 11 fraction bits and `rsqrtps` of the top 10 and the exponent's parity, the exponent only scales the result, the scalar forms agree, no flag is raised, and all four are monotonic; so the two 12-bit ones are tables a model can hold.

`data/approx.bin` (9,539 records, a format of its own described in `approx.rs`) has inputs with what the host answered. The replay does not ask the emulator for the host's bits. It asks for the exact special cases, the exception flags, C2, the sign, and a value close enough: for the reciprocals within the documented bound (1.5 x 2^-12 and 2^-14) of the exact quotient or root, in integers; for the x87 ones at most 1 ulp from the host's answer rounding to nearest and 2 otherwise, which is as far apart as two results within the documented bounds can be (1 ulp and 1.5; 1.35 for `fyl2x` and `fyl2xp1` with y other than 1 rounding to nearest, no bound for them otherwise, where this host reaches a little over 1.5) when ours is correctly rounded. `approx.py verify` holds the host itself to the documented bounds against the exact value. The `approx_forms` category (244 cases) has every form of the four reciprocals with masks, broadcasts, merges, memory and MXCSR's DAZ and FTZ, on inputs whose result is exact.

**x87 pointers, state images, selectors.** The `undefined_state` category (371 cases) reads FIP, FCS, FOP, FDP and FDS from eight kinds of image after 30 kinds of instruction, in 64-bit and 32-bit code, with MXCSR_MASK, the components XINUSE reports, `lar`, `lsl`, `verr` and `verw` on Linux's selectors and the FS and GS bases. This host writes FCS and FDS as zero and updates FOP and FDP only at an unmasked exception (CPUID 7 EBX bits 13 and 6); a processor with neither bit, which is what the emulator models, updates them at every instruction that is not a control one. So those are compared only where both kinds agree.

**What the emulated processor does not have.** `hack/hwcorpus/host_only/` holds 1,240 AVX512-FP16 cases, one for each encoding (`fp16.bin`), 154 of AMX with all tiles before and after (`amx.bin`, in a format `host_only.py` describes), and 22 of TSX, `serialize`, `cldemote` and the load tracking hints (`misc.bin`). The emulator answers them with #UD, which `opcode_map` checks, so they have no Rust tests.

    python3 hack/hwcorpus/host_only.py check      # run them again and compare
    python3 hack/hwcorpus/host_only.py record --seed 7 --scale 20 --output DIRECTORY

A transaction may abort for no reason of the program's, so those cases retry until one commits, or until one aborts with the program's own code; how often is not recorded. `ldtilecfg` accepts a `start_row` past the rows and a width that is no multiple of 4, and the tile instructions after it are then #UD.

**Making more.** `gen.py undefined undefined_state approx_forms` and `approx.py record` write the committed files again, byte for byte. `hunt.py undefined --seed N --repeats N` and `approx.py verify --seed N --samples N` make and check fresh ones.

**Not recorded.** `rdtsc`, `rdrand`, `rdpid` and the like, which are not functions of the case; `sgdt`, `sidt` and `smsw`, which Linux emulates under UMIP; `enqcmd` and `pconfig`, which need a device or ring 0; aborts of transactions by conflict or capacity; and the FP16 estimates (`vrcpph`, `vrsqrtph`) as anything but this host's answers.

### Format, export and the Lean reader

## Not reachable

The recorder is a user process, so ring 0 (paging structures, control registers, interrupt delivery, SVM and VMX) cannot be recorded here: the recording host has no KVM device, no loadable modules and no `/dev/mem`.

## Bugs found and fixed

- The x87 transcendental instructions were computed in the host's double precision: up to 11 bits short, no flags, no C2 for operands of 2^63 and more, wrong results for some infinities, zeros and denormals, and a result that depended on the host's libm. They are now in software (`cpu/x87_float/transcendental.rs`), within the documented bounds in every rounding mode.
- `fnstenv`, `fnsave`, `fxsave` and the xsave family did not hold the last x87 instruction's pointers and opcode, and gdb showed zeros. The emulator now keeps them the way AMD's processors do.
- `vrcp14` and `vrsqrt14` took denormal operands for zeros and flushed denormal results whatever MXCSR said; only DAZ and FTZ make them do that.
- `emms` left TOP where it was; it clears it, like the other MMX instructions.
- A load of a denormal single or double with the denormal exception unmasked did not push the value. The recording host pushes it and then has the exception pending.
