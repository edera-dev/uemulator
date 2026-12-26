# JIT: toward one host instruction per guest instruction

**Status:** done on aarch64 as far as Results says (2026-12-22): 4.8 host instructions per guest instruction over the plan-45 rows, from 10.2, and 1.65x in time (geometric means). How the generator works now is in `06-jit.md`; What is left lists what comes next.

The goal is that a guest instruction with a host equivalent compiles to that instruction, and that what cannot be one (a memory access through the soft TLB, a `call` with a shadow stack) costs as few as its semantics allow. aarch64 comes first; what is a decision rather than an encoding belongs in the shared lowering layer (`48-jit-lowering-layer.md`) so x86-64 and WebAssembly get it too.

## The metric

Host instructions per guest instruction, counted where blocks execute. It does not depend on machine load, so work on it can go on in parallel. It is not exact: the guest's clock is the host's, so timer interrupts differ from boot to boot. With the guest at fixed addresses (`FIXED_LAYOUT`) three boots agree within 0.1% on most rows and within 8% on memcpy and memset; `expansion.py --repeat` shows the range. It is not the goal by itself: this JIT has several changes behind it that removed instructions and no time (one probe per read-modify-write, one exit check instead of two, the vector cache across a self-loop), because an M-series core runs independent instructions nearly for free. A change that costs time, or that adds much complexity for a count nobody executes, is not kept.

| Tool | Gives | Needs a quiet machine |
|---|---|---|
| `hack/perf/jit/expansion.py --binary UEMU --only ROW` | expansion of one plan-45 row by role and by guest form, hot blocks with guest and host code side by side; `--save`, `--load`, `--against` compare two builds | no |
| `hack/perf/tcg/ab.py --counters` | seconds, host instructions and cycles of whole rows, builds interleaved | instructions no; time and cycles yes |

`expansion.py` needs a build with `--features jit-profile` (`cargo build --release -p uemulator-cli --features jit-profile`), whose blocks count their executions; it subtracts a run of `bench.only=none`, the boot. `jit/profile.rs` has the roles. `a64.rs` attributes each emitted word to the innermost role; code that no role wraps counts as compute, which includes flag handling on live flags and the vector gates. It works on the x86-64 and WebAssembly JITs too (`06-jit.md`, "Counting what generated code costs").

Comparing two copies of one binary with `ab.py` gave medians up to 5% apart over six rounds, lowest cycles 1–3% apart and lowest instructions 0.03% apart. So: report the lowest round, use at least six, and do not believe a time difference under 3%.

## Sharing the machine

`hack/perf/lock.py` keeps measurements and builds from disturbing each other, across all worktrees of the repository (the lock files are in the common git directory):

- `lock.py work -- CMD` for builds, tests and instruction counts. Half as many run at once as there are CPUs, first come, first served.
- `lock.py quiet -- CMD` for anything timed. It waits for running work to finish, holds new work back, waits for the load to settle, and runs alone. Keep it short: everyone waits.

Nothing timed outside `lock.py quiet` is evidence.

## Baseline

At `1bb79fc`, Apple M5 Max, one vCPU, host instructions per guest instruction in blocks:

| Row | Expansion | Row | Expansion |
|---|---:|---|---:|
| gzip-compress | 8.06 | shell-text | 9.88 |
| gzip-decompress | 6.89 | cpu-int | 11.54 |
| openssl-sha256 | 7.73 | cpu-fp | 12.07 |
| openssl-sha512 | 6.91 | mem-memcpy | 12.51 |
| openssl-aes-256-cbc | 10.14 | mem-memset | 11.73 |
| openssl-aes-128-ctr | 6.71 | mem-read | 5.63 |
| openssl-chacha20 | 8.94 | mem-latency | 8.26 |
| openssl-rsa2048-sign | 10.39 | vec-sse2 | 12.95 |
| shell-fork-exec | 9.31 | vec-avx2 | 21.25 |
| shell-builtins | 10.46 | vec-avx512 | 28.96 |

Where they go, by form:

| Form | Host instructions | Mostly |
|---|---:|---|
| `call rel32`, `ret` | 47–50, 42–43 | shadow stack 17–18, exit 12–17, probe 7; a return landing is 16 more |
| `inc`/`dec r32` | 8, or 35–37 | the carry read back from a deferred record inline |
| load, store | 10, 12 | probe 7; the code check after a store 2 |
| `cmp m8, imm` | 17 | probe 6, flag record 4 |
| `push`, `pop` | 13–23, 26–44 | probe |
| `shr r, imm`, `sbb r, imm` | 12–16, 16 | flags |
| `mov r, r`, `movzx r, r`, `add r, r` | 2–3, 4, 8 | copies through scratch registers; the flag record |
| `mulsd`/`addsd xmm`, packed | 13–17, 34–49 | guards for host-exact results |
| side exit, link entry | 8–12, 5 | flag record 4–8; deadline and exit request |

## Results

`1bb79fc` against `8527bdf`, Apple M5 Max, one vCPU. Seconds are medians of eight interleaved rounds under `lock.py quiet` with the guest's addresses random (`ab.py --random-layout`); expansion is the median of three boots at fixed ones.

| Row | Before, s | After, s | Speedup | Expansion before | after |
|---|---:|---:|---:|---:|---:|
| gzip-compress | 2.21 | 1.92 | 1.15x | 8.07 | 4.77 |
| gzip-decompress | 0.70 | 0.48 | 1.44x | 6.91 | 3.49 |
| openssl-sha256 | 0.66 | 0.50 | 1.32x | 7.77 | 3.35 |
| openssl-sha512 | 0.67 | 0.22 | 3.13x | 6.94 | 2.59 |
| openssl-aes-256-cbc | 1.40 | 0.62 | 2.26x | 10.16 | 3.75 |
| openssl-aes-128-ctr | 0.77 | 0.52 | 1.47x | 6.73 | 3.07 |
| openssl-chacha20 | 0.82 | 0.35 | 2.36x | 8.94 | 3.54 |
| openssl-rsa2048-sign | 1.84 | 1.15 | 1.61x | 10.45 | 5.11 |
| shell-fork-exec | 0.85 | 0.54 | 1.58x | 9.33 | 4.71 |
| shell-builtins | 2.51 | 1.46 | 1.71x | 10.69 | 6.13 |
| shell-text | 4.45 | 3.15 | 1.41x | 9.96 | 5.12 |
| cpu-int | 1.26 | 1.00 | 1.26x | 11.54 | 6.24 |
| cpu-fp | 0.51 | 0.22 | 2.35x | 12.08 | 3.71 |
| mem-memcpy | 0.55 | 0.57 | 0.98x | 12.34 | 7.66 |
| mem-memset | 0.41 | 0.41 | 1.00x | 11.79 | 7.33 |
| mem-read | 0.69 | 0.54 | 1.29x | 5.63 | 4.21 |
| mem-latency | 2.39 | 2.40 | 1.00x | 8.40 | 5.54 |
| vec-sse2 | 1.81 | 0.79 | 2.29x | 12.95 | 4.87 |
| vec-avx2 | 0.61 | 0.18 | 3.35x | 21.23 | 6.92 |
| vec-avx512 | 0.46 | 0.20 | 2.30x | 28.81 | 9.55 |

The boot takes 0.72 s instead of 0.76 s. Copying, filling and pointer chasing did not get faster: the first two are a few bulk instructions and the third waits for memory.

With four vCPUs on threads the fences that a bulk copy needs cost mem-memcpy 4 to 5% in three measurements and 12% in one; the other four rows measured were unchanged.

**Some boots were much slower.** In one of the eight, vec-sse2 took 2.44 s and twice the host instructions, more than before this work; shell-builtins (1.77 and 2.04 s) and openssl-aes-128-ctr (0.64 s) had such boots too. It depends on the guest's addresses, in two ways, found by moving the stack in small steps with the rest of the layout fixed:

- Two hot pages in one slot of the soft TLB. vec-sse2 with its stack page in a slot of its arrays, about 33 of 4096 positions, reproduces the slow boot (57.65G host instructions against 57.63G): a vector access had no way to the slot's displaced entry but the interpreter. Such probes, shared ones and stack runs now look there out of line (`06-jit.md`, "Displaced TLB entries").
- A range that shares one probe and lies across a page. The stack at 2 of 128 positions costs openssl-aes-128-ctr 40% more instructions, which is its slow boot, still faster than before this work (0.77 s); 2 of 256 cost vec-sse2 9%. This is as it was.

The two slow boots of shell-builtins were not reproduced. A shared slot is the likely cause: it is what makes the row slow at fixed addresses.

Before and after the first fix, at fixed addresses; seconds are medians of five interleaved rounds under `lock.py quiet`:

| Row | Before, s | After, s | Before, G instructions | After |
|---|---:|---:|---:|---:|
| vec-sse2, stack in a slot of its arrays | 2.45 | 0.86 | 57.7 | 29.9 |
| vec-sse2, stack in the slot of its constants | not timed | not timed | 280.4 | 35.9 |
| shell-builtins | 3.21 | 2.43 | 75.9 | 60.7 |
| shell-text | 4.14 | 3.69 | 104.6 | 95.6 |
| openssl-sha512 | 0.35 | 0.23 | 9.5 | 5.8 |
| openssl-aes-128-ctr, stack across a page | 0.65 | 0.65 | 17.2 | 17.8 |

The boot and the other rows kept their instruction counts within 0.7%. The results table above is from before this fix, and its random-address boots were not run again.

What the instructions that are left are for, in shell-text (5.12): probes 1.79, the work itself 1.51, exits 0.75, flag records 0.74, everything else 0.33. A register move is one instruction, an 8-byte load 7.2, `call` 27 and `ret` 20.

## Tried and not kept

| Idea | Why not |
|---|---|
| host `bl`/`ret` pairs for guest calls | built; at most 0.5% fewer instructions on the rows and no visible time |
| a second link slot per exit, instruction fusion, narrow ALU forms, wider use of bit-scan instructions | under 0.5% each |
| longer vector probe groups, stack runs inside probe groups | at most 1.1% |
| flags kept live around a loop (`azenla/jit-loop-flags`, local) | mem-read 1.05x, cpu-int 1.03x, aes-256-cbc 1.02x, others nothing; below the 3% on two rows asked for beyond noise |
| the JIT inside a Hypervisor.framework VM with the host MMU (`azenla/jit-hvf-spike`, local) | works: gzip-compress 1.32 to 1.37x and mem-read 1.47x with the guest isolated, but shell-text 1.00x and fork+exec 1.04 to 1.09x, against the code before this work. The bar was 1.4x on gzip-compress |

Removing instructions is worth less than it looks: gzip-compress runs 1.6x fewer host instructions and is 1.15x faster. The core was already running the probes beside the real work.

## What is left

- Ranges that share a probe and lie across a page (above): under 1% on average by estimate, but 40% for an unlucky process. A block could be translated with its groups split where the stack pointer of the moment puts the boundary, or once more without groups after many such misses. Either has to hold still when processes with other layouts share the block, and in the persistent cache.
- Pages that share a TLB slot still cost an out-of-line lookup per probe, and the interpreter for locked instructions, `rep` strings and `movd`/`movq`. shell-builtins at fixed addresses takes 2.43 s against 1.46 s at random ones.
- The soft TLB probe, now the largest share. Only the host MMU removes it; the VM prototype has to be measured again against this code and with two vCPUs.
- x86-64 and WebAssembly, which got the fixes but few of the gains.
- Vector loops of several blocks, and flags live around a loop.

## Research

Prior art (read as papers, code and FEX's instruction-count tests; Rosetta 2, FEX, Box64, Captive, QEMU derivatives):

- User-mode translators reach 1.2 to 1.7 host instructions per guest instruction. No system-mode one with a soft TLB is near that: QEMU's published figure is 17, Captive's 10 with the host MMU. The memory access is the difference, not the arithmetic.
- With about a third of guest instructions touching memory, a seven-instruction probe alone adds about 2.3 per guest instruction. Below about 3:1 needs the host MMU.
- `FEAT_AFP` (FPCR.NEP, AH, FIZ) makes scalar SSE one host instruction, if FPSR's cumulative flags are read only where the guest can see MXCSR.
- Apple's PF and AF bits in NZCV cannot be enabled from macOS. The deferred record is already the right answer for them. (Since macOS 26 an entitled process reportedly can, with TSO: `52-user-mode.md`, "The macOS entitlement". Not tried here.)
- Inside a Hypervisor.framework VM the JIT would own 4 KiB stage-1 page tables and could turn on hardware TSO, which removes both reasons `47-host-mmu.md` gave against the host MMU on a Mac. Nobody is known to have built that; what it costs has to be measured on a standalone prototype first.

## Workstreams

All landed except E, a measured "not yet", and the parts named under Tried and not kept.

| | Area | Target |
|---|---|---|
| A | flag producers and consumers: `inc`/`dec`, `adc`/`sbb`, `setcc`, shifts; FlagM and CSSC | one host instruction where the flags are live or dead |
| B | register-direct lowering: `mov`, `movzx`, `movsx`, shifts, `lea`, `imul`, `cmov`, BMI | no copy through a scratch register |
| C | `r8`–`r11` pinned | no loads or stores for a guest register |
| D | probe merging by base register, address arithmetic folded into the access | a second access through one base in 1–3 |
| F | `call`, `ret`, shadow stack, link entries and return landings | half of today's |
| G | scalar and packed floating point through `FEAT_AFP` | one, while MXCSR masks everything |
| H | the vector register cache and lane moves; integer SSE and AVX | one per 128-bit lane |
| I | `push`/`pop`, string instructions, the code check after a store | one probe per run of stack accesses |
| K | flag records not stored when the linked successor overwrites them | no record on those exits |
| E | a prototype of the JIT in a VM (research only) | a measured yes or no |
