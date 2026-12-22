# JIT: toward one host instruction per guest instruction

**Status:** foundation built (2026-12-21): the expansion profile, the host counters and the measurement lock. The workstreams below are in progress.

The goal is that a guest instruction with a host equivalent compiles to that instruction, and that what cannot be one (a memory access through the soft TLB, a `call` with a shadow stack) costs as few as its semantics allow. aarch64 comes first; what is a decision rather than an encoding belongs in the shared lowering layer (`48-jit-lowering-layer.md`) so x86-64 and WebAssembly get it too.

## The metric

Host instructions per guest instruction, counted where blocks execute. It is exact and does not depend on machine load, so work on it can go on in parallel. It is not the goal by itself: this JIT has several changes behind it that removed instructions and no time (one probe per read-modify-write, one exit check instead of two, the vector cache across a self-loop), because an M-series core runs independent instructions nearly for free. A change that costs time, or that adds much complexity for a count nobody executes, is not kept.

| Tool | Gives | Needs a quiet machine |
|---|---|---|
| `hack/perf/jit/expansion.py --binary UEMU --only ROW` | expansion of one plan-45 row by role and by guest form, hot blocks with guest and host code side by side; `--save`, `--load`, `--against` compare two builds | no |
| `hack/perf/tcg/ab.py --counters` | seconds, host instructions and cycles of whole rows, builds interleaved | instructions no; time and cycles yes |

`expansion.py` needs a build with `--features jit-profile` (`cargo build --release -p uemulator-cli --features jit-profile`), whose blocks count their executions; it subtracts a run of `bench.only=none`, the boot. `jit/profile.rs` has the roles. `a64.rs` attributes each emitted word to the innermost role; code that no role wraps counts as compute, which includes flag handling on live flags and the vector gates.

Comparing two copies of one binary with `ab.py` gave medians up to 5% apart over six rounds, lowest cycles 1–3% apart and lowest instructions 0.03% apart. So: report the lowest round, use at least six, and do not believe a time difference under 3%.

## Sharing the machine

`hack/perf/lock.py` keeps measurements and builds from disturbing each other, across all worktrees of the repository (the lock files are in the common git directory):

- `lock.py work -- CMD` for builds, tests and instruction counts. A few run at once.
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

## Research

Prior art (read as papers, code and FEX's instruction-count tests; Rosetta 2, FEX, Box64, Captive, QEMU derivatives):

- User-mode translators reach 1.2 to 1.7 host instructions per guest instruction. No system-mode one with a soft TLB is near that: QEMU's published figure is 17, Captive's 10 with the host MMU. The memory access is the difference, not the arithmetic.
- With about a third of guest instructions touching memory, a seven-instruction probe alone adds about 2.3 per guest instruction. Below about 3:1 needs the host MMU.
- `FEAT_AFP` (FPCR.NEP, AH, FIZ) makes scalar SSE one host instruction, if FPSR's cumulative flags are read only where the guest can see MXCSR.
- Apple's PF and AF bits in NZCV cannot be enabled from macOS. The deferred record is already the right answer for them.
- Inside a Hypervisor.framework VM the JIT would own 4 KiB stage-1 page tables and could turn on hardware TSO, which removes both reasons `47-host-mmu.md` gave against the host MMU on a Mac. Nobody is known to have built that; what it costs has to be measured on a standalone prototype first.

## Workstreams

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
