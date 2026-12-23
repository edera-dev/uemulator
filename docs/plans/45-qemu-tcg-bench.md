# uemulator against QEMU TCG

**Status:** round 5 measured (2026-12-18): with the JIT work of plans 46, 47 and 48 and round 16 of `20-jit-perf.md` merged, every row on the x86-64 host is ahead of QEMU except sequential reads, which tie it. That row is also the one that got slower than main, which is not explained yet. Round 4 was the first run on that host, with native times. The harness is `hack/perf/tcg/`; rerun it after JIT work and add a round below.

Boot time, gzip, openssl, shell, scalar CPU, memory and vector throughput of the same Linux guest on uemulator and on upstream QEMU's TCG, on the same host.

## How to run

```
hack/perf/tcg/image.py          # target/tcg-bench/{vmlinuz-virt,initramfs.gz}
hack/perf/tcg/run.py --rounds 5 --json target/tcg-bench/results.json
```

`image.py` builds one initramfs: Alpine's minirootfs (demo.py's pinned 3.24.3 release) with GNU gzip and the openssl CLI from the same branch, a fixed RSA key, the static `tcgbench` (`hack/perf/tcg/tcgbench.c`) and an `/init` that runs every workload between `BEGIN name` and `END name` on the serial console, then powers off. `run.py` boots it on both emulators, alternating QEMU and uemulator in each round, and times every row on the **host's** clock between console lines, so neither guest's clock is trusted. The `clock` row (a host-timed `sleep 5`) checks that both guests' clocks keep real time anyway. Every workload prints a checksum or digest, and `run.py` flags any row whose results differ between the emulators or between rounds. Round 1's comparison kept only each emulator's last round (fixed since); in it, none differed.

Same for both:
- the kernel, initramfs and command line (`console=ttyS0 quiet`);
- 1 vCPU and 1024 MiB;
- a 16550 console and no NIC, disk or RNG;
- cold start, with no persistent JIT cache.

The boot rows end at the first line `/init` prints. "Direct kernel" is uemulator's `--firmware none` against QEMU's `-kernel` through SeaBIOS's linuxboot. "UEFI firmware" is uemulator's built-in firmware against QEMU with Homebrew's `edk2-x86_64-code.fd` as pflash.

### Keeping the code paths equal

The CPUs differ. QEMU's `-cpu max` has AVX2, FMA, AES-NI, SHA-NI and VAES but no AVX-512 or VPCLMULQDQ. uemulator's EPYC model has all of AVX-512. So:
- **openssl** runs with `OPENSSL_ia32cap=:~0x5C42D0230000` on both. This masks AVX-512F/DQ/IFMA/CD/BW/VL, VBMI, VBMI2, VPCLMULQDQ, VNNI, BITALG and VPOPCNTDQ, so both guests take the same AVX2 + AES-NI + SHA-NI paths.
- **tcgbench** is built for baseline x86-64. Its vector rows are intrinsics under explicit `target` attributes, so each row runs the same instructions on both. `vec-avx512` runs only where CPUID offers AVX-512F/BW, so it is uemulator-only.
- gzip and busybox have no runtime dispatch. musl's `memcpy`/`memset` are `rep movs`/`rep stos`.

## Round 1 (2026-12-17)

Environment:
- **Host:** Apple M3 Max (14 cores: 10 performance, 4 efficiency), 36 GiB, macOS 27.3 (26C60), arm64.
- **QEMU:** 11.1.4 (Homebrew), `qemu-system-x86_64 -accel tcg -M q35 -cpu max -smp 1 -m 1024 -nodefaults -display none -serial stdio`.
- **uemulator:** 5e257dc, release build, aarch64 JIT, `advanced boot --firmware none --memory 1024 --cpus 1 --console serial --disable-rng`.
- **Guest:** Linux 6.18.58-0-virt (Alpine 3.24), OpenSSL 3.5.10, GNU gzip and busybox from Alpine 3.24, and tcgbench built with musl-gcc `-O2 -static`.

Medians of 5 interleaved rounds, in host wall seconds (lower is better). Speed Difference is QEMU's time ÷ uemulator's, so above 1x means uemulator is faster. Run-to-run spread (max − min over the median) was under 5% on most rows. It reached 11–25% on QEMU's openssl-aes/sha256, shell-builtins and mem-latency rows, and 14–29% on uemulator's fork-exec and shell-text rows.

| Benchmark | QEMU TCG | uemulator | Speed Difference |
|---|---:|---:|---:|
| boot (direct kernel) | 2.00 s | 0.95 s | 2.11x |
| boot (UEFI firmware) | 3.42 s | 0.97 s | 3.53x |
| gzip -6 compress (24 MiB) | 3.73 s | 3.09 s | 1.21x |
| gzip decompress (3 × 24 MiB) | 1.93 s | 1.24 s | 1.55x |
| openssl dgst sha256 (16 × 24 MiB) | 3.25 s | 1.89 s | 1.72x |
| openssl dgst sha512 (4 × 24 MiB) | 0.95 s | 6.00 s | 0.16x |
| openssl enc aes-256-cbc (6 × 24 MiB) | 3.98 s | 2.10 s | 1.89x |
| openssl enc aes-128-ctr (8 × 24 MiB) | 3.92 s | 1.82 s | 2.16x |
| openssl enc chacha20 (4 × 24 MiB) | 3.59 s | 3.88 s | 0.92x |
| openssl rsa2048 sign (100 processes) | 3.79 s | 2.41 s | 1.57x |
| shell: fork+exec `/bin/true` × 1500 | 3.79 s | 1.34 s | 2.82x |
| shell: builtin arithmetic loop × 300k | 6.71 s | 4.75 s | 1.41x |
| shell: sort/uniq/grep/sed/awk pipeline | 13.64 s | 7.23 s | 1.89x |
| CPU integer (sieve, qsort, hash table, CRC-32) | 3.27 s | 3.99 s | 0.82x |
| CPU floating point (n-body, Mandelbrot) | 2.64 s | 1.72 s | 1.53x |
| memory: memcpy 64 MiB × 320 | 6.49 s | 0.78 s | 8.33x |
| memory: memset 64 MiB × 320 | 5.97 s | 0.69 s | 8.70x |
| memory: 64-bit load loop, 64 MiB × 96 | 1.76 s | 1.06 s | 1.66x |
| memory: random pointer chase, 20M loads | 3.78 s | 2.52 s | 1.50x |
| vector SSE2 (dot, saxpy, int sum, byte match) | 6.34 s | 2.61 s | 2.42x |
| vector AVX2 + FMA (same kernels) | 3.28 s | 0.89 s | 3.68x |
| vector AVX-512 (same kernels) | n/a (no AVX-512 in TCG) | 0.70 s | n/a |
| clock check: host-timed `sleep 5` | 5.01 s | 5.01 s | — |

### What the numbers say

- uemulator is faster on 18 of the 21 rows both can run. The biggest gaps are:
  - `rep movs`/`rep stos`, about 8.5x. uemulator moves 21–22 GB/s here, close to host memcpy speed (`23-guest-io-perf.md` has the same figure), so bulk copies probably run as host copies.
  - boot, 2–3.5x. On the UEFI row QEMU also pays for OVMF's own startup.
  - fork/exec, 2.8x. Probably page faults and TLB refills, but not profiled.
  - AVX2 kernels, 3.7x. The vector JIT (`39-vector-jit.md`) runs them on the host's vector unit.
- uemulator is slower on three rows, each a lead for the JIT:
  - **openssl sha512, 6.3x slower.** With AVX2 also masked (`OPENSSL_ia32cap=:~0x5C42D0230020`, OpenSSL's AVX path), uemulator takes 2.54 s against QEMU's 0.86 s. So the AVX2 SHA-512 code costs the most, but the AVX path is slow too, while SHA-256 (which runs on SHA-NI) is 1.7x faster. The cause, found after round 2, is `rorx` in the interpreter ("Where each row's time goes" below).
  - **integer CPU, 0.82x:** the sieve, qsort, a branchy hash probe and a byte-table CRC. The cause, found after round 2, is musl's `memcpy` sending bare `movsb` to the interpreter from qsort.
  - **chacha20, 0.92x:** close to even. The cause, found after round 2, is VEX `vpshufb` in the interpreter.

## Round 2 (2026-12-17): main at de7902a

Same host, QEMU, guest and harness as round 1. uemulator is at de7902a, which adds the aarch64 JIT work of `20-jit-perf.md` rounds 14 and 15: lazy flags evaluated in an aarch64 stub, deferred flag records, one `ldp` for the TLB probe, and guest r12 to r15 pinned in host registers. Every row's results matched between the emulators and across all 5 rounds. Slower rows are written as "N x slower" here.

| Benchmark | QEMU TCG | uemulator | Speed Difference |
|---|---:|---:|---:|
| boot, direct kernel (to first userspace line) | 2.00 s | 0.88 s | 2.28x |
| boot, UEFI firmware (QEMU uses OVMF) | 3.48 s | 0.90 s | 3.88x |
| gzip -6 compress (24 MiB) | 3.76 s | 2.71 s | 1.39x |
| gzip decompress (3 × 24 MiB) | 1.95 s | 1.08 s | 1.80x |
| openssl sha256 | 2.73 s | 1.86 s | 1.47x |
| openssl sha512 | 0.94 s | 5.93 s | 6.30x slower |
| openssl aes-256-cbc | 3.82 s | 1.77 s | 2.15x |
| openssl aes-128-ctr | 3.89 s | 1.62 s | 2.40x |
| openssl chacha20 | 3.55 s | 3.80 s | 1.07x slower |
| openssl rsa2048 sign (100 processes) | 3.72 s | 2.15 s | 1.73x |
| shell: fork+exec × 1500 | 3.69 s | 1.20 s | 3.06x |
| shell: builtin arithmetic loop | 6.67 s | 3.78 s | 1.76x |
| shell: sort/uniq/grep/sed/awk pipeline | 13.33 s | 6.01 s | 2.22x |
| CPU integer (sieve, qsort, hash, CRC) | 3.30 s | 3.85 s | 1.17x slower |
| CPU floating point (n-body, Mandelbrot) | 2.56 s | 1.63 s | 1.57x |
| memory: memcpy | 6.49 s | 0.77 s | 8.39x |
| memory: memset | 6.00 s | 0.68 s | 8.75x |
| memory: sequential 64-bit reads | 1.74 s | 0.86 s | 2.01x |
| memory: random pointer chase | 3.77 s | 2.67 s | 1.41x |
| vector SSE2 | 6.36 s | 2.42 s | 2.63x |
| vector AVX2 + FMA | 3.27 s | 0.87 s | 3.76x |
| vector AVX-512 | n/a (QEMU has none) | 0.69 s | n/a |

Against round 1, uemulator's times moved as follows:
- **Gained:** shell builtins (4.75 s to 3.78 s), shell text (7.23 s to 6.01 s), gzip (3.09 s to 2.71 s compress, 1.24 s to 1.08 s decompress), aes-256-cbc (2.10 s to 1.77 s), sequential reads (1.06 s to 0.86 s), boot (0.95 s to 0.88 s). That fits the round 14–15 changes, which speed up flag-heavy and register-heavy scalar code; no profile was taken.
- **Unchanged:** SHA-512 (still 6.3x slower), chacha20 and the integer CPU row (3.99 s to 3.85 s, still behind QEMU). The memcpy and memset rows and the vector rows also did not move, being bound elsewhere.

QEMU's spread was wider this round: shell-builtins varied 77% between rounds, though its median (6.67 s) matches round 1's. Its openssl and mem-read rows varied 12–20%. uemulator's direct-boot row varied 33%, from one slow run.

## Round 3 (2026-12-17): the fixes, on de7902a

Same host, QEMU, guest and harness as rounds 1 and 2. uemulator is de7902a plus the working tree of this round, release build, aarch64 JIT. Every row's results matched between the emulators and across all 5 rounds.

| Benchmark | QEMU TCG | uemulator | Speed Difference | Round 2 uemulator |
|---|---:|---:|---:|---:|
| boot, direct kernel (to first userspace line) | 2.01 s | 0.89 s | 2.27x | 0.88 s |
| boot, UEFI firmware (QEMU uses OVMF) | 3.42 s | 0.90 s | 3.79x | 0.90 s |
| gzip -6 compress (24 MiB) | 3.79 s | 2.72 s | 1.40x | 2.71 s |
| gzip decompress (3 × 24 MiB) | 1.98 s | 0.93 s | 2.13x | 1.08 s |
| openssl sha256 | 2.76 s | 1.86 s | 1.48x | 1.86 s |
| openssl sha512 | 0.95 s | 0.88 s | 1.07x | 5.93 s |
| openssl aes-256-cbc | 3.86 s | 1.86 s | 2.08x | 1.77 s |
| openssl aes-128-ctr | 3.80 s | 1.21 s | 3.15x | 1.62 s |
| openssl chacha20 | 3.54 s | 1.15 s | 3.07x | 3.80 s |
| openssl rsa2048 sign (100 processes) | 3.77 s | 2.20 s | 1.71x | 2.15 s |
| shell: fork+exec × 1500 | 3.79 s | 1.22 s | 3.10x | 1.20 s |
| shell: builtin arithmetic loop | 6.61 s | 3.77 s | 1.75x | 3.78 s |
| shell: sort/uniq/grep/sed/awk pipeline | 13.56 s | 6.20 s | 2.19x | 6.01 s |
| CPU integer (sieve, qsort, hash, CRC) | 3.00 s | 1.58 s | 1.90x | 3.85 s |
| CPU floating point (n-body, Mandelbrot) | 2.56 s | 1.65 s | 1.56x | 1.63 s |
| memory: memcpy | 6.49 s | 0.78 s | 8.34x | 0.77 s |
| memory: memset | 6.00 s | 0.68 s | 8.78x | 0.68 s |
| memory: sequential 64-bit reads | 1.73 s | 0.84 s | 2.05x | 0.86 s |
| memory: random pointer chase | 3.92 s | 2.26 s | 1.74x | 2.67 s |
| vector SSE2 | 6.35 s | 2.45 s | 2.59x | 2.42 s |
| vector AVX2 + FMA | 3.30 s | 0.88 s | 3.77x | 0.87 s |
| vector AVX-512 | n/a (QEMU has none) | 0.69 s | n/a | 0.69 s |

What was built, each with differential cases against the interpreter on all three backends unless it says otherwise:

- **rorx** (`VEX_BMI_RORX` in `emit.rs`, `emit_x64.rs`, `emit_wasm.rs`): a host rotate, flags untouched. SHA-512's 377.5M fallbacks went to 0.1M and the row from 5.93 s to 0.88 s, ahead of QEMU. That beats the 1.8–2.6 s estimated above: the 0.83 ns/insn rate assumed for the rest was too high. The x86-64 backend does not use the host's `rorx`, which needs BMI2.
- **Bare movs/stos/lods in 64-bit code** (`helpers::inline_long_string`; also cmps/scas on aarch64 and wasm): musl's `memcpy` tail loop. cpu-int's 114.7M fallbacks went to zero and the row from 3.85 s to 1.58 s. gzip decompress also gained (1.08 s to 0.93 s).
- **VEX vpshufb** (`VectorOp::ShuffleBytes` in the lane engine): a masked `tbl` on aarch64, `pshufb` on x86-64, `i8x16.swizzle` after an `and` with 0x8f on wasm. chacha20 went from 3.80 s to 1.15 s.
- **A direct-mapped large-page cache** (`Cpu::large_pages`, `large_page_slot`): 64 slots by 2 MiB region in place of 8 round robin, plus 4 scanned slots for 1 GiB leaves. The chase buffer is on transparent huge pages, and 32 of them thrashed eight slots, so 75% of TLB misses walked. Pointer chase 2.67 s to 2.26 s; the host's own chase of the same buffer takes 1.70 s.
- **A paging-structure cache** (`Cpu::page_tables`, `PageTableCacheEntry`): the page table behind each 2 MiB region, so a 4 KiB miss reads one entry instead of four. It is flushed by generation at every TLB flush, INVLPG and SVM world switch, and records EFER.NXE because WRMSR flushes nothing. With `transparent_hugepage=never` it took the chase from 2.76 s to 2.52 s (the guest's own timer, medians of 3); fork-exec did not move.
- **Rotates whose flags are dead** (`helpers::flags_dead_after`, now on every backend; it was WebAssembly-only): a register-destination `rol`/`ror` whose CF/OF a later register-only instruction of the block replaces no longer calls `helper_set_rotate_flags`. That call evaluated the lazy flags, which was 23% of aes-256-cbc's vCPU time. A memory destination always merges, because its store can end the block. aes-128-ctr went from 1.62 s to 1.21 s.
- **XSAVEC/XSAVES's init optimization** (`Cpu::xsave_compacted`, interpreter): components in their initial state are left out and their XSTATE_BV bit is clear, as the SDM defines (13.10, 13.11). Linux saves with XSAVES at every context switch, and the guest never touches its 1.6 KiB of AVX-512 state. Measured at a high load: aes-256-cbc 7.52 s to 7.46 s for the whole boot (about 1%), fork+exec unchanged.

**Why aes-256-cbc moved the other way** (1.77 s to 1.86 s):
- The row is `openssl enc … | md5sum` on one CPU, and the rotate change made md5sum faster.
- Retired instructions are the same (3.16G against 3.18G), but `rdfsbase`/`rdgsbase` went from 5k to 65k and syscalls from 60k to 89k: about 60k more context switches. A reader that outruns the writer wakes once per write instead of once per full pipe.
- An interleaved A/B with only the rotate change put it at 7.16 s against 7.03 s for the whole boot.
- So the row measures how the scheduler balances the two processes, not code generation. Each switch runs interpreted kernel paths (`xsaves`/`xrstors`, `rdfsbase`, `clac`/`stac`).

Profiled and left alone:
- **sha256 (1.48x):** `helper_whole_vector` (the SHA-NI helpers) is about half the vCPU thread at about 1.1 ns a call. No 1:1 lowering exists: aarch64's `sha256h`/`sha256h2` do four rounds and x86's `sha256rnds2` two. Inline code would have to fuse OpenSSL's `rnds2`/`pshufd`/`rnds2` sequence or compute the rounds in NEON.
- **cpu-fp:** no hot symbol; the time is in block code.
- **memcpy/memset:** the time is the host's own `memmove`/`memset` under `rep movs`/`rep stos`, 8–9x ahead of QEMU.
- **fork+exec, for PCIDs:** flat. `walk` and `translate` together are 22 samples of about 760, so tagging TLB entries by PCID was not built.

Checked:
- the full suites on aarch64, `--no-default-features`, x86-64 under Rosetta, and wasm32-wasip1 `jit::`;
- `--verify` lockstep over the sha512, chacha20, cpu-int, aes-256-cbc, aes-128-ctr and pointer-chase rows (no divergence);
- clippy on every target.

The x86-64 suite failed `realtime_idle_sleeps_for_a_short_deadline_and_time_is_what_the_host_clock_says` once at a load of 30. It passes alone: its wall clock starts before the test's own `Instant`, so load in between shortens what it measures.

## Round 4 (2026-12-18): an x86-64 Linux host, on c2aa7db

The first round off the Mac. Here the x86-64 backend runs, not the aarch64 one, so this round measures that backend against QEMU rather than repeating round 3.

Environment:
- **Host:** a cloud VM, Intel Xeon @ 2.3 GHz (4 vCPUs, AVX-512 and SHA-NI offered), 15 GiB, Ubuntu 24.04, Linux 6.18. No `/dev/kvm`.
- **QEMU:** 8.2.2 (Ubuntu's `qemu-system-x86`), with Ubuntu's `ovmf` for the UEFI row. Rounds 1–3 used 11.1.4, so QEMU's column is not comparable with theirs.
- **uemulator:** c2aa7db plus the harness fix below, release build, x86-64 JIT.
- **Guest and harness:** as before. The image was built with Ubuntu's `musl-gcc` (`CC=musl-gcc hack/perf/tcg/image.py`).

`run.py` used to find OVMF only where Homebrew puts it. It now also looks for `/usr/share/OVMF/OVMF_CODE_4M.fd`, with `OVMF_VARS_4M.fd` beside it as the variable store (`OVMF_VARS` overrides that).

**Native** is the same static `tcgbench` binary run directly on the host: 3 runs, median, timed around the whole process. The guest rows are timed between `BEGIN` and `END`, which also takes in the process's start and setup, so the two columns measure the same thing. Only the tcgbench rows have a native figure, because the other rows' binaries are Alpine's and are dynamically linked.

Medians of 5 interleaved rounds. Every row's results matched between the emulators and across rounds.

| Benchmark | Native | QEMU TCG | uemulator | Speed Difference | uemulator ÷ native |
|---|---:|---:|---:|---:|---:|
| boot, direct kernel | | 2.64 s | 1.63 s | 1.62x | |
| boot, UEFI firmware (QEMU uses OVMF) | | 4.34 s | 1.70 s | 2.55x | |
| gzip -6 compress | | 4.43 s | 4.77 s | 1.08x slower | |
| gzip decompress | | 2.41 s | 1.49 s | 1.62x | |
| openssl sha256 | | 5.25 s | 3.30 s | 1.59x | |
| openssl sha512 | | 1.73 s | 1.34 s | 1.29x | |
| openssl aes-256-cbc | | 6.27 s | 3.65 s | 1.72x | |
| openssl aes-128-ctr | | 5.64 s | 1.99 s | 2.84x | |
| openssl chacha20 | | 8.60 s | 1.34 s | 6.41x | |
| openssl rsa2048 sign (100 processes) | | 14.83 s | 4.91 s | 3.02x | |
| shell: fork+exec × 1500 | | 18.48 s | 4.16 s | 4.44x | |
| shell: builtin arithmetic loop | | 7.61 s | 8.13 s | 1.07x slower | |
| shell: sort/uniq/grep/sed/awk pipeline | | 15.43 s | 13.33 s | 1.16x | |
| CPU integer | 1.56 s | 3.68 s | 3.55 s | 1.04x | 2.3x |
| CPU floating point | 0.14 s | 3.72 s | 2.76 s | 1.35x | **20x** |
| memory: memcpy | 3.07 s | 10.80 s | 6.73 s | 1.60x | 2.2x |
| memory: memset | 0.88 s | 6.97 s | 3.10 s | 2.25x | 3.5x |
| memory: sequential 64-bit reads | 0.66 s | 3.06 s | 3.17 s | 1.04x slower | 4.8x |
| memory: random pointer chase | 3.25 s | 5.72 s | 4.70 s | 1.22x | 1.45x |
| vector SSE2 | 0.46 s | 9.99 s | 3.76 s | 2.65x | 8.2x |
| vector AVX2 + FMA | 0.096 s | 130.46 s | 1.28 s | 102x | 13x |
| vector AVX-512 | 0.075 s | n/a | 0.99 s | n/a | 13x |

Spread (max − min over the median) was wide on this VM:
- uemulator: fork+exec 4.05–7.35 s, memcpy 4.95–7.03 s, memset 1.82–3.59 s and rsa2048 4.67–6.20 s. Rounds 3 and 4 were the slow ones on all four rows at once, which looks like the host, not the guest.
- QEMU: fork+exec 16.5–21.4 s.
- Native memcpy: 2.90–3.78 s.

### What the numbers say

- **Four rows tie or lose to QEMU:** gzip compress, shell builtins, sequential reads and integer CPU. On the M3 Max these rows were 1.4–2x ahead (round 3). They are the register- and flag-heavy scalar rows. Rounds 14 and 15 of `20-jit-perf.md` (pinned guest registers, deferred flag records, a flags stub) made the aarch64 backend faster on exactly that kind of code. None of it is on the x86-64 backend, which still reads and writes every guest register through `Cpu::gpr` in memory. That is the likeliest cause, but no profile has been taken.
- **QEMU 8.2's AVX2 is a helper per instruction.** At 130 s it is two orders of magnitude off. The row says more about that QEMU build than about uemulator, and 11.1 (round 3: 3.30 s) has no such gap.
- **Against native, floating point is the outlier at 20x.** n-body and Mandelbrot are scalar SSE2 double arithmetic, which the backend should lower one-to-one on an x86-64 host. Next are the vector rows (8–13x) and sequential reads (4.8x). Sequential reads are a soft-TLB probe in front of every load (`47-host-mmu.md`). None of these has been profiled yet.
- **Pointer chase is 1.45x native.** It is bound by DRAM misses on both sides, so that is close to the floor. It is the only row near native.

## Round 5 (2026-12-18): the JIT work of plans 46, 47 and 48 and round 16 of 20-jit-perf.md, on the x86-64 host

Same host, QEMU and harness as round 4. uemulator is main (c2aa7db) with these open pull requests merged together, built and timed as one tree:
- #54, #63 and #65: the parity census and the shared lowering layer (`48-jit-lowering-layer.md`);
- #59, #60 and #68: pinned guest registers, deferred flag records and a lazy-flags stub on x86-64;
- #64 and #69: transition counters and forward regions (`46-jit-regions.md`);
- #57: the 16-byte soft-TLB entry (`47-host-mmu.md`);
- #55, #61, #62 and #66: round 16 of `20-jit-perf.md`.

None of them is merged yet. Some conflicted with each other, and they were resolved by hand for this build. Where #66 and #68 both rebuild the host flags from the lazy record, #68's stub was kept at the two condition sites. The merged tree passes the library's 18,354 tests.

There were two runs of 5 interleaved rounds each. One timed QEMU against the merged build. The other timed main against the merged build, by standing in a small wrapper for QEMU in `run.py`. **vs QEMU** comes from the first run and **vs main** from the second. **÷ native** divides the merged build's time by round 4's native one. In both runs, every row's results matched between the two builds and across rounds.

| Benchmark | Native | QEMU TCG | uemulator | vs QEMU | vs main | ÷ native |
|---|---:|---:|---:|---:|---:|---:|
| boot, direct kernel |  | 2.46 s | 1.66 s | 1.48x | 1.04x slower |  |
| boot, UEFI firmware (QEMU uses OVMF) |  | 4.03 s | 1.73 s | 2.32x | 1.03x slower |  |
| gzip -6 compress |  | 4.39 s | 4.10 s | 1.07x | 1.16x |  |
| gzip decompress |  | 2.47 s | 1.24 s | 1.99x | 1.21x |  |
| openssl sha256 |  | 5.49 s | 1.08 s | 5.09x | 3.02x |  |
| openssl sha512 |  | 1.71 s | 1.28 s | 1.33x | 1.00x |  |
| openssl aes-256-cbc |  | 6.40 s | 2.45 s | 2.61x | 1.48x |  |
| openssl aes-128-ctr |  | 5.96 s | 1.63 s | 3.65x | 1.22x |  |
| openssl chacha20 |  | 8.63 s | 1.18 s | 7.30x | 1.07x |  |
| openssl rsa2048 sign (100 processes) |  | 15.05 s | 4.74 s | 3.18x | 1.07x |  |
| shell: fork+exec × 1500 |  | 17.72 s | 4.89 s | 3.62x | 1.13x |  |
| shell: builtin arithmetic loop |  | 8.00 s | 6.96 s | 1.15x | 1.14x |  |
| shell: sort/uniq/grep/sed/awk pipeline |  | 16.30 s | 12.25 s | 1.33x | 1.13x |  |
| CPU integer | 1.56 s | 3.60 s | 2.52 s | 1.43x | 1.25x | 1.6x |
| CPU floating point | 0.14 s | 3.80 s | 1.91 s | 1.99x | 1.42x | 13.7x |
| memory: memcpy | 3.07 s | 10.50 s | 3.56 s | 2.95x | 1.21x | 1.2x |
| memory: memset | 0.88 s | 6.31 s | 1.34 s | 4.71x | 1.08x | 1.5x |
| memory: sequential 64-bit reads | 0.66 s | 2.86 s | 2.83 s | 1.01x | 1.24x slower | 4.3x |
| memory: random pointer chase | 3.25 s | 5.43 s | 3.51 s | 1.55x | 1.02x | 1.1x |
| vector SSE2 | 0.46 s | 10.09 s | 3.08 s | 3.27x | 1.22x | 6.7x |
| vector AVX2 + FMA | 0.096 s | 130.36 s | 1.26 s | 103.56x | 1.11x | 13.1x |
| vector AVX-512 | 0.075 s | n/a | 0.98 s | n/a | 1.05x | 13.0x |

### What the numbers say

- **Against QEMU,** every row is now ahead except sequential reads, which tie. The four rows that tied or lost in round 4 are ahead: gzip compress, shell builtins, integer CPU and sequential reads (the last by 1%).
- **Against main,** the merged build is faster on 18 of the 22 rows. The largest gains:
  - sha256 3.0x, from SHA-NI running as host instructions;
  - floating point 1.42x, from checking the host's MXCSR flags instead of the operands;
  - aes-256-cbc 1.48x and integer CPU 1.25x, from the pinned registers and the flag work.
- **Within 4% of main either way:** sha512, pointer chase and the two boot rows.
- **Sequential reads got slower: 2.51 s on main against 3.11 s** (slower in all 5 rounds; the median ratio is 0.81).
  - The guest loop is one block that loops back to itself (`mov rdx,[rax]; add rax,8; add rsi,rdx; cmp rax,rcx; jne`).
  - Deferring flags at first stored the `cmp` record on that back edge on every iteration. That cost 12% and is fixed in #60.
  - The rest is not explained. Bisected over the merge, 6 interleaved rounds each, the slowdown builds up over several steps, each near the noise:
    - the x86-64 register and flag work: 0.91x;
    - plus the regions PRs: 0.95x;
    - plus the lowering layer and #66: 0.91x;
    - all of it: 0.81x.
  - It needs a profile of the loop's generated code against main's before these PRs merge.
- **Distance to native,** for the rows with a native time:
  - near it: memcpy 1.2x, pointer chase 1.1x, memset 1.5x and integer CPU 1.6x;
  - far from it: floating point 14x, sequential reads 4.3x, and the vector rows 7–13x.

  What floating point has left, per round 16, is each instruction's result going back to `Cpu` memory and the vector cache around it. That makes keeping guest XMM registers in host registers the next lever. For sequential reads it is the per-iteration deadline and exit-request checks at the loop's back edge (`46-jit-regions.md`, phase 2), then the soft-TLB probe.

## Where each row's time goes, and how to make it faster (2026-12-17, de7902a)

### What was measured

Each row was booted on its own with `--debug`, whose exit dump counts the retired instructions and the instructions sent through the interpreter (`helper_exec`), keyed by opcode:

```
uemulator advanced boot --firmware none --kernel target/tcg-bench/vmlinuz-virt \
  --initramfs target/tcg-bench/initramfs.gz --memory 1024 --cpus 1 --console serial \
  --disable-rng --debug \
  --cmdline "console=ttyS0 quiet bench.mode=all bench.ia32cap=:~0x5C42D0230000 bench.only=ROW"
```

`bench.only=none` gives the baseline: boot, the info lines and making the corpus. It retired 11.57G instructions and sent 24.7M to the interpreter. The table below subtracts it from every row. The boot row is its own `bench.mode=boot` run.

How to read the histogram keys (`cpu/decode.rs`, `histogram_label`):
- `op=` holds the opcode map in its high bits: `0x0XX` is the one-byte map, `0x1XX` is 0F, `0x12XX` is 0F38 and `0x13XX` is 0F3A.
- `/n` is ModRM.reg.
- `rep=1` is an F3 prefix and `rep=2` an F2 prefix.

Limits of these numbers:
- Each count comes from one run. The times are round 2's medians.
- "Fallbacks" counts only `helper_exec`. Dedicated helpers do not appear in it: `helper_whole_vector`, the flag stubs, the float lane code, `Cpu::rep_bulk`. So a row with no fallbacks still has out-of-line work in it.
- `rep movs` and `rep stos` count one retired instruction per element. That is why the memcpy and memset ns/insn figures are not comparable with the other rows.

The host figures below come from a C program run natively on the same M3 Max at `-O2`, timing only the loop after setup, with the same sizes as the guest rows: memcpy 0.36 s, memset 0.18 s, and a 20M-step pointer chase over 64 MiB in 1.70 s. The host chase uses a random cycle over 8-byte slots, the guest one over cache lines. Both miss to DRAM on nearly every step, so they are comparable but not identical. tcgbench's own timer also excludes setup (allocation, the initial `memset`, building the cycle). In the `--debug` runs it read memcpy 0.735 s, memset 0.683 s and latency 2.748 s, within 5% of the host-timed rows, so setup is a small part of those rows.

| Row | uemulator | Retired (G) | ns per retired insn | Fallbacks (M) | Largest fallbacks |
|---|---:|---:|---:|---:|---|
| boot, direct kernel | 0.88 s | 1.37 | 0.64 | 0.4 | iretq, swapgs/invlpg (`0x101/7`) |
| gzip compress | 2.71 s | 5.76 | 0.47 | 0.0 | — |
| gzip decompress | 1.08 s | 2.56 | 0.42 | 3.6 | movdqu xmm, m128 (`0x16f rep=1 mem`) 2.7M, rep movsb 0.8M |
| openssl sha256 | 1.86 s | 1.93 | 0.96 | 0.7 | clac/stac, rep movsb |
| openssl sha512 | 5.93 s | 2.14 | 2.77 | 380.9 | **rorx r64 (`0x13f0 rep=2 vex`) 377.5M**, VEX vpshufb 3.1M |
| openssl aes-256-cbc | 1.77 s | 3.18 | 0.56 | 0.7 | clac/stac |
| openssl aes-128-ctr | 1.62 s | 3.53 | 0.46 | 0.9 | clac/stac, rep movsb |
| openssl chacha20 | 3.80 s | 2.00 | 1.90 | 32.3 | **VEX vpshufb (`0x1200 p66 vex`) 31.5M** |
| openssl rsa2048 sign | 2.15 s | 3.42 | 0.63 | 0.5 | div r64 0.1M, movsb |
| shell fork+exec | 1.20 s | 1.94 | 0.62 | 0.8 | clac/stac, rep stosb, iretq, mov from CR |
| shell builtins | 3.78 s | 7.99 | 0.47 | 2.3 | movsb (`0x0a4`, no rep) 2.3M |
| shell text | 6.01 s | 14.46 | 0.42 | 14.9 | x87 fld/fstp/fild/fistp/arith (`0x0db`–`0x0df`) 11M, movsb 1.6M, addsd m64 1.5M |
| CPU integer | 3.85 s | 3.61 | 1.07 | 114.8 | **movsb (`0x0a4`, no rep) 114.7M** |
| CPU floating point | 1.63 s | 1.62 | 1.01 | 0.0 | — |
| memcpy | 0.77 s | 2.85 | (0.27) | 0.7 | rep movsq ≥ 512 bytes (to `rep_bulk`) |
| memset | 0.68 s | 2.85 | (0.24) | 0.7 | rep stosq ≥ 512 bytes (to `rep_bulk`) |
| sequential reads | 0.86 s | 4.19 | 0.21 | 0.1 | — |
| pointer chase | 2.67 s | 0.29 | (9.2) | 0.1 | — (retired includes building the cycle) |
| vector SSE2 | 2.42 s | 5.67 | 0.43 | 0.0 | — |
| vector AVX2 + FMA | 0.87 s | 1.05 | 0.83 | 0.5 | vfmadd132ps, vextracti128/vextractf128, vmovq r64, xmm (once per kernel call) |
| vector AVX-512 | 0.69 s | 0.53 | 1.30 | 0.7 | EVEX vfmadd132ps, the same extracts |

### What one fallback costs

Masking AVX2 as well (`:~0x5C42D0230020`) sends SHA-512 down OpenSSL's AVX path. That path needs no rorx and sent almost nothing to the interpreter (24.9M in the whole boot, the same as the baseline). It took 2.54 s against the AVX2 path's 5.93 s.

So the 377.5M rorx fallbacks cost roughly (5.93 − 2.54) / 377.5M ≈ 9 ns each. This is rough, because the two paths run different instruction mixes.

The same method applied to chacha20 gives about 70 ns per VEX vpshufb:
- Its other 1.97G instructions, at the 0.83 ns per instruction the AVX2 row measures, account for about 1.6 s of the 3.80 s.
- That leaves about 2.2 s for 31.5M vpshufb.

That is the same order of magnitude as round 8 of `20-jit-perf.md`, which put a VEX instruction in the interpreter at 250 ns or more, because `exec_vex_vector` snapshots the vector register file.

### The three rows that lose to QEMU

**openssl sha512: 6.3x slower. Cause: rorx.**
- **What happens:** OpenSSL's AVX2 + BMI2 SHA-512 does its 64-bit rotates with `rorx` (VEX map 0F3A F0, F2 prefix): 377.5M of its 2.14G instructions. rorx is not lowered on any backend.
  - The BMI match arm (`emit.rs`, `emit_x64.rs`, `emit_wasm.rs`: "BMI1/BMI2 (VEX.LZ, map 0f38)") covers only map 0F38.
  - `diff_alu.rs` already runs rorx against the interpreter, so the differential test exists.
- **Fix:** lower rorx r32/r64 (register and memory source) on all three backends. It is a rotate by an immediate with no flags:
  - aarch64: one `ror` (`extr`).
  - x86-64: `mov` + `ror`. The host's own `rorx` needs BMI2, which the x86-64 backend does not assume.
  - WebAssembly: `i64.rotr`.
- **Expected:** 5.93 s minus about 9 ns per rorx gives roughly 1.8–2.6 s; the AVX path's 2.54 s is the upper end. That is still 2–2.7x behind QEMU's 0.94 s.
- **What remains after that:**
  - The AVX path ran 3.0G instructions at 0.85 ns each, about twice the typical rate, with nothing in the interpreter. So the cost is in out-of-line or long inline sequences that the histogram cannot see. Candidates are VEX.128 `vpalignr` and `vpsrlq`/`vpsllq` by an immediate, `shrd`, and `helper_whole_vector`, none checked.
  - A `sample` profile of `openssl dgst -sha512` with the AVX2 path masked, mapped onto the code pages as in round 15, is the next step.
  - The AVX2 path also has 3.1M VEX vpshufb (byte swaps), which the chacha20 fix covers.

**openssl chacha20: 1.07x slower. Cause: VEX vpshufb.**
- **What happens:** OpenSSL's AVX2 ChaCha20 rotates by 8 and by 16 with `vpshufb` (31.5M). Legacy `pshufb` already runs through `helper_whole_vector` (`helpers.rs`, `WholeVectorOp::ShuffleBytes`). The VEX.128 and VEX.256 forms reach the interpreter.
- **Fix, in two steps:**
  1. Route VEX.128 and VEX.256 vpshufb through the existing `ShuffleBytes` helper per 128-bit lane: the three-operand form, and zeroing the upper half for VEX.128. That removes the interpreter's snapshot cost on every backend at once.
  2. Then lower it inline, per 128-bit lane:
     - aarch64: `tbl`, with the indices ANDed with 0x8f first. x86 zeroes a byte when the index's bit 7 is set and otherwise uses bits 3:0. After the AND, an index with bit 7 set is 128 or more, which `tbl` turns into zero.
     - WebAssembly: `i8x16.swizzle` after the same AND. swizzle zeroes any index of 16 or more, so without the AND an index such as 0x13 would wrongly give zero.
     - x86-64: the host's `pshufb` only where `emit_x64`'s host feature check finds SSSE3; otherwise keep the helper.
  - It belongs with the VEX forms of `39-vector-jit.md`, tested in `jit/diff_vex.rs`.
- **Expected:** with about 2.2 s of fallbacks removed, about 1.6–1.7 s, roughly 2.1x faster than QEMU.

**CPU integer: 1.17x slower. Cause: musl's memcpy tail.**
- **What happens:** musl's x86_64 `memcpy` (disassembled from the static tcgbench) copies the unaligned head and the tail below 8 bytes with a single `movsb` in a loop. A 4-byte copy costs `rep movsq` with rcx = 0 and then four bare `movsb`.
  - musl's `qsort` moves its 4-byte elements with `memcpy` (its `cycle` calls `memcpy` twice per element moved, checked in the disassembly), so sorting 1M of them sends 114.7M bare `movsb` to the interpreter.
  - Round 10 lowered `rep movs`/`rep stos` up to 512 bytes, but not the forms without a rep prefix.
- **Fix:** lower bare movs/stos (and lods, which costs nothing extra) at every element size on all three backends. A bare movs is the inline rep path with one element and no rcx update. It needs the same direction-flag handling and segment rules (`helpers.rs`, `string_iterations`).
- **Expected:**
  - At 9 ns per fallback this is about 1 s, which would bring the row to about 2.8 s, ahead of QEMU's 3.30 s.
  - It also helps every musl binary in this guest: 24M of the baseline's fallbacks (making the corpus), 2.3M in shell-builtins, 1.6M in shell-text and some in rsa.
- **After that:** split the row in `tcgbench.c` (sieve, qsort, hash probe and CRC timed apart) before going further. The sieve and the hash probe are store-heavy and miss-heavy over 4–128 MiB, so the soft TLB is the likely next limit (see the pointer chase).

### The rows uemulator already wins

**Boot, direct (2.28x) and UEFI (3.88x).**
- **Measured:** 1.37G instructions at 0.64 ns. 0.4M fallbacks (iretq, swapgs, invlpg, `mov` from CR), worth a few ms. uemulator's UEFI firmware adds only 0.02 s over the direct boot.
- **Levers:**
  - The persistent JIT cache (`--jit-cache`, `40-jit-persistence.md`) saves translation. Round 11 measured 1.07 → 1.02 s on a similar Alpine boot, about 5%. `run.py` deliberately runs cold, so this would be an extra row, not a change to this one.
  - Beyond that, only general speedups move it: block transitions and the TLB, as below. Not profiled.

**gzip compress (1.39x) and decompress (1.80x).**
- **Measured:**
  - Compress: no fallbacks.
  - Decompress: 2.7M `movdqu xmm, m128` fallbacks, about 0.1% of its instructions. Not checked. Page straddles cannot explain that many (sequential 16-byte loads straddle once per 256), so a form refused at translation is likelier.
- **Where the time goes:** round 15's profile of `gzip -1`/`gunzip` on the same JIT put 48% of block time in the soft TLB probe. Most of that is the dependent load of the TLB entry ahead of each guest access, not instruction count.
- **Levers:**
  - Reusing a probe's addend for same-base accesses in a block: round 15 bounded this at a few percent on gzip.
  - The structural fix is a guest address space backed by the host MMU, so a guest load is one host load. That is the largest single change for every memory-bound row here: gzip, sequential reads, the pointer chase, the sieve and the hash.

**openssl sha256 (1.47x).**
- **Measured:** no meaningful fallbacks, but 0.96 ns per instruction, twice the typical rate.
- **Likely cause:** the SHA-NI instructions (`sha256rnds2`, `sha256msg1`/`msg2`) run as `helper_whole_vector` calls (round 4 of `20-jit-perf.md`).
- **Lever:** inline them on aarch64 with FEAT_SHA256 (`sha256h`/`sha256h2`/`sha256su0`/`sha256su1`). The register layouts differ from x86's (rnds2 does two rounds with ABEF/CDGH packing), so this is a rearrangement around the host instructions, not a 1:1 mapping. Profile first to confirm the helper is where the time goes.

**openssl aes-256-cbc (2.15x) and aes-128-ctr (2.40x).**
- **Measured:** AES-NI is already inline on aarch64 (`aese`/`aesmc`, `a64.rs`), and there are no fallbacks.
- **Where the time goes:** CBC encryption is serial (each block waits on the previous one), so it is bound by the latency of the generated `aese` chain plus the vector register moves around it. CTR is parallel and already faster.
- **Lever:** keep guest xmm registers in host vector registers across instructions inside a block, the way the general registers are pinned. That would remove the loads and stores through `Cpu` between dependent AES rounds. Not profiled.

**openssl rsa2048 sign (1.73x).**
- **Measured:** 100 processes, so this row is part process startup (exec, the dynamic loader, page faults) and part Montgomery multiplication. `mulx`/`adcx`/`adox` are inline since round 9. 0.1M `div r64` fallbacks, probably a form the generators refuse; not checked.
- **Levers:** as for fork+exec, plus the block-transition costs below. Not profiled.

**shell fork+exec (3.06x).**
- **Measured:** 1.94G instructions at 0.62 ns, with fallbacks only in the kernel's entry and exit paths (clac/stac, iretq, `rep stosb` page clears, CR reads), together under 1M.
- **Lever, a hypothesis:** round 7 noted that a CR3 write drops every non-global TLB entry whatever its PCID no-flush bit says, so each context switch refills the TLB. Honouring PCIDs (tagging entries by PCID) is the likely lever for this row. Not profiled.

**shell builtins (1.76x) and shell text (2.22x).**
- **Measured:**
  - busybox `ash` and `awk` are the workload of rounds 14 and 15.
  - Round 15 profiled an awk loop: about 30% of block time was block transitions. That is the chain stub 7%, the cross-page link check 9%, flag materializations at block entry 9% and `icount` 6%.
  - Fallbacks:
    - Shell builtins: 2.3M bare `movsb`, covered by the cpu-int fix.
    - Shell text: 11M x87 instructions, apparently from musl's long-double number formatting and parsing; not traced. Also 1.6M `movsb` and 1.5M `addsd xmm, m64`.
- **Levers:**
  - Compile regions larger than one page-bounded block: traces across hot `jcc` targets on other pages, so transitions become fall-throughs. This is the only lever round 15 left for awk-like code.
  - The x87 forms: at roughly 10 ns each they cost about 0.1 s of 6 s, low payoff.

**CPU floating point (1.57x).**
- **Measured:** no fallbacks, but 1.01 ns per instruction, twice the typical rate.
- **Likely cause:** n-body's `sqrtsd`/`divsd` and the scalar SSE forms running through the float lane code or its guard (`31-host-fpu.md`, `39-vector-jit.md`) rather than as single host instructions.
- **Next step:** a `sample` profile, to find which forms. Not profiled. Part of the gap may be no overhead at all: dependent `divsd`/`sqrtsd` chains are slow natively too.

**memcpy (8.39x) and memset (8.75x).**
- **Measured:**
  - The native host does the same work in 0.36 s and 0.18 s. uemulator's 0.77 s and 0.68 s are 2.1x and 3.7x from that floor.
  - Copies over 512 bytes go to `Cpu::rep_bulk` (round 10), which works in interpreter slices.
- **Levers, hypotheses:**
  - Larger slices.
  - One host `memcpy`/`memset` per run of contiguous guest pages instead of per page, with the dirty log marked per page as it must be (`cpu/dirty_tests.rs`).
  - A profile should come first.

**Sequential reads (2.01x).**
- **Measured:** about five guest instructions per 8-byte load at 0.21 ns. It is bound by the TLB probe and guest-load latency (round 15).
- **Levers:** probe reuse within a block (the base register is unchanged within the loop body), or the host-MMU address space.

**Pointer chase (1.41x).**
- **Measured:** about 2.7 s, by the host's timer and the guest's own, against 1.70 s for a similar chase natively. So uemulator adds roughly 50 ns per step to the DRAM miss.
- **Likely cause, a hypothesis:** the soft TLB has 4096 entries of 4 KiB each, which covers 16 MiB. A random walk over 64 MiB therefore misses the TLB on most steps, and each miss walks the guest page tables (four more dependent loads).
- **How to check:** round 7's miss-counting probe would confirm it.
- **Fixes:**
  - Entries that cover a guest 2 MiB mapping in one slot (Linux backs this buffer with transparent huge pages when it can).
  - A second-level TLB.
  - The host-MMU address space.

**Vector SSE2 (2.63x), AVX2 + FMA (3.76x) and AVX-512 (no QEMU row).**
- **Measured:**
  - The inner loops are inline.
  - The fallbacks are the horizontal reductions run once per kernel call (`vextracti128`, `vextractf128`, a VEX `vmovq` to a general register, an FMA on the reduction): 0.5–0.7M, about 0.05 s.
  - AVX2's 0.83 and AVX-512's 1.30 ns per instruction against SSE2's 0.43 is expected, since each instruction does 2–4x the work: two or four NEON operations per guest instruction.
- **Levers:**
  - Lower those extracts and `vmovq` for completeness.
  - Keep vector registers in host registers within a block (as for AES).
  - Larger gains need a profile, which has not been taken.

### Order of work

1. **Cheap and measured:**
   - rorx (sha512: 5.93 → about 1.8–2.6 s).
   - Bare movs/stos/lods (cpu-int: 3.85 → about 2.8 s, plus every musl program).
   - VEX vpshufb (chacha20: 3.80 → about 1.7 s).
   - Each is a lowering on three backends with an existing interpreter oracle. Together they should turn cpu-int and chacha20 into wins and leave sha512 2–2.7x behind.
2. **Profiles of the rows the histogram cannot explain:**
   - SHA-512's AVX path (0.85 ns per instruction).
   - cpu-fp and sha256 (about 1 ns per instruction).
   - The pointer chase (TLB miss counting).
   - memcpy/memset against the host floor.
   - Each is mapped onto the code pages as in round 15.
3. **Structural:**
   - Huge-page TLB entries (built in round 3 as the direct-mapped large-page cache).
   - PCID-tagged entries (not built: fork-exec's profile does not show TLB refills).
   - Vector registers kept in host registers.
   - Regions larger than a block (`46-jit-regions.md`).
   - A host-MMU-backed guest address space, which reaches every memory-bound row (`47-host-mmu.md`; on 16 KiB-page hosts only large-page memory qualifies).

Steps 1 and 2 and the first item of step 3 are round 3.

## Rounds

| Round | Date | uemulator | QEMU | Notes |
|---|---|---|---|---|
| 1 | 2026-12-17 | 5e257dc | 11.1.4 | baseline above |
| 2 | 2026-12-17 | de7902a | 11.1.4 | aarch64 flags, TLB probe and pinned r12–r15: scalar rows 10–20% faster |
| 3 | 2026-12-17 | de7902a + round 3 | 11.1.4 | rorx, bare string ops, VEX vpshufb, large-page and page-table caches, dead rotate flags, XSAVES init optimization: every row ahead of QEMU |
| 4 | 2026-12-18 | c2aa7db | 8.2.2 (Ubuntu) | x86-64 Linux host and backend, with a native column: four scalar rows tie or lose to QEMU, floating point 20x off native |
| 5 | 2026-12-18 | c2aa7db + #54–#69 merged | 8.2.2 (Ubuntu) | the JIT work of plans 46–48 and round 16: every row ahead of QEMU but sequential reads (a tie), and that row 0.81x of main |
| (none) | 2026-12-21 | 2efb7d0 | not run | uemulator against itself only, on an M5 Max (`ab.py`, round 17 of 20-jit-perf.md): cpu-fp 2.35x, sha256 2.30x, mem-read 2.14x of 8a82ccd, the rest 0.96x to 1.12x |
