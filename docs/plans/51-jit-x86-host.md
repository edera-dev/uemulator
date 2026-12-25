# x86-64 guest code on a real x86-64 host

**Status:** implemented (2026-12-25), except what "Left open" lists. Over the rows without memcpy and memset the mean went from 5.53 to 5.08 host instructions per guest instruction (-8%), most in aes-256-cbc (-27%), AVX2 (-17%), AVX-512 and sha512 (-15%).

Plans 48 to 50 brought the x86-64 JIT level with aarch64's, but only ever ran it under Rosetta, which reports no AVX-512, SHA-NI or VAES. This round ran on an Intel Xeon with AVX-512, SHA-NI, VAES, BMI1/2 and LZCNT, where nearly every guest instruction has a host instruction that is the same one. The metric is plan 49's: host instructions per guest instruction, from `hack/perf/jit/expansion.py`. The machine is a virtual one without performance counters and with other work on it, so there are no times here.

## What changed

- **Records stay pending across more** (`keeps_pending_flags`): all vector instructions but those that write flags, popcnt, the bit scans, the BMI instructions, div and idiv. They used to have the record before them stored, whether or not anyone read it.
- **A loop hands its record on** (`PendingFlags::outlives_round`, `Gen::vector_loop`): the branch back to the block's own start leaves the record pending where the next round replaces it (`record_replaced_later` goes round the loop too), also in loops without a vector register. Where the round ends the loop, by a deadline or an unlinked slot, the record is stored on the way out. A second back edge with another record pending goes out through the chain.
- **Vector registers change slots by moves** (`match_lanes`), not through `Cpu`, and a new lane takes the slot the next round wants it in (`slot_next_round_wants`).
- **BMI1, BMI2, tzcnt and lzcnt are the host's** where it has them (`HostVectorFeatures::bmi`, `lzcnt`), and bsf and bsr write the guest register itself. The old sequences stay for hosts without, and `UEMULATOR_TEST_HOST_VECTOR=sse` runs them. pdep and pext still go to the interpreter.
- **The TLB probe** takes the slot with one `rorx` instead of `mov` and `shr` when the address has no displacement.
- **64-bit arithmetic on a register that is not pinned** works on its slot in `Cpu`: `op [slot], reg`, `inc`, `dec` and shifts, one instruction instead of three.
- **Division** runs at its own width. A div goes ahead when its high half is below the divisor, which rules out zero and overflow in one compare and covers 128-bit dividends too. An idiv goes ahead when the high half is the sign and the divisor is neither 0 nor -1.
- **bt after a logic instruction** makes a new record of the old one with CF from the bit, where it had every flag worked out first. A jcc on carry behind any bt uses the host's CF.
- **CR0 and CR4 gates** of vector code test one byte in memory. `xchg` of registers is one `xchg` when both are pinned.

## Results

Host instructions per guest instruction, one run each. Two runs of a row differ by about 1%, more on mem-latency, whose guest part is small.

| row | before | after | change |
|---|---:|---:|---:|
| cpu-int | 6.47 | 6.13 | -5% |
| cpu-fp | 4.11 | 3.78 | -8% |
| gzip-compress | 5.11 | 4.91 | -4% |
| gzip-decompress | 4.36 | 4.24 | -3% |
| mem-read | 4.63 | 4.43 | -4% |
| mem-latency | 6.67 | 6.47 | -3% |
| mem-memcpy | 6.93 | 7.27 | +5% |
| mem-memset | 6.78 | 6.59 | -3% |
| openssl-aes-128-ctr | 3.62 | 3.53 | -2% |
| openssl-aes-256-cbc | 5.24 | 3.81 | -27% |
| openssl-chacha20 | 4.18 | 4.17 | -0% |
| openssl-rsa2048-sign | 6.00 | 5.70 | -5% |
| openssl-sha256 | 3.48 | 3.26 | -6% |
| openssl-sha512 | 4.30 | 3.66 | -15% |
| shell-fork-exec | 5.60 | 5.35 | -4% |
| shell-builtins | 6.62 | 6.31 | -5% |
| shell-text | 5.82 | 5.47 | -6% |
| vec-sse2 | 5.34 | 5.10 | -5% |
| vec-avx2 | 6.92 | 5.74 | -17% |
| vec-avx512 | 11.04 | 9.44 | -15% |

- Both builds keep the cold side of a loop's link slot out of the count ("unlinked loop" in the profile), which never runs in a linked loop. Counts from before that marker are higher in loops, so the totals of plans 49 and 50 do not compare with these.
- mem-memcpy is up because of what ran, not how it was compiled: the profile of an earlier pair of runs had half the guest instructions in all and twice the share of `rep movs`, whose one guest instruction is about 55 host ones.
- chacha20 is unchanged within the noise.

## Left open

- **ymm and zmm slots.** The vector cache holds 128-bit lanes, so an AVX2 instruction is two host instructions and an AVX-512 one is four. Slots as wide as the guest's register would make them one, which is most of what is left in vec-avx2 and vec-avx512. It touches every lowering that asks for a lane, the masks included.
- **The probe** is the largest share of every row by far. Only a host MMU takes it out (`47-host-mmu.md`).
- **Rotates whose flags something may read** merge CF and OF into the record inline, about ten instructions.
- **`vpmovmskb` and `vpcmpeqb` to a mask** put the lanes' bits together in general registers.
