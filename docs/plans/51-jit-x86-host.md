# x86-64 guest code on a real x86-64 host

**Status:** implemented (2026-12-25); the final counts are still being measured.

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

To be filled in: before and after are being counted again with the cold side of a loop's link slot kept out of both ("unlinked loop" in the profile).

## Left open

- **ymm and zmm slots.** The vector cache holds 128-bit lanes, so an AVX2 instruction is two host instructions and an AVX-512 one is four. Slots as wide as the guest's register would make them one, which is most of what is left in vec-avx2 and vec-avx512. It touches every lowering that asks for a lane, the masks included.
- **The probe** is the largest share of every row by far. Only a host MMU takes it out (`47-host-mmu.md`).
- **Rotates whose flags something may read** merge CF and OF into the record inline, about ten instructions.
- **`vpmovmskb` and `vpcmpeqb` to a mask** put the lanes' bits together in general registers.
