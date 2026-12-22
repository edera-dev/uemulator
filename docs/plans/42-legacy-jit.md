# JIT for real mode, virtual-8086 mode and 32-bit protected mode

**Status:** stage 1 (flat 32-bit protected mode and compatibility mode, with or without paging) done on the aarch64 and WebAssembly generators, with stage 2's coverage so far (FS/GS operands, string instructions without rep, and the forms Windows XP setup runs most); the x86-64 generator runs `Flat32` blocks with every instruction through `helper_exec`. Stages 3 and 4 are proposals.

## Why

Until this plan the JIT compiled `CodeMode::Long64` only (`Cpu::uses_jit`), and every 16- and 32-bit instruction ran on the interpreter at about 30 MIPS on an Apple Silicon host. Windows XP (`41-windows-xp.md`) is all 32-bit: text-mode setup's file copy took over two hours. Profiles put the time in `Cpu::exec`, `exec_legacy`, `fetch_decode`, `translate`, `dispatch_step` and `before_step`, the per-instruction overhead the block compilers exist to remove. Removing redundant device checks per step made a spin loop 12% faster; the rest has to come from compiling.

## The idea: a mode is a property of the block

A block is decoded and compiled for one *JIT mode*, and only runs while the CPU is in that mode. The modes, from `Cpu::jit_mode()` (`cpu/modes.rs`), which looks at CS, SS, DS, ES, CR0, EFLAGS.VM and EFER.LMA and nothing else:

| `JitMode` | when | stage |
|---|---|---|
| `Long64` | CS.L with EFER.LMA (as before) | done |
| `Flat32` | CS.D, protected mode (or compatibility mode), not virtual-8086, and CS, DS, ES, SS all *flat*: base 0, limit 0xffffffff, present, expand-up, DS/ES/SS writable data, SS.B set | 1 |
| `Seg32` | 32-bit protected mode with any other segments | 3 |
| `Real16`, `V86` | real mode and virtual-8086 mode | 4 |
| none | everything else (16-bit protected mode, the debug and PMU slow paths) | interpreter |

`Flat32` covers what matters: the Windows NT family's kernel and user code (CS 0x08/0x1b, DS = ES = SS = 0x23, only FS has a base), 32-bit Linux, and 32-bit processes under a 64-bit kernel (compatibility mode is the same `Flat32` block code: only interrupt delivery differs, and that happens in the run loop).

`uses_jit` becomes "`jit_mode()` is some mode the JIT compiles" instead of `is_long64()`. Everything that leaves a mode already passes through the run loop (below), and the run loop asks again before every block.

### Keying and the code tag

Blocks stay keyed by physical address (`06-jit.md`, "Position independence"), but the same physical bytes mean different instructions in different modes, so the key carries the mode: `BlockKey`'s physical address is ORed with the mode's *code tag* (`blocks::code_tag`: 0 for `Long64`, so nothing about 64-bit keys changes, and a bit far above any physical address for each other mode; bit 63 stays `STRADDLER_TAG`). `Cpu::jit_code_tag` holds the tag of the mode the vCPU is running blocks in; `step_block` sets it before the lookup. The chain stub subtracts `Cpu::chain_phys_bias` (`ram_base` minus the tag, set with the tag) from the host address it gets from the exec TLB instead of `ram_base`, so the physical address it compares with the jump cache entry carries the tag at no extra instruction, so a jump cache slot filled in one mode never matches in another, and the jump cache needs no flush on a mode change (compatibility-mode processes under a 64-bit kernel switch on every system call). Invalidation, the page-to-block index and the dirty log keep using untagged physical pages: a write to a page kills its blocks in every mode. Direct and cross-page links connect blocks found by tagged key, so a link never crosses modes. The aarch64 return rings are emptied when the mode's bit of `jit_code_tag` changes, since their landings belong to blocks of one mode. (Two more tag bits exist on aarch64: `06-jit.md`, "Code tags".) The persistent JIT cache (`40-jit-persistence.md`) keeps only 64-bit blocks (tag 0) in stage 1; legacy blocks are recompiled each run.

### What ends a block

`helpers::ends_block` keeps its 64-bit list and, for an instruction decoded outside `Long64`, adds everything that can change the mode, a segment, or the stack width, so that the change is seen by the run loop before the next block runs: pop of a segment register (`07 17 1f`, and `0f a1/a9` already), `les`/`lds`/`lss`/`lfs`/`lgs`, far `call`/`jmp` (`9a`, `ea`, `ff /3 /5` already), `into`, `sysenter`/`sysexit`, and the existing `mov sreg`, `iret`, `retf`, `int`, `mov cr`, `lmsw`, `clts`, task-register and descriptor-table loads. A terminal instruction that the block compiler does not inline runs in the interpreter (`helper_exec`) and then returns to the run loop (`exit_ok`), never to the chain stub, so the next block is looked up with the new mode's tag. As a safety net `helper_exec` checks, for an instruction decoded outside `Long64`, whether the instruction left the JIT mode it was compiled for, and if so asks the block to exit (`STATUS_EXIT_REQUESTED`); the test build panics if it fires.

Interrupts and exceptions are delivered only by the run loop, so a mode change there is seen at the next `step_block`.

## Decode (`cpu/decode.rs`, `jit/blocks.rs`)

`decode_in_mode` already resolves 16- and 32-bit operand and address sizes (`Insn::opsize`, `addr32`, `addr16`, `ss_default`, `mode`). `decode_block` decodes in the block's mode instead of always `Long64`. Two rewrites in `decode_block` make 32-bit forms reuse 64-bit lowerings without touching the interpreter: the one-byte `inc r32`/`dec r32` (`40..4f`, REX in 64-bit mode) become the equivalent `ff /0` and `ff /1` register forms, whose interpreter semantics are identical (same length, same flags). Nothing else is rewritten; `Insn::mode` stays the decoded mode so the interpreter fallback runs `exec_legacy`.

The linear address of the block's second page (one instruction straddling a page) wraps at 4 GiB outside 64-bit mode.

## Code generation (`jit/emit.rs`, `emit_x64.rs`, `emit_wasm.rs`)

Each generator's `try_inline` is the one gate. For an instruction decoded outside `Long64` it first asks `helpers::inlinable_in_mode(insn)`, which is `helpers::legacy_inlinable(insn)`, an allow-list shared by the backends, of the forms whose lowering is correct in the block's mode; everything else runs through `helper_exec` exactly as an unlowered 64-bit instruction does. So a form is either proven (a differential case in 32-bit mode) or interpreted, never silently compiled with 64-bit semantics. Only the aarch64 and WebAssembly generators have the 32-bit lowerings, so `inlinable_in_mode` answers no for every legacy instruction on an x86-64 host (`helpers::LOWERS_LEGACY`); the x86-64 generator gets its own later. `Gen::stack_run` (pushes and pops behind one probe) declines in a 32-bit block.

What differs, and how each generator handles it:

- **Operand size.** 16- and 32-bit operand sizes are what 64-bit code gets with `66` or without REX.W; the lowerings already handle them, including the zero-extension of a 32-bit register write. `opsize` is never 8.
- **Byte registers.** Without REX, register numbers 4..7 are ah..bh, which the lowerings already do for 64-bit code without a REX prefix.
- **Address size.** In 32-bit code the default address size is 32 bits (`Insn::addr32`). `effective_address` truncates the sum of base, scaled index and displacement to 32 bits for an instruction decoded outside `Long64` (aarch64 `uxtw`); `helpers::plain_address_size` is the address-size test the memory lowerings use in place of `!addr32`. A `67` prefix (16-bit addressing in 32-bit code, 32-bit in 64-bit code) stays in the interpreter.
- **Segments.** In `Flat32`, CS, DS, ES and SS have base 0 and limit 4 GiB, so the linear address is the 32-bit effective address and the limit check passes for every access that does not wrap past 4 GiB (below). A memory operand with an FS or GS override has a base and a real limit (Linux's per-CPU data and user TLS, Windows' 4 KiB TEB and KPCR), and the segment can change between runs of a block, so `Gen::legacy_segment` reads its cache at run time: a present, writable, expand-up data segment whose limit covers 4 bytes at the offset (`LEGACY_MAX_OPERAND`, the widest allowed operand) gets its base added, wrapping at 4 GiB; anything else sends the whole instruction to the interpreter out of line (`exec_fallback`, whose resume `compile` binds after the instruction), without touching host flags a jcc may be waiting for. The WebAssembly generator has no labels to jump to, so `Gen::lower_inline` opens a wasm `block` around an instruction with an FS or GS override and the failed check runs the instruction through `helper_in_branch` and branches out of it; both paths join with the flag record stored in `Cpu` and no fused locals, since the fallback path never computed them. Forms that move the address after forming it (bt with a register offset) or branch through it keep FS and GS in the interpreter. A CS override on a memory operand stays there too (the segment may be execute-only), except on lea, which ignores its segment (gcc pads with `2e`-prefixed lea).
- **Instruction pointer.** A `rip` the generators materialise (`Gen::rip_to`) is EIP: page base plus offset, truncated to 32 bits in a 32-bit block, so a branch past 4 GiB wraps as the interpreter's `branch_near` does. Same-page links never wrap. Branches with a 16-bit operand size (`66 e9`, `66 c3`) truncate to 16 bits: stage 1 leaves them to the interpreter.
- **Stack.** `push`/`pop`/`call`/`ret` move 4 bytes with SS.B set (`Flat32` requires it), and ESP wraps at 32 bits with the upper half of RSP cleared (`Cpu::set_stack_pointer`). The stack lowerings take the slot size and the stack pointer wrap from the block's mode (`Gen::stack_slot`, `wrap_to_32_bits`) and move 4-byte slots through the ordinary memory access paths (the stack helpers are 8 bytes wide); `ret imm16` (`c2`) is lowered for 32-bit blocks only and is an inline terminator. With a shadow stack active (`shadow_stack_on`, checked at run time as the 64-bit call does) a 32-bit call or ret goes out of line to the interpreter. `call`, `jmp` and `push` through a register or memory (`ff /2 /4 /6`) move 4-byte targets and slots. `pushf` pushes a 4-byte image, and `popf` pops one into the flags the privilege may load (`Gen::popf`: IF at CPL <= IOPL, IOPL at CPL 0, never RF or VM) and ends the block as before; an image with TF set goes to the interpreter, which owns the single-step trap. `pusha`/`popa`, `enter`, far `retf` and 16-bit pushes stay in the interpreter: `retf` is a descriptor-table load (checks, the accessed bit, a possible privilege change) that ends the block either way, so lowering it would save only one `exec` dispatch.
- **String instructions.** Without a rep prefix, movs, lods, stos, cmps and scas are lowered at every size (`Gen::legacy_string`): source through DS or its override, destination through ES, both accesses before ESI/EDI move, the step taken from EFLAGS.DF at run time (cld and std do not end a block), the indexes wrapping at 4 GiB, cmps and scas recording `Sub` flags. One accepted difference: a destination straddling 4 GiB is #GP in the interpreter before the source is read, so a source #PF can come first here. With a rep prefix: `rep movs` and `rep stos` take the 64-bit inline path (`helpers::inline_rep_string`, `Gen::rep_string`) with ECX, ESI and EDI masked to 32 bits (compatibility mode keeps garbage in the upper halves) and the indexes wrapping at 4 GiB, all or nothing as in 64-bit code. `repe`/`repne` cmps and scas (`helpers::inline_rep_compare`, `Gen::rep_compare`) cannot be sized up front (`repne scasb` with ECX at its maximum is strlen), so they scan without committing anything while the elements lie in the current pages, up to ECX of them, and commit only when the scan stops on its own (the compare or ECX ran out); a scan that reaches a page end is thrown away and the interpreter runs the instruction whole. A page holds fewer elements than `string_op_legacy`'s `REP_ITERATIONS_PER_SLICE`, so whatever completes inline completes within its first slice and `--verify` sees the same slices. lods with rep, a CS, FS or GS source and DF set stay in the interpreter.
- **Absolute offsets.** `mov al/eax, [moffs32]` and the store forms (`a0..a3`) form the address from the immediate.
- **What Windows XP runs most** (its text-mode setup's helper histogram, below): `cli` and `sti` (the HAL brackets every spinlock with them) are lowered at CPL <= IOPL as in 64-bit code, the rest (a #GP, or VME/PVI's virtual flag) going to the interpreter; `jecxz`; `xchg r8, r8`; and the SSE moves `movaps`/`movups`/`movdqa`/`movdqu` and `movntps`/`movntpd` (the kernel zeroes pages with `movntps`), the last two now lowered in 64-bit code too as an aligned store; `cmpxchg8b` (`Gen::cmpxchg8b`, in 64-bit code too: an exclusive pair with threads, the value written back on a mismatch as x86's write cycle does, a misaligned operand to the interpreter); and popf and the rep string instructions above. Vector operands are lowered only through the flat segments: the inline FS/GS limit check covers `LEGACY_MAX_OPERAND` bytes, not 16.
- **Opcodes that differ.** `63` is `arpl` (not `movsxd`), `c4`/`c5` may be `les`/`lds`, `62` is `bound`; swapgs, syscall and sysret do not exist. None is on the allow-list.

### The 4 GiB wrap

The interpreter checks the whole extent of an access against a flat segment's 4 GiB limit, so an access that starts below 4 GiB and ends above it faults (#GP, or #SS through SS). The generators' inline path cannot see it (the page-crossing slow path takes such an access), so the slow-path helpers (`helper_load`, `helper_store` and their variants) check, outside 64-bit mode, that the access does not run past 0xffffffff, and raise #GP(0) if it does (#SS through SS cannot be told apart there: in stage 1 that one difference is documented and accepted, since no real guest straddles the top of the address space). The interpreter's own implicit stack accesses (`leave` with EBP at 0xffffffff, for one) do not check the limit: they wrap, and fault only if the pages do. `jit/diff_fuzz.rs` ends a round there instead of comparing it (`straddles_4gib`).

## Invalidation

Unchanged: blocks belong to physical pages, and a write to a page that holds code invalidates every block decoded from it, whatever its mode (`Cpu::code_written`, the dirty log, the page index in each cache). The mode never changes inside a block, so a block never has to be invalidated because of a mode change: the next lookup in another mode simply finds another key.

## Fallback

Three levels, from finest to coarsest:

1. A form not on `legacy_inlinable` runs through `helper_exec` inside the block (the interpreter, `exec_legacy` included).
2. A terminal instruction the block does not inline runs through `helper_exec` and returns to the run loop.
3. A mode the JIT does not compile (none in the table above) never reaches `step_block`: the run loop interprets.

`--verify` runs the 32-bit blocks in lockstep with the interpreter exactly as 64-bit ones.

## Tests

- Differential cases in a flat 32-bit protected-mode harness (`legacy_support::enter_protected32`, with and without paging, code mapped high, ESP at the top and bottom of the address space): every form on `legacy_inlinable` gets a `testkit::assert_jit_matches_interpreter` case (`jit/diff_legacy.rs`), including 32-bit addressing and its wrap, byte registers, the stack forms and their ESP wrap, jcc/jmp/call/ret, an FS operand, a segment load that leaves `Flat32` inside a block, a page fault, an access straddling 4 GiB, and #DE. `the_allowed_forms_never_reach_the_interpreter` checks the allowed forms are actually lowered, not silently sent to `helper_exec`.
- Mode keying: the same physical bytes run as 64-bit and as 32-bit code produce two blocks, a chain from one mode never enters the other's block, and a segment load inside a block returns to the run loop.
- The same cases run on the WebAssembly backend in the wasm32-wasip1 corpus. Its cache keys blocks by mode as the native one does: the code tag goes into the block map, the jump cache and the pending (compile-worker) blocks, whose invalidation looks under every mode's tag (`JitMode::ALL`); the chain stub forms keys through `chain_phys_bias`; and `wasm_persist` remembers 64-bit code only, since its key is the code's bytes.
- A real guest: Alpine's x86 `vmlinuz-lts` to a shell under `--verify`, and its boot timed with and without the JIT.

## Stages

1. **Flat32.** Everything above: the mode, keying, block ends, decode, the allow-list with ALU, mov, lea, movzx/movsx, shifts, imul, setcc/cmovcc, test, inc/dec, jcc/jmp, push/pop/call/ret, memory operands through DS/ES/SS. FS/GS operands, string instructions, x87 and SSE run through the interpreter inside the block.
2. **Coverage.** Measured on XP and Linux with the helper histogram (`Cpu::helper_histogram`): whatever the profile says, likely FS-relative loads (with an inline limit check), `rep movs`/`rep stos` with 32-bit addressing, `pushf`/`popf`, `leave`, the 16-bit-operand branches, and the SSE and vector lowerings with 32-bit addresses.
3. **Seg32.** Segment bases and limits in generated code: the base of each segment register the block uses read from `Cpu::seg` per access (bases can change only at a segment load, which ends the block, so they could also be loaded once per block), an inline limit check against the cached limit for the whole extent of the access (expand-down segments in the interpreter), the CS base added to EIP for the fetch and for `PAGE_BASE` (the block's key stays physical; what changes is that EIP = linear - CS.base, so `rip_to` subtracts the CS base, read from `Cpu`, since a block may run under different CS bases).
4. **Real16 and V86.** 16-bit operand and address sizes, `[bx+si]` addressing with 64 KiB wrap, real-mode segments (`selector << 4`, which change at every segment load, so per-access bases from `Cpu::seg`), 16-bit stack, `IP` truncation. V86 adds the IOPL-sensitive instructions (`cli`, `sti`, `pushf`, `popf`, `int n`, `iret`, `in`/`out` through the I/O bitmap, and with CR4.VME the VIF forms): all of them end the block and run in the interpreter. Real mode and V86 code is mostly BIOS and DOS-era code, where the interpreter is fast enough; this stage is last and may not be worth doing.

## Measurements

Alpine's x86 `vmlinuz-lts` (Linux 7.3.7, 32-bit, paging on) with its `initramfs-lts`, `--firmware none -m 512 --time 1700000000 --cmdline "console=ttyS0 rdinit=/bin/sh"`, release build on an Apple Silicon host, wall time from start to `Run /bin/sh`:

| | time | |
|---|---|---|
| interpreter only (before this plan) | 102.5 s | |
| `Flat32` blocks, every instruction through `helper_exec` | 62.9 s | 1.6x |
| stage 1 aarch64 lowerings | 2.96 s | 35x |

`--verify` reaches `Run /bin/sh` with no divergence (87 s).

Coverage after stage 1, from the helper histogram of a boot plus a busybox workload (a 30000-iteration shell loop, md5sum and gzip of 4 MiB, find over the initramfs, sha256sum of busybox; `rdinit=/bin/sh -- -c "..."`):

| lowered | boot to shell | workload | interpreted per million retired |
|---|---|---|---|
| stage 1 allow-list | 2.95 s | 1.21 s | 23843 |
| + FS/GS operands, moffs, cs lea, `ff /2 /4 /6` | 2.61 s | 0.71 s | 10064 |
| + string instructions without rep | 2.23 s | 0.67 s | 1380 |

What is left is mostly rep string instructions, port I/O, pushf, cli/sti, invlpg, iret and cmpxchg8b. Before the lowerings the helper histogram (`--debug`) was dominated by 32-bit-addressed mov, lea and movzx, register ALU and jcc; FS operands were negligible on Linux (Windows uses FS far more: measure on XP before stage 2).

The WebAssembly build under Node 26 (`node hack/wasm/boot.mjs --firmware none --memory 512 --serial --cmdline "console=ttyS0 rdinit=/bin/sh" --until "Run /bin/sh"`, the same kernel): 189.0 s with 32-bit code interpreted, 5.3 s with `Flat32` blocks (35x).

Windows XP Professional SP3's text-mode setup (the IDE, ATAPI, VGA and i8042 devices of `41`, `--firmware bios --disk-bus ide --i8042 --vga --acpi=false -m 512`, keys typed through to a quick NTFS format of a new 4 GiB partition), 300 s each from start, on an Apple Silicon host:

| lowered | instructions retired | interpreted per million | format at 300 s |
|---|---|---|---|
| + FS/GS, strings without rep | 9.94e9 | 15514 | 9% |
| + cli/sti, pushf, jecxz, xchg r8, SSE moves and movntps | 15.87e9 | 399 | 16% |
| + rep strings, popf, cmpxchg8b | 15.13e9 | 150 | 15% |

cli and sti were 130 of the 154 million interpreted instructions, movntps 16 million. What was left then was far `retf`, `repe cmpsb`/`repne scasb`, popf, `lock cmpxchg8b`, rep movs/stos, port I/O and `mov sreg`; all but `retf`, port I/O and `mov sreg` are lowered now (the last row). That took the interpreter's share down by another 2.7x without moving the throughput (the two runs are within run-to-run noise): at 400 per million the interpreted instructions were no longer where setup's time goes. What remains is `retf` (1.4M, see Stack), the movntps, xorps and sfence of a page-zeroing loop when the page misses the TLB, port I/O, `mov sreg`, `cmc`, `push fs` and `iret`.

## Open

- Whether `Flat32` should require DS/ES flatness, or check them per access as stage 3 will: a null DS in ring 3 is legal until used.
