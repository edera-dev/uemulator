# 30 — GDB remote stub

**Status:** implemented in the library and the CLI (`--gdb`, `--gdb-wait` on `advanced boot`, `quick boot` and the other commands that run a machine). Checked by unit and whole-machine tests, and by hand with lldb against an Alpine and a Debian kernel (see "Checked"). Not wired into the web page or the Apple app.

## What it does

`--gdb [HOST:PORT]` (default `127.0.0.1:1234`, QEMU's `-s` port) serves the GDB remote serial protocol; `--gdb-wait` stops the machine before its first instruction until the debugger continues. gdb (`target remote :1234`) and lldb (`gdb-remote 1234`) can then:

- stop the machine (Ctrl-C) and continue it, single-step;
- set software and hardware breakpoints (`Z0`, `Z1`) and write, read and access watchpoints (`Z2`-`Z4`, up to 4 KiB each, any number);
- read and write registers (`g`, `G`, `p`, `P`) through a target description (`qXfer:features:read:target.xml`): gdb's amd64 core (general registers, rip, eflags, the six selectors, st0-st7 and the x87 control registers), SSE (xmm0-15, mxcsr), `org.gnu.gdb.i386.segments` (fs_base, gs_base), `org.uemulator.x86_64.system` (k_gs_base, cr0, cr2, cr3, cr4, cr8, efer, and the guest's dr0-dr3, dr6, dr7), and gdb's `org.gnu.gdb.i386.avx` (ymm0h-ymm15h) and `org.gnu.gdb.i386.avx512` (xmm16-31, ymm16h-31h, k0-k7, zmm0h-zmm31h), from which gdb and lldb show ymm0-31 and zmm0-31;
- run `monitor` commands (`qRcmd`): `help`, `info registers` (with the hidden base, limit and flags of every segment register, LDTR and TR, GDTR and IDTR, the control and debug registers), `info cpus`, `msr INDEX` (any MSR, as `rdmsr` reads it) and `translate ADDRESS` (linear to physical through the selected vCPU's tables);
- read and write memory by guest-virtual address through the selected vCPU's page tables (`m`, `M`, `X`);
- see every vCPU as a thread, numbered from 1 (`qXfer:threads:read`, `qfThreadInfo`, `qC`, `qThreadExtraInfo`, `Hg`/`Hc`, `T`, `T` stop replies with `thread:`);
- tell lldb what it is talking to (`qHostInfo`: `x86_64-unknown-unknown`, little-endian, 8-byte pointers, watchpoints reported after the access);
- detach (`D`, or closing the connection: breakpoints go and the machine runs on) and kill (`k`, `vKill`: the run ends with `ExitReason::Stopped`).

When the machine ends while a client waits for a stop, the client gets `W00`.

## Design

### Sans-I/O, engine on the stopped vCPU

`lib.rs` exports `GdbStub`; `MachineConfig::gdb_stub(halt_at_start)` gives a machine one and `EmulatedMachine::gdb_stub()` returns it. The embedder owns the connection: `connected()`, `from_client(bytes)`, `on_output(callback)`, `disconnected()`. The CLI's `serve_gdb` (`crates/uemulator-cli/src/run.rs`) is a TCP listener taking one client at a time, a blocking read loop into `from_client`, and an output callback that writes to the socket.

The protocol engine (`crates/uemulator/src/gdb/engine.rs`) does not run on the embedder's thread. It runs on the vCPU thread that stopped, inside `DebugLink::serve` (`gdb/mod.rs`), while every other vCPU is stopped too, because it needs `&mut` access to every `Cpu`: registers, memory through the page tables, the JIT to invalidate. The client's bytes wait in the session's inbox until then. While the machine runs, a client in all-stop mode only sends the 0x03 interrupt; `from_client` turns that into a pause request instead of queueing it. On connection the machine pauses, as QEMU's does, so the client's first queries get answered. Output is collected while the session is locked and handed to the callback after it is unlocked, so the callback may block on the socket.

A reply to a resume (`c`, `s`, `vCont`) comes later, from whichever vCPU stops next: the engine remembers that a stop reply is owed (`resume_pending`).

### Noticing a stop

Every vCPU has a `GdbVcpu` (`cpu/gdb.rs`) and a handle on the shared `DebugLink`. `Cpu::debugger_check` runs at the top of `before_step`, after the device tick and before NMIs and interrupts are delivered, so a step does not land in a handler and a held vCPU takes nothing. When nothing is armed it costs one relaxed atomic load per block boundary (the pause flag), and nothing at all on a machine without a stub. It stops for, in order:

1. a pause request (start, connection, Ctrl-C, a detach while running);
2. a watchpoint the last instruction hit;
3. a completed single step;
4. a hold (see below);
5. a breakpoint at the linear address of RIP (`fetch_linear`), unless the vCPU is halted.

Chained JIT blocks come back to `before_step` at least every `EVENT_INTERVAL` instructions, which bounds the latency of a pause. A halted vCPU on a thread polls the pause flag every millisecond while a debugger is attached (it would otherwise sleep 100 ms); one waiting for its start-up IPI leaves pauses to vCPUs that run, so the halt at start names vCPU 1.

### Breakpoints and watchpoints without touching the guest

Nothing is written into guest memory, so reads show the original bytes and self-modifying-code tracking is unaffected. While any breakpoint, watchpoint, step or hold is armed on a vCPU, `debug_slow_path` is true for it: every instruction runs through `step_debug`, the interpreter path the guest's own debug registers use (`docs/plans/21-ryzen-7000-parity.md`), and generated code never runs. `watch_access`, which sees every data access `step_debug`'s instruction makes, checks the debugger's watchpoints after the guest's DR0-DR3. A hit is a trap: the stop comes after the instruction (between iterations of a repeated string instruction). A faulting instruction reports none. Accesses made by event delivery are never watched, as for the guest's breakpoints.

The guest's DR0-DR7, DR6 status and DEBUGCTL are untouched: the debugger has its own lists, so a guest debugging itself works under a debugger.

**Cost:** one breakpoint makes the whole machine interpret instruction by instruction (an Alpine kernel's decompressor takes minutes instead of seconds). Refusing the JIT only on pages that hold breakpoints would need generated code to leave a chain at those pages; not done.

### Single-step and held vCPUs

A step arms `GdbVcpu::step`; `step_debug` turns it into `stepped` as the instruction starts, and the next `before_step` reports it. A step whose instruction resets the machine (an `out` to the reset port) ends before the first instruction of the next boot: the reboot builds new vCPUs that know nothing of the step, so `DebugLink::release_all` turns a step in flight into a quiet pause before they are armed. Without that the client would wait forever for its reply. While stepping, interrupts and NMIs wait (QEMU's SSTEP_NOIRQ) unless the vCPU is halted, which could otherwise never finish the step.

`vCont` gives each vCPU the leftmost action that names it or names no thread; a vCPU no action names is **held**: it stays stopped while the others run. gdb steps one thread over a breakpoint this way, and lldb's `si` steps only the current thread. A legacy `s` steps the `Hc` thread and holds the rest. Held vCPUs:

- time-shared: `before_step` yields, the scheduler does not pick them (`Smp::runnable`), and they count as able to wake, so a machine whose only running vCPU is halted idles instead of powering off;
- threads: `Cpu::wait_while_held` leaves the running count (so exclusive sections, the next debugger stop among them, do not wait for it) and polls until the next resume.

### Stopping every vCPU

- One vCPU: `Cpu::run` serves the stop and runs on.
- Time-shared (`smp.rs`): `Smp::run` serves with every `Cpu` (`SharedVcpus`); RAM, devices and the JIT live in the active one, so memory goes through it with the selected vCPU's paging registers.
- Threads (`vcpus.rs`): the stopping vCPU serves inside `with_exclusive`, so the others are parked at block boundaries, halted, or held, and reaches them through the pointers their threads publish (`ThreadVcpus`, `Cpu::other_cpu`). Several vCPUs may stop at once: the second waits for the exclusive section and reports its stop after the client resumes, as gdbserver reports pending stops. `serve` re-checks every stop first: one pause is reported once, and a breakpoint removed meanwhile is not reported. While a debugger stop is in progress, threads waiting for it sleep instead of spinning (`VcpuLinks::debugger_stop`), halted vCPUs do not read their own `Cpu` (the debugger may be writing it), and the device thread neither ticks nor reads the clock, so guest time stands still: the wall clock cuts the gap to `MAX_HOST_GAP_NS` on resume (single and time-shared machines get that for free, nothing reads the clock while stopped).

### Memory

`Cpu::debug_translate` (`cpu/mem.rs`) walks the paging structures of the selected vCPU (paging off, 32-bit with PSE, PAE through the latched PDPTEs, 4- and 5-level) with no side effects: no Accessed or Dirty bits, no CR2, no TLB or large-page cache fill, no permission checks. Only RAM is read or written, never device registers. Reads stop at the first unmapped byte (`E14` if that is the first); writes are all or nothing and drop the translated code of every page they change (`code_written`, which tells the other threads too). Under SVM nested paging the vCPU's tables are guest-physical, and the walk refuses rather than read the wrong memory.

### Registers

`g` is the 160 registers in description order; `G` writes all or nothing. Registers added later went to the end (debug registers, then AVX, then AVX-512), so the numbers of the older ones never moved. The general registers, RIP, EFLAGS (except VM), x87, SSE, AVX and AVX-512 state, the segment bases, CR2 and the debug registers can be changed. The selectors (which would need a descriptor load), CR0, CR3, CR4, CR8 and EFER (which change paging and modes) are refused unless written with the value they hold, so a `G` of read-back values succeeds. fiseg, fioff, foseg, fooff and fop read as zero: the CPU does not track the last x87 instruction. The tag word is the full one gdb expects, computed from the abridged one and the register contents.

The AVX and AVX-512 registers are gdb's own pieces: ymmNh is bits 255:128 of YMM N (`Cpu::ymm_hi`), xmm16-31 and ymm16h-31h the low two lanes of ZMM16-31 (`Cpu::zmm_extra`), zmmNh bits 511:256 of ZMM N (256 bits, type `v2ui128`; `Cpu::zmm_hi` below 16, `zmm_extra` above), kN the opmask registers. gdb checks the registers of its own features by name and looks a register's type up in its own feature, so the avx512 feature defines `vec128` again. They are described whatever CPUID the guest sees.

dr0-dr3, dr6 and dr7 are the guest's debug registers, not the debugger's (which never uses them). A write goes through `write_debug_register`, as MOV DR does: DR6 and DR7 refuse upper bits and get their fixed bits, and a DR7 the debugger enables makes the guest take #DB as if it had set it. gdb has no convention for them; the names are lldb's. MSRs are not in the description (no client has a convention for them, and most have side effects): `monitor msr` reads one.

### Monitor commands

`qRcmd` answers with the output in `O` packets and then `OK`, as gdbserver and QEMU do (gdb also takes bare hex as the reply, but lldb prints that raw). The commands (`gdb/monitor.rs`) look at the `Hg` vCPU, else the one that stopped, and change nothing. Numbers are hex, `0x` optional. `msr` calls `Cpu::rdmsr`, the instruction's own handler, so an MSR it does not know reads as #GP, an unknown one is logged once as a guest `rdmsr` would be, and on a time-shared machine the TSC of a vCPU other than the one that ran last is read from clock fields `swap_shared` moved away, so it is stale.

### Snapshots

`Cpu::debugger` and `Cpu::gdb` are `#[snapshot(skip)]`: host state. A suspended machine resumes without breakpoints unless the new machine has a stub, which then arms every vCPU from its own configuration (`attach_debugger`, also used for every vCPU of a reboot).

### The persistent JIT cache

A machine with a persistent translation cache (`40-jit-persistence.md`) takes `--gdb` and `--gdb-wait` with it; a named machine's keys apply as on any boot. Stepping, breakpoints and watchpoints interpret (`step_debug`), so they neither look up nor add blocks. A memory write (`M`, `X`) drops the translated code of the pages it changes like any other write (`code_written`), including blocks that came from the cache, and also stops the cache recording for the rest of the run (`Jit::stop_recording`): code compiled after a debugger patch is not code the guest boots into, so none of it is saved. The blocks loaded before still count as used. `gdb/machine_tests.rs` `a_debugger_write_over_a_block_from_the_persistent_cache_runs_the_new_code` patches a warm-cache block's immediate and a flag, checks the guest runs the patched byte, and that the warm run recorded nothing.

## Checked

- Unit tests (`gdb/tests.rs`, `cpu/gdb.rs`): the page walk with paging off, 32-bit with 4 MiB pages, PAE and LA57; the guest's DR0/DR7 breakpoint firing beside a debugger watchpoint; `serve` itself (a pause answered by a breakpoint stop, a Ctrl-C right behind a resume, a stale step dropped, a stop reply resent for `-`, kill, a reconnect clearing the last client's breakpoints); framing, checksums, escapes, split reads, corrupt and oversized packets, acknowledgments and no-ack mode, every command (`?`, `qSupported`, `qXfer` for features and threads, `qHostInfo`, `qRcmd` with each monitor command and on the `Hg` vCPU, thread queries, `H`, `T`, `g`, `G`, `p`, `P`, `m`, `M`, `X`, `Z`/`z` 0-4, `c`, `s`, `C`, `S`, `vCont`, `D`, `k`, `vKill`, unknown packets), register layout and refusals, the avx and avx512 features as gdb names and types them, `p`/`P` and `G` round trips of ymmh, xmm16-31, ymm16-31h, k and zmmh into the CPU's vector state, debug register writes (refusals, fixed bits, a DR7 breakpoint set by the debugger firing in the guest), the x87 tag word, the side-effect-free walk on a higher-half 4 KiB mapping and a 2 MiB leaf, a memory write dropping JIT code.
- Whole machines (`gdb/machine_tests.rs`), each with the interpreter and the JIT, time-shared and on threads: halt at start, breakpoint, step, registers, memory, write/read/access watchpoints, Ctrl-C, kill, detach, disconnect, `W00`, pausing on connect, a breakpoint hit again after the guest resets and reboots (zeroed RAM, new vCPUs), a machine suspended without a stub and resumed with one (the halt at start is at the snapshot's RIP, then a breakpoint, a step and a continue), and two vCPUs (a breakpoint the second hits, the first stopped in its loop, stepping one while the other is held, Ctrl-C with both running, Ctrl-C reaching a held vCPU while the other cannot finish its step, Ctrl-C on an idle machine of halted vCPUs, a higher-half read through a mapping the client wrote).
- By hand with lldb (Xcode's) against the Alpine `vmlinuz-virt`, `--firmware none --cpus 2 --gdb-wait`: connect, `register read` (rip, cs, eflags, cr0, cr3, efer, fs_base), disassembly and `memory read` at rip, `thread list` (two threads), `si`, `breakpoint set -a`, continue to it, interrupt.
- By hand with lldb (Xcode's) against Debian's netboot kernel, `--firmware none --cpus 2 --gdb-wait`: `register read ymm0 k1 xmm17 dr7` (lldb puts ymm together from xmm and ymmh; this lldb shows the zmm halves as `zmm0h`... but builds no `zmm0`), `register write dr0`, `process plugin packet send qHostInfo`, and `process plugin packet monitor` with `info cpus`, `info registers`, `msr c0000080` and `translate`, `thread list` (two threads).

## Not done

- gdb itself was not run (none on the machine this was written on); lldb was.
- Non-stop mode. MSRs in the description (`monitor msr` reads them; nothing writes them). Monitor commands that change state (QEMU's `system_reset`, writing an MSR). PKRU (gdb's `org.gnu.gdb.i386.pkeys`) and CET's shadow-stack pointer (`org.gnu.gdb.i386.pl3_ssp`) in the description.
- A breakpoint slows the whole machine to the interpreter (above).
- Under threads, other vCPUs and devices stop within one block boundary of the stop, not at the same instruction; a pause reaches a running vCPU within `EVENT_INTERVAL` instructions.
- Freestanding hosts (UEFI, the web build) compile the stub, but `serve` there polls the host's idle hook, and no page or app feeds it yet.
- Under SVM nested paging memory access fails instead of translating through the nested tables.
- A suspend (Ctrl-] with `--suspend-to`) waits until the debugger resumes the machine; a stop (Ctrl-] without it, `--timeout`) ends a debugger stop within 10 ms.
- The output callback runs on the stopped vCPU's thread; the CLI's socket writes time out after 5 s so a client that stops reading cannot hold the machine for good.
- `--gdb` takes an optional value: `quick boot --gdb NAME` reads NAME as the address. Write `quick boot NAME --gdb` or `--gdb=HOST:PORT`.
- A step or watchpoint stop that another vCPU's stop overtook on threads is dropped if the client resumed in between (`StopEvent::resumes`); a breakpoint stop is dropped only if the breakpoint went. Any stop answers a pause asked for meanwhile.
- Not covered by tests: SVM nested paging (the walk refuses).
