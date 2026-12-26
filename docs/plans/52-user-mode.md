# User-mode translation

**Status:** works on x86-64 Linux hosts, in progress on the others (2026-12-26). `uemulator run` runs busybox, bash with job control, python3, git, gcc, node, curl and redis on x86-64 Linux. arm64 Linux was tried in QEMU and Windows in Wine only; the macOS code compiles and has never run. "As built" says how it works, and where it departs from the proposal below it. No number here is from an aarch64 host.

Run one x86-64 program on a macOS, Windows or Linux host with no guest kernel: `uemulator run ./program args`. The CPU and the JIT are the ones the machine emulator has; the operating system under the program is host code.

## Recommendation

- **Guest: x86-64 Linux programs, on all three hosts.** Not x86-64 macOS programs, and Windows programs only later, as a CPU backend for Wine ("Which guests").
- **Memory: real x86 page tables in emulated RAM and the soft TLB first ("As built"), the host MMU later as an accelerator.** User mode removes most of what made this unattractive in `47-host-mmu.md`, and the spike measured 1.3 to 1.5x on the rows that touch memory. The soft TLB stays as the fallback.
- **System calls: implemented in the library over provider traits**, as devices are, not passed through to the host. A pass-through for Linux hosts can come later, if running under `binfmt_misc` or in containers is a goal.
- **On macOS, get Apple's cross-architecture entitlement first.** Since macOS 26 it gives a translator 4 KiB pages, low addresses, and x86 memory ordering. It decides how much of the macOS work is needed at all, and it helps the machine emulator too.
- **Before starting, compare with the cheap alternative**: resuming a snapshot of a small Linux machine with the host's directory shared into it ("The alternative").

## As built

The kernel is host code, but it manages memory as a kernel does: a pool of emulated physical RAM (`GuestRam`), x86 page tables in it (`user/memory.rs`), and programs at CPL 3 on the ordinary `Cpu`.

Why not one host mapping per address space, as proposed below:
- **It does not depend on the host's page size or on `fork`.** A 16 KiB host, Windows and even WebAssembly run the same code, with exact 4 KiB permissions.
- **Page faults are the emulator's own**: `cr2` and the error code are right, so demand paging, copy-on-write `fork`, `PROT_NONE` guards and SIGSEGV with `si_addr` need no host signal handler.
- **The JIT needs no change.** Blocks are keyed by physical address, so processes that share a file's pages share its code, and stores into translated pages already invalidate it.
- **The program cannot reach host memory**, unlike with direct addressing without a mask.
- The price is the soft TLB, 1.1 to 1.5x in the table below. Mapping the pool with the host MMU behind the same page tables can come later without changing the kernel.

How it runs:
- `Cpu::enter_hosted_user_mode` (`cpu/hosted.rs`) leaves the CPU at CPL 3. `syscall` stops it with `Exception::HostedSystemCall` and RIP still at the instruction (behind any prefixes). An exception is returned to the kernel and never delivered through an IDT.
- **Code is interpreted the first 16 times it is entered, then compiled** (`Jit::interpret_first`, `Cpu::interpret_straight_line`). Machines still compile at once. The WebAssembly JIT has its own threshold.
- `Kernel::run` (`user/kernel.rs`) takes tasks in turn on one vCPU: `Context` holds a task's registers, CR3 picks its memory. Guest threads on several host threads are a later step.
- **A system call that has to sleep returns `SyscallEnd::Sleep` and is executed again when it wakes**, from the start, with `Task::resumed` saying why. It must have had no effect before it sleeps. Nothing else blocks: when no task can run, `UserHost::wait` does.
- `UserHost` and `HostFile` (`user/host.rs`) are what the embedder provides, in Linux's terms (error numbers, poll bits) but with no numbers that differ between hosts. `FileObject` (`user/file.rs`) is anything a descriptor leads to.
- **The kernel resolves paths itself**, one component at a time (`user/vfs/`), and the host only sees absolute paths without `.`, `..` or symbolic links in them. That confines `--root`, and lets `/dev` and `/proc` lie over the host's: a name the kernel does not know there is the host's, but a number under `/proc` never is. `/proc` files are made when they are read from the start. An open file and a working directory hold a path, and `path_changed` corrects them all when the program renames or deletes something; a rename from outside the program is not noticed.
- **The program's umask is the kernel's**, so `uemulator run` clears its own. `flock` and `fcntl` locks (`user/lock.rs`) are between the program's processes only.
- **Sockets** (`user/socket/`, `user/syscall/net*.rs`): internet sockets are the host's, through `HostSocket` (`user/network.rs`), which are never blocking; Unix sockets live in the kernel, except that connecting to a path where a host's program listens goes to the host; netlink answers only what lists interfaces and addresses. A call that sleeps after it moved some bytes counts them in `Task::transferred`. `--network none` refuses every socket of the host.
- **Waiting** (`wait_queue.rs`, `epoll.rs`, `event_files.rs`, `pipe.rs`). An object of the kernel's own keeps a `WaitQueue`: a task that goes to sleep is registered with it (`FileObject::watch`), a change puts the task on `Kernel::notified` once, and `FileObject::notifies` says that nobody has to look at the object otherwise. The queue also counts new input and new room, which is what edge-triggered epoll compares. The host cannot count those for its files, so there an edge returns after the program's own next transfer (`OpenFile::transfers`). A write that sleeps halfway keeps how much went in `Task::transferred`.
- **Terminals** (`terminal.rs`, `termios.rs`, `syscall/terminal.rs`). Pseudo-terminals and their line discipline are the kernel's. The host's terminal is reached through the `Terminal` trait in Linux's terms, and who has it in the foreground (`Terminals::host`) is only the kernel's to know. The CLI's descriptors for it are never made nonblocking, and its settings come back when the emulator ends, also those the program meant to leave (`stty`).
- **Signals** (`signal.rs`, `signal_frame.rs`, `timer.rs`, `signalfd.rs`). One queue per process, whose entries may name a task, so that sending needs nothing of the task that is running. A task takes its signals at the start of a turn, after a system call and after a fault, never inside a block; a loop without system calls gets them at the end of its turn. A signal for a sleeper resumes it with `Resumed::Signal`: the call runs once more, and only if it would sleep again does it end with EINTR, or start over after the handler (SA_RESTART). Calls that sleep under another mask (`ppoll`) set it with `Kernel::set_temporary_mask`. Host signals come through `UserHost::take_signal`, and a program killed by one makes the CLI exit with 128 plus its number.

### Memory

- `AddressSpace` (`user/address_space.rs`) keeps the mapped ranges as areas, joined where one continues the other, and the free ranges by size (`free_ranges.rs`), so finding room does not walk the areas. Pages come with the first touch. PROT_NONE leaves the page in its table entry with the present bit clear.
- **One page cache** (`user/page_cache.rs`), keyed by the host's device and inode numbers: all mappings of a file use the same frames, copied when a private one is written. Frames outlive the process, so the next one that runs the same library finds its pages and its translated code. A touch reads and maps 64 KiB around it. A file whose size or times changed on the host is read again when it is next mapped, not before.
- **The host's file stays the truth for `read`.** Whatever reads, writes, truncates or syncs a file other than through a mapping has to say so: `Memory::before_file_read`, `after_file_write`, `before_file_sync`, `Kernel::file_resized`. Pages written through a shared mapping go to the file then, at `msync`, when their last mapping goes and when the emulator exits, but not on a timer as with Linux: if the emulator is killed they are lost.
- Shared anonymous memory and `memfd_create` are files that exist only here (`user/memory_file.rs`), through the same cache.
- **The TLB is flushed by the page, and not at all when a page appears or gains a right**: neither is cached. More than 16 pages at once flush all of it.
- Without room, unused pages of the cache go first; then the touching program gets SIGKILL. A mapping larger than all memory is refused unless it is `MAP_NORESERVE` or not writable.
- `Kernel::release_memory` is how a task gives its address space up; the last one frees it. A counter of frames in use lets the tests see that nothing is left.
- Not there: `MADV_REMOVE`, `userfaultfd`, `remap_file_pages`, System V shared memory, huge pages, protection keys.

A page fault costs about 300 ns where the host has the page already (native: 340 ns, on a virtual machine whose page faults are slow). Fresh memory adds the host's own fault, about 900 ns on that machine.

## Measurements

`python3 hack/perf/lock.py quiet -- python3 hack/user/bench.py --rounds 5` prints this table: user + system CPU time in ms, medians of interleaved rounds, with every output compared with the native run's. x86-64 Linux host, 4 CPUs, load 1, everything merged. Half the interquartile range is 7% or less of a cell, 13% for `sort`.

| Row | native | qemu-user | uemulator |
|---|---:|---:|---:|
| startup, static (`busybox true`) | 0.9 | 11.8 | 5.8 |
| startup, dynamic (`/bin/true`) | 1.0 | 18.2 | 9.2 |
| gzip | 975 | 1925 | 2497 |
| awk | 167 | 2444 | 1220 |
| sort | 36 | 229 | 107 |
| sha256sum | 21 | 274 | 36 |
| spawn: 200 times `fork`, `exec`, `wait` | 172 | 370 | **75** |
| tree | 297 | 443 | 586 |
| matrix | 32 | 1642 | 108 |
| integer | 93 | 315 | 375 |
| calls | 108 | 744 | 413 |
| 1M `getppid` | 85 | 223 | 192 |
| ping-pong through two pipes | 1097 | 1284 | **215** |

- **`fork`, `exec` and switching between processes take less than native**: they are table changes in one host process. This host is a virtual machine with slow page faults, which makes native look worse than on bare metal.
- **A system call costs 0.19 µs**, of which 0.06 were there before signals, terminals and timers: each looks for something to do after every call, behind a lock of its own (callgrind: 1,400 instructions a call). One flag for all of them would get most of it back.
- **Building real projects**: `configure && make && make test` of zlib 1.3.1 takes 24 s against 3 s native, `configure && make` of jq 1.7.1 with oniguruma 244 s against 44 s (wall time, one vCPU, once each). The logs and the programs built are the same byte for byte.

The rest of this section was measured on the speed work alone, on a machine that was never quiet; "before" is the foundation. Startup went from 13.5 to 5.3 ms static and from 25.4 to 9.3 dynamic there.

Host instructions, counted by callgrind, do not depend on the load: matrix 1821M before and 1809M now, integer 5186M and 5173M, calls 6352M and 6339M. So long runs cost the same. Not measured: an aarch64 host.

**Where startup went.** `busybox true` compiled 491 regions at some 20 µs each and ran most of them once. Threshold against CPU ms, on the binary before the other cuts:

| Threshold | 0 | 1 | 2 | 4 | 8 | 16 | 32 | 64 | 250 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `busybox true` | 11.2 | 9.3 | 8.2 | 8.0 | 7.2 | 7.1 | 7.1 | 7.0 | 8.1 |
| `/bin/true` | 22.4 | | | | 12.8 | 12.1 | 12.2 | 12.7 | 14.2 |
| sort | 158 | | | 144 | 147 | 147 | | 159 | 183 |

With 16, 40 regions are compiled. gcc's `cc1 -O2` on a small file went from 645 to 459 ms, `bash -c :` from 72 to 47, `perl -e 'print(1)'` from 74 to 39.

The rest, about 2 ms, was memory touched for the first time (a page fault is 2 µs here) and one-time work: 4 MiB of decode cache, now 4096 entries in user mode with the JIT (6.8 to 5.5 ms); 2 MiB of jump cache written at the start; CPUID run once per code segment, a hypervisor exit each; and clap describing every command to parse `run`. The process alone is still about 2 ms.

**A persistent translation cache does not pay, and `run` has none.** With interpretation first, a warm cache file saved 0.2 ms of `busybox true` (6.1 to 5.9), 0.7 of `/bin/true` (9.8 to 9.1), 4 of `bash -c :` (47 to 43) and 28 of `cc1`'s 459, less than 10% each. Every run loads and parses the whole file, and writes it again. A cache for this needs to be mapped and shared, not read.

**Between tasks.** Measured on a scratch merge with the branch that has `fork` and pipes:
- 50,000 round trips through two pipes (100,000 switches): 166 ms, native 220, qemu-user 488. A switch and the read and write around it are 1.7 µs. Emptying the TLB is 12% of the profile and the walks after it about 8%.
- So **tagging the TLB by address space is not worth it**: it would save at most a fifth of a program that does nothing but switch, and each parked TLB would have to follow translated-code marks and unmapping.
- 200 times `fork`, `exec` and `wait` of `busybox true` took 926 ms before the page cache, because every `exec` read the program into new pages, and code is found by physical address: all of it was cold and then compiled again. Now `exec` maps the pages of the cache, and both the translations and the counts carry over: 75 ms.

## What the spike showed

About 250 lines around the existing `Cpu`: a static ELF loader, an identity-mapped address space at CPL 3, and a hook in `Cpu::do_syscall` that answers about 60 system calls (some only stubs) from the host instead of entering ring 0. Ubuntu's static busybox ran correctly the first time, on the interpreter and on the JIT. `direct` is the same with `Gen::tlb_probe`, `host_probe` and `stack_run` in `emit_x64.rs` emitting `[guest address + constant]` in place of the probe.

Seconds, medians of 3 interleaved runs, 4-core Xeon at 2.1 GHz, `qemu-x86_64` 8.2.2 `-cpu max`, AVX2 but no AVX-512 offered by the spike; every output matched the native run:

| Row | native | qemu-user | soft TLB | direct | soft TLB / direct |
|---|---:|---:|---:|---:|---:|
| busybox gzip, 24 MB | 0.534 | 1.123 | 1.284 | 0.887 | 1.45 |
| busybox awk | 0.443 | 6.940 | 3.279 | 2.390 | 1.37 |
| busybox sort | 0.058 | 0.377 | 0.262 | 0.199 | 1.32 |
| busybox sha256sum, 24 MB | 0.022 | 0.276 | 0.043 | 0.038 | 1.13 |
| tree inserts and lookups | 0.393 | 0.504 | 0.622 | 0.446 | 1.39 |
| matrix multiply (double) | 0.017 | 0.871 | 0.056 | 0.037 | 1.51 |
| integer loop over an array | 0.047 | 0.164 | 0.144 | 0.124 | 1.16 |
| recursive calls | 0.094 | 0.631 | 0.366 | 0.327 | 1.12 |
| 1M `getppid` | 0.086 | 0.230 | 0.137 | 0.130 | 1.05 |
| busybox true (startup) | 0.001 | 0.012 | 0.013 | 0.011 | |

Rows under 0.1 s include about 11 ms of startup, which hides part of their ratio.

- **The CPU side is ready.** The missing part is the operating system, not the translator.
- **Direct addressing is faster than qemu-user on every row but startup, which is even.** With the soft TLB, gzip and the tree lose to it.
- **What `direct` leaves out**: write protection of translated code, recovery from guest faults and page permissions. All three cost at `mmap` or on a fault, not per access, but this is an upper bound. The constant is also folded into the displacement, which only a RAM base below 2 GiB allows; elsewhere x86-64 needs a register or the `gs` base.
- **Startup is 11 to 13 ms for 244k instructions** (now 5, "Measurements"), and a machine boots in about 2 s (`47-host-mmu.md`). A shell script or a `configure` run starts thousands of processes, so this matters more than any row above. The interpreter takes 16 ms. Where the time goes was not broken down. The persistent translation cache (`40-jit-persistence.md`) applies as it is.
- The local Hypervisor.framework spike agrees on the size of the gain: 1.32 to 1.37x on gzip (`49-jit-one-to-one.md`).

## Which guests

| Guest | Linux host | macOS host | Windows host |
|---|---|---|---|
| Linux x86-64 | FEX, Box64, qemu-user exist | elfuse needs Rosetta for x86-64; blink is an x86-64 translator | flinux is old; WSL2 is a VM |
| macOS x86-64 | no Apple libraries | Rosetta 2, largely gone in macOS 28 | no Apple libraries |
| Windows x86-64 | Wine with FEX | CrossOver's arm64 preview, Wine with FEX | built into Windows on Arm |

- **Linux programs** are the only guests whose system-call interface is stable and documented, and they can bring their libraries with them. The macOS and Windows columns are also where the least exists.
- **macOS programs** look tempting because Rosetta is ending, but they need Apple's x86-64 `dyld` cache. FEXMacx, which is trying this, takes it from the installed Rosetta, so it goes when Rosetta does. Darwin's system-call interface is private and changes between releases. Not a goal.
- **Windows programs** also have no stable system-call interface, and Wine already solves the operating system. What is needed is a DLL with Wine's ARM64EC and WoW64 emulator interface, as FEX has. It would reuse everything here but the Linux personality, so keep the two apart; it is a separate plan.
- **32-bit programs**: `JitMode::Flat32` already compiles flat 32-bit user code. They need the i386 system calls and addresses below 4 GiB. Later.

Rosetta for Linux virtual machines is reported to survive macOS 28 (press reports, no Apple release note found). So on a Mac the thing to beat for containers is Rosetta in a VM. This mode is for running a program without one.

## The alternative

`uemulator run` could instead resume a snapshot (`29-snapshots.md`) of a small Linux machine with the host's directory shared into it over virtio-fs, start the program and pass its terminal through.

| | Snapshot of a machine | User mode |
|---|---|---|
| Compatibility | complete, it is Linux | what we implement |
| Works on macOS and Windows | as is | the work below |
| New code | a virtio-fs device and an agent in the guest | an operating system personality |
| Speed of the program | soft TLB | 1.1 to 1.5x faster |
| Speed of its kernel work | emulated | native |
| Start | a resume (not measured for this) | about 11 ms |
| Host integration | through the shared directory | direct: processes, sockets, files |

If the goal is "run this Linux tool on my Mac or PC", the snapshot gets there with far less work and no compatibility tail. User mode is worth its cost for speed, for many short processes, and for embedding. **Which of these the mode is for is the first open question.**

## Memory

The proposal for direct addressing, which is now the later accelerator and not what the first version does ("As built").

`47-host-mmu.md` lists six constraints. In user mode:

| Constraint there | Here |
|---|---|
| Host page size | still there: 16 KiB hosts, below |
| Fault recovery | needed, but rare: we make every mapping, so a fault is a guest bug, a guard page, a garbage collector's trick or a write to translated code |
| Dirty log, code tracking | no dirty log. Translated pages are write-protected with `mprotect`, and the write fault invalidates |
| Invalidation, CR3 switches | gone: one address space, changed only by our own `mmap`, `munmap` and `mprotect` |
| Privilege, A/D bits, MMIO | gone |
| Threads, nested paging | threads share the one mapping. No nested paging |

**Layout.** A guest address space is one reserved host range, `host = base + guest`. The personality picks `mmap`, stack and PIE addresses, so they can all sit in a window much smaller than 128 TiB (1 TiB, say), and many fit in one host process. Programs that insist on high addresses (AddressSanitizer's shadow, for one) fail in a small window. A guest access outside the window must still not reach host memory: either mask the address, which costs an instruction, or accept that the guest can reach the emulator's memory, as other user-mode translators do. **User mode is not a sandbox unless that instruction is paid for.** The spike did not measure it.

**Faults.** As designed in plan 47: a side table from host code offset to guest instruction, a handler body in the library, and the embedder installs it (`sigaction` on Linux and macOS, a vectored exception handler on Windows). The handler only moves the PC to an out-of-line path. The persistent cache stores the side table with the block.

**16 KiB hosts** (Apple silicon without the entitlement, some arm64 Linux kernels). Four guest pages share one host protection. This is the normal case and not a corner: of 1148 x86-64 ELF files on an Ubuntu 24.04 system, 893 (78%) have a writable and a read-only segment in the same 16 KiB granule, and all 1148 are aligned for 4 KiB only. So:
- A granule whose four pages agree is mapped directly.
- A mixed granule is `PROT_NONE`; its accesses fault once, and the block is compiled again with the soft-TLB probe for that instruction.
- `MAP_SHARED` of a file at a 4 KiB offset that is not a 16 KiB multiple has no direct mapping. It goes through the soft TLB as well.
- Telling the guest `AT_PAGESZ` = 16384 fixes well-behaved `mmap` callers, but not ELF files already linked.

**Hosts that keep the soft TLB**: WebAssembly, iOS, UEFI. They could still run the mode, which is one more reason to write the personality over traits.

## Memory ordering and threads

- A process with one thread and no shared mapping needs no ordering, and most command-line programs are that. `SharedJit`'s `ordered_memory` already drops blocks translated without it when it is switched on; here `clone(CLONE_VM)` and the first writable `MAP_SHARED` do so. The machine emulator cannot do this, because of its device thread (`38-qemu-fork-lessons.md`). The fork measured forced ordering at about 10% on one core in user mode.
- With threads: `ldapr` and `stlr` as now, or hardware TSO where the host offers it.
- A guest thread is a host thread with its own `Cpu`, as a vCPU is (`22-smp-threads.md`). Futexes are a table in the personality over the host's parking. `Cpu` carries much that a user thread never uses (devices, SVM, the local APIC), and startup will show whether that must be split off.

## The macOS entitlement

macOS 26 added kernel support for third-party x86 translators. From Apple's published source (xnu-12377.121.6):
- `com.apple.developer.cross-architecture-support`, and an `-unmanaged` variant, are the entitlements (`osfmk/arm64/x86_64_compat.h`, `bsd/kern/mach_loader.c`).
- They are what lets a process run with 4 KiB pages; the only other way is Apple's private `com.apple.private.4k-pages`. The spawning process asks with `posix_spawnattr_set_4k_page_size_np` (macOS 26.0), so it is a property of a process from its start: the CLI would start a helper.
- An arm64 program must reserve the first 4 GiB or it is not started; the entitlement lifts that. Without it even a non-PIE guest at 0x400000 needs a base register.
- `MAP_JIT` is granted with them (`tests/map_jit_x86_64_compat.c`).
- `thread_set_x86_64_compat(enable)` is a per-thread Mach trap. Its implementation is not in the published source. The register it presumably sets has bits named `ACTLR_EL1_EnTSO` and `ACTLR_EL1_EnAPFLG`.

From projects that use it, and not checked here:
- The trap turns on TSO, and x86's PF and AF in NZCV. The latter were reported unstable inside a VM.
- It needs a provisioning profile, an ad-hoc signature with it is killed, and calls without it return `KERN_FAILURE`. Whether a free developer account gets the unmanaged variant is disputed.
- CrossOver's arm64 preview needs macOS 26.5.

Consequences:
- A `cargo build` binary cannot have it. The signed app and a signed CLI release could. So both paths have to work, and the one without the entitlement is what developers run.
- **It matters to the machine emulator as well**: it answers constraint 1 of plan 47 on a Mac, could drop `ldapr`/`stlr` from SMP guests, and contradicts plan 49's note that PF and AF cannot be enabled from macOS. Trying it there is a small experiment of its own.

## The Linux personality

The proposal; "As built" is what became of it. Processes share one vCPU and switch CR3, `fork` is copy-on-write, and signals are delivered between turns.

A module of the library, over traits the embedder implements, with files, sockets, time, terminals and entropy behind them. The CLI provides the host's; tests provide fakes. This keeps the library's rules: no stdio, no global state, no `process::exit`.

**Why not pass system calls through on Linux?** It is less code there, but nothing of it carries over to macOS or Windows, and numbers and structures differ between x86-64 and arm64 anyway. One implementation, tested on Linux against the real kernel, serves all three.

**Processes.** The hard part. Windows has no `fork`, and on macOS forking a threaded process with JIT memory is fragile. So guest processes live in one host process, each with its own window and its own threads:
- `fork` copies the written pages. Copy-on-write comes later if copying shows up in a profile. `vfork` and `posix_spawn` (`CLONE_VM | CLONE_VFORK`) need no copy.
- All processes share the code cache, since blocks are position independent. Their key is a guest physical address today; it becomes the backing file and offset, or an anonymous page's identity. This is what would make the second `sh` start fast.
- The cost: the host sees one process, so `ps`, `kill` and per-process limits on the host do not see guest processes, and a crash of the emulator takes the whole tree with it.
- It rules out `binfmt_misc` use, where the host's kernel starts each process. That needs the pass-through variant.

**Signals.** Delivered at block boundaries, like interrupts now, with an x86-64 `rt_sigframe` including XSAVE state. Faults are precise already. A blocking host call has to be interruptible.

**Files.** A sysroot for the guest's loader and libraries, with the host's tree behind it. macOS and Windows file systems are case-insensitive by default and Windows lacks modes, symlinks for ordinary users and names with `:`. `/proc/self`, `/dev` and `/etc` need synthetic parts.

**Size.** blink lists over 150 system calls. elfuse, the closest relative on macOS, returns `ENOSYS` outside its table and does without namespaces, cgroups, `io_uring` and eBPF. The same limits are right here: anyone who needs those has the machine emulator.

## Hosts

| | Linux | macOS | Windows |
|---|---|---|---|
| Page size | 4 KiB, some arm64 16 or 64 KiB | 16 KiB, 4 KiB with the entitlement | 4 KiB, x64 and Arm |
| Placing memory | `mmap(MAP_FIXED)` | the same, above 4 GiB | placeholders (`VirtualAlloc2`, `MapViewOfFile3`), since plain mappings have 64 KiB granularity |
| Faults | `sigaction` | `sigaction` | vectored exception handler |
| TSO on arm64 | not on standard kernels | the entitlement | none public known; to check |
| Events | `poll` | `poll` | sockets, pipes and consoles all wait differently |
| Order of work | first | second | third |

The Windows entries are from general knowledge and were not checked for this plan. The memory rows are about the later direct addressing. What is built needs none of it: pages are the emulator's own, always 4 KiB, whatever the host's are.

### As built

The CLI's `user_host/` has one `StdHost` per system: `unix.rs` for Linux and macOS, `windows/` for Windows. What does not need the system it is for (`windows_names.rs`, `console_text.rs`, `environment.rs`) is tested on every host.

**Where files come from.** Three ways, the same everywhere:

| | `/` of the program | Host files |
|---|---|---|
| nothing | the host's `/`; on Windows a list of its drives | all |
| `--root DIR` | `DIR` | none |
| `--sysroot DIR` | `DIR` | beside it: `/c`, `/d`... on Windows; `/Users`, `/Volumes`, `/private` on macOS; `/home`, `/root`, `/mnt`, `/media`, `/tmp` on Linux |

- A dynamically linked program needs a loader and libraries that macOS, Windows and an arm64 Linux do not have. `--sysroot` is for them: the root directory of some x86-64 Linux system, an unpacked container image for example. If `~/.uemulator/sysroot` exists (`UEMULATOR_HOME` moves it; on Windows it must be set) it is the default there. On x86-64 Linux nothing is the default.
- The top-level names are divided, not merged: a path is either the host's or the sysroot's, so there is no question where a new file goes.
- Without a sysroot, static programs run. `run` says which loader a dynamic one lacks, and says so too when it is given a program for another system or processor (`user_program_check.rs`).
- Later: a command that fetches and unpacks a sysroot. Unpacking has to go through this host code, because a Windows `tar` cannot make the links.

**aarch64 Linux** is the same code as x86-64 Linux.

**macOS**: the same file as Linux. What differs there:
- Error numbers above ERANGE, translated by name (`unix_errors.rs`); device numbers, split into major and minor and put together as Linux does.
- `poll` reports POLLNVAL for terminals on many versions, so `select` waits as soon as one is involved (`unix_poll.rs`).
- The environment loses `PATH`, `MANPATH`, `INFOPATH`, `DYLD_*` and `__CF*`, and with `--root` also `HOME`, `TMPDIR` and `PWD`. `PATH` is what a Linux login has.
- The file system ignores case by default, and a program that has `Makefile` and `makefile` gets one file. Nothing is done about it.

**Windows**:
- *Paths.* `C:\Users` is `/c/Users`. The program may be named either way on the command line. `\\server\share` has no name in the guest; a program started from there starts in `/`.
- *Names.* A character that Windows does not allow (`< > : " | ? * \`, control characters, a dot or a space at the end, the first letter of `con`, `aux` and so on, a byte that is no UTF-8) becomes U+F000 plus its code. WSL, Cygwin and MSYS2 do the same for the characters. The way back is exact. Windows' case is kept and ignored, unless the directory has been made case sensitive (`fsutil file setCaseSensitiveInfo`).
- *Metadata.* Inode, link count and device are the file index, link count and volume serial number. The owner is always root. Of the permissions only "nobody may write" exists, as the read-only attribute. **Whether a file can be executed is in its contents**: it starts with `#!` or is an ELF program or library. So `chmod +x` changes nothing, a script without `#!` cannot be started, and `stat` reads 18 bytes of each file, except of those that are only in the cloud. It needs no store of its own that copying a file would lose.
- *Open files* can be removed and renamed (`FILE_SHARE_DELETE`), unless another Windows program holds them without allowing it, which is EBUSY.
- *Links.* WSL's own kind (`IO_REPARSE_TAG_LX_SYMLINK`), Windows' symbolic links and junctions are read. A junction to a volume without a drive letter is a directory.
- *Terminal.* The console delivers keys and we edit the line (`console_text.rs`), as reading in Windows' line mode blocks. So the editing keys are Linux's: Ctrl-D ends the input, not Ctrl-Z. Raw mode, no echo, `ISIG` and the window's size work; the other settings are kept and do nothing. Output understands escape sequences. Nothing reports a changed window size (no SIGWINCH). `/proc/mounts` knows no drives, so `df` of a path finds no mount point.
- *Changing directories.* Renaming follows Linux's rules, exchanging two names is EINVAL. `chmod` sets the read-only attribute, `chown` to anybody but root is EPERM, and `O_TMPFILE`, FIFOs and device files are not supported.
- *Making links.* `symlink` makes WSL's kind, which needs no privilege and which other Windows programs cannot follow; where the file system has none, Windows' own kind, for which Windows wants developer mode; else it is EPERM.
- *Waiting.* The console can be waited for. A pipe cannot, and is looked at every 1 to 16 ms, less often the longer it is quiet. Writing to a full pipe blocks the whole emulator until its reader takes something.
- *Environment.* Windows' own variables and every variable that holds a Windows path stay behind. `PATH` is a Linux login's, `HOME` the user's directory (`/root` with `--root`), `TERM` is `xterm-256color` unless set.

**WebAssembly and UEFI** build the library's side, and its tests run on `wasm32-wasip1`; there is no host for `run` there.

What was checked where is in the table below: "runs" means tests and programs ran, "Wine" that they ran in Wine 9 on Linux, "types" that it only compiles.

| Host | Library's `user::` tests | CLI tests | Programs |
|---|---|---|---|
| x86-64 Linux | runs | runs | busybox's file applets, byte for byte what the native ones print but for `df` and the kernel's version |
| aarch64 Linux | runs, in `qemu-aarch64` | runs, in `qemu-aarch64` | the same applets with the arm64 JIT, and a glibc `ls` and `bash` with `--sysroot`, in `qemu-aarch64` (without its `-L`, which redirects `/bin`) |
| Windows | types | Wine | the same applets, a shell and `vi` on the console, pipes and redirected files, in Wine |
| macOS | types | types, but the `select` path runs on Linux with a pseudo-terminal | none |
| wasm32-wasip1 | runs, in Node | | |

Wine 9 has neither kind of symbolic link, so making and reading one on a real NTFS has not been seen to work, only the parsing of what Windows returns. Nor has a real Windows console, OneDrive, a case-sensitive directory or a Mac been tried.

## Milestones

Each ends with something that runs. M0 decides whether to go on.

- **M0, measure on Apple silicon.** Not done, and no longer a gate: what is built uses the soft TLB. It decides whether direct memory is worth adding.
- **M1, static programs on Linux hosts.** Done on x86-64; arm64 in QEMU only.
- **M2, dynamic programs, threads, signals.** Done: Python with threads, `asyncio` and `multiprocessing`, and node.
- **M3, processes.** Done: `fork`, `execve`, pipes, `wait4`, job control, and `configure` and `make` of zlib and jq with the same bytes as natively.
- **M4, macOS.** The host code is written and type-checked. Left: running it on a Mac, a sysroot, signals there.
- **M5, Windows.** The host code is written and runs busybox in Wine. Left: a real Windows, sockets, symbolic links seen to work.

Tests follow the rules of `08-testing.md`: hand-assembled static programs, no downloads. The hardware corpus (`37-hardware-corpus.md`) already records ring 3 snippets and can replay through the direct memory path.

## Open questions

1. What is it for: a tool for people on Macs and PCs, speed for many short processes, embedding, or `binfmt_misc` in containers? The first may be better served by the snapshot, the last needs pass-through.
2. Is a base mask worth its instruction, so that user mode can be called a sandbox?
3. Can the entitlement be used in the project's signed builds, and what does the trap cost per call?
4. Where does `awk`'s time go? At 5.4x native it is the worst of the longer rows, even with direct memory.

## Sources

- Apple: [xnu source](https://github.com/apple-oss-distributions/xnu), tag `xnu-12377.121.6`.
- The entitlement in use, unverified: [hadron's architecture notes](https://github.com/Broyojo/hadron/blob/main/docs/architecture.md), [FEX hardware TSO on macOS](https://github.com/aurora-silicon/fex/pull/94), [FEX PF and AF in NZCV](https://github.com/jdrly/FEX/pull/45), [CrossOver's arm64 preview](https://www.codeweavers.com/blog/mjohnson/2026/7/31/crossover-preview-the-right-to-bear-arm64-on-mac) (read only as a search summary).
- Rosetta's end: [Wikipedia](https://en.wikipedia.org/wiki/Rosetta_(software)), [apple/container on Rosetta for Linux](https://github.com/apple/container/issues/76) (search summaries).
- Prior art: [elfuse](https://github.com/sysprog21/elfuse), [blink](https://github.com/jart/blink), [FEXMacx](https://github.com/DoofusPoofus/FEXMacx), [flinux](https://github.com/wishstudio/flinux/wiki/Comparison). blink's README puts its own linear mapping at about 4x its software page tables, which are slower than this soft TLB.
