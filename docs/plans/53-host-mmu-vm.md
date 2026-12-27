# The JIT in a VM, with guest addresses translated by the host's MMU

**Status:** built for all six platforms, run only on KVM: on x86_64 in CI, on arm64 nested in an emulator (see "What has not been checked"). This is workstream E of `49-jit-one-to-one.md` built for real: a prototype on an M5 Max (never merged) ran gzip-compress 1.32 to 1.37x and mem-read 1.47x faster, and shell-text and fork+exec no faster. It takes the place of phase 2 of `47-host-mmu.md` (signals and an `mmap` arena).

A guest load or store in generated code is one host load or store at the guest's own linear address. The translation is a real page table that this library fills. A user process cannot own page tables, so the generated code runs inside a small VM (KVM, Hypervisor.framework or Windows Hypervisor Platform) at its kernel privilege level. **The VM runs only generated code.** It has no devices, no interrupts and no guest operating system of its own; everything else (helpers, the interpreter, devices, the kernel's code) stays where it was, in the host process.

## Switches

- Cargo feature `host-mmu` of `uemulator`, on by default, needs `jit`. `build.rs` turns it into `cfg(host_mmu)` where there is a backend: Linux, macOS and Windows on x86_64 and aarch64.
- `MachineConfig::host_mmu(HostMmuMode)`: `Auto` (the default except on Apple silicon, where it is `Off` until the backend has run on a real Mac: executable memory mapped into a VM is reported to panic the whole machine; used where the hypervisor is there, and for the code that gains from it), `On` (all code that can run this way does; for tests and measurements) and `Off`. The CLI has `--host-mmu auto|on|off`, saved in `machine.toml` as `host_mmu`.
- A host without a usable hypervisor (no `/dev/kvm` or no permission, no entitlement on macOS, no Windows Hypervisor Platform) is not an error: the machine logs why once and runs on the soft TLB as before.

## Two tiers

A block is compiled for one of two tiers, told apart by a bit of its code tag (`HOST_MMU_CODE_TAG`), so the two never chain or link to each other:
- **soft**: what there was before, called as a function in the host process.
- **direct**: guest accesses without a probe. Runs only inside the VM.

Leaving the VM costs microseconds where a helper call costs nanoseconds, so direct code pays only where a long stretch runs without helpers. `Auto` uses it for 64-bit user code (CPL 3) with paging on, no SVM guest and no debugger, of address spaces that measurably run long stretches (`policy.rs`). System calls, interrupts and page faults run the kernel in the soft tier. `On` is direct wherever it is correct, at any privilege level, so the whole differential corpus can run on it.

## Address space inside the VM

Guest linear addresses below 2^47 (user addresses) are themselves. The library's own memory (the code buffer, `Cpu`, the TLB, the jump cache, the block validity table, the return rings, the mailbox) appears at `biased(host address)`, in the upper half: an exclusive or with `HOST_BIAS`, not an or (arm64 host addresses reach 2^48, whose end must not become the end of the half). So generated code must not let a guest address reach the upper half:

> Every guest access is preceded by a check that bit 63 of its address is clear, and otherwise takes its slow path.

- The check is what isolates the guest from the emulator. Leaving it out of one lowering is a guest-to-host escape.
- With bit 63 clear, an address is a user address or not canonical, which faults (#GP on x86, a translation fault on arm64) and takes the slow path too.
- No mapping lies in the last 2 GiB of the upper half (`BIAS_GUARD`), where a small base and a negative displacement lead, so a check of a base register covers `base + disp32` as well. A large base and a positive displacement lead just past 2^63, which is not canonical and far below the biased half.
- User accesses in the guest's upper half do not exist. In mode `On`, kernel accesses there take the slow path.

Code addresses that generated code loads and jumps to (jump cache entries, return ring landings) are biased when stored for the direct tier. Addresses it only compares or passes to Rust are not.

## The mailbox and the doorbell

The VM and the library share a page, the `Mailbox`, and the VM has one way out, the doorbell (`out` on x86, `hvc` or a store to an unmapped address on arm64). Registers are never read or written through the hypervisor's interface after the vCPU is created, which is what keeps the six platform backends small. The code on the VM's side (`monitor_x64.rs`, `monitor_a64.rs`) is written with the JIT's assembler:
- **Run**: the idle loop rings, reads what to enter from the mailbox, calls the direct trampoline and reports its exit code with the next ring.
- **Call**: a helper call puts the function's address and its arguments in the mailbox and rings. The library calls the function in the host process, on the vCPU's own thread, and the result goes back in the mailbox.
- **Fault**: an exception's handler puts the faulting address, the error and the place of the fault in the mailbox and rings. The library either maps the page and lets the access run again, or moves the place to the access's slow path.

Whenever the library removed or narrowed a mapping it sets `Mailbox::flush`, and the VM's side drops its TLB before it goes on.

## Faults

- **Map and retry**: if the guest's page tables allow the access (`Cpu::translate`, which sets Accessed and Dirty and raises nothing here) and the page is RAM that may be accessed directly, the page goes into the VM's tables with the rights the soft TLB has for it, and the instruction runs again. Nothing about the instruction needs to be known.
- **Recover**: everything else (a guest #PF, MMIO, a store to a page with code or to one the dirty log has not seen, an address that is not canonical) goes to the slow path the block already has for a soft TLB miss. The block records which host code belongs to which slow path (`FaultSite`), and `Jit::recovery_for` finds it.
- A fault in the VM at an address that belongs to no site is a bug in the emulator, as SIGSEGV is in the soft tier. The code never goes on from it: the machine ends as below.

## When a run fails

An error of the hypervisor in the middle of a run (`KVM_RUN` with EFAULT or ENOMEM, an exit nobody asked for) or a fault without a site leaves the guest's registers in a VM that cannot be asked for them, maybe with an instruction half done, so the soft tier cannot take over. The machine ends, all vCPUs, with `ExitReason::Internal("vCPU N: the host MMU's VM failed: ...")`, and the log has the same line before the usual state dump. The guest's disks see what a power cut would do. Errors before a run (no VM, no room for a region) only turn the VM off.

## Events and exits

A run ends at the event deadline, `DIRECT_EVENT_INTERVAL` instructions away, or after `EXITS_PER_RUN` exits, whichever is first: code that calls a helper every few instructions would otherwise make tens of thousands of exits, up to 100 ms, with no timer, IPI or exclusive section served. The run then ends at the first block boundary after a helper; a fault past the bound maps its page but still takes the slow path, whose helper makes the code look. So an event waits up to some 25 microseconds of instructions plus some 100 of exits, by the policy's own 1 to 3 microseconds each. `Policy` judges after every run. On the virtual clock deadlines are 4,096 instructions apart and do not depend on exits.

`Policy` remembers 16 address spaces per vCPU, in sets of four. One that is forgotten leaves its wait to the one that takes its place, so that more busy processes than places do not make the same bad candidate enter the VM in every time slice. A new process that gets a dead one's CR3 also gets its tier: nothing tells the two apart, and if the VM does not pay it is left within two windows of 512 exits.

**Rule for lowerings:** from the first access of a site to its last, nothing may change that the slow path reads. The soft probe came before all of an instruction's accesses; the fault comes in the middle.

## What the tables may hold

**The VM's guest half is a subset of what the soft TLB would allow.** Whatever empties or narrows the soft TLB does the same to the tables (`cpu/host_mmu.rs` has the hooks). A flush of the soft TLB's slots for lack of room is not an invalidation. Stores to a page are mapped only once the soft TLB has a write tag for it, so the dirty log and `mark_code` keep working as they do.

## Per vCPU

Each emulated vCPU has a VM of its own (Hypervisor.framework allows one per process: there the vCPUs share it, in separate ranges of its physical space), made on its own thread at the first use. So no tables are shared, and a shootdown reaches another vCPU as it did before: that vCPU leaves generated code and flushes its own.

## arm64

- **Registers**: EL1 on SP_EL1 with interrupts masked and the MMU on from the first instruction, a 4 KiB granule and 48-bit addresses in both halves, no top-byte-ignore. TPIDR_EL1 is the mailbox; the fault handler puts two registers aside in TPIDR_EL0 and TPIDRRO_EL0, so it needs no stack. PSTATE.SSBS is what the host process has: a hypervisor starts vCPUs with it clear, which holds loads back behind stores.
- **Memory**: normal write-back inner-shareable, as a process's own memory is, so atomics, exclusives and acquire/release mean the same at both addresses of a page. An exclusive pair with a fault in it goes round its loop again.
- **TLB**: the CPU keeps a read-only translation through the permission fault it causes, so making a page writable sets `flush` too. Every entry is tagged with an ASID (TTBR1_EL1's), zero where each vCPU has a VM of its own; Hypervisor.framework gives each vCPU another. Entries are changed in place without break-before-make: nothing accesses the address before the monitor's `tlbi`.
- **Faults**: a misaligned exclusive or atomic faults on a mapped page. Such a fault reports no address and recovers.
- **Doorbell**: KVM hands `hvc` to user space only with SMCCC filters (Linux 6.4), so there it is a store to an unmapped physical page, at the first address of the biased half. Elsewhere `hvc #0`.
- **Host page size**: only regions are aligned to it (`Platform::map_granule`). The VM's own tables have 4 KiB pages on a 16 or 64 KiB host too, so guest pages need no grouping, unlike in `47-host-mmu.md`.
- **New code**: the cache maintenance by the library's address covers the biased one (`monitor_a64.rs` says why).
- **Not tested by the rig**: QEMU's emulation drops its TLB at every exit from the VM (the self-test passes there with the monitor's `tlbi` taken out), has coherent instruction caches and ignores memory types, and has no FEAT_AFP before version 10. Those points rest on the architecture until real hardware runs them.

## macOS: what may be mapped

**Giving a VM a page of executable memory panics the whole Mac.** On Apple Silicon the kernel's page-table monitor (SPTM) gives every physical page a type, and pages of a `MAP_JIT` mapping, or of a program's or library's code, may not be in a VM's second-stage tables. `hv_vm_map` succeeds; the panic (`VIOLATION_ILLEGAL_MAPPING_TYPE`, `XNU_USER_JIT` or `XNU_USER_EXEC` into `XNU_STAGE2_ROOT_TABLE`) comes when the VM first touches the page. An alias of the same pages has the same type. Hence:

- The VM runs a copy of the code buffer in plain memory (`sys/code_copy.rs`). Every write to the buffer goes through `ExecMem`, which makes it twice, patches as single atomic stores, and flushes the instruction cache by both addresses. The copy starts when a VM first maps the buffer; without one, writes cost an uncontended lock more. Intel Macs, which do not have the restriction, use it too, for the sake of one way.
- `hvf/memory.rs` asks the kernel about every range right before `hv_vm_map` and passes only private, anonymous, readable and writable memory with the tag of an allocator, a stack or a plain `mmap`. Anonymous memory may become executable by default, so it takes that away for good (`mach_vm_protect`, the maximum protection) and checks again; for the code copy and the monitor's block it does so after `hv_vm_map`, which may want it. Anything else, a query that fails included, means no VM.

The program needs the `com.apple.security.hypervisor` entitlement: `hack/apple/sign-hypervisor.sh` signs a build of the CLI with it, and the app has it.

A thread can have one vCPU, so with `--smp timeshare` only the first emulated vCPU gets a VM.

## Who implements what

| File | What |
|---|---|
| `jit/host_mmu/mod.rs` | `HostMmu`, the run loop, regions, the self-test |
| `jit/host_mmu/monitor_{x64,a64}.rs` | the VM's side, and the vCPU's initial state |
| `jit/host_mmu/tables.rs` | the VM's page tables, both halves |
| `jit/host_mmu/policy.rs` | which code runs in which tier |
| `jit/host_mmu/{kvm,whp,hvf}*.rs` | the platforms |
| `cpu/host_mmu.rs` | the hooks in `Cpu` |
| `jit/emit_x64.rs`, `jit/emit.rs`, `jit/arch_*.rs` | the direct tier's lowering and prologue |

## Testing it

- `UEMULATOR_TEST_HOST_MMU=on` runs the library's JIT tests in the VM wherever they can (`testkit::test_host_mmu_mode`). The tests of the VM itself (filter `host_mmu`) always try to make one.
- Without a hypervisor they are skipped with a line that says why; `UEMULATOR_TEST_REQUIRE_HOST_MMU=1` makes that a failure, for CI.
- `hack/host-mmu/kvm-rig.sh x86_64|aarch64 PROGRAM ARGS...` runs a static test binary under nested KVM in an emulated guest, on Linux hosts without `/dev/kvm`: for example `RIG_ENV="UEMULATOR_TEST_REQUIRE_HOST_MMU=1" hack/host-mmu/kvm-rig.sh x86_64 TEST_BINARY --test-threads=2 host_mmu`. It says whether the code is right, never how fast it is.

## What has not been checked

- **arm64 hardware.** GitHub's arm64 runners have no KVM, so results come from `hack/host-mmu/kvm-rig.sh`, KVM inside QEMU's emulation. It does not show a missing TLB flush, a missing instruction cache flush or a wrong memory type.
- **macOS and Windows.** Both backends compile and their platform-independent parts are tested, but neither has created a VM. On a Mac run `cargo test --release -p uemulator --lib host_mmu::hvf::memory` first: it checks what would be mapped without making a VM.
- **Speed.** The thresholds of `policy.rs` and the exits of a run are estimates. The figures at the top are the prototype's.
- **A real kernel, AVX-512 and hosts with 16 KiB pages** in the VM, and on arm64 much of the flags and arithmetic corpus, which takes too long in the rig.
- **Speculation.** The check of bit 63 is a branch, and the library's memory is mapped behind it. A guest that mistrains the branch may load from there speculatively (Spectre variant 1). Nothing masks the address, and nobody has tried it.

The isolation has failed once. On x86-64 the second copy of a vector loop kept what the first round had proven of an address, so user code of the guest could read a host pointer and write to `Cpu`. `jit/isolation.rs` and `cpu/host_mmu_tests.rs` have the programs, and the checkers of direct blocks (`direct_check.rs`) now follow a loop's links. Whoever keeps a proof across a new kind of edge has to teach the checker that edge first.
