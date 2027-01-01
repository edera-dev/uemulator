# uemulator plans

Index of the design plans, in reading order. Each file starts with a status line (implemented, partially implemented, proposal, reference); several end with open questions to check against the QEMU tree or the kernel docs. [`../README.md`](../README.md) groups them by topic.

| file | topic |
|------|-------|
| 00-overview.md | goals, non-goals, architecture, crate layout, key decisions |
| 01-api.md | public embedding API, console, exit reasons, threading |
| 02-boot.md | the target kernel, direct 64-bit boot, boot_params, e820 |
| 03-cpu.md | x86_64 state, decoder, lazy flags, exceptions, CPUID/MSR contract |
| 04-memory.md | physical memory, bus, soft TLB, page walk, SMC tracking |
| 05-ir-interp.md | micro-op IR (designed, not built as written), decode cache, run loop, interpreter |
| 06-jit.md | W^X handling, aarch64, x86_64 and WebAssembly backends, probe/fallback, chaining, the shared code cache |
| 07-devices.md | serial, PIC, PIT, CMOS, clock, reset, gotchas |
| 08-testing.md | unit, differential, boot tests |
| 09-qemu-map.md | which QEMU files to read for which subsystem; fork notes |
| 10-milestones.md | ordered milestones with observable exit criteria |
| 11-storage-net-console.md | configurable RAM, virtio-pci disk/net/console (resize) |
| 12-uefi.md | UEFI application, `no_std` port, hardware-MMU analysis |
| 13-web.md | WebAssembly port |
| 14-avx-and-virtualization.md | AVX/AVX2/FMA and SVM (implemented, details in 03); the VMX design (not implemented) |
| 15-legacy-modes.md | real mode, protected mode, compatibility mode, virtual-8086, task switching, firmware boot |
| 16-iommu.md | AMD IOMMU: registers, command buffer, event log, device table, I/O page tables, interrupt remapping, IVRS |
| 17-bios.md | BIOS services as host code, booting a disk's boot sector |
| 18-xen-dom0.md | Xen dom0 on a modern AMD machine through UEFI: ACPI, IOMMU wiring, SMP, firmware, Xen itself; status per step |
| 19-uefi-firmware.md | the UEFI firmware, key-value store, handoff page |
| 19-uefi-default-kernel-boot-plan.md | the task-by-task plan that made UEFI the default and boots `--kernel` through it (done) |
| 20-jit-perf.md | JIT performance: direct chaining, inline integer ops, SIMD fast paths, measured against the initramfs unpack |
| 21-ryzen-7000-parity.md | the Zen 5 Turin CPU model and its speculation posture, and the parity work from public documentation: the small Zen extensions, LA57, PKU, CET, the SVM additions, PerfMonV2, LBR v2 and IBS (done); a selectable CPU profile with a Ryzen 7000 identity (proposal) |
| 22-smp-threads.md | one host thread per vCPU: shared RAM and devices, the exclusive section, code invalidation across threads, atomics and x86 ordering, the thread-spawn provider |
| 23-guest-io-perf.md | guest-visible performance (syscalls, memcpy/memset, disk, network): the in-guest benchmarks in `hack/perf/guest/`, what bounded each and what changed |
| 24-display-input.md | graphical console: virtio-gpu (2D), virtio-input keyboard and tablet, the boot framebuffer and the firmware's GOP and screen console, the display/input handles, `--display`, the CLI's web viewer |
| 25-gpu-3d.md | guest 3D through virtio-gpu (implemented through M5: GLES 3.0 for Mesa's virgl driver, drawn on WebGL2 on the page and on the host's OpenGL in the CLI): virgl on WebGL2 against Venus on WebGPU, the render worker, fences, milestones |
| 26-tpm-secure-boot.md | TPM 2.0 (CRB device, measured-boot command set), the firmware's TCG2 protocol and event log, Secure Boot with Microsoft's keys and authenticated variables, `uemulator-crypto` |
| 27-wisp.md | internet for web guests through a Wisp relay over WebSocket; the user-mode gateway moved into the library and shared with the CLI (implemented) |
| 27-wisp-plan.md | the task-by-task implementation plan for 27 (done) |
| 28-apple.md | SwiftUI app for macOS, iOS and iPadOS (M0-M5 built: `apple/uemulator.xcodeproj`; the in-app network segment between machines is not): a native engine (JIT on macOS, interpreter on iOS) and a WebKit engine that runs the WebAssembly build and its JIT in a hidden `WKWebView`, the Xcode project, the bridge, milestones |
| 29-snapshots.md | machine snapshots: suspend and resume through a host sink, the same on every host, so a machine moves between the native and WebAssembly builds; `#[derive(Snapshot)]`, I/O consistency, the iOS background flow (implemented) |
| 30-gdb-stub.md | GDB remote stub: the RSP engine in the library (sans-I/O), breakpoints, watchpoints and single-step through the interpreter's debug path, a thread per vCPU, `--gdb` on the CLI (implemented) |
| 31-host-fpu.md | SSE/AVX/AVX-512 floating point on the host FPU (`x-ssefp`): when the host's result is exactly soft-float's, the exactness checks and the fallbacks, per host (implemented) |
| 34-incremental-snapshots.md | dirty-page tracking, snapshot format 2 (deltas, LZ page compression), checkpoints of a running machine and resuming a chain (implemented) |
| 35-quick-bootstrap.md | `quick bootstrap`: unattended Alpine, Debian and Fedora installs from a few answers (user, passwords, hostname, SSH key, locale, packages), the answer file appended to the installer's initramfs as a cpio, the Apple app's Install sheet (implemented; Alpine, Debian and Fedora installed for real through the CLI) |
| 35-quick-bootstrap-plan.md | the task-by-task implementation plan for 35 (done) |
| 36-arm64-metal.md | the UEFI app as a whole machine on bare-metal arm64: JIT under UEFI, firmware disks, network, screen, SMP on physical cores, PCIe passthrough through the SMMU (arm64) or VT-d and AMD-Vi (x86) with an MSI doorbell page and the host's PCIe topology mirrored; what cannot work and why (M0 to M4 implemented, run under QEMU) |
| 37-hardware-corpus.md | instruction snippets and compiled C programs recorded on a real x86 CPU and replayed as unit tests on the interpreter and the JIT; the sweeps over every encoding and the map of which are #UD; the bugs they found (implemented) |
| 38-qemu-fork-lessons.md | the QEMU TCG fork's change plans and findings triaged against this JIT: what was ported (ldapr for guest loads, read-modify-write faults as writes, a barrier for failed locked cmpxchg, the xor zeroing idiom, a return stack, exit checks on cycle edges only, float arithmetic past `Cpu::exec`, host CRC32, backward rep strings in bulk, one W^X lift per translation, misaligned ordered accesses inside a granule, prefetch as prfm, halt polling, a sticky-precision shortcut, paired push/pop), what was already here, what was measured and deferred, the hazards checked (triage complete) |
| 39-vector-jit.md | vector instructions on the host's vector unit: the shared lane engine (integer SSE, AVX, AVX-512 as 128-bit host lanes with masks), host-exact floating point (arithmetic, FMA, compares, conversions) opmask compares, vpternlog, broadcasts and AES/CLMUL on aarch64, x86-64 (AVX2/AVX-512 where the host has them) and wasm, the domain each form is limited to, the vector register cache, benchmarks, what was measured and dropped, and what is open (mostly done) |
| 40-jit-persistence.md | the persistent translation cache: blocks keyed by their exact guest bytes, relocated on load (assembler relocations checked on every test translation), a file per machine with a size cap, on the CLI, the UEFI app and the Apple app's native engine; measured warm against cold, why the WebAssembly build has none (done on native) |
| 41-windows-xp.md | machine bases (legacy, modern, virtio) with per-backend disk, network, console and display choices; Windows XP from its install CD on the legacy base (El Torito, i8042, VGA, PIIX IDE, RTL8139) and Windows 11 on the modern one (in progress) |
| 42-legacy-jit.md | JIT for real mode, virtual-8086 mode and 32-bit protected mode: the JIT mode as a property of the block, the code tag in block keys, what ends a block, 32-bit addressing, stack and EIP in the generators, the 4 GiB wrap, staged from flat 32-bit code (stage 1 done on aarch64: Alpine i686 boots 35x faster) to segmented, real and V86 code |
| 43-usb.md | USB 2.0: an EHCI controller (no companions, high-speed devices), the periodic and asynchronous schedules, a HID boot keyboard and an absolute HID tablet, input routing beside the i8042, `--usb` (in progress) |
| 44-windows-11.md | Windows 11 on the modern base: NVMe disks, a SATA (AHCI) DVD drive, an e1000e NIC, NVMe and AHCI in the UEFI firmware with El Torito CD boot (in progress) |
| 45-qemu-tcg-bench.md | uemulator against upstream QEMU TCG on one guest: boot, gzip, openssl, shell, scalar CPU, memory and vector rows timed on the host, the ISA pinning that keeps the code paths equal, and the results per round (`hack/perf/tcg/`), with what would make each row faster (round 3: the fixes built; round 4: an x86-64 host, with native times; round 5: the JIT work of plans 46–48 merged) |
| 46-jit-regions.md | Compiling regions larger than one block, so block transitions (chain stub, cross-page checks, flag materialization, icount) become branches: phases from counting transitions to multi-page regions (phases 0 and 1 built: `jit-stats` counters, single-page forward regions with joins; loops and multi-page regions measured as not worth it yet) |
| 47-host-mmu.md | A guest address space backed by the host MMU instead of the soft-TLB probe: the constraints (16 KiB host pages, fault recovery, dirty log, invalidation) and a first slice through the kernel's direct map (phase 0 measured; phase 1 not worth building for the benchmark rows) |
| 48-jit-lowering-layer.md | One lowering for the aarch64, x86-64 and WebAssembly JITs: the parity census of what each lowers inline (`hack/jit/parity.sh`), a shared layer for the decisions with a trait of primitives per backend, and x86-64 parity with aarch64 (pinned guest registers, deferred flags) (in progress) |
| 49-jit-one-to-one.md | Toward one host instruction per guest instruction: the expansion profile (`jit-profile`, `hack/perf/jit/expansion.py`), host instruction counters in `ab.py`, the lock that lets parallel work share the machine (`hack/perf/lock.py`), the baseline by row and form, the results, what was tried and dropped, prior art and what is left |
| 50-jit-three-backends.md | Plan 49's goal on aarch64, x86-64 and WebAssembly together: the rules for work in parallel, the workstreams, the baseline of all three and the results |
| 51-jit-x86-host.md | The x86-64 JIT on a real x86-64 host: the host's own BMI and bit counts, flag records carried round loops and across vector code, arithmetic in register slots, division at its own width; the counts before and after, and what is left |
| 52-formal-corpus.md | the hardware corpus (37) extended into an oracle for a formal x86-64 model in Lean: single-step transitions, exhaustive tables, decoding of arbitrary bytes, segmentation, footprints and fault priority, memory ordering, undefined behaviour marked as such, and a documented export with a Lean model that is checked against it (implemented for user mode) |
| 53-host-mmu-vm.md | The JIT's code inside a small VM (KVM, Hypervisor.framework, Windows Hypervisor Platform) whose page tables translate guest addresses, so a guest load or store is one host instruction: the soft and direct tiers, the doorbell, faults, what isolates the guest, `--host-mmu` (built, run only on KVM so far) |

Rules for implementers: `../ext/qemu-uplink` is read-only reference. Behaviour and algorithms are studied there; code is written fresh in Rust, not transliterated. Built with `--no-default-features` the library has no third-party dependencies on hosted targets (only the workspace's `uemulator-crypto` and `uemulator-snapshot-derive`; UEFI and wasm32 builds add `libm`).
