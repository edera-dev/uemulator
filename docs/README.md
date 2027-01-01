# uemulator documentation

The design plans in [`plans/`](plans/README.md) are the source of truth for how uemulator works and what it does. Each one starts with a status line. [`plans/10-milestones.md`](plans/10-milestones.md) is the log of what is done and how each piece was verified. Plans are numbered in the order they were written. This page groups them by topic.

## Architecture overview

- [00-overview.md](plans/00-overview.md): goals, architecture, crate layout and the decisions that shaped the design.
- [01-api.md](plans/01-api.md): the public embedding API (`MachineConfig`, `EmulatedMachine`, console, exit reasons, threading) and the CLI.
- [10-milestones.md](plans/10-milestones.md): status log and the original milestones with their exit criteria.
- [09-qemu-map.md](plans/09-qemu-map.md): which QEMU sources were used as reference for which subsystem.

## CPU and JIT

- [03-cpu.md](plans/03-cpu.md): CPU state, decoder, lazy flags, exactness rules, the CPUID/MSR contract, instruction extensions, AVX-512, SVM, time-shared SMP.
- [05-ir-interp.md](plans/05-ir-interp.md): the interpreter and run loop; the micro-op IR as originally designed.
- [06-jit.md](plans/06-jit.md): JIT design, covering the aarch64, x86_64 and WebAssembly backends, W^X, chaining and the shared code cache.
- [14-avx-and-virtualization.md](plans/14-avx-and-virtualization.md): AVX and SVM pointers, and the VMX design that has not been implemented.
- [15-legacy-modes.md](plans/15-legacy-modes.md): real mode, 16/32-bit protected mode, compatibility mode, virtual-8086 and task switching.
- [22-smp-threads.md](plans/22-smp-threads.md): one host thread per vCPU, covering shared state, the exclusive section, atomics and x86 memory ordering.
- [21-ryzen-7000-parity.md](plans/21-ryzen-7000-parity.md): the Zen 5 Turin CPU model (speculation controls, performance monitoring, IBS, CET, LA57, PKU, the SVM additions) and the parity work behind it; a selectable Ryzen 7000-class profile is still a proposal.

## Memory

- [04-memory.md](plans/04-memory.md): physical layout, soft TLB, page walk, self-modifying-code tracking, atomicity.

## Devices

- [07-devices.md](plans/07-devices.md): clock, legacy PC devices, LAPIC and IOAPIC, ACPI, HPET, PCIe ECAM, MTRRs.
- [16-iommu.md](plans/16-iommu.md): the AMD IOMMU, covering translation, interrupt remapping and IVRS.
- [11-storage-net-console.md](plans/11-storage-net-console.md): configurable RAM and the virtio-pci disk, network and console.
- [24-display-input.md](plans/24-display-input.md): the graphical console: virtio-gpu, virtio-input, the firmware's GOP framebuffer, the display and input handles and the CLI's web viewer.
- [25-gpu-3d.md](plans/25-gpu-3d.md): guest 3D through virtio-gpu: the device side, the virgl decoder, TGSI translator and renderer, WebGL2 on the page and OpenGL in the CLI (done through M5), virgl on WebGL2 (recommended) against Venus on WebGPU, the render worker and milestones.

## Firmware and boot

- [02-boot.md](plans/02-boot.md): direct 64-bit Linux boot, `boot_params` and e820.
- [19-uefi-firmware.md](plans/19-uefi-firmware.md): the built-in UEFI firmware, its handoff page and key-value store.
- [19-uefi-default-kernel-boot-plan.md](plans/19-uefi-default-kernel-boot-plan.md): its implementation plan for making UEFI the default firmware and booting `--kernel` through it, task by task (done).
- [17-bios.md](plans/17-bios.md): BIOS services as host code, and booting a disk's boot sector.
- [41-windows-xp.md](plans/41-windows-xp.md): machine bases (`--base legacy|modern|virtio`) and per-backend device choices; installing Windows XP from its CD on the legacy base and Windows 11 on the modern one, milestone by milestone (in progress).
- [18-xen-dom0.md](plans/18-xen-dom0.md): bringing up a Xen dom0 on the emulated AMD machine, step by step.
- [26-tpm-secure-boot.md](plans/26-tpm-secure-boot.md): the TPM 2.0 (keys, sessions, NV, persistence), measured boot and the event log, Secure Boot with Microsoft's keys.

## Storage and network

- [11-storage-net-console.md](plans/11-storage-net-console.md): virtio-blk, virtio-net and user-mode NAT.
- [27-wisp.md](plans/27-wisp.md): internet for web guests through a Wisp relay, and the user-mode gateway shared with the CLI.
- [27-wisp-plan.md](plans/27-wisp-plan.md): its implementation plan, task by task (done).
- [spec/uemulator-disk-format.md](spec/uemulator-disk-format.md): the udisk image format (sparse, copy-on-write, servable over HTTP).

## Other hosts

- [13-web.md](plans/13-web.md): the WebAssembly port and the browser page.
- [28-apple.md](plans/28-apple.md): the SwiftUI app for macOS and iOS in `apple/` (milestones M0-M5 built): native engine, and the WebAssembly JIT run in a hidden WebKit view.
- [35-quick-bootstrap.md](plans/35-quick-bootstrap.md): `quick bootstrap`, unattended distro installs from a few answers, in the CLI and the Apple app (implemented).
- [35-quick-bootstrap-plan.md](plans/35-quick-bootstrap-plan.md): its implementation plan, task by task (done).
- [12-uefi.md](plans/12-uefi.md): uemulator as a UEFI application, including the hardware-virtualization path.
- [36-arm64-metal.md](plans/36-arm64-metal.md): running a real x86_64 OS on bare-metal arm64 from the UEFI app: JIT, firmware disks, NIC and screen, SMP on physical cores, and physical PCIe devices passed through the SMMU or, on x86 hosts, VT-d or AMD-Vi, at their host addresses behind mirrored root and switch ports (M0 to M4 implemented, run under QEMU).
- [29-snapshots.md](plans/29-snapshots.md): suspending a machine to a snapshot and resuming it, on any host, keeping its disks consistent: how the app survives iOS ending it and moves a machine between engines.
- [34-incremental-snapshots.md](plans/34-incremental-snapshots.md): dirty-page tracking, delta snapshots with page compression, and checkpoints of a running machine to go back to.

## Performance

- [20-jit-perf.md](plans/20-jit-perf.md): JIT performance work, covering direct chaining, inline lowering and SIMD fast paths, with measurements.
- [23-guest-io-perf.md](plans/23-guest-io-perf.md): performance as the guest sees it (syscalls, memory, disk and network), with in-guest benchmarks.
- [31-host-fpu.md](plans/31-host-fpu.md): SSE, AVX and AVX-512 floating point on the host FPU where the result is provably the soft-float engine's, and the differential tests that show it.

## Testing

- [08-testing.md](plans/08-testing.md): unit, instruction and differential (JIT against interpreter) tests.
- [37-hardware-corpus.md](plans/37-hardware-corpus.md): 58,077 instruction and compiled-program cases recorded on real hardware, every encoding among them, and replayed on the interpreter and the JIT, with the emulator bugs they found (implemented).
- [spec/hardware-corpus-format.md](spec/hardware-corpus-format.md): the corpus's file formats, the starting state and the environment a case ran in, enough to use the data without the emulator; `lean/` has a reader and a small model that do.
- [38-qemu-fork-lessons.md](plans/38-qemu-fork-lessons.md): lessons from the QEMU TCG fork in `../ext/qemu-workspace`, triaged against this JIT: ported, already here, measured and deferred, or not applicable, with the fork's numbers and the hazards checked.
- [39-vector-jit.md](plans/39-vector-jit.md): vector instructions on the host's vector unit on every backend: the lane engine, host-exact floating point and its domain, AES/CLMUL, the vector register cache, benchmarks, what was measured and dropped, what is open.
- [40-jit-persistence.md](plans/40-jit-persistence.md): the persistent JIT translation cache: content-keyed blocks relocated on load, the file per machine and its size, the CLI, UEFI and Apple settings, warm against cold boots, and why the WebAssembly build has none.
- [42-legacy-jit.md](plans/42-legacy-jit.md): compiling 16- and 32-bit guest code: JIT modes keyed into the block cache, block ends, addressing, stack and EIP outside 64-bit mode, staged from flat 32-bit protected mode (Windows NT, 32-bit Linux, compatibility mode) to segmented, real and virtual-8086 code.
- [43-usb.md](plans/43-usb.md): USB 2.0 for an absolute pointer and a keyboard: an EHCI controller with a HID keyboard and tablet, `--usb`, and the `modern` base's input (in progress).
- [44-windows-11.md](plans/44-windows-11.md): Windows 11 on the modern base: NVMe disks (`--disk-bus nvme`), a SATA DVD drive, an e1000e NIC and firmware drivers for them (in progress).
- [45-qemu-tcg-bench.md](plans/45-qemu-tcg-bench.md): uemulator against QEMU TCG on the same guest (boot, gzip, openssl, shell, CPU, memory, vector), with the harness in `hack/perf/tcg/`, results per round and what would make each row faster.
- [46-jit-regions.md](plans/46-jit-regions.md): compiling regions larger than one block so transitions become branches (the `jit-stats` transition counters and single-page forward regions built).
- [47-host-mmu.md](plans/47-host-mmu.md): a host-MMU-backed guest address space in place of the soft-TLB probe, what limits it on 16 KiB-page hosts, and a first slice through the kernel's direct map (phase 0 measured: the direct map is too small a share of the benchmark rows for phase 1).
- [48-jit-lowering-layer.md](plans/48-jit-lowering-layer.md): one lowering for the three JIT backends: the parity census of which forms each lowers inline (`hack/jit/parity.sh`), the shared lowering layer, and x86-64 pinned registers and deferred flags (in progress).
- [49-jit-one-to-one.md](plans/49-jit-one-to-one.md): toward one host instruction per guest instruction: how expansion is measured, how parallel measurements share the machine, the baseline, the results, what was dropped and what is left.
- [50-jit-three-backends.md](plans/50-jit-three-backends.md): the same goal on aarch64, x86-64 and WebAssembly together: the rules parallel work follows, the workstreams, the baseline and the results.
- [51-jit-x86-host.md](plans/51-jit-x86-host.md): the x86-64 JIT measured on a real x86-64 host for the first time: what became the host's own instruction, the counts and what is left.
- [52-formal-corpus.md](plans/52-formal-corpus.md): the hardware corpus extended into an oracle for a formal x86-64 model in Lean, and that model (implemented for user mode).
- [53-host-mmu-vm.md](plans/53-host-mmu-vm.md): the JIT's code in a small VM on the host's hypervisor, so that the host's MMU translates guest addresses instead of the soft-TLB probe: the two tiers, how code leaves the VM, faults, isolation and `--host-mmu` (built, run only on KVM so far).
- [30-gdb-stub.md](plans/30-gdb-stub.md): the GDB remote stub, a sans-I/O protocol engine in the library that gdb and lldb attach to.
- [`CLAUDE.md`](../CLAUDE.md): the project's test rules and the real-guest checks to run after touching particular subsystems.

## Specifications

- [spec/uemulator-disk-format.md](spec/uemulator-disk-format.md): udisk, version 1.
