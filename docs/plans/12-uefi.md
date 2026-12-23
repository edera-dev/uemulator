# UEFI application

**Status:** implemented. The Intel VMX path is written but has never run; see Status below. The emulator path grew the JIT, disks, network, a screen and SMP for running on bare-metal arm64 (`36-arm64-metal.md`, M0 to M2).

`crates/uemulator-uefi` is a `no_std` UEFI application (`x86_64-unknown-uefi`, `aarch64-unknown-uefi`) that embeds the library, loads a bzImage and an initramfs from the boot filesystem and runs them on the emulated machine. The guest is always x86_64. On an aarch64 host build that is cross-architecture emulation; on an x86_64 build it is x86_64 on x86_64.

## Status

- Boots the Alpine netboot kernel and initramfs to userspace on both targets (the same stop as the CLI without a disk: `Mounting boot media: failed`). Verified: aarch64 under `qemu-system-aarch64 -accel hvf`, about 39 s with the interpreter. x86_64 under TCG on an arm64 host reaches the kernel banner (about 8 minutes, an interpreter inside an emulator) but was not run to userspace.
- Emulator path: the JIT, in `EfiLoaderCode` pages the app hands the library through `MachineConfig::code_memory` (`src/code_memory.rs`; the firmware's memory attribute protocol, where present, clears read-only and no-execute on them). The library does the arm64 cache maintenance itself (`sys.rs`, freestanding `imp`). `jit=off` keeps the interpreter. Under TCG on an x86 host, the aarch64 build reaches Alpine's `Mounting boot media` in 72 s with the JIT; the interpreter had not got there after 32 minutes.
- Disks, network, screen and keyboard: see Application below.

## Library changes for `no_std`

The switch is `cfg(freestanding)` (set by `crates/uemulator/build.rs` for UEFI and for wasm32 other than WASI; it replaced `target_os = "uefi"`), not a feature, so `--no-default-features` on a hosted target is unchanged and still has no dependencies.

- `lib.rs` is `no_std` when freestanding and links `alloc`. `prelude.rs` re-exports the `alloc` names that `std` provides implicitly.
- `sync.rs` re-exports `std::sync` on hosted targets; on UEFI `Mutex` is a spinlock and `Condvar` does nothing (one thread).
- `math.rs` provides the float methods `core` lacks (`sin`, `sqrt`, `floor`, ...) through `libm` (a dependency on UEFI and wasm32 only), under their `std` names.
- No threads unless the embedder supplies `MachineConfig::thread_spawner` and a `host_clock` (`docs/plans/22-smp-threads.md`). The UEFI app supplies both for `cpus=` above 1 (SMP, below); otherwise `EmulatedMachine::start` only marks the machine started and `wait` runs the vCPUs on the calling thread.
- The freestanding `Condvar` never blocks; with the embedder's threads its immediate return is a spurious wakeup, which every caller handles, so a wait spins.
- `MachineConfig::code_memory` takes the JIT's code buffer from the embedder (a `CodeMemory`: base and size of read-write-execute memory), since a freestanding library cannot map any.
- `MachineConfig::deferred_device_kicks` makes a virtio doorbell only record the kick; the device thread runs it on its next tick (`Transport::deferred_kicks`). The UEFI app needs it because the vCPUs run on processors that may not call the firmware, and the disks and NIC are firmware protocols.
- `MachineConfig::poll(|console, idle| ..)` is called every `EVENT_INTERVAL` instructions (on the realtime clock with each device tick, every 20 us or so) and, with `idle = true`, whenever the guest is halted with nothing scheduled. A single-threaded host uses it to move console bytes and to wait.
- The RTC starts at `unix_time` (the app reads the firmware clock); there is no `SystemTime`. `ClockMode::Realtime` is ignored, the clock stays virtual.
- `HashMap` and `HashSet` in the CPU became `BTreeMap` and `BTreeSet` (the JIT's block map, `jit/native.rs`, is not built freestanding and keeps `HashMap`).

## Application

Reads `\uemulator.cfg` from the filesystem it was loaded from, then the load options. Both use whitespace-separated words, and everything after `--` is appended to the kernel command line. Lines starting with `#` are comments. The keys (`src/config.rs`):

- `kernel=\vmlinuz` (`none` boots the disks, with `firmware=uefi`), `initrd=\initramfs` (or `none`), `mem=1024` (MiB).
- `firmware=none|uefi`: straight into the kernel (the default), or through the embedded x86 UEFI firmware (`crates/uemulator-firmware`, built by `build.rs` from the same `embed.rs` the CLI uses), which boots an EFI-stub kernel or whatever is installed on the disks.
- `disk=\path` (a raw or `.udisk` image on the boot filesystem; not an overlay) or `disk=blockio:N` (the N-th whole disk the firmware sees, as the app lists them at start; never the one holding the app's own filesystem). Repeat for more disks. A `blockio` disk is opened exclusively, which disconnects the firmware's partition and filesystem drivers from it (`src/storage.rs`, `src/blocks.rs` for the byte-to-block layer).
- `passthrough=SSSS:BB:DD.F`: a physical PCI function handed to the guest whole, through the IOMMU the ACPI tables put it behind: an SMMUv3 (IORT) on arm64, an Intel VT-d unit (DMAR) or an AMD IOMMU (IVRS) on x86 (`src/passthrough.rs`, `src/smmu.rs`, `src/vtd.rs`, `src/amdvi.rs`; `36-arm64-metal.md` M3, M4 and "Passthrough on x86 hosts"). The guest sees it at the same bus:device.function, behind emulated copies of the host's root port and switch ports (`src/pci_path.rs`; "PCIe topology" there). Repeat for more devices.
- `net=snp:N`: the guest's virtio-net bridged to the N-th firmware NIC, opened exclusively (the firmware's own network stack lets go) and with the NIC's own MAC, so no promiscuous mode (`src/net.rs`).
- `display=on`: the guest's screen drawn to the firmware's GOP, sized to its mode, and the firmware keyboard typed into the guest's virtio keyboard (`src/screen.rs`, `src/keymap.rs`) instead of its console.
- `cpus=N`: N vCPUs, each on another processor (below); `heap=256` (MiB) sizes the heap they allocate from.
- `accel=auto|hv|emu`, `jit=auto|off`, `verify=on|off` (the JIT in lockstep with the interpreter).
- `jit_cache_size=MIB` (0, the default, keeps none) and `jit_cache=\path` (`\uemulator-jit.cache` by default): the persistent JIT cache (`40-jit-persistence.md`) in a file on the boot filesystem. The file is read once before the machine is made and written once after it ends, on this processor (`src/jit_cache.rs`; the library saves into a `MemoryJitCacheStore`, since its own save runs on whichever processor ends the run, which may not call the firmware), and only when the run changed it. A missing file is a cold start, a damaged one or one from another build is ignored, and a volume that refuses the write (read-only media, a full ESP) prints a line and boots on. The app prints the cache's counters when the guest ends. Off by default, unlike the CLI's machines: an ESP is often a few hundred MiB and an Alpine boot writes about 55. With `jit=off` nothing is read or written. Checked on aarch64 under `qemu-system-aarch64 -accel hvf`, booting the web demo's Alpine from a FAT32 image (`hdiutil create -layout NONE -fs "MS-DOS FAT32"`) attached as the ESP: the first boot compiled 53,387 blocks and wrote 54 MB, the second loaded 53,364 and took 50,780 hits (9,729 compiled: KASLR, `40-jit-persistence.md`), and with the image read-only the boot was as warm and ended with `the JIT cache was not saved ... IO error`. Not through `hack/uefi/boot.sh`: QEMU's `fat:rw:` directory drive (vvfat) mangles a large file rewritten in place (the second boot found it unusable and booted cold, and QEMU then failed an assertion in `vvfat.c`). The x86_64 build is only compiled and linted.

Console output goes to the firmware text console, which QEMU `-nographic` attaches to the serial port, and input comes from the firmware text input. The emulator path uses the library's default virtio console and restarts the guest in place on a reset; guest power-off (`hlt` with interrupts off) shuts the machine down. The hardware-virtualization path keeps the serial console (it forwards only port I/O to `Platform`) and has no in-process reboot: a guest reset or power-off shuts the machine down; it has no disks, network, screen or firmware, so asking for any of them picks the emulator.

### SMP

With `cpus=` above 1 each vCPU runs on another processor of the machine, and this one runs the devices and every firmware call (`src/mp.rs`):

- Through the firmware's `EFI_MP_SERVICES_PROTOCOL` where it has one: one non-blocking `StartupThisAP` per vCPU thread, on a 4 MiB stack of the app's (the firmware gives an AP a small one).
- On arm64 without it (Ubuntu's EDK2 for QEMU has none), through PSCI `CPU_ON` (`src/psci.rs`): the cores and the conduit come from the ACPI MADT and FADT (`src/acpi.rs`); a core starts with its MMU off in a trampoline that loads this processor's translation and system registers (EL1 or EL2), then serves a mailbox for good, so a reboot reuses it. The cores are turned off (`CPU_OFF`) before the app returns.
- Neither MP services nor processors started from them may call the firmware, so the global allocator is the app's (`src/heap.rs`): `talc` over memory taken from the firmware at start, which any processor may allocate from; the boot processor still takes large blocks (guest RAM) straight from `AllocatePages`. Device work stays on the boot processor through `deferred_device_kicks`. The host clock is the architectural counter (arm64) or the TSC calibrated against `Stall` (x86).
- Without either, the vCPUs take turns on this processor.

`hack/uefi/boot.sh [x86_64|aarch64] [-- kernel words]` builds, assembles an ESP directory (`EFI/BOOT/BOOT*.EFI`, `vmlinuz`, `initramfs`, `uemulator.cfg`), and starts QEMU with KVM or HVF when the host architecture matches the target, TCG otherwise. See the script header for its environment variables: `UEFI_CONFIG` adds `uemulator.cfg` words, `QEMU_DISKS` attaches raw images as more virtio disks after the ESP (copy-on-write), `QEMU_CPUS` gives the QEMU VM more processors, `UEFI_OUT` keeps two runs apart.

## Hardware virtualization

On x86_64 the application can run the guest on the CPU itself instead of emulating it (`accel=auto|hv|emu`, `auto` by default: hardware when the CPU offers it). It is a minimal hypervisor, and the nested page tables (Intel EPT, AMD NPT) are the hardware MMU: the CPU walks the guest's own page tables and the nested table maps guest physical memory onto one contiguous host allocation with 2 MiB pages. There is no soft TLB, no translation and no interpreter on this path.

Layout, in `crates/uemulator-uefi/src/hv/`:

- `mod.rs`: guest RAM, the nested table, the TSC clock, and the event loop shared by both vendors. Per iteration it ticks the devices, injects a pending PIC interrupt (or asks for an interrupt-window exit), enters the guest, and handles the exit.
- `svm.rs` (AMD, VMCB, MSR and I/O permission maps, `VMLOAD`/`VMSAVE` for the syscall MSRs) and `vmx.rs` (Intel, VMCS, unrestricted guest, MSR bitmap, MSR load/store lists for the syscall MSRs). Both are behind the `Vcpu` trait.
- `arch.rs`: the two world-switch stubs in `global_asm!` (Windows x64 calling convention), CPU register helpers, and the FXSAVE save and restore around exits, because firmware code that runs between exits clobbers XMM.
- `cpuid.rs`, `msr.rs`: what the guest sees. The host identity with no APIC, MTRR, XSAVE, machine check or virtualization bits, as none of those are emulated; the invariant-TSC bit is set. Unknown MSRs raise `#GP`.

Devices are the library's `Platform` (UART, PIC, PIT, CMOS, reset ports). Port I/O exits go to it; its interrupts are injected as external interrupts. Time is the host TSC, calibrated once against the firmware's `Stall`; the guest is told its TSC frequency with `tsc_early_khz=` and `tsc=reliable`, because calibrating against the emulated PIT does not work when every port read is a VM exit.

Physical interrupts are intercepted so the firmware keeps working: on that exit the host briefly enables interrupts and the firmware's handler runs. The firmware's tick is set to 1 ms through the timer architectural protocol, which bounds how late the guest's timer interrupts can be. A halted guest waits in the host until a device interrupt is pending.

### Status

- AMD SVM with NPT: boots Alpine to userspace under `qemu-system-x86_64 -accel tcg -cpu max,svm=on` (`UEFI_ACCEL=hv hack/uefi/boot.sh x86_64`), about 13 s wall clock including firmware, against more than 8 minutes to reach the banner with the emulator inside the same TCG. That comparison measures nothing about the MMU, since TCG emulates the nested walk too.
- Intel VMX with EPT: written to the SDM and reviewed, but never run: this was developed on an arm64 host, where QEMU cannot provide VMX. Treat it as untested until it has booted on real hardware or under KVM with nested virtualization (`QEMU_ACCEL=kvm hack/uefi/boot.sh x86_64`, `-cpu host`).
- No speed measurement exists yet. Expect near-native execution once it runs on real VMX/SVM hardware, with exit cost (about 1-2 us each, dominated by port I/O to the UART) as the main overhead; the emulator path is the fallback and the reference.

### Not supported

- String port I/O (`INS`/`OUTS`), MMIO and the virtio devices (a guest access outside RAM ends the run with a message), APIC and SMP, XSAVE and AVX in the guest, TSC offsetting, and running under a hypervisor that does not expose SVM/VMX. Disks, network, a screen and `firmware=uefi` need the emulator path.
- A host with `ExitBootServices` already called: the app keeps boot services, so the firmware keeps handling its own interrupts.
