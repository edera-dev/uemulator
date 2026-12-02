# x86_64 on bare-metal arm64: the UEFI app as a machine

**Status:** M0 to M4 implemented and run under QEMU (`virt`, TCG on an x86 host); passthrough also on x86 hosts through Intel VT-d and AMD-Vi (run under QEMU `q35`), with the host's PCIe topology mirrored in the guest; M5 and M6 proposed. It extends `12-uefi.md`, which documents the configuration keys. See "Where it stands" at the end.

An arm64 server or board boots its own UEFI firmware, which starts `uemulator-uefi` from the ESP. The app runs an unmodified x86_64 OS on the emulator with the JIT on every core, from a real disk, on the real network, drawn on the real screen. Selected physical PCIe devices are handed to the guest whole, so the x86 guest drives a real NVMe drive or NIC with its own x86 driver. No host OS sits underneath.

Today (`12-uefi.md`) the aarch64 build boots Alpine's netboot kernel to its initramfs: interpreter only, one vCPU, console only, kernel and initramfs read from the ESP.

## What is possible, and what is not

Plainly:

- **Possible, mostly plumbing:** the JIT under UEFI, disks, network, the screen, keyboard and SMP across physical cores. The library already has the pieces (`BlockBackend`, `NetHandle`, `DisplayHandle`, `thread_spawner`, `host_clock`); the app has to connect them to firmware protocols.
- **Possible but hard: PCIe passthrough**, under conditions the hardware has to meet (below). An emulator is in the path of every guest MMIO access anyway, so trapping BAR access costs nothing extra: it is the DMA and interrupts that need real hardware support.
- **Not possible, or not worth it:**
  - **Native speed.** Every x86 instruction is still translated. The guest runs at the JIT's speed on each core (`20-jit-perf.md`), with no x86 hardware virtualization below it. A passed-through NVMe drive is fast because the drive does the work, not the CPU.
  - **Passthrough without an SMMU.** The guest programs device DMA with guest-physical addresses. Guest RAM is one host allocation at some host-physical base, never at zero (arm64 RAM starts at 0x4000_0000 on QEMU `virt`, 0x8000_0000 or higher on most servers, and the x86 guest needs RAM below 1 MiB). Without an SMMU to add the offset, the device writes into whatever host memory is at the guest's address: firmware, the emulator, the JIT cache. Refused, not worked around.
  - **Hosts whose PCIe DMA is not I/O coherent.** x86 drivers never clean or invalidate caches around DMA, because x86 does not need it. On an arm64 host without coherent PCIe (Raspberry Pi 4 and 5, many SoCs) the device and the CPU see different data and the corruption is silent. Only SBSA-class coherent hosts qualify (Ampere, Graviton-class, NVIDIA Grace, QEMU `virt`), and the app checks the IORT's coherent-access flag before it hands a device over.
  - **Apple Silicon.** No UEFI firmware runs there except Asahi's U-Boot, and its IOMMU is Apple's DART, not an SMMU, so passthrough would need a second IOMMU driver (even the Mac Pro's slots sit behind DART). The non-passthrough milestones would run; passthrough would not.
  - **x86 option ROMs from real cards.** A GPU's legacy BIOS ROM (VGA int 10h) is out: `17-bios.md` has no option-ROM loader. A card with an x64 EFI GOP ROM could in principle be run by the emulated UEFI firmware, which would need an option-ROM loader. Not planned.
  - **GPU passthrough for real use.** It can enumerate, and a guest driver could light a screen. Every register access is a trip through the emulator's MMIO dispatch, write-combined BAR writes become individual device stores, and the driver's CPU work runs translated. Expect a working framebuffer at best, not acceleration.
  - **Port I/O BARs.** Many arm64 hosts have no PCIe I/O space at all. Devices that need an I/O BAR (old NICs, legacy-mode SATA controllers) are refused.
  - **SR-IOV, ATS, PRI, peer-to-peer DMA, resizable BAR.** Hidden from the guest's view of the capability list; out of scope.
  - **Legacy INTx.** Routing a physical INTx needs the GIC, which the firmware owns while boot services run. Devices must support MSI or MSI-X.

## Milestones

Each one is usable on its own. M0 to M2 need no new hardware assumptions; M3 to M5 are passthrough.

### M0: the JIT under UEFI

The aarch64 backend already runs on Linux and macOS; it needs executable memory and a cache flush.

- `ExecMem` gets a `uefi` implementation in `sys.rs`: pages from `AllocatePages(EfiLoaderCode)`. With firmware memory protection (`PcdDxeNxMemoryProtectionPolicy`, `EFI_MEMORY_ATTRIBUTE_PROTOCOL`), loader code may be mapped read-only and executable, so `set_write_protect` toggles `EFI_MEMORY_RO` through that protocol, as `MAP_JIT` does on macOS. With no attribute protocol the pages are taken as RWX and a probe (`sys.rs`'s existing `PROBE_MAPPING_SIZE` check) decides.
- `flush`: `dc cvau` per line, `dsb ish`, `ic ivau` per line, `dsb ish`, `isb`, with line sizes from `CTR_EL0`. There is no `__clear_cache` without a libc.
- The `jit` feature stops implying `libc`/`windows-sys` on UEFI (`dep:` only on hosted targets).
- Check: `--verify`-style lockstep run in the app (`verify=1` in `uemulator.cfg`), then Alpine to its prompt, timed against the interpreter's 39 s.

### M1: disks, network, screen, keyboard

- **Disk:** a `BlockBackend` over `EFI_BLOCK_IO_PROTOCOL` (whole disk or one partition, chosen by device path or GPT partition GUID in `uemulator.cfg`), and one over a file on any `SIMPLE_FILE_SYSTEM` for `.udisk` and raw images. Each becomes a virtio-blk disk.
- **Network:** a `NetHandle` over `EFI_SIMPLE_NETWORK_PROTOCOL`: the guest gets its own MAC on the physical wire (receive filters set to promiscuous or the guest's unicast plus broadcast and multicast), polled from the vCPU's poll hook.
- **Screen:** `DisplayHandle` frames blitted to `EFI_GRAPHICS_OUTPUT_PROTOCOL` (`Blt` or a direct write to its framebuffer); keyboard and pointer from `SIMPLE_TEXT_INPUT_EX` and `SIMPLE_POINTER`/`ABSOLUTE_POINTER` into the virtio input devices.
- **Boot:** `--firmware uefi` through the embedded firmware, so the guest boots an installed distro off the disk with its own boot loader. The CLI's `build.rs` already builds the firmware image; the UEFI app would embed it the same way.
- Check: a Debian disk installed by `quick bootstrap` on a workstation, written to a real disk (or a QEMU drive), boots to login on the box.

### M2: SMP on physical cores

- `thread_spawner` over `EFI_MP_SERVICES_PROTOCOL` (EDK2 on arm64: `ArmPsciMpServicesDxe`): one AP per vCPU, started with `StartupThisAP` in non-blocking mode. AP code must not call boot services, so the device thread stays on the BSP, which also runs the firmware polls.
- `sync.rs` freestanding `Condvar` becomes a real one: a sequence counter, `wfe` to wait, `sev` to notify. Today it does nothing because UEFI has one thread.
- `host_clock` from `CNTVCT_EL0`/`CNTFRQ_EL0`, which every core shares.
- Check: the threaded tests in `machine/tests.rs` are the memory-ordering oracle (`22-smp-threads.md`); this is where real arm64 hardware with many cores runs them as a guest-level stress, and a 4-vCPU Linux build in the guest.

### M3: passthrough, config space and BARs

Built as planned, with these differences. The library's type is `PassthroughDevice` (`dev/passthrough.rs`, `MachineConfig::pci_passthrough`), and it also has `set_msix_enabled`, `take_interrupts`, `guest_ram` (where RAM is, before every boot: a reboot moves it) and `reset` (stop DMA before RAM goes away). The app reaches config space through the segment's ECAM from the ACPI MCFG and the BARs at the addresses the firmware gave them, never through `EFI_PCI_IO_PROTOCOL`, because the library calls in from vCPU threads on processors that may not call the firmware. The firmware's PCI I/O is used once, for `GetLocation` and `DisconnectController`.

- **Choosing devices:** `passthrough=0000:00:03.0` in `uemulator.cfg`; the app disconnects the firmware's drivers from it before it lists the firmware disks, so a passed-through NVMe drive is not also a `blockio:` disk. Not yet refused: the device holding the app's own filesystem.
- **Config space:** the guest sees the device's IDs, class and subsystem. BARs are virtual registers placed in the PCI window above the virtio BARs (`BarPlacer`), sized from the host's (I/O BARs are not offered). The command register reaches the device with memory and bus mastering as the guest sets them, INTx always disabled. The capability list keeps power management, PCI Express and MSI-X, read through and never written; MSI, vendor capabilities and the expansion ROM are hidden. Only endpoints are accepted (functions of a multi-function device each on their own; the header's multi-function bit is the guest slot's).
- **BAR access:** `Devices::mmio_read`/`mmio_write` try the passthrough functions before the virtio ones. The app stores with the guest's width after `dsb st`.

### M4: DMA through the SMMU, interrupts through a doorbell page

- **SMMUv3** (`smmu.rs`): stage 1, not stage 2, because QEMU's SMMUv3 defaults to stage 1 only and every SMMUv3 has it. The app finds the SMMU and the device's stream ID in the IORT (root complex mapping, `acpi.rs`) and refuses a device the IORT puts behind no SMMU or whose root complex is not coherent. It takes the SMMU over: a linear stream table (at most 2^16 streams) in which every other stream bypasses, so the firmware's own devices keep working, and a command queue. The passed-through streams translate through one context descriptor with 4 KiB pages mapping device address = guest-physical onto guest RAM, plus each device's doorbell page at 2^46 and up. The tables are rebuilt whenever `guest_ram` reports RAM, and the streams abort between a reset and the next mapping.
- **Interrupts:** every vector of the device's real MSI-X table targets its slot of the doorbell page (data 1, unmasked), so an interrupt is a 4-byte DMA write. The device thread's poll swaps the slots and the library turns each into the message the guest put in its own virtual table, or a pending bit while the guest masks it. The latency is that of the device tick.
- **Code the device overwrote:** the emulator does not see the device's DMA. When an interrupt comes, every page with translated code counts as rewritten (`GuestMem::assume_code_pages_written`), so the JIT drops them all. That is correct and coarse: under heavy I/O it costs retranslation, which an SMMU with dirty-bit tracking (HTTU) could narrow to the pages actually written.
- **Not done:** plain MSI (a device without MSI-X gets no interrupts), the emulated AMD IOMMU together with passthrough (refused), several devices behind different SMMUs is untested, and a firmware that does not map the SMMU's registers (QEMU's does) would fault on the first access.

### Passthrough on x86 hosts: Intel VT-d

The same design with VT-d in the SMMU's place, so the theory can be tried on an x86 machine (and on QEMU `q35` with `-device intel-iommu`): `passthrough=` works in the x86_64 build of the app too.

- The DMAR (`acpi::vtd_unit`) gives the VT-d unit for the device: the DRHD whose device scope names it as an endpoint on its bus, else the segment's `INCLUDE_PCI_ALL` one. Without a DMAR the IVRS is tried (AMD-Vi, below); with neither, passthrough is refused.
- `vtd.rs`, legacy mode: a root table and a context table for each of the 256 buses, every entry pass-through (ECAP.PT, required) so the firmware's own devices keep working; the passed-through device's entry translates through second-level tables (`io_tables::Format::VtdSecondLevel`, 3 or 4 levels by CAP.SAGAW; QEMU's default is 39-bit, 3 levels). Context entries are rewritten not-present first and invalidated (global context cache and IOTLB, through the registers); tables are flushed with `clflush` when ECAP.C says the walks do not snoop.
- The doorbells go at the top of the unit's device address width, so they stay inside a 39-bit space and outside 0xFEEx_xxxx, which VT-d treats as interrupts rather than writes.
- The page table walker and the doorbell layout are shared with the SMMU path (`io_tables.rs`, `passthrough.rs`); only the unit and the route differ.

### Passthrough on x86 hosts: AMD-Vi

- The IVRS (`acpi::amdvi_route`) gives the IOMMU and the device ID for the requester: the IVHD (types 10h, 11h and 40h) whose device entries cover it (select, range, ALL, and the alias forms, which name another device ID, as for devices behind a PCIe-to-PCI bridge), with the IVHD's coherent flag.
- `amdvi.rs`: a 2 MiB device table (all 64K IDs) left zeroed, and an entry with V clear lets a device through untranslated, so the firmware's devices keep working with nothing written for them; a 256-entry command buffer. The passed-through device's entry translates through 4-level AMD page tables (`io_tables::Format::AmdVi`, 48-bit device addresses, which every AMD IOMMU has); IV stays clear, so its interrupts are not remapped, which the doorbells (plain writes) do not need. An entry changes by its first quadword only (one store), then `INVALIDATE_DEVTAB_ENTRY`, `INVALIDATE_IOMMU_PAGES` for the domain and a `COMPLETION_WAIT` that stores to memory, polled.
- The doorbells sit at the top of the 48-bit space, again outside 0xFEEx_xxxx.

### PCIe topology: the guest sees the host's tree

The guest finds a passed-through device at the same bus, device and function as the host, behind emulated copies of the bridges above it, so `lspci -t`, a driver's quirk keyed by address, or a udev rule behave as on the host.

- The app finds the path from config reads alone (`pci_path.rs`): the bridge whose secondary bus is the device's, then the one above that, up to a root bus, each with its kind from the PCI Express capability (root port, switch upstream or downstream port; no capability is a conventional PCI-to-PCI bridge) and its link capabilities and status. `PassthroughDevice::location` hands it to the library; an embedder that returns `None` (the default) gets the old placement, bus 0 after the virtio functions.
- The library lays it out (`dev/pci_topology.rs`). Bridges keep their bus numbers (primary, secondary, subordinate) and, below the top, their device and function; the top of each path goes on bus 0 at the host's device and function even when the host's root bus is another one (a second root complex), and moves to a free slot only when it would land on one the emulated chipset owns (00:00, 00:14, 00:18: Intel's xHCI at 00:14.0 is the common case). A slot whose function 0 is not mirrored gets a stand-in function 0 (a host bridge on bus 0, as AMD's "dummy host bridge" in front of its root ports), or Linux never scans the slot's other functions. Paths that do not chain (a device not on its bridge's secondary bus, a bus outside the parent's range) or that collide with one placed before (two segments both using bus 3) fall back to the old placement rather than failing.
- Emulated bridges: Red Hat's QEMU IDs (1b36:000c for PCIe ports, 1b36:0001 for a PCI bridge), class 0604, a PCI Express capability of the host bridge's kind with its speed, width and port number but no ASPM, slot, hotplug or bandwidth notification. Bus numbers are read-only; the I/O and prefetchable windows read zero and ignore writes, which is how a bridge says it has none, and the memory window covers exactly the BARs below it: BARs are placed depth first, each bridge's subtree starting and ending on 1 MiB, so Linux finds a consistent assignment and keeps it. Routing never follows these registers: every function is decoded by its own (bus, devfn) and BARs, so a guest that rewrites a window or renumbers buses only confuses itself.
- The virtio functions keep bus 0 and step around the slots the mirrored paths take (`pci::virtio_slot(index, taken)`, which the DSDT's `_PRT` follows through `AcpiConfig::pci_taken_slots`). The ECAM window now covers all 256 buses (256 MiB at 0xE000_0000), and MCFG, the root bridge's `_CRS` and the e820 reservation say so, on every machine: a guest whose root bus range ended at 0 would renumber the mirrored buses.
- **Not done:** I/O BARs and windows (none behind the bridges), 64-bit prefetchable windows (every BAR is still placed below 4 GiB, so a GPU's large BAR does not fit), ACS and AER (the bridges have no extended capabilities), and the host's segment number: everything is segment 0 in the guest.

### M5: real devices

- NVMe first: queues in RAM, doorbells in BAR 0, MSI-X, and every OS has an inbox driver. QEMU `-M virt,iommu=smmuv3 -device nvme` is the development target; a physical NVMe drive on an Ampere box is the real check.
- Then a NIC (QEMU's `igb`, then a real Intel or Mellanox one), then a GPU for its framebuffer only.
- Windows is a stretch goal here: it needs virtio drivers for the emulated devices (no NVMe or AHCI is emulated), or a passed-through NVMe drive, which Windows' inbox driver handles.

### M6 (wild): no firmware underneath

After `ExitBootServices` the app owns the machine: its own GICv3 and ITS (so MSIs become LPIs and the mailbox polling goes away), PSCI `CPU_ON` for the cores, the PL011 or the SPCR UART for its console, and its own NVMe/virtio drivers for whatever stays on the host side. That makes it a small arm64 kernel whose only workload is the emulator. Not planned until M5 shows it is worth it.

## Testing

- Unit tests, hosted: config-space virtualization and capability rebuilding against a fake `HostPciFunction`; MSI-X table and PBA emulation; the mailbox decode and injection; the SMMU stream table and stage-2 builder writing into a buffer and checked against the SMMUv3 spec's layouts; the UEFI `BlockBackend` and `NetHandle` adapters over fakes, in `crates/uemulator-uefi` like `hv/fake.rs`.
- The JIT corpus already runs on aarch64 Linux; M0 adds nothing to it but runs `verify` inside the app.
- Manual, in QEMU: `hack/uefi/boot.sh aarch64` grows `UEFI_DISK`, `UEFI_NET` and `UEFI_PASSTHROUGH` (adds `-M virt,iommu=smmuv3` and `-device nvme`, `-device igb`). Under HVF on an Apple Silicon Mac it runs at host speed.
- On hardware: an Ampere Altra box with an NVMe drive and an Intel NIC in slots, booting the same ESP.

## Open questions

- Whether `EFI_MP_SERVICES_PROTOCOL` is present on the firmware of the boxes that matter. If not, PSCI `CPU_ON` from the app is the fallback, which is M6 work done early.
- Whether any real firmware leaves the SMMU enabled in a state that resists being reprogrammed (some put it in bypass with a locked `SMMU_CR0`). Found out on hardware.

## Where it stands

Run under `qemu-system-aarch64 -M virt -cpu max -accel tcg` on an x86_64 host with Ubuntu's EDK2 (`hack/uefi/boot.sh aarch64`): an emulated arm64 running the emulator, so the times are slow and only comparable with each other.

- **M0, done.** The JIT runs from `EfiLoaderCode` pages the app hands over through `MachineConfig::code_memory`; arm64 cache maintenance is `dc cvau`/`ic ivau` by `CTR_EL0` line sizes in `sys.rs`. Alpine's netboot kernel reaches `Mounting boot media` in 72 s with the JIT; the interpreter had not after 32 minutes. Not run: `verify=on` in the app.
- **M1, done except image files.** Disks: the Alpine virt ISO as a second QEMU disk (`disk=blockio:1`), booted with `firmware=uefi kernel=none`: the embedded x86 firmware finds the ISO's EFI partition, GRUB loads Linux from it, and Alpine reaches `localhost login:` in 262 s, all through `BlockDisk` over `EFI_BLOCK_IO_PROTOCOL`. Network: QEMU's `virtio-net-pci` on user networking as `net=snp:0`; the x86 guest's `udhcpc` gets 10.0.2.15 from QEMU's DHCP server through the arm64 firmware's NIC, and a TCP connect to a closed port comes back refused. Screen: QEMU's `ramfb` as `display=on`; a QMP `screendump` shows the guest's virtio-gpu framebuffer console at the firmware's 800x600. Not run: `disk=\path` image files, and the keyboard on a screen (it needs a person at it). Found on the way: the boot manager's five-minute watchdog reset the machine under long boots (five resets before one boot fitted in; the app now disables it), and an exclusive open of a disk's device path disconnected the boot filesystem (now opened non-exclusively).
- **M2, done on PSCI.** Ubuntu's EDK2 has no MP services, so the arm64 path that starts cores with PSCI `CPU_ON` (`psci.rs`, from the MADT and FADT) is the one that ran: `cpus=2` on a three-core QEMU VM, and Linux says `smp: Brought up 1 node, 2 CPUs`, with the second x86 vCPU on an arm64 core this app started, then reaches `Mounting boot media`. Without a way to start cores the vCPUs time-share, which also ran (`cpus=2`, 81 s to the same point). No speed claim: under TCG the QEMU threads share the host's four cores, and with threads the guest clock is real time. The MP services path (`StartupThisAP`) is written but has not run anywhere. Everything that runs off the boot processor stays out of the firmware: the heap is `talc` over pages taken up front (`heap.rs`), and virtio doorbells leave their work to the device thread (`MachineConfig::deferred_device_kicks`).
- **M3 and M4, done.** Under `qemu-system-aarch64 -M virt,iommu=smmuv3` with QEMU's NVMe controller (`-device nvme`, a 64 MiB image with one MBR partition) as `passthrough=0000:00:03.0`, and Alpine's virt ISO kernel booted directly: the x86 guest enumerates `[1b36:0010] class 0x010802` at 00:03.0 with its BAR in the emulated PCI window, the `nvme` driver brings the controller up through its admin queue (Identify, Create CQ/SQ, `1/0/0 default/read/poll queues`), the partition scan reads `nvme0n1: p1`, and Alpine boots on to `localhost login:` (592 s under TCG with QEMU's tracing on, no SMMU fault in the trace): commands and data DMA'd through the SMMU to guest-physical addresses, completions announced by MSI-X writes into the doorbell page. The firmware's own devices kept working behind the same SMMU in bypass. Found on the way: a context descriptor must be 64-byte aligned (an STE drops the low six address bits; a plain `Box` is only 8-byte aligned, so the SMMU read its CD from the 64-byte boundary below it and reported `C_BAD_CD`), and config offset 0x28 was taken for a seventh BAR (a guest-triggerable panic, now a test).
- **Passthrough on x86, done.** Under `qemu-system-x86_64 -M q35 -device intel-iommu,intremap=off` with OVMF and the same NVMe controller and ISO: VT-d goes on with every other device passed through, the controller faults (blocked) until guest RAM is mapped, then the x86 guest probes it, brings it up, reads `nvme0n1: p1` and boots on to `localhost login:` (406 s under TCG, no translation fault once RAM was mapped). Found on the way, both in code that had never run in the x86 UEFI build: the x86 JIT chose its argument registers by `cfg(windows)`, but UEFI on x86-64 uses the Windows convention too, so generated code called the helpers with System V registers and the firmware took a #GP (`jit/x64.rs` `ARGS`); and the 16-byte compare-and-swap linked against a missing `__atomic_compare_exchange_16` with rustc 1.97, on Linux too (`cpu/atomic.rs` now issues `lock cmpxchg16b` itself).
- **AMD-Vi, done.** Under `qemu-system-x86_64 -M q35 -device amd-iommu,intremap=off` with OVMF and the NVMe at 00:05.0: the IOMMU goes on with an empty device table (the firmware's virtio disks keep working), the controller's entry translates, and the guest reads `nvme0n1: p1` and logs in (426 s under TCG). QEMU logs `Executing commands with command buffer disabled` twice while the app zeroes the head and tail registers before enabling the buffer: QEMU's complaint, not a fault.
- **PCIe topology, done under VT-d.** Under `q35` with `-device intel-iommu,intremap=off` and the NVMe behind `pcie-root-port` (00:05.0), `x3130-upstream` (01:00.0) and `xio3130-downstream` (02:00.0) as `passthrough=0000:03:00.0`: the app prints the path, and Linux enumerates the same tree (`PCIe Root Port`, `PCIe Switch Upstream Port`, `PCIe Switch Downstream Port`, then `[1b36:0010]` at 03:00.0), bus ranges 01-03, 02-03 and 03, one 1 MiB window holding the BAR at every level, the virtio disks moved to 00:01.0 and 00:02.0; `nvme0n1: p1` and the login prompt follow (435 s). Two fixes found on the way: QEMU's DMAR has no catch-all unit and names root ports as sub-hierarchy scopes, which `acpi::vtd_unit` now follows up the host path; and the app sets memory decoding and bus mastering on the path's bridges, which a firmware may clear when its driver lets go. The same topology under QEMU's AMD IOMMU does not work, through QEMU: its `amd-iommu` tags DMA from behind a bridge with the bus number the bus had when QEMU created the device (0, before the firmware numbered the buses), so the device's DMA goes out as 00:00.0, untranslated (`amdvi_translation_result devid: 00:00.0`), and the controller reads garbage commands. Real AMD hardware uses the requester ID on the wire.
- **Not run on real hardware.** Nothing here has booted on a physical arm64 machine yet; the EL2 half of the PSCI trampoline (what a server's firmware runs at) has only been read against the Arm ARM.

