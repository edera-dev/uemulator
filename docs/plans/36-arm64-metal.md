# x86_64 on bare-metal arm64: the UEFI app as a machine

**Status:** M0 to M2 implemented and run under QEMU (`virt`, TCG on an x86 host); M3 to M6 proposed. It extends `12-uefi.md`, which documents the configuration keys. See "Where it stands" at the end.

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

The library gets one new public type, a host-side PCI function, and the app implements it over `EFI_PCI_IO_PROTOCOL`:

```rust
pub trait HostPciFunction: Send {
    fn config_read(&mut self, offset: u16, size: u8) -> u32;
    fn config_write(&mut self, offset: u16, size: u8, value: u32);
    fn bars(&self) -> &[HostBar];          // sizes and flags, probed once
    fn bar_read(&mut self, bar: u8, offset: u64, size: u8) -> u64;
    fn bar_write(&mut self, bar: u8, offset: u64, size: u8, value: u64);
}
// MachineConfig::pci_passthrough(Box<dyn HostPciFunction>)
```

- **Choosing devices:** `passthrough=0000:01:00.0` in `uemulator.cfg`. The app `DisconnectController`s the firmware's drivers from it first; a device the firmware's console or boot disk needs is refused.
- **Config space, virtualized:** the guest sees the real vendor, device, class, revision and subsystem IDs. BARs are the library's own registers in its MMIO window (`dev/pci.rs`), sized from the host's. Command bits are passed through except INTx disable, which is forced on. The capability list is rebuilt: MSI and MSI-X virtualized (M4), PCIe kept read-only, power management kept, everything else hidden. Extended config space beyond 0x100 is hidden (`dev/pci.rs` has 256-byte functions).
- **BAR access:** `Devices::mmio_read`/`mmio_write` fall through to the passthrough functions after the emulated ones. The access is done with exactly the guest's width on a Device-nGnRE mapping (UEFI maps PCIe windows that way already). Before every BAR write the app issues `dsb st`, so descriptors the guest stored to RAM are visible to the device before the doorbell: x86 orders stores; arm64 does not order normal memory against device memory without it.
- JIT: BAR addresses are not RAM, so the JIT's MMIO slow path already reaches them; nothing new to compile.

### M4: DMA through the SMMU, interrupts through a mailbox

- **SMMUv3:** the app finds it in ACPI's IORT (or the device tree's `iommu-map`), checks the device's stream ID and the coherent-access flag, and programs a stream table entry with stage-2 translation: IOVA = guest-physical, output = host-physical of guest RAM, 2 MiB or 1 GiB blocks, RAM only (the guest's MMIO window and anything outside RAM fault). UEFI's identity map makes the RAM allocation's virtual address its physical one. The emulated AMD IOMMU (`16-iommu.md`) stays usable: with it on, the guest's own translation runs first in a shadow table merged into stage 2 (later; M4 ships without it).
- **No SMMU, or not coherent:** refused at start with the reason.
- **Interrupts, without owning the GIC:** the guest writes its x86 MSI (address 0xFEE0_0000 | destination, data = vector) into the virtual MSI-X table, which the app keeps. The real table gets a different address: an 8-byte slot in a host mailbox page, mapped through the SMMU like RAM, with the data = slot index. The device's interrupt is then a DMA write into RAM. The poll hook (and a dedicated scan on the device thread) reads the mailbox, clears the slot and injects the guest's own MSI through the LAPIC path (`Devices::route_*`). Masking, pending bits and the PBA are emulated. Latency is the poll interval, a few microseconds to a millisecond.
- Plain MSI (no MSI-X) is handled the same way with one slot.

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
- **Not run on real hardware.** Nothing here has booted on a physical arm64 machine yet; the EL2 half of the PSCI trampoline (what a server's firmware runs at) has only been read against the Arm ARM.

