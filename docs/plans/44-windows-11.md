# Windows 11 on the modern base: NVMe, SATA, e1000e and a bootable install disc

**Status:** in progress (W1 and W2 done; W3 AHCI next).

Goal: `quick create win11 --base modern --cdrom Win11.iso` boots the Windows 11 installer through the UEFI firmware with Secure Boot and the TPM, setup lists an NVMe disk at its disk selection, installs to it, and the installed system boots from it and gets an address over the NAT. This is M8 of `41-windows-xp.md`: the modern base's disks are NVMe, its install disc is a SATA DVD drive on an AHCI controller, and its NIC is an e1000e.

## Shape

- **NVMe** (`dev/nvme.rs`): one controller per disk, each a PCI function (class 01h/08h/02h) in the slot after the virtio functions, with the BAR, interrupt line and `_PRT`/IVRS entry that slot's position gives (so the numbering stays the one `pci::virtio_slot` defines). NVMe 1.4 as Windows' `stornvme` and Linux's `nvme` drive it: one namespace, 512-byte LBAs, the admin queue plus up to `MAX_IO_QUEUES` I/O queue pairs, PRPs (no SGLs), MSI-X with INTx for the firmware. Admin: Identify (controller, namespace, active namespace list, namespace descriptors), Create/Delete I/O SQ/CQ, Get/Set Features (number of queues, arbitration, power management, temperature threshold, volatile write cache, interrupt coalescing and vector configuration, async event configuration), Get Log Page (error, SMART/health, firmware slot), Asynchronous Event Request (held, never completed), Abort (nothing to abort: commands complete at the doorbell). I/O: Read, Write, Flush, Write Zeroes, Dataset Management (deallocate is accepted and ignored). Commands run when their submission doorbell is written, as virtio-blk's run at the kick. Controller reset (CC.EN 1 to 0) drops every queue; shutdown notification sets CSTS.SHST to complete.
- **MSI-X** (`dev/msix.rs`): the table, the pending bits and the function mask, shared by virtio, NVMe and e1000e. virtio keeps its field names so its snapshot tags do not change.
- **SATA** (`dev/ahci.rs`): an AHCI 1.3 controller (class 01h/06h/01h, Windows' inbox `storahci`, Linux's `ahci`) with six ports, each an ATA disk or an ATAPI drive, the command list, FIS receive area and PRDT walked when the port's command issue bit is set, MSI with INTx for the firmware. The ATA and ATAPI command sets are the IDE controller's (`dev/ide.rs`), shared rather than written twice. `--disk-bus sata` puts the disks on it; CD-ROMs go on it whenever the disks are on NVMe or SATA, since NVMe has no optical drives, which is how the install disc reaches Windows once setup's own kernel runs. The UEFI firmware gets an AHCI driver (polled, one command slot) with BlockIO on disks and the drive, and publishes the drive's El Torito EFI image (`eltorito.rs`) as a bootable volume, so `\EFI\BOOT\BOOTX64.EFI` on the disc runs, signed by Microsoft and checked against the db the firmware enrolled.
- **NVMe in the firmware** (`uemulator-firmware/src/nvme.rs`): admin queue, one I/O queue pair, polled; BlockIO and DiskIO on each namespace through `disks.rs`, so an installed Windows (its ESP on the NVMe disk) boots, and `BootOrder` entries naming an NVMe device path resolve.
- **e1000e** (`dev/e1000e.rs`): Intel 82574L (8086:10D3), which Windows 11 binds with its inbox driver and Linux with `e1000e`: legacy and extended receive descriptors, legacy and extended transmit descriptors with TSO and checksum offload left unadvertised, the EEPROM (EERD) with the MAC and checksum, the PHY behind MDIC answering link up at 1 Gb/s, interrupt cause/mask/throttling, MSI-X with its five vectors. The host side is the same NIC link as virtio-net (`NetLink`), so NAT and the UDP links work unchanged.
- **The base**: `modern` sets `--disk-bus nvme --network e1000e` (both new values; its CD-ROMs are SATA), keeping `--cpus` at 2 at least (Windows 11 refuses a single core) and memory at 4096 MiB at least.

## Milestones

| # | what | exit check |
|---|---|---|
| W1 | NVMe controller and MSI-X module, `--disk-bus nvme` (done) | Linux's `nvme` driver binds, writes the disk and reads it back after a reboot |
| W2 | NVMe in the UEFI firmware (done) | a Linux installed on an NVMe disk boots through the firmware |
| W3 | AHCI controller, `--disk-bus sata`, CD-ROMs on SATA beside NVMe | Linux's `ahci` binds a SATA disk and the DVD drive and mounts the ISO |
| W3b | AHCI in the UEFI firmware, CD boot | a Linux install ISO on the SATA drive boots through the firmware, and a Linux on a SATA disk boots |
| W4 | e1000e, `--network e1000e` | Linux's `e1000e` gets a DHCP address over the NAT and fetches a page |
| W5 | the modern base gets NVMe and e1000e, two vCPUs and 4 GiB | `quick create --base modern --cdrom ISO` makes such a machine |
| W6 | Windows 11 from its ISO | setup lists the NVMe disk, installs, and the installed system reaches the desktop and the network |

## Findings

## As built

W1: `MachineConfig::disk_bus(DiskBus::Nvme)` (the library's `DiskBus` replaced `ide(bool)`) and `--disk-bus nvme` give each disk an NVMe controller (1b36:0010, QEMU's ID; class 010802) in the position after the virtio functions, so its slot, 32 KiB-aligned BAR (16 KiB, 64-bit) and legacy line are the ones a virtio function there would have, and passthrough moves it like one. The controller is `dev/nvme.rs` with `nvme/identify.rs` (the Identify and log page structures) and `nvme/function.rs` (config space with MSI-X and PCI Express capabilities), 16 unit tests in `nvme/tests.rs` driving it as a driver would. The Alpine installer's kernel (7.3, from its modloop) binds it with two I/O queues on two vCPUs, all three on MSI-X, sees the 2 GiB namespace, and a direct write is read back after a reboot. CD-ROMs on an NVMe machine reach only the BIOS until W3 puts them on AHCI.

W2: the firmware's `nvme.rs` finds controllers by class code, disables, sets up a 16-entry admin queue, enables, reads Identify (MDTS, namespace 1's size and block size: anything but 512-byte blocks is skipped) and creates one I/O queue pair without interrupts; every transfer goes through a 64 KiB bounce buffer because BlockIO callers' buffers have no alignment and PRP entries after the first must be page aligned. `disks.rs` now holds its drivers behind a `Drive` trait, publishes NVMe namespaces under `PciRoot/Pci/NVMe(nsid,eui)` and orders all disks by slot. Exit boot services disables each controller. Alpine's `setup-disk -m sys /dev/nvme0n1`, run in the installer booted through the firmware, installs grub to the NVMe ESP; the firmware then boots it (entry "UEFI NVMe disk 4, partition 1") to a root on `nvme0n1p3`. The controller reports no EUI-64 (one starts with an IEEE OUI); the NGUID identifies the namespace. The unattended answer files still name `/dev/vda` (W5).
