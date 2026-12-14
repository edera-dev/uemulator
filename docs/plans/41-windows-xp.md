# Machine bases: legacy, modern, virtio (Windows XP and Windows 11)

**Status:** in progress (M1 done: CD-ROM and El Torito boot; M2 done: the i8042, the RTC's interrupts, VGA text mode on the terminal and the terminal's keys on the PS/2 keyboard; M3's PIO IDE done, its bus-master DMA not yet).

Goal: a machine can be built as one of three bases, each a coherent PC, with the disk, network, console and display backends also chosen one by one:

| base | what it is | firmware | disk | network | console and display | input |
|---|---|---|---|---|---|---|
| `legacy` | an XP-era PC: what Windows XP (and 2000, DOS, old Linux) ships drivers for | BIOS | PIIX IDE: ATA disk, ATAPI CD-ROM | RTL8139 | the 16550 and a VGA (text modes, mode 12h, Bochs VBE) | i8042 PS/2 keyboard and mouse |
| `modern` | a current PC a Windows 11 installer boots on without extra drivers | UEFI, Secure Boot and a TPM | AHCI (SATA disk and CD), NVMe | e1000e | the firmware's GOP framebuffer | i8042, later xHCI |
| `virtio` | today's machine: virtio everything, for Linux | UEFI | virtio-blk | virtio-net | virtio console and virtio-gpu | virtio keyboard and tablet |

`virtio` is the default and is exactly the machine as it was before bases existed, so no saved machine changes. The CLI takes `--base legacy|modern|virtio` on `quick create`/`edit`/`boot` and `advanced boot` and keeps it in `machine.toml`. A base only supplies defaults: `--disk-bus ide|ahci|nvme|virtio`, `--network MODEL`, `--console`, `--display` and `--acpi` still change one piece, so a legacy machine can keep a virtio NIC or a virtio machine can have an IDE disk. In the library a base is not a mode. Each device is its own builder option (`MachineConfig::cdrom`, a bus per disk, a NIC model, `i8042`, `vga`), and the CLI's base is the set of choices it makes.

Windows XP Professional SP3 (x86, the install ISO) is the target for `legacy`, and a Windows 11 install ISO is the target for `modern`. Everything Windows XP runs is 32-bit code, so it all runs on the interpreter (the JIT compiles only 64-bit code, `15-legacy-modes.md`), about 25 million instructions a second on an Apple Silicon host.

## Milestones

| # | what | exit check |
|---|---|---|
| M1 | A CD-ROM on the machine (`MachineConfig::cdrom`, `--cdrom ISO`) and El Torito no-emulation boot in the BIOS (`cpu/bios_cdrom.rs`): the boot record at sector 17, the validated catalog, the image at its load segment, offset 0, with DL = E0h; `int 13h` on E0h in 2048-byte sectors (41h, 42h, 48h, 4B00h/01h; CHS and writes fail). `advanced boot` without `--kernel` boots the disks or CD under `bios` or `uefi`; `--acpi=false` leaves the ACPI tables out | **done**: etfsboot loads SETUPLDR.BIN, "Setup is inspecting your computer's hardware configuration", every boot driver loads through `int 13h`, "Setup is starting Windows" and the XP kernel runs |
| M2 | i8042 (ports 60h/64h: self-test, command byte, IRQ 1 and 12, translation to scan code set 1, keyboard and aux port commands) fed by the `InputHandle` and terminal keys; VGA: B8000 as a text buffer, the register file (3C0-3CF, 3D4/5, 3DA), `int 10h` to it, changed rows mirrored to the serial log and drawn on the screen | NTDETECT finishes with ACPI off; the blue text-mode setup screen; the EULA takes F8 |
| M3 | PIIX3 IDE (8086:7010, compatibility mode: 1F0h/3F6h on IRQ 14, 170h/376h on IRQ 15, PIO, then bus-master DMA): ATA disk (IDENTIFY, READ/WRITE SECTORS and MULTIPLE, LBA28/48, SET FEATURES, FLUSH), ATAPI CD (PACKET: TEST UNIT READY, REQUEST SENSE, INQUIRY, READ CAPACITY, READ(10)/(12), READ TOC, MODE SENSE, GET CONFIGURATION); the disk bus per disk | the partition screen lists the disk; files copy |
| M4 | The reboot after text-mode setup: a guest reset under the BIOS restarts the machine (devices rebuilt, CD-ROMs and disks carried over) instead of ending the run; boot order CD then disk, which etfsboot itself turns into "boot the disk unless a key is pressed" | the second stage starts from the disk |
| M5 | Graphics for GUI setup: VGA planar mode 12h (640x480x16) for bootvid and `vga.sys`, `int 10h` from the HAL's V86 calls, Bochs VBE (vbemp-style linear framebuffer); PS/2 mouse from the tablet | GUI-mode setup completes, the XP desktop |
| M6 | RTL8139 | XP gets a DHCP address over the NAT |
| M7 | `--base` on the CLI and in `machine.toml`, the per-backend options, docs | `quick create xp --base legacy --cdrom XP.iso` installs XP |
| M8 | modern: AHCI, NVMe, e1000e, the i8042 on UEFI, a Windows 11 ISO through Secure Boot and the TPM | Windows 11 setup reaches its disk selection |

## Findings

- The i8042 (`dev/i8042.rs`, `MachineConfig::i8042`, `--i8042`) is in: with it and `--acpi=false`, NTDETECT finishes, the Standard PC HAL starts, and its stall calibration waits for the RTC's periodic interrupt (status A rate, status B PIE, IRQ 8, status C read to acknowledge), which the CMOS now raises along with the update-ended one. The kernel then stops with bugcheck 7Bh (INACCESSIBLE_BOOT_DEVICE, `c0000034` beside it): it cannot reach its boot device, the CD, without an IDE controller, which is M3. `--debug` now ends its dump with the top of the guest stack, which is where the bugcheck code showed up.
- The IDE controller (`dev/ide.rs`, `MachineConfig::ide`, `--disk-bus ide`) is in, PIO only: a PIIX3 function at 00:14.1 (where AMD's southbridges had their IDE), IDETIM's decode enable bits preset as a BIOS would, programming interface 0 so drivers do not look for bus mastering. The first disk is primary master, the first CD-ROM secondary master. With it the 7Bh is gone: the kernel loads its drivers from the CD and runs on (7.4e9 instructions in 300 s). It then stopped in setupdd.sys's fatal error loop (error 239Ch, right after failing to open the video device): setup needs a display.
- The VGA (`dev/vga.rs`, `MachineConfig::vga`, `--vga`) holds the registers (mode 3 at power-on, input status 1 toggling its retrace bits) and repaints changed rows of the text screen on the terminal every 50 ms of virtual time, colours by SGR and characters through code page 437. With a VGA the BIOS's `int 10h` writes into B8000h and the CRTC cursor (`cpu/bios_vga.rs`). With a VGA and an i8042 the terminal is the keyboard too: what is typed goes to the PS/2 keyboard as presses and releases (`dev/terminal_keyboard.rs`, a US layout, escape sequences through `bios_keys::KeyDecoder`), the UART takes no host input, and the BIOS's `int 09h` reads the i8042 into the `int 16h` queue. Setup's blue screen and its "Setup is loading files" line now show on the terminal, through "Setup is starting Windows".
- The VGA's graphics modes: A0000h-AFFFFh is the VGA's MMIO on a machine with one (`GuestRam::set_vga_window`; the soft TLB never caches it, the text window above stays RAM), four 64 KiB planes behind it with the latches, read modes 0 and 1, write modes 0 to 3, the logical functions, the bit mask, odd/even and chain 4 (`dev/vga/graphics.rs`). The planar 16-colour modes and mode 13h are drawn on the machine's screen (`--display both` keeps the terminal; the viewer's `/screenshot.png` is the picture) when memory or a register changed, at the text mirror's pace; the terminal says that a graphics mode is on. The DAC starts with the BIOS's 64 EGA colours. Windows' boot video driver sets mode 12h by the registers, so this is what shows its blue screen.
- With ACPI on, XP's setup picks an ACPI HAL and its kernel runs into `KiIdleLoop` with the PIC fully masked and nothing waking it (seen at 60 s, `rip` in the idle loop, IF toggling). With `--acpi=false` NTDETECT spins in real mode with IF clear before the kernel, most likely polling the i8042 (port 64h reads all ones). The legacy base turns ACPI off until its tables are checked against XP.
- `int 15h` C0h (system configuration), C1h (EBDA segment), 53h (APM) and E9h, and `int 1Ah` B10Eh (PCI IRQ routing) are asked for and answered "unsupported"; setup goes on.

## Open questions

- PAE: SP3 boots the PAE kernel when the CPU offers NX and setup chose the non-PAE one here (CR4 has no PAE). Check which kernel the installed system picks.
- Speed: 25 MIPS interpreted. The file copy and GUI setup are billions of instructions; a 32-bit JIT may become its own milestone.
- CPUID: XP on a Zen 5 identity (family 1Ah) has run fine so far.
