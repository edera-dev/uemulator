# USB 2.0: an EHCI controller with a HID keyboard and tablet

**Status:** U1-U4 done: Linux's `ehci-pci` and `usbhid` bind both devices, and Windows XP's cursor follows the viewer's exactly. The modern base (`--base modern`, `41-windows-xp.md` M7) has it; elsewhere it is `--usb`, off by default.

Goal: a USB 2.0 host controller with a keyboard and an absolute pointer on it, so a guest gets a pointer that lands exactly under the host's (the PS/2 mouse can only send movement, which the guest's pointer acceleration then scales: `41-windows-xp.md`). It is to be the `modern` base's input (Windows 11 has inbox EHCI and HID drivers), with `virtio` keeping the virtio keyboard and tablet and `legacy` the i8042. `--base modern` turns it on; it is also the device option `--usb` (`MachineConfig::usb`), off by default, which any machine may add: Windows XP SP1 and later drive EHCI and an absolute HID pointer too.

## Shape

- **Controller:** EHCI 1.0 (`dev/usb/ehci.rs`), six ports, no companion controllers (UHCI/OHCI): `CONFIGFLAG` routes every port to EHCI and the devices are high-speed, as QEMU's HID devices on its EHCI are. 32-bit addressing, a fixed 1024-entry frame list, EECP 0 (no BIOS handoff capability to wait on).
- **PCI function** (`dev/usb/function.rs`): 00:14.5, in the FCH's slot as IDE's 00:14.1 is, so it never takes a virtio slot. Intel's 82801DB EHCI IDs (8086:24CD), class 0C0320h, SBRN 20h. A 4 KiB memory BAR at the page just above the virtio BARs (`pci::USB_BAR`, taken out of the passthrough window's start, so its end stays the PCI window's), INTA# wired to IRQ 11 (`pci::USB_INTERRUPT_LINE`, one of `LEGACY_IRQS`, so the MADT's level overrides cover it). The ACPI `_PRT` routes slot 14h's INTA# there and IVRS lists the function; without ACPI the BIOS makes IRQ 11 level triggered in the ELCR at POST, as SeaBIOS does for PCI lines, and Windows XP's Standard PC HAL reads the interrupt line register.
- **Schedules:** the periodic frame list (interrupt QHs, polled in a frame when their S-mask has any bit) walked once per 1 ms frame, and the asynchronous ring walked after every USBCMD write and every frame. A walk runs a queue head's qTDs until one is NAKed or halts; a short IN follows the alternate next pointer. iTDs, siTDs and FSTNs end a periodic walk (no device here uses them). The frame timer runs only while `USBCMD.RS` is set, and is a deadline for both the device thread and an idle vCPU; after a long stall it walks at most 32 frames and lets `FRINDEX` catch up.
- **Interrupts:** USBINT (IOC, or a short packet), USBERRINT (a STALL, or nobody at the address), PCD, FLR, IAA (the doorbell is answered at once: nothing caches a queue head past a walk), gated by `USBINTR`. The line is a level; the function raises the PIC input on its rising edge only, and `PciHost::line_asserted` keeps a shared line up while EHCI asserts it.
- **Devices** (`dev/usb.rs`): `UsbDevice` is the chapter 9 state (address, configuration, the control pipe's stages, endpoint halt) around a `HidFunction`. A SETUP is always taken; an unsupported request stalls its data or status stage, as hardware does. SET_ADDRESS takes effect after its status stage. Descriptors carry the pid.codes test vendor ID 1209h, product 1 (keyboard) and 2 (tablet), serial numbers, and a device qualifier.
- **HID keyboard** (`dev/usb/hid.rs`): boot subclass and protocol, 8-byte reports (modifiers, reserved, six keys, or six 01h on rollover), one queued per change so a press and release between two polls are both seen. Keys come from the `InputHandle` keyboard queue as Linux key codes and go out as the HID usage `linux_key_for_usb_usage` maps back to them.
- **HID tablet:** three buttons, absolute X and Y over 0..7FFFh (`POINTER_AXIS_MAX`), a relative wheel; 6-byte reports. A move replaces a waiting move-only report, so a slow guest gets where the pointer is now.
- **Input routing:** the `InputHandle` queues have one consumer at a time. A USB device takes its queue while a driver polls its interrupt endpoint (within the last 100 ms), checked in `Devices::tick` before the i8042 drains the queues; otherwise the i8042 (when there is one) keeps them, so the BIOS, boot loaders and a guest without USB drivers still get keys. Configured is not enough: Linux configures a device at enumeration even when no driver reads it. The virtio input functions are left out with `--usb`, as with `--i8042`.
- **Snapshots:** controller, ports and device state derive `Snapshot`; `PciHost::snapshot_shape` says ` usb` only when present. `machine/suspend/tests.rs` round-trips a machine with it.

## Not in scope

- USB in the firmware (the BIOS's legacy USB keyboard emulation, a UEFI USB keyboard driver). The firmware keeps its own keyboard: `modern` has the i8042 as well, which the UEFI firmware is to read (M8 in `41-windows-xp.md`), so "Press any key to boot from CD or DVD" can be answered from the viewer.
- USB storage, xHCI, USB 1.1 companions, isochronous transfers.

## Milestones

| # | what | exit check |
|---|---|---|
| U1 (done) | EHCI register file, ports with a device attached and reset, the async schedule with control transfers, the frame timer and interrupts; unit tests that build QHs and qTDs in guest RAM | a test enumerates a device: GET_DESCRIPTOR, SET_ADDRESS, SET_CONFIGURATION |
| U2 (done) | HID keyboard and tablet, the periodic schedule's interrupt transfers, input routing | tests read a key report and a tablet report through an interrupt QH |
| U3 (done) | `MachineConfig::usb`, `--usb` on the CLI and in `machine.toml`, ACPI and BIOS routing for its interrupt | Linux's `ehci-pci` and `usbhid` bind both devices (Alpine's 7.3 virt kernel, modules from its initramfs); `/dev/hidraw*` shows the key and absolute pointer reports the viewer sent |
| U4 (done) | Windows XP on the legacy base with `--usb` | XP's cursor lands exactly where the viewer puts it (at the logon screen, from an installed disk) |
