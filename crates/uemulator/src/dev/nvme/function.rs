//! The NVMe controller as a PCI function: config space with the MSI-X and PCI Express
//! capabilities, a 64-bit memory BAR, and INTx for drivers without MSI-X (the UEFI firmware).
//! Its slot, BAR and line come from its position after the virtio functions (`PciHost`).

use crate::disk::Disk;
#[cfg(freestanding)]
use crate::prelude::*;
use crate::snapshot::Snapshot;

use super::super::guestmem::GuestMem;
use super::identify::PCI_VENDOR;
use super::{BAR_BYTES, MSIX_PENDING, MSIX_TABLE, MSIX_VECTORS, Nvme};

/// QEMU's NVMe controller ID (Red Hat's 1b36 range for emulated devices). Windows binds
/// `stornvme` by class code alone; Linux's only quirk for this ID ignores namespace identifiers,
/// which changes nothing here.
const PCI_DEVICE: u16 = 0x0010;
const REVISION: u8 = 2;
const CLASS_STORAGE: u8 = 0x01;
const SUBCLASS_NVM: u8 = 0x08;
const PROGRAMMING_INTERFACE_NVME: u8 = 0x02;
const CFG_VENDOR_ID: usize = 0x00;
const CFG_DEVICE_ID: usize = 0x02;
const CFG_COMMAND: usize = 0x04;
const CFG_STATUS: usize = 0x06;
const CFG_REVISION: usize = 0x08;
const CFG_PROGRAMMING_INTERFACE: usize = 0x09;
const CFG_SUBCLASS: usize = 0x0a;
const CFG_CLASS: usize = 0x0b;
const CFG_BAR0: usize = 0x10;
const CFG_BAR1: usize = 0x14;
const CFG_SUBSYSTEM_VENDOR_ID: usize = 0x2c;
const CFG_SUBSYSTEM_ID: usize = 0x2e;
const CFG_CAPABILITIES_POINTER: usize = 0x34;
const CFG_INTERRUPT_LINE: usize = 0x3c;
const CFG_INTERRUPT_PIN: usize = 0x3d;
const STATUS_CAPABILITIES_LIST: u16 = 1 << 4;
const INTERRUPT_PIN_INTA: u8 = 1;
const COMMAND_MEMORY_SPACE: u16 = 1 << 1;
const COMMAND_BUS_MASTER: u16 = 1 << 2;
const COMMAND_SERR: u16 = 1 << 8;
const COMMAND_INTX_DISABLE: u16 = 1 << 10;
const COMMAND_WRITABLE: u16 =
    COMMAND_MEMORY_SPACE | COMMAND_BUS_MASTER | COMMAND_SERR | COMMAND_INTX_DISABLE;
/// A 64-bit non-prefetchable memory BAR: type 10b in bits 2:1.
const BAR_TYPE_64: u32 = 0b100;
const BAR_ADDRESS_MASK: u64 = !(BAR_BYTES - 1);

const CAP_ID_MSIX: u8 = 0x11;
const CAP_ID_PCI_EXPRESS: u8 = 0x10;
const CAP_MSIX_AT: usize = 0x40;
const MSIX_CONTROL_AT: usize = CAP_MSIX_AT + 2;
const MSIX_TABLE_AT: usize = CAP_MSIX_AT + 4;
const MSIX_PENDING_AT: usize = CAP_MSIX_AT + 8;
const CAP_EXPRESS_AT: usize = 0x50;
/// PCI Express capability version 2, a Root Complex Integrated Endpoint (device/port type 9,
/// bits 7:4), which has no link registers. A plain Endpoint (type 0) belongs below a root port;
/// on the root bus Windows fails it to start (code 10), as QEMU found too.
const EXPRESS_VERSION_2: u16 = 2;
const EXPRESS_TYPE_ROOT_COMPLEX_INTEGRATED_ENDPOINT: u16 = 9;
const EXPRESS_TYPE_SHIFT: u32 = 4;
const EXPRESS_CAPABILITIES: u16 =
    EXPRESS_VERSION_2 | EXPRESS_TYPE_ROOT_COMPLEX_INTEGRATED_ENDPOINT << EXPRESS_TYPE_SHIFT;

#[derive(Snapshot)]
pub(crate) struct NvmeFunction {
    command: u16,
    bar: u64,
    interrupt_line: u8,
    devfn: u8,
    /// The line as last driven, so an edge-triggered PIC input sees one rising edge per
    /// assertion.
    line_up: bool,
    controller: Nvme,
}

impl NvmeFunction {
    pub fn new(disk: Disk, serial: u32, devfn: u8, bar: u64, interrupt_line: u8) -> Self {
        NvmeFunction {
            command: 0,
            bar,
            interrupt_line,
            devfn,
            line_up: false,
            controller: Nvme::new(disk, serial),
        }
    }

    pub fn devfn(&self) -> u8 {
        self.devfn
    }

    /// Passthrough moves the emulated functions out of the slots its mirrored paths take.
    pub fn set_devfn(&mut self, devfn: u8) {
        self.devfn = devfn;
    }

    pub fn interrupt_line(&self) -> u8 {
        self.interrupt_line
    }

    pub fn into_disk(self) -> Option<Disk> {
        self.controller.into_disk()
    }

    pub fn controller(&mut self) -> &mut Nvme {
        &mut self.controller
    }

    pub fn config(&self) -> [u8; 256] {
        let mut config = [0u8; 256];
        let put16 = |config: &mut [u8; 256], at: usize, value: u16| {
            config[at..at + 2].copy_from_slice(&value.to_le_bytes())
        };
        let put32 = |config: &mut [u8; 256], at: usize, value: u32| {
            config[at..at + 4].copy_from_slice(&value.to_le_bytes())
        };
        put16(&mut config, CFG_VENDOR_ID, PCI_VENDOR);
        put16(&mut config, CFG_DEVICE_ID, PCI_DEVICE);
        put16(&mut config, CFG_COMMAND, self.command);
        put16(&mut config, CFG_STATUS, STATUS_CAPABILITIES_LIST);
        config[CFG_REVISION] = REVISION;
        config[CFG_PROGRAMMING_INTERFACE] = PROGRAMMING_INTERFACE_NVME;
        config[CFG_SUBCLASS] = SUBCLASS_NVM;
        config[CFG_CLASS] = CLASS_STORAGE;
        put32(&mut config, CFG_BAR0, self.bar as u32 | BAR_TYPE_64);
        put32(&mut config, CFG_BAR1, (self.bar >> 32) as u32);
        put16(&mut config, CFG_SUBSYSTEM_VENDOR_ID, PCI_VENDOR);
        put16(&mut config, CFG_SUBSYSTEM_ID, PCI_DEVICE);
        config[CFG_CAPABILITIES_POINTER] = CAP_MSIX_AT as u8;
        config[CFG_INTERRUPT_LINE] = self.interrupt_line;
        config[CFG_INTERRUPT_PIN] = INTERRUPT_PIN_INTA;
        config[CAP_MSIX_AT] = CAP_ID_MSIX;
        config[CAP_MSIX_AT + 1] = CAP_EXPRESS_AT as u8;
        let control = (MSIX_VECTORS as u16 - 1) | self.controller.msix_control();
        put16(&mut config, MSIX_CONTROL_AT, control);
        // Table and pending bits in BAR0 (BIR 0 in the low three bits).
        put32(&mut config, MSIX_TABLE_AT, MSIX_TABLE as u32);
        put32(&mut config, MSIX_PENDING_AT, MSIX_PENDING as u32);
        config[CAP_EXPRESS_AT] = CAP_ID_PCI_EXPRESS;
        config[CAP_EXPRESS_AT + 1] = 0;
        put16(&mut config, CAP_EXPRESS_AT + 2, EXPRESS_CAPABILITIES);
        config
    }

    /// Byte-wise: the command register, the BAR pair (sized by its mask), the interrupt line
    /// and MSI-X's enable and function mask. Enabling or unmasking MSI-X can send messages,
    /// which the caller collects with `take_messages`.
    pub fn write_config(&mut self, register: usize, bytes: usize, value: u32) {
        for index in 0..bytes {
            let byte = (value >> (8 * index)) as u8;
            match register + index {
                at @ CFG_COMMAND..=0x05 => {
                    let shift = 8 * (at - CFG_COMMAND);
                    let command = (self.command & !(0xff << shift)) | (byte as u16) << shift;
                    self.command = command & COMMAND_WRITABLE;
                }
                at @ CFG_BAR0..=0x17 => {
                    let shift = 8 * (at - CFG_BAR0);
                    let bar = (self.bar & !(0xff << shift)) | (byte as u64) << shift;
                    self.bar = bar & BAR_ADDRESS_MASK;
                }
                CFG_INTERRUPT_LINE => self.interrupt_line = byte,
                at if at == MSIX_CONTROL_AT + 1 => {
                    let control = (byte as u16) << 8;
                    self.controller.set_msix_control(control);
                }
                _ => {}
            }
        }
    }

    /// The offset into BAR0 if it decodes `address`.
    pub fn decodes(&self, address: u64) -> Option<u64> {
        (self.command & COMMAND_MEMORY_SPACE != 0
            && self.bar != 0
            && (self.bar..self.bar + BAR_BYTES).contains(&address))
        .then(|| address - self.bar)
    }

    pub fn mmio_read(&self, offset: u64, size: u8) -> u64 {
        self.controller.mmio_read(offset, size)
    }

    /// A BAR write. Returns the line to raise if INTx just went up; MSI-X messages wait in
    /// `take_messages`.
    pub fn mmio_write(
        &mut self,
        offset: u64,
        size: u8,
        value: u64,
        mem: &mut GuestMem,
    ) -> Option<u8> {
        self.controller.mmio_write(offset, size, value, mem);
        self.drive_line()
    }

    /// Whether a command has run that the guest could not be told about: it lives in the host's
    /// queue, not in the controller's state.
    pub fn has_unposted_completions(&self) -> bool {
        self.controller.disk.has_finished()
    }

    /// Completes the commands that have run off the device lock. Returns the line to raise like
    /// `mmio_write`.
    pub fn poll(&mut self, mem: &mut GuestMem) -> Option<u8> {
        self.controller.complete_disk_jobs(mem);
        self.drive_line()
    }

    pub fn take_messages(&mut self) -> Vec<(u64, u32)> {
        // A function without bus mastering cannot write the messages either.
        let messages = self.controller.take_messages();
        if self.command & COMMAND_BUS_MASTER == 0 {
            return Vec::new();
        }
        messages
    }

    /// Whether INTx is up, for the PIC's shared lines.
    pub fn line_asserted(&self) -> bool {
        self.command & COMMAND_INTX_DISABLE == 0 && self.controller.intx_asserted()
    }

    fn drive_line(&mut self) -> Option<u8> {
        let up = self.line_asserted();
        let rising = up && !self.line_up;
        self.line_up = up;
        rising.then_some(self.interrupt_line)
    }
}
