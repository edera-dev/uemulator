//! The AHCI controller as a PCI function: config space, the register block in BAR5 (ABAR, where
//! drivers look for it; BARs 0-4 are the legacy IDE ports a real ICH offers, absent here), and
//! INTx. Its slot, BAR and line come from its position after the virtio and NVMe functions
//! (`PciHost`).

use crate::disk::Disk;
#[cfg(freestanding)]
use crate::prelude::*;
use crate::snapshot::Snapshot;

use super::super::guestmem::GuestMem;
use super::{Ahci, BAR_BYTES};

/// The ICH9's AHCI controller (QEMU's `ich9-ahci`). Windows binds `storahci` and Linux `ahci`
/// by class code.
const PCI_VENDOR: u16 = 0x8086;
const PCI_DEVICE: u16 = 0x2922;
const REVISION: u8 = 2;
const CLASS_STORAGE: u8 = 0x01;
const SUBCLASS_SATA: u8 = 0x06;
const PROGRAMMING_INTERFACE_AHCI: u8 = 0x01;
const CFG_VENDOR_ID: usize = 0x00;
const CFG_DEVICE_ID: usize = 0x02;
const CFG_COMMAND: usize = 0x04;
const CFG_REVISION: usize = 0x08;
const CFG_PROGRAMMING_INTERFACE: usize = 0x09;
const CFG_SUBCLASS: usize = 0x0a;
const CFG_CLASS: usize = 0x0b;
const CFG_BAR5: usize = 0x24;
const CFG_SUBSYSTEM_VENDOR_ID: usize = 0x2c;
const CFG_SUBSYSTEM_ID: usize = 0x2e;
const CFG_INTERRUPT_LINE: usize = 0x3c;
const CFG_INTERRUPT_PIN: usize = 0x3d;
const INTERRUPT_PIN_INTA: u8 = 1;
const COMMAND_MEMORY_SPACE: u16 = 1 << 1;
const COMMAND_BUS_MASTER: u16 = 1 << 2;
const COMMAND_SERR: u16 = 1 << 8;
const COMMAND_INTX_DISABLE: u16 = 1 << 10;
const COMMAND_WRITABLE: u16 =
    COMMAND_MEMORY_SPACE | COMMAND_BUS_MASTER | COMMAND_SERR | COMMAND_INTX_DISABLE;
const BAR_ADDRESS_MASK: u32 = !(BAR_BYTES as u32 - 1);

#[derive(Snapshot)]
pub(crate) struct AhciFunction {
    command: u16,
    bar: u32,
    interrupt_line: u8,
    devfn: u8,
    /// The line as last driven, so an edge-triggered PIC input sees one rising edge per
    /// assertion.
    line_up: bool,
    controller: Ahci,
}

impl AhciFunction {
    pub fn new(
        disks: Vec<Disk>,
        cdroms: Vec<Disk>,
        devfn: u8,
        bar: u64,
        interrupt_line: u8,
    ) -> Self {
        AhciFunction {
            command: 0,
            bar: bar as u32,
            interrupt_line,
            devfn,
            line_up: false,
            controller: Ahci::new(disks, cdroms),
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

    pub fn controller(&mut self) -> &mut Ahci {
        &mut self.controller
    }

    pub fn disk_count(&self) -> usize {
        self.controller.disk_count()
    }

    pub fn cdrom_count(&self) -> usize {
        self.controller.cdrom_count()
    }

    pub fn into_disks(self) -> (Vec<Disk>, Vec<Disk>) {
        self.controller.into_disks()
    }

    pub fn config(&self) -> [u8; 256] {
        let mut config = [0u8; 256];
        let put16 = |config: &mut [u8; 256], at: usize, value: u16| {
            config[at..at + 2].copy_from_slice(&value.to_le_bytes())
        };
        put16(&mut config, CFG_VENDOR_ID, PCI_VENDOR);
        put16(&mut config, CFG_DEVICE_ID, PCI_DEVICE);
        put16(&mut config, CFG_COMMAND, self.command);
        config[CFG_REVISION] = REVISION;
        config[CFG_PROGRAMMING_INTERFACE] = PROGRAMMING_INTERFACE_AHCI;
        config[CFG_SUBCLASS] = SUBCLASS_SATA;
        config[CFG_CLASS] = CLASS_STORAGE;
        config[CFG_BAR5..CFG_BAR5 + 4].copy_from_slice(&self.bar.to_le_bytes());
        put16(&mut config, CFG_SUBSYSTEM_VENDOR_ID, PCI_VENDOR);
        put16(&mut config, CFG_SUBSYSTEM_ID, PCI_DEVICE);
        config[CFG_INTERRUPT_LINE] = self.interrupt_line;
        config[CFG_INTERRUPT_PIN] = INTERRUPT_PIN_INTA;
        config
    }

    /// Byte-wise: the command register, BAR5 (sized by its mask) and the interrupt line.
    pub fn write_config(&mut self, register: usize, bytes: usize, value: u32) {
        for index in 0..bytes {
            let byte = (value >> (8 * index)) as u8;
            match register + index {
                at @ CFG_COMMAND..=0x05 => {
                    let shift = 8 * (at - CFG_COMMAND);
                    let command = (self.command & !(0xff << shift)) | (byte as u16) << shift;
                    self.command = command & COMMAND_WRITABLE;
                }
                at @ CFG_BAR5..=0x27 => {
                    let shift = 8 * (at - CFG_BAR5);
                    let bar = (self.bar & !(0xff << shift)) | (byte as u32) << shift;
                    self.bar = bar & BAR_ADDRESS_MASK;
                }
                CFG_INTERRUPT_LINE => self.interrupt_line = byte,
                _ => {}
            }
        }
    }

    /// The offset into ABAR if it decodes `address`.
    pub fn decodes(&self, address: u64) -> Option<u64> {
        let base = self.bar as u64;
        (self.command & COMMAND_MEMORY_SPACE != 0
            && base != 0
            && (base..base + BAR_BYTES).contains(&address))
        .then(|| address - base)
    }

    /// Registers are dwords; a narrower read takes its bytes of the dword.
    pub fn mmio_read(&self, offset: u64, size: u8) -> u64 {
        let dword = self.controller.mmio_read(offset & !3) as u64;
        let shift = 8 * (offset & 3);
        let mask = if size >= 4 {
            u32::MAX as u64
        } else {
            (1u64 << (8 * size)) - 1
        };
        (dword >> shift) & mask
    }

    /// A register write. Returns the line to raise if INTx just went up. Drivers write whole
    /// dwords; a narrower write lands as its value in the dword it falls in.
    pub fn mmio_write(
        &mut self,
        offset: u64,
        size: u8,
        value: u64,
        mem: &mut GuestMem,
    ) -> Option<u8> {
        if size == 8 {
            self.controller.mmio_write(offset, value as u32, mem);
            self.controller
                .mmio_write(offset + 4, (value >> 32) as u32, mem);
        } else {
            self.controller.mmio_write(offset & !3, value as u32, mem);
        }
        self.drive_line()
    }

    /// Completes what the disks' workers have run. Returns the line to raise if INTx went up.
    pub fn poll(&mut self, mem: &mut GuestMem) -> Option<u8> {
        self.controller.complete_flushes(mem);
        self.drive_line()
    }

    /// Whether INTx is up, for the PIC's shared lines.
    pub fn line_asserted(&self) -> bool {
        self.command & COMMAND_INTX_DISABLE == 0 && self.controller.interrupt_asserted()
    }

    fn drive_line(&mut self) -> Option<u8> {
        let up = self.line_asserted();
        let rising = up && !self.line_up;
        self.line_up = up;
        rising.then_some(self.interrupt_line)
    }
}
