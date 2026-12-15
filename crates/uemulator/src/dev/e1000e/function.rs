//! The 82574L as a PCI function: config space with the power management and PCI Express
//! capabilities, the 128 KiB register BAR, and INTx. Its slot and line come from its position
//! after the other emulated functions; its BAR from the window `PciHost` keeps for it, since it
//! is larger than the 32 KiB a position's BAR gets.
//!
//! The real part also has a flash BAR, an I/O BAR and MSI-X; Linux's `e1000e` uses none of them
//! on an 82574 without MSI-X, and falls back to MSI and then INTx, as Windows' driver does.

use crate::netdev::NetHandle;
use crate::snapshot::Snapshot;

use super::super::guestmem::GuestMem;
use super::{BAR_BYTES, E1000e};

pub(crate) const PCI_VENDOR: u16 = 0x8086;
/// 82574L. Windows binds its inbox `e1i63x64` by this ID, Linux `e1000e`.
pub(crate) const PCI_DEVICE: u16 = 0x10d3;
const CLASS_NETWORK: u8 = 0x02;
const SUBCLASS_ETHERNET: u8 = 0x00;
const CFG_VENDOR_ID: usize = 0x00;
const CFG_DEVICE_ID: usize = 0x02;
const CFG_COMMAND: usize = 0x04;
const CFG_STATUS: usize = 0x06;
const CFG_SUBCLASS: usize = 0x0a;
const CFG_CLASS: usize = 0x0b;
const CFG_CACHE_LINE: usize = 0x0c;
const CFG_BAR0: usize = 0x10;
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
const BAR_ADDRESS_MASK: u32 = !(BAR_BYTES as u32 - 1);

const CAP_ID_POWER_MANAGEMENT: u8 = 0x01;
const CAP_ID_PCI_EXPRESS: u8 = 0x10;
const CAP_POWER_AT: usize = 0xc8;
const CAP_EXPRESS_AT: usize = 0xe0;
/// Power management version 1.2, D0 and D3hot only.
const POWER_CAPABILITIES: u16 = 0x0003;
const POWER_CONTROL_AT: usize = CAP_POWER_AT + 4;
/// PMCSR's power state and PME status bits are all a driver writes.
const POWER_CONTROL_WRITABLE: u16 = 0x0003;
const EXPRESS_CAPABILITY_VERSION_2: u16 = 2;
const EXPRESS_LINK_CAPABILITIES: usize = CAP_EXPRESS_AT + 0x0c;
const EXPRESS_LINK_STATUS: usize = CAP_EXPRESS_AT + 0x12;
/// Gen1 x1, the 82574's link.
const LINK_SPEED_2_5_GT: u32 = 1;
const LINK_WIDTH_X1: u32 = 1;
const LINK_WIDTH_SHIFT: u32 = 4;

#[derive(Snapshot)]
pub(crate) struct E1000eFunction {
    command: u16,
    cache_line: u8,
    power_control: u16,
    bar: u32,
    interrupt_line: u8,
    devfn: u8,
    /// The line as last driven, so an edge-triggered PIC input sees one rising edge per
    /// assertion.
    line_up: bool,
    controller: E1000e,
}

impl E1000eFunction {
    pub fn new(mac: [u8; 6], net: NetHandle, devfn: u8, bar: u64, interrupt_line: u8) -> Self {
        let mut controller = E1000e::new(mac, net);
        controller.link_up();
        E1000eFunction {
            command: 0,
            cache_line: 0,
            power_control: 0,
            bar: bar as u32,
            interrupt_line,
            devfn,
            line_up: false,
            controller,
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
        config[CFG_SUBCLASS] = SUBCLASS_ETHERNET;
        config[CFG_CLASS] = CLASS_NETWORK;
        config[CFG_CACHE_LINE] = self.cache_line;
        put32(&mut config, CFG_BAR0, self.bar);
        put16(&mut config, CFG_SUBSYSTEM_VENDOR_ID, PCI_VENDOR);
        put16(&mut config, CFG_SUBSYSTEM_ID, PCI_DEVICE);
        config[CFG_CAPABILITIES_POINTER] = CAP_POWER_AT as u8;
        config[CFG_INTERRUPT_LINE] = self.interrupt_line;
        config[CFG_INTERRUPT_PIN] = INTERRUPT_PIN_INTA;
        config[CAP_POWER_AT] = CAP_ID_POWER_MANAGEMENT;
        config[CAP_POWER_AT + 1] = CAP_EXPRESS_AT as u8;
        put16(&mut config, CAP_POWER_AT + 2, POWER_CAPABILITIES);
        put16(&mut config, POWER_CONTROL_AT, self.power_control);
        config[CAP_EXPRESS_AT] = CAP_ID_PCI_EXPRESS;
        put16(
            &mut config,
            CAP_EXPRESS_AT + 2,
            EXPRESS_CAPABILITY_VERSION_2,
        );
        let link = LINK_SPEED_2_5_GT | LINK_WIDTH_X1 << LINK_WIDTH_SHIFT;
        put32(&mut config, EXPRESS_LINK_CAPABILITIES, link);
        put16(&mut config, EXPRESS_LINK_STATUS, link as u16);
        config
    }

    /// Byte-wise: the command register, the cache line size, BAR0 (sized by its mask), the
    /// interrupt line and the power state.
    pub fn write_config(&mut self, register: usize, bytes: usize, value: u32) {
        for index in 0..bytes {
            let byte = (value >> (8 * index)) as u8;
            match register + index {
                at @ CFG_COMMAND..=0x05 => {
                    let shift = 8 * (at - CFG_COMMAND);
                    let command = (self.command & !(0xff << shift)) | (byte as u16) << shift;
                    self.command = command & COMMAND_WRITABLE;
                }
                CFG_CACHE_LINE => self.cache_line = byte,
                at @ CFG_BAR0..=0x13 => {
                    let shift = 8 * (at - CFG_BAR0);
                    let bar = (self.bar & !(0xff << shift)) | (byte as u32) << shift;
                    self.bar = bar & BAR_ADDRESS_MASK;
                }
                CFG_INTERRUPT_LINE => self.interrupt_line = byte,
                POWER_CONTROL_AT => {
                    self.power_control = (byte as u16) & POWER_CONTROL_WRITABLE;
                }
                _ => {}
            }
        }
    }

    /// The offset into BAR0 if it decodes `address`.
    pub fn decodes(&self, address: u64) -> Option<u64> {
        let base = self.bar as u64;
        (self.command & COMMAND_MEMORY_SPACE != 0
            && base != 0
            && (base..base + BAR_BYTES).contains(&address))
        .then(|| address - base)
    }

    /// Registers are dwords; a narrower read takes its bytes of the dword. Reading ICR can drop
    /// the line, which the caller updates.
    pub fn mmio_read(&mut self, offset: u64, size: u8) -> u64 {
        let dword = self.controller.mmio_read(offset as usize & !3) as u64;
        let shift = 8 * (offset & 3);
        let mask = if size >= 4 {
            u32::MAX as u64
        } else {
            (1u64 << (8 * size)) - 1
        };
        let value = (dword >> shift) & mask;
        self.line_up = self.line_asserted();
        value
    }

    /// A register write. Returns the line to raise if INTx just went up.
    pub fn mmio_write(
        &mut self,
        offset: u64,
        size: u8,
        value: u64,
        mem: &mut GuestMem,
    ) -> Option<u8> {
        if size == 8 {
            self.controller
                .mmio_write(offset as usize, value as u32, mem);
            self.controller
                .mmio_write(offset as usize + 4, (value >> 32) as u32, mem);
        } else {
            self.controller
                .mmio_write(offset as usize & !3, value as u32, mem);
        }
        self.drive_line()
    }

    /// Receives what the host sent. Returns the line to raise if INTx just went up.
    pub fn poll(&mut self, mem: &mut GuestMem) -> Option<u8> {
        if self.command & COMMAND_BUS_MASTER != 0 {
            self.controller.poll(mem);
        }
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
