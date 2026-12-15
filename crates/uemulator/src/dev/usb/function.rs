//! The EHCI controller as a PCI function (00:14.5, `DevConfig::usb`): its config space, its
//! memory BAR, its INTx line, and the host input it hands the HID devices on its ports.

use crate::display::{EV_KEY, InputDevice, InputHandle};
#[cfg(freestanding)]
use crate::prelude::*;
use crate::snapshot::Snapshot;

use super::super::fch;
use super::super::guestmem::GuestMem;
use super::UsbDevice;
use super::ehci::{self, Ehci};
use super::hid::HidFunction;

/// In the FCH's slot, as IDE's 00:14.1 is, so it never takes a slot a virtio function could get
/// (`pci::RESERVED_SLOTS`). Function 5 is where SB700-era FCHs had a USB controller.
pub(crate) const PCI_DEVFN: u8 = fch::SMBUS_DEVFN | 5;
/// Intel's 82801DB (ICH4) EHCI, a controller every guest of the era knows. Windows XP binds
/// `usbehci.sys` by class code alone; Linux's `ehci-pci` too, and has no quirk for this ID that
/// touches anything modelled here.
const VENDOR_INTEL: u16 = 0x8086;
const DEVICE_ICH4_EHCI: u16 = 0x24cd;
const REVISION: u8 = 0x10;
const CLASS_SERIAL_BUS: u8 = 0x0c;
const SUBCLASS_USB: u8 = 0x03;
const PROGRAMMING_INTERFACE_EHCI: u8 = 0x20;
const CFG_VENDOR_ID: usize = 0x00;
const CFG_DEVICE_ID: usize = 0x02;
const CFG_COMMAND: usize = 0x04;
const CFG_REVISION: usize = 0x08;
const CFG_PROGRAMMING_INTERFACE: usize = 0x09;
const CFG_SUBCLASS: usize = 0x0a;
const CFG_CLASS: usize = 0x0b;
const CFG_BAR0: usize = 0x10;
const CFG_SUBSYSTEM_VENDOR_ID: usize = 0x2c;
const CFG_SUBSYSTEM_ID: usize = 0x2e;
const CFG_INTERRUPT_LINE: usize = 0x3c;
const CFG_INTERRUPT_PIN: usize = 0x3d;
/// SBRN, the USB release the controller implements (2.0), and FLADJ at its reset value (60000
/// bit times a frame). Drivers read both; Linux's ehci-pci refuses a controller whose SBRN is
/// not 20h.
const CFG_SERIAL_BUS_RELEASE: usize = 0x60;
const CFG_FRAME_LENGTH_ADJUST: usize = 0x61;
const SERIAL_BUS_RELEASE_2_0: u8 = 0x20;
const FRAME_LENGTH_ADJUST_DEFAULT: u8 = 0x20;
const INTERRUPT_PIN_INTA: u8 = 1;
const COMMAND_MEMORY_SPACE: u16 = 1 << 1;
const COMMAND_BUS_MASTER: u16 = 1 << 2;
const COMMAND_INTX_DISABLE: u16 = 1 << 10;
/// What the guest may set: memory space, bus master, SERR, INTx disable. No I/O BAR.
const COMMAND_WRITABLE: u16 =
    COMMAND_MEMORY_SPACE | COMMAND_BUS_MASTER | 1 << 8 | COMMAND_INTX_DISABLE;
/// A 32-bit non-prefetchable memory BAR: the low four bits are 0.
const BAR_ADDRESS_MASK: u32 = !(ehci::MMIO_BYTES as u32 - 1);
/// A device whose interrupt endpoint the guest has polled this recently has a driver reading
/// it, and takes host input from the PS/2 controller. Linux's usbhid stops polling when nothing
/// has the input device open; a configured device nobody reads must not swallow keys.
const INPUT_POLL_WINDOW_NS: u64 = 100_000_000;
/// Host input batches waiting for a device beyond this many reports stay in the host's queue.
const INPUT_BACKLOG_LIMIT: usize = 16;

#[derive(Snapshot)]
pub(crate) struct EhciFunction {
    command: u16,
    bar0: u32,
    interrupt_line: u8,
    /// The line as last driven: EHCI's interrupt is a level, and an edge-triggered PIC input
    /// must see one rising edge per assertion, not one per check.
    line_up: bool,
    controller: Ehci,
    #[snapshot(skip)]
    input: Option<InputHandle>,
}

impl EhciFunction {
    /// A keyboard on port 1 and a tablet on port 2, with the BAR at `bar` and wired to
    /// `interrupt_line`.
    pub fn new(bar: u64, interrupt_line: u8, input: Option<InputHandle>) -> Self {
        let devices = vec![
            UsbDevice::new(HidFunction::keyboard()),
            UsbDevice::new(HidFunction::tablet()),
        ];
        EhciFunction {
            command: 0,
            bar0: bar as u32,
            interrupt_line,
            line_up: false,
            controller: Ehci::new(devices),
            input,
        }
    }

    pub fn interrupt_line(&self) -> u8 {
        self.interrupt_line
    }

    pub fn config(&self) -> [u8; 256] {
        let mut config = [0u8; 256];
        config[CFG_VENDOR_ID..CFG_VENDOR_ID + 2].copy_from_slice(&VENDOR_INTEL.to_le_bytes());
        config[CFG_DEVICE_ID..CFG_DEVICE_ID + 2].copy_from_slice(&DEVICE_ICH4_EHCI.to_le_bytes());
        config[CFG_COMMAND..CFG_COMMAND + 2].copy_from_slice(&self.command.to_le_bytes());
        config[CFG_REVISION] = REVISION;
        config[CFG_PROGRAMMING_INTERFACE] = PROGRAMMING_INTERFACE_EHCI;
        config[CFG_SUBCLASS] = SUBCLASS_USB;
        config[CFG_CLASS] = CLASS_SERIAL_BUS;
        config[CFG_BAR0..CFG_BAR0 + 4].copy_from_slice(&self.bar0.to_le_bytes());
        config[CFG_SUBSYSTEM_VENDOR_ID..CFG_SUBSYSTEM_VENDOR_ID + 2]
            .copy_from_slice(&VENDOR_INTEL.to_le_bytes());
        config[CFG_SUBSYSTEM_ID..CFG_SUBSYSTEM_ID + 2]
            .copy_from_slice(&DEVICE_ICH4_EHCI.to_le_bytes());
        config[CFG_INTERRUPT_LINE] = self.interrupt_line;
        config[CFG_INTERRUPT_PIN] = INTERRUPT_PIN_INTA;
        config[CFG_SERIAL_BUS_RELEASE] = SERIAL_BUS_RELEASE_2_0;
        config[CFG_FRAME_LENGTH_ADJUST] = FRAME_LENGTH_ADJUST_DEFAULT;
        config
    }

    /// Byte-wise: the command register, BAR0 (sized by its mask: writing all ones reads back
    /// the size) and the interrupt line. The line is only a note for the driver; the function
    /// stays wired where `new` put it, as on real boards.
    pub fn write_config(&mut self, register: usize, bytes: usize, value: u32) {
        for index in 0..bytes {
            let byte = (value >> (8 * index)) as u8;
            match register + index {
                at @ CFG_COMMAND..=0x05 => {
                    let shift = 8 * (at - CFG_COMMAND);
                    let command = (self.command & !(0xff << shift)) | (byte as u16) << shift;
                    self.command = command & COMMAND_WRITABLE;
                }
                at @ CFG_BAR0..=0x13 => {
                    let shift = 8 * (at - CFG_BAR0);
                    let bar = (self.bar0 & !(0xff << shift)) | (byte as u32) << shift;
                    self.bar0 = bar & BAR_ADDRESS_MASK;
                }
                CFG_INTERRUPT_LINE => self.interrupt_line = byte,
                _ => {}
            }
        }
    }

    /// The offset into the register block if the BAR decodes `address`.
    pub fn decodes(&self, address: u64) -> Option<u64> {
        let base = self.bar0 as u64;
        (self.command & COMMAND_MEMORY_SPACE != 0
            && base != 0
            && (base..base + ehci::MMIO_BYTES).contains(&address))
        .then(|| address - base)
    }

    pub fn mmio_read(&self, offset: u64, size: u8) -> u32 {
        self.controller.mmio_read(offset, size)
    }

    /// A register write. Returns the line to raise if the interrupt just went up.
    pub fn mmio_write(
        &mut self,
        offset: u64,
        value: u32,
        now: u64,
        mem: &mut GuestMem,
    ) -> Option<u8> {
        self.controller.mmio_write(offset, value, now, mem);
        self.drive_line()
    }

    pub fn next_deadline(&self) -> Option<u64> {
        self.controller.next_deadline()
    }

    /// Frames up to `now`, after handing waiting host input to the devices a driver reads.
    /// Returns the line to raise if the interrupt just went up.
    pub fn tick(&mut self, now: u64, mem: &mut GuestMem) -> Option<u8> {
        self.poll_input(now);
        self.controller.tick(now, mem);
        self.drive_line()
    }

    /// Whether the line is up for the PIC, which lowers a shared line only once no function
    /// on it asserts.
    pub fn line_asserted(&self) -> bool {
        self.command & COMMAND_INTX_DISABLE == 0 && self.controller.interrupt_asserted()
    }

    fn drive_line(&mut self) -> Option<u8> {
        let up = self.line_asserted();
        let rising = up && !self.line_up;
        self.line_up = up;
        rising.then_some(self.interrupt_line)
    }

    /// Takes host input for every device a driver is polling, before the PS/2 controller drains
    /// the same queues (`Devices::tick` calls this first). A device nobody polls leaves its
    /// input to the PS/2 controller, or in the host's queue.
    fn poll_input(&mut self, now: u64) {
        let Some(input) = &self.input else {
            return;
        };
        for device in self.controller.devices_mut() {
            if !device.reading_input(now, INPUT_POLL_WINDOW_NS) {
                continue;
            }
            let kind = if device.function.is_keyboard() {
                InputDevice::Keyboard
            } else {
                InputDevice::Tablet
            };
            while device.function.backlog() < INPUT_BACKLOG_LIMIT {
                let Some(batch) = input.peek(kind) else {
                    break;
                };
                input.pop(kind);
                match kind {
                    InputDevice::Keyboard => {
                        for event in batch.iter().filter(|event| event.kind == EV_KEY) {
                            device.function.key(event.code, event.value != 0);
                        }
                    }
                    InputDevice::Tablet => device.function.tablet_batch(&batch),
                }
            }
        }
    }
}

#[cfg(test)]
mod tests;
