//! A polling EHCI driver for USB boot keyboards, so the boot menu, "Press any key to boot from
//! CD or DVD" and GRUB answer the USB keyboard a modern-base machine has instead of a virtio one.
//! Control transfers go on the asynchronous schedule one at a time; the keyboard's interrupt IN
//! endpoint is the periodic schedule's one queue head, its qTD pointing at itself so re-arming it
//! is one token write. No interrupts, no hubs, high-speed devices only (EHCI 1.0, by section; the
//! device model is `crates/uemulator/src/dev/usb/`). The reports become keystrokes through
//! `usb_keys.rs` and `keymap.rs`, the virtio keyboard's layout and repeat.

use alloc::collections::VecDeque;
use alloc::vec::Vec;
use core::ptr::{read_volatile, write_volatile};

use crate::keymap::{Keyboard, Typematic};
use crate::memory;
use crate::pci::{self, Function};
use crate::sync::Global;
use crate::time;
use crate::uefi::InputKey;
use crate::uefi::memory_type::BOOT_SERVICES_DATA;
use crate::usb_keys::{BootReports, REPORT_BYTES};

/// Class 0Ch (serial bus), subclass 03h (USB), interface 20h (EHCI).
const CLASS_EHCI: u32 = 0x0c_03_20;
const REGISTER_CLASS: u8 = 0x08;
const CLASS_SHIFT: u32 = 8;
const BAR_FLAG_BITS: u32 = 0xf;
const BAR_TYPE_64: u32 = 0b100;

/// The capability registers' first byte is their length: the operational registers follow.
const CAPLENGTH: usize = 0x00;
const HCSPARAMS: usize = 0x04;
const HCSPARAMS_PORTS_MASK: u32 = 0xf;
const USBCMD: usize = 0x00;
const USBSTS: usize = 0x04;
const USBINTR: usize = 0x08;
const PERIODICLISTBASE: usize = 0x14;
const ASYNCLISTADDR: usize = 0x18;
const CONFIGFLAG: usize = 0x40;
const PORTSC: usize = 0x44;
const PORTSC_STRIDE: usize = 4;
const USBCMD_RUN: u32 = 1 << 0;
const USBCMD_RESET: u32 = 1 << 1;
const USBCMD_PERIODIC_ENABLE: u32 = 1 << 4;
const USBCMD_ASYNC_ENABLE: u32 = 1 << 5;
/// Interrupt threshold 8 microframes, the reset value.
const USBCMD_THRESHOLD: u32 = 0x08 << 16;
const USBSTS_HALTED: u32 = 1 << 12;
const USBSTS_ASYNC_RUNNING: u32 = 1 << 15;
const CONFIGFLAG_ROUTED: u32 = 1;
const PORTSC_CONNECTED: u32 = 1 << 0;
const PORTSC_ENABLED: u32 = 1 << 2;
const PORTSC_RESET: u32 = 1 << 8;
const PORTSC_POWER: u32 = 1 << 12;
/// The write-1-to-clear change bits: written as 0 so a port write clears none of them.
const PORTSC_CHANGES: u32 = (1 << 1) | (1 << 3) | (1 << 5);

/// USB 2.0 7.1.7.5: the root port drives reset for at least 50 ms; 9.2.6.3: 2 ms to settle after
/// SET_ADDRESS.
const PORT_RESET_US: u64 = 50_000;
const SET_ADDRESS_RECOVERY_US: u64 = 2_000;
/// How long a reset port, a halt or a control transfer gets before the device is given up on.
const PORT_ENABLE_TIMEOUT_NS: u64 = 100_000_000;
const HALT_TIMEOUT_NS: u64 = 20_000_000;
const TRANSFER_TIMEOUT_NS: u64 = 1_000_000_000;

/// Link pointers (section 3.1): terminate bit, and the type QH in bits 2:1.
const LINK_TERMINATE: u32 = 1;
const LINK_TYPE_QH: u32 = 0b01 << 1;
/// Queue head (section 3.6): characteristics are the address, the endpoint at 11:8, the speed
/// at 13:12, data toggle from the qTD at 14, head of the reclamation list at 15, the maximum
/// packet at 26:16; capabilities the S-mask at 7:0 and the multiplier at 31:30.
const QH_HORIZONTAL: usize = 0x00;
const QH_CHARACTERISTICS: usize = 0x04;
const QH_CAPABILITIES: usize = 0x08;
const QH_CURRENT: usize = 0x0c;
const QH_OVERLAY_NEXT: usize = 0x10;
const QH_OVERLAY_ALTERNATE: usize = 0x14;
const QH_OVERLAY_TOKEN: usize = 0x18;
const QH_ENDPOINT_SHIFT: u32 = 8;
const QH_SPEED_HIGH: u32 = 0b10 << 12;
const QH_TOGGLE_FROM_QTD: u32 = 1 << 14;
const QH_HEAD_OF_LIST: u32 = 1 << 15;
const QH_MAX_PACKET_SHIFT: u32 = 16;
const QH_ONE_TRANSACTION: u32 = 1 << 30;
/// Polls the interrupt endpoint in microframe 0 of every frame.
const QH_SCHEDULE_MICROFRAME_0: u32 = 1;
/// qTD (section 3.5): next, alternate next, token, five buffer pointers.
const QTD_NEXT: usize = 0x00;
const QTD_ALTERNATE: usize = 0x04;
const QTD_TOKEN: usize = 0x08;
const QTD_BUFFER: usize = 0x0c;
const TOKEN_ACTIVE: u32 = 1 << 7;
const TOKEN_HALTED: u32 = 1 << 6;
const TOKEN_PID_OUT: u32 = 0 << 8;
const TOKEN_PID_IN: u32 = 1 << 8;
const TOKEN_PID_SETUP: u32 = 2 << 8;
/// Three tries before a transaction error halts the queue.
const TOKEN_ERROR_COUNT_3: u32 = 3 << 10;
const TOKEN_BYTES_SHIFT: u32 = 16;
const TOKEN_TOGGLE: u32 = 1 << 31;

/// A high-speed device's endpoint 0 takes 64-byte packets (USB 2.0 5.5.3).
const CONTROL_MAX_PACKET: u32 = 64;
const SETUP_BYTES: usize = 8;
/// Standard requests (USB 2.0 9.4) and HID's SET_PROTOCOL and SET_IDLE (HID 1.11 7.2).
const REQUEST_DEVICE_OUT: u8 = 0x00;
const REQUEST_DEVICE_IN: u8 = 0x80;
const REQUEST_CLASS_INTERFACE_OUT: u8 = 0x21;
const GET_DESCRIPTOR: u8 = 0x06;
const SET_ADDRESS: u8 = 0x05;
const SET_CONFIGURATION: u8 = 0x09;
const SET_IDLE: u8 = 0x0a;
const SET_PROTOCOL: u8 = 0x0b;
const PROTOCOL_BOOT: u16 = 0;
const DESCRIPTOR_CONFIGURATION: u16 = 2;
const DESCRIPTOR_INTERFACE: u8 = 4;
const DESCRIPTOR_ENDPOINT: u8 = 5;
const CONFIGURATION_HEADER_BYTES: usize = 9;
const CONFIGURATION_TOTAL_LENGTH: usize = 2;
const CONFIGURATION_VALUE: usize = 5;
/// Interface class 03h (HID), subclass 01h (boot), protocol 01h (keyboard).
const INTERFACE_BOOT_KEYBOARD: [u8; 3] = [0x03, 0x01, 0x01];
const ENDPOINT_IN: u8 = 0x80;
const ENDPOINT_NUMBER_MASK: u8 = 0x0f;
const ENDPOINT_TYPE_MASK: u8 = 0b11;
const ENDPOINT_INTERRUPT: u8 = 0b11;

/// One block below 4 GiB (HCCPARAMS says 32-bit addressing): the frame list on the first page,
/// the queue heads and qTDs (32-byte aligned) and the setup packet and report on the second,
/// control data on the third.
const MEMORY_PAGES: u64 = 3;
const PAGE_BYTES: usize = 4096;
const FRAME_LIST_ENTRIES: usize = 1024;
const CONTROL_QH: usize = PAGE_BYTES;
const INTERRUPT_QH: usize = PAGE_BYTES + 0x80;
const SETUP_QTD: usize = PAGE_BYTES + 0x100;
const DATA_QTD: usize = PAGE_BYTES + 0x120;
const STATUS_QTD: usize = PAGE_BYTES + 0x140;
const REPORT_QTD: usize = PAGE_BYTES + 0x160;
const SETUP_PACKET: usize = PAGE_BYTES + 0x200;
const REPORT: usize = PAGE_BYTES + 0x240;
const CONTROL_DATA: usize = 2 * PAGE_BYTES;
const MAX_ADDRESS_BELOW_4G: u64 = 0xffff_ffff;
/// Keystrokes decoded but not yet read; typing faster than anything reads is dropped beyond it.
const MAX_PENDING_KEYS: usize = 64;

struct KeyboardEndpoint {
    reports: BootReports,
    keyboard: Keyboard,
    typematic: Typematic,
}

struct Controller {
    operational: *mut u8,
    memory: *mut u8,
    keyboard: Option<KeyboardEndpoint>,
}

static CONTROLLERS: Global<Vec<Controller>> = Global::new(Vec::new());
static PENDING: Global<VecDeque<InputKey>> = Global::new(VecDeque::new());

fn wait_until(timeout_ns: u64, mut done: impl FnMut() -> bool) -> bool {
    let deadline = time::now_ns() + timeout_ns;
    while time::now_ns() < deadline {
        if done() {
            return true;
        }
        core::hint::spin_loop();
    }
    done()
}

impl Controller {
    fn new(function: &Function) -> Option<Controller> {
        let (device, number) = (function.device, function.function);
        let low = pci::read32(device, number, pci::REGISTER_BAR0);
        if low & BAR_TYPE_64 != 0 && pci::read32(device, number, pci::REGISTER_BAR0 + 4) != 0 {
            return None;
        }
        let base = (low & !BAR_FLAG_BITS) as usize;
        if base == 0 {
            return None;
        }
        let command = pci::read32(device, number, pci::REGISTER_COMMAND);
        pci::write32(
            device,
            number,
            pci::REGISTER_COMMAND,
            command | pci::COMMAND_MEMORY_SPACE | pci::COMMAND_BUS_MASTER,
        );
        let address = memory::allocate_highest_in(
            BOOT_SERVICES_DATA,
            MEMORY_PAGES,
            0,
            MAX_ADDRESS_BELOW_4G,
            PAGE_BYTES as u64,
        )?;
        let memory = address as *mut u8;
        unsafe { core::ptr::write_bytes(memory, 0, MEMORY_PAGES as usize * PAGE_BYTES) };
        let capabilities = base as *mut u8;
        let operational =
            unsafe { capabilities.add(read_volatile(capabilities.add(CAPLENGTH)) as usize) };
        let ports = unsafe { read_volatile(capabilities.add(HCSPARAMS).cast::<u32>()) }
            & HCSPARAMS_PORTS_MASK;
        let mut controller = Controller {
            operational,
            memory,
            keyboard: None,
        };
        if !controller.start() {
            controller.stop();
            return None;
        }
        for port in 0..ports as usize {
            // Addresses 1 up, one per port: every device leaves address 0 before the next
            // port is reset, so two never answer there at once.
            if controller.keyboard.is_none() && controller.enumerate(port, port as u8 + 1) {
                break;
            }
        }
        if controller.keyboard.is_none() {
            controller.stop();
            return None;
        }
        Some(controller)
    }

    fn read(&self, register: usize) -> u32 {
        unsafe { read_volatile(self.operational.add(register).cast::<u32>()) }
    }

    fn write(&self, register: usize, value: u32) {
        unsafe { write_volatile(self.operational.add(register).cast::<u32>(), value) }
    }

    fn at(&self, offset: usize) -> *mut u8 {
        unsafe { self.memory.add(offset) }
    }

    /// The bus address of `offset` in the block, which is below 4 GiB.
    fn bus(&self, offset: usize) -> u32 {
        self.at(offset) as u32
    }

    fn put(&self, offset: usize, value: u32) {
        unsafe { write_volatile(self.at(offset).cast::<u32>(), value) }
    }

    fn get(&self, offset: usize) -> u32 {
        unsafe { read_volatile(self.at(offset).cast::<u32>()) }
    }

    /// Halts and resets the controller (section 2.3.1: HCRESET only while halted), then runs it
    /// with an empty periodic schedule and the ports routed to it.
    fn start(&self) -> bool {
        self.write(USBCMD, self.read(USBCMD) & !USBCMD_RUN);
        if !wait_until(HALT_TIMEOUT_NS, || self.read(USBSTS) & USBSTS_HALTED != 0) {
            return false;
        }
        self.write(USBCMD, USBCMD_RESET);
        if !wait_until(HALT_TIMEOUT_NS, || self.read(USBCMD) & USBCMD_RESET == 0) {
            return false;
        }
        for entry in 0..FRAME_LIST_ENTRIES {
            self.put(entry * 4, LINK_TERMINATE);
        }
        self.write(USBINTR, 0);
        self.write(PERIODICLISTBASE, self.bus(0));
        self.write(ASYNCLISTADDR, self.bus(CONTROL_QH));
        self.write(USBCMD, USBCMD_THRESHOLD | USBCMD_RUN);
        self.write(CONFIGFLAG, CONFIGFLAG_ROUTED);
        wait_until(HALT_TIMEOUT_NS, || self.read(USBSTS) & USBSTS_HALTED == 0)
    }

    /// Halts and resets the controller, so the OS finds it as it came out of reset and no
    /// schedule points into boot services memory.
    fn stop(&self) {
        self.write(USBCMD, self.read(USBCMD) & !USBCMD_RUN);
        wait_until(HALT_TIMEOUT_NS, || self.read(USBSTS) & USBSTS_HALTED != 0);
        self.write(CONFIGFLAG, 0);
        self.write(USBCMD, USBCMD_RESET);
        wait_until(HALT_TIMEOUT_NS, || self.read(USBCMD) & USBCMD_RESET == 0);
    }

    /// Resets the port, gives its device `address` and, when it is a boot keyboard, configures
    /// it and starts polling it. True when it was one.
    fn enumerate(&mut self, port: usize, address: u8) -> bool {
        let register = PORTSC + port * PORTSC_STRIDE;
        if self.read(register) & PORTSC_CONNECTED == 0 {
            return false;
        }
        let kept = self.read(register) & !(PORTSC_CHANGES | PORTSC_ENABLED);
        self.write(register, kept | PORTSC_POWER | PORTSC_RESET);
        time::stall(PORT_RESET_US);
        self.write(register, kept | PORTSC_POWER);
        if !wait_until(PORT_ENABLE_TIMEOUT_NS, || {
            self.read(register) & PORTSC_ENABLED != 0
        }) {
            return false;
        }
        if self
            .control(0, REQUEST_DEVICE_OUT, SET_ADDRESS, address as u16, 0, 0)
            .is_none()
        {
            return false;
        }
        time::stall(SET_ADDRESS_RECOVERY_US);
        let descriptor_value = DESCRIPTOR_CONFIGURATION << 8;
        let Some(header) = self.control(
            address,
            REQUEST_DEVICE_IN,
            GET_DESCRIPTOR,
            descriptor_value,
            0,
            CONFIGURATION_HEADER_BYTES as u16,
        ) else {
            return false;
        };
        if header.len() < CONFIGURATION_HEADER_BYTES {
            return false;
        }
        let total = u16::from_le_bytes([
            header[CONFIGURATION_TOTAL_LENGTH],
            header[CONFIGURATION_TOTAL_LENGTH + 1],
        ])
        .min(PAGE_BYTES as u16);
        let Some(configuration) = self.control(
            address,
            REQUEST_DEVICE_IN,
            GET_DESCRIPTOR,
            descriptor_value,
            0,
            total,
        ) else {
            return false;
        };
        let Some((interface, endpoint, max_packet)) = boot_keyboard(&configuration) else {
            return false;
        };
        let value = header[CONFIGURATION_VALUE] as u16;
        let configured = self
            .control(address, REQUEST_DEVICE_OUT, SET_CONFIGURATION, value, 0, 0)
            .is_some()
            && self
                .control(
                    address,
                    REQUEST_CLASS_INTERFACE_OUT,
                    SET_PROTOCOL,
                    PROTOCOL_BOOT,
                    interface as u16,
                    0,
                )
                .is_some();
        if !configured {
            return false;
        }
        // Idle 0: a report only when something changes. A device may refuse it (it is
        // optional for non-boot devices), which changes nothing here.
        let _ = self.control(
            address,
            REQUEST_CLASS_INTERFACE_OUT,
            SET_IDLE,
            0,
            interface as u16,
            0,
        );
        self.poll_interrupt(address, endpoint, max_packet);
        self.keyboard = Some(KeyboardEndpoint {
            reports: BootReports::default(),
            keyboard: Keyboard::default(),
            typematic: Typematic::default(),
        });
        true
    }

    /// One control transfer to endpoint 0 of `address`: setup, an IN data stage of `length`
    /// bytes when the request is device-to-host and `length` is not 0, then the status stage.
    /// The data that came in, or None when the transfer halted or timed out.
    fn control(
        &self,
        address: u8,
        request_type: u8,
        request: u8,
        value: u16,
        index: u16,
        length: u16,
    ) -> Option<Vec<u8>> {
        let setup = [
            request_type,
            request,
            value as u8,
            (value >> 8) as u8,
            index as u8,
            (index >> 8) as u8,
            length as u8,
            (length >> 8) as u8,
        ];
        unsafe {
            core::ptr::copy_nonoverlapping(setup.as_ptr(), self.at(SETUP_PACKET), SETUP_BYTES)
        };
        let data_in = request_type & REQUEST_DEVICE_IN != 0 && length != 0;
        let qtd = |offset: usize, next: u32, token: u32, buffer: usize| {
            self.put(offset + QTD_NEXT, next);
            self.put(offset + QTD_ALTERNATE, LINK_TERMINATE);
            for page in 0..5 {
                self.put(offset + QTD_BUFFER + page * 4, 0);
            }
            self.put(offset + QTD_BUFFER, self.bus(buffer));
            self.put(offset + QTD_TOKEN, token);
        };
        let token = |pid: u32, bytes: u32, toggle: u32| {
            TOKEN_ACTIVE | TOKEN_ERROR_COUNT_3 | pid | (bytes << TOKEN_BYTES_SHIFT) | toggle
        };
        // The status stage goes the other way from the data, and always with DATA1.
        let status_pid = if data_in { TOKEN_PID_OUT } else { TOKEN_PID_IN };
        qtd(
            STATUS_QTD,
            LINK_TERMINATE,
            token(status_pid, 0, TOKEN_TOGGLE),
            0,
        );
        let after_setup = if data_in {
            qtd(
                DATA_QTD,
                self.bus(STATUS_QTD),
                token(TOKEN_PID_IN, length as u32, TOKEN_TOGGLE),
                CONTROL_DATA,
            );
            self.bus(DATA_QTD)
        } else {
            self.bus(STATUS_QTD)
        };
        qtd(
            SETUP_QTD,
            after_setup,
            token(TOKEN_PID_SETUP, SETUP_BYTES as u32, 0),
            SETUP_PACKET,
        );
        // A ring of one: the queue head links to itself and heads the reclamation list.
        self.put(
            CONTROL_QH + QH_HORIZONTAL,
            self.bus(CONTROL_QH) | LINK_TYPE_QH,
        );
        self.put(
            CONTROL_QH + QH_CHARACTERISTICS,
            address as u32
                | QH_SPEED_HIGH
                | QH_TOGGLE_FROM_QTD
                | QH_HEAD_OF_LIST
                | CONTROL_MAX_PACKET << QH_MAX_PACKET_SHIFT,
        );
        self.put(CONTROL_QH + QH_CAPABILITIES, QH_ONE_TRANSACTION);
        self.put(CONTROL_QH + QH_CURRENT, 0);
        self.put(CONTROL_QH + QH_OVERLAY_ALTERNATE, LINK_TERMINATE);
        self.put(CONTROL_QH + QH_OVERLAY_TOKEN, 0);
        self.put(CONTROL_QH + QH_OVERLAY_NEXT, self.bus(SETUP_QTD));
        self.write(USBCMD, self.read(USBCMD) | USBCMD_ASYNC_ENABLE);
        let finished = wait_until(TRANSFER_TIMEOUT_NS, || {
            [SETUP_QTD, DATA_QTD, STATUS_QTD]
                .iter()
                .any(|qtd| self.get(qtd + QTD_TOKEN) & TOKEN_HALTED != 0)
                || self.get(STATUS_QTD + QTD_TOKEN) & TOKEN_ACTIVE == 0
        });
        self.write(USBCMD, self.read(USBCMD) & !USBCMD_ASYNC_ENABLE);
        wait_until(HALT_TIMEOUT_NS, || {
            self.read(USBSTS) & USBSTS_ASYNC_RUNNING == 0
        });
        let status = self.get(STATUS_QTD + QTD_TOKEN);
        if !finished || status & (TOKEN_ACTIVE | TOKEN_HALTED) != 0 {
            return None;
        }
        if !data_in {
            return Some(Vec::new());
        }
        let left = (self.get(DATA_QTD + QTD_TOKEN) >> TOKEN_BYTES_SHIFT) & 0x7fff;
        let moved = (length as usize).saturating_sub(left as usize);
        let mut data = alloc::vec![0u8; moved];
        unsafe { core::ptr::copy_nonoverlapping(self.at(CONTROL_DATA), data.as_mut_ptr(), moved) };
        Some(data)
    }

    /// Puts the keyboard's interrupt endpoint on every frame of the periodic schedule, with
    /// one 8-byte IN qTD that points at itself: once the device answers, the queue head stops
    /// on it (no longer active) until `drain` activates it again.
    fn poll_interrupt(&self, address: u8, endpoint: u8, max_packet: u16) {
        self.put(REPORT_QTD + QTD_NEXT, self.bus(REPORT_QTD));
        self.put(REPORT_QTD + QTD_ALTERNATE, LINK_TERMINATE);
        self.put(REPORT_QTD + QTD_BUFFER, self.bus(REPORT));
        self.arm_report();
        self.put(INTERRUPT_QH + QH_HORIZONTAL, LINK_TERMINATE);
        self.put(
            INTERRUPT_QH + QH_CHARACTERISTICS,
            address as u32
                | (endpoint as u32) << QH_ENDPOINT_SHIFT
                | QH_SPEED_HIGH
                | (max_packet as u32) << QH_MAX_PACKET_SHIFT,
        );
        self.put(
            INTERRUPT_QH + QH_CAPABILITIES,
            QH_ONE_TRANSACTION | QH_SCHEDULE_MICROFRAME_0,
        );
        self.put(INTERRUPT_QH + QH_CURRENT, 0);
        self.put(INTERRUPT_QH + QH_OVERLAY_ALTERNATE, LINK_TERMINATE);
        self.put(INTERRUPT_QH + QH_OVERLAY_TOKEN, 0);
        self.put(INTERRUPT_QH + QH_OVERLAY_NEXT, self.bus(REPORT_QTD));
        let link = self.bus(INTERRUPT_QH) | LINK_TYPE_QH;
        for entry in 0..FRAME_LIST_ENTRIES {
            self.put(entry * 4, link);
        }
        self.write(USBCMD, self.read(USBCMD) | USBCMD_PERIODIC_ENABLE);
    }

    /// The data toggle is the queue head's (toggle control clear), so the token's is ignored.
    fn arm_report(&self) {
        self.put(
            REPORT_QTD + QTD_TOKEN,
            TOKEN_ACTIVE
                | TOKEN_ERROR_COUNT_3
                | TOKEN_PID_IN
                | (REPORT_BYTES as u32) << TOKEN_BYTES_SHIFT,
        );
    }

    /// The report the keyboard sent, if one came, as keystrokes; then the qTD is re-armed.
    fn drain(&mut self, pending: &mut VecDeque<InputKey>) {
        let Some(keyboard) = self.keyboard.as_mut() else {
            return;
        };
        let token = unsafe { read_volatile(self.memory.add(REPORT_QTD + QTD_TOKEN).cast::<u32>()) };
        if token & TOKEN_ACTIVE != 0 {
            return;
        }
        if token & TOKEN_HALTED != 0 {
            // The keyboard stalled or went away: stop listening to it.
            self.keyboard = None;
            return;
        }
        let mut report = [0u8; REPORT_BYTES];
        unsafe {
            core::ptr::copy_nonoverlapping(
                self.memory.add(REPORT),
                report.as_mut_ptr(),
                REPORT_BYTES,
            )
        };
        let left = (token >> TOKEN_BYTES_SHIFT) & 0x7fff;
        if left == 0 {
            let now = time::now_ns();
            for (code, pressed) in keyboard.reports.changes(&report) {
                let typed = keyboard.keyboard.event(code, pressed);
                keyboard.typematic.event(code, pressed, typed, now);
                if let Some(key) = typed
                    && pending.len() < MAX_PENDING_KEYS
                {
                    pending.push_back(key);
                }
            }
        }
        self.arm_report();
    }
}

/// The interface number, IN endpoint number and its maximum packet of the first boot keyboard
/// interface in a configuration descriptor set.
fn boot_keyboard(configuration: &[u8]) -> Option<(u8, u8, u16)> {
    const LENGTH: usize = 0;
    const TYPE: usize = 1;
    const INTERFACE_NUMBER: usize = 2;
    const INTERFACE_CLASS: usize = 5;
    const ENDPOINT_ADDRESS: usize = 2;
    const ENDPOINT_ATTRIBUTES: usize = 3;
    const ENDPOINT_MAX_PACKET: usize = 4;
    const ENDPOINT_BYTES: usize = 7;
    const INTERFACE_BYTES: usize = 9;
    let mut keyboard_interface = None;
    let mut offset = 0;
    while offset + 2 <= configuration.len() {
        let length = configuration[offset + LENGTH] as usize;
        if length < 2 || offset + length > configuration.len() {
            return None;
        }
        let descriptor = &configuration[offset..offset + length];
        match descriptor[TYPE] {
            DESCRIPTOR_INTERFACE if length >= INTERFACE_BYTES => {
                keyboard_interface = (descriptor[INTERFACE_CLASS..INTERFACE_CLASS + 3]
                    == INTERFACE_BOOT_KEYBOARD)
                    .then_some(descriptor[INTERFACE_NUMBER]);
            }
            DESCRIPTOR_ENDPOINT if length >= ENDPOINT_BYTES => {
                let address = descriptor[ENDPOINT_ADDRESS];
                if let Some(interface) = keyboard_interface
                    && address & ENDPOINT_IN != 0
                    && descriptor[ENDPOINT_ATTRIBUTES] & ENDPOINT_TYPE_MASK == ENDPOINT_INTERRUPT
                {
                    let max_packet = u16::from_le_bytes([
                        descriptor[ENDPOINT_MAX_PACKET],
                        descriptor[ENDPOINT_MAX_PACKET + 1],
                    ]);
                    return Some((interface, address & ENDPOINT_NUMBER_MASK, max_packet));
                }
            }
            _ => {}
        }
        offset += length;
    }
    None
}

/// Finds the EHCI controllers and the boot keyboards on their root ports.
pub fn init() {
    let controllers = CONTROLLERS.get();
    for function in pci::scan_all_functions() {
        let class = pci::read32(function.device, function.function, REGISTER_CLASS) >> CLASS_SHIFT;
        if class == CLASS_EHCI
            && let Some(controller) = Controller::new(&function)
        {
            controllers.push(controller);
        }
    }
}

/// The next keystroke typed on a USB keyboard, or repeated by one held down. Repeats come only
/// once everything typed has been read, so they never get ahead of real keystrokes.
pub fn read_key() -> Option<InputKey> {
    let pending = PENDING.get();
    if pending.is_empty() {
        let controllers = CONTROLLERS.get();
        for controller in controllers.iter_mut() {
            controller.drain(pending);
        }
        if pending.is_empty() {
            let now = time::now_ns();
            pending.extend(controllers.iter_mut().filter_map(|controller| {
                controller
                    .keyboard
                    .as_mut()
                    .and_then(|keyboard| keyboard.typematic.due(now))
            }));
        }
    }
    pending.pop_front()
}

/// Stops the controllers before the OS takes over: their schedules are boot services memory.
pub fn shutdown() {
    for controller in CONTROLLERS.get().drain(..) {
        controller.stop();
    }
}
