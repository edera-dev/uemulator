//! USB 2.0 (`docs/plans/43-usb.md`): the EHCI host controller (`ehci.rs`) and the devices on its
//! ports, a HID keyboard and an absolute HID tablet (`hid.rs`). This file is the device side
//! every function shares: the default control pipe with the standard requests (USB 2.0 chapter
//! 9), the address and configuration, and the transactions a host controller hands a device.

pub(crate) mod ehci;
pub(crate) mod function;
pub(crate) mod hid;

#[cfg(freestanding)]
use crate::prelude::*;
use crate::snapshot::Snapshot;
use hid::HidFunction;

/// Token PIDs as an EHCI qTD names them (its PID code field).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Pid {
    Out,
    In,
    Setup,
}

/// How a device answered one transfer.
#[derive(Debug, PartialEq, Eq)]
pub(crate) enum Handshake {
    /// IN: the data (shorter than asked for is a short packet). OUT and SETUP: accepted, and
    /// the data is what was asked for, which the host counts as moved.
    Ack(Vec<u8>),
    /// Nothing to send yet (an interrupt endpoint with no new report): try again later.
    Nak,
    /// The request or the endpoint is not supported, or the endpoint is halted.
    Stall,
}

/// bmRequestType: direction bit, type field, recipient field.
const REQUEST_DEVICE_TO_HOST: u8 = 1 << 7;
const REQUEST_TYPE_MASK: u8 = 0b11 << 5;
const REQUEST_TYPE_STANDARD: u8 = 0 << 5;
const REQUEST_TYPE_CLASS: u8 = 1 << 5;
const REQUEST_RECIPIENT_MASK: u8 = 0b1_1111;
const REQUEST_RECIPIENT_INTERFACE: u8 = 1;
const REQUEST_RECIPIENT_ENDPOINT: u8 = 2;

/// Standard bRequest codes (USB 2.0 table 9-4).
const GET_STATUS: u8 = 0x00;
const CLEAR_FEATURE: u8 = 0x01;
const SET_FEATURE: u8 = 0x03;
const SET_ADDRESS: u8 = 0x05;
const GET_DESCRIPTOR: u8 = 0x06;
const GET_CONFIGURATION: u8 = 0x08;
const SET_CONFIGURATION: u8 = 0x09;
const GET_INTERFACE: u8 = 0x0a;
const SET_INTERFACE: u8 = 0x0b;

/// Descriptor types (table 9-5), and the HID class's (HID 1.11 section 7.1).
pub(crate) const DESCRIPTOR_DEVICE: u8 = 0x01;
pub(crate) const DESCRIPTOR_CONFIGURATION: u8 = 0x02;
pub(crate) const DESCRIPTOR_STRING: u8 = 0x03;
pub(crate) const DESCRIPTOR_INTERFACE: u8 = 0x04;
pub(crate) const DESCRIPTOR_ENDPOINT: u8 = 0x05;
const DESCRIPTOR_DEVICE_QUALIFIER: u8 = 0x06;
pub(crate) const DESCRIPTOR_HID: u8 = 0x21;
pub(crate) const DESCRIPTOR_REPORT: u8 = 0x22;

/// The highest device address a host may assign.
const MAX_ADDRESS: u16 = 127;
/// The one configuration every function here has.
pub(crate) const CONFIGURATION_VALUE: u8 = 1;
/// The default control pipe's maximum packet size; a high-speed device's must be 64.
pub(crate) const CONTROL_MAX_PACKET: u8 = 64;
/// bcdUSB 2.00.
pub(crate) const USB_2_0: u16 = 0x0200;
/// String descriptor 0: the one language, US English.
const LANGUAGE_US_ENGLISH: u16 = 0x0409;
/// The interrupt IN endpoint every function reports on.
pub(crate) const INTERRUPT_ENDPOINT: u8 = 1;

/// The 8 bytes of a SETUP packet.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Snapshot)]
#[snapshot(new)]
pub(crate) struct Setup {
    pub request_type: u8,
    pub request: u8,
    pub value: u16,
    pub index: u16,
    pub length: u16,
}

impl Setup {
    pub fn parse(bytes: &[u8]) -> Option<Setup> {
        let bytes: &[u8; 8] = bytes.get(..8)?.try_into().ok()?;
        Some(Setup {
            request_type: bytes[0],
            request: bytes[1],
            value: u16::from_le_bytes([bytes[2], bytes[3]]),
            index: u16::from_le_bytes([bytes[4], bytes[5]]),
            length: u16::from_le_bytes([bytes[6], bytes[7]]),
        })
    }

    fn device_to_host(&self) -> bool {
        self.request_type & REQUEST_DEVICE_TO_HOST != 0
    }
}

/// Where the default control pipe is in a control transfer: SETUP, then an optional data stage,
/// then a zero-length status stage the other way.
#[derive(Clone, Debug, PartialEq, Eq, Snapshot)]
#[snapshot(new)]
enum ControlStage {
    Idle,
    /// A device-to-host request: what the data stage sends, and how much of it has gone.
    DataIn {
        data: Vec<u8>,
        sent: usize,
    },
    /// A host-to-device request: the data stage's bytes so far; it runs at the status stage.
    DataOut {
        setup: Setup,
        received: Vec<u8>,
    },
    /// A request the device does not support: the SETUP was taken (a device never refuses
    /// one) and every stage after it stalls until the next SETUP (USB 2.0 section 8.5.3.4).
    Stalled,
}

/// A device on a root port: the chapter 9 state around one function.
#[derive(Snapshot)]
pub(crate) struct UsbDevice {
    address: u8,
    /// SET_ADDRESS takes effect after its status stage, which still goes to the old address.
    pending_address: Option<u8>,
    configuration: u8,
    control: ControlStage,
    /// ENDPOINT_HALT set on the interrupt endpoint (SET_FEATURE), until CLEAR_FEATURE.
    interrupt_halted: bool,
    /// The host asked the interrupt endpoint for a report since `stamp_interrupt_poll`.
    interrupt_polled: bool,
    /// When the host last asked: a driver is reading this device's input.
    last_interrupt_poll_ns: Option<u64>,
    pub function: HidFunction,
}

impl UsbDevice {
    pub fn new(function: HidFunction) -> Self {
        UsbDevice {
            address: 0,
            pending_address: None,
            configuration: 0,
            control: ControlStage::Idle,
            interrupt_halted: false,
            interrupt_polled: false,
            last_interrupt_poll_ns: None,
            function,
        }
    }

    /// A bus reset (the port's reset): back to the default address, unconfigured.
    pub fn reset(&mut self) {
        self.address = 0;
        self.pending_address = None;
        self.configuration = 0;
        self.control = ControlStage::Idle;
        self.interrupt_halted = false;
        self.interrupt_polled = false;
        self.last_interrupt_poll_ns = None;
        self.function.reset();
    }

    pub fn address(&self) -> u8 {
        self.address
    }

    /// SET_CONFIGURATION chose the function's configuration: a driver has it.
    pub fn configured(&self) -> bool {
        self.configuration != 0
    }

    /// Notes the time if the interrupt endpoint was polled since the last call. The host
    /// controller calls it after each walk of its schedules.
    pub fn stamp_interrupt_poll(&mut self, now: u64) {
        if core::mem::take(&mut self.interrupt_polled) {
            self.last_interrupt_poll_ns = Some(now);
        }
    }

    /// Whether a driver has polled the interrupt endpoint within `window_ns` of `now`.
    pub fn reading_input(&self, now: u64, window_ns: u64) -> bool {
        self.configured()
            && self
                .last_interrupt_poll_ns
                .is_some_and(|at| now.saturating_sub(at) <= window_ns)
    }

    /// One transfer (a qTD's worth) to `endpoint`: `data` is what an OUT or SETUP carries, and
    /// `length` how much an IN may return.
    pub fn transfer(&mut self, pid: Pid, endpoint: u8, data: &[u8], length: usize) -> Handshake {
        match (endpoint, pid) {
            (0, Pid::Setup) => self.setup(data),
            (0, Pid::In) => self.control_in(length),
            (0, Pid::Out) => self.control_out(data),
            (INTERRUPT_ENDPOINT, Pid::In) if self.configured() && !self.interrupt_halted => {
                self.interrupt_polled = true;
                match self.function.interrupt_report() {
                    Some(mut report) => {
                        report.truncate(length);
                        Handshake::Ack(report)
                    }
                    None => Handshake::Nak,
                }
            }
            _ => Handshake::Stall,
        }
    }

    fn setup(&mut self, data: &[u8]) -> Handshake {
        // A new SETUP abandons whatever transfer was under way (USB 2.0 section 8.5.3).
        self.control = ControlStage::Idle;
        let Some(setup) = Setup::parse(data) else {
            self.control = ControlStage::Stalled;
            return Handshake::Ack(data.to_vec());
        };
        if setup.device_to_host() {
            self.control = match self.request_in(&setup) {
                Some(mut reply) => {
                    reply.truncate(setup.length as usize);
                    ControlStage::DataIn {
                        data: reply,
                        sent: 0,
                    }
                }
                None => ControlStage::Stalled,
            };
        } else {
            self.control = ControlStage::DataOut {
                setup,
                received: Vec::new(),
            };
        }
        Handshake::Ack(data.to_vec())
    }

    fn control_in(&mut self, length: usize) -> Handshake {
        match &mut self.control {
            ControlStage::DataIn { data, sent } => {
                let end = (*sent + length).min(data.len());
                let chunk = data[*sent..end].to_vec();
                *sent = end;
                Handshake::Ack(chunk)
            }
            // The status stage of a host-to-device request: now it runs.
            ControlStage::DataOut { setup, received } => {
                let (setup, received) = (*setup, core::mem::take(received));
                self.control = ControlStage::Idle;
                if self.request_out(&setup, &received) {
                    if let Some(address) = self.pending_address.take() {
                        self.address = address;
                    }
                    Handshake::Ack(Vec::new())
                } else {
                    Handshake::Stall
                }
            }
            ControlStage::Idle | ControlStage::Stalled => Handshake::Stall,
        }
    }

    fn control_out(&mut self, data: &[u8]) -> Handshake {
        match &mut self.control {
            ControlStage::DataOut { setup, received } => {
                if received.len() + data.len() > setup.length as usize {
                    self.control = ControlStage::Stalled;
                    return Handshake::Stall;
                }
                received.extend_from_slice(data);
                Handshake::Ack(data.to_vec())
            }
            // The status stage of a device-to-host request.
            ControlStage::DataIn { .. } => {
                self.control = ControlStage::Idle;
                Handshake::Ack(Vec::new())
            }
            ControlStage::Idle | ControlStage::Stalled => Handshake::Stall,
        }
    }

    /// The data stage of a device-to-host request, or None to stall it.
    fn request_in(&mut self, setup: &Setup) -> Option<Vec<u8>> {
        let recipient = setup.request_type & REQUEST_RECIPIENT_MASK;
        match (setup.request_type & REQUEST_TYPE_MASK, setup.request) {
            (REQUEST_TYPE_STANDARD, GET_DESCRIPTOR) => {
                let [index, kind] = setup.value.to_le_bytes();
                if recipient == REQUEST_RECIPIENT_INTERFACE {
                    // The HID class descriptors are asked of the interface.
                    return self.function.class_descriptor(kind);
                }
                self.descriptor(kind, index)
            }
            (REQUEST_TYPE_STANDARD, GET_STATUS) => Some(vec![0, 0]),
            (REQUEST_TYPE_STANDARD, GET_CONFIGURATION) => Some(vec![self.configuration]),
            (REQUEST_TYPE_STANDARD, GET_INTERFACE) if self.configured() => Some(vec![0]),
            (REQUEST_TYPE_CLASS, _) if recipient == REQUEST_RECIPIENT_INTERFACE => {
                self.function.class_request_in(setup)
            }
            _ => None,
        }
    }

    /// A host-to-device request, once its data stage is in. False stalls it.
    fn request_out(&mut self, setup: &Setup, data: &[u8]) -> bool {
        let recipient = setup.request_type & REQUEST_RECIPIENT_MASK;
        match (setup.request_type & REQUEST_TYPE_MASK, setup.request) {
            (REQUEST_TYPE_STANDARD, SET_ADDRESS) if setup.value <= MAX_ADDRESS => {
                self.pending_address = Some(setup.value as u8);
                true
            }
            (REQUEST_TYPE_STANDARD, SET_CONFIGURATION)
                if setup.value == 0 || setup.value == CONFIGURATION_VALUE as u16 =>
            {
                self.configuration = setup.value as u8;
                self.interrupt_halted = false;
                true
            }
            (REQUEST_TYPE_STANDARD, SET_INTERFACE) => setup.value == 0,
            (REQUEST_TYPE_STANDARD, CLEAR_FEATURE | SET_FEATURE) => {
                if recipient == REQUEST_RECIPIENT_ENDPOINT
                    && setup.index as u8 & 0x0f == INTERRUPT_ENDPOINT
                {
                    self.interrupt_halted = setup.request == SET_FEATURE;
                }
                // Device remote wakeup and the rest: accepted, nothing to do.
                recipient <= REQUEST_RECIPIENT_ENDPOINT
            }
            (REQUEST_TYPE_CLASS, _) if recipient == REQUEST_RECIPIENT_INTERFACE => {
                self.function.class_request_out(setup, data)
            }
            _ => false,
        }
    }

    fn descriptor(&self, kind: u8, index: u8) -> Option<Vec<u8>> {
        let identity = self.function.identity();
        match kind {
            DESCRIPTOR_DEVICE => Some(device_descriptor(&identity)),
            DESCRIPTOR_CONFIGURATION if index == 0 => Some(self.function.configuration()),
            // A high-speed device must answer this: what it would be at full speed. Linux and
            // Windows both ask, and treat a stall as a full-speed-only device.
            DESCRIPTOR_DEVICE_QUALIFIER => Some(device_qualifier()),
            DESCRIPTOR_STRING => match index {
                0 => Some(string_descriptor_bytes(&LANGUAGE_US_ENGLISH.to_le_bytes())),
                STRING_MANUFACTURER => Some(string_descriptor(MANUFACTURER)),
                STRING_PRODUCT => Some(string_descriptor(identity.product)),
                STRING_SERIAL => Some(string_descriptor(identity.serial)),
                _ => None,
            },
            _ => None,
        }
    }
}

/// What tells one function from another in its descriptors.
pub(crate) struct Identity {
    pub product_id: u16,
    pub product: &'static str,
    pub serial: &'static str,
}

/// pid.codes, the open-source vendor ID; its product IDs 0001h-0FFFh are free for testing,
/// which is what these devices are as far as anyone's driver database goes.
const VENDOR_ID: u16 = 0x1209;
const DEVICE_RELEASE: u16 = 0x0100;
const MANUFACTURER: &str = "uemulator";
const STRING_MANUFACTURER: u8 = 1;
const STRING_PRODUCT: u8 = 2;
/// Windows keys a device's settings by its serial number; without one they follow the port.
const STRING_SERIAL: u8 = 3;
const DEVICE_DESCRIPTOR_BYTES: u8 = 18;
const DEVICE_QUALIFIER_BYTES: u8 = 10;
/// The class is given per interface.
const CLASS_PER_INTERFACE: u8 = 0;

fn device_descriptor(identity: &Identity) -> Vec<u8> {
    let mut bytes = vec![DEVICE_DESCRIPTOR_BYTES, DESCRIPTOR_DEVICE];
    bytes.extend_from_slice(&USB_2_0.to_le_bytes());
    bytes.extend_from_slice(&[CLASS_PER_INTERFACE, 0, 0, CONTROL_MAX_PACKET]);
    bytes.extend_from_slice(&VENDOR_ID.to_le_bytes());
    bytes.extend_from_slice(&identity.product_id.to_le_bytes());
    bytes.extend_from_slice(&DEVICE_RELEASE.to_le_bytes());
    bytes.extend_from_slice(&[STRING_MANUFACTURER, STRING_PRODUCT, STRING_SERIAL, 1]);
    bytes
}

fn device_qualifier() -> Vec<u8> {
    let mut bytes = vec![DEVICE_QUALIFIER_BYTES, DESCRIPTOR_DEVICE_QUALIFIER];
    bytes.extend_from_slice(&USB_2_0.to_le_bytes());
    bytes.extend_from_slice(&[CLASS_PER_INTERFACE, 0, 0, CONTROL_MAX_PACKET, 1, 0]);
    bytes
}

fn string_descriptor(text: &str) -> Vec<u8> {
    let units: Vec<u8> = text.encode_utf16().flat_map(u16::to_le_bytes).collect();
    string_descriptor_bytes(&units)
}

fn string_descriptor_bytes(payload: &[u8]) -> Vec<u8> {
    let mut bytes = vec![(payload.len() + 2) as u8, DESCRIPTOR_STRING];
    bytes.extend_from_slice(payload);
    bytes
}

#[cfg(test)]
mod tests;
