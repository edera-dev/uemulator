//! The HID functions (HID 1.11): a boot-protocol keyboard and an absolute tablet. Both report
//! on interrupt IN endpoint 1 and queue a report for every change the host makes, so a key
//! pressed and released between two polls still reaches the guest as two reports.

use crate::display::{
    ABS_X, ABS_Y, BTN_LEFT, BTN_MIDDLE, BTN_RIGHT, EV_ABS, EV_KEY, EV_REL, InputEvent,
    KEY_CODE_MAX, REL_WHEEL, linux_key_for_usb_usage,
};
#[cfg(freestanding)]
use crate::prelude::*;
use crate::snapshot::Snapshot;
use alloc::collections::VecDeque;

use super::{
    CONFIGURATION_VALUE, DESCRIPTOR_CONFIGURATION, DESCRIPTOR_ENDPOINT, DESCRIPTOR_HID,
    DESCRIPTOR_INTERFACE, DESCRIPTOR_REPORT, INTERRUPT_ENDPOINT, Identity, Setup,
};

/// HID class requests (HID 1.11 section 7.2).
const GET_REPORT: u8 = 0x01;
const GET_IDLE: u8 = 0x02;
const GET_PROTOCOL: u8 = 0x03;
const SET_REPORT: u8 = 0x09;
const SET_IDLE: u8 = 0x0a;
const SET_PROTOCOL: u8 = 0x0b;

const CLASS_HID: u8 = 0x03;
const SUBCLASS_NONE: u8 = 0x00;
const SUBCLASS_BOOT: u8 = 0x01;
const PROTOCOL_NONE: u8 = 0x00;
const PROTOCOL_KEYBOARD: u8 = 0x01;
/// HID 1.11, the descriptor's bcdHID.
const HID_1_11: u16 = 0x0111;
const COUNTRY_NOT_LOCALIZED: u8 = 0;
/// bmAttributes: bus-powered (bit 7 is reserved and must be set), remote wakeup.
const CONFIGURATION_ATTRIBUTES: u8 = 0xa0;
/// bMaxPower in 2 mA units: 100 mA.
const CONFIGURATION_MAX_POWER: u8 = 50;
const CONFIGURATION_BYTES: u8 = 9;
const INTERFACE_BYTES: u8 = 9;
const HID_DESCRIPTOR_BYTES: u8 = 9;
const ENDPOINT_BYTES: u8 = 7;
const ENDPOINT_IN: u8 = 1 << 7;
const ENDPOINT_INTERRUPT: u8 = 0x03;
const INTERRUPT_MAX_PACKET: u16 = 8;
/// bInterval for a high-speed interrupt endpoint is 2^(n-1) microframes: 4 is every frame.
const INTERRUPT_INTERVAL: u8 = 4;
/// SET_PROTOCOL's values.
const PROTOCOL_BOOT: u8 = 0;
const PROTOCOL_REPORT: u8 = 1;
/// Reports waiting for the guest beyond this are dropped (it has stopped polling).
const REPORT_QUEUE_LIMIT: usize = 64;

/// HID 1.11 appendix B.1's boot keyboard: modifiers as eight bits, a reserved byte, then six
/// key usages; five LEDs out. The key array runs to usage FFh, past the appendix's 65h, so the
/// keys `linux_key_for_usb_usage` knows beyond it (the international and language keys) fit.
const KEYBOARD_REPORT_DESCRIPTOR: [u8; 65] = [
    0x05, 0x01, // Usage Page (Generic Desktop)
    0x09, 0x06, // Usage (Keyboard)
    0xa1, 0x01, // Collection (Application)
    0x05, 0x07, //   Usage Page (Keyboard)
    0x19, 0xe0, //   Usage Minimum (Left Control)
    0x29, 0xe7, //   Usage Maximum (Right GUI)
    0x15, 0x00, //   Logical Minimum (0)
    0x25, 0x01, //   Logical Maximum (1)
    0x75, 0x01, //   Report Size (1)
    0x95, 0x08, //   Report Count (8)
    0x81, 0x02, //   Input (Data, Variable, Absolute): the modifiers
    0x95, 0x01, //   Report Count (1)
    0x75, 0x08, //   Report Size (8)
    0x81, 0x01, //   Input (Constant): reserved
    0x95, 0x05, //   Report Count (5)
    0x75, 0x01, //   Report Size (1)
    0x05, 0x08, //   Usage Page (LEDs)
    0x19, 0x01, //   Usage Minimum (Num Lock)
    0x29, 0x05, //   Usage Maximum (Kana)
    0x91, 0x02, //   Output (Data, Variable, Absolute)
    0x95, 0x01, //   Report Count (1)
    0x75, 0x03, //   Report Size (3)
    0x91, 0x01, //   Output (Constant): padding
    0x95, 0x06, //   Report Count (6)
    0x75, 0x08, //   Report Size (8)
    0x15, 0x00, //   Logical Minimum (0)
    0x26, 0xff, 0x00, // Logical Maximum (255)
    0x05, 0x07, //   Usage Page (Keyboard)
    0x19, 0x00, //   Usage Minimum (0)
    0x2a, 0xff, 0x00, // Usage Maximum (255)
    0x81, 0x00, //   Input (Data, Array): the keys
    0xc0, // End Collection
];

/// Three buttons, absolute X and Y over 0..7FFFh (the range the host's pointer is already
/// scaled to, `POINTER_AXIS_MAX`), and a relative wheel: 6-byte reports. Windows' `mouhid` reads
/// absolute axes as `MOUSE_MOVE_ABSOLUTE` and maps 0..7FFFh onto the whole screen.
const TABLET_REPORT_DESCRIPTOR: [u8; 74] = [
    0x05, 0x01, // Usage Page (Generic Desktop)
    0x09, 0x02, // Usage (Mouse)
    0xa1, 0x01, // Collection (Application)
    0x09, 0x01, //   Usage (Pointer)
    0xa1, 0x00, //   Collection (Physical)
    0x05, 0x09, //     Usage Page (Button)
    0x19, 0x01, //     Usage Minimum (1)
    0x29, 0x03, //     Usage Maximum (3)
    0x15, 0x00, //     Logical Minimum (0)
    0x25, 0x01, //     Logical Maximum (1)
    0x95, 0x03, //     Report Count (3)
    0x75, 0x01, //     Report Size (1)
    0x81, 0x02, //     Input (Data, Variable, Absolute)
    0x95, 0x01, //     Report Count (1)
    0x75, 0x05, //     Report Size (5)
    0x81, 0x01, //     Input (Constant): padding
    0x05, 0x01, //     Usage Page (Generic Desktop)
    0x09, 0x30, //     Usage (X)
    0x09, 0x31, //     Usage (Y)
    0x15, 0x00, //     Logical Minimum (0)
    0x26, 0xff, 0x7f, // Logical Maximum (7FFFh)
    0x35, 0x00, //     Physical Minimum (0)
    0x46, 0xff, 0x7f, // Physical Maximum (7FFFh)
    0x75, 0x10, //     Report Size (16)
    0x95, 0x02, //     Report Count (2)
    0x81, 0x02, //     Input (Data, Variable, Absolute)
    0x05, 0x01, //     Usage Page (Generic Desktop)
    0x09, 0x38, //     Usage (Wheel)
    0x15, 0x81, //     Logical Minimum (-127)
    0x25, 0x7f, //     Logical Maximum (127)
    0x35, 0x00, //     Physical Minimum (0)
    0x45, 0x00, //     Physical Maximum (0)
    0x75, 0x08, //     Report Size (8)
    0x95, 0x01, //     Report Count (1)
    0x81, 0x06, //     Input (Data, Variable, Relative)
    0xc0, //   End Collection
    0xc0, // End Collection
];

/// Modifier usages E0h-E7h are bits 0-7 of the report's first byte, not entries in its array.
const FIRST_MODIFIER_USAGE: u16 = 0xe0;
const LAST_MODIFIER_USAGE: u16 = 0xe7;
const KEYBOARD_REPORT_KEYS: usize = 6;
/// Every key slot holding this says more keys are down than a report can list.
pub(super) const USAGE_ROLLOVER: u8 = 0x01;

const TABLET_BUTTON_LEFT: u8 = 1 << 0;
const TABLET_BUTTON_RIGHT: u8 = 1 << 1;
const TABLET_BUTTON_MIDDLE: u8 = 1 << 2;

/// The USB HID usage of a Linux key code: the first usage `linux_key_for_usb_usage` maps to it
/// (two usages give the backslash key; the first is the US one).
pub(super) fn usage_for_linux_key(code: u16) -> Option<u16> {
    (0..=LAST_MODIFIER_USAGE).find(|&usage| linux_key_for_usb_usage(usage) == Some(code))
}

#[derive(Snapshot)]
#[snapshot(new)]
pub(crate) struct Keyboard {
    modifiers: u8,
    /// Keys held, in the order they went down.
    keys: Vec<u8>,
    reports: VecDeque<[u8; 8]>,
    protocol: u8,
    idle: u8,
}

impl Keyboard {
    fn report(&self) -> [u8; 8] {
        let mut report = [0u8; 8];
        report[0] = self.modifiers;
        if self.keys.len() > KEYBOARD_REPORT_KEYS {
            report[2..].fill(USAGE_ROLLOVER);
        } else {
            report[2..2 + self.keys.len()].copy_from_slice(&self.keys);
        }
        report
    }

    fn key(&mut self, code: u16, pressed: bool) {
        let Some(usage) = usage_for_linux_key(code) else {
            return;
        };
        let changed = if (FIRST_MODIFIER_USAGE..=LAST_MODIFIER_USAGE).contains(&usage) {
            let bit = 1 << (usage - FIRST_MODIFIER_USAGE);
            let before = self.modifiers;
            if pressed {
                self.modifiers |= bit;
            } else {
                self.modifiers &= !bit;
            }
            before != self.modifiers
        } else {
            let usage = usage as u8;
            let held = self.keys.iter().position(|&key| key == usage);
            match (pressed, held) {
                (true, None) => {
                    self.keys.push(usage);
                    true
                }
                (false, Some(at)) => {
                    self.keys.remove(at);
                    true
                }
                _ => false,
            }
        };
        if changed && self.reports.len() < REPORT_QUEUE_LIMIT {
            let report = self.report();
            self.reports.push_back(report);
        }
    }
}

#[derive(Snapshot)]
#[snapshot(new)]
pub(crate) struct Tablet {
    buttons: u8,
    x: u16,
    y: u16,
    reports: VecDeque<[u8; 6]>,
    protocol: u8,
    idle: u8,
}

impl Tablet {
    fn report(&self, wheel: i8) -> [u8; 6] {
        let [x_low, x_high] = self.x.to_le_bytes();
        let [y_low, y_high] = self.y.to_le_bytes();
        [self.buttons, x_low, x_high, y_low, y_high, wheel as u8]
    }

    fn batch(&mut self, events: &[InputEvent]) {
        let mut wheel = 0i32;
        for event in events {
            match (event.kind, event.code) {
                (EV_ABS, ABS_X) => self.x = event.value as u16,
                (EV_ABS, ABS_Y) => self.y = event.value as u16,
                (EV_REL, REL_WHEEL) => wheel += event.value as i32,
                (EV_KEY, code) => {
                    let bit = match code {
                        BTN_LEFT => TABLET_BUTTON_LEFT,
                        BTN_RIGHT => TABLET_BUTTON_RIGHT,
                        BTN_MIDDLE => TABLET_BUTTON_MIDDLE,
                        _ => 0,
                    };
                    if event.value != 0 {
                        self.buttons |= bit;
                    } else {
                        self.buttons &= !bit;
                    }
                }
                _ => {}
            }
        }
        // A report's wheel is a signed byte; a bigger spin goes out over several.
        loop {
            let step = wheel.clamp(i8::MIN as i32 + 1, i8::MAX as i32);
            wheel -= step;
            let report = self.report(step as i8);
            // A move replaces a waiting move-only report, as the host's queue does, so a
            // guest that polls slowly gets where the pointer is now, not where it was.
            if step == 0
                && let Some(last) = self.reports.back_mut()
                && last[0] == report[0]
                && last[5] == 0
            {
                *last = report;
            } else if self.reports.len() < REPORT_QUEUE_LIMIT {
                self.reports.push_back(report);
            }
            if wheel == 0 {
                break;
            }
        }
    }
}

/// The function behind a device's interface.
#[derive(Snapshot)]
#[snapshot(new)]
pub(crate) enum HidFunction {
    Keyboard(Keyboard),
    Tablet(Tablet),
}

impl HidFunction {
    pub fn keyboard() -> Self {
        HidFunction::Keyboard(Keyboard {
            modifiers: 0,
            keys: Vec::new(),
            reports: VecDeque::new(),
            protocol: PROTOCOL_REPORT,
            idle: 0,
        })
    }

    pub fn tablet() -> Self {
        HidFunction::Tablet(Tablet {
            buttons: 0,
            x: 0,
            y: 0,
            reports: VecDeque::new(),
            protocol: PROTOCOL_REPORT,
            idle: 0,
        })
    }

    /// Back to power-on: nothing held, nothing queued.
    pub fn reset(&mut self) {
        *self = match self {
            HidFunction::Keyboard(_) => HidFunction::keyboard(),
            HidFunction::Tablet(_) => HidFunction::tablet(),
        };
    }

    pub fn identity(&self) -> Identity {
        match self {
            HidFunction::Keyboard(_) => Identity {
                product_id: 0x0001,
                product: "USB keyboard",
                serial: "1",
            },
            HidFunction::Tablet(_) => Identity {
                product_id: 0x0002,
                product: "USB tablet",
                serial: "2",
            },
        }
    }

    pub fn is_keyboard(&self) -> bool {
        matches!(self, HidFunction::Keyboard(_))
    }

    /// A key from the host, by Linux key code. Only for the keyboard.
    pub fn key(&mut self, code: u16, pressed: bool) {
        if let HidFunction::Keyboard(keyboard) = self
            && code <= KEY_CODE_MAX
        {
            keyboard.key(code, pressed);
        }
    }

    /// One batch of tablet events from the host. Only for the tablet.
    pub fn tablet_batch(&mut self, events: &[InputEvent]) {
        if let HidFunction::Tablet(tablet) = self {
            tablet.batch(events);
        }
    }

    /// Reports waiting for the host.
    pub fn backlog(&self) -> usize {
        match self {
            HidFunction::Keyboard(keyboard) => keyboard.reports.len(),
            HidFunction::Tablet(tablet) => tablet.reports.len(),
        }
    }

    pub fn interrupt_report(&mut self) -> Option<Vec<u8>> {
        match self {
            HidFunction::Keyboard(keyboard) => keyboard.reports.pop_front().map(|r| r.to_vec()),
            HidFunction::Tablet(tablet) => tablet.reports.pop_front().map(|r| r.to_vec()),
        }
    }

    fn report_descriptor(&self) -> &'static [u8] {
        match self {
            HidFunction::Keyboard(_) => &KEYBOARD_REPORT_DESCRIPTOR,
            HidFunction::Tablet(_) => &TABLET_REPORT_DESCRIPTOR,
        }
    }

    fn hid_descriptor(&self) -> Vec<u8> {
        let mut bytes = vec![HID_DESCRIPTOR_BYTES, DESCRIPTOR_HID];
        bytes.extend_from_slice(&HID_1_11.to_le_bytes());
        bytes.extend_from_slice(&[COUNTRY_NOT_LOCALIZED, 1, DESCRIPTOR_REPORT]);
        bytes.extend_from_slice(&(self.report_descriptor().len() as u16).to_le_bytes());
        bytes
    }

    /// The configuration descriptor with its interface, HID and endpoint descriptors after it.
    pub fn configuration(&self) -> Vec<u8> {
        let (subclass, protocol) = match self {
            HidFunction::Keyboard(_) => (SUBCLASS_BOOT, PROTOCOL_KEYBOARD),
            // Not a boot mouse: a boot mouse reports relative movement.
            HidFunction::Tablet(_) => (SUBCLASS_NONE, PROTOCOL_NONE),
        };
        let total =
            (CONFIGURATION_BYTES + INTERFACE_BYTES + HID_DESCRIPTOR_BYTES + ENDPOINT_BYTES) as u16;
        let mut bytes = vec![CONFIGURATION_BYTES, DESCRIPTOR_CONFIGURATION];
        bytes.extend_from_slice(&total.to_le_bytes());
        bytes.extend_from_slice(&[
            1,
            CONFIGURATION_VALUE,
            0,
            CONFIGURATION_ATTRIBUTES,
            CONFIGURATION_MAX_POWER,
        ]);
        bytes.extend_from_slice(&[
            INTERFACE_BYTES,
            DESCRIPTOR_INTERFACE,
            0,
            0,
            1,
            CLASS_HID,
            subclass,
            protocol,
            0,
        ]);
        bytes.extend(self.hid_descriptor());
        bytes.extend_from_slice(&[
            ENDPOINT_BYTES,
            DESCRIPTOR_ENDPOINT,
            ENDPOINT_IN | INTERRUPT_ENDPOINT,
            ENDPOINT_INTERRUPT,
        ]);
        bytes.extend_from_slice(&INTERRUPT_MAX_PACKET.to_le_bytes());
        bytes.push(INTERRUPT_INTERVAL);
        bytes
    }

    /// GET_DESCRIPTOR asked of the interface: the HID descriptor or the report descriptor.
    pub fn class_descriptor(&self, kind: u8) -> Option<Vec<u8>> {
        match kind {
            DESCRIPTOR_HID => Some(self.hid_descriptor()),
            DESCRIPTOR_REPORT => Some(self.report_descriptor().to_vec()),
            _ => None,
        }
    }

    fn settings(&mut self) -> (&mut u8, &mut u8) {
        match self {
            HidFunction::Keyboard(keyboard) => (&mut keyboard.protocol, &mut keyboard.idle),
            HidFunction::Tablet(tablet) => (&mut tablet.protocol, &mut tablet.idle),
        }
    }

    pub fn class_request_in(&mut self, setup: &Setup) -> Option<Vec<u8>> {
        match setup.request {
            // The state as it is now, without taking a queued report.
            GET_REPORT => Some(match self {
                HidFunction::Keyboard(keyboard) => keyboard.report().to_vec(),
                HidFunction::Tablet(tablet) => tablet.report(0).to_vec(),
            }),
            GET_IDLE => Some(vec![*self.settings().1]),
            GET_PROTOCOL => Some(vec![*self.settings().0]),
            _ => None,
        }
    }

    pub fn class_request_out(&mut self, setup: &Setup, _data: &[u8]) -> bool {
        match setup.request {
            // The keyboard's LEDs: nothing on the host shows them.
            SET_REPORT => true,
            // The upper byte is the idle rate, in 4 ms units. Reports go out on change only,
            // which is what a rate of 0 asks for and what every driver here sets.
            SET_IDLE => {
                *self.settings().1 = (setup.value >> 8) as u8;
                true
            }
            SET_PROTOCOL if [PROTOCOL_BOOT, PROTOCOL_REPORT].contains(&(setup.value as u8)) => {
                // The boot keyboard report is the report protocol's report, so both are one.
                *self.settings().0 = setup.value as u8;
                true
            }
            _ => false,
        }
    }
}
