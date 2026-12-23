use super::hid::HidFunction;
use super::*;
use crate::display::{
    ABS_X, ABS_Y, BTN_LEFT, EV_ABS, EV_KEY, EV_REL, EV_SYN, InputEvent, REL_WHEEL,
};

/// Linux key codes the tests press.
const KEY_A: u16 = 30;
const KEY_B: u16 = 48;
const KEY_LEFTSHIFT: u16 = 42;
const KEY_ENTER: u16 = 28;
/// Their HID usages.
const USAGE_A: u8 = 0x04;
const USAGE_B: u8 = 0x05;
const USAGE_ENTER: u8 = 0x28;
const MODIFIER_LEFT_SHIFT: u8 = 1 << 1;

fn setup_bytes(request_type: u8, request: u8, value: u16, index: u16, length: u16) -> Vec<u8> {
    let mut bytes = vec![request_type, request];
    bytes.extend_from_slice(&value.to_le_bytes());
    bytes.extend_from_slice(&index.to_le_bytes());
    bytes.extend_from_slice(&length.to_le_bytes());
    bytes
}

/// A whole device-to-host control transfer: the data stage in 64-byte packets, then status.
fn control_in(
    device: &mut UsbDevice,
    request_type: u8,
    request: u8,
    value: u16,
    index: u16,
    length: u16,
) -> Option<Vec<u8>> {
    let setup = setup_bytes(
        REQUEST_DEVICE_TO_HOST | request_type,
        request,
        value,
        index,
        length,
    );
    if device.transfer(Pid::Setup, 0, &setup, 8) == Handshake::Stall {
        return None;
    }
    let mut data = Vec::new();
    loop {
        match device.transfer(Pid::In, 0, &[], CONTROL_MAX_PACKET as usize) {
            Handshake::Ack(chunk) => {
                let short = chunk.len() < CONTROL_MAX_PACKET as usize;
                data.extend(chunk);
                if short || data.len() >= length as usize {
                    break;
                }
            }
            _ => return None,
        }
    }
    assert_eq!(
        device.transfer(Pid::Out, 0, &[], 0),
        Handshake::Ack(Vec::new())
    );
    Some(data)
}

/// A host-to-device control transfer with no data stage. False if it stalled.
fn control_out(
    device: &mut UsbDevice,
    request_type: u8,
    request: u8,
    value: u16,
    index: u16,
) -> bool {
    let setup = setup_bytes(request_type, request, value, index, 0);
    assert_eq!(
        device.transfer(Pid::Setup, 0, &setup, 8),
        Handshake::Ack(setup.clone())
    );
    device.transfer(Pid::In, 0, &[], 0) == Handshake::Ack(Vec::new())
}

fn configured(function: HidFunction) -> UsbDevice {
    let mut device = UsbDevice::new(function);
    assert!(control_out(&mut device, 0, SET_ADDRESS, 3, 0));
    assert!(control_out(
        &mut device,
        0,
        SET_CONFIGURATION,
        CONFIGURATION_VALUE as u16,
        0
    ));
    device
}

fn key(code: u16, value: u32) -> InputEvent {
    InputEvent {
        kind: EV_KEY,
        code,
        value,
    }
}

fn report(device: &mut UsbDevice) -> Option<Vec<u8>> {
    match device.transfer(Pid::In, INTERRUPT_ENDPOINT, &[], 8) {
        Handshake::Ack(report) => Some(report),
        Handshake::Nak => None,
        Handshake::Stall => panic!("interrupt endpoint stalled"),
    }
}

#[test]
fn a_device_answers_its_descriptor_at_address_0_then_moves_to_the_one_it_is_given() {
    let mut device = UsbDevice::new(HidFunction::keyboard());
    // Hosts read the first 8 bytes for bMaxPacketSize0 before anything else.
    let head = control_in(
        &mut device,
        0,
        GET_DESCRIPTOR,
        (DESCRIPTOR_DEVICE as u16) << 8,
        0,
        8,
    )
    .unwrap();
    assert_eq!(
        head,
        [
            18,
            DESCRIPTOR_DEVICE,
            0x00,
            0x02,
            0,
            0,
            0,
            CONTROL_MAX_PACKET
        ]
    );
    let setup = setup_bytes(0, SET_ADDRESS, 7, 0, 0);
    device.transfer(Pid::Setup, 0, &setup, 8);
    assert_eq!(
        device.address(),
        0,
        "the status stage still goes to address 0"
    );
    assert_eq!(
        device.transfer(Pid::In, 0, &[], 0),
        Handshake::Ack(Vec::new())
    );
    assert_eq!(device.address(), 7);
    let full = control_in(
        &mut device,
        0,
        GET_DESCRIPTOR,
        (DESCRIPTOR_DEVICE as u16) << 8,
        0,
        18,
    )
    .unwrap();
    assert_eq!(full.len(), 18);
    assert_eq!(u16::from_le_bytes([full[8], full[9]]), VENDOR_ID);
}

#[test]
fn the_configuration_descriptor_is_cut_to_the_length_asked_and_whole_when_asked_for_all() {
    let mut device = UsbDevice::new(HidFunction::tablet());
    let value = (DESCRIPTOR_CONFIGURATION as u16) << 8;
    let head = control_in(&mut device, 0, GET_DESCRIPTOR, value, 0, 9).unwrap();
    let total = u16::from_le_bytes([head[2], head[3]]);
    assert_eq!(head.len(), 9);
    let all = control_in(&mut device, 0, GET_DESCRIPTOR, value, 0, 255).unwrap();
    assert_eq!(all.len(), total as usize);
    // The interface, HID and endpoint descriptors follow, in that order.
    assert_eq!(all[10], DESCRIPTOR_INTERFACE);
    assert_eq!(all[19], DESCRIPTOR_HID);
    assert_eq!(all[28], DESCRIPTOR_ENDPOINT);
    assert_eq!(all[29], 0x80 | INTERRUPT_ENDPOINT);
}

#[test]
fn a_high_speed_device_answers_the_device_qualifier_and_its_strings() {
    let mut device = UsbDevice::new(HidFunction::keyboard());
    let qualifier = control_in(
        &mut device,
        0,
        GET_DESCRIPTOR,
        (DESCRIPTOR_DEVICE_QUALIFIER as u16) << 8,
        0,
        10,
    )
    .unwrap();
    assert_eq!(qualifier[..2], [10, DESCRIPTOR_DEVICE_QUALIFIER]);
    let languages = control_in(
        &mut device,
        0,
        GET_DESCRIPTOR,
        (DESCRIPTOR_STRING as u16) << 8,
        0,
        255,
    )
    .unwrap();
    assert_eq!(languages, [4, DESCRIPTOR_STRING, 0x09, 0x04]);
    let product = control_in(
        &mut device,
        0,
        GET_DESCRIPTOR,
        (DESCRIPTOR_STRING as u16) << 8 | STRING_PRODUCT as u16,
        LANGUAGE_US_ENGLISH,
        255,
    )
    .unwrap();
    let text: Vec<u16> = product[2..]
        .chunks(2)
        .map(|unit| u16::from_le_bytes([unit[0], unit[1]]))
        .collect();
    assert_eq!(String::from_utf16(&text).unwrap(), "USB keyboard");
}

#[test]
fn an_unknown_request_or_descriptor_stalls_and_the_next_setup_recovers() {
    let mut device = UsbDevice::new(HidFunction::keyboard());
    assert_eq!(
        control_in(&mut device, 0, GET_DESCRIPTOR, 0x0f << 8, 0, 8),
        None
    );
    assert!(!control_out(&mut device, 0, 0x42, 0, 0));
    assert!(control_in(&mut device, 0, GET_STATUS, 0, 0, 2).is_some());
}

#[test]
fn the_report_descriptors_are_what_the_hid_descriptor_says() {
    for function in [HidFunction::keyboard(), HidFunction::tablet()] {
        let mut device = UsbDevice::new(function);
        let interface = REQUEST_RECIPIENT_INTERFACE;
        let hid = control_in(
            &mut device,
            interface,
            GET_DESCRIPTOR,
            (DESCRIPTOR_HID as u16) << 8,
            0,
            9,
        )
        .unwrap();
        let length = u16::from_le_bytes([hid[7], hid[8]]);
        let report = control_in(
            &mut device,
            interface,
            GET_DESCRIPTOR,
            (DESCRIPTOR_REPORT as u16) << 8,
            0,
            length,
        )
        .unwrap();
        assert_eq!(report.len(), length as usize);
        assert_eq!(*report.last().unwrap(), 0xc0, "ends its collection");
    }
}

#[test]
fn an_unconfigured_device_stalls_its_interrupt_endpoint() {
    let mut device = UsbDevice::new(HidFunction::keyboard());
    device.function.key(KEY_A, true);
    assert_eq!(
        device.transfer(Pid::In, INTERRUPT_ENDPOINT, &[], 8),
        Handshake::Stall
    );
    assert!(!device.configured());
}

#[test]
fn the_keyboard_reports_each_press_and_release_and_naks_when_nothing_changed() {
    let mut device = configured(HidFunction::keyboard());
    assert_eq!(report(&mut device), None);
    device.function.key(KEY_LEFTSHIFT, true);
    device.function.key(KEY_A, true);
    device.function.key(KEY_A, false);
    device.function.key(KEY_LEFTSHIFT, false);
    assert_eq!(
        report(&mut device).unwrap(),
        [MODIFIER_LEFT_SHIFT, 0, 0, 0, 0, 0, 0, 0]
    );
    assert_eq!(
        report(&mut device).unwrap(),
        [MODIFIER_LEFT_SHIFT, 0, USAGE_A, 0, 0, 0, 0, 0]
    );
    assert_eq!(
        report(&mut device).unwrap(),
        [MODIFIER_LEFT_SHIFT, 0, 0, 0, 0, 0, 0, 0]
    );
    assert_eq!(report(&mut device).unwrap(), [0; 8]);
    assert_eq!(report(&mut device), None);
}

#[test]
fn the_keyboard_lists_held_keys_in_order_and_rolls_over_past_six() {
    let mut device = configured(HidFunction::keyboard());
    device.function.key(KEY_A, true);
    device.function.key(KEY_B, true);
    device.function.key(KEY_A, true);
    device.function.key(KEY_ENTER, true);
    let reports: Vec<_> = core::iter::from_fn(|| report(&mut device)).collect();
    assert_eq!(reports.len(), 3, "a repeated press changes nothing");
    assert_eq!(reports[2][2..5], [USAGE_A, USAGE_B, USAGE_ENTER]);
    // Usages 0x06.. are c, d, e, f, g: Linux 46, 32, 18, 33, 34.
    for code in [46, 32, 18, 33] {
        device.function.key(code, true);
    }
    let last = core::iter::from_fn(|| report(&mut device)).last().unwrap();
    assert_eq!(last[2..], [super::hid::USAGE_ROLLOVER; 6]);
}

#[test]
fn every_linux_key_the_host_maps_from_a_usage_maps_back_to_that_usage() {
    for usage in 0..=0xe7u16 {
        if let Some(code) = crate::display::linux_key_for_usb_usage(usage) {
            let back = super::hid::usage_for_linux_key(code).unwrap();
            assert_eq!(
                crate::display::linux_key_for_usb_usage(back),
                Some(code),
                "usage {usage:#x}"
            );
        }
    }
}

#[test]
fn the_tablet_reports_absolute_positions_buttons_and_the_wheel() {
    let mut device = configured(HidFunction::tablet());
    device.function.tablet_batch(&[
        InputEvent {
            kind: EV_ABS,
            code: ABS_X,
            value: 0x1234,
        },
        InputEvent {
            kind: EV_ABS,
            code: ABS_Y,
            value: 0x7fff,
        },
        InputEvent {
            kind: EV_SYN,
            code: 0,
            value: 0,
        },
    ]);
    device.function.tablet_batch(&[
        key(BTN_LEFT, 1),
        InputEvent {
            kind: EV_SYN,
            code: 0,
            value: 0,
        },
    ]);
    device.function.tablet_batch(&[InputEvent {
        kind: EV_REL,
        code: REL_WHEEL,
        value: (-1i32) as u32,
    }]);
    assert_eq!(report(&mut device).unwrap(), [0, 0x34, 0x12, 0xff, 0x7f, 0]);
    assert_eq!(report(&mut device).unwrap(), [1, 0x34, 0x12, 0xff, 0x7f, 0]);
    assert_eq!(
        report(&mut device).unwrap(),
        [1, 0x34, 0x12, 0xff, 0x7f, 0xff]
    );
    assert_eq!(report(&mut device), None);
}

#[test]
fn tablet_moves_waiting_for_the_guest_collapse_into_the_latest() {
    let mut device = configured(HidFunction::tablet());
    for x in [10, 20, 30] {
        device.function.tablet_batch(&[InputEvent {
            kind: EV_ABS,
            code: ABS_X,
            value: x,
        }]);
    }
    assert_eq!(report(&mut device).unwrap()[1], 30);
    assert_eq!(report(&mut device), None);
}

#[test]
fn a_halted_interrupt_endpoint_stalls_until_cleared() {
    const ENDPOINT_HALT: u16 = 0;
    let mut device = configured(HidFunction::keyboard());
    let endpoint = REQUEST_RECIPIENT_ENDPOINT;
    assert!(control_out(
        &mut device,
        endpoint,
        SET_FEATURE,
        ENDPOINT_HALT,
        0x80 | INTERRUPT_ENDPOINT as u16
    ));
    assert_eq!(
        device.transfer(Pid::In, INTERRUPT_ENDPOINT, &[], 8),
        Handshake::Stall
    );
    assert!(control_out(
        &mut device,
        endpoint,
        CLEAR_FEATURE,
        ENDPOINT_HALT,
        0x80 | INTERRUPT_ENDPOINT as u16
    ));
    assert_eq!(
        device.transfer(Pid::In, INTERRUPT_ENDPOINT, &[], 8),
        Handshake::Nak
    );
}

#[test]
fn a_bus_reset_forgets_the_address_configuration_and_held_keys() {
    let mut device = configured(HidFunction::keyboard());
    device.function.key(KEY_A, true);
    device.reset();
    assert_eq!(device.address(), 0);
    assert!(!device.configured());
    assert!(control_out(
        &mut device,
        0,
        SET_CONFIGURATION,
        CONFIGURATION_VALUE as u16,
        0
    ));
    assert_eq!(report(&mut device), None);
}

#[test]
fn hid_class_requests_keep_idle_and_protocol() {
    const SET_IDLE: u8 = 0x0a;
    const GET_IDLE: u8 = 0x02;
    const SET_PROTOCOL: u8 = 0x0b;
    const GET_PROTOCOL: u8 = 0x03;
    let class_interface = REQUEST_TYPE_CLASS | REQUEST_RECIPIENT_INTERFACE;
    let mut device = configured(HidFunction::keyboard());
    assert!(control_out(
        &mut device,
        class_interface,
        SET_IDLE,
        0x7d << 8,
        0
    ));
    assert_eq!(
        control_in(&mut device, class_interface, GET_IDLE, 0, 0, 1).unwrap(),
        [0x7d]
    );
    assert!(control_out(
        &mut device,
        class_interface,
        SET_PROTOCOL,
        0,
        0
    ));
    assert_eq!(
        control_in(&mut device, class_interface, GET_PROTOCOL, 0, 0, 1).unwrap(),
        [0]
    );
    assert!(!control_out(
        &mut device,
        class_interface,
        SET_PROTOCOL,
        2,
        0
    ));
}

/// More data than wLength is a protocol error, and a guest that never gets to the status stage must
/// not have all it sends kept.
#[test]
fn a_data_stage_longer_than_the_request_said_stalls() {
    const SET_REPORT_OF_ONE_BYTE: [u8; 8] = [0x21, 0x09, 0, 2, 0, 0, 1, 0];
    let mut keyboard = UsbDevice::new(HidFunction::keyboard());
    let setup = keyboard.transfer(Pid::Setup, 0, &SET_REPORT_OF_ONE_BYTE, 8);
    assert_eq!(setup, Handshake::Ack(SET_REPORT_OF_ONE_BYTE.to_vec()));
    assert_eq!(
        keyboard.transfer(Pid::Out, 0, &[1], 1),
        Handshake::Ack(vec![1])
    );
    assert_eq!(
        keyboard.transfer(Pid::Out, 0, &[0; 4096], 4096),
        Handshake::Stall
    );
    assert_eq!(
        keyboard.transfer(Pid::In, 0, &[], 0),
        Handshake::Stall,
        "until the next SETUP"
    );
}
