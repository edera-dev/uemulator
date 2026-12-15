use super::*;
use crate::display::{InputHandle, PointerButton};

const BAR: u64 = 0xdfff_f000;
const LINE: u8 = 11;
const OPERATIONAL: u64 = 0x20;
const USBCMD: u64 = OPERATIONAL;
const USBSTS: u64 = OPERATIONAL + 0x04;
const USBINTR: u64 = OPERATIONAL + 0x08;
const USBCMD_RUN: u32 = 1;
const USBCMD_DOORBELL: u32 = 1 << 6;
const USBSTS_ASYNC_ADVANCE: u32 = 1 << 5;
/// Linux KEY_A.
const KEY_A: u16 = 30;

fn with_mem<R>(f: impl FnOnce(&mut GuestMem) -> R) -> R {
    let mut ram = vec![0u8; 4096];
    let code = [0u8; 1];
    f(&mut GuestMem::new(&mut ram, &code))
}

fn read16(config: &[u8; 256], at: usize) -> u16 {
    u16::from_le_bytes([config[at], config[at + 1]])
}

#[test]
fn config_space_is_an_ehci_with_inta_on_its_line() {
    let function = EhciFunction::new(BAR, LINE, None);
    let config = function.config();
    assert_eq!(config[CFG_CLASS..=CFG_CLASS], [CLASS_SERIAL_BUS]);
    assert_eq!(
        [
            config[CFG_PROGRAMMING_INTERFACE],
            config[CFG_SUBCLASS],
            config[CFG_CLASS]
        ],
        [0x20, 0x03, 0x0c]
    );
    assert_eq!(config[CFG_INTERRUPT_LINE], LINE);
    assert_eq!(config[CFG_INTERRUPT_PIN], INTERRUPT_PIN_INTA);
    assert_eq!(config[CFG_SERIAL_BUS_RELEASE], 0x20);
    assert_eq!(
        read16(&config, CFG_COMMAND),
        0,
        "the guest enables memory space itself"
    );
    assert_eq!(
        u32::from_le_bytes(config[CFG_BAR0..CFG_BAR0 + 4].try_into().unwrap()),
        BAR as u32
    );
}

#[test]
fn bar0_sizes_as_4_kib_and_decodes_only_with_memory_space_on() {
    let mut function = EhciFunction::new(BAR, LINE, None);
    assert_eq!(function.decodes(BAR), None);
    function.write_config(CFG_COMMAND, 2, COMMAND_MEMORY_SPACE as u32);
    assert_eq!(function.decodes(BAR + 0x24), Some(0x24));
    assert_eq!(function.decodes(BAR + ehci::MMIO_BYTES), None);
    function.write_config(CFG_BAR0, 4, u32::MAX);
    let sized = u32::from_le_bytes(
        function.config()[CFG_BAR0..CFG_BAR0 + 4]
            .try_into()
            .unwrap(),
    );
    assert_eq!(!sized + 1, ehci::MMIO_BYTES as u32);
    function.write_config(CFG_BAR0, 4, 0xd000_0000);
    assert_eq!(function.decodes(0xd000_0004), Some(4));
}

#[test]
fn the_interrupt_line_rises_once_per_assertion_and_inta_disable_masks_it() {
    let mut function = EhciFunction::new(BAR, LINE, None);
    function.write_config(CFG_COMMAND, 2, COMMAND_MEMORY_SPACE as u32);
    with_mem(|mem| {
        assert_eq!(
            function.mmio_write(USBINTR, USBSTS_ASYNC_ADVANCE, 0, mem),
            None
        );
        assert_eq!(
            function.mmio_write(USBCMD, USBCMD_RUN | USBCMD_DOORBELL, 0, mem),
            Some(LINE)
        );
        assert!(function.line_asserted());
        assert_eq!(
            function.mmio_write(USBCMD, USBCMD_RUN | USBCMD_DOORBELL, 0, mem),
            None,
            "still up: no new edge"
        );
        function.mmio_write(USBSTS, USBSTS_ASYNC_ADVANCE, 0, mem);
        assert!(!function.line_asserted());
        function.write_config(
            CFG_COMMAND,
            2,
            (COMMAND_MEMORY_SPACE | COMMAND_INTX_DISABLE) as u32,
        );
        function.mmio_write(USBCMD, USBCMD_RUN | USBCMD_DOORBELL, 0, mem);
        assert!(!function.line_asserted());
    });
}

/// A keyboard the guest has enumerated, configured and is polling.
fn polled_keyboard(function: &mut EhciFunction, now: u64) {
    let keyboard = function.controller.devices_mut().next().unwrap();
    keyboard.reset();
    let set_configuration = [0, 0x09, 1, 0, 0, 0, 0, 0];
    keyboard.transfer(super::super::Pid::Setup, 0, &set_configuration, 8);
    keyboard.transfer(super::super::Pid::In, 0, &[], 0);
    keyboard.transfer(
        super::super::Pid::In,
        super::super::INTERRUPT_ENDPOINT,
        &[],
        8,
    );
    keyboard.stamp_interrupt_poll(now);
}

#[test]
fn host_keys_go_to_the_usb_keyboard_only_while_a_driver_polls_it() {
    let input = InputHandle::without_display(640, 480);
    let mut function = EhciFunction::new(BAR, LINE, Some(input.clone()));
    input.key(KEY_A, true);
    with_mem(|mem| function.tick(0, mem));
    assert!(
        input.peek(InputDevice::Keyboard).is_some(),
        "nobody polls: the key stays for PS/2"
    );
    polled_keyboard(&mut function, 0);
    with_mem(|mem| function.tick(1, mem));
    assert!(input.peek(InputDevice::Keyboard).is_none());
    let keyboard = function.controller.devices_mut().next().unwrap();
    assert_eq!(keyboard.function.backlog(), 1);
    input.key(KEY_A, false);
    with_mem(|mem| function.tick(2 * INPUT_POLL_WINDOW_NS, mem));
    assert!(
        input.peek(InputDevice::Keyboard).is_some(),
        "the driver stopped polling"
    );
}

#[test]
fn host_pointer_input_goes_to_the_tablet_while_it_is_polled() {
    let input = InputHandle::without_display(640, 480);
    let mut function = EhciFunction::new(BAR, LINE, Some(input.clone()));
    let tablet = function.controller.devices_mut().nth(1).unwrap();
    let set_configuration = [0, 0x09, 1, 0, 0, 0, 0, 0];
    tablet.transfer(super::super::Pid::Setup, 0, &set_configuration, 8);
    tablet.transfer(super::super::Pid::In, 0, &[], 0);
    tablet.transfer(
        super::super::Pid::In,
        super::super::INTERRUPT_ENDPOINT,
        &[],
        8,
    );
    tablet.stamp_interrupt_poll(0);
    input.pointer_button(PointerButton::Left, true);
    with_mem(|mem| function.tick(1, mem));
    assert!(input.peek(InputDevice::Tablet).is_none());
    let tablet = function.controller.devices_mut().nth(1).unwrap();
    assert_eq!(tablet.function.interrupt_report().unwrap()[0], 1);
}
