use super::super::hid::HidFunction;
use super::super::{INTERRUPT_ENDPOINT, UsbDevice};
use super::*;

const RAM_BYTES: usize = 0x10000;
const FRAME_LIST: u64 = 0x1000;
const ASYNC_QH: u64 = 0x2000;
const PERIODIC_QH: u64 = 0x2080;
const QTD_AREA: u64 = 0x2100;
const QTD_BYTES: u64 = 0x20;
const BUFFERS: u64 = 0x3000;
const DEVICE_ADDRESS: u8 = 5;
/// Linux KEY_A and its HID usage.
const KEY_A: u16 = 30;
const USAGE_A: u8 = 0x04;

/// A controller with guest RAM, driven through its registers as a driver would.
struct Bus {
    ram: Vec<u8>,
    ehci: Ehci,
    now: u64,
}

impl Bus {
    fn new(functions: Vec<HidFunction>) -> Self {
        Bus {
            ram: vec![0; RAM_BYTES],
            ehci: Ehci::new(functions.into_iter().map(UsbDevice::new).collect()),
            now: 0,
        }
    }

    fn with_mem<R>(&mut self, f: impl FnOnce(&mut Ehci, &mut GuestMem, u64) -> R) -> R {
        let code = [0u8; RAM_BYTES / 4096];
        let mut mem = GuestMem::new(&mut self.ram, &code);
        f(&mut self.ehci, &mut mem, self.now)
    }

    fn write(&mut self, register: u64, value: u32) {
        self.with_mem(|ehci, mem, now| {
            ehci.mmio_write(OPERATIONAL_BASE + register, value, now, mem)
        });
    }

    fn read(&self, register: u64) -> u32 {
        self.ehci.mmio_read(OPERATIONAL_BASE + register, 4)
    }

    fn portsc(index: usize) -> u64 {
        PORTSC_BASE + index as u64 * PORTSC_STRIDE
    }

    fn poke(&mut self, at: u64, value: u32) {
        self.ram[at as usize..at as usize + 4].copy_from_slice(&value.to_le_bytes());
    }

    fn peek(&self, at: u64) -> u32 {
        u32::from_le_bytes(self.ram[at as usize..at as usize + 4].try_into().unwrap())
    }

    fn advance(&mut self, ns: u64) {
        self.now += ns;
        self.with_mem(|ehci, mem, now| ehci.tick(now, mem));
    }

    /// CONFIGFLAG, then a port reset as Linux does it: set PR, wait, clear it.
    fn take_and_reset_port(&mut self, index: usize) {
        self.write(CONFIGFLAG, 1);
        let port = Bus::portsc(index);
        let status = self.read(port);
        self.write(port, (status & !PORTSC_ENABLED) | PORTSC_RESET);
        let status = self.read(port);
        self.write(port, status & !PORTSC_RESET);
    }

    /// A qTD at `index` in the qTD area, with its buffer at `buffer`, linked to `next`.
    fn qtd(
        &mut self,
        index: u64,
        next: u32,
        pid: u32,
        length: u32,
        buffer: u64,
        toggle: bool,
    ) -> u64 {
        let at = QTD_AREA + index * QTD_BYTES;
        self.poke(at + QTD_NEXT, next);
        self.poke(at + 4, LINK_TERMINATE);
        let mut token = TOKEN_ACTIVE
            | TOKEN_ERROR_COUNTER
            | pid << TOKEN_PID_SHIFT
            | length << TOKEN_BYTES_SHIFT;
        if toggle {
            token |= TOKEN_DATA_TOGGLE;
        }
        self.poke(at + QTD_TOKEN, token);
        self.poke(at + QTD_BUFFER, buffer as u32);
        for page in 1..QTD_BUFFER_PAGES as u64 {
            self.poke(
                at + QTD_BUFFER + page * 4,
                ((buffer & !(PAGE_BYTES - 1)) + page * PAGE_BYTES) as u32,
            );
        }
        at
    }

    /// A queue head for `address`/`endpoint` whose overlay points at `first`.
    fn queue_head(
        &mut self,
        at: u64,
        horizontal: u32,
        address: u8,
        endpoint: u8,
        schedule_mask: u32,
        first: u64,
    ) {
        let characteristics = address as u32
            | (endpoint as u32) << QH_ENDPOINT_SHIFT
            | if endpoint == 0 {
                QH_DATA_TOGGLE_FROM_QTD
            } else {
                0
            }
            | 64 << QH_MAX_PACKET_SHIFT;
        self.poke(at + QH_HORIZONTAL, horizontal);
        self.poke(at + QH_CHARACTERISTICS, characteristics);
        self.poke(at + QH_CAPABILITIES, schedule_mask);
        self.poke(at + QH_CURRENT_QTD, 0);
        self.poke(at + QH_OVERLAY_NEXT, first as u32);
        self.poke(at + QH_OVERLAY_ALTERNATE, LINK_TERMINATE);
        self.poke(at + QH_OVERLAY_TOKEN, 0);
    }

    /// A control transfer on the asynchronous schedule: SETUP, an optional IN data stage, and
    /// the status stage. Returns the three qTDs' addresses.
    fn control(&mut self, address: u8, setup: [u8; 8], data_in: u32) -> [u64; 3] {
        self.ram[BUFFERS as usize..BUFFERS as usize + 8].copy_from_slice(&setup);
        let status_pid = if data_in > 0 { PID_OUT } else { PID_IN };
        let status = self.qtd(2, LINK_TERMINATE, status_pid, 0, 0, true);
        // Drivers ask for the interrupt on the status stage, the end of the transfer.
        self.poke(
            status + QTD_TOKEN,
            self.peek(status + QTD_TOKEN) | TOKEN_INTERRUPT_ON_COMPLETE,
        );
        let data = self.qtd(1, status as u32, PID_IN, data_in, BUFFERS + 0x100, true);
        let first_after_setup = if data_in > 0 { data } else { status };
        let setup = self.qtd(0, first_after_setup as u32, PID_SETUP, 8, BUFFERS, false);
        let head = ASYNC_QH as u32 | LINK_TYPE_QH;
        self.queue_head(ASYNC_QH, head, address, 0, 0, setup);
        self.write(ASYNCLISTADDR, ASYNC_QH as u32);
        self.write(USBCMD, USBCMD_RUN | USBCMD_ASYNC_ENABLE);
        [setup, data, status]
    }
}

fn get_descriptor(kind: u8, length: u16) -> [u8; 8] {
    let [low, high] = length.to_le_bytes();
    [0x80, 0x06, 0, kind, 0, 0, low, high]
}

fn set_address(address: u8) -> [u8; 8] {
    [0, 0x05, address, 0, 0, 0, 0, 0]
}

fn set_configuration() -> [u8; 8] {
    [0, 0x09, 1, 0, 0, 0, 0, 0]
}

#[test]
fn the_capability_registers_describe_six_ports_and_no_companions() {
    let bus = Bus::new(vec![]);
    assert_eq!(bus.ehci.mmio_read(CAPLENGTH, 1), OPERATIONAL_BASE as u32);
    assert_eq!(bus.ehci.mmio_read(HCIVERSION, 2), 0x0100);
    let params = bus.ehci.mmio_read(HCSPARAMS, 4);
    assert_eq!(params & 0xf, PORT_COUNT as u32);
    assert_eq!(params & 0xff00, 0, "N_PCC and N_CC");
    assert_eq!(
        bus.ehci.mmio_read(HCCPARAMS, 4) & 0xff01,
        0,
        "EECP 0 and 32-bit addressing"
    );
    assert_ne!(bus.read(USBSTS) & USBSTS_HALTED, 0);
}

#[test]
fn a_port_with_a_device_is_connected_and_comes_out_of_reset_enabled() {
    let mut bus = Bus::new(vec![HidFunction::keyboard()]);
    let port = Bus::portsc(0);
    assert_ne!(
        bus.read(port) & PORTSC_OWNER,
        0,
        "companions own the ports until CONFIGFLAG"
    );
    bus.write(CONFIGFLAG, 1);
    let status = bus.read(port);
    assert_eq!(status & PORTSC_OWNER, 0);
    assert_eq!(
        status & (PORTSC_CONNECTED | PORTSC_CONNECT_CHANGE),
        PORTSC_CONNECTED | PORTSC_CONNECT_CHANGE
    );
    assert_eq!(
        status & (0b11 << 10),
        PORTSC_LINE_STATUS_J,
        "J: not a low-speed device"
    );
    assert_eq!(bus.read(Bus::portsc(1)) & PORTSC_CONNECTED, 0);
    bus.write(port, status | PORTSC_CONNECT_CHANGE);
    assert_eq!(
        bus.read(port) & PORTSC_CONNECT_CHANGE,
        0,
        "write 1 to clear"
    );
    bus.take_and_reset_port(0);
    let status = bus.read(port);
    assert_ne!(status & PORTSC_ENABLED, 0);
    assert_eq!(status & PORTSC_RESET, 0);
}

#[test]
fn writing_portsc_with_enabled_clear_disables_the_port() {
    let mut bus = Bus::new(vec![HidFunction::keyboard()]);
    bus.take_and_reset_port(0);
    let port = Bus::portsc(0);
    bus.write(port, bus.read(port) & !PORTSC_ENABLED);
    assert_eq!(bus.read(port) & PORTSC_ENABLED, 0);
}

#[test]
fn run_stop_drives_the_halted_bit_and_frindex_counts_microframes() {
    let mut bus = Bus::new(vec![]);
    bus.write(USBCMD, USBCMD_RUN);
    assert_eq!(bus.read(USBSTS) & USBSTS_HALTED, 0);
    bus.advance(3 * FRAME_NS);
    assert_eq!(bus.read(FRINDEX), 3 * MICROFRAMES_PER_FRAME);
    bus.write(USBCMD, 0);
    assert_ne!(bus.read(USBSTS) & USBSTS_HALTED, 0);
    assert_eq!(bus.ehci.next_deadline(), None);
}

#[test]
fn the_frame_list_rolls_over_after_1024_frames() {
    let mut bus = Bus::new(vec![]);
    bus.write(FRINDEX, FRAME_LIST_ROLLOVER_BIT - MICROFRAMES_PER_FRAME);
    bus.write(USBCMD, USBCMD_RUN);
    bus.advance(FRAME_NS);
    assert_ne!(bus.read(USBSTS) & USBSTS_FRAME_LIST_ROLLOVER, 0);
}

#[test]
fn a_control_transfer_on_the_async_schedule_reads_the_device_descriptor() {
    let mut bus = Bus::new(vec![HidFunction::keyboard()]);
    bus.take_and_reset_port(0);
    bus.write(USBINTR, USBSTS_INTERRUPT);
    let [setup, data, status] = bus.control(0, get_descriptor(1, 18), 18);
    for qtd in [setup, data, status] {
        assert_eq!(
            bus.peek(qtd + QTD_TOKEN) & (TOKEN_ACTIVE | TOKEN_HALTED),
            0,
            "qTD {qtd:#x}"
        );
    }
    let descriptor = &bus.ram[BUFFERS as usize + 0x100..][..18];
    assert_eq!(descriptor[..2], [18, 1]);
    assert_eq!(
        bus.peek(data + QTD_TOKEN) >> TOKEN_BYTES_SHIFT & TOKEN_BYTES_MASK,
        0
    );
}

#[test]
fn interrupt_on_complete_raises_usbint_and_the_line_until_cleared() {
    let mut bus = Bus::new(vec![HidFunction::keyboard()]);
    bus.take_and_reset_port(0);
    bus.write(USBINTR, USBSTS_INTERRUPT);
    bus.control(0, set_address(DEVICE_ADDRESS), 0);
    assert_ne!(bus.read(USBSTS) & USBSTS_INTERRUPT, 0);
    assert!(bus.ehci.interrupt_asserted());
    bus.write(USBSTS, USBSTS_INTERRUPT);
    assert!(!bus.ehci.interrupt_asserted());
}

#[test]
fn set_address_moves_the_device_and_the_old_address_stops_answering() {
    let mut bus = Bus::new(vec![HidFunction::keyboard()]);
    bus.take_and_reset_port(0);
    bus.control(0, set_address(DEVICE_ADDRESS), 0);
    let [_, data, _] = bus.control(DEVICE_ADDRESS, get_descriptor(1, 8), 8);
    assert_eq!(
        bus.peek(data + QTD_TOKEN) & (TOKEN_ACTIVE | TOKEN_HALTED),
        0
    );
    bus.write(USBSTS, USBSTS_ERROR);
    let [setup, _, _] = bus.control(0, get_descriptor(1, 8), 8);
    assert_ne!(
        bus.peek(setup + QTD_TOKEN) & TOKEN_HALTED,
        0,
        "nobody at address 0 any more"
    );
    assert_ne!(bus.read(USBSTS) & USBSTS_ERROR, 0);
}

#[test]
fn a_stalled_request_halts_the_queue_head_and_raises_usberrint() {
    let mut bus = Bus::new(vec![HidFunction::keyboard()]);
    bus.take_and_reset_port(0);
    let [setup, data, _] = bus.control(0, get_descriptor(0x0f, 8), 8);
    assert_eq!(
        bus.peek(setup + QTD_TOKEN) & TOKEN_ACTIVE,
        0,
        "the SETUP itself is accepted"
    );
    let token = bus.peek(data + QTD_TOKEN);
    assert_eq!(token & (TOKEN_ACTIVE | TOKEN_HALTED), TOKEN_HALTED);
    assert_ne!(bus.peek(ASYNC_QH + QH_OVERLAY_TOKEN) & TOKEN_HALTED, 0);
    assert_ne!(bus.read(USBSTS) & USBSTS_ERROR, 0);
}

#[test]
fn a_short_in_follows_the_alternate_next_pointer() {
    let mut bus = Bus::new(vec![HidFunction::keyboard()]);
    bus.take_and_reset_port(0);
    bus.write(USBCMD, 0);
    // Ask for 64 bytes of an 18-byte descriptor; a second IN qTD after the data stage must be
    // skipped by the alternate pointer, which goes straight to the status stage.
    bus.ram[BUFFERS as usize..BUFFERS as usize + 8].copy_from_slice(&get_descriptor(1, 64));
    let status = bus.qtd(3, LINK_TERMINATE, PID_OUT, 0, 0, true);
    let extra = bus.qtd(2, status as u32, PID_IN, 64, BUFFERS + 0x200, false);
    let data = bus.qtd(1, extra as u32, PID_IN, 64, BUFFERS + 0x100, true);
    bus.poke(data + 4, status as u32);
    let setup = bus.qtd(0, data as u32, PID_SETUP, 8, BUFFERS, false);
    bus.queue_head(ASYNC_QH, ASYNC_QH as u32 | LINK_TYPE_QH, 0, 0, 0, setup);
    bus.write(ASYNCLISTADDR, ASYNC_QH as u32);
    bus.write(USBCMD, USBCMD_RUN | USBCMD_ASYNC_ENABLE);
    assert_eq!(
        bus.peek(data + QTD_TOKEN) >> TOKEN_BYTES_SHIFT & TOKEN_BYTES_MASK,
        64 - 18
    );
    assert_ne!(bus.peek(extra + QTD_TOKEN) & TOKEN_ACTIVE, 0, "skipped");
    assert_eq!(
        bus.peek(status + QTD_TOKEN) & (TOKEN_ACTIVE | TOKEN_HALTED),
        0
    );
}

/// Section 4.10.2 decides from the overlay, so also when the alternate qTD becomes active only
/// after the walk that saw the short packet.
#[test]
fn a_short_in_waits_for_an_alternate_that_is_not_active_yet() {
    let mut bus = Bus::new(vec![HidFunction::keyboard()]);
    bus.take_and_reset_port(0);
    bus.write(USBCMD, 0);
    bus.ram[BUFFERS as usize..BUFFERS as usize + 8].copy_from_slice(&get_descriptor(1, 64));
    let status = bus.qtd(3, LINK_TERMINATE, PID_OUT, 0, 0, true);
    let active = bus.peek(status + QTD_TOKEN);
    bus.poke(status + QTD_TOKEN, active & !TOKEN_ACTIVE);
    let extra = bus.qtd(2, status as u32, PID_IN, 64, BUFFERS + 0x200, false);
    let data = bus.qtd(1, extra as u32, PID_IN, 64, BUFFERS + 0x100, true);
    bus.poke(data + 4, status as u32);
    let setup = bus.qtd(0, data as u32, PID_SETUP, 8, BUFFERS, false);
    bus.queue_head(ASYNC_QH, ASYNC_QH as u32 | LINK_TYPE_QH, 0, 0, 0, setup);
    bus.write(ASYNCLISTADDR, ASYNC_QH as u32);
    bus.write(USBCMD, USBCMD_RUN | USBCMD_ASYNC_ENABLE);
    bus.advance(FRAME_NS);
    assert_eq!(bus.peek(data + QTD_TOKEN) & TOKEN_ACTIVE, 0);
    assert_ne!(bus.peek(extra + QTD_TOKEN) & TOKEN_ACTIVE, 0, "skipped");
    bus.poke(status + QTD_TOKEN, active);
    bus.advance(FRAME_NS);
    assert_ne!(bus.peek(extra + QTD_TOKEN) & TOKEN_ACTIVE, 0, "skipped");
    assert_eq!(
        bus.peek(status + QTD_TOKEN) & (TOKEN_ACTIVE | TOKEN_HALTED),
        0
    );
}

#[test]
fn the_doorbell_answers_with_interrupt_on_async_advance() {
    let mut bus = Bus::new(vec![]);
    bus.write(USBINTR, USBSTS_ASYNC_ADVANCE);
    bus.write(USBCMD, USBCMD_RUN | USBCMD_ASYNC_DOORBELL);
    assert_eq!(bus.read(USBCMD) & USBCMD_ASYNC_DOORBELL, 0);
    assert_ne!(bus.read(USBSTS) & USBSTS_ASYNC_ADVANCE, 0);
    assert!(bus.ehci.interrupt_asserted());
}

/// Enumerates the keyboard at `DEVICE_ADDRESS` and configures it.
fn configured_keyboard() -> Bus {
    let mut bus = Bus::new(vec![HidFunction::keyboard()]);
    bus.take_and_reset_port(0);
    bus.control(0, set_address(DEVICE_ADDRESS), 0);
    bus.control(DEVICE_ADDRESS, set_configuration(), 0);
    assert!(bus.ehci.devices_mut().next().unwrap().configured());
    bus
}

/// An interrupt IN qTD for 8 bytes on a periodic queue head in every frame of the list.
fn poll_interrupt_endpoint(bus: &mut Bus) -> u64 {
    let qtd = bus.qtd(4, LINK_TERMINATE, PID_IN, 8, BUFFERS + 0x400, false);
    bus.poke(
        qtd + QTD_TOKEN,
        bus.peek(qtd + QTD_TOKEN) | TOKEN_INTERRUPT_ON_COMPLETE,
    );
    bus.queue_head(
        PERIODIC_QH,
        LINK_TERMINATE,
        DEVICE_ADDRESS,
        INTERRUPT_ENDPOINT,
        1,
        qtd,
    );
    for frame in 0..FRAME_LIST_ENTRIES as u64 {
        bus.poke(FRAME_LIST + frame * 4, PERIODIC_QH as u32 | LINK_TYPE_QH);
    }
    bus.write(PERIODICLISTBASE, FRAME_LIST as u32);
    bus.write(USBCMD, USBCMD_RUN | USBCMD_PERIODIC_ENABLE);
    qtd
}

#[test]
fn an_interrupt_transfer_stays_active_while_naked_and_completes_with_a_report() {
    let mut bus = configured_keyboard();
    bus.write(USBSTS, USBSTS_INTERRUPTS);
    bus.write(USBINTR, USBSTS_INTERRUPT);
    let qtd = poll_interrupt_endpoint(&mut bus);
    bus.advance(4 * FRAME_NS);
    assert_ne!(
        bus.peek(qtd + QTD_TOKEN) & TOKEN_ACTIVE,
        0,
        "NAK leaves it active"
    );
    assert!(!bus.ehci.interrupt_asserted());
    bus.ehci
        .devices_mut()
        .next()
        .unwrap()
        .function
        .key(KEY_A, true);
    bus.advance(FRAME_NS);
    let token = bus.peek(qtd + QTD_TOKEN);
    assert_eq!(token & (TOKEN_ACTIVE | TOKEN_HALTED), 0);
    assert_ne!(token & TOKEN_DATA_TOGGLE, 0, "one packet flips the toggle");
    assert_eq!(bus.ram[BUFFERS as usize + 0x400 + 2], USAGE_A);
    assert!(bus.ehci.interrupt_asserted());
}

#[test]
fn a_periodic_queue_head_with_no_schedule_mask_is_not_polled() {
    let mut bus = configured_keyboard();
    let qtd = poll_interrupt_endpoint(&mut bus);
    bus.poke(PERIODIC_QH + QH_CAPABILITIES, 0);
    bus.ehci
        .devices_mut()
        .next()
        .unwrap()
        .function
        .key(KEY_A, true);
    bus.advance(2 * FRAME_NS);
    assert_ne!(bus.peek(qtd + QTD_TOKEN) & TOKEN_ACTIVE, 0);
}

#[test]
fn hcreset_brings_back_the_defaults_and_resets_the_devices() {
    let mut bus = configured_keyboard();
    bus.write(USBCMD, USBCMD_RESET);
    assert_eq!(bus.read(USBCMD), USBCMD_DEFAULT);
    assert_eq!(bus.read(CONFIGFLAG), 0);
    assert_ne!(bus.read(Bus::portsc(0)) & PORTSC_CONNECTED, 0);
    assert_eq!(bus.ehci.devices_mut().next().unwrap().address(), 0);
}

#[test]
fn a_tick_long_after_the_last_walks_a_bounded_number_of_frames() {
    let mut bus = Bus::new(vec![]);
    bus.write(USBCMD, USBCMD_RUN);
    bus.advance(10_000 * FRAME_NS);
    assert_eq!(
        bus.read(FRINDEX),
        (10_000 * MICROFRAMES_PER_FRAME) & FRINDEX_MASK,
        "FRINDEX still keeps time"
    );
    assert!(bus.ehci.next_deadline().unwrap() > bus.now);
}
