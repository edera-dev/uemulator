//! An EHCI 1.0 host controller (the Enhanced Host Controller Interface specification, revision
//! 1.0, cited by section). No companion controllers: every port belongs to EHCI once the driver
//! sets CONFIGFLAG, and the devices on them are high-speed, so a driver never hands a port to a
//! UHCI or OHCI that is not there. 32-bit addressing, a 1024-entry frame list, no
//! extended capabilities (EECP is 0, so there is no BIOS ownership handshake to wait on).
//!
//! The schedules are walked by the controller's frame timer, once per 1 ms frame while it runs
//! (`USBCMD.RS`), and the asynchronous one also right after the driver writes USBCMD. A walk does
//! every transfer a queue head has ready, one after the other, until one is NAKed or the queue
//! runs out: control transfers finish in one pass, and the timing inside a frame is not modelled.

#[cfg(freestanding)]
use crate::prelude::*;
use crate::snapshot::Snapshot;

use super::super::guestmem::GuestMem;
use super::{Handshake, Pid, UsbDevice};

/// The memory BAR's size; capability registers, operational registers and the ports fit in it
/// many times over, and 4 KiB is what real EHCIs decode.
pub(crate) const MMIO_BYTES: u64 = 0x1000;

/// Capability registers (section 2.2).
const CAPLENGTH: u64 = 0x00;
const HCIVERSION: u64 = 0x02;
const HCSPARAMS: u64 = 0x04;
const HCCPARAMS: u64 = 0x08;
const HCSP_PORTROUTE: u64 = 0x0c;
/// The operational registers start here (CAPLENGTH's value).
const OPERATIONAL_BASE: u64 = 0x20;
const INTERFACE_VERSION_1_0: u16 = 0x0100;
pub(crate) const PORT_COUNT: usize = 6;
/// HCSPARAMS: N_PORTS, and PPC clear (ports are always powered), N_PCC and N_CC 0 (no
/// companions), no debug port.
const HCSPARAMS_VALUE: u32 = PORT_COUNT as u32;
/// HCCPARAMS: 32-bit addressing, a fixed 1024-entry frame list, no asynchronous park mode, an
/// isochronous scheduling threshold of one frame (bit 7 set, 0 frames), EECP 0.
const HCCPARAMS_ISOCHRONOUS_THRESHOLD_FRAME: u32 = 1 << 7;

/// Operational registers (section 2.3), from `OPERATIONAL_BASE`.
const USBCMD: u64 = 0x00;
const USBSTS: u64 = 0x04;
const USBINTR: u64 = 0x08;
const FRINDEX: u64 = 0x0c;
const CTRLDSSEGMENT: u64 = 0x10;
const PERIODICLISTBASE: u64 = 0x14;
const ASYNCLISTADDR: u64 = 0x18;
const CONFIGFLAG: u64 = 0x40;
const PORTSC_BASE: u64 = 0x44;
const PORTSC_STRIDE: u64 = 4;

const USBCMD_RUN: u32 = 1 << 0;
const USBCMD_RESET: u32 = 1 << 1;
const USBCMD_PERIODIC_ENABLE: u32 = 1 << 4;
const USBCMD_ASYNC_ENABLE: u32 = 1 << 5;
/// The async advance doorbell: the driver rings it before freeing a QH it unlinked, and waits
/// for USBSTS.IAA. Linux and Windows both block on it.
const USBCMD_ASYNC_DOORBELL: u32 = 1 << 6;
/// Interrupt threshold control, bits 23:16, 8 microframes after reset.
const USBCMD_DEFAULT: u32 = 0x08 << 16;
/// What the driver can write: RS, PSE, ASE, IAAD, the light reset (not supported, kept as
/// written), the async park fields and ITC. FLS (bits 3:2) is read-only with a fixed list.
const USBCMD_WRITABLE: u32 = 0x00ff_0bf1;

const USBSTS_INTERRUPT: u32 = 1 << 0;
const USBSTS_ERROR: u32 = 1 << 1;
const USBSTS_PORT_CHANGE: u32 = 1 << 2;
const USBSTS_FRAME_LIST_ROLLOVER: u32 = 1 << 3;
const USBSTS_ASYNC_ADVANCE: u32 = 1 << 5;
/// The six write-1-to-clear interrupt bits, which USBINTR enables one for one.
const USBSTS_INTERRUPTS: u32 = 0x3f;
const USBSTS_HALTED: u32 = 1 << 12;
const USBSTS_PERIODIC_RUNNING: u32 = 1 << 14;
const USBSTS_ASYNC_RUNNING: u32 = 1 << 15;

/// FRINDEX counts microframes in 14 bits; bits 12:3 index the 1024-entry frame list, and the
/// list rolls over (FLR) when bit 13 toggles.
const FRINDEX_MASK: u32 = 0x3fff;
const MICROFRAMES_PER_FRAME: u32 = 8;
const FRAME_LIST_ENTRIES: u32 = 1024;
const FRAME_LIST_ROLLOVER_BIT: u32 = 1 << 13;
pub(crate) const FRAME_NS: u64 = 1_000_000;
/// Frames walked at most in one tick after the guest fell behind; a 1 ms poll does not need
/// a burst, and a long stall (a host pause) must not become seconds of schedule walking.
const MAX_FRAMES_PER_TICK: u32 = 32;

const PORTSC_CONNECTED: u32 = 1 << 0;
const PORTSC_CONNECT_CHANGE: u32 = 1 << 1;
const PORTSC_ENABLED: u32 = 1 << 2;
const PORTSC_ENABLE_CHANGE: u32 = 1 << 3;
const PORTSC_OVER_CURRENT_CHANGE: u32 = 1 << 5;
const PORTSC_RESET: u32 = 1 << 8;
/// Line status, bits 11:10, valid while the port is connected and not enabled. J state says
/// "not low-speed": a K here makes a driver hand the port to a companion controller.
const PORTSC_LINE_STATUS_J: u32 = 0b10 << 10;
const PORTSC_POWER: u32 = 1 << 12;
const PORTSC_OWNER: u32 = 1 << 13;
/// Write-1-to-clear change bits.
const PORTSC_CHANGES: u32 =
    PORTSC_CONNECT_CHANGE | PORTSC_ENABLE_CHANGE | PORTSC_OVER_CURRENT_CHANGE;
/// What the driver writes and reads back as written: suspend, port indicators, test control and
/// the wake enables. Enable can only be cleared by the driver (set by a reset).
const PORTSC_KEPT: u32 = (1 << 7) | (0b11 << 14) | (0xf << 16) | (0b111 << 20);

/// Link pointers (section 3.1): bit 0 terminates, bits 2:1 the type, the rest the address.
const LINK_TERMINATE: u32 = 1 << 0;
const LINK_TYPE_MASK: u32 = 0b11 << 1;
const LINK_TYPE_QH: u32 = 0b01 << 1;
const LINK_ADDRESS_MASK: u32 = !0x1f;

/// Queue head dwords (section 3.6), in bytes from its start.
const QH_HORIZONTAL: u64 = 0x00;
const QH_CHARACTERISTICS: u64 = 0x04;
const QH_CAPABILITIES: u64 = 0x08;
const QH_CURRENT_QTD: u64 = 0x0c;
/// The overlay: the current qTD's eight dwords, copied in.
const QH_OVERLAY: u64 = 0x10;
const QH_OVERLAY_NEXT: u64 = QH_OVERLAY + QTD_NEXT;
const QH_OVERLAY_ALTERNATE: u64 = QH_OVERLAY + 0x04;
const QH_OVERLAY_TOKEN: u64 = QH_OVERLAY + 0x08;
const QTD_DWORDS: usize = 8;
/// Characteristics: device address 6:0, endpoint 11:8, data toggle control 14, head of
/// reclamation list 15, maximum packet length 26:16.
const QH_DEVICE_ADDRESS_MASK: u32 = 0x7f;
const QH_ENDPOINT_SHIFT: u32 = 8;
const QH_ENDPOINT_MASK: u32 = 0xf;
const QH_DATA_TOGGLE_FROM_QTD: u32 = 1 << 14;
const QH_MAX_PACKET_SHIFT: u32 = 16;
const QH_MAX_PACKET_MASK: u32 = 0x7ff;
/// Capabilities: the interrupt schedule mask, which microframes of a frame poll the endpoint.
const QH_SCHEDULE_MASK: u32 = 0xff;

/// qTD dwords (section 3.5).
const QTD_NEXT: u64 = 0x00;
const QTD_TOKEN: u64 = 0x08;
const QTD_BUFFER: u64 = 0x0c;
const QTD_BUFFER_PAGES: usize = 5;
const PAGE_BYTES: u64 = 0x1000;
/// Token: status 7:0, PID 9:8, error counter 11:10, current page 14:12, interrupt on complete
/// 15, total bytes 30:16, data toggle 31.
const TOKEN_ACTIVE: u32 = 1 << 7;
const TOKEN_HALTED: u32 = 1 << 6;
const TOKEN_PID_SHIFT: u32 = 8;
const TOKEN_PID_MASK: u32 = 0b11;
const PID_OUT: u32 = 0;
const PID_IN: u32 = 1;
const PID_SETUP: u32 = 2;
const TOKEN_ERROR_COUNTER: u32 = 0b11 << 10;
const TOKEN_INTERRUPT_ON_COMPLETE: u32 = 1 << 15;
const TOKEN_BYTES_SHIFT: u32 = 16;
const TOKEN_BYTES_MASK: u32 = 0x7fff;
const TOKEN_DATA_TOGGLE: u32 = 1 << 31;
/// Queue heads looked at in one walk of the asynchronous ring at most, against a ring the
/// guest broke (a loop that never comes back to the head).
const MAX_QUEUE_HEADS_PER_WALK: usize = 64;
/// qTDs one queue head may complete in one walk at most.
const MAX_QTDS_PER_QUEUE_HEAD: usize = 64;

#[derive(Snapshot)]
struct Port {
    status: u32,
    device: Option<UsbDevice>,
}

impl Port {
    fn new(device: Option<UsbDevice>) -> Self {
        let mut port = Port {
            status: PORTSC_POWER | PORTSC_OWNER,
            device,
        };
        if port.device.is_some() {
            port.status |= PORTSC_CONNECTED | PORTSC_CONNECT_CHANGE;
        }
        port
    }

    fn read(&self) -> u32 {
        let mut value = self.status;
        if value & PORTSC_CONNECTED != 0 && value & PORTSC_ENABLED == 0 {
            value |= PORTSC_LINE_STATUS_J;
        }
        value
    }
}

#[derive(Snapshot)]
pub(crate) struct Ehci {
    command: u32,
    status: u32,
    interrupt_enable: u32,
    frame_index: u32,
    periodic_base: u32,
    async_address: u32,
    config_flag: bool,
    ports: Vec<Port>,
    /// When the next frame starts, while the controller runs.
    next_frame_ns: Option<u64>,
}

impl Ehci {
    /// A controller with `devices` on its first ports.
    pub fn new(devices: Vec<UsbDevice>) -> Self {
        let mut devices = devices.into_iter();
        let ports = (0..PORT_COUNT).map(|_| Port::new(devices.next())).collect();
        Ehci {
            command: USBCMD_DEFAULT,
            status: USBSTS_HALTED,
            interrupt_enable: 0,
            frame_index: 0,
            periodic_base: 0,
            async_address: 0,
            config_flag: false,
            ports,
            next_frame_ns: None,
        }
    }

    /// HCRESET: every register back to its default; devices stay attached, and are reset.
    fn reset(&mut self) {
        let devices = self
            .ports
            .iter_mut()
            .filter_map(|port| port.device.take())
            .map(|mut device| {
                device.reset();
                device
            })
            .collect();
        *self = Ehci::new(devices);
    }

    pub fn devices_mut(&mut self) -> impl Iterator<Item = &mut UsbDevice> {
        self.ports
            .iter_mut()
            .filter_map(|port| port.device.as_mut())
    }

    /// The interrupt line: an enabled USBSTS interrupt bit is set. Level: it stays up until the
    /// driver clears the bit.
    pub fn interrupt_asserted(&self) -> bool {
        self.status & self.interrupt_enable & USBSTS_INTERRUPTS != 0
    }

    pub fn next_deadline(&self) -> Option<u64> {
        self.next_frame_ns
    }

    pub fn mmio_read(&self, offset: u64, size: u8) -> u32 {
        // Byte and word reads of the capability registers are how drivers read CAPLENGTH and
        // HCIVERSION; everything is assembled from dwords.
        let dword = self.read_dword(offset & !3);
        let shift = (offset & 3) * 8;
        let mask = match size {
            1 => 0xff,
            2 => 0xffff,
            _ => u32::MAX,
        };
        (dword >> shift) & mask
    }

    fn read_dword(&self, offset: u64) -> u32 {
        match offset {
            CAPLENGTH => {
                OPERATIONAL_BASE as u32 | (INTERFACE_VERSION_1_0 as u32) << (HCIVERSION * 8)
            }
            HCSPARAMS => HCSPARAMS_VALUE,
            HCCPARAMS => HCCPARAMS_ISOCHRONOUS_THRESHOLD_FRAME,
            HCSP_PORTROUTE => 0,
            _ if offset >= OPERATIONAL_BASE => self.read_operational(offset - OPERATIONAL_BASE),
            _ => 0,
        }
    }

    fn read_operational(&self, offset: u64) -> u32 {
        match offset {
            USBCMD => self.command,
            USBSTS => self.status_value(),
            USBINTR => self.interrupt_enable,
            FRINDEX => self.frame_index,
            CTRLDSSEGMENT => 0,
            PERIODICLISTBASE => self.periodic_base,
            ASYNCLISTADDR => self.async_address,
            CONFIGFLAG => self.config_flag as u32,
            _ => match self.port_index(offset) {
                Some(index) => self.ports[index].read(),
                None => 0,
            },
        }
    }

    fn status_value(&self) -> u32 {
        let mut value = self.status;
        if self.command & USBCMD_RUN == 0 {
            value |= USBSTS_HALTED;
        } else {
            value &= !USBSTS_HALTED;
        }
        if self.command & USBCMD_RUN != 0 && self.command & USBCMD_PERIODIC_ENABLE != 0 {
            value |= USBSTS_PERIODIC_RUNNING;
        }
        if self.command & USBCMD_RUN != 0 && self.command & USBCMD_ASYNC_ENABLE != 0 {
            value |= USBSTS_ASYNC_RUNNING;
        }
        value
    }

    fn port_index(&self, offset: u64) -> Option<usize> {
        let index = offset.checked_sub(PORTSC_BASE)? / PORTSC_STRIDE;
        (offset.is_multiple_of(PORTSC_STRIDE) && (index as usize) < self.ports.len())
            .then_some(index as usize)
    }

    /// A register write at `now`. Writes narrower than a dword are not used by any driver on
    /// these registers and are taken as the low bytes of a dword.
    pub fn mmio_write(&mut self, offset: u64, value: u32, now: u64, mem: &mut GuestMem) {
        let Some(offset) = offset.checked_sub(OPERATIONAL_BASE) else {
            return;
        };
        match offset {
            USBCMD => {
                if value & USBCMD_RESET != 0 {
                    self.reset();
                    return;
                }
                let was_running = self.command & USBCMD_RUN != 0;
                self.command = value & USBCMD_WRITABLE;
                match (was_running, self.command & USBCMD_RUN != 0) {
                    (false, true) => self.next_frame_ns = Some(now + FRAME_NS),
                    (true, false) => self.next_frame_ns = None,
                    _ => {}
                }
                if self.command & USBCMD_ASYNC_DOORBELL != 0 {
                    // Nothing caches a queue head past one walk, so the advance is immediate.
                    self.command &= !USBCMD_ASYNC_DOORBELL;
                    self.status |= USBSTS_ASYNC_ADVANCE;
                }
                self.walk_async(mem);
            }
            USBSTS => self.status &= !(value & USBSTS_INTERRUPTS),
            USBINTR => self.interrupt_enable = value & USBSTS_INTERRUPTS,
            // Writable only while halted (section 2.3.4).
            FRINDEX if self.command & USBCMD_RUN == 0 => self.frame_index = value & FRINDEX_MASK,
            PERIODICLISTBASE => self.periodic_base = value & !(PAGE_BYTES as u32 - 1),
            ASYNCLISTADDR => self.async_address = value & LINK_ADDRESS_MASK,
            CONFIGFLAG => {
                let routed = value & 1 != 0;
                if routed != self.config_flag {
                    self.config_flag = routed;
                    // The ports move between the companions and EHCI: to the driver it is as
                    // if the devices were plugged in.
                    for port in &mut self.ports {
                        if routed {
                            port.status &= !PORTSC_OWNER;
                        } else {
                            port.status |= PORTSC_OWNER;
                        }
                        if port.device.is_some() {
                            port.status |= PORTSC_CONNECT_CHANGE;
                            port.status &= !PORTSC_ENABLED;
                        }
                    }
                    self.status |= USBSTS_PORT_CHANGE;
                }
            }
            _ => {
                if let Some(index) = self.port_index(offset) {
                    self.write_port(index, value);
                }
            }
        }
    }

    fn write_port(&mut self, index: usize, value: u32) {
        let port = &mut self.ports[index];
        let mut status = port.status & !(value & PORTSC_CHANGES);
        status = (status & !PORTSC_KEPT) | (value & PORTSC_KEPT);
        if value & PORTSC_ENABLED == 0 {
            status &= !PORTSC_ENABLED;
        }
        // Port owner: the driver hands a port it cannot drive to a companion. There is none,
        // so the device just disappears from EHCI until the driver takes the port back.
        status = (status & !PORTSC_OWNER) | (value & PORTSC_OWNER);
        let resetting = value & PORTSC_RESET != 0;
        if resetting {
            status |= PORTSC_RESET;
            status &= !PORTSC_ENABLED;
        } else if status & PORTSC_RESET != 0 {
            // The driver ends the reset (after its 50 ms) by writing 0; the reset completes at
            // once, and a high-speed device's port comes out enabled (section 2.3.9).
            status &= !PORTSC_RESET;
            if let Some(device) = &mut port.device {
                device.reset();
                status |= PORTSC_ENABLED;
            }
        }
        port.status = status;
    }

    /// Frames up to `now`: FRINDEX moves on, the periodic schedule runs for each frame passed
    /// (up to `MAX_FRAMES_PER_TICK`), the asynchronous schedule once.
    pub fn tick(&mut self, now: u64, mem: &mut GuestMem) {
        let Some(mut next) = self.next_frame_ns else {
            return;
        };
        if now < next {
            return;
        }
        let mut frames = 0;
        while next <= now {
            next += FRAME_NS;
            frames += 1;
            if frames <= MAX_FRAMES_PER_TICK {
                self.advance_frame(mem);
            } else {
                self.frame_index = (self.frame_index + MICROFRAMES_PER_FRAME) & FRINDEX_MASK;
            }
        }
        self.next_frame_ns = Some(next.max(now + 1));
        self.walk_async(mem);
        for device in self.devices_mut() {
            device.stamp_interrupt_poll(now);
        }
    }

    fn advance_frame(&mut self, mem: &mut GuestMem) {
        let before = self.frame_index;
        self.frame_index = (before + MICROFRAMES_PER_FRAME) & FRINDEX_MASK;
        if (before ^ self.frame_index) & FRAME_LIST_ROLLOVER_BIT != 0 {
            self.status |= USBSTS_FRAME_LIST_ROLLOVER;
        }
        if self.command & USBCMD_PERIODIC_ENABLE != 0 {
            let frame = (self.frame_index / MICROFRAMES_PER_FRAME) % FRAME_LIST_ENTRIES;
            let entry = mem.read_u32(self.periodic_base as u64 + frame as u64 * 4);
            self.walk_periodic(entry, mem);
        }
    }

    /// The periodic schedule for one frame: a chain of interrupt queue heads (shared between
    /// frames, so a QH polled every frame is linked from every entry). Isochronous descriptors
    /// (iTD, siTD) and FSTNs end the walk: no device here uses them.
    fn walk_periodic(&mut self, mut link: u32, mem: &mut GuestMem) {
        for _ in 0..MAX_QUEUE_HEADS_PER_WALK {
            if link & LINK_TERMINATE != 0 || link & LINK_TYPE_MASK != LINK_TYPE_QH {
                return;
            }
            let qh = (link & LINK_ADDRESS_MASK) as u64;
            // The S-mask says which microframes poll the endpoint; a frame is walked as one, so
            // any bit polls it this frame. A QH with none is an asynchronous one linked here
            // by mistake, which must not run.
            if mem.read_u32(qh + QH_CAPABILITIES) & QH_SCHEDULE_MASK != 0 {
                self.run_queue_head(qh, mem);
            }
            link = mem.read_u32(qh + QH_HORIZONTAL);
        }
    }

    /// The asynchronous ring from ASYNCLISTADDR, once round.
    fn walk_async(&mut self, mem: &mut GuestMem) {
        if self.command & (USBCMD_RUN | USBCMD_ASYNC_ENABLE) != USBCMD_RUN | USBCMD_ASYNC_ENABLE {
            return;
        }
        let first = self.async_address as u64;
        let mut qh = first;
        for _ in 0..MAX_QUEUE_HEADS_PER_WALK {
            self.run_queue_head(qh, mem);
            let link = mem.read_u32(qh + QH_HORIZONTAL);
            if link & LINK_TERMINATE != 0 || link & LINK_TYPE_MASK != LINK_TYPE_QH {
                return;
            }
            qh = (link & LINK_ADDRESS_MASK) as u64;
            if qh == first {
                return;
            }
        }
    }

    /// Runs the queue head's transfers in order until one is NAKed, one halts, or there are no
    /// more active qTDs (section 4.10).
    fn run_queue_head(&mut self, qh: u64, mem: &mut GuestMem) {
        for _ in 0..MAX_QTDS_PER_QUEUE_HEAD {
            let token = mem.read_u32(qh + QH_OVERLAY_TOKEN);
            if token & TOKEN_HALTED != 0 {
                return;
            }
            if token & TOKEN_ACTIVE == 0 && !self.fetch_next_qtd(qh, mem) {
                return;
            }
            if !self.execute(qh, mem) {
                return;
            }
        }
    }

    /// Loads the next qTD into the overlay (section 4.10.2): after a short packet the alternate
    /// next pointer if it has one, else the next pointer. False when there is no active one.
    /// The pointer is followed afresh each time: drivers append by activating the qTD the
    /// last one already points at.
    fn fetch_next_qtd(&mut self, qh: u64, mem: &mut GuestMem) -> bool {
        // Read off the overlay, not remembered from `execute`: the driver may activate the qTD the
        // alternate points at frames later, and the short packet still decides which one is next.
        let token = mem.read_u32(qh + QH_OVERLAY_TOKEN);
        let short_packet = (token >> TOKEN_PID_SHIFT) & TOKEN_PID_MASK == PID_IN
            && (token >> TOKEN_BYTES_SHIFT) & TOKEN_BYTES_MASK != 0;
        let alternate = mem.read_u32(qh + QH_OVERLAY_ALTERNATE);
        let next = if short_packet && alternate & LINK_TERMINATE == 0 {
            alternate
        } else {
            mem.read_u32(qh + QH_OVERLAY_NEXT)
        };
        if next & LINK_TERMINATE != 0 {
            return false;
        }
        let qtd = (next & LINK_ADDRESS_MASK) as u64;
        let mut dwords = [0u32; QTD_DWORDS];
        for (index, dword) in dwords.iter_mut().enumerate() {
            *dword = mem.read_u32(qtd + index as u64 * 4);
        }
        if dwords[2] & TOKEN_ACTIVE == 0 {
            return false;
        }
        let characteristics = mem.read_u32(qh + QH_CHARACTERISTICS);
        if characteristics & QH_DATA_TOGGLE_FROM_QTD == 0 {
            // The queue head keeps the toggle across qTDs (bulk and interrupt endpoints).
            let toggle = token & TOKEN_DATA_TOGGLE;
            dwords[2] = (dwords[2] & !TOKEN_DATA_TOGGLE) | toggle;
        }
        mem.write_u32(qh + QH_CURRENT_QTD, qtd as u32);
        for (index, dword) in dwords.iter().enumerate() {
            mem.write_u32(qh + QH_OVERLAY + index as u64 * 4, *dword);
        }
        true
    }

    /// The transaction in the overlay. False when the queue head stops here (NAK, halt).
    fn execute(&mut self, qh: u64, mem: &mut GuestMem) -> bool {
        let characteristics = mem.read_u32(qh + QH_CHARACTERISTICS);
        let address = (characteristics & QH_DEVICE_ADDRESS_MASK) as u8;
        let endpoint = ((characteristics >> QH_ENDPOINT_SHIFT) & QH_ENDPOINT_MASK) as u8;
        let max_packet = ((characteristics >> QH_MAX_PACKET_SHIFT) & QH_MAX_PACKET_MASK).max(1);
        let token = mem.read_u32(qh + QH_OVERLAY_TOKEN);
        let length = ((token >> TOKEN_BYTES_SHIFT) & TOKEN_BYTES_MASK) as usize;
        let pid = match (token >> TOKEN_PID_SHIFT) & TOKEN_PID_MASK {
            PID_OUT => Pid::Out,
            PID_IN => Pid::In,
            PID_SETUP => Pid::Setup,
            // The reserved code: a transaction error.
            _ => return self.fail(qh, token, mem),
        };
        let buffers: [u32; QTD_BUFFER_PAGES] = core::array::from_fn(|page| {
            mem.read_u32(qh + QH_OVERLAY + QTD_BUFFER + page as u64 * 4)
        });
        let Some(device) = self.device_at(address) else {
            // Nobody answers: three timeouts, then a transaction error halts the queue.
            return self.fail(qh, token, mem);
        };
        let out_data = if pid == Pid::In {
            Vec::new()
        } else {
            let mut data = vec![0u8; length];
            buffer_copy_out(&buffers, mem, &mut data);
            data
        };
        match device.transfer(pid, endpoint, &out_data, length) {
            Handshake::Nak => false,
            Handshake::Stall => self.fail(qh, token, mem),
            Handshake::Ack(data) => {
                let moved = data.len().min(length);
                if pid == Pid::In {
                    let mut data = data;
                    data.truncate(moved);
                    buffer_copy_in(&buffers, mem, &data);
                }
                let packets = moved.div_ceil(max_packet as usize).max(1);
                let mut done = token & !(TOKEN_ACTIVE | TOKEN_BYTES_MASK << TOKEN_BYTES_SHIFT);
                done |= ((length - moved) as u32) << TOKEN_BYTES_SHIFT;
                if packets % 2 == 1 {
                    done ^= TOKEN_DATA_TOGGLE;
                }
                let short = pid == Pid::In && moved < length;
                self.write_back(qh, done, mem);
                if token & TOKEN_INTERRUPT_ON_COMPLETE != 0 || short {
                    self.status |= USBSTS_INTERRUPT;
                }
                true
            }
        }
    }

    /// A transfer that failed: a STALL, or no device answering. The qTD and the queue halt, and
    /// USBERRINT is raised. Always false: the queue head stops.
    fn fail(&mut self, qh: u64, token: u32, mem: &mut GuestMem) -> bool {
        let halted = (token & !(TOKEN_ACTIVE | TOKEN_ERROR_COUNTER)) | TOKEN_HALTED;
        self.write_back(qh, halted, mem);
        self.status |= USBSTS_ERROR;
        if token & TOKEN_INTERRUPT_ON_COMPLETE != 0 {
            self.status |= USBSTS_INTERRUPT;
        }
        false
    }

    /// The token goes into the overlay and into the qTD it came from.
    fn write_back(&mut self, qh: u64, token: u32, mem: &mut GuestMem) {
        mem.write_u32(qh + QH_OVERLAY_TOKEN, token);
        let qtd = (mem.read_u32(qh + QH_CURRENT_QTD) & LINK_ADDRESS_MASK) as u64;
        if qtd != 0 {
            mem.write_u32(qtd + QTD_TOKEN, token);
        }
    }

    /// The device at `address` on an enabled port EHCI owns.
    fn device_at(&mut self, address: u8) -> Option<&mut UsbDevice> {
        self.ports
            .iter_mut()
            .filter(|port| port.status & (PORTSC_ENABLED | PORTSC_OWNER) == PORTSC_ENABLED)
            .filter_map(|port| port.device.as_mut())
            .find(|device| device.address() == address)
    }
}

/// The guest addresses of a qTD's buffer, in page-sized pieces: buffer 0 carries the offset of
/// the first byte, the others start at their page (section 3.5.4).
fn buffer_pieces(buffers: &[u32; QTD_BUFFER_PAGES], length: usize) -> Vec<(u64, usize)> {
    let mut pieces = Vec::new();
    let mut offset = (buffers[0] as u64) & (PAGE_BYTES - 1);
    let mut left = length;
    for &buffer in buffers {
        if left == 0 {
            break;
        }
        let page = (buffer as u64) & !(PAGE_BYTES - 1);
        let here = ((PAGE_BYTES - offset) as usize).min(left);
        pieces.push((page + offset, here));
        left -= here;
        offset = 0;
    }
    pieces
}

fn buffer_copy_out(buffers: &[u32; QTD_BUFFER_PAGES], mem: &GuestMem, data: &mut [u8]) {
    let mut at = 0;
    for (address, length) in buffer_pieces(buffers, data.len()) {
        mem.read(address, &mut data[at..at + length]);
        at += length;
    }
}

fn buffer_copy_in(buffers: &[u32; QTD_BUFFER_PAGES], mem: &mut GuestMem, data: &[u8]) {
    let mut at = 0;
    for (address, length) in buffer_pieces(buffers, data.len()) {
        mem.write(address, &data[at..at + length]);
        at += length;
    }
}

#[cfg(test)]
mod tests;
