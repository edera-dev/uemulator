//! An Intel 82574L Gigabit Ethernet controller (the "e1000e" Linux and QEMU name its family
//! after): the NIC Windows 8 and later drive with an inbox driver, which virtio-net needs a
//! download for. One receive and one transmit queue, legacy and extended receive descriptors,
//! legacy and context/data transmit descriptors with TSO and checksum offload, the EEPROM read
//! through EERD and a BME1000 PHY behind MDIC, INTx. The PCI function around it is
//! `e1000e/function.rs`; segmentation and checksums are `e1000e/transmit.rs`.
//!
//! Registers live in one array the size of the 128 KiB register BAR, so a register the model
//! does nothing with still reads back what the driver wrote; the ones with side effects are
//! handled by name. Descriptor rings are processed when the driver moves a tail (transmit) and
//! when the devices are polled (receive), on the thread that runs the devices, so nothing is in
//! flight between calls.
//!
//! Sources: the 82574 family datasheet (sections cited by number), and how Linux's `e1000e`
//! drives it (what it polls for at reset, the PHY ID it insists on, the EEPROM checksum).

use crate::netdev::NetHandle;
#[cfg(freestanding)]
use crate::prelude::*;
use crate::snapshot::Snapshot;

use super::guestmem::GuestMem;
use super::vnet::{ones_complement_sum, tcp_layout};
use transmit::{Context, Offloads};

pub(crate) mod function;
mod transmit;

pub(crate) const BAR_BYTES: u64 = 0x2_0000;
const REGISTER_COUNT: usize = BAR_BYTES as usize / 4;

const CTRL: usize = 0x0000;
const STATUS: usize = 0x0008;
const EECD: usize = 0x0010;
const EERD: usize = 0x0014;
const CTRL_EXT: usize = 0x0018;
const MDIC: usize = 0x0020;
const VET: usize = 0x0038;
const ICR: usize = 0x00c0;
const ICS: usize = 0x00c8;
const IMS: usize = 0x00d0;
const IMC: usize = 0x00d8;
const IAM: usize = 0x00e0;
const RCTL: usize = 0x0100;
const TCTL: usize = 0x0400;
const EEMNGCTL: usize = 0x1010;
const EEWR: usize = 0x102c;
const RDBAL: usize = 0x2800;
const RDBAH: usize = 0x2804;
const RDLEN: usize = 0x2808;
const RDH: usize = 0x2810;
const RDT: usize = 0x2818;
const TDBAL: usize = 0x3800;
const TDBAH: usize = 0x3804;
const TDLEN: usize = 0x3808;
const TDH: usize = 0x3810;
const TDT: usize = 0x3818;
/// The statistics block: every counter clears when read.
const STATISTICS: core::ops::Range<usize> = 0x4000..0x4100;
const GPRC: usize = 0x4074;
const GPTC: usize = 0x4080;
const GORCL: usize = 0x4088;
const GOTCL: usize = 0x4090;
const TPR: usize = 0x40d0;
const TPT: usize = 0x40d4;
const RFCTL: usize = 0x5008;
const MTA: usize = 0x5200;
const RAL0: usize = 0x5400;
const RAH0: usize = 0x5404;
const RECEIVE_ADDRESSES: usize = 16;

const CTRL_GIO_MASTER_DISABLE: u32 = 1 << 2;
const CTRL_RESET: u32 = 1 << 26;
const CTRL_VLAN_MODE: u32 = 1 << 30;
const CTRL_PHY_RESET: u32 = 1 << 31;
/// Full duplex, link up, 1000 Mb/s, and the GIO master enabled (which a driver waits to drop
/// after setting CTRL.GIO_MASTER_DISABLE before a reset, 82574 5.2.3.3).
const STATUS_FULL_DUPLEX: u32 = 1;
const STATUS_LINK_UP: u32 = 1 << 1;
const STATUS_SPEED_1000: u32 = 2 << 6;
const STATUS_GIO_MASTER_ENABLE: u32 = 1 << 19;
/// EECD: a driver asks for the EEPROM (REQ) and waits for GNT; PRES and AUTO_RD say it is there
/// and was read at reset. SIZE_EX 0 is 64 words, and bits 16:15 not both set make Linux take it
/// for an SPI EEPROM rather than flash it would have to update.
const EECD_REQUEST: u32 = 1 << 6;
const EECD_GRANT: u32 = 1 << 7;
const EECD_PRESENT: u32 = 1 << 8;
const EECD_AUTO_READ_DONE: u32 = 1 << 9;
/// EERD and EEWR: START, DONE, the word address from bit 2, the data from bit 16.
const EEPROM_START: u32 = 1;
const EEPROM_DONE: u32 = 1 << 1;
const EEPROM_ADDRESS_SHIFT: u32 = 2;
const EEPROM_ADDRESS_MASK: u32 = 0x3fff;
const EEPROM_DATA_SHIFT: u32 = 16;
/// EEMNGCTL.CFG_DONE for port 0: the configuration load after reset has finished.
const EEMNGCTL_CONFIG_DONE: u32 = 1 << 18;
/// CTRL_EXT.IAME: reading ICR with an interrupt asserted clears IMS's IAM bits.
const CTRL_EXT_AUTO_MASK: u32 = 1 << 27;

const MDIC_DATA_MASK: u32 = 0xffff;
const MDIC_REGISTER_SHIFT: u32 = 16;
const MDIC_REGISTER_MASK: u32 = 0x1f;
const MDIC_PHY_SHIFT: u32 = 21;
const MDIC_PHY_MASK: u32 = 0x1f;
const MDIC_OP_WRITE: u32 = 1 << 26;
const MDIC_OP_READ: u32 = 2 << 26;
const MDIC_READY: u32 = 1 << 28;
const MDIC_ERROR: u32 = 1 << 30;
/// The 82574's internal PHY answers at MDIO address 1.
const PHY_ADDRESS: u32 = 1;

/// Interrupt causes (ICR, ICS, IMS, IMC).
const INTERRUPT_TRANSMIT_DONE: u32 = 1;
const INTERRUPT_TRANSMIT_EMPTY: u32 = 1 << 1;
const INTERRUPT_LINK_STATUS_CHANGE: u32 = 1 << 2;
const INTERRUPT_RECEIVE_MINIMUM: u32 = 1 << 4;
const INTERRUPT_RECEIVE_TIMER: u32 = 1 << 7;
const INTERRUPT_CAUSES: u32 = 0x01ff_ffff;
/// ICR bit 31: some cause is unmasked. Linux's INTx handler ignores an ICR without it.
const INTERRUPT_ASSERTED: u32 = 1 << 31;

const RCTL_ENABLE: u32 = 1 << 1;
const RCTL_UNICAST_PROMISCUOUS: u32 = 1 << 3;
const RCTL_MULTICAST_PROMISCUOUS: u32 = 1 << 4;
const RCTL_LONG_PACKETS: u32 = 1 << 5;
/// RDMTS: the free-descriptor threshold for RXDMT0, as 1/2, 1/4 or 1/8 of the ring.
const RCTL_MINIMUM_THRESHOLD_SHIFT: u32 = 8;
const RCTL_DESCRIPTOR_TYPE_SHIFT: u32 = 10;
const RCTL_MULTICAST_OFFSET_SHIFT: u32 = 12;
const RCTL_BROADCAST: u32 = 1 << 15;
const RCTL_BUFFER_SIZE_SHIFT: u32 = 16;
const RCTL_BUFFER_SIZE_EXTENSION: u32 = 1 << 25;
const RCTL_STRIP_CRC: u32 = 1 << 26;
/// RCTL.DTYP 01b: packet split, which Linux uses only with jumbo frames.
const DESCRIPTOR_TYPE_PACKET_SPLIT: u32 = 1;
/// RFCTL.EXSTEN: extended receive descriptors.
const RFCTL_EXTENDED: u32 = 1 << 15;
const RAH_VALID: u32 = 1 << 31;
const TCTL_ENABLE: u32 = 1 << 1;
const TCTL_PAD_SHORT: u32 = 1 << 3;

const DESCRIPTOR_BYTES: u64 = 16;
/// Transmit descriptor command bits: in a legacy descriptor's CMD byte, and in the top byte of
/// a context or data descriptor's dword 2.
const COMMAND_END_OF_PACKET: u8 = 1;
const COMMAND_INSERT_CHECKSUM: u8 = 1 << 2;
const COMMAND_REPORT_STATUS: u8 = 1 << 3;
const COMMAND_EXTENSION: u8 = 1 << 5;
const COMMAND_VLAN: u8 = 1 << 6;
/// DCMD.TSE in a data descriptor.
const COMMAND_SEGMENT: u8 = 1 << 2;
const DESCRIPTOR_TYPE_SHIFT: u32 = 20;
const DESCRIPTOR_TYPE_MASK: u32 = 0xf;
const DESCRIPTOR_TYPE_CONTEXT: u32 = 0;
const DESCRIPTOR_TYPE_DATA: u32 = 1;
const DESCRIPTOR_LENGTH_MASK: u32 = 0xf_ffff;
/// POPTS in a data descriptor: insert the IP checksum, insert the TCP/UDP checksum.
const POPTS_IP_CHECKSUM: u8 = 1;
const POPTS_L4_CHECKSUM: u8 = 1 << 1;
const STATUS_DESCRIPTOR_DONE: u8 = 1;
/// Receive status: done, end of packet, checksum not computed (so drivers check it themselves),
/// VLAN tag stripped into the descriptor.
const RECEIVE_DONE: u32 = 1;
const RECEIVE_END_OF_PACKET: u32 = 1 << 1;
const RECEIVE_IGNORE_CHECKSUM: u32 = 1 << 2;
const RECEIVE_VLAN: u32 = 1 << 3;

/// A transmit packet larger than this (headers and up to 64 KiB of TSO payload, with room) is
/// dropped as it is gathered, so a driver that never sets EOP cannot grow it without bound.
const MAX_PACKET_BYTES: usize = 0x4_0000;
const ETHERNET_ADDRESS: usize = 6;
const ETHERNET_TYPE_AT: usize = 12;
const VLAN_TAG_BYTES: usize = 4;
const MINIMUM_FRAME_BYTES: usize = 60;
const CRC_BYTES: usize = 4;
/// Without RCTL.LPE, frames longer than an Ethernet frame with a VLAN tag are dropped.
const MAXIMUM_STANDARD_FRAME: usize = 1522;
/// Receive frames taken from the host per poll at most, so a flood cannot hold the devices.
const RECEIVE_BURST: usize = 64;

/// EEPROM words (82574 6.1), checksummed so all 64 sum to `EEPROM_CHECKSUM_TARGET`.
const EEPROM_WORDS: usize = 64;
const EEPROM_COMPATIBILITY: usize = 0x03;
const EEPROM_LED_SETTINGS: usize = 0x04;
const EEPROM_INIT_CONTROL_1: usize = 0x0a;
const EEPROM_SUBSYSTEM_ID: usize = 0x0b;
const EEPROM_SUBSYSTEM_VENDOR: usize = 0x0c;
const EEPROM_DEVICE_ID: usize = 0x0d;
const EEPROM_VENDOR_ID: usize = 0x0e;
const EEPROM_INIT_CONTROL_2: usize = 0x0f;
const EEPROM_INIT_CONTROL_3: usize = 0x24;
const EEPROM_ALTERNATE_MAC: usize = 0x37;
const EEPROM_CHECKSUM: usize = 0x3f;
const EEPROM_CHECKSUM_TARGET: u16 = 0xbaba;
/// "Not set" for words a driver checks for a value: LED defaults and no alternate MAC.
const EEPROM_UNSET: u16 = 0xffff;

/// The PHY: a BME1000 (82574 8), registers on page 0 unless page select says otherwise.
const PHY_REGISTERS: usize = 32;
const PHY_CONTROL: usize = 0;
const PHY_STATUS: usize = 1;
const PHY_ID_1: usize = 2;
const PHY_ID_2: usize = 3;
const PHY_ADVERTISEMENT: usize = 4;
const PHY_PARTNER_ABILITY: usize = 5;
const PHY_EXPANSION: usize = 6;
const PHY_1000_CONTROL: usize = 9;
const PHY_1000_STATUS: usize = 10;
const PHY_EXTENDED_STATUS: usize = 15;
const PHY_SPECIFIC_CONTROL: usize = 16;
const PHY_SPECIFIC_STATUS: usize = 17;
const PHY_PAGE_SELECT: usize = 22;
/// Linux refuses an 82574 whose PHY is not BME1000 revision 2.
const PHY_ID_1_VALUE: u16 = 0x0141;
const PHY_ID_2_VALUE: u16 = 0x0cb1;
const PHY_CONTROL_RESET: u16 = 1 << 15;
const PHY_CONTROL_RESTART_NEGOTIATION: u16 = 1 << 9;
/// Autonegotiation on, full duplex, 1000 Mb/s.
const PHY_CONTROL_DEFAULT: u16 = 0x1140;
/// 10/100 half and full, autonegotiation able and complete, link up, extended status.
const PHY_STATUS_LINK_UP: u16 = 0x796d;
const PHY_ADVERTISEMENT_DEFAULT: u16 = 0x0de1;
/// The partner offers everything back, with pause.
const PHY_PARTNER_ALL: u16 = 0xcde1;
const PHY_EXPANSION_DEFAULT: u16 = 0x000d;
const PHY_1000_CONTROL_DEFAULT: u16 = 0x0300;
/// Local and remote receivers fine, partner 1000 full and half.
const PHY_1000_STATUS_DEFAULT: u16 = 0x3c00;
const PHY_EXTENDED_STATUS_1000: u16 = 0x3000;
const PHY_SPECIFIC_CONTROL_DEFAULT: u16 = 0x0068;
/// 1000 Mb/s, full duplex, resolved, link up (the M88-style status Linux reads speed from).
const PHY_SPECIFIC_STATUS_LINK: u16 = 0xac00;

/// What one transmit descriptor carries, decoded.
enum TransmitDescriptor {
    Legacy {
        address: u64,
        length: usize,
        checksum_at: u8,
        checksum_start: u8,
        command: u8,
        special: u16,
    },
    Context(Context),
    Data {
        address: u64,
        length: usize,
        command: u8,
        options: u8,
        special: u16,
    },
}

/// A packet being gathered from transmit descriptors, until one with EOP.
#[derive(Default, Snapshot)]
struct PendingPacket {
    bytes: Vec<u8>,
    offloads: Offloads,
    /// A legacy descriptor's checksum insertion, CSO and CSS.
    legacy_checksum: Option<(u8, u8)>,
    /// Too long: gathered to its EOP and dropped.
    oversize: bool,
    started: bool,
}

#[derive(Snapshot)]
pub(crate) struct E1000e {
    mac: [u8; 6],
    #[snapshot(skip)]
    net: NetHandle,
    registers: Vec<u32>,
    eeprom: Vec<u16>,
    phy: Vec<u16>,
    /// Pages other than 0, which nothing here gives a meaning: kept so they read back.
    phy_other_pages: Vec<u16>,
    context: Context,
    pending: PendingPacket,
}

fn eeprom(mac: [u8; 6]) -> Vec<u16> {
    let mut words = vec![0u16; EEPROM_WORDS];
    for (index, pair) in mac.chunks(2).enumerate() {
        words[index] = u16::from_le_bytes([pair[0], pair[1]]);
    }
    // NVM image version 2.0 with the LOM bit, LED defaults, ASPM and APM settings left to the
    // driver: the values an 82574 on a board ships with matter less than that they are set.
    words[EEPROM_COMPATIBILITY] = 0x0420;
    words[EEPROM_LED_SETTINGS] = EEPROM_UNSET;
    words[EEPROM_INIT_CONTROL_1] = 0x0000;
    words[EEPROM_SUBSYSTEM_ID] = function::PCI_DEVICE;
    words[EEPROM_SUBSYSTEM_VENDOR] = function::PCI_VENDOR;
    words[EEPROM_DEVICE_ID] = function::PCI_DEVICE;
    words[EEPROM_VENDOR_ID] = function::PCI_VENDOR;
    words[EEPROM_INIT_CONTROL_2] = 0x0000;
    words[EEPROM_INIT_CONTROL_3] = 0x0000;
    words[EEPROM_ALTERNATE_MAC] = EEPROM_UNSET;
    let sum = words[..EEPROM_CHECKSUM]
        .iter()
        .fold(0u16, |sum, word| sum.wrapping_add(*word));
    words[EEPROM_CHECKSUM] = EEPROM_CHECKSUM_TARGET.wrapping_sub(sum);
    words
}

fn phy_defaults() -> Vec<u16> {
    let mut phy = vec![0u16; PHY_REGISTERS];
    phy[PHY_CONTROL] = PHY_CONTROL_DEFAULT;
    phy[PHY_STATUS] = PHY_STATUS_LINK_UP;
    phy[PHY_ID_1] = PHY_ID_1_VALUE;
    phy[PHY_ID_2] = PHY_ID_2_VALUE;
    phy[PHY_ADVERTISEMENT] = PHY_ADVERTISEMENT_DEFAULT;
    phy[PHY_PARTNER_ABILITY] = PHY_PARTNER_ALL;
    phy[PHY_EXPANSION] = PHY_EXPANSION_DEFAULT;
    phy[PHY_1000_CONTROL] = PHY_1000_CONTROL_DEFAULT;
    phy[PHY_1000_STATUS] = PHY_1000_STATUS_DEFAULT;
    phy[PHY_EXTENDED_STATUS] = PHY_EXTENDED_STATUS_1000;
    phy[PHY_SPECIFIC_CONTROL] = PHY_SPECIFIC_CONTROL_DEFAULT;
    phy[PHY_SPECIFIC_STATUS] = PHY_SPECIFIC_STATUS_LINK;
    phy
}

/// The bit of the 4096-bit multicast table a destination selects: 12 bits of its last two
/// bytes, from the offset RCTL.MO picks (82574 10.2.5.17).
fn multicast_bit(destination: &[u8], offset: u32) -> usize {
    /// Address bits 47:36, 46:35, 45:34 or 43:32.
    const SHIFTS: [u32; 4] = [4, 3, 2, 0];
    let word = (destination[4] as u32) | (destination[5] as u32) << 8;
    ((word >> SHIFTS[(offset & 3) as usize]) & 0xfff) as usize
}

impl E1000e {
    pub fn new(mac: [u8; 6], net: NetHandle) -> Self {
        // A reboot builds a new device around the handle: nothing here takes large segments.
        net.set_guest_takes_tcp_segments(false);
        let mut nic = E1000e {
            mac,
            net,
            registers: vec![0; REGISTER_COUNT],
            eeprom: eeprom(mac),
            phy: phy_defaults(),
            phy_other_pages: vec![0; PHY_REGISTERS],
            context: Context::default(),
            pending: PendingPacket::default(),
        };
        nic.reset();
        nic
    }

    /// Power-on or CTRL.RST: registers to their defaults, the receive address loaded from the
    /// EEPROM as the hardware's auto-read does, nothing queued.
    fn reset(&mut self) {
        self.registers.fill(0);
        self.registers[EECD / 4] = EECD_PRESENT | EECD_AUTO_READ_DONE;
        self.registers[EEMNGCTL / 4] = EEMNGCTL_CONFIG_DONE;
        self.registers[VET / 4] = 0x8100;
        let mac = self.mac;
        self.registers[RAL0 / 4] = u32::from_le_bytes([mac[0], mac[1], mac[2], mac[3]]);
        self.registers[RAH0 / 4] = u16::from_le_bytes([mac[4], mac[5]]) as u32 | RAH_VALID;
        self.context = Context::default();
        self.pending = PendingPacket::default();
    }

    fn register(&self, offset: usize) -> u32 {
        self.registers[offset / 4]
    }

    fn set(&mut self, offset: usize, value: u32) {
        self.registers[offset / 4] = value;
    }

    fn raise(&mut self, causes: u32) {
        self.registers[ICR / 4] |= causes & INTERRUPT_CAUSES;
    }

    /// The INTx level: a cause pending that IMS lets through.
    pub fn interrupt_asserted(&self) -> bool {
        self.register(ICR) & self.register(IMS) != 0
    }

    pub fn mmio_read(&mut self, offset: usize) -> u32 {
        let offset = offset & !3;
        if offset >= BAR_BYTES as usize {
            return 0;
        }
        match offset {
            STATUS => {
                let master = if self.register(CTRL) & CTRL_GIO_MASTER_DISABLE == 0 {
                    STATUS_GIO_MASTER_ENABLE
                } else {
                    0
                };
                STATUS_FULL_DUPLEX | STATUS_LINK_UP | STATUS_SPEED_1000 | master
            }
            EECD => {
                let eecd = self.register(EECD) | EECD_PRESENT | EECD_AUTO_READ_DONE;
                if eecd & EECD_REQUEST != 0 {
                    eecd | EECD_GRANT
                } else {
                    eecd & !EECD_GRANT
                }
            }
            ICR => {
                let mut icr = self.register(ICR);
                let asserted = icr & self.register(IMS) != 0;
                if asserted {
                    icr |= INTERRUPT_ASSERTED;
                    if self.register(CTRL_EXT) & CTRL_EXT_AUTO_MASK != 0 {
                        self.registers[IMS / 4] &= !self.register(IAM);
                    }
                }
                // 82574 10.2.4.1: the read clears ICR when it reports an interrupt or when
                // every cause is masked.
                if asserted || self.register(IMS) == 0 {
                    self.set(ICR, 0);
                }
                icr
            }
            offset if STATISTICS.contains(&offset) => {
                let value = self.register(offset);
                self.set(offset, 0);
                value
            }
            _ => self.register(offset),
        }
    }

    /// A register write; moving a tail runs that ring.
    pub fn mmio_write(&mut self, offset: usize, value: u32, mem: &mut GuestMem) {
        let offset = offset & !3;
        if offset >= BAR_BYTES as usize {
            return;
        }
        match offset {
            CTRL => {
                if value & CTRL_RESET != 0 {
                    self.reset();
                    return;
                }
                if value & CTRL_PHY_RESET != 0 {
                    self.phy = phy_defaults();
                }
                self.set(CTRL, value & !(CTRL_RESET | CTRL_PHY_RESET));
            }
            STATUS => {}
            EERD => {
                if value & EEPROM_START != 0 {
                    let address = ((value >> EEPROM_ADDRESS_SHIFT) & EEPROM_ADDRESS_MASK) as usize;
                    let data = self.eeprom.get(address).copied().unwrap_or(EEPROM_UNSET);
                    self.set(
                        EERD,
                        (data as u32) << EEPROM_DATA_SHIFT
                            | (address as u32) << EEPROM_ADDRESS_SHIFT
                            | EEPROM_DONE,
                    );
                }
            }
            // Writes to the EEPROM are acknowledged and forgotten: the image is rebuilt from the
            // MAC at every power-on anyway.
            EEWR => self.set(EEWR, value | EEPROM_DONE),
            MDIC => self.mdic(value),
            ICR => self.registers[ICR / 4] &= !value,
            ICS => self.raise(value),
            IMS => self.registers[IMS / 4] |= value & INTERRUPT_CAUSES,
            IMC => self.registers[IMS / 4] &= !value,
            RCTL => {
                let was_enabled = self.register(RCTL) & RCTL_ENABLE != 0;
                self.set(RCTL, value);
                if !was_enabled && value & RCTL_ENABLE != 0 {
                    self.receive(mem);
                }
            }
            TCTL => {
                self.set(TCTL, value);
                self.transmit(mem);
            }
            RDT => {
                self.set(RDT, value & 0xffff);
                self.receive(mem);
            }
            TDT => {
                self.set(TDT, value & 0xffff);
                self.transmit(mem);
            }
            RDH | TDH => self.set(offset, value & 0xffff),
            RDLEN | TDLEN => self.set(offset, value & 0x000f_ff80),
            RDBAL | TDBAL => self.set(offset, value & !0xf),
            offset if STATISTICS.contains(&offset) => {}
            _ => self.set(offset, value),
        }
    }

    /// An MDIO access to the PHY, finished at once (82574 10.2.2.6).
    fn mdic(&mut self, value: u32) {
        let phy_address = (value >> MDIC_PHY_SHIFT) & MDIC_PHY_MASK;
        let register = ((value >> MDIC_REGISTER_SHIFT) & MDIC_REGISTER_MASK) as usize;
        let mut result = value & !(MDIC_ERROR | MDIC_READY);
        if phy_address != PHY_ADDRESS {
            self.set(MDIC, result | MDIC_READY | MDIC_ERROR);
            return;
        }
        let page_zero = register == PHY_PAGE_SELECT || self.phy[PHY_PAGE_SELECT] == 0;
        if value & MDIC_OP_READ == MDIC_OP_READ {
            let data = if page_zero {
                self.phy[register]
            } else {
                self.phy_other_pages[register]
            };
            result = (result & !MDIC_DATA_MASK) | data as u32;
        } else if value & MDIC_OP_WRITE != 0 {
            let data = (value & MDIC_DATA_MASK) as u16;
            if page_zero {
                self.phy_write(register, data);
            } else {
                self.phy_other_pages[register] = data;
            }
        }
        self.set(MDIC, result | MDIC_READY);
    }

    fn phy_write(&mut self, register: usize, data: u16) {
        match register {
            PHY_CONTROL if data & PHY_CONTROL_RESET != 0 => {
                let control = data & !(PHY_CONTROL_RESET | PHY_CONTROL_RESTART_NEGOTIATION);
                let page = self.phy[PHY_PAGE_SELECT];
                self.phy = phy_defaults();
                self.phy[PHY_CONTROL] = control;
                self.phy[PHY_PAGE_SELECT] = page;
            }
            // Negotiation completes as it is restarted; the link never drops.
            PHY_CONTROL => self.phy[PHY_CONTROL] = data & !PHY_CONTROL_RESTART_NEGOTIATION,
            PHY_STATUS | PHY_ID_1 | PHY_ID_2 | PHY_PARTNER_ABILITY | PHY_EXPANSION
            | PHY_1000_STATUS | PHY_EXTENDED_STATUS | PHY_SPECIFIC_STATUS => {}
            _ => self.phy[register] = data,
        }
    }

    fn ring(&self, low: usize, high: usize, length: usize) -> (u64, u32) {
        let base = self.register(low) as u64 | (self.register(high) as u64) << 32;
        (base, self.register(length) / DESCRIPTOR_BYTES as u32)
    }

    fn read_transmit_descriptor(&self, at: u64, mem: &GuestMem) -> Option<TransmitDescriptor> {
        let mut bytes = [0u8; DESCRIPTOR_BYTES as usize];
        if !mem.read(at, &mut bytes) {
            return None;
        }
        let address = u64::from_le_bytes(bytes[..8].try_into().unwrap());
        let dword2 = u32::from_le_bytes(bytes[8..12].try_into().unwrap());
        let command = bytes[11];
        if command & COMMAND_EXTENSION == 0 {
            return Some(TransmitDescriptor::Legacy {
                address,
                length: u16::from_le_bytes([bytes[8], bytes[9]]) as usize,
                checksum_at: bytes[10],
                checksum_start: bytes[13],
                command,
                special: u16::from_le_bytes([bytes[14], bytes[15]]),
            });
        }
        match (dword2 >> DESCRIPTOR_TYPE_SHIFT) & DESCRIPTOR_TYPE_MASK {
            DESCRIPTOR_TYPE_CONTEXT => Some(TransmitDescriptor::Context(Context {
                ip_start: bytes[0],
                ip_checksum_at: bytes[1],
                ip_end: u16::from_le_bytes([bytes[2], bytes[3]]),
                l4_start: bytes[4],
                l4_checksum_at: bytes[5],
                l4_end: u16::from_le_bytes([bytes[6], bytes[7]]),
                command,
                header_bytes: bytes[13],
                segment_size: u16::from_le_bytes([bytes[14], bytes[15]]),
            })),
            DESCRIPTOR_TYPE_DATA => Some(TransmitDescriptor::Data {
                address,
                length: (dword2 & DESCRIPTOR_LENGTH_MASK) as usize,
                command,
                options: bytes[13],
                special: u16::from_le_bytes([bytes[14], bytes[15]]),
            }),
            _ => None,
        }
    }

    /// Runs the transmit ring from TDH to TDT.
    fn transmit(&mut self, mem: &mut GuestMem) {
        if self.register(TCTL) & TCTL_ENABLE == 0 {
            return;
        }
        let (base, count) = self.ring(TDBAL, TDBAH, TDLEN);
        if count == 0 {
            return;
        }
        let mut causes = 0;
        let mut head = self.register(TDH) % count;
        let tail = self.register(TDT) % count;
        // At most one lap: a tail that never matches cannot spin here.
        for _ in 0..count {
            if head == tail {
                break;
            }
            // Wrapping: the driver picks the base, and a wrapped address is only outside RAM or not.
            let at = base.wrapping_add(head as u64 * DESCRIPTOR_BYTES);
            let descriptor = self.read_transmit_descriptor(at, mem);
            let command = match descriptor {
                Some(TransmitDescriptor::Context(context)) => {
                    self.context = context;
                    context.command
                }
                Some(TransmitDescriptor::Legacy {
                    address,
                    length,
                    checksum_at,
                    checksum_start,
                    command,
                    special,
                }) => {
                    if command & COMMAND_INSERT_CHECKSUM != 0 {
                        self.pending.legacy_checksum = Some((checksum_at, checksum_start));
                    }
                    self.gather(address, length, mem);
                    if command & COMMAND_END_OF_PACKET != 0 {
                        self.send(command & COMMAND_VLAN != 0, special);
                    }
                    command
                }
                Some(TransmitDescriptor::Data {
                    address,
                    length,
                    command,
                    options,
                    special,
                }) => {
                    if !self.pending.started {
                        self.pending.offloads = Offloads {
                            segment: command & COMMAND_SEGMENT != 0,
                            ip_checksum: options & POPTS_IP_CHECKSUM != 0,
                            l4_checksum: options & POPTS_L4_CHECKSUM != 0,
                        };
                    }
                    self.gather(address, length, mem);
                    if command & COMMAND_END_OF_PACKET != 0 {
                        self.send(command & COMMAND_VLAN != 0, special);
                    }
                    command
                }
                None => 0,
            };
            if command & COMMAND_REPORT_STATUS != 0 {
                // The status byte is the descriptor's 13th in every format.
                let _ = mem.write(at + 12, &[STATUS_DESCRIPTOR_DONE]);
                causes |= INTERRUPT_TRANSMIT_DONE;
            }
            head = (head + 1) % count;
        }
        self.set(TDH, head);
        if head == tail {
            causes |= INTERRUPT_TRANSMIT_EMPTY;
        }
        self.raise(causes);
    }

    fn gather(&mut self, address: u64, length: usize, mem: &GuestMem) {
        self.pending.started = true;
        if self.pending.oversize || self.pending.bytes.len() + length > MAX_PACKET_BYTES {
            self.pending.oversize = true;
            return;
        }
        let start = self.pending.bytes.len();
        self.pending.bytes.resize(start + length, 0);
        if !mem.read(address, &mut self.pending.bytes[start..]) {
            self.pending.oversize = true;
        }
    }

    /// The gathered packet leaves: offloads done, VLAN tag inserted, padded if asked.
    fn send(&mut self, vlan: bool, special: u16) {
        let pending = core::mem::take(&mut self.pending);
        if pending.oversize {
            return;
        }
        let mut bytes = pending.bytes;
        if let Some((at, start)) = pending.legacy_checksum {
            let (at, start) = (at as usize, start as usize);
            if at + 2 <= bytes.len() && start < bytes.len() {
                bytes[at..at + 2].fill(0);
                let sum = !ones_complement_sum(0, &bytes[start..]);
                bytes[at..at + 2].copy_from_slice(&sum.to_be_bytes());
            }
        }
        let Some(frames) = transmit::frames(&bytes, &self.context, pending.offloads) else {
            return;
        };
        let insert_tag = vlan && self.register(CTRL) & CTRL_VLAN_MODE != 0;
        let tag_type = self.register(VET) as u16;
        for mut frame in frames {
            if insert_tag && frame.len() >= ETHERNET_TYPE_AT {
                let mut tag = [0u8; VLAN_TAG_BYTES];
                tag[..2].copy_from_slice(&tag_type.to_be_bytes());
                tag[2..].copy_from_slice(&special.to_be_bytes());
                frame.splice(ETHERNET_TYPE_AT..ETHERNET_TYPE_AT, tag);
            }
            if self.register(TCTL) & TCTL_PAD_SHORT != 0 && frame.len() < MINIMUM_FRAME_BYTES {
                frame.resize(MINIMUM_FRAME_BYTES, 0);
            }
            self.count(GPTC, GOTCL, frame.len());
            self.registers[TPT / 4] = self.register(TPT).wrapping_add(1);
            self.net.guest_send(frame);
        }
    }

    /// A good-packet counter and its 64-bit octet counter.
    fn count(&mut self, packets: usize, octets: usize, bytes: usize) {
        self.registers[packets / 4] = self.register(packets).wrapping_add(1);
        let total = (self.register(octets) as u64 | (self.register(octets + 4) as u64) << 32)
            .wrapping_add(bytes as u64);
        self.set(octets, total as u32);
        self.set(octets + 4, (total >> 32) as u32);
    }

    /// Whether the receive filters take a frame for `destination` (82574 7.1.1).
    fn accepts(&self, destination: &[u8]) -> bool {
        let control = self.register(RCTL);
        if control & RCTL_UNICAST_PROMISCUOUS != 0 {
            return true;
        }
        if destination == [0xff; ETHERNET_ADDRESS] {
            return control & RCTL_BROADCAST != 0;
        }
        if destination[0] & 1 != 0 {
            if control & RCTL_MULTICAST_PROMISCUOUS != 0 {
                return true;
            }
            let offset = (control >> RCTL_MULTICAST_OFFSET_SHIFT) & 3;
            let bit = multicast_bit(destination, offset);
            return self.register(MTA + (bit / 32) * 4) & (1 << (bit % 32)) != 0;
        }
        (0..RECEIVE_ADDRESSES).any(|index| {
            let high = self.register(RAH0 + index * 8);
            if high & RAH_VALID == 0 {
                return false;
            }
            let low = self.register(RAL0 + index * 8).to_le_bytes();
            let high = (high as u16).to_le_bytes();
            destination == [low[0], low[1], low[2], low[3], high[0], high[1]]
        })
    }

    fn receive_buffer_bytes(&self) -> usize {
        let control = self.register(RCTL);
        let size = 2048 >> ((control >> RCTL_BUFFER_SIZE_SHIFT) & 3);
        if control & RCTL_BUFFER_SIZE_EXTENSION != 0 && size != 2048 {
            size * 16
        } else {
            size
        }
    }

    /// Takes frames from the host into the receive ring while it has descriptors.
    fn receive(&mut self, mem: &mut GuestMem) {
        let control = self.register(RCTL);
        if control & RCTL_ENABLE == 0 {
            return;
        }
        let mut causes = 0;
        for _ in 0..RECEIVE_BURST {
            let Some(mut frame) = self.net.guest_recv() else {
                break;
            };
            // Checked before the frame is changed, so one put back is as the host sent it. The
            // CRC is the most it can grow by; a VLAN tag stripped only shrinks it.
            let needed = (frame.bytes.len() + CRC_BYTES).div_ceil(self.receive_buffer_bytes());
            if needed > self.free_receive_descriptors() && needed < self.receive_ring_size() {
                self.net.guest_unrecv(frame);
                break;
            }
            if !finish_host_segment(&mut frame.bytes, frame.tcp_segment_size) {
                continue;
            }
            let mut bytes = core::mem::take(&mut frame.bytes);
            if bytes.len() < ETHERNET_TYPE_AT || !self.accepts(&bytes[..ETHERNET_ADDRESS]) {
                continue;
            }
            let mut vlan = None;
            let tag_type = (self.register(VET) as u16).to_be_bytes();
            if self.register(CTRL) & CTRL_VLAN_MODE != 0
                && bytes.len() >= ETHERNET_TYPE_AT + VLAN_TAG_BYTES
                && bytes[ETHERNET_TYPE_AT..ETHERNET_TYPE_AT + 2] == tag_type
            {
                vlan = Some(u16::from_be_bytes([
                    bytes[ETHERNET_TYPE_AT + 2],
                    bytes[ETHERNET_TYPE_AT + 3],
                ]));
                bytes.drain(ETHERNET_TYPE_AT..ETHERNET_TYPE_AT + VLAN_TAG_BYTES);
            }
            if control & RCTL_LONG_PACKETS == 0 && bytes.len() > MAXIMUM_STANDARD_FRAME {
                continue;
            }
            if control & RCTL_STRIP_CRC == 0 {
                let crc = crate::kv::crc32(&bytes);
                bytes.extend_from_slice(&crc.to_le_bytes());
            }
            if self.deliver(&bytes, vlan, mem) {
                self.count(GPRC, GORCL, bytes.len());
                self.registers[TPR / 4] = self.register(TPR).wrapping_add(1);
                causes |= INTERRUPT_RECEIVE_TIMER;
                if self.receive_descriptors_low() {
                    causes |= INTERRUPT_RECEIVE_MINIMUM;
                }
            }
        }
        self.raise(causes);
    }

    fn receive_ring_size(&self) -> usize {
        self.ring(RDBAL, RDBAH, RDLEN).1 as usize
    }

    /// Descriptors the driver has handed over: from RDH up to, not including, RDT.
    fn free_receive_descriptors(&self) -> usize {
        let count = self.receive_ring_size() as u32;
        if count == 0 {
            return 0;
        }
        ((self.register(RDT) % count + count - self.register(RDH) % count) % count) as usize
    }

    /// Free descriptors at or below RCTL.RDMTS's fraction of the ring.
    fn receive_descriptors_low(&self) -> bool {
        let count = self.receive_ring_size();
        let shift = 1 + ((self.register(RCTL) >> RCTL_MINIMUM_THRESHOLD_SHIFT) & 3).min(2);
        count != 0 && self.free_receive_descriptors() <= count >> shift
    }

    /// Writes `frame` into descriptors from RDH, as many as it spans, and their status. False
    /// when it is dropped: no room, a buffer outside RAM, or packet-split descriptors, which
    /// are not modelled.
    fn deliver(&mut self, frame: &[u8], vlan: Option<u16>, mem: &mut GuestMem) -> bool {
        let (base, count) = self.ring(RDBAL, RDBAH, RDLEN);
        let control = self.register(RCTL);
        if count == 0 || (control >> RCTL_DESCRIPTOR_TYPE_SHIFT) & 3 == DESCRIPTOR_TYPE_PACKET_SPLIT
        {
            return false;
        }
        let extended = self.register(RFCTL) & RFCTL_EXTENDED != 0;
        let buffer_bytes = self.receive_buffer_bytes();
        let head = self.register(RDH) % count;
        let needed = frame.len().div_ceil(buffer_bytes).max(1);
        if needed > self.free_receive_descriptors() {
            return false;
        }
        let mut status = RECEIVE_DONE | RECEIVE_IGNORE_CHECKSUM;
        if vlan.is_some() {
            status |= RECEIVE_VLAN;
        }
        let mut index = head;
        for (number, chunk) in frame.chunks(buffer_bytes).enumerate() {
            let at = base.wrapping_add(index as u64 * DESCRIPTOR_BYTES);
            let Some(buffer) = mem.try_read_u64(at) else {
                return false;
            };
            if !mem.write(buffer, chunk) {
                return false;
            }
            let last = number + 1 == needed;
            let status = if last {
                status | RECEIVE_END_OF_PACKET
            } else {
                status
            };
            let mut writeback = [0u8; DESCRIPTOR_BYTES as usize];
            let length = (chunk.len() as u16).to_le_bytes();
            let tag = vlan.unwrap_or(0).to_le_bytes();
            if extended {
                writeback[8..12].copy_from_slice(&status.to_le_bytes());
                writeback[12..14].copy_from_slice(&length);
                writeback[14..16].copy_from_slice(&tag);
            } else {
                writeback[..8].copy_from_slice(&buffer.to_le_bytes());
                writeback[8..10].copy_from_slice(&length);
                writeback[12] = status as u8;
                writeback[14..16].copy_from_slice(&tag);
            }
            if !mem.write(at, &writeback) {
                return false;
            }
            index = (index + 1) % count;
        }
        if frame.is_empty() {
            index = (head + 1) % count;
        }
        self.set(RDH, index);
        true
    }

    /// Takes new frames from the host.
    pub fn poll(&mut self, mem: &mut GuestMem) {
        self.receive(mem);
    }

    /// The link coming up, as at power-on: a driver that waits for LSC sees one.
    pub fn link_up(&mut self) {
        self.raise(INTERRUPT_LINK_STATUS_CHANGE);
    }
}

/// Finishes the checksum of a TCP segment from the host's `send_tcp_segment`, which holds only
/// the pseudo-header sum. False to drop it: longer than its MSS (this NIC takes no large
/// receive segments), or not TCP/IPv4.
fn finish_host_segment(frame: &mut [u8], segment_size: Option<u16>) -> bool {
    const TCP_CHECKSUM: usize = 16;
    let Some(segment_size) = segment_size else {
        return true;
    };
    let Some(layout) = tcp_layout(frame) else {
        return false;
    };
    if layout.end - layout.payload_start > segment_size as usize {
        return false;
    }
    let at = layout.tcp_start + TCP_CHECKSUM;
    let pseudo_header_sum = u16::from_be_bytes([frame[at], frame[at + 1]]);
    frame[at..at + 2].fill(0);
    let sum = ones_complement_sum(pseudo_header_sum, &frame[layout.tcp_start..layout.end]);
    frame[at..at + 2].copy_from_slice(&(!sum).to_be_bytes());
    true
}

#[cfg(test)]
mod tests;
